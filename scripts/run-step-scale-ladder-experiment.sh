#!/usr/bin/env bash
# Issue #106: does a scored step-scale ladder win more per hour than the
# MSE-halving line search?
#
# Runs the same creature, corpus, seed and epoch budget twice under
# `--acceptance scorer` — once with the backtracking line search
# (`--max-backtracks`) and once with `--step-scale-ladder` — then prints each
# run's accepted epochs, scorer gain, wall-clock seconds and wins/hour.
#
# Point it at the production targets to answer the same question on real GRQ
# history:
#   CREATURE=~/src/GRQ-cluster/network.json \
#   DATA_DIR=~/src/GRQ/.trainData-binary_116 \
#   scripts/run-step-scale-ladder-experiment.sh path/to/rust_scorer
set -euo pipefail

# The outer owner keeps Cargo scratch alive through the entire command, even
# when this script installs its own EXIT trap for reports or temporary data.
CLEANUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ "${NEAT_CARGO_CLEANUP_ROOT:-}" != "$CLEANUP_ROOT" && "${1:-}" != --help && "${1:-}" != -h ]]; then
  exec bash "$CLEANUP_ROOT/scripts/cargo-build-cleanup.sh" "$CLEANUP_ROOT" -- bash "${BASH_SOURCE[0]}" "$@"
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCORER="${1:-${SCORER:-${CARGO_HOME:-$HOME/.cargo}/bin/rust_scorer}}"
OUT="${OUT:-$ROOT/.backprop/step-scale-ladder-experiment}"
EPOCHS="${EPOCHS:-8}"
SLICE_RECORDS="${SLICE_RECORDS:-20}"
SEED="${SEED:-1}"
LEARNING_RATE="${LEARNING_RATE:-1.0}"
STEP_SCALE="${STEP_SCALE:-0.01}"
MAX_BACKTRACKS="${MAX_BACKTRACKS:-6}"
# Empty = pass `--step-scale-ladder` bare and let the CLI supply its own default
# grid, so the grid has one definition (backpropagation/src/ladder.rs).
LADDER="${LADDER:-}"

if [[ ! -x "$SCORER" ]]; then
  echo "FAIL: rust_scorer not found or not executable: $SCORER" >&2
  echo "      build NEAT-AI-scorer, or pass the binary path as \$1" >&2
  exit 2
fi
if ! command -v python3 &>/dev/null; then
  echo "FAIL: python3 is required to generate the synthetic corpus" >&2
  exit 2
fi

CREATURE="${CREATURE:-$OUT/creature.json}"
DATA_DIR="${DATA_DIR:-$OUT/data}"
# Only this run's own outputs are cleared — never a caller-supplied CREATURE or
# DATA_DIR, which may live inside an overridden $OUT.
rm -rf "$OUT/line-search" "$OUT/ladder"
mkdir -p "$OUT"

# Gate on a record file, never on the directory: a directory left behind by an
# interrupted generator would otherwise look like a corpus and both modes would
# "compare" on no records at all.
if [[ ! -f "$DATA_DIR/0.bin" ]]; then
  # 1000 records of `y = x + 0.1`, except the 5 leading records of each file
  # (20 of 1000), which follow `y = -2x + 1` — the same slice-versus-corpus
  # mismatch the #104 experiment reproduces.
  "$ROOT/scripts/generate-synthetic-corpus.sh" "$DATA_DIR" \
    '-2.0 * x + 1.0 if i < 5 else 1.0 * x + 0.1'
fi

if [[ ! -s "$CREATURE" ]]; then
  # Already fitted to the 98% majority — the shape of an evolved production
  # creature, where the useful step is far smaller than the default.
  cat >"$CREATURE" <<'JSON'
{
  "semanticVersion": "4.0.0",
  "forwardOnly": true,
  "input": 1,
  "output": 1,
  "neurons": [
    { "type": "hidden", "uuid": "a0", "bias": 0.0, "squash": "IDENTITY" },
    { "type": "hidden", "uuid": "b0", "bias": 0.0, "squash": "IDENTITY" },
    { "type": "output", "uuid": "o1", "bias": 0.1, "squash": "IDENTITY" }
  ],
  "synapses": [
    { "fromUUID": "input-0", "toUUID": "a0", "weight": 1.0 },
    { "fromUUID": "a0", "toUUID": "b0", "weight": 1.0 },
    { "fromUUID": "b0", "toUUID": "o1", "weight": 1.0 }
  ]
}
JSON
fi

echo "Building neat_ai_backpropagation (release)..."
(
  cd "$ROOT"
  cargo build -p neat_ai_backpropagation --release
)
BIN="$CARGO_TARGET_DIR/release/neat_ai_backpropagation"

# Accepted epochs, scorer gain and wins/hour for one search strategy.
run_mode() {
  local mode="$1"
  shift
  echo
  echo "=== $mode ==="
  local started ended elapsed
  # Fractional seconds: `date +%s` would round a fast synthetic run to 0 and
  # make wins/hour undefined, and BSD date has no %N.
  started="$(python3 -c 'import time; print(time.time())')"
  # Pinned (#248): an unpinned run may draw the variational arm, so arms would not compare.
  "$BIN" train "$CREATURE" "$DATA_DIR" \
    --variational-mode ordinary \
    --epochs "$EPOCHS" \
    --max-records "$SLICE_RECORDS" \
    --seed "$SEED" \
    --disable-random-samples \
    --learning-rate "$LEARNING_RATE" \
    --step-scale "$STEP_SCALE" \
    --acceptance scorer \
    --scorer "$SCORER" \
    --output-dir "$OUT/$mode" \
    "$@"
  ended="$(python3 -c 'import time; print(time.time())')"
  elapsed="$(python3 -c "print(max($ended - $started, 1e-9))")"

  local journal="$OUT/$mode/journal.jsonl"
  local epochs_line
  if ! epochs_line="$(grep '"kind":"epoch"' "$journal")"; then
    echo "FAIL: $journal has no epoch lines" >&2
    exit 2
  fi
  local wins
  wins="$(printf '%s\n' "$epochs_line" | grep -c '"accepted":true' || true)"
  echo "accepted epochs: $wins"
  echo "epoch verdicts:"
  printf '%s\n' "$epochs_line" | grep -o '"acceptReason":"[a-zA-Z]*"' | sort | uniq -c
  echo "candidates scored: $(grep -c '"kind":"candidate"' "$journal" || true)"
  # The gain is read back out of the journal rather than scraped from the
  # trainer's stderr, so a run whose journal disagrees with its own log fails
  # here instead of being reported as a win.
  python3 - "$journal" <<'PY'
import json
import sys

baseline = None
best = None
for line in open(sys.argv[1], encoding="utf-8"):
    record = json.loads(line)
    if record["kind"] == "runHeader":
        baseline = best = record.get("baselineScore")
    elif record["kind"] == "epoch" and record.get("accepted"):
        if record.get("candidateScore") is not None:
            best = record["candidateScore"]
if baseline is None:
    sys.exit(f"FAIL: {sys.argv[1]} has no baseline score — was --acceptance scorer used?")
print(f"scorer gain: baseline={baseline:.12f} best={best:.12f} Δ={best - baseline:+.6e}")
PY
  python3 -c "print(f'wall clock: {$elapsed:.2f}s'); print(f'wins/hour: {$wins * 3600 / $elapsed:.1f}')"
}

run_mode line-search --max-backtracks "$MAX_BACKTRACKS"
# A bare `--step-scale-ladder` takes the CLI's default grid; `LADDER=` overrides.
if [[ -n "$LADDER" ]]; then
  run_mode ladder --step-scale-ladder "$LADDER"
else
  run_mode ladder --step-scale-ladder
fi

echo
echo "Journals: $OUT/line-search/journal.jsonl and $OUT/ladder/journal.jsonl"
