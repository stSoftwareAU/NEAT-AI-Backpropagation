#!/usr/bin/env bash
# Issue #225: does `rust_scorer --cohort` score the candidates that `sweep` and
# `blocks` emit faster than scoring them one process at a time or as a plain
# directory?
#
# Runs the existing `sweep` and `blocks` subcommands once each on one layered
# creature (no extra accumulate scan, no new gradient or scorer code), then
# scores every emitted candidate plus the incumbent three ways:
#   standalone  one scorer process per creature — the per-candidate path that
#               `blocks --scorer` uses (ordinary paired verification)
#   directory   one `rust_scorer DIR DATA` call — the batch path that
#               `score_creatures` uses
#   cohort      one `rust_scorer --cohort DIR DATA` call (NEAT-AI-scorer#683)
# Cohort mode hosts MSE/RMSE only, forward-only creatures only, no
# HYPOT/HYPOTv2/MEAN neurons and a union of at most 65,536 nodes; otherwise it
# prints `[cohort] fallback to directory mode: <reason>` on stderr and scores
# as a directory. One `--cost MAE` run measures that fallback.
#
# `sweep` moves every gene (dense updates); `blocks` moves one region (sparse
# updates). The benchmark prints, per label, the median seconds per mode, the
# maximum relative score difference between modes (cohort versus standalone is
# the parity gate: above 1e-6 the script exits 1), whether the ranking is
# identical, and the realised gain per hour for each mode.
#
# Recurrent creatures need no handling here: `sweep` and `blocks` already
# refuse them (backpropagation/tests/forward_only_guard.rs).
#
# Point it at the production targets to answer the same question there. A
# supplied CREATURE or DATA_DIR is only read: it must already exist (DATA_DIR
# must hold *.bin files) and must not overlap the directories under $OUT that
# the run clears, or the script exits 2 before writing anything. Unset, both
# are generated inside $OUT.
#   CREATURE=~/src/GRQ-cluster/network.json \
#   DATA_DIR=~/src/GRQ/.trainData-binary_116 \
#   scripts/run-cohort-scoring-benchmark.sh path/to/rust_scorer
set -euo pipefail

# The outer owner keeps Cargo scratch alive through the entire command, even
# when this script installs its own EXIT trap for reports or temporary data.
CLEANUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ "${NEAT_CARGO_CLEANUP_ROOT:-}" != "$CLEANUP_ROOT" && "${1:-}" != --help && "${1:-}" != -h ]]; then
  exec bash "$CLEANUP_ROOT/scripts/cargo-build-cleanup.sh" "$CLEANUP_ROOT" -- bash "${BASH_SOURCE[0]}" "$@"
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCORER="${1:-${SCORER:-${CARGO_HOME:-$HOME/.cargo}/bin/rust_scorer}}"
OUT="${OUT:-$ROOT/.backprop/cohort-scoring-benchmark}"
LEARNING_RATE="${LEARNING_RATE:-0.1}"
STEP_SCALES="${STEP_SCALES:-0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2}"
STEP_SCALE="${STEP_SCALE:-0.01}"
BLOCK_STRATEGIES="${BLOCK_STRATEGIES:-neuron,neighbourhood,output-head,top-genes}"
CORPUS_FILES="${CORPUS_FILES:-50}"
LAYERS="${LAYERS:-3}"
WIDTH="${WIDTH:-48}"
REPEATS="${REPEATS:-3}"

if [[ ! -x "$SCORER" ]]; then
  echo "FAIL: rust_scorer not found or not executable: $SCORER" >&2
  echo "      build NEAT-AI-scorer, or pass the binary path as \$1" >&2
  exit 2
fi
if ! command -v python3 &>/dev/null; then
  echo "FAIL: python3 is required to generate the corpus and score the cohort" >&2
  exit 2
fi

# Caller-supplied inputs are read, never written. CREATURE and DATA_DIR are
# generated only when unset, and only inside $OUT, which this script owns.
SUPPLIED_CREATURE="${CREATURE:-}"
SUPPLIED_DATA_DIR="${DATA_DIR:-}"
CREATURE="${CREATURE:-$OUT/creature.json}"
DATA_DIR="${DATA_DIR:-$OUT/data}"

resolve() {
  python3 -I -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1"
}

# Directories this script clears or writes. A supplied input equal to, inside
# or above one of them would be overwritten, so it is refused before any write.
OWNED_DIRS=(sweep blocks sweep-score blocks-score corpus-seed data)

refuse_overlap() {
  local label="$1" path real owned
  path="$(resolve "$2")"
  real="$(resolve "$OUT")"
  for owned in "${OWNED_DIRS[@]}"; do
    owned="$real/$owned"
    if [[ "$path" == "$owned" || "$path" == "$owned"/* || "$owned" == "$path"/* ]]; then
      echo "FAIL: $label $2 overlaps $owned, which this run clears or writes" >&2
      echo "      move it, or point OUT elsewhere" >&2
      exit 2
    fi
  done
}

if [[ -n "$SUPPLIED_DATA_DIR" ]]; then
  if [[ ! -d "$SUPPLIED_DATA_DIR" ]] || ! compgen -G "$SUPPLIED_DATA_DIR/*.bin" >/dev/null; then
    echo "FAIL: DATA_DIR $SUPPLIED_DATA_DIR is not a directory holding *.bin record files" >&2
    echo "      a supplied corpus is never generated into or modified; unset DATA_DIR for the synthetic one" >&2
    exit 2
  fi
  refuse_overlap DATA_DIR "$SUPPLIED_DATA_DIR"
fi
if [[ -n "$SUPPLIED_CREATURE" ]]; then
  if [[ ! -s "$SUPPLIED_CREATURE" ]]; then
    echo "FAIL: CREATURE $SUPPLIED_CREATURE is not a non-empty file" >&2
    echo "      a supplied creature is never generated; unset CREATURE for the synthetic one" >&2
    exit 2
  fi
  refuse_overlap CREATURE "$SUPPLIED_CREATURE"
fi

# Only this run's own outputs are cleared.
rm -rf "$OUT/sweep" "$OUT/blocks" "$OUT/sweep-score" "$OUT/blocks-score"
mkdir -p "$OUT"

if [[ -z "$SUPPLIED_DATA_DIR" ]]; then
  # The generator writes four files of 250 records. Copy them round-robin into
  # CORPUS_FILES files so scoring cost is not just process start-up. The
  # directory is rebuilt each run, so an interrupted run never leaves a partial
  # corpus behind.
  rm -rf "$OUT/corpus-seed" "$DATA_DIR"
  "$ROOT/scripts/generate-synthetic-corpus.sh" "$OUT/corpus-seed" \
    '-2.0 * x + 1.0 if i < 5 else 1.0 * x + 0.1'
  mkdir -p "$DATA_DIR"
  for ((n = 0; n < CORPUS_FILES; n++)); do
    cp "$OUT/corpus-seed/$((n % 4)).bin" "$DATA_DIR/$n.bin"
  done
fi

if [[ -z "$SUPPLIED_CREATURE" ]]; then
  python3 -I - "$CREATURE" "$LAYERS" "$WIDTH" <<'PY'
import json
import random
import sys
from pathlib import Path

path, layers, width = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
# Random weights are needed: a symmetric creature hash-conses whole layers into
# one neuron and would overstate how much the cohort can share.
random.seed(225)

neurons = []
synapses = []
previous = ["input-0"]
for layer in range(layers):
    current = [f"h{layer}_{j}" for j in range(width)]
    for uuid in current:
        neurons.append({"type": "hidden", "uuid": uuid, "bias": round(random.uniform(-0.05, 0.05), 6), "squash": "IDENTITY"})
    # Synapses must be sorted by (source position, target position) with
    # input-0 first, or neat-core rejects the creature with SORT_FAILURE.
    for source in previous:
        for target in current:
            weight = round(1.0 / len(previous) * random.uniform(0.5, 1.5), 6)
            synapses.append({"fromUUID": source, "toUUID": target, "weight": weight})
    previous = current
neurons.append({"type": "output", "uuid": "o1", "bias": round(random.uniform(-0.05, 0.05), 6), "squash": "IDENTITY"})
for source in previous:
    weight = round(1.0 / len(previous) * random.uniform(0.5, 1.5), 6)
    synapses.append({"fromUUID": source, "toUUID": "o1", "weight": weight})

path.write_text(json.dumps({
    "semanticVersion": "4.0.0",
    "forwardOnly": True,
    "input": 1,
    "output": 1,
    "neurons": neurons,
    "synapses": synapses,
}))
PY
fi

# Test hook: stop once the inputs are validated and prepared, before the build.
if [[ "${PREPARE_ONLY:-0}" == 1 ]]; then
  exit 0
fi

echo "Building neat_ai_backpropagation (release)..."
(
  cd "$ROOT"
  cargo build -p neat_ai_backpropagation --release
)
BIN="$CARGO_TARGET_DIR/release/neat_ai_backpropagation"

# Wall-clock seconds for one command, as a decimal string on stdout.
timed() {
  local started ended
  started="$(date +%s.%N)"
  "$@" >&2
  ended="$(date +%s.%N)"
  python3 -I -c 'import sys; print(f"{float(sys.argv[2]) - float(sys.argv[1]):.6f}")' "$started" "$ended"
}

echo
echo "=== sweep ==="
SWEEP_SECONDS="$(timed "$BIN" sweep "$CREATURE" "$DATA_DIR" \
  --learning-rate "$LEARNING_RATE" \
  --step-scales "$STEP_SCALES" \
  --skip-mse \
  --output-dir "$OUT/sweep")"

echo
echo "=== blocks ==="
BLOCKS_SECONDS="$(timed "$BIN" blocks "$CREATURE" "$DATA_DIR" \
  --learning-rate "$LEARNING_RATE" \
  --step-scale "$STEP_SCALE" \
  --strategies "$BLOCK_STRATEGIES" \
  --blocks-per-strategy 4 \
  --skip-mse \
  --output-dir "$OUT/blocks")"

# Score one label's candidates three ways and print one JSON object. Arguments
# reach python through argv, never through interpolated source.
score_label() {
  local label="$1" accumulate_seconds="$2"
  python3 -I - "$SCORER" "$DATA_DIR" "$CREATURE" "$OUT/$label/candidates" \
    "$OUT/$label-score" "$label" "$accumulate_seconds" "$REPEATS" <<'PY'
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

scorer, data = sys.argv[1], sys.argv[2]
incumbent, candidates = Path(sys.argv[3]), Path(sys.argv[4])
work, label = Path(sys.argv[5]), sys.argv[6]
accumulate_seconds, repeats = float(sys.argv[7]), int(sys.argv[8])

shutil.rmtree(work, ignore_errors=True)
batch = work / "batch"
batch.mkdir(parents=True)
shutil.copy(incumbent, batch / "incumbent.json")
files = sorted(candidates.glob("*.json"))
if not files:
    sys.exit(f"FAIL: {label}: no candidates under {candidates}")
for f in files:
    shutil.copy(f, batch / f.name)
stems = sorted(p.stem for p in batch.glob("*.json"))


def run(args, expected):
    started = time.perf_counter()
    p = subprocess.run([scorer, *args], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    seconds = time.perf_counter() - started
    if p.returncode:
        sys.exit(f"FAIL: {label}: scorer exited {p.returncode}: {p.stderr[-400:]}")
    # rust_scorer pretty-prints: parse stdout as one whole document.
    doc = json.loads(p.stdout)
    missing = [s for s in expected if s not in doc]
    if missing:
        sys.exit(f"FAIL: {label}: scorer output lacks {missing[:3]}: {p.stderr[-400:]}")
    return {s: doc[s]["score"] for s in expected}, seconds, p.stderr


def median(values):
    return sorted(values)[len(values) // 2]


times = {"standalone": [], "directory": [], "cohort": []}
scores = {}
hosted = ""
for _ in range(repeats):
    total, one_scores = 0.0, {}
    for stem in stems:
        one = work / "one" / stem
        one.mkdir(parents=True, exist_ok=True)
        shutil.copy(batch / f"{stem}.json", one / f"{stem}.json")
        s, seconds, _ = run([str(one), data], [stem])
        total += seconds
        one_scores[stem] = s[stem]
    times["standalone"].append(total)
    scores["standalone"] = one_scores
    scores["directory"], seconds, _ = run([str(batch), data], stems)
    times["directory"].append(seconds)
    scores["cohort"], seconds, err = run(["--cohort", str(batch), data], stems)
    times["cohort"].append(seconds)
    hosted = next((l for l in err.splitlines() if l.startswith("[cohort] hosted")), "")

_, fallback_seconds, err = run(["--cohort", "--cost", "MAE", str(batch), data], stems)
if "[cohort] fallback to directory mode" not in err:
    sys.exit(f"FAIL: {label}: --cost MAE did not report the cohort fallback: {err[-400:]}")


def max_rel(a, b):
    return max(abs(a[k] - b[k]) / max(abs(b[k]), 1e-300) for k in stems)


def ranking(s):
    return sorted(stems, key=lambda k: (s[k], k))


base = scores["standalone"]["incumbent"]
best_delta = max(v - base for k, v in scores["cohort"].items() if k != "incumbent")
medians = {k: median(v) for k, v in times.items()}
parity = {
    "cohort_vs_standalone": max_rel(scores["cohort"], scores["standalone"]),
    "directory_vs_standalone": max_rel(scores["directory"], scores["standalone"]),
    "cohort_vs_directory": max_rel(scores["cohort"], scores["directory"]),
}
gain = max(best_delta, 0.0) * 3600
print(json.dumps({
    "label": label,
    "creatures": len(stems),
    "accumulate_seconds": round(accumulate_seconds, 3),
    "median_seconds": {k: round(v, 4) for k, v in medians.items()},
    "max_relative_difference": parity,
    "same_ranking": ranking(scores["cohort"]) == ranking(scores["standalone"]),
    "cohort_hosted": hosted,
    "fallback_seconds": round(fallback_seconds, 4),
    "best_score_delta": best_delta,
    "gain_per_hour": {k: gain / (accumulate_seconds + v) for k, v in medians.items()},
}, indent=2))
if parity["cohort_vs_standalone"] > 1e-6:
    sys.exit(f"FAIL: {label}: cohort differs from standalone by {parity['cohort_vs_standalone']:.3e} (limit 1e-6)")
PY
}

echo
echo "=== scoring: sweep (dense) ==="
score_label sweep "$SWEEP_SECONDS"
echo
echo "=== scoring: blocks (sparse) ==="
score_label blocks "$BLOCKS_SECONDS"
