#!/usr/bin/env bash
# Tests for the input handling of scripts/run-cohort-scoring-benchmark.sh
# (issue #225 review). A caller-supplied DATA_DIR or CREATURE is read, never
# written: these cases run the script's real preparation step (PREPARE_ONLY=1
# stops it before the cargo build) against corpora whose names and bytes are
# checked afterwards.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"
BENCH="${SCRIPT_DIR}/run-cohort-scoring-benchmark.sh"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

# Any executable passes the scorer check; PREPARE_ONLY stops before it is run.
FAKE_SCORER="$(type -P true)"
# Bypass the cargo-cleanup wrapper: no build happens in these cases.
export NEAT_CARGO_CLEANUP_ROOT="${ROOT}"
export PREPARE_ONLY=1

PASSED=0
FAILED=0

pass() {
  echo "  PASS: $1"
  PASSED=$((PASSED + 1))
}

fail() {
  echo "  FAIL: $1" >&2
  FAILED=$((FAILED + 1))
}

# bench EXPECTED_CODE DESCRIPTION OUT [VAR=VALUE ...]
bench() {
  local expected="$1" description="$2" out="$3"
  shift 3
  local actual=0
  env OUT="${out}" "$@" "${BENCH}" "${FAKE_SCORER}" >"${WORK_DIR}/out.log" 2>&1 || actual=$?
  if [[ "${actual}" -eq "${expected}" ]]; then
    pass "${description}"
  else
    fail "${description} (expected exit ${expected}, got ${actual})"
    sed 's/^/    /' "${WORK_DIR}/out.log" >&2
  fi
}

# A fingerprint of a directory: every file name with its checksum.
fingerprint() {
  (cd "$1" && find . -type f -print0 | sort -z | xargs -0 sha256sum)
}

# unchanged DESCRIPTION DIR BEFORE
unchanged() {
  if [[ "$(fingerprint "$2")" == "$3" ]]; then
    pass "$1"
  else
    fail "$1"
  fi
}

make_corpus() {
  mkdir -p "$1"
  local name
  for name in "${@:2}"; do
    printf 'record-%s' "${name}" >"$1/${name}"
  done
}

CREATURE_FILE="${WORK_DIR}/creature.json"
echo '{"existing":"creature"}' >"${CREATURE_FILE}"

echo "=== run-cohort-scoring-benchmark.sh inputs ==="

echo "--- supplied corpus is never modified ---"
make_corpus "${WORK_DIR}/named" A-2007.bin B-2008.bin
before="$(fingerprint "${WORK_DIR}/named")"
bench 0 "a corpus of named files without 0.bin is accepted" "${WORK_DIR}/out-named" \
  DATA_DIR="${WORK_DIR}/named" CREATURE="${CREATURE_FILE}"
unchanged "named files keep their names and bytes" "${WORK_DIR}/named" "${before}"

make_corpus "${WORK_DIR}/numbered" 1.bin 2.bin
before="$(fingerprint "${WORK_DIR}/numbered")"
bench 0 "a corpus starting at 1.bin is accepted" "${WORK_DIR}/out-numbered" \
  DATA_DIR="${WORK_DIR}/numbered" CREATURE="${CREATURE_FILE}"
unchanged "no synthetic 0.bin is written beside 1.bin" "${WORK_DIR}/numbered" "${before}"

make_corpus "${WORK_DIR}/zero" 0.bin 1.bin
before="$(fingerprint "${WORK_DIR}/zero")"
bench 0 "a corpus holding 0.bin is accepted" "${WORK_DIR}/out-zero" \
  DATA_DIR="${WORK_DIR}/zero" CREATURE="${CREATURE_FILE}"
unchanged "an existing 0.bin keeps its bytes" "${WORK_DIR}/zero" "${before}"

echo "--- unusable supplied input fails without writing ---"
bench 2 "a missing DATA_DIR is refused" "${WORK_DIR}/out-missing" \
  DATA_DIR="${WORK_DIR}/missing" CREATURE="${CREATURE_FILE}"
if [[ -e "${WORK_DIR}/missing" ]]; then
  fail "a missing DATA_DIR was created"
else
  pass "a missing DATA_DIR is not created"
fi

mkdir "${WORK_DIR}/empty"
bench 2 "an empty DATA_DIR is refused" "${WORK_DIR}/out-empty" \
  DATA_DIR="${WORK_DIR}/empty" CREATURE="${CREATURE_FILE}"
if [[ -n "$(ls -A "${WORK_DIR}/empty")" ]]; then
  fail "an empty DATA_DIR was filled with synthetic records"
else
  pass "an empty DATA_DIR gains no synthetic records"
fi

make_corpus "${WORK_DIR}/no-bin" notes.txt
before="$(fingerprint "${WORK_DIR}/no-bin")"
bench 2 "a DATA_DIR without *.bin files is refused" "${WORK_DIR}/out-no-bin" \
  DATA_DIR="${WORK_DIR}/no-bin" CREATURE="${CREATURE_FILE}"
unchanged "a DATA_DIR without *.bin files is left alone" "${WORK_DIR}/no-bin" "${before}"

bench 2 "a missing CREATURE is refused" "${WORK_DIR}/out-no-creature" \
  DATA_DIR="${WORK_DIR}/named" CREATURE="${WORK_DIR}/missing.json"
if [[ -e "${WORK_DIR}/missing.json" ]]; then
  fail "a missing CREATURE was generated"
else
  pass "a missing CREATURE is not generated"
fi

echo "--- supplied input overlapping a cleared directory is refused ---"
OUT_OVERLAP="${WORK_DIR}/out-overlap"
make_corpus "${OUT_OVERLAP}/sweep" 7.bin
before="$(fingerprint "${OUT_OVERLAP}/sweep")"
bench 2 "a DATA_DIR inside OUT/sweep is refused" "${OUT_OVERLAP}" \
  DATA_DIR="${OUT_OVERLAP}/sweep" CREATURE="${CREATURE_FILE}"
unchanged "the overlapping corpus is not cleared" "${OUT_OVERLAP}/sweep" "${before}"

make_corpus "${WORK_DIR}/parent/inner" 5.bin
before="$(fingerprint "${WORK_DIR}/parent")"
bench 2 "a DATA_DIR that contains OUT is refused" "${WORK_DIR}/parent/inner/out" \
  DATA_DIR="${WORK_DIR}/parent/inner" CREATURE="${CREATURE_FILE}"
unchanged "the corpus holding OUT is not written" "${WORK_DIR}/parent" "${before}"

echo "--- the default corpus is script-owned ---"
OUT_DEFAULT="${WORK_DIR}/out-default"
mkdir -p "${OUT_DEFAULT}/data"
touch "${OUT_DEFAULT}/data/stale.bin"
bench 0 "the default run generates its own inputs" "${OUT_DEFAULT}" CORPUS_FILES=6
count="$(find "${OUT_DEFAULT}/data" -name '*.bin' | wc -l)"
if [[ "${count}" -eq 6 && ! -e "${OUT_DEFAULT}/data/stale.bin" && -s "${OUT_DEFAULT}/creature.json" ]]; then
  pass "the default corpus is rebuilt (6 files, stale file gone) with a creature"
else
  fail "the default corpus holds ${count} files or lacks a creature"
fi

echo
echo "Passed: ${PASSED}  Failed: ${FAILED}"
if [[ "${FAILED}" -gt 0 ]]; then
  exit 1
fi
