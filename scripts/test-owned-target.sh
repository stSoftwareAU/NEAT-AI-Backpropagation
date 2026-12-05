#!/usr/bin/env bash
# Hermetic tests for scripts/owned-target.sh (Issue #222).
#
# Each case builds a fixture checkout under WORK_DIR and runs a driver script in
# its own bash process: the driver sources owned-target.sh, calls
# owned_target_build and runs the private copy of the binary it sets as BIN.
# A cargo shim on PATH stands in for cargo for the two commands the helper runs
# (metadata and build); any other cargo command fails loud with UNEXPECTED. The
# last cases run real cargo on a tiny crate.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OWNED_TARGET_LIB="${SCRIPT_DIR}/owned-target.sh"
WORK_DIR="$(mktemp -d)"
# Canonical, so assertions compare against pwd -P paths (macOS /tmp is a link).
WORK_DIR="$(cd "${WORK_DIR}" && pwd -P)"
trap 'rm -rf "${WORK_DIR}"' EXIT
REAL_PATH="${PATH}"
CRATE="neat_ai_backpropagation"

PASSED=0
FAILED=0

if [[ ! -f "${OWNED_TARGET_LIB}" ]]; then
  echo "FAIL: owned-target.sh not found: ${OWNED_TARGET_LIB}" >&2
  exit 2
fi

assert_eq() {
  local desc="$1" expected="$2" actual="$3"
  if [[ "${expected}" == "${actual}" ]]; then
    echo "  PASS: ${desc}"
    PASSED=$((PASSED + 1))
  else
    echo "  FAIL: ${desc}"
    echo "    expected: '${expected}'"
    echo "    actual:   '${actual}'"
    FAILED=$((FAILED + 1))
  fi
}

# assert_ok DESC CMD...: passes when CMD succeeds.
assert_ok() {
  local desc="$1"
  shift
  if "$@"; then
    echo "  PASS: ${desc}"
    PASSED=$((PASSED + 1))
  else
    echo "  FAIL: ${desc}"
    FAILED=$((FAILED + 1))
  fi
}

# assert_fails DESC CMD...: passes when CMD fails.
assert_fails() {
  local desc="$1"
  shift
  if "$@"; then
    echo "  FAIL: ${desc}"
    FAILED=$((FAILED + 1))
  else
    echo "  PASS: ${desc}"
    PASSED=$((PASSED + 1))
  fi
}

# has_line TEXT STRING: STRING holds a line equal to TEXT.
has_line() {
  grep -qxF -- "$1" <<<"$2"
}

# removed_line CASE_DIR TARGET_DIR: stderr has the runlib removal line.
removed_line() {
  grep -Eq "^\[${CRATE}\] removed $2 \(freed [0-9]+ bytes\)$" "$1/stderr"
}

# kept_line CASE_DIR TEXT: stderr has TEXT, as a fixed string.
kept_line() {
  grep -qF -- "$2" "$1/stderr"
}

# bin_dir_gone PATH: the private directory holding PATH no longer exists.
bin_dir_gone() {
  [[ -n "$1" && ! -e "${1%/*}" ]]
}

# resolved DIR: DIR as pwd -P sees it.
resolved() {
  (cd "$1" && pwd -P)
}

# make_fixture CASE_DIR: a checkout, and a CARGO_HOME holding an installed
# executable that no case may touch.
make_fixture() {
  mkdir -p "$1/checkout" "$1/cargo-home/bin"
  printf 'installed\n' >"$1/cargo-home/bin/${CRATE}"
  chmod +x "$1/cargo-home/bin/${CRATE}"
}

# The cargo stand-in. Its build writes the three lock files (unheld), a bulk
# file and an executable that prints `ran`.
mkdir -p "${WORK_DIR}/shim"
cat >"${WORK_DIR}/shim/cargo" <<'SHIM'
#!/usr/bin/env bash
# cargo stand-in for scripts/test-owned-target.sh.
set -euo pipefail
case "$*" in
  "metadata --no-deps --format-version 1")
    printf '{"packages":[],"target_directory":"%s"}\n' "${SHIM_TARGET_DIR}"
    ;;
  "build -p neat_ai_backpropagation --release")
    release="${SHIM_TARGET_DIR}/release"
    mkdir -p "${release}/deps"
    : >"${release}/.cargo-lock"
    : >"${release}/.cargo-build-lock"
    : >"${release}/.cargo-artifact-lock"
    head -c 65536 /dev/zero >"${release}/deps/bulk.rlib"
    printf '#!/usr/bin/env bash\necho ran\n' >"${release}/neat_ai_backpropagation"
    chmod +x "${release}/neat_ai_backpropagation"
    if [[ "${SHIM_SIGNAL:-0}" == "1" ]]; then
      kill -TERM "${DRIVER_PID}"
    fi
    exit "${SHIM_BUILD_EXIT:-0}"
    ;;
  *)
    echo "UNEXPECTED cargo $*" >&2
    exit 99
    ;;
esac
SHIM
chmod +x "${WORK_DIR}/shim/cargo"

# The driver runs the helper the way a run script does.
DRIVER="${WORK_DIR}/driver.sh"
cat >"${DRIVER}" <<'DRIVER_SH'
#!/usr/bin/env bash
# Sources the helper, builds through it, then runs the BIN it sets.
set -euo pipefail
export DRIVER_PID=$$
source "${OWNED_TARGET_LIB}"
owned_target_build "${FIXTURE}" "$@"
"${BIN}"
printf 'BIN=%s\n' "${BIN}"
DRIVER_SH

# Wraps the driver in a process holding flock(LOCK_EX) on argv[1] for its whole
# run, which is what a live cargo build looks like to the helper.
HOLD_PY='import fcntl, os, subprocess, sys
fd = os.open(sys.argv[1], os.O_RDWR)
fcntl.flock(fd, fcntl.LOCK_EX)
sys.exit(subprocess.call(sys.argv[2:]))'
HOLD_LOCK=""

# run_driver CASE_DIR SHIM_TARGET_DIR SHIM_BUILD_EXIT SHIM_SIGNAL [PROTECTED...]
# Runs the driver against CASE_DIR/checkout with the shim on PATH and CARGO_TARGET_DIR
# unset. Sets RC and OUT; stderr is left in CASE_DIR/stderr.
run_driver() {
  local case_dir="$1" target="$2" build_exit="$3" signal="$4"
  shift 4
  local launch=(bash "${DRIVER}")
  if [[ -n "${HOLD_LOCK}" ]]; then
    launch=(python3 -I -c "${HOLD_PY}" "${HOLD_LOCK}" bash "${DRIVER}")
  fi
  RC=0
  OUT="$(env -u CARGO_TARGET_DIR \
    FIXTURE="${case_dir}/checkout" \
    OWNED_TARGET_LIB="${OWNED_TARGET_LIB}" \
    CARGO_HOME="${case_dir}/cargo-home" \
    PATH="${WORK_DIR}/shim:${REAL_PATH}" \
    SHIM_TARGET_DIR="${target}" \
    SHIM_BUILD_EXIT="${build_exit}" \
    SHIM_SIGNAL="${signal}" \
    "${launch[@]}" "$@" 2>"${case_dir}/stderr")" || RC=$?
}

echo "=== a: a successful build reclaims target/ and keeps what must survive ==="
A="${WORK_DIR}/a"
make_fixture "${A}"
RES_A="$(resolved "${A}/checkout")"
mkdir -p "${A}/checkout/.backprop/out"
printf 'result\n' >"${A}/checkout/.backprop/out/result.json"
run_driver "${A}" "${RES_A}/target" 0 0 "${A}/checkout/.backprop/out"
BIN_A="$(sed -n 's/^BIN=//p' <<<"${OUT}")"
assert_eq "a: exit 0" "0" "${RC}"
assert_ok "a: the copied binary ran" has_line ran "${OUT}"
assert_ok "a: target/ is removed after a successful build" test ! -e "${RES_A}/target"
assert_ok "a: the removal logs the freed bytes" removed_line "${A}" "${RES_A}/target"
assert_ok "a: the private BIN directory is gone after exit" bin_dir_gone "${BIN_A}"
assert_ok "a: a protected path outside target/ does not block the reclaim" test -f "${A}/checkout/.backprop/out/result.json"
assert_eq "a: CARGO_HOME's installed binary is unchanged" "installed" \
  "$(cat "${A}/cargo-home/bin/${CRATE}")"
assert_ok "a: CARGO_HOME's installed binary is still executable" test -x "${A}/cargo-home/bin/${CRATE}"

echo ""
echo "=== b: a failed build still reclaims target/ and keeps its exit status ==="
B="${WORK_DIR}/b"
make_fixture "${B}"
RES_B="$(resolved "${B}/checkout")"
run_driver "${B}" "${RES_B}/target" 101 0
assert_eq "b: exit status is the build's" "101" "${RC}"
assert_ok "b: target/ is removed after a failed build" test ! -e "${RES_B}/target"
assert_ok "b: the removal logs the freed bytes" removed_line "${B}" "${RES_B}/target"
assert_fails "b: the binary is never run" has_line ran "${OUT}"

echo ""
echo "=== c: an interrupted build reclaims target/ and exits 143 ==="
C="${WORK_DIR}/c"
make_fixture "${C}"
RES_C="$(resolved "${C}/checkout")"
run_driver "${C}" "${RES_C}/target" 0 1
assert_eq "c: exit status is 143 (TERM)" "143" "${RC}"
assert_ok "c: target/ is removed after an interrupt" test ! -e "${RES_C}/target"
assert_ok "c: the removal logs the freed bytes" removed_line "${C}" "${RES_C}/target"
assert_fails "c: the binary is never run" has_line ran "${OUT}"

echo ""
echo "=== d: the run after a hard kill reclaims the target it reused ==="
D="${WORK_DIR}/d"
make_fixture "${D}"
RES_D="$(resolved "${D}/checkout")"
mkdir -p "${D}/checkout/target/release"
printf 'stale\n' >"${D}/checkout/target/release/stale-from-killed-run"
: >"${D}/checkout/target/release/.cargo-lock"
run_driver "${D}" "${RES_D}/target" 0 0
assert_eq "d: exit 0" "0" "${RC}"
assert_ok "d: the stale file from the killed run is gone with target/" test ! -e "${RES_D}/target/release/stale-from-killed-run"
assert_ok "d: target/ is removed" test ! -e "${RES_D}/target"

echo ""
echo "=== e: a caller-provided target outside the checkout is kept ==="
E="${WORK_DIR}/e"
make_fixture "${E}"
RES_E="$(resolved "${E}/checkout")"
run_driver "${E}" "${E}/shared-target" 0 0
assert_eq "e: exit 0" "0" "${RC}"
assert_ok "e: the binary ran" has_line ran "${OUT}"
assert_ok "e: the shared target and its binary survive" test -x "${E}/shared-target/release/${CRATE}"
assert_ok "e: the keep reason is logged" kept_line "${E}" \
  "kept ${E}/shared-target (caller-provided or shared target directory"
assert_fails "e: nothing is removed" removed_line "${E}" "${E}/shared-target"
assert_ok "e: no checkout target/ was created" test ! -e "${RES_E}/target"

echo ""
echo "=== e2: a target inside the checkout but not target/ is kept ==="
E2="${WORK_DIR}/e2"
make_fixture "${E2}"
RES_E2="$(resolved "${E2}/checkout")"
run_driver "${E2}" "${RES_E2}/custom-target" 0 0
assert_eq "e2: exit 0" "0" "${RC}"
assert_ok "e2: the binary ran" has_line ran "${OUT}"
assert_ok "e2: the custom target survives" test -x "${E2}/checkout/custom-target/release/${CRATE}"
assert_ok "e2: the keep reason is logged" kept_line "${E2}" \
  "kept ${RES_E2}/custom-target (caller-provided or shared target directory"

echo ""
echo "=== f: a live cargo build holding its lock keeps target/ ==="
F="${WORK_DIR}/f"
make_fixture "${F}"
RES_F="$(resolved "${F}/checkout")"
mkdir -p "${F}/checkout/target/release"
: >"${F}/checkout/target/release/.cargo-lock"
HOLD_LOCK="${F}/checkout/target/release/.cargo-lock"
run_driver "${F}" "${RES_F}/target" 0 0
HOLD_LOCK=""
assert_eq "f: exit 0" "0" "${RC}"
assert_ok "f: the binary ran" has_line ran "${OUT}"
assert_ok "f: target/ survives while the lock is held" test -d "${RES_F}/target"
assert_ok "f: the keep reason names the held lock" kept_line "${F}" \
  "kept ${RES_F}/target (an active cargo build holds ${RES_F}/target/release/.cargo-lock)"

echo ""
echo "=== g: a protected path inside target/ keeps target/ and its contents ==="
G="${WORK_DIR}/g"
make_fixture "${G}"
RES_G="$(resolved "${G}/checkout")"
mkdir -p "${G}/checkout/target/out"
printf 'keep\n' >"${G}/checkout/target/out/keep.txt"
run_driver "${G}" "${RES_G}/target" 0 0 "${G}/checkout/target/out"
assert_eq "g: exit 0" "0" "${RC}"
assert_ok "g: the binary ran" has_line ran "${OUT}"
assert_ok "g: target/ is kept" test -d "${RES_G}/target"
assert_eq "g: the protected file survives" "keep" "$(cat "${G}/checkout/target/out/keep.txt")"
assert_ok "g: the keep reason names the protected path" kept_line "${G}" \
  "kept ${RES_G}/target (it holds ${RES_G}/target/out, which this run must not lose)"

echo ""
echo "=== h: real cargo on a tiny crate ==="
if ! command -v cargo >/dev/null 2>&1; then
  echo "  SKIP: cargo is not installed; the real-cargo cases need it"
else
  make_real_crate() {
    mkdir -p "$1/checkout/src"
    cat >"$1/checkout/Cargo.toml" <<'TOML'
[package]
name = "neat_ai_backpropagation"
version = "0.0.0"
edition = "2021"
publish = false
TOML
    printf 'fn main() {\n    println!("real-ran");\n}\n' >"$1/checkout/src/main.rs"
  }

  H="${WORK_DIR}/h"
  make_real_crate "${H}"
  RES_H="$(resolved "${H}/checkout")"
  RC=0
  OUT="$(env -u CARGO_TARGET_DIR \
    FIXTURE="${H}/checkout" \
    OWNED_TARGET_LIB="${OWNED_TARGET_LIB}" \
    PATH="${REAL_PATH}" \
    bash "${DRIVER}" 2>"${H}/stderr")" || RC=$?
  assert_eq "h: exit 0" "0" "${RC}"
  assert_ok "h: the real binary ran" has_line real-ran "${OUT}"
  assert_ok "h: target/ is removed after a real build" test ! -e "${RES_H}/target"
  assert_ok "h: the removal logs the freed bytes" removed_line "${H}" "${RES_H}/target"

  echo ""
  echo "=== h2: real cargo with a shared CARGO_TARGET_DIR keeps it ==="
  H2="${WORK_DIR}/h2"
  make_real_crate "${H2}"
  RES_H2="$(resolved "${H2}/checkout")"
  SHARED_H2="${WORK_DIR}/real-shared"
  RC=0
  OUT="$(env CARGO_TARGET_DIR="${SHARED_H2}" \
    FIXTURE="${H2}/checkout" \
    OWNED_TARGET_LIB="${OWNED_TARGET_LIB}" \
    PATH="${REAL_PATH}" \
    bash "${DRIVER}" 2>"${H2}/stderr")" || RC=$?
  assert_eq "h2: exit 0" "0" "${RC}"
  assert_ok "h2: the real binary ran" has_line real-ran "${OUT}"
  assert_ok "h2: the shared target survives" test -x "${SHARED_H2}/release/${CRATE}"
  assert_ok "h2: the keep reason is logged" kept_line "${H2}" \
    "kept ${SHARED_H2} (caller-provided or shared target directory"
  assert_ok "h2: no checkout target/ was created" test ! -e "${RES_H2}/target"
fi

echo ""
echo "=== summary: ${PASSED} passed, ${FAILED} failed ==="
[[ "${FAILED}" -eq 0 ]]
