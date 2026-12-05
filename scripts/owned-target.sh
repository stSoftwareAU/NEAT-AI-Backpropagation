#!/usr/bin/env bash
# Build the CLI for a run script and reclaim the checkout's own Cargo output
# (issue #222).
#
# Sourced by scripts/run-*.sh; it is never executed. It builds the
# `neat_ai_backpropagation` release binary, copies it into a private
# `mktemp -d` directory and sets `BIN` to that copy. It then reclaims the
# checkout's own `<root>/target`: straight after a successful build, and from
# an EXIT trap after a failed or interrupted one. A run that cannot reach its
# trap (SIGKILL, power loss) leaves `target/`; the next run's build reuses it as
# its incremental cache and reclaims it when that build finishes. The removal
# itself is runlib.sh's `_runlib_remove_target`, which measures, removes and
# logs `[crate] removed <dir> (freed N bytes)`.

# shellcheck source=scripts/runlib.sh
source "$(dirname "${BASH_SOURCE[0]}")/runlib.sh"

OWNED_TARGET_CRATE="neat_ai_backpropagation"
_OWNED_TARGET_ROOT=""
_OWNED_TARGET_DIR=""
_OWNED_TARGET_BIN_DIR=""
_OWNED_TARGET_RECLAIMED=0
_OWNED_TARGET_PROTECTED=()

# One line on stderr, prefixed with the crate name as runlib.sh's messages are.
_owned_target_log() {
  printf '[%s] %s\n' "$OWNED_TARGET_CRATE" "$*" >&2
}

# Prints cargo's `target_directory` for the workspace at ROOT. Cargo resolves it
# from CARGO_TARGET_DIR and `[build] target-dir`, so this is the directory cargo
# will really write to. Fails loud when python3 is missing, cargo metadata
# fails or the value is empty.
owned_target_dir() {
  local root="$1" metadata dir
  command -v python3 >/dev/null 2>&1 ||
    _runlib_die "cannot read cargo's target directory for $root: python3 not found"
  metadata="$(cd "$root" && cargo metadata --no-deps --format-version 1)" ||
    _runlib_die "cargo metadata failed in $root; cannot resolve its target directory"
  dir="$(printf '%s' "$metadata" |
    python3 -I -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')" ||
    _runlib_die "could not read target_directory from cargo metadata for $root"
  [[ -n "$dir" ]] || _runlib_die "cargo metadata gave an empty target directory for $root"
  printf '%s\n' "$dir"
}

# Probes the cargo lock files under TARGET_DIR. Cargo's build lock is flock(2)
# on a `.cargo-*lock` file in target/release/ (observed with cargo 1.99), so a
# non-blocking flock succeeds only when no live build holds it. Prints the first
# held path and returns 3; returns 0 when none is held; any other status means
# the check itself failed. Only the first two levels below TARGET_DIR are
# walked (target/release/ and target/<triple>/release/): target trees are huge.
owned_target_held_lock() {
  local dir="$1"
  python3 -I - "$dir" <<'PY'
import fcntl
import os
import sys

root = sys.argv[1]
top_depth = root.rstrip(os.sep).count(os.sep)

for dirpath, dirnames, filenames in os.walk(root):
    depth = dirpath.rstrip(os.sep).count(os.sep) - top_depth
    if depth >= 2:
        dirnames[:] = []  # files at depth 2 are read; nothing deeper is walked
    for name in filenames:
        if not (name.startswith(".cargo-") and name.endswith("lock")):
            continue
        path = os.path.join(dirpath, name)
        if os.path.islink(path) or not os.path.isfile(path):
            continue
        fd = None
        try:
            fd = os.open(path, os.O_RDONLY)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        except BlockingIOError:
            print(path)
            sys.exit(3)
        except OSError as err:
            print(f"cannot probe {path}: {err}", file=sys.stderr)
            sys.exit(4)
        finally:
            if fd is not None:
                os.close(fd)
PY
}

# Decides, logs and, when nothing says to keep it, removes TARGET_DIR. ROOT is
# the checkout; the PROTECTED_PATH arguments are paths this run must not lose.
# Each branch that keeps the directory logs one line saying why and returns 0.
owned_target_reclaim() {
  local root="$1" dir="$2" resolved_root resolved_target protected
  local resolved_protected parent held rc
  shift 2

  if [[ ! -d "$dir" ]]; then
    _owned_target_log "nothing to reclaim: no $dir"
    return 0
  fi
  if ! resolved_root="$(cd "$root" 2>/dev/null && pwd -P)"; then
    _owned_target_log "kept $dir (cannot resolve the checkout $root)"
    return 0
  fi
  if ! resolved_target="$(cd "$dir" 2>/dev/null && pwd -P)"; then
    _owned_target_log "kept $dir (cannot resolve it)"
    return 0
  fi
  if [[ "$resolved_target" != "$resolved_root/target" ]]; then
    _owned_target_log "kept $resolved_target (caller-provided or shared target directory; only $resolved_root/target is owned by this checkout)"
    return 0
  fi

  for protected in "$@"; do
    [[ -n "$protected" && -e "$protected" ]] || continue
    if [[ -d "$protected" ]]; then
      resolved_protected="$(cd "$protected" 2>/dev/null && pwd -P)" || resolved_protected=""
    else
      parent="$(cd "$(dirname "$protected")" 2>/dev/null && pwd -P)" || parent=""
      resolved_protected="${parent:+$parent/$(basename "$protected")}"
    fi
    if [[ -z "$resolved_protected" ]]; then
      _owned_target_log "kept $resolved_target (cannot resolve $protected, which this run must not lose)"
      return 0
    fi
    if [[ "$resolved_protected" == "$resolved_target" || "$resolved_protected" == "$resolved_target"/* ]]; then
      _owned_target_log "kept $resolved_target (it holds $resolved_protected, which this run must not lose)"
      return 0
    fi
  done

  if ! command -v python3 >/dev/null 2>&1; then
    _owned_target_log "kept $resolved_target (cannot check for an active cargo build: python3 not found)"
    return 0
  fi
  if held="$(owned_target_held_lock "$resolved_target")"; then
    : # the probe ran and no cargo lock is held
  else
    rc=$?
    if [[ "$rc" -eq 3 ]]; then
      _owned_target_log "kept $resolved_target (an active cargo build holds $held)"
    else
      _owned_target_log "kept $resolved_target (the active-build check failed with status $rc)"
    fi
    return 0
  fi

  # SIMPLE-ON-PURPOSE: probe-then-remove leaves a short window in which a cargo started after the probe loses its target — upgrade when two builds of one checkout routinely start within the same second
  _runlib_remove_target "$OWNED_TARGET_CRATE" "$resolved_target" "$resolved_root"
  return 0
}

# EXIT trap: reclaims unless the success path already did, removes the private
# binary copy and exits with the run's own status.
_owned_target_on_exit() {
  local rc=$?
  if [[ "$_OWNED_TARGET_RECLAIMED" -eq 0 && -n "$_OWNED_TARGET_DIR" ]]; then
    _OWNED_TARGET_RECLAIMED=1
    owned_target_reclaim "$_OWNED_TARGET_ROOT" "$_OWNED_TARGET_DIR" \
      ${_OWNED_TARGET_PROTECTED[@]+"${_OWNED_TARGET_PROTECTED[@]}"}
  fi
  [[ -z "$_OWNED_TARGET_BIN_DIR" ]] || rm -rf "$_OWNED_TARGET_BIN_DIR"
  exit "$rc"
}

# The entry point run scripts call: `owned_target_build ROOT [PROTECTED_PATH...]`.
# It builds the CLI, sets BIN to a private copy of the binary and reclaims the
# checkout's target/ (see the header). The run scripts own no EXIT, INT or TERM
# trap of their own; this function installs them.
owned_target_build() {
  local root="$1" build_rc=0 built
  shift
  _OWNED_TARGET_ROOT="$root"
  _OWNED_TARGET_PROTECTED=("$@")
  trap _owned_target_on_exit EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  _OWNED_TARGET_DIR="$(owned_target_dir "$root")" || exit 1
  echo "Building ${OWNED_TARGET_CRATE} (release)..."
  (cd "$root" && cargo build -p "$OWNED_TARGET_CRATE" --release) || build_rc=$?
  if [[ "$build_rc" -ne 0 ]]; then
    exit "$build_rc"
  fi

  built="$_OWNED_TARGET_DIR/release/$OWNED_TARGET_CRATE"
  if [[ ! -f "$built" ]]; then
    _runlib_die "cargo build succeeded but left no binary at $built"
  fi
  _OWNED_TARGET_BIN_DIR="$(mktemp -d)"
  cp -p "$built" "$_OWNED_TARGET_BIN_DIR/$OWNED_TARGET_CRATE"
  # BIN is read by the run script that sources this file, not by this file.
  # shellcheck disable=SC2034
  BIN="$_OWNED_TARGET_BIN_DIR/$OWNED_TARGET_CRATE"

  _OWNED_TARGET_RECLAIMED=1
  owned_target_reclaim "$root" "$_OWNED_TARGET_DIR" \
    ${_OWNED_TARGET_PROTECTED[@]+"${_OWNED_TARGET_PROTECTED[@]}"}
}
