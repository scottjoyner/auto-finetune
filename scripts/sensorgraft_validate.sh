#!/usr/bin/env bash
# sensorgraft_validate.sh — run offline Cargo tests in a SensorGraft snapshot.
#
# Usage:
#   scripts/sensorgraft_validate.sh <snapshot-dir> [log-file]
#
# The snapshot is treated as evidence: it is only read from (apart from
# Cargo's own build artifacts), and the log defaults to this repository's
# logs/ directory rather than the snapshot. Pass a log-file path explicitly,
# or set LOG_FILE, to override. No network access, GPU probing or training
# side effects.
# Exits with Cargo's status so callers can fail closed on validation errors.

set -uo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: scripts/sensorgraft_validate.sh <snapshot-dir> [log-file]
  <snapshot-dir>  directory containing the snapshot's Cargo.toml
  [log-file]      optional output log (or LOG_FILE env var);
                  default: logs/sensorgraft-validate-<name>-<utc>.log
EOF
}

if [[ $# -lt 1 || $# -gt 2 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 2
fi

snapshot_arg=$1
if [[ ! -d "$snapshot_arg" ]]; then
  echo "[sensorgraft-validate] error: snapshot directory not found: $snapshot_arg" >&2
  exit 2
fi
# Resolve to an absolute path so the log records exactly what was tested.
snapshot=$(cd -- "$snapshot_arg" && pwd -P) || {
  echo "[sensorgraft-validate] error: cannot enter snapshot: $snapshot_arg" >&2
  exit 2
}
if [[ ! -f "$snapshot/Cargo.toml" ]]; then
  echo "[sensorgraft-validate] error: no Cargo.toml in snapshot: $snapshot" >&2
  exit 2
fi

# Cargo must be present before any run or log side effects.
if ! command -v cargo >/dev/null 2>&1; then
  echo "[sensorgraft-validate] error: cargo not found on PATH (add ~/.cargo/bin or install Rust)" >&2
  exit 127
fi
if ! cargo_version=$(cargo --version 2>&1); then
  echo "[sensorgraft-validate] error: cargo is not runnable: $cargo_version" >&2
  exit 127
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
stamp=$(date -u +%Y%m%dT%H%M%SZ)
if [[ $# -eq 2 && -n "$2" ]]; then
  log=$2
elif [[ -n "${LOG_FILE:-}" ]]; then
  log=$LOG_FILE
else
  log_dir="$repo_root/logs"
  if ! mkdir -p "$log_dir" 2>/dev/null || [[ ! -d "$log_dir" || ! -w "$log_dir" ]]; then
    log_dir="${TMPDIR:-/tmp}"
  fi
  log="$log_dir/sensorgraft-validate-$(basename -- "$snapshot")-$stamp.log"
fi

if [[ -d "$log" ]]; then
  echo "[sensorgraft-validate] error: log path is a directory: $log" >&2
  exit 2
fi
log_dir=$(dirname -- "$log")
if ! mkdir -p "$log_dir" 2>/dev/null || ! touch "$log" 2>/dev/null; then
  echo "[sensorgraft-validate] error: cannot write log: $log" >&2
  exit 2
fi
log=$(cd -- "$log_dir" && pwd -P)/$(basename -- "$log")

{
  echo "=== SensorGraft offline validation ==="
  echo "started_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "snapshot: $snapshot"
  echo "cargo: $(command -v cargo)"
  echo "cargo_version: $cargo_version"
  echo "command: cargo test --offline"
  echo "--- cargo output ---"
} >> "$log"

echo "[sensorgraft-validate] snapshot=$snapshot log=$log"
# pipefail keeps PIPESTATUS[0] meaningful even if tee fails; no set -e here
# so the Cargo status can be recorded and returned to the caller.
(cd -- "$snapshot" && cargo test --offline) 2>&1 | tee -a "$log"
status=${PIPESTATUS[0]}

{
  echo "--- end cargo output ---"
  echo "finished_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if [[ $status -eq 0 ]]; then
    echo "RESULT: PASS"
  else
    echo "RESULT: FAIL (cargo exit $status)"
  fi
} >> "$log"

if [[ $status -eq 0 ]]; then
  echo "[sensorgraft-validate] PASS snapshot=$snapshot log=$log"
else
  echo "[sensorgraft-validate] FAIL (cargo exit $status) snapshot=$snapshot log=$log" >&2
fi
exit "$status"
