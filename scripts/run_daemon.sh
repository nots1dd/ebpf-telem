#!/usr/bin/env bash
# run_daemon.sh - launch the ebpf-telem daemon with sensible defaults.
#
# Usage:
#   scripts/run_daemon.sh [extra daemon args...]
#
# Defaults (override by passing the corresponding daemon flag):
#   --shm-path       /dev/shm/ebpf-telem-state
#   --telemetry-out  results/telemetry.jsonl
#
# Extra args are forwarded verbatim to daemon/ebpf-telem-daemon (see
# docs/INTERFACES.md section 4 for the full CLI: --cpu-interval-ms,
# --nvml-interval-ms, --config, --no-ebpf, --simulate, --once, --verbose).
#
# Examples:
#   scripts/run_daemon.sh --verbose
#   scripts/run_daemon.sh --simulate sim.txt --once
#
# Prerequisites: daemon built (scripts/setup.sh). For eBPF/perf without root:
#   sudo setcap cap_bpf,cap_perfmon+ep daemon/ebpf-telem-daemon
#
# Flags:
#   -h, --help    show this help.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

for arg in "$@"; do
    case "$arg" in
        -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    esac
done

DAEMON="daemon/ebpf-telem-daemon"
if [ ! -x "$DAEMON" ]; then
    echo "error: $DAEMON not found or not executable." >&2
    echo "run scripts/setup.sh first." >&2
    exit 1
fi

mkdir -p results

# forward defaults only when the caller did not override them
EXTRA=()
case " $* " in *" --shm-path "*) ;; *) EXTRA+=(--shm-path /dev/shm/ebpf-telem-state);; esac
case " $* " in *" --telemetry-out "*) ;; *) EXTRA+=(--telemetry-out results/telemetry.jsonl);; esac

echo "starting: $DAEMON ${EXTRA[*]} $*"
set +e
"$DAEMON" "${EXTRA[@]}" "$@"
rc=$?
set -e

if [ "$rc" -ne 0 ]; then
    echo "daemon exited with code $rc" >&2
    case "$rc" in
        1) ;;  # arg/usage error: daemon already printed why
        *) echo "if the log shows EPERM/EACCES around BPF or perf_event_open," >&2
           echo "grant capabilities once:" >&2
           echo "  sudo setcap cap_bpf,cap_perfmon+ep daemon/ebpf-telem-daemon" >&2
           echo "or run with --no-ebpf for degraded /proc-only telemetry." >&2 ;;
    esac
    exit "$rc"
fi
