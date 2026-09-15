#!/usr/bin/env bash
# run_controller.sh - launch the Python controller with the project config.
#
# Usage:
#   scripts/run_controller.sh [extra controller args...]
#
# Runs:
#   python3 -m controller.controller --config config/ebpf-telem.toml "$@"
#
# Extra args are forwarded verbatim (see docs/INTERFACES.md section 5:
# --shm-path, --dry-run, --once, -v/--verbose).
#
# Examples:
#   scripts/run_controller.sh -v
#   scripts/run_controller.sh --dry-run
#
# Prerequisites: controller/ package present (parallel component) and
# python3 >= 3.11. The daemon is optional - the controller treats a missing
# shm byte as state 0 (HEALTHY).
#
# Flags:
#   -h, --help    show this help.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

for arg in "$@"; do
    case "$arg" in
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    esac
done

if [ ! -d controller ]; then
    echo "error: controller/ package not found in $REPO_ROOT." >&2
    echo "the controller is built in parallel; once present, re-run this." >&2
    exit 1
fi
if [ ! -f config/ebpf-telem.toml ]; then
    echo "error: config/ebpf-telem.toml not found." >&2
    exit 1
fi

echo "starting: python3 -m controller.controller --config config/ebpf-telem.toml $*"
exec python3 -m controller.controller --config config/ebpf-telem.toml "$@"
