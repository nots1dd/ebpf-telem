#!/usr/bin/env bash
# run_frontend.sh - start the ebpf-telem web UI (127.0.0.1 only).
#
# Purpose:
#   Single-page web frontend for the telemetry-guided adaptive LLM serving
#   stack. It shows the live hardware state byte, daemon telemetry, warm-pool
#   health, and past benchmark results, and it can launch the guided demo or
#   any benchmark scenario as a subprocess (one run at a time), streaming the
#   run log into the page. A "Recover" button kills stray
#   llama-server/cpu_hog/gpu_burn/daemon/controller processes, removes the
#   shm state byte, and verifies the standard ports are free.
#
# Usage:
#   scripts/run_frontend.sh [--port N]
#
# Flags:
#   --port N    listen port (default 8085; bound to 127.0.0.1 only)
#   -h, --help  show this help
#
# Examples:
#   scripts/run_frontend.sh                 # then open http://127.0.0.1:8085
#   scripts/run_frontend.sh --port 9090
#
# Prerequisites: none beyond the repo itself - the page works (and explains
# itself) with the daemon/controller down. Running demos/benchmarks through
# the UI requires scripts/setup.sh to have been completed (see demo.sh -h).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PORT=8085
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
        --port) PORT="$2"; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

mkdir -p results/web_runs
exec python3 -m web.server --port "$PORT"
