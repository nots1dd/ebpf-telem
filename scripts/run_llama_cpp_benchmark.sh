#!/bin/bash
# Run the llama.cpp adaptive benchmark suite with the telemetry daemon.
#
# Starts the daemon (which writes the SHM state byte), runs
# benchmarks/llama_cpp_runner.py against a real llama-server, then stops
# the daemon.
#
# Usage:
#   bash scripts/run_llama_cpp_benchmark.sh /path/to/llama-server /path/to/model.gguf
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

SERVER="${1:-}"
MODEL="${2:-}"
if [ -z "$SERVER" ] || [ -z "$MODEL" ]; then
    echo "Usage: $0 /path/to/llama-server /path/to/model.gguf" >&2
    exit 1
fi
if [ ! -x "$SERVER" ]; then
    echo "ERROR: llama-server not executable: $SERVER" >&2
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "ERROR: model not found: $MODEL" >&2
    exit 1
fi

OUTPUT_DIR="${PROJECT_DIR}/results"
mkdir -p "$OUTPUT_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_FILE="${OUTPUT_DIR}/llamacpp_benchmark_${TIMESTAMP}.json"

echo "=== llama.cpp Adaptive Benchmark ==="
echo "Server: $SERVER"
echo "Model:  $MODEL"
echo "Results: $RESULTS_FILE"

# Start the telemetry daemon so the SHM state byte is live.
DAEMON="${PROJECT_DIR}/daemon/ebpf-telem-daemon"
DAEMON_PID=""
if [ -x "$DAEMON" ]; then
    echo "Starting telemetry daemon..."
    "$DAEMON" --shm-path /dev/shm/ebpf-telem-state &
    DAEMON_PID=$!
    sleep 2
else
    echo "WARNING: daemon not built (cd daemon && make); running benchmark with"
    echo "         simulated SHM state instead."
fi

cleanup() {
    if [ -n "$DAEMON_PID" ]; then
        kill "$DAEMON_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

PYTHON="${PROJECT_DIR}/triton-env/bin/python"
if [ ! -x "$PYTHON" ]; then
    PYTHON=python3
fi

cd "$PROJECT_DIR"
"$PYTHON" -m benchmarks.llama_cpp_runner \
    --server "$SERVER" \
    --model "$MODEL" \
    --output "$RESULTS_FILE" \
    --num-iterations 10

echo ""
echo "=== Benchmark complete ==="
echo "Results: $RESULTS_FILE"
