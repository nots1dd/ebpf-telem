#!/bin/bash
# Run the llama.cpp adaptive benchmark suite.
#
# Runs benchmarks/llama_cpp_runner.py against a real llama-server. The
# runner simulates the SHM state byte deterministically, so the live
# telemetry daemon must NOT be running: two writers on the same SHM path
# race for the byte and corrupt the adaptive measurements.
#
# Usage:
#   bash scripts/run_llama_cpp_benchmark.sh /path/to/llama-server /path/to/model.gguf \
#       [/path/to/co-tenant-llama-server] [/path/to/co-tenant-model.gguf]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

SERVER="${1:-}"
MODEL="${2:-}"
CO_TENANT_SERVER="${3:-}"
CO_TENANT_MODEL="${4:-$MODEL}"
if [ -z "$SERVER" ] || [ -z "$MODEL" ]; then
    echo "Usage: $0 /path/to/llama-server /path/to/model.gguf [/path/to/co-tenant-server [/path/to/co-tenant-model]]" >&2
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

# The daemon must not be running here -- it writes the same SHM byte the
# runner simulates, racing the forced scenario states. Verify it is not up.
DAEMON="${PROJECT_DIR}/daemon/ebpf-telem-daemon"
if pgrep -f "$DAEMON --shm-path" >/dev/null 2>&1; then
    echo "ERROR: $DAEMON is running. Stop it first (it would race the runner on"
    echo "       the SHM state byte and corrupt adaptive results)." >&2
    exit 1
fi

PYTHON="${PROJECT_DIR}/triton-env/bin/python"
if [ ! -x "$PYTHON" ]; then
    PYTHON=python3
fi

cd "$PROJECT_DIR"
ARGS=(--server "$SERVER" --model "$MODEL" --output "$RESULTS_FILE" --num-iterations 10)
if [ -n "$CO_TENANT_SERVER" ]; then
    ARGS+=(--co-tenant-server "$CO_TENANT_SERVER" --co-tenant-model "$CO_TENANT_MODEL")
    echo "Co-tenant: $CO_TENANT_SERVER"
fi
"$PYTHON" -m benchmarks.llama_cpp_runner "${ARGS[@]}"

echo ""
echo "=== Benchmark complete ==="
echo "Results: $RESULTS_FILE"
