#!/bin/bash
# Run the full benchmark suite
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

OUTPUT_DIR="${PROJECT_DIR}/results"
mkdir -p "$OUTPUT_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_FILE="${OUTPUT_DIR}/benchmark_${TIMESTAMP}.json"
METRICS_DIR="${OUTPUT_DIR}/metrics_${TIMESTAMP}"
mkdir -p "$METRICS_DIR"

echo "=== Adaptive Kernel Benchmark Suite ==="
echo "Results: $RESULTS_FILE"
echo "Metrics: $METRICS_DIR"

# Start daemon in background
echo "Starting telemetry daemon..."
DAEMON="${PROJECT_DIR}/daemon/target/release/ebpf-telem-daemon"
if [ -x "$DAEMON" ]; then
    sudo "$DAEMON" --shm-path /dev/shm/ebpf-telem-state &
    DAEMON_PID=$!
    echo "Daemon PID: $DAEMON_PID"
    sleep 2
else
    echo "WARNING: Daemon not built. Run 'cd daemon && cargo build --release' first."
    DAEMON_PID=""
fi

# Run benchmarks
echo "Running benchmarks..."
cd "$PROJECT_DIR"
source triton-env/bin/activate
python -m benchmarks.run_all --output "$RESULTS_FILE" --num-iterations 200

# Cleanup
if [ -n "$DAEMON_PID" ]; then
    echo "Stopping daemon (PID $DAEMON_PID)..."
    sudo kill "$DAEMON_PID" 2>/dev/null || true
fi

echo "=== Benchmark complete ==="
echo "Results: $RESULTS_FILE"
echo ""
echo "To analyze: python scripts/analyze_results.py $RESULTS_FILE"
