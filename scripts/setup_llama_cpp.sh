#!/bin/bash
# Build llama.cpp for use with the ebpf-telem llama.cpp controller/benchmarks.
#
# Builds `llama-server` with CUDA support when nvcc is available, otherwise
# falls back to a CPU-only build (which is exactly the point -- llama.cpp runs
# on constrained systems that vLLM cannot). Requires a checkout of llama.cpp;
# set LLAMA_CPP_DIR to reuse an existing one, otherwise it is cloned.
#
# Usage:
#   bash scripts/setup_llama_cpp.sh [--model-url <url>] [--dir <target>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-${PROJECT_DIR}/llama.cpp}"
MODEL_URL=""
TARGET_DIR="${PROJECT_DIR}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-url)
            MODEL_URL="$2"
            shift 2
            ;;
        --dir)
            TARGET_DIR="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

check_tool() {
    if ! command -v "$1" &>/dev/null; then
        echo "ERROR: $1 not found. Install with: $2"
        exit 1
    fi
}

check_tool cmake "sudo apt install cmake"
check_tool git "sudo apt install git"
check_tool curl "sudo apt install curl"

echo "=== llama.cpp build ==="
echo "Source: $LLAMA_CPP_DIR"

if [ ! -d "$LLAMA_CPP_DIR" ]; then
    echo "Cloning llama.cpp..."
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
else
    echo "Using existing checkout at $LLAMA_CPP_DIR"
fi

BUILD_DIR="$LLAMA_CPP_DIR/build"

CUDA_FLAG=OFF
if command -v nvcc &>/dev/null; then
    CUDA_FLAG=ON
    echo "nvcc found -- building with CUDA support"
else
    echo "nvcc NOT found -- building CPU-only (fine for constrained systems)"
fi

cmake -S "$LLAMA_CPP_DIR" -B "$BUILD_DIR" -DLLAMA_CUDA="$CUDA_FLAG" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --config Release -j "$(nproc)"

SERVER="$BUILD_DIR/bin/llama-server"
echo ""
echo "=== llama-server built: $SERVER ==="
echo "Verify it works:"
echo "  $SERVER -m /path/to/model.gguf --host 127.0.0.1 --port 8080"

if [ -n "$MODEL_URL" ]; then
    MODEL_NAME="$(basename "$MODEL_URL")"
    MODEL_PATH="$TARGET_DIR/$MODEL_NAME"
    echo "Downloading model to $MODEL_PATH ..."
    curl -L -o "$MODEL_PATH" "$MODEL_URL"
    echo "Model saved: $MODEL_PATH"
else
    echo ""
    echo "No --model-url given. Get a small GGUF model (e.g. TinyLlama, Phi-3-mini,"
    echo "Qwen2-0.5B) from Hugging Face, then run the adaptive benchmark:"
    echo "  python -m benchmarks.llama_cpp_runner --server $SERVER --model /path/to/model.gguf"
fi
