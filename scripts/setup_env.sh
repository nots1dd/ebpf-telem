#!/bin/bash
# Setup development environment for ebpf-telem
set -euo pipefail

echo "=== eBPF Telemetry Development Setup ==="

# Check for required tools
check_tool() {
    if ! command -v "$1" &>/dev/null; then
        echo "ERROR: $1 not found. Install with: $2"
        exit 1
    fi
}

check_tool clang "sudo apt install clang"
check_tool bpftool "sudo apt install linux-tools-common linux-tools-$(uname -r)"
check_tool make "sudo apt install make"
check_tool cc "sudo apt install build-essential"

echo "Checking libbpf..."
if ! pkg-config --exists libbpf 2>/dev/null; then
    echo "Installing libbpf-dev..."
    sudo apt install -y libbpf-dev libelf-dev zlib1g-dev
fi

echo "Checking CUDA..."
if ! command -v nvcc &>/dev/null; then
    echo "WARNING: nvcc not found. Install CUDA Toolkit."
fi

echo "Setting up Python virtual environment..."
python3 -m venv triton-env
source triton-env/bin/activate
pip install --upgrade pip
pip install torch triton nvidia-ml-py

echo "Building eBPF programs..."
cd ebpf && make && cd ..

echo "Building daemon..."
cd daemon && make && cd ..

echo ""
echo "=== Building llama.cpp (adaptive inference runtime) ==="
echo "llama.cpp replaces vLLM as the inference runtime. Its llama-server binary"
echo "is required by the controller and the llama.cpp benchmark suite."
if command -v cmake &>/dev/null; then
    echo "Run: bash scripts/setup_llama_cpp.sh"
    echo "     (set --model-url <gguf-url> to also download a model)"
else
    echo "cmake not found. Install it (sudo apt install cmake git curl), then run:"
    echo "  bash scripts/setup_llama_cpp.sh"
fi

echo ""
echo "=== Setup complete ==="
echo "Run: sudo setcap cap_perfmon,cap_bpf=ep ./daemon/ebpf-telem-daemon"
echo "Then: ./daemon/ebpf-telem-daemon --shm-path /dev/shm/ebpf-telem-state"
echo ""
echo "The triton-env (torch/triton) above is only needed for the LEGACY Triton"
echo "kernel benchmarks (benchmarks/run_all.py). The llama.cpp path is pure"
echo "Python stdlib + the llama-server binary and runs on constrained systems."
