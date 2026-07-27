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
check_tool cargo "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"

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
pip install torch triton pynvml

echo "Building eBPF programs..."
cd ebpf && make && make generate_skel && cd ..

echo "Building daemon..."
cd daemon && cargo build --release && cd ..

echo "=== Setup complete ==="
echo "Run: sudo ./daemon/target/release/ebpf-telem-daemon"
