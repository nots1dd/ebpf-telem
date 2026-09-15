#!/usr/bin/env bash
# setup.sh - dependency check + full build for ebpf-telem.
#
# Usage:
#   scripts/setup.sh [--check] [--with-caps]
#
# What it does (in order):
#   1. Checks required tools: clang, bpftool, pkg-config, libbpf, gcc, make,
#      python3, and NVML header/library presence. Each missing item prints a
#      concrete remediation command.
#   2. Builds the eBPF objects and the daemon: make -C ebpf, make -C daemon
#      (skipped with a warning if those directories do not exist yet).
#   3. Builds the CPU noise tool: gcc -O2 ... -o benchmarks/noise/cpu_hog.
#   4. Verifies llama.cpp/build/bin/llama-server exists; if missing, builds
#      llama.cpp with CUDA: cmake -B build -DGGML_CUDA=ON
#      -DCMAKE_CUDA_ARCHITECTURES=75 (from llama.cpp/), then
#      cmake --build build -j --target llama-server llama-bench.
#   5. Verifies the model file qwen2.5-0.5b-instruct-q8_0.gguf is present.
#   6. Capabilities: with --with-caps (and sudo available) runs
#        sudo setcap cap_bpf,cap_perfmon+ep daemon/ebpf-telem-daemon
#      otherwise prints the exact command for you to run.
#
# Flags:
#   --check       verify only; build nothing; print a checklist and exit
#                 non-zero if anything is missing.
#   --with-caps   after a successful daemon build, attempt the setcap above.
#   -h, --help    show this help.
#
# Prerequisites: Debian/Ubuntu-style package names in remediation hints;
# adjust for your distro. Requires internet only if llama.cpp must be built
# the first time (submodule/deps fetched by cmake).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CHECK_ONLY=0
WITH_CAPS=0
for arg in "$@"; do
    case "$arg" in
        --check) CHECK_ONLY=1 ;;
        --with-caps) WITH_CAPS=1 ;;
        -h|--help) sed -n '2,38p' "$0"; exit 0 ;;
        *) echo "unknown option: $arg (see --help)" >&2; exit 2 ;;
    esac
done

FAILURES=0

ok()   { printf '  [ok]      %s\n' "$1"; }
miss() { printf '  [MISSING] %s\n         -> %s\n' "$1" "$2"; FAILURES=$((FAILURES+1)); }
warn() { printf '  [warn]    %s\n' "$1"; }

have() { command -v "$1" >/dev/null 2>&1; }

echo "== ebpf-telem setup ($([ $CHECK_ONLY -eq 1 ] && echo check-only || echo build)) =="
echo "-- toolchain --"

have clang      && ok "clang: $(clang --version | head -1)" \
                || miss "clang" "sudo apt install clang"
have bpftool    && ok "bpftool: $(bpftool version 2>/dev/null | head -1)" \
                || miss "bpftool" "sudo apt install bpftool"
have pkg-config && ok "pkg-config" || miss "pkg-config" "sudo apt install pkg-config"
if have pkg-config && pkg-config --exists libbpf; then
    ok "libbpf: $(pkg-config --modversion libbpf)"
else
    miss "libbpf (pkg-config)" "sudo apt install libbpf-dev"
fi
have gcc   && ok "gcc: $(gcc --version | head -1)" || miss "gcc" "sudo apt install gcc"
have make  && ok "make" || miss "make" "sudo apt install make"
if have python3; then
    PYVER="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
        ok "python3: $PYVER"
    else
        miss "python3 >= 3.11 (found $PYVER)" "install a newer python3"
    fi
else
    miss "python3" "sudo apt install python3"
fi

echo "-- NVML --"
NVML_HDR_FOUND=""
for d in ${NVML_INC:-} /opt/cuda/targets/x86_64-linux/include \
         /usr/local/cuda/include /usr/include /usr/include/nvidia; do
    [ -n "$d" ] && [ -f "$d/nvml.h" ] && NVML_HDR_FOUND="$d/nvml.h" && break
done
[ -n "$NVML_HDR_FOUND" ] && ok "nvml.h: $NVML_HDR_FOUND" \
    || miss "nvml.h" "install the CUDA toolkit (daemon Makefile NVML_INC; override with: make -C daemon NVML_INC=/path/to/include)"
# NB: no grep -q here - under pipefail, grep -q closing the pipe early makes
# ldconfig die of SIGPIPE and the pipeline reports failure despite a match.
if ldconfig -p 2>/dev/null | grep 'libnvidia-ml\.so' >/dev/null; then
    ok "libnvidia-ml.so present"
else
    miss "libnvidia-ml.so" "install the NVIDIA driver (provides libnvidia-ml)"
fi

echo "-- torch venv (gpu_burn) --"
if [ -x triton-env/bin/python ]; then
    if triton-env/bin/python -c 'import torch' 2>/dev/null; then
        ok "triton-env/bin/python with torch $(triton-env/bin/python -c 'import torch; print(torch.__version__)')"
    else
        miss "torch in triton-env" "triton-env/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130"
    fi
else
    miss "triton-env venv" "python3 -m venv triton-env && triton-env/bin/pip install torch"
fi

echo "-- model --"
MODEL="qwen2.5-0.5b-instruct-q8_0.gguf"
[ -f "$MODEL" ] && ok "model: $MODEL" \
    || miss "model file $MODEL" "download it into the repo root (see README/docs)"

if [ "$CHECK_ONLY" -eq 1 ]; then
    echo "-- components (check only) --"
    [ -x daemon/ebpf-telem-daemon ] && ok "daemon binary" \
        || miss "daemon/ebpf-telem-daemon" "run scripts/setup.sh (builds via make -C daemon)"
    [ -d ebpf ] && ok "ebpf/ dir present" || warn "ebpf/ dir not present yet"
    [ -x benchmarks/noise/cpu_hog ] && ok "cpu_hog built" \
        || miss "benchmarks/noise/cpu_hog" "run scripts/setup.sh"
    [ -x llama.cpp/build/bin/llama-server ] && ok "llama-server built" \
        || miss "llama.cpp/build/bin/llama-server" "run scripts/setup.sh (builds llama.cpp CUDA)"
    [ -f controller/controller.py ] && ok "controller package" \
        || warn "controller/ not present yet (parallel work)"
    echo
    if [ "$FAILURES" -gt 0 ]; then
        echo "CHECK FAILED: $FAILURES item(s) missing" >&2
        exit 1
    fi
    echo "CHECK PASSED"
    exit 0
fi

[ "$FAILURES" -gt 0 ] && { echo "fix the missing dependencies above first" >&2; exit 1; }

echo "-- build: ebpf + daemon --"
if [ -d ebpf ]; then
    make -C ebpf && ok "make -C ebpf"
else
    warn "ebpf/ not present yet; skipping (expected while parallel work lands)"
fi
if [ -d daemon ]; then
    make -C daemon && ok "make -C daemon"
else
    warn "daemon/ not present yet; skipping (expected while parallel work lands)"
fi

echo "-- build: cpu_hog --"
gcc -O2 -o benchmarks/noise/cpu_hog benchmarks/noise/cpu_hog.c -lpthread
ok "benchmarks/noise/cpu_hog"

echo "-- llama.cpp --"
if [ -x llama.cpp/build/bin/llama-server ]; then
    ok "llama-server already built"
else
    have cmake || { miss "cmake" "sudo apt install cmake"; exit 1; }
    echo "building llama.cpp with CUDA (this takes a while)..."
    (cd llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75)
    (cd llama.cpp && cmake --build build -j --target llama-server llama-bench)
    ok "llama-server + llama-bench built"
fi

echo "-- capabilities --"
if [ -x daemon/ebpf-telem-daemon ]; then
    if [ "$WITH_CAPS" -eq 1 ]; then
        if have sudo; then
            sudo setcap cap_bpf,cap_perfmon+ep daemon/ebpf-telem-daemon
            ok "setcap applied"
        else
            warn "sudo not available; run as root:"
            echo "    sudo setcap cap_bpf,cap_perfmon+ep daemon/ebpf-telem-daemon"
        fi
    else
        echo "  to let the daemon use eBPF/perf without root, run:"
        echo "    sudo setcap cap_bpf,cap_perfmon+ep daemon/ebpf-telem-daemon"
        echo "  (or re-run: scripts/setup.sh --with-caps)"
    fi
fi

echo
echo "setup complete. Next: scripts/run_benchmarks.sh --help"
