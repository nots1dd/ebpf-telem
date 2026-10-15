#!/usr/bin/env bash
# setup.sh - one-shot prerequisite setup for ebpf-telem.
#
# Sets up everything needed to run the daemon, controller, demo, benchmarks
# and frontend:
#
#   1. Toolchain: clang, bpftool, pkg-config, libbpf headers, gcc, make,
#      cmake, python3 >= 3.11, git. Remediation hints are distro-aware
#      (pacman on Arch, apt on Debian/Ubuntu).
#   2. GPU stack: nvidia-smi working, nvml.h header, libnvidia-ml.so.
#      Optional: without them the daemon builds CPU-only (NVML=0/auto).
#   3. Kernel features: /sys/kernel/btf/vmlinux (CO-RE), and the sysctl values
#      that decide whether the daemon needs capabilities (see step 8).
#   4. Python venv (triton-env/): created with python3 -m venv if missing;
#      torch (CUDA wheel), matplotlib and python-pptx installed into it.
#      Only the gpu_burn noise tool and scripts/make_review3_ppt.py need it;
#      the controller, benchmarks and frontend are stdlib-only.
#   5. Model + server binary as configured in config/ebpf-telem.toml [server]
#      (--download-model fetches the default GGUF from Hugging Face).
#   6. Build: eBPF probe (make -C ebpf), daemon (make -C daemon),
#      cpu_hog noise tool (gcc), llama.cpp CUDA build if llama-server is
#      missing (cmake -DGGML_CUDA=ON, arch 75 for the GTX 1650).
#   7. Capabilities: with --with-caps, grants the daemon CAP_BPF+CAP_PERFMON
#      (needed for the eBPF runqueue-latency probe and LLC counters).
#   8. Smoke verification: daemon --once, controller --dry-run --once,
#      frontend import, benchmark preflight. --run-tests also runs the full
#      C and Python unit suites.
#
# Usage:
#   scripts/setup.sh                 # check everything, build what is missing
#   scripts/setup.sh --check         # verify only; build nothing; exit
#                                    # non-zero if anything is missing
#   scripts/setup.sh --with-caps     # also run the setcap step (uses sudo)
#   scripts/setup.sh --skip-venv     # do not create/modify triton-env
#   scripts/setup.sh --download-model  # fetch the GGUF if missing (needs curl)
#   scripts/setup.sh --run-tests     # run unit test suites after building
#   -h, --help                       # show this help
#
# Requires internet only when it must install pip packages, download the
# model, or build llama.cpp for the first time.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CHECK_ONLY=0
WITH_CAPS=0
SKIP_VENV=0
DOWNLOAD_MODEL=0
RUN_TESTS=0
for arg in "$@"; do
    case "$arg" in
        --check) CHECK_ONLY=1 ;;
        --with-caps) WITH_CAPS=1 ;;
        --skip-venv) SKIP_VENV=1 ;;
        --download-model) DOWNLOAD_MODEL=1 ;;
        --run-tests) RUN_TESTS=1 ;;
        -h|--help) sed -n '2,44p' "$0"; exit 0 ;;
        *) echo "unknown option: $arg (see --help)" >&2; exit 2 ;;
    esac
done

FAILURES=0
WARNINGS=0

ok()   { printf '  [ok]      %s\n' "$1"; }
miss() { printf '  [MISSING] %s\n         -> %s\n' "$1" "$2"; FAILURES=$((FAILURES+1)); }
warn() { printf '  [warn]    %s\n' "$1"; WARNINGS=$((WARNINGS+1)); }
have() { command -v "$1" >/dev/null 2>&1; }

# distro-aware package hint
PKG=""
if [ -r /etc/os-release ]; then
    . /etc/os-release
    case "${ID:-}" in
        arch|endeavouros|manjaro) PKG="sudo pacman -S" ;;
        ubuntu|debian|pop|linuxmint) PKG="sudo apt install -y" ;;
        fedora) PKG="sudo dnf install" ;;
        *) PKG="install with your package manager:" ;;
    esac
fi
pkg_hint() { [ -n "$PKG" ] && echo "$PKG $1" || echo "install $1"; }

step() { printf '\n== %s ==\n' "$1"; }

# ---------------------------------------------------------------- toolchain
step "1/8 toolchain"
for t in clang bpftool pkg-config gcc make cmake git curl; do
    if have "$t"; then ok "$t"; else miss "$t" "$(pkg_hint "$t")"; fi
done
if have pkg-config && pkg-config --exists libbpf; then
    ok "libbpf: $(pkg-config --modversion libbpf)"
else
    miss "libbpf dev files" "$(pkg_hint libbpf)   # Debian/Ubuntu: libbpf-dev"
fi
if have python3; then
    if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
        ok "python3: $(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
    else
        miss "python3 >= 3.11" "$(pkg_hint python)   # found $(python3 -V 2>&1)"
    fi
else
    miss "python3" "$(pkg_hint python)"
fi

# ---------------------------------------------------------------- GPU stack
step "2/8 GPU stack (NVML - optional; without it the daemon builds CPU-only)"
GPU_OK=1
if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    ok "nvidia-smi: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
else
    warn "no working NVIDIA driver (nvidia-smi) - GPU telemetry will be disabled"
    GPU_OK=0
fi
NVML_HDR=""
for d in ${NVML_INC:-} /opt/cuda/targets/x86_64-linux/include \
         /usr/local/cuda/include /usr/include /usr/include/nvidia; do
    [ -n "$d" ] && [ -f "$d/nvml.h" ] && NVML_HDR="$d/nvml.h" && break
done
[ -n "$NVML_HDR" ] && ok "nvml.h: $NVML_HDR" \
    || { warn "nvml.h not found - daemon will build in CPU-only mode (make -C daemon NVML=0; install the CUDA toolkit to enable GPU telemetry)"; GPU_OK=0; }
# NB: no grep -q under pipefail (SIGPIPE false negative); let grep print.
if ldconfig -p 2>/dev/null | grep 'libnvidia-ml\.so' >/dev/null; then
    ok "libnvidia-ml.so present"
else
    warn "libnvidia-ml.so not found - CPU-only daemon build (install the NVIDIA driver for GPU telemetry)"
    GPU_OK=0
fi
[ "$GPU_OK" -eq 0 ] && echo "  [info]    this is fine for CPU-inference-only hosts; states 2/3/4 simply never fire"

# ---------------------------------------------------------------- kernel
step "3/8 kernel features"
if [ -r /sys/kernel/btf/vmlinux ]; then
    ok "kernel BTF present (CO-RE eBPF works)"
else
    miss "/sys/kernel/btf/vmlinux" "kernel needs CONFIG_DEBUG_INFO_BTF=y (stock distro kernels have it)"
fi
BPF_UNPRIV=$(cat /proc/sys/kernel/unprivileged_bpf_disabled 2>/dev/null || echo "?")
PERM=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo "?")
echo "  [info]    kernel.unprivileged_bpf_disabled=$BPF_UNPRIV kernel.perf_event_paranoid=$PERM"
echo "            (with these values the daemon needs CAP_BPF/CAP_PERFMON - step 7 -"
echo "             for the eBPF probe and system-wide LLC counters; without caps it"
echo "             still works, using /proc + per-pid perf + NVML only)"

# ---------------------------------------------------------------- python venv
step "4/8 python venv (triton-env - only gpu_burn and the ppt generator need it)"
if [ "$SKIP_VENV" -eq 1 ]; then
    warn "skipped (--skip-venv)"
elif [ "$CHECK_ONLY" -eq 1 ]; then
    if [ -x triton-env/bin/python ]; then
        ok "venv exists"
        triton-env/bin/python -c 'import torch' 2>/dev/null \
            && ok "torch: $(triton-env/bin/python -c 'import torch; print(torch.__version__)' 2>/dev/null)" \
            || miss "torch in triton-env" "triton-env/bin/pip install torch"
    else
        miss "triton-env venv" "run scripts/setup.sh (creates it)"
    fi
else
    if [ ! -x triton-env/bin/python ]; then
        echo "  creating triton-env..."
        python3 -m venv triton-env
        ok "venv created"
    else
        ok "venv exists"
    fi
    echo "  ensuring pip packages (torch CUDA wheel, matplotlib, python-pptx)..."
    triton-env/bin/pip install --quiet --disable-pip-version-check \
        torch --index-url https://download.pytorch.org/whl/cu130
    triton-env/bin/pip install --quiet --disable-pip-version-check \
        matplotlib python-pptx
    triton-env/bin/python -c 'import torch, matplotlib, pptx' \
        && ok "torch $(triton-env/bin/python -c 'import torch; print(torch.__version__)'), matplotlib, python-pptx" \
        || miss "venv packages" "triton-env/bin/pip install torch matplotlib python-pptx"
fi

# Read the server binary + model from the config (single source of truth).
SERVER_BIN="llama.cpp/build/bin/llama-server"
MODEL="qwen2.5-0.5b-instruct-q8_0.gguf"
if [ -f config/ebpf-telem.toml ] && have python3; then
    eval "$(python3 - <<'PY'
import tomllib
try:
    srv = tomllib.load(open("config/ebpf-telem.toml", "rb"))["server"]
    print("SERVER_BIN=" + repr(srv.get("binary", "")))
    print("MODEL=" + repr(srv.get("model", "")))
except Exception:
    pass
PY
)"
    SERVER_BIN="${SERVER_BIN:-llama.cpp/build/bin/llama-server}"
    MODEL="${MODEL:-qwen2.5-0.5b-instruct-q8_0.gguf}"
fi

# ---------------------------------------------------------------- model
step "5/8 model"
MODEL_URL="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf"
if [ -f "$MODEL" ]; then
    ok "model: $MODEL ($(du -h "$MODEL" | cut -f1))"
elif [ "$DOWNLOAD_MODEL" -eq 1 ] && [ "$CHECK_ONLY" -eq 0 ]; then
    if [ "$MODEL" = "qwen2.5-0.5b-instruct-q8_0.gguf" ]; then
        echo "  downloading $MODEL (~650 MB)..."
        curl -L --fail -o "$MODEL" "$MODEL_URL"
        ok "model downloaded"
    else
        miss "model file $MODEL" "download it yourself; --download-model only fetches the default Qwen2.5-0.5B GGUF"
    fi
else
    miss "model file $MODEL (from [server] model in config/ebpf-telem.toml)" "run: scripts/setup.sh --download-model (default model) or place your GGUF and update the config"
fi

if [ "$CHECK_ONLY" -eq 1 ]; then
    step "6/8 built components (check only)"
    [ -x daemon/ebpf-telem-daemon ] && ok "daemon binary" \
        || miss "daemon/ebpf-telem-daemon" "run scripts/setup.sh"
    [ -f ebpf/llc_probe.bpf.o ] && ok "eBPF probe built" \
        || miss "ebpf/llc_probe.bpf.o" "run scripts/setup.sh"
    [ -x benchmarks/noise/cpu_hog ] && ok "cpu_hog built" \
        || miss "benchmarks/noise/cpu_hog" "run scripts/setup.sh"
    [ -x "$SERVER_BIN" ] && ok "server binary: $SERVER_BIN" \
        || miss "$SERVER_BIN (from [server] binary in config/ebpf-telem.toml)" "run scripts/setup.sh (builds llama.cpp; slow first time) or fix the config path"
    [ -f controller/controller.py ] && ok "controller package" || miss "controller/" "git checkout / re-clone?"
    [ -f web/server.py ] && ok "frontend (web/)" || miss "web/" "git checkout / re-clone?"
    echo
    if [ "$FAILURES" -gt 0 ]; then
        echo "CHECK FAILED: $FAILURES item(s) missing" >&2
        exit 1
    fi
    echo "CHECK PASSED (warnings: $WARNINGS)"
    exit 0
fi

[ "$FAILURES" -gt 0 ] && { echo; echo "fix the missing dependencies above first" >&2; exit 1; }

# ---------------------------------------------------------------- build
step "6/8 build"
echo "-- eBPF probe --"
make -C ebpf && ok "make -C ebpf"
echo "-- daemon --"
make -C daemon && ok "make -C daemon"
echo "-- cpu_hog --"
gcc -O2 -o benchmarks/noise/cpu_hog benchmarks/noise/cpu_hog.c -lpthread
ok "benchmarks/noise/cpu_hog"
echo "-- llama.cpp (CUDA) --"
if [ -x "$SERVER_BIN" ]; then
    ok "server binary present: $SERVER_BIN"
elif [[ "$SERVER_BIN" == llama.cpp/* ]]; then
    echo "  building llama.cpp with CUDA (first build takes several minutes)..."
    (cd llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75)
    (cd llama.cpp && cmake --build build -j --target llama-server llama-bench)
    ok "llama-server + llama-bench built"
else
    miss "$SERVER_BIN" "config points outside llama.cpp/ - build it yourself or fix [server] binary in config/ebpf-telem.toml"
fi

# ---------------------------------------------------------------- caps
step "7/8 daemon capabilities (eBPF probe + LLC counters)"
if [ "$WITH_CAPS" -eq 1 ]; then
    if have sudo; then
        sudo setcap cap_bpf,cap_perfmon+ep daemon/ebpf-telem-daemon
        getcap daemon/ebpf-telem-daemon && ok "setcap applied"
    else
        warn "sudo not available; run as root: setcap cap_bpf,cap_perfmon+ep daemon/ebpf-telem-daemon"
    fi
else
    CUR=$(getcap daemon/ebpf-telem-daemon 2>/dev/null || echo "none")
    echo "  current: $CUR"
    echo "  to enable the eBPF runqueue-latency probe and LLC counters:"
    echo "    sudo setcap cap_bpf,cap_perfmon+ep daemon/ebpf-telem-daemon"
    echo "  (or re-run: scripts/setup.sh --with-caps; note: rebuilding the daemon clears caps)"
fi

# ---------------------------------------------------------------- verify
step "8/8 smoke verification"
if ./daemon/ebpf-telem-daemon --once --telemetry-out /tmp/ebpf_telem_setup.jsonl >/dev/null 2>&1; then
    ok "daemon --once runs (telemetry row written)"
else
    miss "daemon smoke run" "run ./daemon/ebpf-telem-daemon --once --verbose and read the error"
fi
if python3 -m controller.controller --config config/ebpf-telem.toml --dry-run --once >/dev/null 2>&1; then
    ok "controller --dry-run --once runs"
else
    miss "controller smoke run" "run python3 -m controller.controller --config config/ebpf-telem.toml --dry-run --once"
fi
if python3 -c 'import web.server' 2>/dev/null; then
    ok "frontend imports (stdlib only; serve with scripts/run_frontend.sh)"
else
    miss "frontend import" "python3 -c 'import web.server'"
fi
if python3 -m benchmarks.runner --list >/dev/null 2>&1; then
    ok "benchmark runner preflight (--list)"
else
    miss "benchmark runner" "python3 -m benchmarks.runner --list"
fi
if [ "$RUN_TESTS" -eq 1 ]; then
    echo "-- unit tests --"
    make -C daemon test && ok "daemon C tests"
    python3 -m unittest discover -s tests && ok "python tests"
fi

echo
if [ "$FAILURES" -gt 0 ]; then
    echo "SETUP INCOMPLETE: $FAILURES item(s) failed" >&2
    exit 1
fi
echo "setup complete."
echo "next: bash scripts/demo.sh          # guided static-vs-adaptive demo"
echo "or:   bash scripts/run_frontend.sh  # web UI on http://127.0.0.1:8085"
echo "or:   bash scripts/run_benchmarks.sh --all --quick"
