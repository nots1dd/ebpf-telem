#!/usr/bin/env bash
# demo.sh - guided ~3 minute live demo on this machine.
#
# Usage:
#   scripts/demo.sh
#
# What you will see:
#   1. Preflight (scripts/setup.sh --check style) - everything needed is there.
#   2. Daemon + controller start with the real model; the warm pool spawns and
#      the proxy answers on :8100. A few requests print live tok/s.
#   3. CPU contention phase: cpu_hog (8 threads, cache mode) starts; watch the
#      state byte move to 1 (CPU_CONTENTION) and the controller's state_change
#      records; tok/s under load with the adaptive response active.
#   4. VRAM pressure phase: gpu_burn grabs 2000 MB; watch the state byte move
#      to 2 (VRAM_PRESSURE) and the proxy re-point to the reduced pool member -
#      the service keeps answering where a static full-offload server could
#      not even start.
#   5. Everything is cleaned up (also on Ctrl-C).
#
# Prerequisites: scripts/setup.sh has been run (daemon, cpu_hog, llama-server,
# model, controller package, triton-env venv).
#
# The demo is idempotent: it only kills processes it started, by PID.
#
# Flags:
#   -h, --help    show this help.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

for arg in "$@"; do
    case "$arg" in
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

SHM=/dev/shm/ebpf-telem-state
TELEM=results/demo_telemetry.jsonl
DAEMON_LOG=results/demo_daemon.log
CTRL_LOG=results/demo_controller.log
PIDS=()

step() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }
note() { printf '   %s\n' "$1"; }

cleanup() {
    echo
    step "cleanup"
    for pid in "${PIDS[@]:-}"; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            note "stopping pid $pid"
            kill "$pid" 2>/dev/null || true
        fi
    done
    sleep 2
    for pid in "${PIDS[@]:-}"; do
        [ -n "$pid" ] && kill -9 "$pid" 2>/dev/null || true
    done
    note "done."
}
trap cleanup EXIT INT TERM

state_byte() {
    if [ -r "$SHM" ]; then od -An -tu1 "$SHM" | tr -d ' \n'; else echo "?"; fi
}

bench_requests() {  # $1 = seconds, $2 = label
    python3 - "$1" <<'PY'
import sys
from benchmarks import harness, stats
gen = harness.LoadGenerator("http://127.0.0.1:8100", duration_s=float(sys.argv[1]),
                            concurrency=2, n_predict=48)
out = gen.run()
s = stats.summarize_arm(out["samples"])
tok = f"{s['mean_tok_s']:.1f}" if s["mean_tok_s"] is not None else "-"
p50 = f"{s['p50_latency_ms']:.0f}" if s["p50_latency_ms"] is not None else "-"
print(f"   -> n={s['n']} availability={s['availability']:.2f} "
      f"mean_tok/s={tok} P50={p50}ms")
PY
}

mkdir -p results

step "1/5 preflight"
missing=0
for f in daemon/ebpf-telem-daemon benchmarks/noise/cpu_hog \
         llama.cpp/build/bin/llama-server qwen2.5-0.5b-instruct-q8_0.gguf \
         config/ebpf-telem.toml triton-env/bin/python; do
    if [ -e "$f" ]; then note "[ok] $f"; else note "[MISSING] $f"; missing=1; fi
done
[ -d controller ] && note "[ok] controller/" || { note "[MISSING] controller/"; missing=1; }
if [ "$missing" -ne 0 ]; then
    echo "run scripts/setup.sh first" >&2
    exit 1
fi

step "2/5 start daemon + controller (warm pool, proxy :8100)"
note "watch: controller log lines with '\"event\":\"state_change\"'"
note "watch: the state byte at $SHM (0=HEALTHY 1=CPU 2=VRAM 3=GPU 4=THERMAL)"
rm -f "$SHM" "$TELEM"
daemon/ebpf-telem-daemon --shm-path "$SHM" --telemetry-out "$TELEM" \
    >"$DAEMON_LOG" 2>&1 &
PIDS+=($!)
python3 -m controller.controller --config config/ebpf-telem.toml \
    >"$CTRL_LOG" 2>&1 &
PIDS+=($!)
note "waiting for the proxy to become healthy (pool spawn takes ~seconds)..."
python3 - <<'PY'
import sys
from benchmarks import harness
if not harness.wait_health("http://127.0.0.1:8100", timeout_s=60.0):
    sys.exit("proxy did not become healthy; see results/demo_controller.log")
print("   proxy healthy")
PY
note "baseline state byte: $(state_byte)"
bench_requests 8 "baseline"

step "3/5 CPU contention phase (cpu_hog: 8 threads, cache mode, ~40 s)"
note "watch: state byte -> 1 (CPU_CONTENTION); controller pins the server"
note "       to the least-loaded cores"
benchmarks/noise/cpu_hog --threads 8 --mode cache --size-mb 64 --duration 0 &
PIDS+=($!)
sleep 15
note "state byte under load: $(state_byte)"
grep -h state_change "$CTRL_LOG" | tail -3 | sed 's/^/   ctrl: /' || true
bench_requests 15 "cpu_contention"
kill "${PIDS[-1]}" 2>/dev/null || true
wait "${PIDS[-1]}" 2>/dev/null || true
unset 'PIDS[-1]'
note "cpu_hog stopped; state byte: $(state_byte)"

step "4/5 VRAM pressure phase (gpu_burn holds 2000 MB, ~40 s)"
note "watch: state byte -> 2 (VRAM_PRESSURE); proxy re-points to the"
note "       reduced pool member and keeps serving. A static full-offload"
note "       server cannot even start in this condition."
triton-env/bin/python benchmarks/noise/gpu_burn.py --vram-mb 2000 \
    --duration 0 &
PIDS+=($!)
sleep 15
note "state byte under pressure: $(state_byte)"
grep -h state_change "$CTRL_LOG" | tail -3 | sed 's/^/   ctrl: /' || true
bench_requests 15 "vram_pressure"
kill "${PIDS[-1]}" 2>/dev/null || true
wait "${PIDS[-1]}" 2>/dev/null || true
unset 'PIDS[-1]'
note "gpu_burn stopped; state byte: $(state_byte)"

step "5/5 summary"
note "state transitions seen by the daemon:"
python3 - "$TELEM" <<'PY'
import sys
from benchmarks.runner import parse_telemetry
t = parse_telemetry(sys.argv[1])
print(f"   transitions={t['transitions']} peak_temp={t['peak_temp_c']}C "
      f"samples={t['samples']}")
PY
note "controller state_change records: $CTRL_LOG"
note "daemon telemetry: $TELEM"
note "demo complete; cleaning up."
