#!/usr/bin/env bash
# demo.sh - guided ~3-4 minute live demo: STATIC vs ADAPTIVE, with a verdict.
#
# Usage:
#   scripts/demo.sh
#
# What you will see:
#   1. Preflight - everything needed is present.
#   2. Hardware - host (OS, kernel, CPU, RAM) and GPU (model, VRAM, driver,
#      clocks, power limit) as detected on this machine.
#   3. Daemon + controller start with the real model; the warm pool spawns
#      and the proxy answers on :8100. A healthy baseline is measured.
#   4. VRAM pressure, compared: a co-tenant grabs VRAM until only ~500 MB is
#      free (computed live). The STATIC server (HEALTHY profile) cannot
#      (re)start - availability 0. The ADAPTIVE stack (state byte -> 2)
#      re-points the proxy to the pre-warmed pressure profile and keeps
#      serving.
#   5. CPU inference contention, compared: both arms run inference on the CPU
#      (-ngl 0) under an 8-thread spin hog. The CPU_CONTENTION gate (server
#      must be CPU-busy) fires, the governor contains every hog thread, and
#      the adaptive arm recovers most of the uncontended throughput.
#   6. Verdict: a scoreboard per phase plus an overall winner, computed from
#      the numbers just measured - not hardcoded.
#
# The same request mix (2 concurrent clients, 48 tokens each) is used for
# every arm so the comparison is apples-to-apples.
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
        -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

SHM=/dev/shm/ebpf-telem-state
TELEM=results/demo_telemetry.jsonl
DAEMON_LOG=results/demo_daemon.log
CTRL_LOG=results/demo_controller.log
ARMS=results/demo_arms.jsonl
STATIC_PORT=8130
PROXY_PORT=8100
PIDS=()
STATIC_PID=""
NOISE_PID=""
CTRL_PID=""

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

wait_state() {  # $1 = wanted state, $2 = timeout s -> 0 if reached
    python3 - "$SHM" "$1" "$2" <<'PY'
import sys, time
path, want, timeout = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
deadline = time.monotonic() + timeout
while time.monotonic() < deadline:
    try:
        with open(path, "rb") as f:
            if f.read(1)[0] == want:
                sys.exit(0)
    except Exception:
        pass
    time.sleep(0.2)
sys.exit(1)
PY
}

bench() {  # $1 = port, $2 = seconds, $3 = label (recorded for the verdict)
    python3 - "$1" "$2" "$3" "$ARMS" <<'PY'
import json, sys
from benchmarks import harness, stats
port, seconds, label, arms_path = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
gen = harness.LoadGenerator(f"http://127.0.0.1:{port}", duration_s=seconds,
                            concurrency=2, n_predict=48)
out = gen.run()
s = stats.summarize_arm(out["samples"])
tok = f"{s['mean_tok_s']:.1f}" if s["mean_tok_s"] is not None else "-"
p50 = f"{s['p50_latency_ms']:.0f}" if s["p50_latency_ms"] is not None else "-"
print(f"   -> {label}: n={s['n']} availability={s['availability']:.2f} "
      f"mean_tok/s={tok} P50={p50}ms")
with open(arms_path, "a") as f:
    f.write(json.dumps({"label": label, "n": s["n"],
                        "availability": s["availability"],
                        "tok_s": s["mean_tok_s"],
                        "p50_ms": s["p50_latency_ms"]}) + "\n")
PY
}

start_controller() {
    local cfg="${1:-config/ebpf-telem.toml}"
    python3 -m controller.controller --config "$cfg" \
        >"$CTRL_LOG" 2>&1 &
    CTRL_PID=$!
    PIDS+=($CTRL_PID)
    python3 - <<PY
import sys
from benchmarks import harness
if not harness.wait_health("http://127.0.0.1:$PROXY_PORT", timeout_s=90.0):
    sys.exit("proxy did not become healthy; see $CTRL_LOG")
print(f"   proxy healthy (warm pool up: $POOL_DESC)")
PY
}

stop_controller() {
    [ -z "$CTRL_PID" ] && return 0
    kill "$CTRL_PID" 2>/dev/null || true
    wait "$CTRL_PID" 2>/dev/null || true
    PIDS=("${PIDS[@]/$CTRL_PID}")
    CTRL_PID=""
    python3 - <<PY
from benchmarks import harness
harness.wait_port_free($PROXY_PORT, timeout_s=15.0)
PY
}

start_hog() {   # $1 = mode (spin|cache)
    benchmarks/noise/cpu_hog --threads 8 --mode "${1:-cache}" --size-mb 64 --duration 0 &
    NOISE_PID=$!
    PIDS+=($NOISE_PID)
}

stop_noise() {
    [ -z "$NOISE_PID" ] && return 0
    kill "$NOISE_PID" 2>/dev/null || true
    wait "$NOISE_PID" 2>/dev/null || true
    PIDS=("${PIDS[@]/$NOISE_PID}")
    NOISE_PID=""
}

hw_info() {
    note "host:"
    note "  os:      $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME" || uname -s) (kernel $(uname -r), $(uname -m))"
    note "  cpu:     $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
    note "  cores:   $(nproc) logical / $(grep '^core id' /proc/cpuinfo | sort -u | wc -l) physical, $(getconf _NPROCESSORS_ONLN) online"
    note "  ram:     $(free -m | awk '/^Mem:/ {printf "%d MiB total, %d MiB available", $2, $7}')"
    note "gpu:"
    nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm,clocks.max.memory,power.limit,pcie.link.gen.current,temperature.gpu \
        --format=csv,noheader 2>/dev/null | \
    while IFS=',' read -r name mem drv smclk memclk pwr pcie temp; do
        note "  model:   $name ($mem VRAM)"
        note "  driver:  $drv"
        note "  clocks:  max SM $(echo $smclk), max mem $(echo $memclk), current temp $(echo $temp) C"
        note "  power:   limit $(echo $pwr), PCIe gen $(echo $pcie)"
    done
}

mkdir -p results
rm -f "$ARMS"

step "1/7 preflight"
missing=0
for f in daemon/ebpf-telem-daemon benchmarks/noise/cpu_hog \
         config/ebpf-telem.toml triton-env/bin/python; do
    if [ -e "$f" ]; then note "[ok] $f"; else note "[MISSING] $f"; missing=1; fi
done
[ -d controller ] && note "[ok] controller/" || { note "[MISSING] controller/"; missing=1; }
if [ "$missing" -ne 0 ]; then
    echo "run scripts/setup.sh first" >&2
    exit 1
fi

step "2/7 hardware + configuration"
hw_info

# Pull everything from the TOML - binary, model, profiles, ports, state
# mappings; nothing about them is hardcoded below.
python3 - config/ebpf-telem.toml results/demo_cfg.env <<'PY'
import sys, tomllib
cfg = tomllib.load(open(sys.argv[1], "rb"))
profiles = cfg["profiles"]
policy = cfg["policy"]
sp = policy["state_profile"]
print("   profiles:")
for name, p in profiles.items():
    states = [s for s, pn in sp.items() if pn == name]
    args = " ".join(p["args"])
    print(f"     {name:<14} :{p['port']:<6} states={','.join(states) or '-':<38} args={args}")
healthy_name = sp["HEALTHY"]
vram_name = sp["VRAM_PRESSURE"]
pool_desc = ", ".join("{} :{}".format(n, p["port"]) for n, p in profiles.items())
srv = cfg["server"]
lines = [
    "SERVER_BIN=" + repr(srv["binary"]),
    "MODEL=" + repr(srv["model"]),
    "STATIC_ARGS=" + repr(" ".join(profiles[healthy_name]["args"])),
    "HEALTHY_PROFILE=" + repr(healthy_name),
    "VRAM_PROFILE=" + repr(vram_name),
    "VRAM_PROFILE_PORT=" + str(profiles[vram_name]["port"]),
    "GOVERNOR_CORES=" + str(policy.get("cpu_governor_cores", "?")),
    "POOL_DESC=" + repr(pool_desc),
]
with open(sys.argv[2], "w") as f:
    f.write("\n".join(lines) + "\n")
PY
source results/demo_cfg.env
for f in "$SERVER_BIN" "$MODEL"; do
    if [ -e "$f" ]; then note "[ok] $f"; else echo "[MISSING] $f (from [server] in config/ebpf-telem.toml) - run scripts/setup.sh" >&2; exit 1; fi
done

step "3/7 start daemon + adaptive stack; healthy baseline"
note "watch: the state byte at $SHM (0=HEALTHY 1=CPU 2=VRAM 3=GPU 4=THERMAL)"
rm -f "$SHM" "$TELEM"
daemon/ebpf-telem-daemon --shm-path "$SHM" --telemetry-out "$TELEM" \
    >"$DAEMON_LOG" 2>&1 &
PIDS+=($!)
start_controller
sleep 5   # let the pool-spawn CPU burst settle so the baseline reads HEALTHY
note "baseline state byte: $(state_byte)"
bench $PROXY_PORT 8 baseline

step "4/7 VRAM pressure: STATIC vs ADAPTIVE (co-tenant grabs VRAM)"
# Grab enough VRAM that only ~500 MB stays free: enough for the pressure
# profile (already resident) but not for the HEALTHY profile to (re)start.
# Computed live, so this works no matter how many profiles the pool holds.
FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
GRAB_MB=$(( FREE_MB - 500 ))
if [ "$GRAB_MB" -lt 800 ]; then
    echo "only ${FREE_MB} MiB free before the burn; not enough headroom to demo VRAM pressure" >&2
    exit 1
fi
note "free VRAM now: ${FREE_MB} MiB; grabbing ${GRAB_MB} MiB -> ~500 MiB left"
note "expected: static server (profile $HEALTHY_PROFILE) cannot (re)start;"
note "          adaptive re-points to the $VRAM_PROFILE member (:$VRAM_PROFILE_PORT)."
triton-env/bin/python benchmarks/noise/gpu_burn.py --vram-mb "$GRAB_MB" --duration 0 \
    >results/demo_gpu_burn.log 2>&1 &
NOISE_PID=$!
PIDS+=($NOISE_PID)
sleep 8   # let the burn grab and hold the VRAM
note "state byte under pressure: $(state_byte)"

# STATIC arm: try to start the HEALTHY-profile server under pressure.
note "attempting to start the static $HEALTHY_PROFILE server under pressure..."
"$SERVER_BIN" -m "$MODEL" \
    --port $STATIC_PORT $STATIC_ARGS \
    >results/demo_static_server2.log 2>&1 &
STATIC_PID=$!
PIDS+=($STATIC_PID)
python3 - "$ARMS" "$STATIC_PORT" <<'PY'
import json, sys
from benchmarks import harness
arms_path, port = sys.argv[1], sys.argv[2]
ok = harness.wait_health(f"http://127.0.0.1:{port}", timeout_s=20.0)
rec = {"label": "vram_static", "n": 0, "availability": 0.0, "tok_s": None, "p50_ms": None}
if ok:
    rec.update(availability=1.0)
    print("   -> vram_static: server unexpectedly started (VRAM was not tight enough)")
else:
    print("   -> vram_static: server failed to start (CUDA out of memory) - availability 0.00")
with open(arms_path, "a") as f:
    f.write(json.dumps(rec) + "\n")
PY
kill "$STATIC_PID" 2>/dev/null || true
wait "$STATIC_PID" 2>/dev/null || true
PIDS=("${PIDS[@]/$STATIC_PID}")

# ADAPTIVE arm: the same pressure, through the proxy.
if wait_state 2 10; then note "state byte: 2 (VRAM_PRESSURE) - detected"; else note "state byte: $(state_byte) (expected 2; continuing)"; fi
grep -h state_change "$CTRL_LOG" | tail -2 | sed 's/^/   ctrl: /' || true
bench $PROXY_PORT 12 vram_adaptive
stop_noise
sleep 3

step "5/7 CPU inference contention: STATIC vs ADAPTIVE (-ngl 0, spin hog)"
note "inference runs on the CPU in this phase; state 1 is gated on the server"
note "being CPU-busy, so it fires here (and correctly stays silent for"
note "GPU-bound serving). Expected: adaptive contains the hog per-thread and"
note "recovers most of the uncontended throughput."
# stop the GPU pool; this phase uses a CPU-inference pool (all -ngl 0).
stop_controller
CPU_TOML=$(python3 -c "from benchmarks.scenarios import _write_cpu_inference_config as f; print(f())")
note "cpu-inference pool config: $CPU_TOML"

# STATIC arm: bare CPU-inference server, no controller, hog free-running.
note "starting bare static CPU-inference server on :$STATIC_PORT..."
"$SERVER_BIN" -m "$MODEL" \
    --port $STATIC_PORT -ngl 0 -fa on -c 1024 -t 4 \
    >results/demo_static_server.log 2>&1 &
STATIC_PID=$!
PIDS+=($STATIC_PID)
python3 - <<PY
import sys
from benchmarks import harness
if not harness.wait_health("http://127.0.0.1:$STATIC_PORT", timeout_s=60.0):
    sys.exit("static server did not start; see results/demo_static_server.log")
PY
start_hog spin
sleep 8   # let the hog fully load the machine
bench $STATIC_PORT 12 cpu_static
stop_noise

# ADAPTIVE arm: hog first (state already 1 at controller start), then the
# CPU-inference pool.
kill "$STATIC_PID" 2>/dev/null || true
wait "$STATIC_PID" 2>/dev/null || true
PIDS=("${PIDS[@]/$STATIC_PID}")
python3 - <<PY
from benchmarks import harness
harness.wait_port_free($STATIC_PORT, timeout_s=15.0)
PY
start_hog spin
sleep 2
note "starting adaptive stack with the CPU-inference pool..."
note "(state 1 fires once serving starts: the gate requires the server to be"
note " CPU-busy, so an idle pool correctly stays HEALTHY)"
start_controller "$CPU_TOML"
bench $PROXY_PORT 15 cpu_adaptive
if grep -q '"to": 1' "$CTRL_LOG"; then
    note "state 1 (CPU_CONTENTION) fired during serving - see the ctrl log:"
else
    note "state 1 did not fire (unexpected; check $CTRL_LOG)"
fi
grep -h state_change "$CTRL_LOG" | tail -2 | sed 's/^/   ctrl: /' || true
stop_noise
sleep 3

step "6/7 verdict"
python3 - "$ARMS" <<'PY'
import json, sys
arms = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    arms[r["label"]] = r

def fmt(r):
    tok = f"{r['tok_s']:.1f} tok/s" if r["tok_s"] is not None else "-"
    return f"{tok:>13}  avail={r['availability']:.2f}"

print()
print("   phase                STATIC                  ADAPTIVE                 winner")
print("   " + "-" * 82)
winners = []
base = arms.get("baseline")
if base:
    print(f"   baseline (no noise)    {'-':>13}  {'':18}{fmt(base):24}  (adaptive stack at full speed)")
for phase, s_label, a_label in [("VRAM pressure", "vram_static", "vram_adaptive"),
                                ("CPU inference contention", "cpu_static", "cpu_adaptive")]:
    s, a = arms.get(s_label), arms.get(a_label)
    if not s or not a:
        continue
    s_tok, a_tok = s["tok_s"], a["tok_s"]
    if s["availability"] < 0.1 and a["availability"] > 0.9:
        w = "ADAPTIVE (static could not serve at all)"
    elif s_tok and a_tok and a_tok > s_tok * 1.05:
        w = "ADAPTIVE"
    elif s_tok and a_tok and s_tok > a_tok * 1.05:
        w = "static"
    else:
        w = "tie (within 5%)"
    winners.append(w.startswith("ADAPTIVE"))
    print(f"   {phase:<22}{fmt(s):24}{fmt(a):24}  {w}")
print()
n_adapt = sum(winners)
if n_adapt == len(winners) and winners:
    print("   OVERALL: ADAPTIVE wins every contested phase.")
elif n_adapt > 0:
    print(f"   OVERALL: ADAPTIVE wins {n_adapt}/{len(winners)} contested phases.")
else:
    print("   OVERALL: no adaptive win this run - check results/demo_*.log.")
print()
print("   Reading the result: the adaptive system cannot make healthy")
print("   hardware faster (nothing can). It wins where the hardware state")
print("   itself is the failure mode: a co-tenant eating VRAM turns 'service")
print("   is DOWN' into 'service runs slower', and a CPU hog turns CPU-side")
print("   inference from starved to nearly full speed once the governor")
print("   contains it. Full evidence: docs/RESULTS.md and")
print("   docs/CPU_CONTENTION_V2.md")
PY

step "7/7 summary"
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
note "per-arm measurements: $ARMS"
note "demo complete; cleaning up."
