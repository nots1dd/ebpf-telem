"""The six benchmark scenarios from docs/METHODOLOGY.md.

Each scenario is a function taking (args, static_ctx, adaptive_ctx) that runs
ONE paired rep and returns the per-rep sample dict:

    {"static":   {...samples...}, "adaptive": {...samples...},
     "transitions": int, "dead_ms": float, ...scenario extras...}

The runner (benchmarks/runner.py) owns the interleaving protocol: it sets
args._arm_order (["static","adaptive"] or ["adaptive","static"]) per rep and
handles cooldown and top-level cleanup. Noise started inside a scenario
function is registered on args._procs so the runner's finally-cleanup can
never leave it running.

STATIC arm: bare llama-server, full profile (-ngl 999 -fa on -c 2048 -t 4),
client talks to it directly. ADAPTIVE arm: daemon + controller + noise,
client talks to the proxy on port 8100.
"""

from __future__ import annotations

import os
import queue
import re
import threading

from benchmarks import harness

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

CPU_HOG = os.path.join(REPO_ROOT, "benchmarks", "noise", "cpu_hog")
GPU_BURN = os.path.join(REPO_ROOT, "benchmarks", "noise", "gpu_burn.py")

PROXY_PORT = 8100
MAX_DEAD_WINDOW_MS = 2000.0  # mixed scenario: adaptive must never exceed this


# --- noise process helpers -------------------------------------------------

def _wait_ready(proc, timeout_s, name):
    """Block until the process prints its READY line (contract section 7)."""
    q = queue.Queue()

    def _read():
        try:
            line = proc.stdout.readline()
        except Exception:
            line = ""
        q.put(line)

    t = threading.Thread(target=_read, daemon=True)
    t.start()
    try:
        line = q.get(timeout=timeout_s)
    except queue.Empty:
        raise RuntimeError(f"{name} did not print READY within "
                           f"{timeout_s:.0f}s")
    if "READY" not in line:
        raise RuntimeError(f"{name}: expected READY line, got {line!r}")


def start_cpu_hog(args, threads, mode, size_mb):
    """Start cpu_hog, wait for READY, register for cleanup."""
    cmd = [CPU_HOG, "--threads", str(threads), "--mode", mode,
           "--size-mb", str(size_mb), "--duration", "0"]
    proc = args._popen(cmd, "cpu_hog", pipe=True)
    _wait_ready(proc, timeout_s=30.0, name="cpu_hog")
    return proc


def start_gpu_burn(args, vram_mb=0, matmul_size=0, duty=100.0, ready_timeout=60.0):
    """Start gpu_burn.py under the torch venv interpreter, wait for READY."""
    cmd = [args.gpu_python, GPU_BURN,
           "--vram-mb", str(vram_mb),
           "--matmul-size", str(matmul_size),
           "--duty", str(duty), "--duration", "0"]
    proc = args._popen(cmd, "gpu_burn", pipe=True)
    _wait_ready(proc, timeout_s=ready_timeout, name="gpu_burn")
    return proc


# --- paired-rep plumbing ----------------------------------------------------

def _run_arms(args, static_ctx, adaptive_ctx, noise_procs):
    """Run both arms back-to-back under the same noise, in the rep's order."""
    out = {}
    for arm in args._arm_order:
        if arm == "static":
            out["static"] = static_ctx.run_arm(args)
        else:
            out["adaptive"] = adaptive_ctx.run_arm(args)
    # stop noise only after both arms completed
    for proc in noise_procs:
        args._stop_proc(proc)
    return out


# --- scenarios ---------------------------------------------------------------

def baseline_overhead(args, static_ctx, adaptive_ctx):
    """Idle machine; arms are daemon+controller ON (adaptive) vs OFF (static).
    No noise. Primary metric: mean_tok_s (overhead must be < 5%)."""
    return _run_arms(args, static_ctx, adaptive_ctx, noise_procs=[])


def cpu_contention(args, static_ctx, adaptive_ctx):
    """cpu_hog 8 threads in cache mode (LLC eviction) during both arms.
    Primary metric: mean_tok_s (adaptive affinity should recover throughput)."""
    hog = start_cpu_hog(args, threads=8, mode="cache", size_mb=64)
    return _run_arms(args, static_ctx, adaptive_ctx, noise_procs=[hog])


def vram_pressure(args, static_ctx, adaptive_ctx):
    """gpu_burn holds 3200 MB, started FIRST and held for the whole rep.

    Empirically tuned on this GTX 1650 (usable VRAM ~3727 MiB after driver
    carve-out): a 3200 MB grab leaves ~460 MiB free. The full profile needs
    +631 MiB (deterministic across starts) so the STATIC server fails
    health/alloc with a wide margin -> availability 0, recorded cleanly. The
    ADAPTIVE pool's reduced member (+335 MiB) fits; the full member fails and
    the lowpower member may lose the concurrent-spawn allocation race - the
    pool tolerates both (verified 4/4 runs: static avail 0, adaptive avail
    1.0 at ~35 tok/s via the reduced member). Note: the amendment's 3500 MB
    assumed ~590 MiB free by naive subtraction; after the ~369 MiB driver
    carve-out and ~67 MiB torch context, 3500 leaves only ~160 MiB free -
    too little even for the reduced member. Primary metric: availability."""
    burn = start_gpu_burn(args, vram_mb=3200)
    return _run_arms(args, static_ctx, adaptive_ctx, noise_procs=[burn])


def gpu_contention(args, static_ctx, adaptive_ctx):
    """gpu_burn matmul 2048 at 90% duty during both arms; client concurrency
    defaults to 4. Primary metric: mean_tok_s (serializing in-flight work on
    a contended SM array raises useful throughput; the queue-wait tail cost
    is still reported secondarily in the per-arm P99)."""
    burn = start_gpu_burn(args, matmul_size=2048, duty=90.0)
    return _run_arms(args, static_ctx, adaptive_ctx, noise_procs=[burn])


def thermal(args, static_ctx, adaptive_ctx):
    """gpu_burn at 100% duty sustained for the whole rep pair; longer default
    duration. Peak temp and throttle seconds are read from the daemon
    telemetry JSONL by the adaptive arm. Primary metric: mean_tok_s."""
    burn = start_gpu_burn(args, matmul_size=2048, duty=100.0)
    rep = _run_arms(args, static_ctx, adaptive_ctx, noise_procs=[burn])
    telem = rep.get("adaptive", {}).get("telemetry") or {}
    rep["peak_temp_c"] = telem.get("peak_temp_c")
    rep["throttle_s"] = telem.get("throttle_s")
    return rep


def _write_cpu_inference_config():
    """Rewrite every profile in config/ebpf-telem.toml to CPU inference
    (-ngl 0, -t 4), keeping ports and policy identical. Writes to
    results/scenario_cpu_inference.toml and returns the path."""
    src = os.path.join(REPO_ROOT, "config", "ebpf-telem.toml")
    dst = os.path.join(REPO_ROOT, "results", "scenario_cpu_inference.toml")
    with open(src, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    out = []
    for line in lines:
        if re.match(r"\s*args\s*=", line):
            line = re.sub(r'(?<="-ngl", ")[^"]+(?=")', "0", line)
            line = re.sub(r'(?<="-t", ")[^"]+(?=")', "4", line)
        out.append(line)
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    return dst


def cpu_inference(args, static_ctx, adaptive_ctx):
    """CPU inference (-ngl 0) under pure CPU-time theft: cpu_hog 8 threads
    spin mode on a 4C/8T host. In the STATIC arm the hog is unconfined (no
    controller); in the ADAPTIVE arm the state-1 actions (governor pin +
    hog containment) have real CPU work to protect. That asymmetry IS the
    experiment. All pool profiles are rewritten to -ngl 0 via a generated
    controller config (ports/policy unchanged). Primary metric: mean_tok_s."""
    args.controller_config = _write_cpu_inference_config()
    static_ctx.profile_args = ["-ngl", "0", "-fa", "on", "-c", "1024",
                               "-t", "4"]
    hog = start_cpu_hog(args, threads=8, mode="spin", size_mb=1)
    return _run_arms(args, static_ctx, adaptive_ctx, noise_procs=[hog])


def mixed(args, static_ctx, adaptive_ctx):
    """cpu_hog + gpu_burn together. Records state transitions and checks that
    the adaptive arm has no dead window longer than 2 s."""
    hog = start_cpu_hog(args, threads=8, mode="cache", size_mb=64)
    burn = start_gpu_burn(args, matmul_size=2048, duty=90.0)
    rep = _run_arms(args, static_ctx, adaptive_ctx, noise_procs=[hog, burn])
    max_dead = rep.get("adaptive", {}).get("max_dead_window_ms", 0.0) or 0.0
    rep["max_dead_window_ms"] = max_dead
    rep["dead_window_ok"] = max_dead <= MAX_DEAD_WINDOW_MS
    return rep


SCENARIOS = {
    "baseline_overhead": {
        "fn": baseline_overhead,
        "description": "idle machine; daemon+controller ON vs OFF "
                       "(telemetry overhead must be < 5%)",
        "primary_metric": "mean_tok_s",
        "default_duration": None,      # use --duration default
        "default_concurrency": None,
        "needs_gpu_noise": False,
        "needs_cpu_hog": False,
    },
    "cpu_contention": {
        "fn": cpu_contention,
        "description": "cpu_hog 8 threads cache mode; adaptive CPU affinity "
                       "should recover throughput",
        "primary_metric": "mean_tok_s",
        "default_duration": None,
        "default_concurrency": None,
        "needs_gpu_noise": False,
        "needs_cpu_hog": True,
    },
    "cpu_inference": {
        "fn": cpu_inference,
        "description": "CPU inference (-ngl 0) under cpu_hog 8 threads spin; "
                       "governor pin + hog containment should protect "
                       "throughput (hog unconfined in static arm)",
        "primary_metric": "mean_tok_s",
        "default_duration": None,
        "default_concurrency": None,
        "default_n_predict": 48,
        "needs_gpu_noise": False,
        "needs_cpu_hog": True,
    },
    "vram_pressure": {
        "fn": vram_pressure,
        "description": "gpu_burn holds 3200 MB (free ~460 MB < full "
                       "profile's 631 MB); static full-offload cannot serve, "
                       "adaptive serves via reduced member",
        "primary_metric": "availability",
        "default_duration": None,
        "default_concurrency": None,
        "needs_gpu_noise": True,
        "needs_cpu_hog": False,
    },
    "gpu_contention": {
        "fn": gpu_contention,
        "description": "gpu_burn matmul 90% duty at concurrency 4; admission "
                       "control serializes in-flight work, raising useful "
                       "throughput (P99 reported secondarily - queue wait)",
        "primary_metric": "mean_tok_s",
        "default_duration": None,
        "default_concurrency": 4,
        "needs_gpu_noise": True,
        "needs_cpu_hog": False,
    },
    "thermal": {
        "fn": thermal,
        "description": "gpu_burn 100% duty sustained; lowpower profile should "
                       "reduce thermal load (GTX 1650 may not throttle; "
                       "reports thermal margin)",
        "primary_metric": "mean_tok_s",
        "default_duration": 120,
        "default_concurrency": None,
        "needs_gpu_noise": True,
        "needs_cpu_hog": False,
    },
    "mixed": {
        "fn": mixed,
        "description": "cpu_hog + gpu_burn together; priority arbitration, "
                       "no oscillation, no >2 s dead windows",
        "primary_metric": "mean_tok_s",
        "default_duration": None,
        "default_concurrency": None,
        "needs_gpu_noise": True,
        "needs_cpu_hog": True,
    },
}
