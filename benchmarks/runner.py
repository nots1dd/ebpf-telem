"""Benchmark runner: paired interleaved protocol per docs/METHODOLOGY.md.

CLI per docs/INTERFACES.md section 7:

    python3 -m benchmarks.runner --scenario NAME [options]

Within one rep the STATIC and ADAPTIVE arms run back-to-back under identical
noise; rep order alternates (S,A,S,A,...) to cancel thermal/page-cache drift;
a cooldown separates reps. Cleanup is rigorous: every spawned process is
tracked, killed by PID, and its port verified freed - nothing is left running.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shlex
import signal
import subprocess
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from benchmarks import harness, scenarios, stats  # noqa: E402

DAEMON_BIN = os.path.join(REPO_ROOT, "daemon", "ebpf-telem-daemon")
CONTROLLER_DIR = os.path.join(REPO_ROOT, "controller")
CONFIG_TOML = os.path.join(REPO_ROOT, "config", "ebpf-telem.toml")
TRITON_PYTHON = os.path.join(REPO_ROOT, "triton-env", "bin", "python")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
SHM_PATH = "/dev/shm/ebpf-telem-state"
SHM_EXCLUDE_PIDS_PATH = "/dev/shm/ebpf-telem-exclude-pids"

STATIC_PORT = 8130
PROXY_PORT = 8100
POOL_PORTS = (8110, 8111, 8112, 8113)

COOLDOWN_S = 10.0

# Minimum free VRAM required before starting a rep; guards against a leaked
# noise process silently corrupting the whole run.
MIN_FREE_VRAM_MB = 3000
STATIC_HEALTH_TIMEOUT_S = 30.0
ADAPTIVE_HEALTH_TIMEOUT_S = 45.0  # controller spawns 3 pool members


# --- process management ------------------------------------------------------

def popen_tracked(args, cmd, name, pipe=False):
    """Spawn a process, track it on args._procs for finally-cleanup.

    pipe=True captures stdout (for READY-line handshake on noise tools).
    Otherwise output goes to a per-process log file under results/ so a
    chatty child (llama-server) can never block on a full pipe buffer.
    """
    if pipe:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                cwd=REPO_ROOT)
    else:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(
            RESULTS_DIR, f"proc_{name}_rep{getattr(args, '_rep_index', 0)}"
                         f"_{ts}.log")
        logfh = open(log_path, "w", encoding="utf-8")
        args._log_fhs.append(logfh)
        proc = subprocess.Popen(cmd, stdout=logfh,
                                stderr=subprocess.STDOUT, text=True,
                                cwd=REPO_ROOT)
    args._procs.append((proc, name))
    log(f"started {name} pid={proc.pid}: {shlex.join(cmd)}")
    return proc


def stop_proc(args, proc, name=None):
    """SIGTERM, wait, SIGKILL if needed. Idempotent."""
    if proc.poll() is not None:
        _reap_output(proc, name)
        return
    proc.terminate()
    try:
        proc.wait(timeout=15.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            log(f"WARNING: pid={proc.pid} did not die after SIGKILL")
    _reap_output(proc, name)


def _reap_output(proc, name):
    if proc.stdout is None:
        return
    try:
        tail = proc.stdout.read()
    except Exception:
        return
    if tail and os.environ.get("BENCH_VERBOSE"):
        for line in tail.strip().splitlines()[-20:]:
            log(f"[{name or proc.pid}] {line}")


def cleanup_all(args):
    """Kill every tracked process still running; verify ports are freed."""
    for proc, name in reversed(args._procs):
        if proc.poll() is None:
            log(f"cleanup: stopping {name} pid={proc.pid}")
        stop_proc(args, proc, name)
    args._procs.clear()
    for fh in getattr(args, "_log_fhs", []):
        try:
            fh.close()
        except Exception:
            pass
    args._log_fhs = []
    for port in (STATIC_PORT, PROXY_PORT, *POOL_PORTS, 8120):
        if not harness.wait_port_free(port, timeout_s=5.0):
            log(f"WARNING: port {port} still in use after cleanup")


def log(msg):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}",
          flush=True)


# --- arm contexts -------------------------------------------------------------

class StaticArmContext:
    """STATIC arm: bare llama-server, full profile, client talks directly.

    profile_args overrides the default full profile (-ngl 999 -fa on
    -c 2048 -t 4); scenarios may set it per rep (e.g. cpu_inference uses
    -ngl 0)."""

    def __init__(self, extra_args):
        self.extra_args = extra_args
        self.profile_args = None

    def run_arm(self, args):
        profile = self.profile_args or ["-ngl", "999", "-fa", "on",
                                        "-c", "2048", "-t", "4"]
        cmd = [args.server_binary, "-m", args.server_model,
               "--port", str(STATIC_PORT)] + profile
        cmd += self.extra_args
        proc = popen_tracked(args, cmd, "static_server")
        result = {"samples": [], "server_started": False, "note": None}
        try:
            base = f"http://127.0.0.1:{STATIC_PORT}"
            healthy = harness.wait_health(base,
                                          timeout_s=STATIC_HEALTH_TIMEOUT_S)
            if healthy and proc.poll() is None:
                result["server_started"] = True
                gen = harness.LoadGenerator(
                    base, duration_s=args.duration,
                    concurrency=args.concurrency, n_predict=args.n_predict)
                out = gen.run()
                result["samples"] = out["samples"]
                result["wall_s"] = out["wall_s"]
            else:
                # expected under vram_pressure: record, do not crash
                result["note"] = (
                    "static server did not become healthy within "
                    f"{STATIC_HEALTH_TIMEOUT_S:.0f}s"
                    + (f" (exited rc={proc.returncode})"
                       if proc.poll() is not None else ""))
                log(f"static arm: {result['note']}")
        finally:
            stop_proc(args, proc, "static_server")
            harness.wait_port_free(STATIC_PORT, timeout_s=10.0)
            args._procs = [(p, n) for p, n in args._procs if p is not proc]
        result["summary"] = stats.summarize_arm(result["samples"])
        return result


class AdaptiveArmContext:
    """ADAPTIVE arm: daemon + controller + proxy; client talks to :8100."""

    def __init__(self, scenario_name, telemetry_files):
        self.scenario_name = scenario_name
        self.telemetry_files = telemetry_files

    def run_arm(self, args):
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        telem_path = os.path.join(
            RESULTS_DIR,
            f"telemetry_{self.scenario_name}_rep{args._rep_index}_{ts}.jsonl")
        # remove stale shm state from any previous rep/arm: the daemon
        # recreates the state file, and a stale byte would leak the last
        # state into this arm's first poll
        for stale in (SHM_PATH, SHM_EXCLUDE_PIDS_PATH):
            try:
                os.unlink(stale)
            except FileNotFoundError:
                pass
            except OSError as exc:
                log(f"WARNING: could not remove {stale}: {exc}")
        daemon = popen_tracked(args, [DAEMON_BIN, "--shm-path", SHM_PATH,
                                      "--telemetry-out", telem_path],
                               "daemon")
        config = getattr(args, "controller_config", None) or CONFIG_TOML
        controller = popen_tracked(
            args, [sys.executable, "-m", "controller.controller",
                   "--config", os.path.relpath(config, REPO_ROOT)],
            "controller")
        self.telemetry_files.append(telem_path)

        result = {"samples": [], "telemetry_file": telem_path,
                  "note": None}
        monitor = None
        try:
            base = f"http://127.0.0.1:{PROXY_PORT}"
            if controller.poll() is not None:
                result["note"] = (f"controller exited early "
                                  f"rc={controller.returncode}")
                log(f"adaptive arm: {result['note']}")
                return self._finish(result, telem_path, None)
            if not harness.wait_health(base,
                                       timeout_s=ADAPTIVE_HEALTH_TIMEOUT_S):
                result["note"] = ("proxy did not become healthy within "
                                  f"{ADAPTIVE_HEALTH_TIMEOUT_S:.0f}s")
                log(f"adaptive arm: {result['note']}")
                return self._finish(result, telem_path, None)
            monitor = harness.HealthMonitor(base)
            monitor.start()
            gen = harness.LoadGenerator(base, duration_s=args.duration,
                                        concurrency=args.concurrency,
                                        n_predict=args.n_predict)
            out = gen.run()
            result["samples"] = out["samples"]
            result["wall_s"] = out["wall_s"]
            # stop the monitor BEFORE teardown so proxy shutdown is not
            # counted as a dead window
            dead = monitor.stop()
            monitor = None
            result["dead_ms"] = dead["dead_ms"]
            result["max_dead_window_ms"] = dead["max_dead_window_ms"]
        finally:
            if monitor is not None:
                monitor.stop()
            stop_proc(args, controller, "controller")
            stop_proc(args, daemon, "daemon")
            for port in (PROXY_PORT, *POOL_PORTS):
                harness.wait_port_free(port, timeout_s=10.0)
            args._procs = [(p, n) for p, n in args._procs
                           if p not in (controller, daemon)]
        return self._finish(result, telem_path, monitor)

    def _finish(self, result, telem_path, monitor):
        if monitor is not None:
            dead = monitor.stop()
            result["dead_ms"] = dead["dead_ms"]
            result["max_dead_window_ms"] = dead["max_dead_window_ms"]
        else:
            result.setdefault("dead_ms", 0.0)
            result.setdefault("max_dead_window_ms", 0.0)
        result["telemetry"] = parse_telemetry(telem_path)
        result["transitions"] = result["telemetry"]["transitions"]
        result["summary"] = stats.summarize_arm(result["samples"])
        return result


def parse_telemetry(path):
    """Parse a daemon telemetry JSONL (INTERFACES section 3): state transition
    count, peak temperature, seconds with thermal_active true."""
    out = {"transitions": 0, "peak_temp_c": None, "throttle_s": 0.0,
           "samples": 0}
    prev_state = None
    prev_ts = None
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out["samples"] += 1
                state = row.get("state")
                if prev_state is not None and state != prev_state:
                    out["transitions"] += 1
                prev_state = state
                gpu = row.get("gpu") or {}
                temp = gpu.get("temp_c")
                if temp is not None and (out["peak_temp_c"] is None
                                         or temp > out["peak_temp_c"]):
                    out["peak_temp_c"] = temp
                ts = row.get("ts_ms")
                if gpu.get("thermal_active") and prev_ts is not None \
                        and ts is not None:
                    out["throttle_s"] += max(0.0, (ts - prev_ts) / 1000.0)
                if ts is not None:
                    prev_ts = ts
    except FileNotFoundError:
        pass
    return out


# --- preflight -----------------------------------------------------------------

def load_server_paths():
    """Load [server] binary/model from config/ebpf-telem.toml (the single
    source of truth). Returns repo-root-absolute paths. Raises ValueError
    with a message naming the config key on any problem."""
    try:
        from controller.profiles import load_config
    except ImportError as exc:
        raise ValueError(f"cannot import controller.profiles ({exc}); "
                         f"the controller package is required to read "
                         f"{os.path.relpath(CONFIG_TOML, REPO_ROOT)}")
    try:
        cfg = load_config(CONFIG_TOML)
        binary, model = cfg.server_binary, cfg.server_model
    except FileNotFoundError:
        raise ValueError(f"config not found: {CONFIG_TOML}")
    except KeyError as exc:
        raise ValueError(f"{os.path.relpath(CONFIG_TOML, REPO_ROOT)} is "
                         f"missing the [server] {exc} key")
    except Exception as exc:
        raise ValueError(f"cannot parse {CONFIG_TOML}: {exc}")

    def _resolve(p):
        return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)

    return _resolve(binary), _resolve(model)


def preflight(args):
    """Verify required binaries exist; fail with actionable messages."""
    errors = []
    try:
        args.server_binary, args.server_model = load_server_paths()
        if not os.path.exists(args.server_binary):
            errors.append(f"llama-server not found at {args.server_binary} "
                          f"(from [server] binary in "
                          f"{os.path.relpath(CONFIG_TOML, REPO_ROOT)})")
        if not os.path.exists(args.server_model):
            errors.append(f"model not found at {args.server_model} "
                          f"(from [server] model in "
                          f"{os.path.relpath(CONFIG_TOML, REPO_ROOT)})")
    except ValueError as exc:
        errors.append(str(exc))
    if not os.path.exists(DAEMON_BIN):
        errors.append(f"daemon not found at {DAEMON_BIN}")
    if not os.path.isdir(CONTROLLER_DIR):
        errors.append(f"controller package not found at {CONTROLLER_DIR}")
    if not os.path.exists(CONFIG_TOML):
        errors.append(f"controller config not found at {CONFIG_TOML}")
    spec = scenarios.SCENARIOS[args.scenario]
    if spec["needs_cpu_hog"] and not os.path.exists(scenarios.CPU_HOG):
        errors.append(f"cpu_hog not built at {scenarios.CPU_HOG}")
    if spec["needs_gpu_noise"]:
        if not os.path.exists(TRITON_PYTHON):
            errors.append(f"torch venv interpreter not found at "
                          f"{TRITON_PYTHON} (required for gpu_burn)")
        else:
            args.gpu_python = TRITON_PYTHON
    if errors:
        for e in errors:
            print(f"preflight ERROR: {e}", file=sys.stderr)
        print("\nRun scripts/setup.sh first to build/check all components.",
              file=sys.stderr)
        sys.exit(2)


# --- CLI ------------------------------------------------------------------------

def build_parser():
    ap = argparse.ArgumentParser(
        prog="python3 -m benchmarks.runner",
        description="Paired interleaved benchmark runner "
                    "(docs/METHODOLOGY.md).")
    ap.add_argument("--scenario", choices=sorted(scenarios.SCENARIOS),
                    help="scenario to run")
    ap.add_argument("--reps", type=int, default=4,
                    help="paired repetitions (default 4)")
    ap.add_argument("--duration", type=float, default=None,
                    help="seconds per measurement arm "
                         "(default 30; thermal default 120)")
    ap.add_argument("--n-predict", type=int, default=None,
                    help="tokens per request (default 64; "
                         "cpu_inference default 48)")
    ap.add_argument("--concurrency", type=int, default=None,
                    help="client concurrency (default 1; "
                         "gpu_contention default 4)")
    ap.add_argument("--output", default=None,
                    help="results JSON (default results/<scenario>_<ts>.json)")
    ap.add_argument("--static-args", default="",
                    help="extra llama-server args for the static arm")
    ap.add_argument("--list", action="store_true",
                    help="list scenarios and exit")
    return ap


def print_summary(result):
    s = result["stats"]
    print("\n" + "=" * 72)
    print(f"SCENARIO: {result['scenario']}   reps={len(result['reps'])}   "
          f"primary={s['primary_metric']}")
    print("=" * 72)
    hdr = f"{'arm':<10}{'n':>6}{'avail':>8}{'tok/s':>9}{'P50ms':>9}" \
          f"{'P95ms':>9}{'P99ms':>9}"
    print(hdr)
    print("-" * 72)
    for arm in ("static", "adaptive"):
        a = s[arm]
        fmt = lambda v: f"{v:9.1f}" if v is not None else f"{'-':>9}"
        print(f"{arm:<10}{a['n']:>6}{a['availability']:>8.2f}"
              f"{fmt(a['mean_tok_s'])}{fmt(a['p50_latency_ms'])}"
              f"{fmt(a['p95_latency_ms'])}{fmt(a['p99_latency_ms'])}")
    p = s["paired"]
    print("-" * 72)
    lo, hi = p["ci95"]
    print(f"paired delta (adaptive - static) of {p['metric']}: "
          f"n={p['n_pairs']} mean={p['mean_delta'] if p['mean_delta'] is not None else float('nan'):.3f} "
          f"CI95=[{lo if lo is not None else float('nan'):.3f}, "
          f"{hi if hi is not None else float('nan'):.3f}]")
    w = p["wilcoxon"]
    if w["p"] is not None:
        print(f"Wilcoxon signed-rank: n={w['n']} z={w['z']:.3f} p={w['p']:.4f}")
    else:
        print("Wilcoxon signed-rank: insufficient nonzero pairs")
    print(f"claim (CI excludes 0): {'YES' if p['claim_supported'] else 'no'}")
    print(f"adaptive transitions total: {s['transitions_total']}   "
          f"dead-window total: {s['dead_ms_total']:.0f} ms   "
          f"max dead window: {s['dead_ms_max']:.0f} ms")
    for i, rep in enumerate(result["reps"]):
        extras = []
        if rep.get("peak_temp_c") is not None:
            extras.append(f"peak_temp={rep['peak_temp_c']}C")
        if rep.get("throttle_s"):
            extras.append(f"throttle={rep['throttle_s']:.1f}s")
        if "dead_window_ok" in rep:
            extras.append(f"dead<=2s: {rep['dead_window_ok']}")
        print(f"  rep {i}: order={'-'.join(rep['order'])} "
              f"transitions={rep.get('transitions', 0)} "
              f"dead_ms={rep.get('dead_ms', 0.0):.0f} "
              + " ".join(extras))
    print(f"\nresults written to {result['_output_path']}")
    print("=" * 72)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.list:
        for name, spec in sorted(scenarios.SCENARIOS.items()):
            print(f"{name:<20} primary={spec['primary_metric']}")
            print(f"{'':<20} {spec['description']}")
        return 0
    if not args.scenario:
        print("error: --scenario is required (or use --list)",
              file=sys.stderr)
        return 2

    spec = scenarios.SCENARIOS[args.scenario]
    if args.duration is None:
        args.duration = spec["default_duration"] or 30.0
    if args.concurrency is None:
        args.concurrency = spec["default_concurrency"] or 1
    if args.n_predict is None:
        args.n_predict = spec.get("default_n_predict") or 64
    if args.reps < 1:
        print("error: --reps must be >= 1", file=sys.stderr)
        return 2

    # runner-managed state (scenario functions rely on these)
    args._procs = []
    args._log_fhs = []
    args.controller_config = None
    args._rep_index = 0
    args._arm_order = ["static", "adaptive"]
    args._popen = lambda cmd, name, pipe=False: popen_tracked(
        args, cmd, name, pipe=pipe)
    args._stop_proc = lambda proc: stop_proc(args, proc)
    args.gpu_python = None

    preflight(args)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    static_args = shlex.split(args.static_args)
    static_ctx = StaticArmContext(static_args)
    telemetry_files = []
    adaptive_ctx = AdaptiveArmContext(args.scenario, telemetry_files)

    result = {
        "scenario": args.scenario,
        "started_at": datetime.datetime.now().isoformat(),
        "args": {
            "reps": args.reps, "duration": args.duration,
            "n_predict": args.n_predict, "concurrency": args.concurrency,
            "static_args": args.static_args,
        },
        "reps": [],
        "telemetry_files": telemetry_files,
    }

    log(f"scenario={args.scenario} reps={args.reps} "
        f"duration={args.duration}s concurrency={args.concurrency} "
        f"n_predict={args.n_predict}")

    try:
        for rep_i in range(args.reps):
            args._rep_index = rep_i
            # alternate arm order per rep: S,A then A,S then S,A ...
            args._arm_order = (["static", "adaptive"] if rep_i % 2 == 0
                               else ["adaptive", "static"])
            log(f"rep {rep_i}: order={'-'.join(args._arm_order)}")
            harness.wait_vram_free(MIN_FREE_VRAM_MB, log=log)
            rep = {"order": list(args._arm_order)}
            try:
                out = spec["fn"](args, static_ctx, adaptive_ctx)
            finally:
                # never leave noise running, even if an arm raised
                cleanup_all(args)
            rep.update(out)
            rep["transitions"] = rep.get("adaptive", {}).get(
                "transitions", 0)
            rep["dead_ms"] = rep.get("adaptive", {}).get("dead_ms", 0.0)
            result["reps"].append(rep)
            log(f"rep {rep_i} done: transitions={rep['transitions']} "
                f"dead_ms={rep['dead_ms']:.0f}")
            if rep_i < args.reps - 1:
                log(f"cooldown {COOLDOWN_S:.0f}s")
                time.sleep(COOLDOWN_S)
    except KeyboardInterrupt:
        log("interrupted; writing partial results")
    finally:
        cleanup_all(args)

    result["stats"] = stats.paired_analysis(result["reps"],
                                            metric=spec["primary_metric"])
    output = args.output or os.path.join(
        RESULTS_DIR,
        f"{args.scenario}_"
        f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(output, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    result["_output_path"] = output

    print_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
