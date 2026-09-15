"""
llama.cpp adaptive inference benchmark suite.

Drives a real `llama-server` through `llama_cpp_plugin.LlamaCppController`
under the same hardware-noise scenarios as the legacy Triton suite and
compares three modes:

1. **Per-profile sweep** -- each state's llama-server profile, measured under
   each noise scenario.
2. **Static baseline** -- the OPTIMISTIC profile applied unconditionally.
3. **Adaptive** -- the controller reacts to hardware-state transitions and
   restarts the server with the matching profile (state transitions are
   simulated by writing the SHM byte, exactly what the daemon does live).

Co-tenant mode (--co-tenant-server):
    Instead of synthetic torch noise, launches a real second `llama-server`
    as a co-tenant on a separate port. The co-tenant holds full GPU offload
    and runs sustained completions, producing realistic VRAM pressure and
    compute contention. This is production-faithful: the adaptive profile
    switch must beat a fixed profile while competing for the same GPU.

Usage:
    python -m benchmarks.llama_cpp_runner \
        --server /path/to/llama-server \
        --model /path/to/model.gguf \
        --output results_llamacpp.json

Requirements:
- A built llama.cpp (`llama-server`) and a GGUF model.
- No torch/triton needed for the CPU-only scenarios. The torch-dependent
  noise scenarios (vram_saturation, thermal_stress) are skipped when torch
  is unavailable, so this suite runs on constrained/CPU-only systems.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llama_cpp_plugin import (
    DEFAULT_SHM_PATH,
    HardwareState,
    LlamaCppClient,
    LlamaCppController,
    LlamaServerError,
    ShmWriter,
    default_profiles,
    profile_for_state,
    timings_to_tokens_per_sec,
)

logger = logging.getLogger("llama_cpp_runner")


class CoTenant:
    """Manages a second llama-server as a production-faithful GPU co-tenant.

    The co-tenant holds a full offload on the same GPU and runs a sustained
    completion workload in a background thread, producing realistic VRAM
    pressure and compute contention without synthetic torch noise.
    """

    def __init__(
        self,
        server_binary: str,
        model_path: str,
        port: int = 8091,
        host: str = "127.0.0.1",
        n_predict: int = 128,
        prompt: str = "The future of computing is ",
        log_path: Optional[str] = None,
    ):
        self._server_binary = server_binary
        self._model_path = model_path
        self._port = port
        self._host = host
        self._n_predict = n_predict
        self._prompt = prompt
        self._log_path = log_path
        self._proc: Optional[subprocess.Popen] = None
        self._client: Optional[LlamaCppClient] = None
        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._completions = 0
        self._errors = 0

    def start(self, startup_timeout: float = 60.0) -> bool:
        args = [
            self._server_binary,
            "--model", self._model_path,
            "--host", self._host,
            "--port", str(self._port),
            "--n-gpu-layers", "999",
            "--flash-attn", "on",
        ]
        log_dest = self._log_path and open(self._log_path, "ab") or subprocess.DEVNULL
        self._proc = subprocess.Popen(
            args, stdout=log_dest, stderr=subprocess.STDOUT, start_new_session=True,
        )
        self._client = LlamaCppClient(host=self._host, port=self._port, retries=1, retry_delay=0.5)
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                logger.error("co-tenant exited during startup (rc=%s)", self._proc.poll())
                return False
            if self._client.health():
                time.sleep(0.1)
                if self._proc.poll() is not None:
                    logger.error("co-tenant crashed after /health")
                    return False
                self._stop.clear()
                self._worker = threading.Thread(target=self._workload_loop, daemon=True)
                self._worker.start()
                logger.info("co-tenant ready on port %d", self._port)
                return True
            time.sleep(0.5)
        logger.error("co-tenant did not become healthy within %.0fs", startup_timeout)
        self.stop()
        return False

    def _workload_loop(self):
        while not self._stop.is_set():
            try:
                self._client.complete(self._prompt, n_predict=self._n_predict)
                self._completions += 1
            except LlamaServerError:
                self._errors += 1
            self._stop.wait(0.1)

    def stop(self):
        self._stop.set()
        if self._worker:
            self._worker.join(timeout=5)
            self._worker = None
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._proc = None

    @property
    def completions(self) -> int:
        return self._completions

    @property
    def errors(self) -> int:
        return self._errors

    @property
    def client(self) -> LlamaCppClient:
        return self._client


STATE_PROFILE = {
    HardwareState.OPTIMISTIC: "optimistic",
    HardwareState.CPU_CACHE_STARVED: "cpu_starved",
    HardwareState.GPU_L2_THRASHED: "l2_thrashed",
    HardwareState.VRAM_SATURATED: "vram_saturated",
    HardwareState.GPU_THERMAL_THROTTLED: "thermal",
}

SCENARIO_STATE = {
    "baseline": HardwareState.OPTIMISTIC,
    "cache_thrash": HardwareState.CPU_CACHE_STARVED,
    "vram_saturation": HardwareState.VRAM_SATURATED,
    "thermal_stress": HardwareState.GPU_THERMAL_THROTTLED,
}


@dataclass
class RunResult:
    scenario: str
    mode: str
    profile: str
    latencies_ms: List[float] = field(default_factory=list)
    tokens_per_sec: List[float] = field(default_factory=list)
    p50_ms: float = 0.0
    p90_ms: float = 0.0
    p99_ms: float = 0.0
    mean_ms: float = 0.0
    mean_tps: float = 0.0
    state_transitions: int = 0
    restarts: int = 0
    repoints: int = 0
    apply_ms: float = 0.0
    apply_cost_tokens: float = 0.0
    error: Optional[str] = None

    def finalize(self):
        lat = sorted(self.latencies_ms)
        n = len(lat)
        if n:
            self.p50_ms = lat[n // 2]
            self.p90_ms = lat[int(n * 0.9)]
            self.p99_ms = lat[int(n * 0.99)]
            self.mean_ms = sum(lat) / n
        tps = [t for t in self.tokens_per_sec if t is not None]
        if tps:
            self.mean_tps = sum(tps) / len(tps)
        if self.apply_ms and self.mean_tps:
            # Tokens the dead flip window cost at this run's steady throughput.
            self.apply_cost_tokens = self.apply_ms * self.mean_tps / 1000.0
        return self


def run_completions(
    client: LlamaCppClient,
    prompt: str,
    n_predict: int,
    warmup: int,
    iterations: int,
) -> RunResult:
    """Run a generation loop against the currently-applied profile."""
    for _ in range(warmup):
        try:
            client.complete(prompt, n_predict=n_predict)
        except LlamaServerError:
            break

    res = RunResult(scenario="", mode="", profile="")
    for _ in range(iterations):
        t0 = time.perf_counter()
        try:
            body = client.complete(prompt, n_predict=n_predict)
        except LlamaServerError as e:
            res.error = str(e)
            break
        latency_ms = (time.perf_counter() - t0) * 1000.0
        res.latencies_ms.append(latency_ms)
        res.tokens_per_sec.append(
            timings_to_tokens_per_sec(body.get("timings")) or 0.0
        )
    return res.finalize()


def run_profile_sweep(
    controller: LlamaCppController,
    profiles: Dict[HardwareState, object],
    prompt: str,
    n_predict: int,
    warmup: int,
    iterations: int,
    scenario: str,
    noise_fn,
    writer: Optional[ShmWriter] = None,
) -> List[RunResult]:
    results = []
    for state in HardwareState:
        profile = profiles[state]
        label = f"{scenario}_{profile.name}"
        print(f"  [{scenario}] applying profile '{profile.name}' ...", flush=True)
        try:
            if writer is not None:
                writer.write_state(state)
            t0 = time.perf_counter()
            controller.apply_profile(state)
            apply_ms = (time.perf_counter() - t0) * 1000.0
        except LlamaServerError as e:
            r = RunResult(scenario=scenario, mode="sweep", profile=profile.name, error=str(e))
            results.append(r)
            print(f"    ERROR applying {profile.name}: {e}")
            continue
        r = run_completions(controller.client, prompt, n_predict, warmup, iterations)
        r.scenario, r.mode, r.profile = scenario, "sweep", profile.name
        r.state_transitions = controller.transition_count
        r.restarts = controller.restart_count
        r.repoints = controller.repoint_count
        r.apply_ms = apply_ms
        results.append(r)
        print(f"    {profile.name:<14} P50={r.p50_ms:.2f}ms P99={r.p99_ms:.2f}ms TPS={r.mean_tps:.1f} apply={apply_ms:.0f}ms restarts={r.restarts}")
    return results


def run_static(
    controller: LlamaCppController,
    prompt: str,
    n_predict: int,
    warmup: int,
    iterations: int,
    scenario: str,
    writer: Optional[ShmWriter] = None,
) -> RunResult:
    state = HardwareState.OPTIMISTIC
    if writer is not None:
        writer.write_state(state)
    t0 = time.perf_counter()
    controller.apply_profile(state)
    apply_ms = (time.perf_counter() - t0) * 1000.0
    r = run_completions(controller.client, prompt, n_predict, warmup, iterations)
    r.scenario, r.mode, r.profile = scenario, "static", "optimistic"
    r.state_transitions = controller.transition_count
    r.restarts = controller.restart_count
    r.repoints = controller.repoint_count
    r.apply_ms = apply_ms
    print(f"  [{scenario}] static(optimistic)  P50={r.p50_ms:.2f}ms P99={r.p99_ms:.2f}ms TPS={r.mean_tps:.1f} apply={apply_ms:.0f}ms restarts={r.restarts}")
    return r


def run_adaptive(
    controller: LlamaCppController,
    writer: ShmWriter,
    prompt: str,
    n_predict: int,
    warmup: int,
    iterations: int,
    scenario: str,
    forced_state: HardwareState,
    prewarm_target: bool = True,
) -> RunResult:
    r = RunResult(scenario=scenario, mode="adaptive", profile=STATE_PROFILE[forced_state])
    # Production-faithful lead-in: the daemon's dwell/warn window gives the
    # controller time to bring the next state's member up before the byte
    # flips. Pre-warm the target (without activating it), then flip.
    if prewarm_target:
        if not controller.prewarm_state(forced_state, timeout=60.0):
            logger.warning(
                "%s adaptive: could not pre-warm %s; measuring a cold flip",
                scenario, forced_state.name,
            )
    # Simulate the daemon detecting the scenario's hardware condition.
    writer.write_state(forced_state)
    t0 = time.perf_counter()
    if not controller.wait_state(forced_state, timeout=120.0):
        r.error = f"controller did not reach {forced_state.name}"
        return r
    apply_ms = (time.perf_counter() - t0) * 1000.0
    r.apply_ms = apply_ms
    for _ in range(warmup):
        try:
            controller.client.complete(prompt, n_predict=n_predict)
        except LlamaServerError:
            break
    for _ in range(iterations):
        t0 = time.perf_counter()
        try:
            body = controller.client.complete(prompt, n_predict=n_predict)
        except LlamaServerError as e:
            r.error = str(e)
            break
        r.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        r.tokens_per_sec.append(timings_to_tokens_per_sec(body.get("timings")) or 0.0)
    writer.write_state(HardwareState.OPTIMISTIC)
    controller.wait_state(HardwareState.OPTIMISTIC, timeout=120.0)
    r.finalize()
    r.state_transitions = controller.transition_count
    r.restarts = controller.restart_count
    r.repoints = controller.repoint_count
    print(f"  [{scenario}] adaptive({r.profile}) P50={r.p50_ms:.2f}ms P99={r.p99_ms:.2f}ms TPS={r.mean_tps:.1f} apply={apply_ms:.0f}ms restarts={r.restarts}")
    return r


def main():
    parser = argparse.ArgumentParser(description="llama.cpp Adaptive Inference Benchmark")
    parser.add_argument("--server", required=True, help="path to llama-server binary")
    parser.add_argument("--model", required=True, help="path to GGUF model")
    parser.add_argument("--output", default="benchmark_results_llamacpp.json")
    parser.add_argument("--prompt", default="The future of computing is ")
    parser.add_argument("--n-predict", type=int, default=128)
    parser.add_argument("--num-iterations", type=int, default=10)
    parser.add_argument("--num-warmup", type=int, default=2)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--shm-path", default=DEFAULT_SHM_PATH)
    parser.add_argument("--profiles-toml", default=None,
                        help="optional TOML overrides for the state->profile map")
    parser.add_argument("--co-tenant-server", default=None,
                        help="path to a SECOND llama-server binary run as a resident, "
                             "production-faithful co-tenant (holds real full-offload VRAM "
                             "and runs a sustained completion workload on the same "
                             "GPU/CPU) instead of the synthetic torch noise scenarios")
    parser.add_argument("--co-tenant-model", default=None,
                        help="GGUF model for the co-tenant (optional; defaults to the "
                             "main --model path)")
    parser.add_argument("--co-tenant-predict", type=int, default=128,
                        help="n_predict for each co-tenant completion (default 128)")
    parser.add_argument("--co-tenant-port", type=int, default=8091,
                        help="HTTP port for the co-tenant llama-server (default 8091)")
    parser.add_argument("--no-simulate-shm", action="store_true",
                        help="force adaptive state via apply_profile instead of SHM bytes")
    parser.add_argument("--no-adaptive-prewarm", action="store_true",
                        help="skip the production-faithful pre-warm lead-in so the "
                             "adaptive phase measures a cold flip from the current pool")
    parser.add_argument("--scenarios", default="baseline,cache_thrash,vram_saturation,thermal_stress",
                        help="comma-separated subset of scenarios")
    parser.add_argument("--warm-budget", type=int, default=4,
                        help="controller warm-pool budget: concurrent standby llama-server "
                             "instances besides the active one (default 4)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        from benchmarks.noise_injector import NoiseInjector
        injector = NoiseInjector()
    except ImportError:
        logger.warning("torch unavailable; vram_saturation/thermal_stress scenarios will be skipped")
        injector = None

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    use_co_tenant = args.co_tenant_server is not None
    if use_co_tenant:
        co_tenant = CoTenant(
            server_binary=args.co_tenant_server,
            model_path=args.co_tenant_model or args.model,
            port=args.co_tenant_port,
            n_predict=args.co_tenant_predict,
            log_path=os.path.join(os.path.dirname(args.output) or ".", "co-tenant-server.log"),
        )
        logger.info("Co-tenant will run on port %d (replaces torch noise)", args.co_tenant_port)
    else:
        co_tenant = None
        if injector is None:
            scenarios = [s for s in scenarios if s in ("baseline", "cache_thrash")]

    profiles = default_profiles()
    if args.profiles_toml:
        from llama_cpp_plugin import load_profiles_from_toml
        profiles = load_profiles_from_toml(args.profiles_toml)
        logger.info("Loaded profile overrides from %s", args.profiles_toml)

    controller = LlamaCppController(
        server_binary=args.server,
        model_path=args.model,
        shm_path=args.shm_path,
        profiles=profiles,
        host=args.host,
        port=args.port,
        server_log_path=os.path.join(os.path.dirname(args.output) or ".", "llama-server.log"),
        warm_budget=args.warm_budget,
    )
    writer = ShmWriter(args.shm_path)

    print("=" * 72)
    print("LLAMA.CPP ADAPTIVE INFERENCE BENCHMARK")
    print(f"server: {args.server}")
    print(f"model:  {args.model}")
    print("=" * 72)

    stop = threading.Event()
    poll_thread: Optional[threading.Thread] = None
    # Bootstrap: start llama-server with the OPTIMISTIC profile directly.
    # The controller's background poll loop is deliberately NOT running yet --
    # the per-profile sweep and static phases call apply_profile() directly,
    # and a concurrent poll loop would read the (unchanged) SHM byte and
    # immediately revert the profile just applied, killing the server
    # mid-measurement. Only the adaptive phase runs the poll loop.
    writer.write_state(HardwareState.OPTIMISTIC)
    try:
        controller.apply_profile(HardwareState.OPTIMISTIC)
    except LlamaServerError as e:
        print(f"FATAL: controller could not start llama-server: {e}")
        sys.exit(1)
    if not controller.wait_state(HardwareState.OPTIMISTIC, timeout=10.0):
        print("FATAL: llama-server never became ready after startup")
        sys.exit(1)

    all_results: List[RunResult] = []
    co_tenant_started = False
    try:
        for scenario in scenarios:
            forced_state = SCENARIO_STATE[scenario]
            noise_fn = None
            if use_co_tenant and scenario not in ("baseline", "cache_thrash"):
                if not co_tenant_started:
                    if not co_tenant.start():
                        print(f"WARNING: co-tenant failed to start; skipping {scenario}")
                        continue
                    co_tenant_started = True
                print(f"  [co-tenant active: {co_tenant.completions} completions, {co_tenant.errors} errors]")
            elif injector is not None and scenario != "baseline":
                noise_fn = injector.make_scenario_fn(scenario)

            print(f"\n{'='*60}\nScenario: {scenario}\n{'='*60}")
            if noise_fn:
                noise_fn("start")
                time.sleep(1.0)
            try:
                sweep = run_profile_sweep(
                    controller, profiles, args.prompt, args.n_predict,
                    args.num_warmup, args.num_iterations, scenario, noise_fn,
                    writer=writer,
                )
                static = run_static(
                    controller, args.prompt, args.n_predict,
                    args.num_warmup, args.num_iterations, scenario,
                    writer=writer,
                )
                if args.no_simulate_shm:
                    writer.write_state(forced_state)
                    controller.apply_profile(forced_state)
                    adaptive = run_completions(controller.client, args.prompt, args.n_predict,
                                               args.num_warmup, args.num_iterations)
                    adaptive.scenario, adaptive.mode = scenario, "adaptive"
                    adaptive.profile = STATE_PROFILE[forced_state]
                    adaptive.state_transitions = controller.transition_count
                    adaptive.restarts = controller.restart_count
                else:
                    # Adaptive mode only: run the real poll loop so the
                    # controller reacts to SHM bytes exactly as in production.
                    stop = threading.Event()
                    poll_thread = threading.Thread(
                        target=controller.run, args=(stop,), daemon=True
                    )
                    poll_thread.start()
                    try:
                        adaptive = run_adaptive(
                            controller, writer, args.prompt, args.n_predict,
                            args.num_warmup, args.num_iterations, scenario,
                            forced_state, prewarm_target=not args.no_adaptive_prewarm,
                        )
                    finally:
                        stop.set()
                        poll_thread.join(timeout=5)
                        poll_thread = None
                all_results.extend(sweep + [static, adaptive])
            finally:
                if noise_fn:
                    noise_fn("stop")
    finally:
        stop.set()
        if poll_thread is not None:
            poll_thread.join(timeout=5)
        controller.shutdown()
        if co_tenant is not None:
            co_tenant.stop()
        writer.close()

    payload = {
        "runtime": "llama.cpp",
        "server": args.server,
        "model": args.model,
        "num_iterations": args.num_iterations,
        "warm_budget": args.warm_budget,
        "co_tenant": {
            "server": args.co_tenant_server,
            "model": args.co_tenant_model or args.model,
            "port": args.co_tenant_port,
            "completions": co_tenant.completions if co_tenant else 0,
            "errors": co_tenant.errors if co_tenant else 0,
        } if use_co_tenant else None,
        "profiles": {
            state.name.lower(): asdict(profiles[state]) for state in HardwareState
        },
        "pool": controller.pool_status(),
        "results": [asdict(r) for r in all_results],
    }
    with open(args.output, "w") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 72)
    print("SUMMARY (P50 ms / P99 ms / TPS)")
    print(f"{'scenario':<16} {'mode':<10} {'profile':<14} {'P50':<9} {'P99':<9} {'TPS':<9} {'apply_ms':<10} {'restarts':<9}")
    print("-" * 72)
    for r in all_results:
        print(f"{r.scenario:<16} {r.mode:<10} {r.profile:<14} "
              f"{r.p50_ms:<9.2f} {r.p99_ms:<9.2f} {r.mean_tps:<9.1f} "
              f"{r.apply_ms:<10.0f} {r.restarts:<9d}")
    pool = controller.pool_status()
    print(f"\nPool: budget={pool['budget']} size={pool['size']} active={pool['active']} "
          f"spawns={pool['spawns']} repoints={pool['repoints']}")
    if co_tenant is not None:
        print(f"Co-tenant: completions={co_tenant.completions} errors={co_tenant.errors}")
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
