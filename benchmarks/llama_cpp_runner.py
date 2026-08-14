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
    client: LlamaCppClient,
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
            controller.apply_profile(state)
        except LlamaServerError as e:
            r = RunResult(scenario=scenario, mode="sweep", profile=profile.name, error=str(e))
            results.append(r)
            print(f"    ERROR applying {profile.name}: {e}")
            continue
        r = run_completions(client, prompt, n_predict, warmup, iterations)
        r.scenario, r.mode, r.profile = scenario, "sweep", profile.name
        r.state_transitions = controller.transition_count
        r.restarts = controller.restart_count
        results.append(r)
        print(f"    {profile.name:<14} P50={r.p50_ms:.2f}ms P99={r.p99_ms:.2f}ms TPS={r.mean_tps:.1f}")
    return results


def run_static(
    controller: LlamaCppController,
    client: LlamaCppClient,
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
    controller.apply_profile(state)
    r = run_completions(client, prompt, n_predict, warmup, iterations)
    r.scenario, r.mode, r.profile = scenario, "static", "optimistic"
    r.state_transitions = controller.transition_count
    r.restarts = controller.restart_count
    print(f"  [{scenario}] static(optimistic)  P50={r.p50_ms:.2f}ms P99={r.p99_ms:.2f}ms TPS={r.mean_tps:.1f}")
    return r


def run_adaptive(
    controller: LlamaCppController,
    client: LlamaCppClient,
    writer: ShmWriter,
    prompt: str,
    n_predict: int,
    warmup: int,
    iterations: int,
    scenario: str,
    forced_state: HardwareState,
) -> RunResult:
    r = RunResult(scenario=scenario, mode="adaptive", profile=STATE_PROFILE[forced_state])
    # Simulate the daemon detecting the scenario's hardware condition.
    writer.write_state(forced_state)
    if not controller.wait_state(forced_state, timeout=120.0):
        r.error = f"controller did not reach {forced_state.name}"
        return r
    for _ in range(warmup):
        try:
            client.complete(prompt, n_predict=n_predict)
        except LlamaServerError:
            break
    for _ in range(iterations):
        t0 = time.perf_counter()
        try:
            body = client.complete(prompt, n_predict=n_predict)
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
    print(f"  [{scenario}] adaptive({r.profile}) P50={r.p50_ms:.2f}ms P99={r.p99_ms:.2f}ms TPS={r.mean_tps:.1f}")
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
    parser.add_argument("--no-simulate-shm", action="store_true",
                        help="force adaptive state via apply_profile instead of SHM bytes")
    parser.add_argument("--scenarios", default="baseline,cache_thrash,vram_saturation,thermal_stress",
                        help="comma-separated subset of scenarios")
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
    )
    client = LlamaCppClient(host=args.host, port=args.port)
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
    try:
        for scenario in scenarios:
            forced_state = SCENARIO_STATE[scenario]
            noise_fn = None
            if injector is not None and scenario != "baseline":
                noise_fn = injector.make_scenario_fn(scenario)

            print(f"\n{'='*60}\nScenario: {scenario}\n{'='*60}")
            if noise_fn:
                noise_fn("start")
                time.sleep(1.0)
            try:
                sweep = run_profile_sweep(
                    controller, client, profiles, args.prompt, args.n_predict,
                    args.num_warmup, args.num_iterations, scenario, noise_fn,
                    writer=writer,
                )
                static = run_static(
                    controller, client, args.prompt, args.n_predict,
                    args.num_warmup, args.num_iterations, scenario,
                    writer=writer,
                )
                if args.no_simulate_shm:
                    writer.write_state(forced_state)
                    controller.apply_profile(forced_state)
                    adaptive = run_completions(client, args.prompt, args.n_predict,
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
                            controller, client, writer, args.prompt, args.n_predict,
                            args.num_warmup, args.num_iterations, scenario, forced_state,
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
        writer.close()

    payload = {
        "runtime": "llama.cpp",
        "server": args.server,
        "model": args.model,
        "num_iterations": args.num_iterations,
        "profiles": {
            state.name.lower(): asdict(profiles[state]) for state in HardwareState
        },
        "results": [asdict(r) for r in all_results],
    }
    with open(args.output, "w") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 72)
    print("SUMMARY (P50 ms / P99 ms / TPS)")
    print(f"{'scenario':<16} {'mode':<10} {'profile':<14} {'P50':<9} {'P99':<9} {'TPS':<9}")
    print("-" * 72)
    for r in all_results:
        print(f"{r.scenario:<16} {r.mode:<10} {r.profile:<14} "
              f"{r.p50_ms:<9.2f} {r.p99_ms:<9.2f} {r.mean_tps:<9.1f}")
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
