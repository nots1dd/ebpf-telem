"""
Run comprehensive benchmarks comparing static vs adaptive kernel dispatch.

Tests all 5 kernel variants under each noise scenario and compares
static (always optimistic) vs adaptive (state-matched) dispatch.

Usage:
    triton-env/bin/python -m benchmarks.run_all --output results.json --num-iterations 50
"""

import argparse
import torch
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.harness import BenchmarkHarness, BenchmarkResult
from benchmarks.noise_injector import NoiseInjector
from triton_kernels.portfolio import (
    HardwareState,
    get_kernel_for_state,
    build_dynamic_portfolio,
)

STATE_KERNEL_MAP = {
    HardwareState.OPTIMISTIC: "optimistic",
    HardwareState.CPU_CACHE_STARVED: "cpu_starved",
    HardwareState.GPU_L2_THRASHED: "l2_thrashed",
    HardwareState.VRAM_SATURATED: "vram_saturated",
    HardwareState.GPU_THERMAL_THROTTLED: "thermal",
}


class KernelDispatcher:
    def __init__(self):
        self._portfolio = build_dynamic_portfolio()
        self._transition_count = 0
        self._current_state = HardwareState.OPTIMISTIC
        self._kernel_counts = {}

    def dispatch_attention(self, Q, K, V, IS_CAUSAL=False):
        return self._portfolio.dispatch(
            state=self._current_state, Q=Q, K=K, V=V, IS_CAUSAL=IS_CAUSAL
        )

    def set_state(self, state: HardwareState):
        if state != self._current_state:
            self._transition_count += 1
            self._current_state = state
        self._kernel_counts[state.name] = self._kernel_counts.get(state.name, 0) + 1

    @property
    def transition_count(self):
        return self._transition_count

    @property
    def kernel_counts(self):
        return self._kernel_counts


def run_kernel_sweep(harness, seq_len, batch_size, num_warmup, num_iterations, injector):
    results = []
    harness._dispatcher = None

    scenarios = [
        ("baseline", None),
        ("cache_thrash", injector.make_scenario_fn("cache_thrash")),
        ("vram_saturation", injector.make_scenario_fn("vram_saturation")),
        ("thermal_stress", injector.make_scenario_fn("thermal_stress")),
    ]

    for scenario_name, noise_fn in scenarios:
        for state in HardwareState:
            kernel_name = STATE_KERNEL_MAP[state]
            label = f"{scenario_name}_{kernel_name}_s{seq_len}_b{batch_size}"

            def make_kernel_fn(s):
                def fn(Q, K, V, IS_CAUSAL=False):
                    return get_kernel_for_state(s, Q=Q, K=K, V=V, IS_CAUSAL=IS_CAUSAL)
                return fn

            harness._model_fn = make_kernel_fn(state)
            result = harness.run_single(
                scenario=label,
                mode=kernel_name,
                num_tokens=seq_len,
                batch_size=batch_size,
                num_warmup=num_warmup,
                num_iterations=num_iterations,
                noise_fn=noise_fn,
            )
            results.append((scenario_name, kernel_name, result))
            print(
                f"  {scenario_name:<18} {kernel_name:<16} "
                f"P50={result.p50_ms:.2f}ms  P99={result.p99_ms:.2f}ms  "
                f"TPS={result.throughput_tps:.1f}"
            )

    return results


def run_adaptive_benchmark(harness, seq_len, batch_size, num_warmup, num_iterations, injector):
    print(f"\n--- Adaptive dispatch (seq={seq_len}, batch={batch_size}) ---")

    dispatcher = KernelDispatcher()
    harness._dispatcher = dispatcher
    harness._model_fn = None

    scenarios = [
        ("baseline", None),
        ("cache_thrash", injector.make_scenario_fn("cache_thrash")),
        ("vram_saturation", injector.make_scenario_fn("vram_saturation")),
        ("thermal_stress", injector.make_scenario_fn("thermal_stress")),
    ]

    adaptive_results = []
    for scenario_name, noise_fn in scenarios:
        state_map = {
            "baseline": HardwareState.OPTIMISTIC,
            "cache_thrash": HardwareState.CPU_CACHE_STARVED,
            "vram_saturation": HardwareState.VRAM_SATURATED,
            "thermal_stress": HardwareState.GPU_THERMAL_THROTTLED,
        }
        forced_state = state_map.get(scenario_name, HardwareState.OPTIMISTIC)

        def make_noise_fn(nf, fs):
            def fn(action):
                if action == "start" and nf:
                    nf("start")
                if action == "start":
                    dispatcher.set_state(fs)
                if action == "stop":
                    dispatcher.set_state(HardwareState.OPTIMISTIC)
                    if nf:
                        nf("stop")
            return fn

        combined_fn = make_noise_fn(noise_fn, forced_state)

        result = harness.run_single(
            scenario=f"adaptive_{scenario_name}_s{seq_len}_b{batch_size}",
            mode="adaptive",
            num_tokens=seq_len,
            batch_size=batch_size,
            num_warmup=num_warmup,
            num_iterations=num_iterations,
            noise_fn=combined_fn,
        )
        adaptive_results.append((scenario_name, result))
        print(
            f"  {scenario_name:<18} adaptive     "
            f"P50={result.p50_ms:.2f}ms  P99={result.p99_ms:.2f}ms  "
            f"TPS={result.throughput_tps:.1f}"
        )

    harness._dispatcher = None
    return adaptive_results


def main():
    parser = argparse.ArgumentParser(description="Adaptive Kernel Benchmark Suite")
    parser.add_argument("--output", type=str, default="benchmark_results.json")
    parser.add_argument("--num-iterations", type=int, default=50)
    parser.add_argument("--num-warmup", type=int, default=5)
    args = parser.parse_args()

    harness = BenchmarkHarness(output_path=args.output)
    injector = NoiseInjector()

    print("=" * 80)
    print("ADAPTIVE KERNEL BENCHMARK SUITE")
    print("=" * 80)

    all_results = []
    seq_lengths = [128, 256]
    batch_sizes = [1, 4]

    for seq_len in seq_lengths:
        for batch_size in batch_sizes:
            print(f"\n{'='*60}")
            print(f"Configuration: seq_len={seq_len}, batch_size={batch_size}")
            print(f"{'='*60}")

            print(f"\n--- Per-kernel sweep ---")
            sweep = run_kernel_sweep(
                harness, seq_len, batch_size,
                args.num_warmup, args.num_iterations, injector
            )
            all_results.extend(sweep)

            adaptive = run_adaptive_benchmark(
                harness, seq_len, batch_size,
                args.num_warmup, args.num_iterations, injector
            )
            all_results.extend([(s, HardwareState.OPTIMISTIC.name.lower(), r) for s, r in adaptive])

    print_summary_table(all_results)

    harness.print_summary()
    harness.save_results(args.output)
    print(f"\nResults saved to {args.output}")


def print_summary_table(all_results):
    from collections import defaultdict

    print("\n" + "=" * 100)
    print("PER-SCENARIO KERNEL COMPARISON")
    print("=" * 100)

    grouped = defaultdict(list)
    for scenario, kernel, result in all_results:
        base = scenario.rsplit("_s", 1)[0] if "_s" in scenario else scenario
        grouped[base].append((kernel, result))

    for scenario_name in sorted(grouped.keys()):
        entries = grouped[scenario_name]
        print(f"\n  {scenario_name}")
        print(f"  {'Kernel':<18} {'P50 (ms)':<10} {'P90 (ms)':<10} {'P99 (ms)':<10} {'TPS':<12}")
        print(f"  {'-'*60}")
        for kernel, r in sorted(entries, key=lambda x: x[1].p99_ms):
            print(
                f"  {kernel:<18} {r.p50_ms:<10.2f} {r.p90_ms:<10.2f} "
                f"{r.p99_ms:<10.2f} {r.throughput_tps:<12.1f}"
            )

    print("\n" + "=" * 100)


if __name__ == "__main__":
    main()
