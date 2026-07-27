#!/usr/bin/env python3
"""
Analyze benchmark results and generate comparison report.

Usage:
    triton-env/bin/python scripts/analyze_results.py results/benchmark_*.json
    triton-env/bin/python scripts/analyze_results.py benchmark_results.json
"""

import json
import sys
from collections import defaultdict
from tabulate import tabulate


def load_results(path: str) -> list:
    with open(path) as f:
        return json.load(f)


def parse_scenario(result):
    scenario = result["scenario"]
    mode = result["mode"]

    if scenario.startswith("adaptive_"):
        rest = scenario[len("adaptive_"):]
        name_part = rest.rsplit("_s", 1)[0]
        config = rest.rsplit("_s", 1)[1] if "_s" in rest else ""
        return name_part, config, "adaptive"

    if "_s" in scenario:
        name_part, config = scenario.rsplit("_s", 1)
    else:
        name_part = scenario
        config = ""

    known_scenarios = ["baseline", "cache_thrash", "vram_saturation", "thermal_stress"]
    known_kernels = ["optimistic", "cpu_starved", "l2_thrashed", "vram_saturated", "thermal"]

    noise_scenario = None
    kernel = None
    for ks in known_scenarios:
        if name_part.startswith(ks + "_"):
            noise_scenario = ks
            kernel = name_part[len(ks) + 1:]
            break

    if noise_scenario is None or kernel not in known_kernels:
        return name_part, config, mode

    return noise_scenario, config, kernel


def group_results(results):
    grouped = defaultdict(lambda: defaultdict(list))
    for r in results:
        name, config, mode = parse_scenario(r)
        grouped[config][(name, mode)].append(r)
    return grouped


def compute_stats(entries):
    if not entries:
        return {}
    p50s = [e["p50_ms"] for e in entries]
    p99s = [e["p99_ms"] for e in entries]
    tps = [e["throughput_tps"] for e in entries]
    return {
        "p50_mean": sum(p50s) / len(p50s),
        "p99_mean": sum(p99s) / len(p99s),
        "tps_mean": sum(tps) / len(tps),
    }


def print_kernel_comparison_table(grouped):
    print("\n" + "=" * 100)
    print("KERNEL PERFORMANCE BY NOISE SCENARIO (averaged across seq/batch configs)")
    print("=" * 100)

    kernels = ["optimistic", "cpu_starved", "l2_thrashed", "vram_saturated", "thermal"]
    scenarios = ["baseline", "cache_thrash", "vram_saturation", "thermal_stress"]

    table_data = []
    for scenario in scenarios:
        for kernel in kernels:
            key = (scenario, kernel)
            all_entries = []
            for config, entries in grouped.items():
                if key in entries:
                    all_entries.extend(entries[key])

            if all_entries:
                stats = compute_stats(all_entries)
                table_data.append([
                    scenario,
                    kernel,
                    f"{stats['p50_mean']:.3f}",
                    f"{stats['p99_mean']:.3f}",
                    f"{stats['tps_mean']:,.0f}",
                ])

    headers = ["Scenario", "Kernel", "Avg P50 (ms)", "Avg P99 (ms)", "Avg TPS"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))


def print_best_kernel_per_scenario(grouped):
    print("\n" + "=" * 100)
    print("BEST KERNEL PER SCENARIO (lowest P99 latency)")
    print("=" * 100)

    scenarios = ["baseline", "cache_thrash", "vram_saturation", "thermal_stress"]
    kernels = ["optimistic", "cpu_starved", "l2_thrashed", "vram_saturated", "thermal"]

    table_data = []
    for scenario in scenarios:
        best_kernel = None
        best_p99 = float("inf")
        best_tps = 0

        for kernel in kernels:
            key = (scenario, kernel)
            all_entries = []
            for config, entries in grouped.items():
                if key in entries:
                    all_entries.extend(entries[key])

            if all_entries:
                stats = compute_stats(all_entries)
                if stats["p99_mean"] < best_p99:
                    best_p99 = stats["p99_mean"]
                    best_kernel = kernel
                    best_tps = stats["tps_mean"]

        static_key = (scenario, "optimistic")
        static_entries = []
        for config, entries in grouped.items():
            if static_key in entries:
                static_entries.extend(entries[static_key])

        static_p99 = 0
        if static_entries:
            static_stats = compute_stats(static_entries)
            static_p99 = static_stats["p99_mean"]

        reduction = 0
        if static_p99 > 0 and best_p99 < static_p99:
            reduction = (1 - best_p99 / static_p99) * 100

        table_data.append([
            scenario,
            best_kernel or "N/A",
            f"{best_p99:.3f}" if best_p99 < float("inf") else "N/A",
            f"{static_p99:.3f}" if static_p99 > 0 else "N/A",
            f"{reduction:+.1f}%" if reduction > 0 else "(baseline)",
            f"{best_tps:,.0f}",
        ])

    headers = ["Scenario", "Best Kernel", "Best P99 (ms)", "Static P99 (ms)", "P99 Reduction", "Best TPS"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))


def print_config_breakdown(grouped):
    print("\n" + "=" * 100)
    print("PER-CONFIG BREAKDOWN (seq_len x batch_size)")
    print("=" * 100)

    for config in sorted(grouped.keys()):
        if not config:
            continue
        parts = config.split("_b")
        seq_len = parts[0].lstrip("s") if parts else "?"
        batch = parts[1] if len(parts) > 1 else "?"

        print(f"\n  Config: seq_len={seq_len}, batch_size={batch}")
        print(f"  {'Scenario':<20} {'Kernel':<18} {'P50 (ms)':<10} {'P90 (ms)':<10} {'P99 (ms)':<10} {'TPS':<12}")
        print(f"  {'-'*80}")

        entries = grouped[config]
        for (scenario, mode), runs in sorted(entries.items()):
            for r in runs:
                print(
                    f"  {scenario:<20} {mode:<18} "
                    f"{r['p50_ms']:<10.3f} {r.get('p90_ms', 0):<10.3f} "
                    f"{r['p99_ms']:<10.3f} {r['throughput_tps']:<12,.0f}"
                )


def print_adaptive_analysis(grouped):
    print("\n" + "=" * 100)
    print("ADAPTIVE DISPATCH ANALYSIS")
    print("=" * 100)

    scenarios = ["baseline", "cache_thrash", "vram_saturation", "thermal_stress"]

    table_data = []
    for scenario in scenarios:
        adaptive_entries = []
        static_entries = []

        for config, entries in grouped.items():
            for (s, mode), runs in entries.items():
                if s == scenario and mode == "adaptive":
                    adaptive_entries.extend(runs)
                if s == scenario and mode == "optimistic":
                    static_entries.extend(runs)

        if adaptive_entries and static_entries:
            a_stats = compute_stats(adaptive_entries)
            s_stats = compute_stats(static_entries)

            p99_change = a_stats["p99_mean"] - s_stats["p99_mean"]
            p99_pct = (p99_change / s_stats["p99_mean"] * 100) if s_stats["p99_mean"] > 0 else 0
            tps_change = ((a_stats["tps_mean"] / s_stats["tps_mean"]) - 1) * 100 if s_stats["tps_mean"] > 0 else 0

            table_data.append([
                scenario,
                f"{s_stats['p99_mean']:.3f}",
                f"{a_stats['p99_mean']:.3f}",
                f"{p99_pct:+.1f}%",
                f"{s_stats['tps_mean']:,.0f}",
                f"{a_stats['tps_mean']:,.0f}",
                f"{tps_change:+.1f}%",
            ])

    headers = ["Scenario", "Static P99", "Adaptive P99", "P99 Change", "Static TPS", "Adaptive TPS", "TPS Change"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/analyze_results.py <results.json>")
        sys.exit(1)

    for path in sys.argv[1:]:
        print(f"\nFile: {path}")
        results = load_results(path)
        print(f"Total results: {len(results)}")

        grouped = group_results(results)

        print_kernel_comparison_table(grouped)
        print_best_kernel_per_scenario(grouped)
        print_adaptive_analysis(grouped)
        print_config_breakdown(grouped)

        print("\n" + "=" * 100)
        print("ANALYSIS COMPLETE")
        print("=" * 100)


if __name__ == "__main__":
    main()
