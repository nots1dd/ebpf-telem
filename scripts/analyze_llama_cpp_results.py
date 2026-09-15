#!/usr/bin/env python3
"""
Analyze llama.cpp adaptive-inference benchmark results.

Reads the payload written by `benchmarks/llama_cpp_runner.py` and prints:

1. **Per-scenario profile sweep** -- P50/P99/TPS for every profile under each
   noise scenario, ranked by P99. This shows whether the "right" profile for a
   scenario is actually better than the wrong one.
2. **Static vs adaptive** -- the OPTIMISTIC profile applied unconditionally vs.
   the controller switching to the target profile, with the % change in P50,
   P99 and TPS. A negative P99 change (adaptive beating static) is the win the
   design aims for.
3. **Throughput cost of adaptation** -- the dead window (`apply_ms`) incurred
   per transition, and the tokens sacrificed at the run's steady throughput.
   This is the hidden tax that per-request latency tables often hide.

Usage:
    python3 scripts/analyze_llama_cpp_results.py results/llamacpp_benchmark_*.json ...
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional


def load(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def fmt(v: float, unit: str = "") -> str:
    return f"{v:.1f}{unit}" if isinstance(v, (int, float)) else "n/a"


def ranked_table(runs: List[Dict[str, Any]], scenario: str):
    print(f"\n  [{scenario}] per-profile sweep (latency in ms)")
    print(f"  {'profile':<15} {'P50':>9} {'P90':>9} {'P99':>9} {'TPS':>8}  error")
    sweep = [r for r in runs if r["scenario"] == scenario and r["mode"] == "sweep"]
    sweep.sort(key=lambda r: (float(r["p99_ms"]) if r["latencies_ms"] else float("inf")))
    for r in sweep:
        err = r.get("error") or ""
        if r["latencies_ms"]:
            print(f"  {r['profile']:<15} {fmt(r['p50_ms']):>9} {fmt(r['p90_ms']):>9} "
                  f"{fmt(r['p99_ms']):>9} {fmt(r['mean_tps']):>8}  {err}"[:100])
        else:
            print(f"  {r['profile']:<15} {'FAILED':>9} {'':>9} {'':>9} {'':>8}  {err}"[:100])


def adaptive_vs_static(runs: List[Dict[str, Any]], scenario: str):
    static = next((r for r in runs if r["scenario"] == scenario and r["mode"] == "static"), None)
    adaptive = next((r for r in runs if r["scenario"] == scenario and r["mode"] == "adaptive"), None)
    if static is None or adaptive is None:
        print(f"\n  [{scenario}] (static or adaptive missing)")
        return
    s_p50, s_p99, s_tps = static["p50_ms"], static["p99_ms"], static["mean_tps"]
    a_p50, a_p99, a_tps = adaptive["p50_ms"], adaptive["p99_ms"], adaptive["mean_tps"]

    def pct(a: float, b: float) -> float:
        return (a - b) / b * 100.0 if b else 0.0

    print(f"\n  [{scenario}] adaptive vs static")
    print(f"    static:  p50={fmt(s_p50)}ms  p99={fmt(s_p99)}ms  tps={fmt(s_tps)}")
    print(f"    adaptive:{fmt(a_p50)}ms p50 {pct(a_p50, s_p50):+.1f}% | "
          f"p99 {pct(a_p99, s_p99):+.1f}% | tps {pct(a_tps, s_tps):+.1f}%")
    print(f"    transitions={adaptive.get('state_transitions',0)} "
          f"restarts={adaptive.get('restarts',0)} "
          f"repoints={adaptive.get('repoints',0)} "
          f"apply_ms={int(adaptive.get('apply_ms',0))} "
          f"-> ~{adaptive.get('apply_cost_tokens',0):.2f} tokens sacrificed at steady TPS")
    return pct(a_p99, s_p99)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    scenarios = ["baseline", "cache_thrash", "vram_saturation", "thermal_stress"]
    print("=" * 78)
    for path in sys.argv[1:]:
        d = load(path)
        runs = d["results"]
        print(f"\nFILE: {path}")
        print(f"  server: {d.get('server')}")
        print(f"  model:  {d.get('model')}")
        print(f"  num_iterations: {d.get('num_iterations')}  warm_budget: {d.get('warm_budget')}")
        if d.get("co_tenant"):
            ct = d["co_tenant"]
            print(f"  co-tenant: port={ct.get('port')} completions={ct.get('completions')} "
                  f"errors={ct.get('errors')}")

        present = sorted({r["scenario"] for r in runs})
        deltas = {}
        for scenario in present:
            ranked_table(runs, scenario)
            delta = adaptive_vs_static(runs, scenario) if scenario in scenarios else None
            if delta is not None:
                deltas[scenario] = delta

        if deltas:
            wins = {s for s, d in deltas.items() if d < 0}
            print("\n  verdict: adaptive P99 vs static -> "
                  + ("improved in: " + ", ".join(sorted(wins)) if wins else "NO scenario improved") +
                  f"  (deltas: " + " ".join(f"{s}={d:+.1f}%" for s, d in deltas.items()) + ")")

        pool = d.get("pool", {})
        print(f"  pool: budget={pool.get('budget')} size={pool.get('size')} "
              f"spawns={pool.get('spawns')} repoints={pool.get('repoints')}")
    print("\n" + "=" * 78)


if __name__ == "__main__":
    main()