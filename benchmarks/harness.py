"""
Benchmark Harness.

Orchestrates benchmark runs with configurable scenarios,
noise injection, and metric collection.
"""

import time
import torch
import logging
import json
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field, asdict

from .metrics_collector import MetricsCollector
from .noise_injector import NoiseInjector

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    scenario: str
    mode: str
    num_tokens: int
    batch_size: int
    latencies_ms: List[float] = field(default_factory=list)
    p50_ms: float = 0.0
    p90_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    mean_ms: float = 0.0
    throughput_tps: float = 0.0
    state_transitions: int = 0
    kernel_switches: Dict[str, int] = field(default_factory=dict)
    gpu_temp_start: int = 0
    gpu_temp_end: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BenchmarkHarness:
    def __init__(
        self,
        model_fn=None,
        dispatcher=None,
        output_path: str = "benchmark_results.json",
    ):
        self._model_fn = model_fn
        self._dispatcher = dispatcher
        self._output_path = output_path
        self._results: List[BenchmarkResult] = []

    def run_single(
        self,
        scenario: str,
        mode: str,
        num_tokens: int,
        batch_size: int,
        num_warmup: int = 10,
        num_iterations: int = 100,
        noise_fn=None,
    ) -> BenchmarkResult:
        result = BenchmarkResult(
            scenario=scenario,
            mode=mode,
            num_tokens=num_tokens,
            batch_size=batch_size,
        )

        for _ in range(num_warmup):
            self._run_inference(num_tokens, batch_size)

        if noise_fn:
            noise_fn("start")

        collector = MetricsCollector()
        collector.start()

        for i in range(num_iterations):
            t_start = time.perf_counter_ns()
            self._run_inference(num_tokens, batch_size)
            torch.cuda.synchronize()
            t_end = time.perf_counter_ns()
            latency_ms = (t_end - t_start) / 1_000_000
            result.latencies_ms.append(latency_ms)

        collector.stop()

        if noise_fn:
            noise_fn("stop")

        result.latencies_ms.sort()
        n = len(result.latencies_ms)
        result.p50_ms = result.latencies_ms[n // 2]
        result.p90_ms = result.latencies_ms[int(n * 0.9)]
        result.p95_ms = result.latencies_ms[int(n * 0.95)]
        result.p99_ms = result.latencies_ms[int(n * 0.99)]
        result.mean_ms = sum(result.latencies_ms) / n
        result.throughput_tps = (num_tokens * batch_size * num_iterations) / (sum(result.latencies_ms) / 1000.0)

        if self._dispatcher:
            result.state_transitions = self._dispatcher.transition_count

        self._results.append(result)
        return result

    def _run_inference(self, num_tokens: int, batch_size: int):
        Q = torch.randn(batch_size, 8, num_tokens, 128, device="cuda", dtype=torch.float16)
        K = torch.randn_like(Q)
        V = torch.randn_like(Q)

        if self._model_fn:
            self._model_fn(Q, K, V)
        elif self._dispatcher:
            self._dispatcher.dispatch_attention(Q, K, V, IS_CAUSAL=True)

    def save_results(self, path: str = None):
        path = path or self._output_path
        data = [r.to_dict() for r in self._results]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info("Results saved to %s", path)

    def print_summary(self):
        print("\n" + "=" * 80)
        print(f"{'Scenario':<25} {'Mode':<12} {'P50 (ms)':<10} {'P99 (ms)':<10} {'TPS':<12}")
        print("-" * 80)
        for r in self._results:
            print(
                f"{r.scenario:<25} {r.mode:<12} {r.p50_ms:<10.2f} "
                f"{r.p99_ms:<10.2f} {r.throughput_tps:<12.1f}"
            )
        print("=" * 80)
