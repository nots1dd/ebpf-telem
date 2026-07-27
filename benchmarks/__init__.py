"""
Benchmarking Framework for Adaptive LLM Inference.

Provides tools for:
1. Running inference with and without adaptive dispatching
2. Injecting controlled hardware noise (cache thrashing, VRAM saturation)
3. Collecting latency percentiles and throughput metrics
4. Comparing static vs adaptive kernel selection
"""

from .harness import BenchmarkHarness
from .noise_injector import NoiseInjector
from .metrics_collector import MetricsCollector

__all__ = ["BenchmarkHarness", "NoiseInjector", "MetricsCollector"]
