"""
Benchmarking Framework for Adaptive LLM Inference.

Two suites live in this package:

1. `llama_cpp_runner.py` -- the current suite. Drives a real `llama-server`
   through `llama_cpp_plugin.LlamaCppController`. **Standard-library only** --
   importable without torch, so it runs on constrained/CPU-only systems.
2. Legacy Triton suite (`run_all.py`, `harness.py`, `noise_injector.py`,
   `metrics_collector.py`) -- the old kernel-dispatch benchmarks. Requires
   torch. Imported lazily below so the package can be imported (e.g. by the
   llama.cpp runner) on systems without torch.
"""

try:
    from .harness import BenchmarkHarness
    from .noise_injector import NoiseInjector
    from .metrics_collector import MetricsCollector

    _TORCH_SUITE_AVAILABLE = True
except ImportError:  # torch/triton not installed -- legacy suite unusable
    BenchmarkHarness = None  # type: ignore
    NoiseInjector = None  # type: ignore
    MetricsCollector = None  # type: ignore
    _TORCH_SUITE_AVAILABLE = False

__all__ = ["BenchmarkHarness", "NoiseInjector", "MetricsCollector", "_TORCH_SUITE_AVAILABLE"]
