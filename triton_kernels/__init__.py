"""
Triton Kernel Portfolio.  [LEGACY / reference only]

Each kernel is a variant of FlashAttention optimized for a specific hardware
state. Configs are computed from GPU properties at startup. The same kernel
implementations run on any GPU -- only the config parameters change.

These kernels were the dispatch target of the original vLLM integration and
are **no longer on the inference runtime path** -- the consumer is now
`llama_cpp_plugin/`, and llama.cpp uses its own compiled-in kernels. The
portfolio survives as reference material for the kernel-swap research and as
the target of the legacy Triton benchmark suite (`benchmarks/run_all.py`).
"""

from .portfolio import KernelPortfolio, get_kernel_for_state, build_dynamic_portfolio

__all__ = ["KernelPortfolio", "get_kernel_for_state", "build_dynamic_portfolio"]
