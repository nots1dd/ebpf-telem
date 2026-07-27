"""
Triton Kernel Portfolio for Adaptive LLM Inference.

Each kernel is a variant of FlashAttention optimized for a specific hardware state.
Configs are computed from GPU properties at startup. The same kernel implementations
run on any GPU -- only the config parameters change.
"""

from .portfolio import KernelPortfolio, get_kernel_for_state, build_dynamic_portfolio

__all__ = ["KernelPortfolio", "get_kernel_for_state", "build_dynamic_portfolio"]
