"""
Kernel Portfolio Manager.  [LEGACY / reference only]

This module was the dispatch core of the original vLLM integration: it read
the hardware state from shared memory and dispatched to a per-state Triton
FlashAttention kernel. The inference runtime has since moved to llama.cpp
(`llama_cpp_plugin/`), whose kernels are compiled into the binary and cannot
be hot-swapped per layer. The portfolio no longer touches shared memory and
is **not on the runtime path** -- it survives as a documented artifact of the
kernel-swap research and as the target of the legacy Triton benchmark suite
(`benchmarks/run_all.py`).

Configs are computed from GPU properties at startup. The same kernel
implementations run on any GPU -- only the config parameters change.
"""

import torch
import triton
import triton.language as tl
from enum import IntEnum
from typing import Dict
import logging

logger = logging.getLogger(__name__)


class HardwareState(IntEnum):
    OPTIMISTIC = 0
    CPU_CACHE_STARVED = 1
    GPU_L2_THRASHED = 2
    VRAM_SATURATED = 3
    GPU_THERMAL_THROTTLED = 4


class KernelPortfolio:
    def __init__(self):
        self._kernels: Dict[HardwareState, callable] = {}
        self._configs: Dict[HardwareState, dict] = {}

    def register(self, state: HardwareState, kernel_fn: callable, config: dict = None):
        self._kernels[state] = kernel_fn
        if config:
            self._configs[state] = config

    def dispatch(self, state: HardwareState, **kwargs):
        kernel_fn = self._kernels.get(state, self._kernels.get(HardwareState.OPTIMISTIC))
        if kernel_fn is None:
            raise RuntimeError(f"No kernel registered for state {state}")

        config = self._configs.get(state)
        if config:
            kwargs.setdefault("BLOCK_M", config["block_m"])
            kwargs.setdefault("BLOCK_N", config["block_n"])
            kwargs.setdefault("num_warps", config["num_warps"])
            kwargs.setdefault("num_stages", config["num_stages"])

        return kernel_fn(**kwargs)


_portfolio: Optional[KernelPortfolio] = None


def get_kernel_for_state(state: HardwareState, **kwargs):
    global _portfolio
    if _portfolio is None:
        _portfolio = build_dynamic_portfolio()
    return _portfolio.dispatch(state=state, **kwargs)


def build_default_portfolio() -> KernelPortfolio:
    from .attention_optimistic import flash_attn_optimistic
    from .attention_cpu_starved import flash_attn_cpu_starved
    from .attention_l2_thrashed import flash_attn_l2_thrashed
    from .attention_vram_saturated import flash_attn_vram_saturated
    from .attention_thermal import flash_attn_thermal

    p = KernelPortfolio()
    p.register(HardwareState.OPTIMISTIC, flash_attn_optimistic)
    p.register(HardwareState.CPU_CACHE_STARVED, flash_attn_cpu_starved)
    p.register(HardwareState.GPU_L2_THRASHED, flash_attn_l2_thrashed)
    p.register(HardwareState.VRAM_SATURATED, flash_attn_vram_saturated)
    p.register(HardwareState.GPU_THERMAL_THROTTLED, flash_attn_thermal)
    return p


def build_dynamic_portfolio(device_index: int = 0) -> KernelPortfolio:
    from .gpu_config import query_gpu_properties, compute_kernel_configs
    from .attention_optimistic import flash_attn_optimistic
    from .attention_cpu_starved import flash_attn_cpu_starved
    from .attention_l2_thrashed import flash_attn_l2_thrashed
    from .attention_vram_saturated import flash_attn_vram_saturated
    from .attention_thermal import flash_attn_thermal

    props = query_gpu_properties(device_index)
    configs = compute_kernel_configs(props, head_dim=128)

    state_fn_map = {
        HardwareState.OPTIMISTIC: flash_attn_optimistic,
        HardwareState.CPU_CACHE_STARVED: flash_attn_cpu_starved,
        HardwareState.GPU_L2_THRASHED: flash_attn_l2_thrashed,
        HardwareState.VRAM_SATURATED: flash_attn_vram_saturated,
        HardwareState.GPU_THERMAL_THROTTLED: flash_attn_thermal,
    }

    state_config_map = {
        HardwareState.OPTIMISTIC: "optimistic",
        HardwareState.CPU_CACHE_STARVED: "cpu_starved",
        HardwareState.GPU_L2_THRASHED: "l2_thrashed",
        HardwareState.VRAM_SATURATED: "vram_saturated",
        HardwareState.GPU_THERMAL_THROTTLED: "thermal",
    }

    p = KernelPortfolio()
    for state, fn in state_fn_map.items():
        config_name = state_config_map[state]
        config = configs.get(config_name, configs["optimistic"])
        p.register(state, fn, config)
        logger.info(
            "State %s: BLOCK_M=%d, BLOCK_N=%d, num_warps=%d, num_stages=%d",
            state.name, config["block_m"], config["block_n"],
            config["num_warps"], config["num_stages"],
        )

    logger.info("GPU: %s (%d SMs, %dKB shared/SM, %dKB L2)",
                props.name, props.sm_count,
                props.shared_mem_per_sm // 1024,
                props.l2_cache_size // 1024)

    return p
