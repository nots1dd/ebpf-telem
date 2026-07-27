"""
Kernel Portfolio Manager.

Manages the 5 pre-compiled Triton kernel variants and provides
a dispatch interface based on hardware state.

Configs are computed from GPU properties at startup. The same kernel
implementations run on any GPU -- only the config parameters change.
"""

import torch
import triton
import triton.language as tl
from enum import IntEnum
from typing import Dict, Callable, Optional
import os
import mmap
import struct
import logging

logger = logging.getLogger(__name__)


class HardwareState(IntEnum):
    OPTIMISTIC = 0
    CPU_CACHE_STARVED = 1
    GPU_L2_THRASHED = 2
    VRAM_SATURATED = 3
    GPU_THERMAL_THROTTLED = 4


SHM_PATH = os.environ.get("EBPF_TELEM_SHM", "/dev/shm/ebpf-telem-state")


class KernelPortfolio:
    def __init__(self):
        self._kernels: Dict[HardwareState, callable] = {}
        self._configs: Dict[HardwareState, dict] = {}
        self._current_state = HardwareState.OPTIMISTIC
        self._shm_fd: Optional[int] = None
        self._shm_mmap: Optional[mmap.mmap] = None

    def register(self, state: HardwareState, kernel_fn: callable, config: dict = None):
        self._kernels[state] = kernel_fn
        if config:
            self._configs[state] = config

    def get_current_state(self) -> HardwareState:
        try:
            if self._shm_mmap is None:
                self._shm_fd = os.open(SHM_PATH, os.O_RDONLY)
                self._shm_mmap = mmap.mmap(self._shm_fd, 1, mmap.MAP_SHARED, mmap.PROT_READ)
            self._shm_mmap.seek(0)
            raw = self._shm_mmap.read(1)
            if raw:
                self._current_state = HardwareState(raw[0])
        except (OSError, ValueError):
            pass
        return self._current_state

    def dispatch(self, state: Optional[HardwareState] = None, **kwargs):
        if state is None:
            state = self.get_current_state()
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

    def shutdown(self):
        if self._shm_mmap:
            self._shm_mmap.close()
        if self._shm_fd is not None:
            os.close(self._shm_fd)


_portfolio: Optional[KernelPortfolio] = None


def get_kernel_for_state(state: HardwareState, **kwargs):
    global _portfolio
    if _portfolio is None:
        _portfolio = build_default_portfolio()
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
