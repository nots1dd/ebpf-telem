"""
GPU-Aware Kernel Configuration.

Queries actual GPU hardware properties and computes optimal kernel configs
for each hardware state. Replaces the static tier-based config system.

The same kernel implementation runs on any GPU -- only the config parameters
(BLOCK_M, BLOCK_N, num_warps, num_stages) change based on the GPU's
shared memory, SM count, L2 cache, and memory bandwidth.
"""

import torch
from dataclasses import dataclass
from typing import Dict, Tuple, Optional


@dataclass
class GpuProperties:
    shared_mem_per_sm: int      # bytes
    sm_count: int
    max_warps_per_sm: int
    l2_cache_size: int          # bytes
    mem_bus_width: int          # bits
    mem_bus_bw_gbps: float      # computed from bus width * max mem clock
    name: str = "unknown"


def query_gpu_properties(device_index: int = 0) -> GpuProperties:
    props = torch.cuda.get_device_properties(device_index)
    sm_count = props.multi_processor_count
    shared_mem = props.shared_memory_per_multiprocessor
    l2 = props.L2_cache_size

    max_warps = props.max_threads_per_multi_processor // 32

    bus_width = props.memory_bus_width if hasattr(props, 'memory_bus_width') else 0
    bw = 0.0
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        if bus_width == 0:
            bus_width = pynvml.nvmlDeviceGetMemoryBusWidth(handle)
        max_mem_clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
        if bus_width > 0 and max_mem_clock > 0:
            effective_width = bus_width / 8.0
            transfers_per_sec = max_mem_clock * 1_000_000
            bw = (effective_width * transfers_per_sec) / 1_000_000_000.0
        pynvml.nvmlShutdown()
    except Exception:
        pass

    return GpuProperties(
        shared_mem_per_sm=shared_mem,
        sm_count=sm_count,
        max_warps_per_sm=max_warps,
        l2_cache_size=l2,
        mem_bus_width=bus_width,
        mem_bus_bw_gbps=bw,
        name=props.name,
    )


def _max_block_m(props: GpuProperties, head_dim: int) -> int:
    bytes_per_row_q = head_dim * 2
    bytes_per_row_p = head_dim * 4
    bytes_per_row_out = head_dim * 4
    bytes_per_row_total = bytes_per_row_q + bytes_per_row_p + bytes_per_row_out
    max_rows = props.shared_mem_per_sm // bytes_per_row_total
    if max_rows >= 128:
        return 128
    elif max_rows >= 64:
        return 64
    elif max_rows >= 32:
        return 32
    elif max_rows >= 16:
        return 16
    return 16


def compute_kernel_configs(
    props: GpuProperties,
    head_dim: int = 128,
) -> Dict[str, Dict[str, int]]:
    max_bm = _max_block_m(props, head_dim)
    max_ww = min(props.max_warps_per_sm, 8)

    configs = {}

    if props.sm_count >= 80 and props.l2_cache_size >= 4_000_000:
        configs["optimistic"] = {
            "block_m": min(128, max_bm),
            "block_n": min(64, max_bm // 2),
            "num_warps": min(8, max_ww),
            "num_stages": 3,
        }
    elif props.sm_count >= 40:
        configs["optimistic"] = {
            "block_m": min(64, max_bm),
            "block_n": min(32, max_bm // 2),
            "num_warps": min(4, max_ww),
            "num_stages": 2,
        }
    elif props.sm_count >= 20:
        configs["optimistic"] = {
            "block_m": min(32, max_bm),
            "block_n": min(32, max_bm // 2),
            "num_warps": min(4, max_ww),
            "num_stages": 1,
        }
    else:
        configs["optimistic"] = {
            "block_m": min(32, max_bm),
            "block_n": min(16, max_bm // 2),
            "num_warps": min(2, max_ww),
            "num_stages": 1,
        }

    if props.sm_count >= 40:
        configs["cpu_starved"] = {
            "block_m": min(32, max_bm),
            "block_n": min(16, max_bm // 2),
            "num_warps": min(2, max_ww),
            "num_stages": 1,
        }
    else:
        configs["cpu_starved"] = {
            "block_m": min(16, max_bm),
            "block_n": min(16, max_bm // 2),
            "num_warps": 1,
            "num_stages": 1,
        }

    if props.sm_count >= 40:
        configs["l2_thrashed"] = {
            "block_m": min(32, max_bm),
            "block_n": min(32, max_bm // 2),
            "num_warps": min(2, max_ww),
            "num_stages": 1,
        }
    else:
        configs["l2_thrashed"] = {
            "block_m": min(16, max_bm),
            "block_n": min(16, max_bm // 2),
            "num_warps": 1,
            "num_stages": 1,
        }

    if props.sm_count >= 80 and props.mem_bus_width >= 256:
        configs["vram_saturated"] = {
            "block_m": min(128, max_bm),
            "block_n": min(64, max_bm // 2),
            "num_warps": min(8, max_ww),
            "num_stages": 1,
        }
    elif props.sm_count >= 20:
        configs["vram_saturated"] = {
            "block_m": min(64, max_bm),
            "block_n": min(32, max_bm // 2),
            "num_warps": min(4, max_ww),
            "num_stages": 1,
        }
    else:
        configs["vram_saturated"] = {
            "block_m": min(32, max_bm),
            "block_n": min(16, max_bm // 2),
            "num_warps": min(2, max_ww),
            "num_stages": 1,
        }

    if props.sm_count >= 80:
        configs["thermal"] = {
            "block_m": min(32, max_bm),
            "block_n": min(32, max_bm // 2),
            "num_warps": min(2, max_ww),
            "num_stages": 1,
        }
    else:
        configs["thermal"] = {
            "block_m": min(16, max_bm),
            "block_n": min(16, max_bm // 2),
            "num_warps": 1,
            "num_stages": 1,
        }

    return configs


def get_config_for_state(
    configs: Dict[str, Dict[str, int]],
    state_name: str,
) -> Dict[str, int]:
    return configs.get(state_name, configs["optimistic"])
