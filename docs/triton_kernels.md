# Triton Kernel Portfolio  [LEGACY / reference]

> **Status:** this portfolio powered the original vLLM integration. The
> inference runtime is now llama.cpp (`llama_cpp_plugin/`), which uses its own
> compiled-in kernels, so the Triton portfolio is **no longer on the runtime
> path**. It is kept as reference material for the kernel-swap research and as
> the target of the legacy benchmark suite (`benchmarks/run_all.py`). See
> `docs/vllm_vs_llamacpp.md` for why the migration happened.

## Overview

The kernel portfolio contains five FlashAttention variants. All five share a single
Triton JIT kernel implementation (`_flash_attn_kernel`). The kernel configs (BLOCK_M,
BLOCK_N, num_warps, num_stages) can be computed from GPU properties at startup via
`build_dynamic_portfolio()`. The same kernel implementations run on any GPU -- only
the configs change.

> **Caveat:** the per-kernel entry-point *defaults* (in `attention_*.py`) and
> `build_default_portfolio()` still use hardcoded configs. Only
> `build_dynamic_portfolio()` (and, as of this fix, the `get_kernel_for_state`
> convenience function) compute configs from the GPU.

## GPU-Aware Configuration

On startup, `build_dynamic_portfolio()` queries the GPU's hardware properties and
computes optimal configs for each state:

```python
from triton_kernels.portfolio import build_dynamic_portfolio

portfolio = build_dynamic_portfolio()  # queries GPU, computes configs
```

This calls `gpu_config.py` which reads:

- `torch.cuda.get_device_properties()` -- shared memory, SM count, L2 cache, max warps
- `pynvml` (from `nvidia-ml-py`) -- memory bus width, memory clock (for bandwidth calculation)

Then computes configs based on:

| GPU Property | Effect on Config |
|-------------|-----------------|
| Shared mem/SM | Max tile area. 64KB -> max ~32x32. 164KB -> max 128x64. |
| SM count | Fewer SMs = smaller tiles to keep them busy. |
| Max warps/SM | Limits num_warps per block. |
| L2 cache size | Small L2 = small tiles to avoid thrashing. |
| Mem bus width | Narrow bus = smaller tiles to reduce traffic. |

### Config Computation Rules

**Optimistic state** (healthy hardware):
- 80+ SMs, 4MB+ L2: 128x64, 8 warps, 3 stages
- 40+ SMs: 64x32, 4 warps, 2 stages
- 20+ SMs: 32x32, 4 warps, 1 stage
- <20 SMs: 32x16, 2 warps, 1 stage

**CPU Cache Starved** (OS noise):
- 40+ SMs: 32x16, 2 warps, 1 stage
- <40 SMs: 16x16, 1 warp, 1 stage

**GPU L2 Thrashed** (GPU cache noise):
- 40+ SMs: 32x32, 2 warps, 1 stage
- <40 SMs: 16x16, 1 warp, 1 stage

**VRAM Saturated** (bandwidth bound):
- 80+ SMs, 256+ bit bus: 128x64, 8 warps, 1 stage
- 20+ SMs: 64x32, 4 warps, 1 stage
- <20 SMs: 32x16, 2 warps, 1 stage

**Thermal Throttled** (power/heat):
- 80+ SMs: 32x32, 2 warps, 1 stage
- <80 SMs: 16x16, 1 warp, 1 stage

## Shared Kernel Implementation

All variants call the same `_flash_attn_kernel` JIT function defined in
`triton_kernels/attention_optimistic.py`. The key `constexpr` parameters are:

| Parameter  | Description                                |
|------------|--------------------------------------------|
| `BLOCK_M`  | Query tile height (rows per block)         |
| `BLOCK_N`  | Key/Value tile width (columns per block)   |
| `HEAD_DIM` | Head dimension (derived from tensor shape) |
| `SEQ_LEN`  | Sequence length (derived from tensor shape) |
| `IS_CAUSAL`| Whether to apply causal masking            |

The Triton compiler generates specialized code for each combination of constexpr
values, producing distinct GPU kernels.

## Kernel Entry Points

Each entry point calls `_launch()` with default configs that are overridden by
the portfolio at dispatch time:

### `flash_attn_optimistic` (`attention_optimistic.py`)

Default: BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=2.
Override: largest tiles that fit the GPU's shared memory.

### `flash_attn_cpu_starved` (`attention_cpu_starved.py`)

Default: BLOCK_M=32, BLOCK_N=16, num_warps=2, num_stages=1.
Override: small tiles to reduce CPU-side memory footprint.

### `flash_attn_l2_thrashed` (`attention_l2_thrashed.py`)

Default: BLOCK_M=32, BLOCK_N=32, num_warps=2, num_stages=1.
Override: tiny tiles to bypass contaminated L2.

### `flash_attn_vram_saturated` (`attention_vram_saturated.py`)

Default: BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=1.
Override: large tiles for max compute/BW ratio.

### `flash_attn_thermal` (`attention_thermal.py`)

Default: BLOCK_M=32, BLOCK_N=32, num_warps=2, num_stages=1.
Override: minimal tiles for low power draw.

All entry points accept optional `BLOCK_M`, `BLOCK_N`, `num_warps`, `num_stages`
kwargs that override the defaults.

## Portfolio Manager (`portfolio.py`)

### Static Portfolio (backward compatible)

```python
from triton_kernels.portfolio import build_default_portfolio

portfolio = build_default_portfolio()  # uses hardcoded defaults
output = portfolio.dispatch(state=HardwareState.OPTIMISTIC, Q=Q, K=K, V=V)
```

### Dynamic Portfolio (GPU-aware)

```python
from triton_kernels.portfolio import build_dynamic_portfolio

portfolio = build_dynamic_portfolio()  # queries GPU, computes configs
output = portfolio.dispatch(state=HardwareState.OPTIMISTIC, Q=Q, K=K, V=V)
```

The dynamic portfolio stores per-state configs and passes them as kwargs to the
kernel entry points at dispatch time.

### SHM Integration

> **Removed.** `KernelPortfolio` previously read the hardware state directly
> from shared memory (`get_current_state()`). With the move to llama.cpp the
> SHM reader lives in `llama_cpp_plugin/shm_reader.py` and the portfolio no
> longer touches shared memory. `dispatch(state=...)` now requires an explicit
> state.

```python
portfolio = build_dynamic_portfolio()
output = portfolio.dispatch(state=HardwareState.OPTIMISTIC, Q=Q, K=K, V=V)
```

### Convenience Function

```python
from triton_kernels.portfolio import get_kernel_for_state, HardwareState

output = get_kernel_for_state(HardwareState.OPTIMISTIC, Q=Q, K=V, V=V)
```

`get_kernel_for_state` builds a GPU-aware portfolio on first use (same code path as
`build_dynamic_portfolio()`), so standalone use and the benchmark sweep exercise the
same configs as adaptive dispatch.

## Kernel Algorithm

All variants implement FlashAttention with online softmax:

1. Load Q block (BLOCK_M x HEAD_DIM)
2. For each K/V block (BLOCK_N x HEAD_DIM):
   - Compute QK^T * scale
   - Apply causal mask if enabled
   - Update running max and sum for online softmax
   - Accumulate output: `acc = acc * alpha + P @ V`
3. Normalize output by sum of softmax weights
4. Store result

The kernel uses `tl.float32` for accumulators and `tl.float16` for dot products,
matching standard FlashAttention mixed-precision practice.

## Adaptation Logic

> Historical. Under the old vLLM integration:
> - The daemon wrote state to SHM every 10ms
> - The dispatcher read SHM at each Transformer layer boundary
> - If state changed, the next layer used the new kernel variant
> - Kernel swap overhead was negligible (no recompilation, just different JIT code)
>
> That mechanism no longer exists: llama.cpp cannot hot-swap kernels per layer,
> so `llama_cpp_plugin/` adapts at the engine level instead.

In benchmarks:
- The benchmark harness directly calls `get_kernel_for_state()` with a forced state
- No SHM involved; the state is set programmatically per scenario

### Benchmark Results Caveat

`results/benchmark_gpu_aware.json` was generated **before** the benchmark sweep was
wired to the GPU-aware configs. It therefore shows the *hardcoded default* configs,
not the dynamic ones:

- `baseline_optimistic_s128_b1`: p50 0.85ms, **p99 4.01ms**
- `baseline_cpu_starved_s128_b1`: p50 0.42ms, p99 1.67ms

The optimistic kernel's p99 tail (4.01ms vs 1.67ms for cpu_starved) is exactly the
artefact of tile sizes that do not fit this GPU's shared memory per SM, which is
what `gpu_config.py` is meant to fix. **The dynamic configs have not been
benchmarked yet** — re-run `benchmarks/run_all.py` after this wiring change to
validate them.

## Constraints

- `HEAD_DIM` and `SEQ_LEN` must be `tl.constexpr` for Triton 3.7.1 compatibility
  (required for `tl.arange` and `range()` usage)
- All variants use FP16 precision (INT8 variant planned for Phase 2)
- Causal masking is applied when `IS_CAUSAL=True` (used in autoregressive decoding)
- Triton requires compute capability >= 7.0 (Turing or newer). Pascal GPUs cannot
  run Triton kernels but can be monitored by the daemon.
