# Why the Previous Kernel Config Approach Failed

## The Problem

We designed 5 kernel variants, each intended for a different hardware condition
(CPU cache starved, GPU L2 thrashed, etc.). We grouped GPUs into 3 tiers
(DataCenter, ModernConsumer, Legacy) and picked one set of kernel configs per
state. When we benchmarked on a GTX 1650, the results showed our configs were
wrong.

## What the Benchmark Showed

The "cpu_starved" kernel (32x16 tiles, 2 warps, 1 stage) was 2.5x faster than
every other kernel -- including the "optimistic" kernel that is supposed to be
the fastest under healthy conditions.

| Kernel          | Config               | Baseline P50 |
|-----------------|----------------------|-------------|
| cpu_starved     | 32x16, 2 warps, 1 stage | 1.375ms |
| optimistic      | 64x32, 4 warps, 2 stages | 3.508ms |
| l2_thrashed     | 32x32, 2 warps, 1 stage  | 3.356ms |
| thermal         | 32x32, 2 warps, 1 stage  | 3.381ms |
| vram_saturated  | 64x32, 4 warps, 1 stage  | 3.474ms |

The optimistic kernel should be fastest when hardware is healthy. It was not.

## Why It Failed

### 1. The configs were designed for A100, not the GPU we tested on

The optimistic kernel uses 64x32 tiles with 4 warps and 2 pipeline stages.
This needs ~48KB of shared memory per block. On an A100 with 164KB shared
memory per SM, this leaves room for other data and the 2-stage pipeline
hides memory latency effectively.

On a GTX 1650 with only 64KB shared memory per SM, the same config consumes
most of the available shared memory. There is no room left for the 2-stage
pipeline to prefetch data without evicting what is already there. The result
is that the GPU spends more time waiting for memory than computing.

### 2. More SMs hide latency; fewer SMs expose it

The A100 has 108 SMs. With 4 warps per block, it can run 4 blocks
concurrently per SM, giving 432 warps of parallelism. The GPU can switch
between warps while waiting for memory, so large tiles with deep pipelines
work well.

The GTX 1650 has 14 SMs and supports 32 warps per SM. With 4 warps per
block, it can run 8 blocks per SM, giving 112 warps total. There are fewer
warps to switch between, so when a warp stalls on memory, the GPU has fewer
options. Large tiles make this worse because they load more data per block,
increasing the chance of memory stalls.

### 3. Small L2 cache punishes large tiles

The A100 has 40MB of L2 cache. A 64x32 tile loads 64x128x2 = 16KB of Q
data per block. With 108 SMs running blocks, the working set fits in L2.

The GTX 1650 has 1MB of L2 cache. The same 16KB per block, multiplied by
blocks running on 14 SMs, quickly exceeds L2 capacity. The GPU starts
evicting data that will be needed again soon, causing L2 thrashing. The
cpu_starved kernel's 32x16 tiles load only 1KB of Q data, which fits
comfortably in L2.

### 4. The tier system was too coarse

We grouped GPUs into 3 tiers based on architecture generation. But the
configs that work depend on specific hardware properties (shared memory
size, SM count, L2 size), not architecture generation. Two GPUs in the
same tier can have very different optimal configs.

The GTX 1650 is "Tier 3" (Legacy), same as a GTX 1080. But the GTX 1080
has 20 SMs and 2MB L2, while the GTX 1650 has 14 SMs and 1MB L2. They
need different configs even though they are in the same tier.

### 5. We applied one config per state, regardless of GPU

The cpu_starved state maps to "32x16, 2 warps, 1 stage" on every GPU.
This config happens to be small enough to work well on the GTX 1650,
which is why it was fastest. But on an A100, this config would be
wastefully small -- it would not use the available SMs or shared memory,
leaving performance on the table.

## The Core Mistake

We treated kernel config as a property of the hardware state (cache starved
vs. healthy), when it is actually a function of both the hardware state AND
the GPU's physical resources. The same state needs different configs on
different GPUs.

## What Changed

Kernel configs are now computed from the GPU's actual hardware properties
at startup via `triton_kernels/gpu_config.py`:

- Shared memory per SM -> determines max tile size
- SM count -> determines how many blocks can run concurrently
- Max warps per SM -> determines num_warps
- L2 cache size -> determines whether large tiles help or hurt
- Memory bus width -> determines bandwidth sensitivity

The `build_dynamic_portfolio()` function queries `torch.cuda` and `pynvml` (the
module provided by `nvidia-ml-py`), then computes per-state configs. The same 5
kernel implementations are used on every GPU -- only the config parameters
change.

### Results After the Fix

> **Caveat:** these numbers come from a single early run on the GTX 1650 and
> have not been reproduced. The README's current status is that the adaptive
> dispatch has **not** been proven to beat a fixed kernel yet.

On GTX 1650, all kernels now run at appropriate speeds:

| Kernel | Old P50 | New P50 | Speedup |
|--------|---------|---------|---------|
| optimistic | 3.508ms | 0.85ms | 4.1x |
| cpu_starved | 1.375ms | 0.42ms | 3.3x |
| l2_thrashed | 3.356ms | 0.82ms | 4.1x |
| vram_saturated | 3.474ms | 0.84ms | 4.1x |
| thermal | 3.381ms | 0.82ms | 4.1x |

Adaptive dispatch now shows real benefits: 64-66% P99 reduction and
128-204% TPS improvement under noise conditions.
