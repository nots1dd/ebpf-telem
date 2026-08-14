# System Architecture

## Overview

This project implements an adaptive LLM inference framework that dynamically hot-swaps
pre-compiled Triton FlashAttention kernels based on real-time hardware telemetry. Instead
of using a single "optimal" kernel, it maintains a portfolio of kernels, each tuned for
a different hardware condition, and switches between them at runtime.

The system has four major components:

1. **eBPF Telemetry Daemon** (C) -- reads CPU and GPU hardware counters, applies
   filtering, evaluates a state machine, and writes a 1-byte state atom to shared memory.
2. **eBPF Programs** (C) -- two kernel-space programs attached to perf events
   for LLC reference/miss counting. Run-queue length is read from `/proc/stat`,
   not measured in BPF.
3. **Triton Kernel Portfolio** (Python/Triton) -- five pre-compiled FlashAttention variants,
   each with GPU-aware tile sizes and warp/stage configurations computed at startup.
4. **vLLM Plugin** (Python) -- reads the state atom from shared memory at Transformer
   layer boundaries and dispatches to the appropriate kernel.

## Data Flow

```
 Linux Kernel (eBPF + /proc)     GPU Hardware (NVML; CUPTI is a stub)
 +-------------------------+     +------------------------------+
 | eBPF: LLC refs / misses |     | NVML: SM/mem clock, temp     |
 | /proc: run queue, NUMA  |     | NVML: thermal throttle flags |
 +-----------+-------------+     +--------------+---------------+
             |                             |
             |   poll 10-100ms             |  poll 50ms
             v                             v
 +-----------------------------------------------------+
 |        Unified Telemetry Daemon (C)               |
 |  1. Read CPU metrics from sysfs / eBPF maps          |
 |  2. Read GPU metrics from NVML (CUPTI stubbed)       |
 |  3. Filter each metric: EMA -> Hysteresis -> Dwell   |
 |  4. Evaluate priority state machine                  |
 |  5. Write 1-byte state atom to /dev/shm/...          |
 +------------------------+----------------------------+
                          |
                     shared memory
                          |
                          v
 +-----------------------------------------------------+
 |        vLLM Adaptive Dispatcher (Python)             |
 |  Reads state atom at each Transformer layer boundary |
 |  Dispatches to the matching kernel from the portfolio |
 +------------------------+----------------------------+
                          |
                          v
 +-----------------------------------------------------+
 |        Triton Kernel Portfolio                       |
 |  Configs computed from GPU properties at startup:    |
 |  [0] Optimistic:        largest tiles that fit       |
 |  [1] CPU Cache Starved: small tiles, minimal warps   |
 |  [2] GPU L2 Thrashed:   tiny tiles, bypass L2        |
 |  [3] VRAM Saturated:    large tiles, max BW ratio    |
 |  [4] Thermal Throttled: minimal tiles, low power     |
 +-----------------------------------------------------+
```

## Hardware States

The daemon classifies the current hardware condition into one of five states:

| Value | State                | Trigger                                      | Kernel Strategy         |
|-------|----------------------|----------------------------------------------|------------------------|
| 0     | Optimistic           | All metrics healthy                          | Largest tiles that fit GPU |
| 1     | CPU Cache Starved    | LLC miss rate > 35% (EMA) for 30ms          | Smaller tiles, fewer warps |
| 2     | GPU L2 Thrashed      | L2 hit rate < 20% (EMA) for 150ms *(stub — never fires)* | Tiny tiles, bypass L2 |
| 3     | VRAM Saturated       | Memory BW > 85% of max for 150ms *(stub — never fires)* | Large tiles, high compute/BW ratio |
| 4     | GPU Thermal Throttled| NVML thermal slowdown flag for 30ms        | Minimal tiles, low power draw |

When multiple conditions are active, priority order is:
**Thermal > VRAM > L2 > CPU Cache > Optimistic**

## GPU-Aware Kernel Configs

Kernel configs are **not hardcoded**. They are computed from the GPU's actual hardware
properties at startup via `triton_kernels/gpu_config.py`.

Five properties determine the config:

| Property | Determines |
|----------|-----------|
| Shared memory per SM | Max tile size (BLOCK_M * BLOCK_N) |
| SM count | How many blocks run concurrently |
| Max warps per SM | num_warps per block |
| L2 cache size | Whether large tiles help or hurt |
| Memory bus width | Bandwidth sensitivity |

### Config Groups by GPU Type

**DataCenter (80+ SMs, 164KB+ shared mem, large L2)**
- H100, A100, B200, L40S, A6000
- Config: 128x64 tiles, 8 warps, 3 stages

**High-end Consumer (40-128 SMs, 64-100KB shared mem, 2-72MB L2)**
- RTX 4090, 4080, 3090, 3080, A5000, RTX 2080 Ti
- Config: 64x32 tiles, 4 warps, 2 stages

**Mid-range Consumer (14-40 SMs, 48-64KB shared mem, 1-6MB L2)**
- RTX 3060, 2060, 2070, GTX 1660, Tesla T4
- Config: 32x32 tiles, 2-4 warps, 1-2 stages

**Low-end Consumer (5-14 SMs, 48-64KB shared mem, 1MB L2, narrow bus)**
- GTX 1650, 1630, RTX 3050, RTX 2050
- Config: 32x16 or 16x16 tiles, 1-2 warps, 1 stage

Example configs generated for GTX 1650:

| State | BLOCK_M | BLOCK_N | num_warps | num_stages |
|-------|---------|---------|-----------|------------|
| Optimistic | 32 | 16 | 2 | 1 |
| CPU Cache Starved | 16 | 16 | 1 | 1 |
| GPU L2 Thrashed | 16 | 16 | 1 | 1 |
| VRAM Saturated | 32 | 16 | 2 | 1 |
| Thermal Throttled | 16 | 16 | 1 | 1 |

## GPU Tier System (Daemon)

The daemon detects GPU architecture for two purposes: (1) enabling/disabling CUPTI,
and (2) controlling which state machine checks are active.

| Tier | Architectures           | CUPTI | L2 State | VRAM State | Typical GPUs       |
|------|------------------------|-------|----------|------------|-------------------|
| 1    | Hopper, Blackwell, Rubin | Stub  | Inert    | Inert      | H100, B200        |
| 2    | Ampere, Ada            | Stub   | Inert    | Inert      | A100, RTX 30xx/40xx |
| 3    | Pascal, Turing, older  | Stub   | Disabled | Disabled   | GTX 16xx, RTX 20xx |

> **CUPTI is a stub.** L2 hit rate and DRAM bandwidth are not measured on any
> tier, so `GPU_L2_THRASHED` and `VRAM_SATURATED` never activate; the daemon
> effectively decides between Optimistic, CPU Cache Starved, and Thermal.
> On Tier 3 the state machine additionally skips the L2/VRAM checks by design.

## Shared Memory Interface

The daemon and vLLM plugin communicate through a single byte in POSIX shared memory.

- **Path**: `/dev/shm/ebpf-telem-state` (configurable via `--shm-path`)
- **Format**: 1 byte, values 0-4 mapping to the five states
- **Writer**: daemon opens with `O_CREATE | O_RDWR`, writes atomically
- **Reader**: vLLM plugin opens with `O_RDONLY`, mmaps read-only
- **Atomicity**: single-byte writes are atomic on x86-64

The daemon writes every poll cycle (default 10ms). The vLLM plugin reads once per
Transformer layer, so the state is checked at layer boundaries, not per-token.

## Filtering Pipeline

Raw metrics go through three stages before reaching the state machine:

```
Raw Metric -> EMA (alpha=0.3) -> Hysteresis (dual threshold) -> Dwell Timer -> Confirmed
```

- **EMA**: Smooths transient spikes. Alpha=0.3 gives ~5-sample equivalent window.
- **Hysteresis**: Prevents oscillation by requiring different thresholds to enter vs exit.
  For CPU cache: enter at 35%, exit at 15% (20-point deadband).
- **Dwell Timer**: Requires the condition to persist for N consecutive cycles.
  Enter: 3 cycles (30ms at 10ms poll). Exit: 5 cycles (50ms at 10ms poll).

Each hardware metric has its own independent filter pipeline instance. The
thermal signal is a boolean NVML throttle flag, so it uses only a `DwellTimer`
(no EMA/hysteresis) to confirm sustained throttling.

## Key Files

| Path                         | Purpose                                    |
|------------------------------|--------------------------------------------|
| `daemon/src/main.c`        | Daemon entry point, CLI, polling loop       |
| `daemon/src/filter.c`      | EMA, Hysteresis, DwellTimer, FilterPipeline |
| `daemon/src/state_machine.c` | Priority state machine, metric evaluation |
| `daemon/src/config.c`      | TOML config parsing                         |
| `daemon/src/shm.c`         | Shared memory writer/reader                 |
| `daemon/src/gpu.c`         | GPU tier detection, NVML monitoring         |
| `daemon/src/ebpf_cpu_monitor.c` | CPU cache monitoring via libbpf          |
| `daemon/src/perf_counter.c` | Raw perf_event_open fallback backend       |
| `ebpf/cpu_cache_monitor.c` | eBPF program for LLC miss counting          |
| `triton_kernels/gpu_config.py` | GPU property queries, config computation |
| `triton_kernels/portfolio.py` | Kernel portfolio manager, dynamic dispatch |
| `triton_kernels/attention_*.py` | Five FlashAttention kernel variants    |
| `vllm_plugin/dispatcher.py` | Adaptive dispatcher for vLLM integration  |
| `vllm_plugin/shm_reader.py` | Python shared memory reader                |
| `benchmarks/harness.py`     | Benchmark orchestration and result collection |
| `benchmarks/run_all.py`     | Full benchmark suite runner                 |
| `benchmarks/noise_injector.py` | Hardware noise injection tools          |
| `scripts/setup_env.sh`      | Development environment setup               |
| `scripts/analyze_results.py`| Post-benchmark analysis and reporting       |
| `config.toml`               | Default daemon configuration                |
