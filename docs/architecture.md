# System Architecture

## Overview

This project implements an adaptive LLM inference framework that adjusts the
inference engine to the current hardware condition based on real-time
telemetry. It originally hot-swapped Triton FlashAttention kernels per
Transformer layer for a vLLM workload; the runtime has since moved to
**llama.cpp**, whose kernels are compiled into the binary, so adaptation now
happens at the *engine-configuration* level: the consumer restarts
`llama-server` with a profile of startup arguments matched to the hardware
state (see `docs/vllm_vs_llamacpp.md` for the full migration story).

The system has four major components:

1. **eBPF Telemetry Daemon** (C) -- reads CPU and GPU hardware counters, applies
   filtering, evaluates a state machine, and writes a 1-byte state atom to shared memory.
2. **eBPF Programs** (C) -- two kernel-space programs attached to perf events
   for LLC reference/miss counting. Run-queue length is read from `/proc/stat`,
   not measured in BPF.
3. **llama.cpp Controller** (Python) -- reads the state atom from shared
   memory and restarts `llama-server` with the argument profile for the active
   state (`llama_cpp_plugin/`).
4. **Triton Kernel Portfolio** (Python/Triton, **legacy**) -- five FlashAttention
   variants from the old vLLM integration. Kept as reference; no longer on the
   runtime path.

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
 |        llama.cpp Controller (Python)                |
 |  Reads state atom, maps to a llama-server profile   |
 |  Restarts llama-server with the profile's args on   |
 |  state change (engine knobs are startup-only)       |
 +------------------------+----------------------------+
                          |
                          v
 +-----------------------------------------------------+
 |        llama-server (llama.cpp)                     |
 |  GGUF model, compiled-in ggml kernels               |
 |  Profile controls: --n-gpu-layers, --threads,       |
 |  --flash-attn, --kv-cache-type, batch, priority     |
 |  OpenAI-compatible API on a fixed host/port         |
 +-----------------------------------------------------+
```

## Hardware States

The daemon classifies the current hardware condition into one of five states.
The **Engine Strategy** column is the llama.cpp profile applied on that state
(`llama_cpp_plugin/profiles.py`); the old vLLM/Triton strategies are described
in `docs/vllm_vs_llamacpp.md`.

| Value | State                | Trigger                                      | Engine Strategy (llama.cpp profile) |
|-------|----------------------|----------------------------------------------|--------------------------------------|
| 0     | Optimistic           | All metrics healthy                          | Full GPU offload, flash-attn on, all cores |
| 1     | CPU Cache Starved    | LLC miss rate > 35% (EMA) for 30ms          | Half CPU threads, keep full offload |
| 2     | GPU L2 Thrashed      | L2 hit rate < 20% (EMA) for 150ms *(stub — never fires)* | Quantized KV cache, flash-attn on |
| 3     | VRAM Saturated       | Memory BW > 85% of max for 150ms *(stub — never fires)* | Halved offload, quantized KV, small ubatch |
| 4     | GPU Thermal Throttled| NVML thermal slowdown flag for 30ms        | Mostly-CPU offload, quarter threads, low priority |

When multiple conditions are active, priority order is:
**Thermal > VRAM > L2 > CPU Cache > Optimistic**

## Legacy Triton Kernel Configs (reference)

The GPU-aware kernel config system below powered the old vLLM integration and
is retained for reference only. Kernel configs were **not hardcoded**; they were
computed from the GPU's actual hardware properties at startup via
`triton_kernels/gpu_config.py`.

Five properties determined the config:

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

The daemon and the llama.cpp controller communicate through a single byte in
POSIX shared memory.

- **Path**: `/dev/shm/ebpf-telem-state` (configurable via `--shm-path`)
- **Format**: 1 byte, values 0-4 mapping to the five states
- **Writer**: daemon opens with `O_CREATE | O_RDWR`, writes atomically
- **Reader**: llama.cpp controller opens with `O_RDONLY`, mmaps read-only
- **Atomicity**: single-byte writes are atomic on x86-64

The daemon writes every poll cycle (default 10ms). The controller reads it on
its own poll interval (default 500ms) and only acts when the state *changes*
(restarting `llama-server` with the new profile). Unlike the old vLLM design
there is no per-layer read -- adaptation is coarse and state-driven, not
per-request.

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
| `llama_cpp_plugin/controller.py` | SHM watch, llama-server restart on state change |
| `llama_cpp_plugin/profiles.py` | HardwareState -> llama-server argument profiles |
| `llama_cpp_plugin/client.py` | Minimal stdlib HTTP client for llama-server   |
| `llama_cpp_plugin/shm_reader.py` | Python shared memory reader (runtime-agnostic) |
| `llama_cpp_plugin/shm_writer.py` | Python SHM writer (benchmark/test simulation)  |
| `triton_kernels/*`       | Legacy Triton kernel portfolio (reference only) |
| `benchmarks/harness.py`  | Legacy Triton benchmark orchestration          |
| `benchmarks/run_all.py`  | Legacy Triton benchmark suite runner           |
| `benchmarks/llama_cpp_runner.py` | llama.cpp adaptive benchmark runner     |
| `benchmarks/noise_injector.py` | Hardware noise injection tools          |
| `scripts/setup_env.sh`      | Development environment setup               |
| `scripts/setup_llama_cpp.sh` | Build llama.cpp for the adaptive runtime   |
| `scripts/analyze_results.py`| Post-benchmark analysis and reporting       |
| `config.toml`               | Default daemon configuration                |
