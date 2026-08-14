# Design Document: Adaptive Kernel Compilation for LLM Inference via eBPF and GPU Telemetry

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Finalized System States & Kernel Mappings](#2-finalized-system-states--kernel-mappings)
3. [Component Architecture](#3-component-architecture)
4. [Filtering Pipeline Design](#4-filtering-pipeline-design)
5. [Telemetry Layer Design](#5-telemetry-layer-design)
6. [Shared Memory Interface](#6-shared-memory-interface)
7. [vLLM Integration](#7-vllm-integration)
8. [Testing & Evaluation Plan](#8-testing--evaluation-plan)
9. [Build & Setup Instructions](#9-build--setup-instructions)
10. [Expected Results & Success Criteria](#10-expected-results--success-criteria)

---

## 1. System Overview

This project implements an adaptive LLM inference framework that bridges OS/hardware
observability (eBPF) and GPU telemetry (CUPTI/NVML) with ML kernel execution.

**Core Innovation**: Instead of compiling one "perfect" kernel, the compiler generates
a **Portfolio of kernels** -- each optimized for a different hardware state. A live
telemetry daemon reads hardware counters and writes a 1-byte state atom to shared memory.
The vLLM runtime reads this atom at Transformer layer boundaries and hot-swaps to the
appropriate kernel in nanoseconds.

```
+------------------+     +-------------------+
| Linux Kernel     |     | GPU Hardware      |
| (eBPF + /proc)   |     | (NVML; CUPTI stub)|
| - LLC Refs/Misses|     | - L2 Hit Rate*    |
| - Run Queue Len* |     | - VRAM Read BW*   |
| - NUMA Faults    |     | - SM Clock / Temp |
+--------+---------+     +---------+---------+
         |                         |
         |  Poll 10-100ms          |
         v                         v
+--------------------------------------------------+
|         Unified Telemetry Daemon (C)          |
|  1. Detect GPU Tier (DataCenter/Consumer/Legacy) |
|  2. Ingest OS + GPU data streams                 |
|  3. EMA + Hysteresis + Dwell Timer filtering     |
|  4. Priority State Machine evaluation            |
+------------------------+-------------------------+
                         | Atomic Shared Memory (u8)
                         v
+--------------------------------------------------+
|     vLLM Adaptive Dispatcher (Python)            |
|  Reads state (0-4), routes to pre-compiled       |
|  Triton kernel from the portfolio                |
+------------------------+-------------------------+
                         v
+--------------------------------------------------+
|     Triton Kernel Portfolio (In-Memory)          |
|  [0] 128x64 FP16 (8 warps)  -- Peak Throughput  |
|  [1] 64x32  FP16 (4 warps)  -- CPU Cache Safe   |
|  [2] 32x32  FP16 (4 warps)  -- L2 Bypass        |
|  [3] 128x64 FP16 (8 warps)  -- High Compute/BW  |
|  [4] 64x64  FP16 (4 warps)  -- Thermal Safe     |
+--------------------------------------------------+
```

*CUPTI is a stub -- L2 hit rate and DRAM BW are not measured on any tier (see
§5.2), so the L2/VRAM states below never fire on any GPU. Run-queue length is
read from `/proc/stat` (`procs_running`), not measured in BPF (see §3.2).

---

## 2. Finalized System States & Kernel Mappings

### State 0: OPTIMISTIC (Healthy)

| Property | Value |
|----------|-------|
| **Trigger** | All hardware metrics within normal bounds |
| **Kernel Config** | BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=4, FP16 |
| **Shared Memory** | ~144 KB/block |
| **Target** | >90% theoretical peak FP16 TFLOPS |
| **Rationale** | Large tiles maximize arithmetic intensity when caches are clean |

### State 1: CPU_CACHE_STARVED (OS Noise)

| Property | Value |
|----------|-------|
| **Trigger** | CPU LLC miss rate EMA > 35% for 3 cycles (30ms) |
| **Exit** | EMA < 15% for 5 cycles (50ms) |
| **Metric Source** | eBPF `perf_event` on `PERF_COUNT_HW_CACHE_MISSES` |
| **Kernel Config** | BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=2, FP16 |
| **Shared Memory** | ~48 KB/block |
| **Rationale** | Smaller tiles reduce CPU-side memory footprint; fewer warps = faster scheduling |

### State 2: GPU_L2_THRASHED (GPU Cache Noise)

| Property | Value |
|----------|-------|
| **Trigger** | L2 hit rate EMA < 20% for 3 cycles (150ms) -- *(inert, CUPTI stubbed)* |
| **Exit** | EMA > 50% for 5 cycles (250ms) |
| **Metric Source** | CUPTI PM Sampling `l2_cache_hit_rate` (not implemented) |
| **Kernel Config** | BLOCK_M=32, BLOCK_N=32, num_warps=4, num_stages=1, FP16 |
| **Shared Memory** | ~8 KB/block |
| **Rationale** | Tiny tiles fit in SM registers/L1, bypassing contaminated L2 |

### State 3: VRAM_SATURATED (Bandwidth Bound)

| Property | Value |
|----------|-------|
| **Trigger** | VRAM read BW EMA > 85% of max for 3 cycles (150ms) -- *(inert, CUPTI stubbed)* |
| **Exit** | EMA < 60% for 5 cycles (250ms) |
| **Metric Source** | CUPTI `dram_read_throughput` / NVML max BW (not implemented) |
| **Kernel Config** | BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=3, FP16 |
| **Shared Memory** | ~144 KB/block |
| **Rationale** | Large tiles maximize compute-to-memory ratio, reducing total bus traffic |
| **Note** | INT8 variant planned for Phase 2 (requires quantization integration) |

**Thresholds by GPU tier:**

| GPU | Max BW (GB/s) | Enter Threshold (85%) | Exit Threshold (60%) |
|-----|---------------|----------------------|---------------------|
| A100 SXM | 2039 | 1733 | 1223 |
| H100 SXM | 3350 | 2848 | 2010 |
| RTX 4090 | 1008 | 857 | 605 |
| RTX 3080 | 760 | 646 | 456 |
| RTX 3060 | 360 | 306 | 216 |
| GTX 1650 | 128 | N/A (Tier 3) | N/A |

### State 4: GPU_THERMAL_THROTTLED (Power/Heat)

| Property | Value |
|----------|-------|
| **Trigger** | NVML thermal-slowdown flag set for 3 cycles |
| **Exit** | Flag clear for 5 cycles |
| **Metric Source** | NVML `nvmlDeviceGetCurrentClocksThrottleReasons` (SW/HW thermal bits), falling back to `NVML_TEMPERATURE_THRESHOLD_SLOWDOWN` |
| **Kernel Config** | BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2, FP16 |
| **Shared Memory** | ~64 KB/block |
| **Rationale** | Fewer warps = fewer concurrent tensor cores = lower instantaneous power draw |

### Priority Order

When multiple states are active simultaneously, the state machine uses this priority
(highest first):

1. **GPU_THERMAL_THROTTLED** (safety: hardware protection)
2. **VRAM_SATURATED** (most severe performance degradation)
3. **GPU_L2_THRASHED** (inert -- CUPTI is a stub, never fires)
4. **CPU_CACHE_STARVED**
5. **OPTIMISTIC** (default)

---

## 3. Component Architecture

### 3.1 Unified Telemetry Daemon (`daemon/`)

**Language**: C (libbpf for eBPF, direct NVML calls; chosen over the earlier
Rust/aya prototype for direct NVML access and a dependency-light runtime)

**Modules**:
- `config.c` -- hand-written TOML parser, GPU tier detection
- `filter.c` -- EMA, Hysteresis, DwellTimer, FilterPipeline
- `state_machine.c` -- Priority state machine, metric evaluation
- `shm.c` -- POSIX shared memory writer (1-byte atomic writes)
- `ebpf_cpu_monitor.c` -- libbpf backend (perf-event LLC counters), reads
  `/proc` counters (run queue, NUMA)
- `perf_counter.c` -- raw `perf_event_open` fallback
- `gpu.c` -- NVML temperature/clock/throttle queries, tier detection; CUPTI
  PM Sampling is a stub (L2 hit rate, DRAM BW inactive)

**Polling architecture**:
- eBPF/CPU: 10ms interval (configurable)
- CUPTI: stubbed (L2 hit rate / DRAM BW not measured; the 50ms CUPTI poll
  interval in `config.toml` is unused)
- NVML: 50ms (all tiers)

### 3.2 eBPF Programs (`ebpf/`)

**Language**: C, compiled with clang to BPF bytecode

**Programs**:
- `cpu_cache_monitor.c` -- Two `perf_event` programs (`handle_cache_ref`,
  `handle_cache_miss`) attached to the LLC references/misses hardware counters

Run-queue length is read from `/proc/stat` (`procs_running`) rather than
measured in BPF, avoiding any kprobe/tracepoint attach and the tracefs
permissions they need.

**Data flow**: BPF maps (PERCPU_ARRAY) -> user-space daemon reads via `bpf_map_lookup_elem`

### 3.3 Triton Kernel Portfolio (`triton_kernels/`)

**Language**: Python/Triton

5 pre-compiled FlashAttention variants, each a separate `@triton.jit` function
with different `tl.constexpr` parameters (BLOCK_M, BLOCK_N, num_warps, num_stages).

### 3.4 vLLM Plugin (`vllm_plugin/`)

**Current state**: ships a standalone `ShmReader` (reads the 1-byte state atom)
and `AdaptiveDispatcher` (maps state -> portfolio kernel via `get_kernel_for_state`,
falling back to the optimistic kernel). The benchmarks use these directly.

**Planned integration**: an `AttentionBackend` subclass registered in vLLM's
`AttentionBackendEnum`, whose `forward()` reads shared memory and dispatches to
the appropriate kernel variant. **This is not implemented or tested** (see
`docs/vllm_plugin.md`).

---

## 4. Filtering Pipeline Design

### 4.1 Exponential Moving Average (EMA)

**Formula**: `y[n] = alpha * x[n] + (1 - alpha) * y[n-1]`

**Alpha selection**: `alpha = 0.3` for all metrics (tunable via config)

| Alpha | Equivalent Window | Behavior |
|-------|-------------------|----------|
| 0.1 | ~19 samples | Heavy smoothing, ignores spikes |
| 0.3 | ~5 samples | Moderate smoothing (chosen) |
| 0.5 | ~3 samples | Responsive, light smoothing |

**Effect at alpha=0.3, 10ms polling**:
- A 5ms cache miss spike (5% -> 60%) produces EMA jump from 5% to ~21%
- Must trend upward over 3+ cycles (30ms) to cross the 35% threshold

### 4.2 Hysteresis (Dual Thresholds)

**Enter threshold**: 35% (CPU cache), 20% L2 hit (GPU), 85% BW utilization
**Exit threshold**: 15% (CPU cache), 50% L2 hit (GPU), 60% BW utilization

**Deadband**: The gap between enter and exit thresholds prevents chattering.
If EMA hovers at 34-36%, the state will not oscillate because:
- It must cross 35% to enter (rises through 35%)
- It must drop below 15% to exit (83% deadband width for CPU cache)

### 4.3 Minimum Dwell Timers

**Enter dwell**: 3 consecutive cycles at 10ms = 30ms (eBPF), 3 x 50ms = 150ms (NVML)
**Exit dwell**: 5 consecutive cycles at 10ms = 50ms (eBPF), 5 x 50ms = 250ms (NVML)

**Purpose**: Even if EMA crosses hysteresis threshold, the condition must be sustained.
A 10ms OS interrupt will not trigger a state change because it won't survive 30ms.

### 4.4 Combined Pipeline

```
Raw metric -> EMA (smooth) -> Hysteresis (deadband) -> Dwell Timer (temporal) -> Confirmed
```

Each metric has its own independent FilterPipeline instance. The StateMachine
evaluates all pipelines and selects the highest-priority active state.

---

## 5. Telemetry Layer Design

### 5.1 eBPF CPU Monitoring

**Hardware counters**:
- `PERF_COUNT_HW_CACHE_MISSES` -- LLC miss count
- `PERF_COUNT_HW_CACHE_REFERENCES` -- LLC reference count
- Derived: `llc_miss_rate = misses / references * 100`

**Implementation**: eBPF program attached via `perf_event_open()` syscall.
Data stored in `BPF_MAP_TYPE_PERCPU_ARRAY` (lockless, per-CPU).
Daemon reads every 10ms via `bpf_map_lookup_elem()`.

**Overhead**: < 0.1% (JIT-compiled kernel bytecode, per-CPU lockless maps)

### 5.2 CUPTI GPU Monitoring

**Status: STUB.** CUPTI is **not implemented** in the daemon. The `cupti`
section is design intent only -- `gpu.c` contains no CUPTI code, and the
`cupti_interval_ms` config value is unused. L2 hit rate and DRAM bandwidth are
therefore not measured, and `GPU_L2_THRASHED` / `VRAM_SATURATED` never fire.

**Metrics** (design intent): `l2_cache_hit_rate`, `dram_read_throughput`, `dram_utilization`

**API** (design intent): PM Sampling (`cuptiPmSamplingEnable/Start/Stop/Decode`)
- Non-blocking, does not serialize GPU workloads
- Requires config image generated per GPU architecture
- HW ring buffer (64 MB) decodes asynchronously

**Overhead** (projected, if implemented):
- Tier 1 (A100/H100): 1-3% at 50ms polling
- Tier 2 (RTX 30xx/40xx): 2-4% at 100ms polling
- Tier 3 (Pascal/Turing): would be DISABLED (10-15% overhead)

### 5.3 NVML Monitoring

**Metrics**: Temperature, SM clock, memory clock, throttle reasons

**API**: `nvmlDeviceGetTemperature`, `nvmlDeviceGetClockInfo`,
`nvmlDeviceGetCurrentClocksThrottleReasons`

**Overhead**: Negligible (driver query, no PMU interaction)

---

## 6. Shared Memory Interface

**Format**: Single byte at a fixed POSIX shared memory path

**Path**: `/dev/shm/ebpf-telem-state` (configurable)

**Protocol**:
- Daemon opens with `O_CREATE | O_RDWR`, maps 1 byte
- Dispatcher opens with `O_RDONLY`, maps 1 byte (MAP_SHARED, PROT_READ)
- Daemon writes atomically (single byte write is atomic on x86)
- Dispatcher reads at each Transformer layer boundary

**State values**:
| Value | State |
|-------|-------|
| 0 | OPTIMISTIC |
| 1 | CPU_CACHE_STARVED |
| 2 | GPU_L2_THRASHED |
| 3 | VRAM_SATURATED |
| 4 | GPU_THERMAL_THROTTLED |

---

## 7. vLLM Integration

> **Status:** the `AdaptiveAttentionBackend` wiring below is a design proposal
> and does not exist in this repository yet (see §3.4 and `docs/vllm_plugin.md`).
> What ships today is the standalone `ShmReader` + `AdaptiveDispatcher`.

### Integration Method

Create a new `AttentionBackend` subclass that wraps the kernel portfolio:

```python
class AdaptiveAttentionBackend(AttentionBackend):
    @staticmethod
    def get_impl_cls():
        return AdaptiveAttentionImpl

class AdaptiveAttentionImpl(AttentionImpl):
    def __init__(self, ...):
        self.dispatcher = AdaptiveDispatcher()

    def forward(self, layer, query, key, value, kv_cache, metadata, output):
        return self.dispatcher.dispatch_attention(
            query, key, value, IS_CAUSAL=...
        )
```

### Registration

```python
# In vllm/v1/attention/backends/registry.py
@register_backend(AttentionBackendEnum.ADAPTIVE)
class AdaptiveAttentionBackend(...):
    ...
```

### Dispatch Point

The dispatcher reads shared memory at the **start of each DecoderLayer.forward()**.
This ensures:
1. State is checked once per Transformer layer (not per-token)
2. Kernel swap cost is amortized over the entire layer computation
3. The 10-100ms daemon polling interval is well-aligned with layer execution time

---

## 8. Testing & Evaluation Plan

### 8.1 Unit Tests (`daemon/tests/`)

| Test | What it validates |
|------|-------------------|
| `test_ema_converges_to_steady_state` | EMA filter converges to constant input |
| `test_ema_smooths_spike` | EMA does not jump to instantaneous spike value |
| `test_hysteresis_enter_exit` | Hysteresis state transitions at correct thresholds |
| `test_hysteresis_deadband` | Values in deadband do not cause state oscillation |
| `test_inverted_hysteresis_enter_exit` | Inverted enter/exit threshold pairs still work |
| `test_dwell_timer_requires_sustained_condition` | Dwell timer rejects transient conditions |
| `test_dwell_timer_resets_on_false` | Dwell timer resets when condition clears |
| `test_dwell_timer_exit_requires_clear_period` | Dwell timer requires clear period to exit |
| `test_filter_pipeline_full` | End-to-end pipeline (EMA+Hysteresis+Dwell) |
| `test_state_machine_optimistic_when_healthy` | Default state is OPTIMISTIC |
| `test_state_machine_thermal_priority` | Thermal throttling overrides all other states |
| `test_state_machine_priority_order` | Priority order resolves when multiple states active |
| `test_state_machine_cupti_none_skips_l2_and_vram` | L2/VRAM states skipped when CUPTI is a stub |
| `test_state_machine_skips_l2_on_legacy` | L2 state disabled for Tier 3 GPUs |

14 tests total (`test_filter.c` + `test_state_machine.c`).

### 8.2 Integration Tests

| Test | What it validates |
|------|-------------------|
| Daemon writes state to shared memory | SHM write/read roundtrip |
| Dispatcher reads state and selects kernel | Python SHM reader + kernel portfolio |
 End-to-end: noise injection -> state change -> kernel swap | Full pipeline |

### 8.3 Benchmarking Scenarios

#### Scenario A: Baseline (No Noise)
- Run inference with no background processes
- Collect P50/P90/P95/P99 latency, throughput (TPS)
- Establishes the "best case" baseline

#### Scenario B: CPU Cache Thrashing
- Spawn background threads that access 64MB+ arrays to evict LLC
- Measure P99 latency spike with static vs adaptive dispatch
- **Hypothesis**: Adaptive dispatch reduces P99 by 20-35%

#### Scenario C: VRAM Bandwidth Saturation
- Allocate and stream large GPU tensors to saturate memory bus
- Compare throughput with static vs adaptive (larger tile) dispatch
- **Hypothesis**: Adaptive dispatch maintains 70-80% of baseline TPS vs 40-50% static

#### Scenario D: Thermal Throttling
- Run compute-heavy kernels to heat GPU, then measure inference
- Compare sustained throughput with thermal-aware kernel
- **Hypothesis**: Adaptive dispatch recovers 15-25% throughput during throttle

#### Scenario E: Mixed Workload
- Combine multiple noise sources simultaneously
- Verify priority state machine selects highest-priority state
- Measure transition latency (time from noise start to kernel swap)

### 8.4 Metrics to Collect

| Metric | Tool | How to Measure |
|--------|------|----------------|
| Token latency (P50/P90/P99) | Custom harness | `time.perf_counter_ns()` around each token generation |
| Throughput (tokens/sec) | Custom harness | Total tokens / total time |
| Kernel execution time | `torch.cuda.Event` | CUDA events bracketing kernel launch |
| GPU temperature | NVML | `nvmlDeviceGetTemperature` per sample |
| GPU SM clock | NVML | `nvmlDeviceGetClockInfo` per sample |
| LLC miss rate | eBPF daemon | `/proc` perf counters |
| L2 hit rate | CUPTI PM Sampling (stub -- not measured) | `l2_cache_hit_rate` metric |
| VRAM bandwidth | CUPTI PM Sampling (stub -- not measured) | `dram_read_throughput` metric |
| State transitions | Daemon log | Count and timestamp of each state change |
| Kernel swap overhead | Dispatcher log | Time between SHM read and kernel launch |

### 8.5 Noise Injection Tools

| Tool | Purpose | Implementation |
|------|---------|----------------|
| `cache_thrash.py` | Evict CPU LLC | Threads touching 64MB+ arrays |
| `vram_saturation.py` | Saturate GPU memory bus | Streaming large GPU tensor allocations |
| `thermal_stress.py` | Heat GPU | Continuous large matrix multiplications |

### 8.6 Analysis Pipeline

1. Run `benchmarks/run_all.py` with each scenario
2. Results saved to `benchmark_results.json`
3. `scripts/analyze_results.py` generates:
   - Latency distribution plots (CDF)
   - Throughput comparison bar charts
   - State transition timeline
   - P99 latency reduction percentages

---

## 9. Build & Setup Instructions

### Prerequisites

```bash
# System packages
sudo apt install -y clang llvm libelf-dev libbpf-dev bpftool

# NVIDIA: working driver + NVML dev headers/libs. The daemon's Makefile looks
# for the NVML header under /opt/cuda/.../include and libnvidia-ml.so under
# /usr/lib (adjust NVML_CFLAGS/NVML_LIBS if yours differ).

# Python environment
python -m venv triton-env
source triton-env/bin/activate
pip install torch triton nvidia-ml-py
```

### Build eBPF Programs

```bash
cd ebpf/
make
```

### Build Daemon

```bash
cd daemon/
make          # links the eBPF blob and produces daemon/ebpf-telem-daemon
make test     # unit tests
```

### Run

```bash
# One-time: grant capabilities (cleared on rebuild)
sudo setcap cap_perfmon,cap_bpf=ep daemon/ebpf-telem-daemon

# Terminal 1: Start daemon (unprivileged)
./daemon/ebpf-telem-daemon --shm-path /dev/shm/ebpf-telem-state

# Terminal 2: Run the benchmark suite (drives the dispatcher directly;
# the vLLM --attention-backend adaptive flag is NOT implemented yet)
python -m benchmarks.run_all --output results.json
```

---

## 10. Expected Results & Success Criteria

### Primary Success Criteria

| Criterion | Target | How to Measure |
|-----------|--------|----------------|
| P99 latency reduction under noise | 20-50% | Compare static vs adaptive P99 in Scenario B/C |
| Negligible profiling overhead | < 5% | Compare baseline TPS with daemon running vs not |
| Correct state transitions | 100% | Unit tests + integration tests pass |
| No kernel thrashing | 0 oscillations/sec | Monitor state transitions during steady noise |
| Daemon reliability | No crashes in 24h | Long-running integration test |

### Secondary Success Criteria

| Criterion | Target | How to Measure |
|-----------|--------|----------------|
| Edge AI viability (GTX 1650) | No thermal crash | Scenario D on Tier 3 GPU |
| Tier 3 overhead | < 1% | CUPTI stubbed (as on all tiers); only NVML + eBPF polling |
| Kernel swap latency | < 1ms | CUDA event timing around dispatch |
| Improved mean TPS under mixed load | 10-20% | Scenario E vs static dispatch |

### How to Judge if the Project is Working

1. **Correctness**: All 14 unit tests pass. Integration test shows state changes
   in response to injected noise.

2. **Performance**: Run the full benchmark suite. If adaptive dispatch shows
   statistically significant P99 improvement (p < 0.05 via paired t-test)
   across at least 2 noise scenarios, the core hypothesis is validated.

3. **Overhead**: Compare throughput with daemon running vs daemon stopped.
   If the difference is < 5%, the telemetry overhead is acceptable.

4. **Stability**: Run a 1-hour stress test with random noise injection.
   If state transitions are smooth (no oscillation > 1 Hz) and no kernel
   crashes occur, the system is stable.

5. **Generality**: Test on at least 2 GPU tiers (e.g., A100 + RTX 3060).
   Since CUPTI is a stub on every tier, the practical test is that the system
   adapts via eBPF + NVML alone on each tier.

---

## References

1. Tillet, P., et al. "Triton: An Intermediate Language and Compiler for Tiled
   Neural Network Computers." MLSys 2019.
2. Dao, T., et al. "FlashAttention: Fast and Memory-Efficient Exact Attention
   with IO-Awareness." NeurIPS 2022.
3. Gregg, B. "BPF Performance Tools." Addison-Wesley, 2019.
4. Hellerstein, J.L., et al. "Feedback Control of Computing Systems." Wiley, 2004.
5. Hyndman, R.J., & Athanasopoulos, G. "Forecasting: Principles and Practice."
   OTexts, 2018. (Section 6.2: EMA mathematics)
6. NVIDIA CUPTI Documentation. https://docs.nvidia.com/cupti/
7. Linux Kernel BPF Documentation. https://www.kernel.org/doc/html/latest/bpf/
