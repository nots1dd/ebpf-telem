# ebpf-telem

eBPF + NVML telemetry daemon that observes CPU and GPU pressure and exposes a
single hardware-state byte over shared memory, so a Triton/vLLM workload can
pick a kernel tuned for the current bottleneck.

> **Status — read this first.** This is a research scaffold, not production
> software. The codebase started as a rushed prototype and parts of it are
> still sloppy or incomplete (see [Current limitations](#current-limitations)).
> `docs/` was largely written by an AI and is a *guide to intent*, not a
> guarantee of behavior — verify before trusting. The current state works on a
> single NVIDIA GPU (developed against a GTX 1650 / Turing) and has passed its
> unit tests and benchmark suite, but the adaptive kernel decision has NOT been
> proven to beat a fixed kernel yet.

## What it does today

- **CPU monitor** (`ebpf_cpu_monitor.c`) — LLC miss rate via an eBPF perf-event
  pair (`cache-miss` / `cache-ref`) or raw perf counters, plus run-queue length
  and NUMA-fault rate from `/proc`. Falls back cleanly: eBPF → perf counters →
  a null backend.
- **GPU monitor** (`gpu.c`) — NVML clocks (current/max), memory bus width,
  temperature, thermal-throttle flags, slowdown threshold, and a generation
  tier. GPU-only data comes from NVML, not CUPTI (see limitations).
- **State machine** — 5 hardware states, priority ordered, each gated by an
  EMA + hysteresis + dwell filter so a condition must persist before the state
  flips:

  | byte | state | signal |
  |----:|-------|--------|
  | 0 | `OPTIMISTIC` | default |
  | 1 | `CPU_CACHE_STARVED` | LLC miss rate ≥ threshold |
  | 2 | `GPU_L2_THRASHED` | CUPTI L2 hit rate (stub — never fires) |
  | 3 | `VRAM_SATURATED` | CUPTI DRAM BW (stub — never fires) |
  | 4 | `GPU_THERMAL_THROTTLED` | NVML thermal slowdown flag |

- **SHM protocol** — 1 byte written to `/dev/shm/ebpf-telem-state`
  (`lseek` + `write` + `fsync`), read via `mmap` by consumers.
- **Consumers** — a Triton FlashAttention kernel portfolio (one kernel per
  state) with GPU-aware config math in `triton_kernels/gpu_config.py`, a vLLM
  dispatcher plugin (`vllm_plugin/`), and a benchmark suite
  (`benchmarks/run_all.py` + `scripts/analyze_results.py`).
- **Tests** — 14 C unit tests covering the filter pipeline and state machine.

## Layout

```
Makefile                  top-level: all / test / clean
ebpf/                     cpu_cache_monitor.c → cpu_cache_monitor.o (BPF)
daemon/                   C daemon (embeds the BPF blob as ebpf_prog_blob.o)
  src/                    main, config, filter, state_machine, gpu, perf_counter,
                          ebpf_cpu_monitor, shm
  tests/                  C unit tests
triton_kernels/           FlashAttention kernels + gpu_config.py
vllm_plugin/              shm_reader.py + dispatcher
benchmarks/               run_all.py
scripts/                  setup/run/analyze helpers (analyze_results.py)
docs/                     design + component docs
```

## Prerequisites

- Linux with a recent kernel and BPF enabled (`CONFIG_BPF_SYSCALL=y`)
- `clang` (BPF target), `cc`, `make`, `ld`
- `libbpf` (dev package, found via `pkg-config`)
- NVIDIA driver + `libnvidia-ml`
- NVML headers — the daemon build defaults to
  `/opt/cuda/targets/x86_64-linux/include` (`NVML_CFLAGS`/`NVML_LIBS` in
  `daemon/Makefile`)
- Python: a venv with `torch`, `triton`, `nvidia-ml-py` for kernels/benchmarks
  (`scripts/setup_env.sh` bootstraps one)

## Build

```sh
make          # builds ebpf/ then daemon/ (embeds the BPF object)
make test     # builds + runs the 14 C unit tests
make clean
```

The daemon build requires privileges-adjacent tooling only at *runtime* — it
compiles as a normal user. Building only needs the NVML header path and
`libnvidia-ml.so` present.

## Run

```sh
./daemon/ebpf-telem-daemon \
    -s /dev/shm/ebpf-telem-state \   # SHM state file
    -g 0 \                           # NVML device index
    -c config.toml \                 # tuning
    -v                               # debug logging (or EBPF_TELEM_LOG=debug)
```

**Privileges.** The eBPF backend needs only two file capabilities — `CAP_BPF`
to load the BPF object and `CAP_PERFMON` for the cpu-wide LLC perf events. The
programs attach to already-open perf event fds, so **no root and no
tracefs access are needed**:

```sh
sudo setcap cap_perfmon,cap_bpf=ep ./daemon/ebpf-telem-daemon
```

Re-apply the capability after rebuilding the daemon (`make` produces a new
binary and drops file caps). Without capabilities the daemon logs a warning and
falls back to perf counters, then to the null backend — it keeps running and
keeps writing a (stale) state byte, so consumers degrade to `OPTIMISTIC`. You
must restart it (or re-run it with `capsh`) after setting the capability, since
the fallback is chosen at startup.

**Config.** `config.toml` tunes poll intervals, EMA alpha, enter/exit dwell
cycles, and the CPU-cache/L2/VRAM thresholds. L2 and VRAM thresholds are
currently inert (see limitations).

## Consumers

```sh
triton-env/bin/python -m benchmarks.run_all --output results.json
triton-env/bin/python scripts/analyze_results.py results.json
```

`vllm_plugin/dispatcher.py` maps the SHM byte to a kernel in `triton_kernels/`
and falls back to the optimistic kernel when the daemon isn't running.

## GPU tiers

`gpu.c` classifies the device from `nvmlDeviceGetArchitecture`:

| tier | arch | meaning |
|------|------|---------|
| `DataCenter` | Hopper / Blackwell / Rubin | big L2, wide bus |
| `ModernConsumer` | Ampere / Ada / Turing consumer | mid |
| `Legacy` | anything else / `UNKNOWN` | conservative |

On `Legacy` the state machine never engages the L2/VRAM states regardless of
stubs. The kernel config math in `gpu_config.py` is separate and GPU-aware: it
probes shared mem per SM, SM count, L2 size, and memory bus width directly and
derives `BLOCK_M`/`BLOCK_N`/`num_warps`/`num_stages` from those physical
resources instead of a hardcoded tier table.

## Current limitations

- **CUPTI is a stub.** GPU L2 hit rate and DRAM read bandwidth are *not*
  measured, so `GPU_L2_THRASHED` and `VRAM_SATURATED` can never activate on any
  GPU. The daemon currently decides between `OPTIMISTIC`,
  `CPU_CACHE_STARVED`, and `GPU_THERMAL_THROTTLED` only.
- **Single GPU.** One device (index 0 by default); no multi-GPU or MIG
  awareness.
- **Thermal-only GPU decisions.** No power-cap / voltage-based throttling
  detection (a `SwPowerCap` flag is reported but ignored).
- **eBPF attach needs capabilities but is kernel-agnostic.** The two programs
  attach to plain perf-event hardware counters, so there is no kprobe or
  tracepoint and nothing kernel-version-fragile; without capabilities the
  daemon silently degrades to the perf-counter backend.
- **Adaptive win unproven.** On the GTX 1650 the benchmark shows the
  "optimistic" kernel is not always the fastest, and the measured P50s are
  poor. The scaffolding works; the per-state kernel tuning is not yet a win.
- **Config heuristics are heuristic.** `gpu_config.py` derives tile sizes from
  SM/shared-mem/L2 numbers but has not been validated on more than one GPU.
- **NVML bindings.** Python uses the `pynvml` module provided by the maintained
  `nvidia-ml-py` package. Install `nvidia-ml-py`, never the deprecated `pynvml`
  PyPI package — they collide on the `pynvml` module name and the old package
  emits a FutureWarning on import.

## NVIDIA API problems (NVML)

In the CUDA 13.x toolkit NVML is aggressively deprecating its classic API, and
the replacement is a half-migrated namespace. Relevant to this project:

- **`nvmlDeviceGetCurrentClocksThrottleReasons` is `DEPRECATED(13.0)`** — and the
  header declares **no replacement call**. The *naming* moved to "clocks event
  reasons" (`nvmlClocksEventReason*`), but the deprecated call is what still
  exists. The daemon calls it with a suppressed deprecation warning until
  NVIDIA publishes a real successor.
- **Inconsistent bit-macro naming.** The SW thermal bit has a new name
  (`nvmlClocksEventReasonSwThermalSlowdown`, `0x20`) but the HW thermal bit
  exists *only* under the old prefix
  (`nvmlClocksThrottleReasonHwThermalSlowdown`, `0x40`) — there is no
  `...EventReasonHwThermalSlowdown`. A program must handle both spellings and
  keep the deprecated aliases in its mask (see `gpu.c:is_thermal_throttled`).
- **`nvmlDeviceGetTemperature` is `DEPRECATED(13.0)`**, replaced by the
  versioned struct API `nvmlDeviceGetTemperatureV`
  (`nvmlTemperature_t`/`nvmlTemperature_v1`). The daemon already uses the `V`
  variant.
- **Idle clocks look like throttling.** An idle GPU legitimately reports low
  clocks with `GpuIdle` + `SwPowerCap` set. A naive "current clock < 85% of
  max ⇒ throttled" heuristic false-positives on every idle GPU — this exact
  bug was found and fixed by reading the throttle/event-reason bits instead.
- **ABI vs driver mismatch.** NVML is versioned at the binary level
  (`nvmlInit_v2`, `nvmlDeviceGetHandleByIndex_v2`, ...). Headers from a newer
  toolkit than the installed driver can reference symbols the running driver
  lacks; errors surface at runtime (`NVML_ERROR_*`), not build time.
- **`nvmlDeviceGetArchitecture` returns `UNKNOWN`** on older drivers, which
  silently forces the conservative `Legacy` tier.
- **pynvml vs nvidia-ml-py.** Install `nvidia-ml-py`; it ships the `pynvml`
  module. Do **not** install the PyPI `pynvml` package — it is deprecated, emits
  a FutureWarning, and collides with `nvidia-ml-py` on the `pynvml` module name.

## AMD GPU compatibility

**None today.** The GPU half of the daemon binds directly to NVML
(`nvml.h` / `libnvidia-ml`); it will not build or do anything useful on an AMD
system. Concretely:

- The **CPU/eBPF half is vendor-neutral** — LLC miss, run queue, NUMA faults,
  the state machine, filter pipeline, and SHM protocol would work unchanged.
- **Triton kernels**: torch+Triton run on ROCm (amdgpu), and the
  physical-resource config math would still compute configs, but it has only
  been exercised on NVIDIA hardware.
- **What an AMD port needs** (driver-specific, in `gpu.c`):
  1. Abstract the GPU monitor behind an interface (clocks, temperature,
     thermal-throttle signal, memory bandwidth, L2 counters).
  2. Replace NVML with an AMD backend — `amd-smi` / `rocm-smi-lib`
     (`amdsmi` C API) for clocks/temp/power and thermal state.
  3. Replace the CUPTI stub with ROCm profiler counters (`rocprofiler` or
     `amd-smi` perf counters) for L2/DRAM.
  4. Replace `nvmlDeviceGetArchitecture` tiering with a PCI-ID/marketing-name
     lookup — AMD has no equivalent generation enum.
- The remaining half-dozen modules and both consumers would not need to change.

## How it fares on modern GPUs

- **Thermal state works across NVIDIA generations** — the event/throttle-reason
  bits this daemon checks (SW `0x20`, HW `0x40`) are still the mechanism on
  modern parts, and the idle false-positive fix is generic, not Turing-specific.
  Untested on Blackwell/Rubin (no hardware), but nothing about the call path is
  legacy.
- **But the measurement half is the whole story for datacenter GPUs.** A Hopper
  H100 or Blackwell B200 is detected as the `DataCenter` tier, yet since CUPTI
  is a stub the two states that matter most there (`GPU_L2_THRASHED`,
  `VRAM_SATURATED`) never fire. On a modern datacenter card the daemon can only
  ever emit `CPU_CACHE_STARVED` and `GPU_THERMAL_THROTTLED` today.
- **`nvmlDeviceGetTemperatureV` and `getCurrentClocksThrottleReasons` remain on
  the deprecation treadmill**; a future driver may remove the latter entirely,
  which would require re-adding thermal detection via the (also deprecated)
  slowdown-threshold fallback or a then-current replacement.
- **The tier model itself is the acknowledged weak point.** GPUs no longer fit
  neat generation tiers — a datacenter card and a consumer card differ more
  within "modern" than generations differ across it. The codebase is already
  migrating toward direct physical-resource probing (`gpu_config.py`), which is
  the direction that scales to Hopper/Blackwell/Instinct; the daemon's NVML
  side should follow (query real SM count / shared-mem / L2 instead of a tier).
- In short: the **orchestration** (state machine, filtering, SHM, kernel
  dispatch) is hardware-agnostic and will age fine; the **sensing** is the
  bottleneck on modern GPUs — NVML deprecations on the NVIDIA side, no AMD
  backend, and a stubbed CUPTI/ROCm counter layer.
