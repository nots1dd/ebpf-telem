# Telemetry Daemon

The daemon is a C binary (`daemon/ebpf-telem-daemon`) that polls CPU and GPU
hardware counters, applies filtering, evaluates a priority state machine, and
writes the resulting hardware state byte to shared memory.

## Architecture

```
src/main.c              (CLI, polling loop, signal handling)
  |-- src/config.c      (hand-written TOML parser + GPU tier detection)
  |-- src/ebpf_cpu_monitor.c   (libbpf backend: perf-event LLC counters)
  |-- src/perf_counter.c       (raw perf_event_open fallback)
  |-- src/gpu.c         (NVML polling: clocks, temp, bus width, tier)
  |-- src/filter.c      (EMA, Hysteresis, DwellTimer, FilterPipeline)
  |-- src/state_machine.c      (priority state machine)
  |-- src/shm.c         (shared memory writer)
  |-- src/log.c         (stderr logger, EBPF_TELEM_LOG level)
```

The eBPF ELF (`ebpf/cpu_cache_monitor.o`) is embedded into the binary as a
binary blob (`ld -r -b binary`) and loaded via `bpf_object__open_mem`.

## Main Loop

The daemon runs a single-threaded polling loop in `main.c`:

1. Reads CPU metrics (LLC miss rate, run queue length) from the eBPF backend
2. Reads GPU metrics (clocks, temperature, L2/DRAM if available) via NVML
3. Feeds metrics through filter pipelines into the state machine
4. Writes the resulting state byte to shared memory
5. Sleeps for the configured polling interval

## CLI Arguments

```
ebpf-telem-daemon [OPTIONS]

Options:
  -s, --shm-path <PATH>    Shared memory path [default: /dev/shm/ebpf-telem-state]
  -g, --gpu-index <INDEX>  GPU device index [default: 0]
  -c, --config <PATH>      Config file path [default: config.toml]
  -v, --verbose            Debug logging
```

## Configuration (`config.toml`)

```toml
[polling]
ebpf_interval_ms = 10     # CPU polling interval
cupti_interval_ms = 50     # CUPTI polling interval (unused in main loop currently)
nvml_interval_ms = 50      # NVML polling interval (unused in main loop currently)

[filter]
ema_alpha = 0.3            # EMA smoothing factor
enter_dwell_cycles = 3     # Cycles to confirm state entry
exit_dwell_cycles = 5      # Cycles to confirm state exit

[thresholds]
cpu_cache_starved_enter_pct = 35.0
cpu_cache_starved_exit_pct = 15.0
gpu_l2_thrashed_enter_pct = 20.0     # Enter when L2 hit rate < 20%
gpu_l2_thrashed_exit_pct = 50.0      # Exit when L2 hit rate > 50%
vram_saturated_enter_pct = 85.0      # Enter when BW > 85% of max
vram_saturated_exit_pct = 60.0       # Exit when BW < 60% of max
```

## Components

### Config (`config.c`)

Hand-written TOML parser with an offsetof table mapping config keys to struct
fields. Parses `[polling]`, `[filter]`, and `[thresholds]` sections into a
`Config` struct.

### GPU Tier Detection (`gpu.c`)

On startup the daemon queries NVML for the GPU architecture via
`nvmlDeviceGetArchitecture()` and classifies it:

- Hopper/Blackwell/Rubin -> `DataCenter` (Tier 1)
- Ampere/Ada -> `ModernConsumer` (Tier 2)
- Everything else -> `Legacy` (Tier 3)

If the architecture query fails (returns UNKNOWN), it defaults to `Legacy`.
On `Legacy` GPUs the L2 and VRAM state checks are skipped.

### NVML Monitor (`gpu.c`)

Reads real GPU metrics via `libnvidia-ml.so`:
- Current SM clock and max SM clock
- Current memory clock and max memory clock
- GPU temperature
- Memory bus width
- Computed max memory bandwidth: `(bus_width / 8) * mem_clock_hz / 1e9` GB/s
- Thermal throttle detection: `nvmlDeviceGetCurrentClocksThrottleReasons()`,
  checking the SW/HW thermal-slowdown bits. Falls back to comparing the current
  temperature against the driver's slowdown threshold
  (`NVML_TEMPERATURE_THRESHOLD_SLOWDOWN`). A clock-ratio heuristic is
  deliberately **not** used: an idle GPU downclocks to its base clock, which is
  normal power management, not thermal throttling.

### CPU Monitor (`ebpf_cpu_monitor.c`)

Dual-backend CPU monitor:

**eBPF backend** (requires `cap_bpf` + `cap_perfmon`):
- Loads the embedded eBPF ELF via `bpf_object__open_mem`
- Attaches `handle_cache_ref` to the `cache-references` hardware counter and
  `handle_cache_miss` to the `cache-misses` counter on all CPUs via
  `perf_event_open()` (references includes misses; miss rate is
  `misses / references`). Both programs are `SEC("perf_event")` programs
  attached to already-open perf event fds, so nothing reads tracefs.
- Reads the per-CPU counters map and sums across CPUs
- Computes LLC miss rate from the summed `cache-misses` / `cache-references`
  counters read from the map

**perf counter fallback** (`perf_counter.c`):
- If libbpf cannot load/attach (e.g. no capabilities), falls back to raw
  `perf_event_open(2)` counters for `cache-misses` / `cache-references`
- Works under `cap_perfmon` alone

Both backends read:
- **Run queue length**: `procs_running` from `/proc/stat`
- **NUMA faults**: `numa_fault` from `/proc/vmstat`

### Filter Pipeline (`filter.c`)

Each continuous metric (LLC miss rate, L2 hit rate, VRAM BW) gets its own
`FilterPipeline` instance containing:
- `EmaFilter`: exponential moving average with configurable alpha
- `Hysteresis`: dual-threshold state tracker (enter/exit)
- `DwellTimer`: requires N consecutive confirmed cycles (entry and exit)

The thermal signal is a boolean NVML throttle flag, so it uses only a
`DwellTimer` (no EMA/hysteresis) to confirm sustained throttling.

### State Machine (`state_machine.c`)

Evaluates all filters and selects the highest-priority active state. Thermal
enters after `enter_dwell_cycles` consecutive throttle reports and clears after
`exit_dwell_cycles` clear reports. On Legacy GPUs, L2 and VRAM checks are
skipped entirely.

### Shared Memory Writer (`shm.c`)

Opens (or creates) the SHM file, truncates to 1 byte, and writes the state byte
on each poll cycle via `lseek` + `write` + `fsync` (single-byte, atomic enough
for the state atom).

## Building

```bash
cd ebpf && make          # build cpu_cache_monitor.o with clang
cd daemon && make        # build daemon, embedding the eBPF blob
cd daemon && make test   # run unit tests
```

Requires `libbpf` (via pkg-config), NVML headers (CUDA toolkit), and
`clang`/`llvm` to compile the eBPF program.

## Running

The daemon runs unprivileged. The binary carries file capabilities
`cap_perfmon,cap_bpf=ep`:

```bash
sudo setcap cap_perfmon,cap_bpf=ep daemon/ebpf-telem-daemon

./daemon/ebpf-telem-daemon --shm-path /dev/shm/ebpf-telem-state
```

- `cap_perfmon` permits `perf_event_open` for the cpu-wide LLC hardware
  counters (perf_event_paranoid=2).
- `cap_bpf` permits loading and attaching BPF programs/maps.

No tracefs access is needed: both BPF programs are `SEC("perf_event")` programs
attached to already-open perf event fds, and run-queue length is read from
`/proc/stat`.

**Note**: file capabilities are cleared on every rebuild (`make`), so `setcap`
must be re-run after rebuilding.

Set `EBPF_TELEM_LOG=debug` for verbose logging. If the eBPF backend cannot be
loaded, a WARN is logged and the daemon falls back to perf counters; if those
are also unavailable, LLC metrics are reported as zero.

## Tests

```bash
cd daemon && make test
```

14 unit tests in `daemon/tests/` cover the filter pipeline and state machine.

## Limitations

- Single GPU only (hardcoded to `gpu_index` at startup)
- CUPTI monitor is a stub (no real L2/DRAM metrics yet); L2/VRAM states only
  active on DataCenter/ModernConsumer tiers
- The main loop uses a single polling interval for all sources (not per-source)
- The eBPF path needs `cap_perfmon`+`cap_bpf`; without them the daemon silently
  degrades to perf counters (run-queue/NUMA still work from `/proc`)
