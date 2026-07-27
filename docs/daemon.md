# Telemetry Daemon

The daemon is a Rust binary (`ebpf-telem-daemon`) that polls CPU and GPU hardware
counters, applies filtering, evaluates a priority state machine, and writes the
resulting hardware state to shared memory.

## Architecture

```
main.rs
  |-- config.rs        (TOML parsing)
  |-- ebpf/            (CPU monitoring)
  |     +-- cpu_monitor.rs   (eBPF perf counters + sysfs fallback)
  |-- gpu/             (GPU monitoring)
  |     +-- mod.rs           (tier detection, GpuMonitor orchestration)
  |     +-- nvml_ffi.rs      (raw FFI bindings to libnvidia-ml.so)
  |     +-- nvml_monitor.rs  (NVML polling: clocks, temp, bus width)
  |     +-- cupti_monitor.rs (CUPTI stub -- L2 hit rate, DRAM BW)
  |-- filter.rs        (EMA, Hysteresis, DwellTimer)
  |-- state_machine.rs (priority state machine)
  |-- shm.rs           (shared memory writer)
  |-- telemetry.rs     (stub CPU/GPU metric pollers)
  |-- tests.rs         (unit tests)
```

## Main Loop

The daemon runs a single-threaded polling loop in `main.rs`:

```rust
loop {
    let cpu_metrics = ebpf_ctx.poll()?;
    let gpu_metrics = gpu_ctx.poll()?;
    let unified_state = state_machine.evaluate(&cpu_metrics, &gpu_metrics);
    shm.write_state(unified_state)?;
    thread::sleep(poll_interval);
}
```

Each iteration:
1. Reads CPU metrics (LLC miss rate, run queue length, NUMA faults)
2. Reads GPU metrics (clocks, temperature, L2 hit rate if available)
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
thermal_clock_drop_pct = 85.0        # Enter when clock < 85% of max
thermal_clock_recovery_pct = 95.0    # Exit when clock > 95% of max
```

Note: `enter_dwell_cycles` is used for both entry and exit dwell timers in the
current implementation.

## Components

### Config (`config.rs`)

Deserializes `config.toml` into `Config`, `PollingConfig`, `FilterConfig`, and
`Thresholds` structs using serde. The `load()` function reads the TOML file and
returns the parsed config.

### GPU Tier Detection (`gpu/mod.rs`)

On startup, the daemon queries NVML for the GPU architecture via
`nvmlDeviceGetArchitecture()` and classifies it:

- Hopper/Blackwell/Rubin -> `DataCenter` (Tier 1)
- Ampere/Ada -> `ModernConsumer` (Tier 2)
- Everything else -> `Legacy` (Tier 3)

If the architecture query fails (returns UNKNOWN), it defaults to `Legacy`.

### NVML Monitor (`gpu/nvml_monitor.rs`)

Reads real GPU metrics via raw FFI to `libnvidia-ml.so`:
- Current SM clock and max SM clock
- Current memory clock and max memory clock
- GPU temperature
- Memory bus width
- Computed max memory bandwidth: `(bus_width / 8) * mem_clock_hz / 1e9` GB/s
- Throttle detection: SM clock < 85% of max

The `NvmlGuard` struct provides RAII initialization/shutdown of the NVML library.

### CUPTI Monitor (`gpu/cupti_monitor.rs`)

Currently a stub that returns zero values for L2 hit rate, DRAM read bandwidth,
and DRAM utilization. The stub is used on Tier 3 GPUs where CUPTI is disabled.
Full CUPTI PM Sampling integration is planned for a future phase.

### CPU Monitor (`ebpf/cpu_monitor.rs`)

The CPU monitor uses a dual-backend approach:

**eBPF backend** (requires root or `CAP_BPF`):
- Loads the eBPF ELF from embedded bytes via aya
- Attaches `handle_cache_ref` and `handle_cache_miss` to LLC hardware counters
  on all CPUs via `perf_event_open()`
- Attaches `handle_sched_switch` to the `sched:sched_switch` tracepoint
- Reads the `cpu_counters` per-CPU array map and sums across CPUs
- Computes LLC miss rate as `(delta_misses / delta_refs) * 100`

**Sysfs fallback** (no root required):
- Reads `cache-references` and `cache-misses` from
  `/sys/bus/event_source/devices/cpu/events/`
- Same delta-based miss rate calculation
- Slightly higher overhead due to file I/O

Both backends also read:
- **Run queue length**: `procs_running` from `/proc/stat`
- **NUMA faults**: `numa_fault` from `/proc/vmstat`

### Filter Pipeline (`filter.rs`)

Each metric gets its own `FilterPipeline` instance containing:
- `EmaFilter`: exponential moving average with configurable alpha
- `Hysteresis`: dual-threshold state tracker (enter/exit)
- `DwellTimer`: requires N consecutive confirmed cycles

### State Machine (`state_machine.rs`)

Evaluates all four filter pipelines and selects the highest-priority active state.
On Legacy GPUs, L2 and VRAM checks are skipped entirely.

The `GpuMetrics` struct expects `dram_max_bw_gbps` from NVML for VRAM utilization
calculation. The `CpuMetrics` struct expects `llc_miss_rate_pct` as a percentage.

### Shared Memory Writer (`shm.rs`)

Opens (or creates) the SHM file, truncates to 1 byte, and writes the state byte
on each poll cycle. Uses `seek(0) + write_all` + `sync_all` to ensure durability.

## Building

```bash
cd daemon
cargo build --release
```

The `build.rs` script links against `libnvidia-ml.so` and `libcupti.so`. Both
libraries must be present at build time even if CUPTI is not used at runtime.

**Note**: The eBPF program (`ebpf/cpu_cache_monitor.o`) must be compiled with
clang before building the daemon, as it is embedded via `include_bytes!`:

```bash
cd ebpf/ && make
```

## Running

```bash
# Without root (eBPF attaches automatically if possible, falls back to sysfs)
RUST_LOG=info ./target/release/ebpf-telem-daemon

# With root (eBPF perf events attached for lowest-overhead monitoring)
sudo RUST_LOG=info ./target/release/ebpf-telem-daemon

# With custom config
RUST_LOG=info ./target/release/ebpf-telem-daemon --config /path/to/config.toml

# Target specific GPU
RUST_LOG=info ./target/release/ebpf-telem-daemon --gpu-index 1
```

The daemon logs to stderr via `env_logger`. Set `RUST_LOG=info` for informational
output or `RUST_LOG=debug` for verbose logging. When eBPF cannot attach (no root),
a WARN-level message is logged and the daemon continues with sysfs counters.

## Tests

```bash
cd daemon
cargo test
```

Ten unit tests cover the filter pipeline, state machine, and config parsing.
Tests use helper functions `default_filter_config()` and `default_thresholds()`
to provide standard test configurations.

## Limitations

- Single GPU only (hardcoded to `gpu_index` at startup)
- CUPTI monitor is a stub (no real L2/DRAM metrics yet)
- eBPF requires root or `CAP_BPF` for perf event attachment; sysfs fallback available
- The main loop uses a single polling interval for all sources (not per-source)
- No graceful shutdown handling (runs until killed)
