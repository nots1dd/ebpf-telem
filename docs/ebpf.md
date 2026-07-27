# eBPF CPU Cache Monitor

## Overview

The eBPF component monitors CPU-level cache behavior to detect conditions where
LLC (Last Level Cache) thrashing is degrading inference performance. It runs as
kernel-space BPF programs attached to hardware performance counters.

The daemon uses [aya](https://aya-rs.dev/) to load and attach eBPF programs at
runtime. The eBPF ELF is embedded directly in the daemon binary via
`include_bytes!`, so no separate deployment step is needed.

## Programs

The eBPF source is in `ebpf/cpu_cache_monitor.c` and contains three programs:

### `handle_cache_ref` (perf_event)

Attached to the LLC cache reference hardware counter (`HwCacheEvent::Ll`,
`HwCacheOp::Read`, `HwCacheResult::Access`) on every CPU. Increments the
`cache_refs` field in the per-CPU `cpu_counters` map.

### `handle_cache_miss` (perf_event)

Attached to the LLC cache miss hardware counter (`HwCacheEvent::Ll`,
`HwCacheOp::Read`, `HwCacheResult::Miss`) on every CPU. Increments the
`cache_misses` field in the per-CPU `cpu_counters` map.

### `handle_sched_switch` (tracepoint)

Attached to `sched:sched_switch`. Increments the `sched_switches` field in the
per-CPU `cpu_counters` map on every context switch, serving as a proxy for run
queue pressure.

## BPF Maps

| Map Name       | Type             | Entries | Value Struct                        |
|----------------|------------------|---------|-------------------------------------|
| `cpu_counters` | `PERCPU_ARRAY`   | 1       | `{ cache_refs, cache_misses, sched_switches }` |

The map uses `PERCPU_ARRAY` for lockless per-CPU access, avoiding contention on
multi-core systems. The daemon reads the map and sums across all CPUs to get
aggregate counters.

### CpuCounters struct

```c
struct cpu_counters {
    __u64 cache_refs;
    __u64 cache_misses;
    __u64 sched_switches;
};
```

The Rust side mirrors this with a `#[repr(C)]` struct that implements `aya::Pod`.

## Attachment Flow

On startup, the daemon's `CpuMonitor`:

1. Loads the eBPF ELF from embedded bytes via `aya::Ebpf::load()`
2. Iterates programs by name, downcasts to `PerfEvent` or `TracePoint`
3. Calls `load()` on each program to JIT-compile it
4. For `handle_cache_ref` and `handle_cache_miss`: calls `attach()` with
   `PerfEventScope::AllProcessesOneCpu { cpu }` for each CPU core
5. For `handle_sched_switch`: calls `attach("sched", "sched_switch")`
6. Creates a `PerCpuArray<CpuCounters>` from the `cpu_counters` map

### Fallback Mode

If eBPF loading fails (e.g., running without root on a system with
`unprivileged_bpf_disabled=2`), the daemon falls back to reading perf counters
from sysfs:

- `/sys/bus/event_source/devices/cpu/events/cache-references`
- `/sys/bus/event_source/devices/cpu/events/cache-misses`

This provides the same LLC miss rate data with slightly higher overhead. The
fallback is automatic and logged at WARN level.

## Building

### Prerequisites

```bash
sudo apt install clang llvm libelf-dev libbpf-dev
```

### Compile eBPF Program

```bash
cd ebpf/
make                    # Compiles to cpu_cache_monitor.o
```

The eBPF ELF is embedded in the daemon binary via `include_bytes!`, so it must
be compiled before `cargo build` in the daemon directory.

### Build Daemon

```bash
cd daemon/
cargo build --release
```

## Data Flow

```
 Hardware PMU              Linux Kernel              User-space Daemon
 +-----------+             +-----------+             +----------------+
 | LLC Miss  |--perf_event->| BPF JIT  |--map read-->| CpuMonitor     |
 | Counter   |             | counter++ |             | .poll()        |
 +-----------+             +-----------+             | - read map     |
                                                     | - sum per-CPU  |
                                                     | - delta misses |
                                                     | - delta refs   |
                                                     | = miss rate %  |
                                                     +----------------+
```

With eBPF attached (root), the daemon reads BPF maps directly for lowest
overhead. Without root, it falls back to reading sysfs perf event values.

## Overhead

eBPF-based monitoring has negligible overhead:
- **JIT-compiled**: BPF programs run as native kernel code
- **Per-CPU maps**: No cross-CPU synchronization
- **Event-driven**: Only fires on actual cache events
- **Measured overhead**: < 0.1% of CPU time

The sysfs fallback has slightly higher overhead due to file I/O on each poll
cycle.

## Dependencies

The daemon uses the `aya` crate (v0.14) for eBPF loading and map access. This
is a pure-Rust eBPF framework that does not require `libbpf` at runtime --
only for compiling the eBPF C program with clang.

## Future Work

- Add per-process LLC monitoring for isolating inference workload noise
- Support cgroup-level filtering for containerized deployments
- Pin eBPF programs to avoid reload on daemon restart
