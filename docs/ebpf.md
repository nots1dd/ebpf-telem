# eBPF CPU Cache Monitor

## Overview

The eBPF component monitors CPU-level cache behavior to detect conditions where
LLC (Last Level Cache) thrashing is degrading inference performance. It runs as
kernel-space BPF programs attached to hardware performance counters.

The daemon uses [libbpf](https://github.com/libbpf/libbpf) to load and attach
eBPF programs at runtime. The eBPF ELF is embedded directly in the daemon
binary via `ld -r -b binary` (loaded with `bpf_object__open_mem`), so no
separate deployment step is needed.

## Programs

The eBPF source is in `ebpf/cpu_cache_monitor.c` and contains two programs:

### `handle_cache_ref` (perf_event)

Attached to the LLC cache reference hardware counter (`HwCacheEvent::Ll`,
`HwCacheOp::Read`, `HwCacheResult::Access`) on every CPU. Increments the
`cache_refs` field in the per-CPU `cpu_counters` map.

### `handle_cache_miss` (perf_event)

Attached to the LLC cache miss hardware counter (`HwCacheEvent::Ll`,
`HwCacheOp::Read`, `HwCacheResult::Miss`) on every CPU. Increments the
`cache_misses` field in the per-CPU `cpu_counters` map. References includes
misses, so the miss rate is `cache_misses / cache_refs`.

> Run-queue pressure is intentionally **not** measured in BPF: the daemon reads
> `procs_running` from `/proc/stat` directly (see `ebpf_cpu_monitor.c`), which
> avoids any kprobe/tracepoint attach and the tracefs permissions they require.

## BPF Maps

| Map Name       | Type             | Entries | Value Struct                |
|----------------|------------------|---------|-----------------------------|
| `cpu_counters` | `PERCPU_ARRAY`   | 1       | `{ cache_refs, cache_misses }` |

The map uses `PERCPU_ARRAY` for lockless per-CPU access, avoiding contention on
multi-core systems. The daemon reads the map and sums across all CPUs to get
aggregate counters.

### CpuCounters struct

```c
struct cpu_counters {
    __u64 cache_refs;
    __u64 cache_misses;
};
```

The daemon reads this map via libbpf and sums the per-CPU values.

## Attachment Flow

On startup, the daemon's `CpuMonitor` (`daemon/src/ebpf_cpu_monitor.c`):

1. Loads the eBPF ELF from embedded bytes via `bpf_object__open_mem`
2. Loads the object (`bpf_object__load`), which verifies/JIT-compiles the programs
3. Attaches `handle_cache_ref` to the LLC reference counter and `handle_cache_miss`
   to the LLC miss counter on each CPU via `perf_event_open()`
4. Reads the `cpu_counters` map with `bpf_map__lookup_elem`

### Fallback Mode

If eBPF loading fails (e.g., running without capabilities), the daemon falls
back to raw `perf_event_open(2)` counters for `cache-references` and
`cache-misses` (`daemon/src/perf_counter.c`):

- Same delta-based LLC miss rate calculation
- Requires only `cap_perfmon` (no BPF loading)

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

The eBPF ELF is embedded in the daemon binary as a binary blob via
`ld -r -b binary` and loaded with `bpf_object__open_mem`, so it must be
compiled before `make` in the daemon directory.

### Build Daemon

```bash
cd daemon/
make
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

With eBPF attached (with `cap_bpf`/`cap_perfmon`), the daemon reads BPF maps
directly for lowest overhead. Without capabilities, it falls back to raw perf
event counters.

## Capabilities

Attaching the two perf-event programs needs only two file capabilities on the
daemon binary — no root and no tracefs access:

```bash
sudo setcap cap_perfmon,cap_bpf=ep daemon/ebpf-telem-daemon
```

- `cap_bpf` — load the BPF object (`bpf_object__load`)
- `cap_perfmon` — `perf_event_open(2)` for cpu-wide LLC hardware counters

The BPF programs are `SEC("perf_event")` programs attached to already-open perf
event fds, so nothing in the attach path reads tracefs
(`/sys/kernel/tracing`). Re-apply the capability after rebuilding the daemon;
`make` produces a new binary and drops file capabilities.

## Overhead

eBPF-based monitoring has negligible overhead:
- **JIT-compiled**: BPF programs run as native kernel code
- **Per-CPU maps**: No cross-CPU synchronization
- **Event-driven**: Only fires on actual cache events
- **Measured overhead**: < 0.1% of CPU time

The perf-counter fallback has slightly higher overhead due to per-poll
`perf_event_open` reads.

## Dependencies

The daemon links against `libbpf` at runtime. `clang`/`llvm` are needed only to
compile the eBPF C program with the kernel headers.

## Future Work

- Add per-process LLC monitoring for isolating inference workload noise
- Support cgroup-level filtering for containerized deployments
- Pin eBPF programs to avoid reload on daemon restart
