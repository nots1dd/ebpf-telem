# eBPF Availability

Status: **resolved.** The daemon's eBPF path needs only `cap_bpf` + `cap_perfmon`
and does **not** touch tracefs (`/sys/kernel/tracing`) at all.

## Why there is no tracepoint/kprobe program anymore

An earlier design attached a scheduler probe (`tp/sched/sched_switch`, later a
`kprobe` on `__schedule`) to count context switches as a run-queue proxy. That
probe was the only thing that required tracefs, and it failed on this machine
even with `cap_perfmon,cap_bpf`:

- **tracepoint attach → `-EACCES`**: libbpf reads
  `/sys/kernel/tracing/events/sched/sched_switch/id` via plain `open(2)`. The
  file is mode `0440` owned `root:root`:

  ```
  -r--r----- 1 root root 0  ... /sys/kernel/tracing/events/sched/sched_switch/id
  ```

  `cap_perfmon`/`cap_bpf` cover the perf and BPF syscalls but **do not bypass
  DAC** for a plain file open; only `CAP_DAC_OVERRIDE`/`CAP_DAC_READ_SEARCH`
  (or root) would.
- **kprobe attach → `-EINVAL`**: the legacy kprobe perf-event path needs the
  kprobe registered via tracefs `kprobe_events` (`-rw-r----- root:root`), which
  a non-root process with file caps also cannot write.

The scheduler probe was therefore **removed**. Its only purpose was a run-queue
proxy, and the daemon already reads `procs_running` directly from `/proc/stat`
in all backends (see `ebpf_cpu_monitor.c`, `read_common_metrics`). That value is
a more accurate run-queue signal than a `__schedule` counter and requires no
privileges.

## Current state

- C daemon loads the embedded eBPF ELF via `bpf_object__open_mem` (libbpf).
- Two `SEC("perf_event")` programs — `handle_cache_ref` and `handle_cache_miss`
  — attach to already-open perf event fds (`PERF_COUNT_HW_CACHE_REFERENCES` /
  `PERF_COUNT_HW_CACHE_MISSES`) on every CPU. Attaching to an open perf event
  fd needs `cap_perfmon`; loading the BPF object needs `cap_bpf`.
- File caps required:

  ```bash
  sudo setcap cap_perfmon,cap_bpf=ep daemon/ebpf-telem-daemon
  ```

  Re-apply after `make`, which produces a new binary and drops file caps.
- If eBPF cannot load (no caps), the daemon falls back to raw
  `perf_event_open(2)` counters; if those also fail, LLC metrics are zero and
  the daemon keeps running (state byte stays `OPTIMISTIC`).
