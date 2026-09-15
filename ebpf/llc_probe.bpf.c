// SPDX-License-Identifier: GPL-2.0
//
// llc_probe.bpf.c - CO-RE eBPF probe for the telemetry daemon.
//
// Two responsibilities:
//
// 1. Context-switch counting: sched/sched_switch increments a per-CPU
//    counter; the daemon diffs it into ctx_switches_per_s (telemetry only).
//
// 2. Runqueue (scheduling) latency: sched/sched_wakeup(+_new) records a
//    per-pid wakeup timestamp; sched/sched_switch looks up the NEXT task's
//    pid, computes now - wakeup_ts, and accumulates {total_ns, count,
//    max_ns} into per-CPU arrays - one for all tasks (runq_lat) and one for
//    "watched" pids only (watched_runq_lat, the daemon's own pool members).
//    The daemon diffs the counters each CPU cycle into avg/max latency ms.
//    This is the decision-grade CPU_CONTENTION signal: how long tasks wait
//    between wakeup and getting a CPU.
//
// Build (see ebpf/Makefile):
//   bpftool btf dump file /sys/kernel/btf/vmlinux format c > vmlinux.h
//   clang -target bpf -O2 -g -c llc_probe.bpf.c -o llc_probe.bpf.o
//   bpftool gen skeleton llc_probe.bpf.o > llc_probe.skel.h

#include "vmlinux.h"

#include <bpf/bpf_helpers.h>

struct runq_lat_stats
{
  __u64 total_ns;
  __u64 count;
  __u64 max_ns;
};

/* Context switches per CPU (existing, untouched semantics). */
struct
{
  __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
  __uint(max_entries, 1);
  __type(key, __u32);
  __type(value, __u64);
} ctx_switch_count SEC(".maps");

/* Runqueue latency accumulators, one entry per CPU. */
struct
{
  __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
  __uint(max_entries, 1);
  __type(key, __u32);
  __type(value, struct runq_lat_stats);
} runq_lat SEC(".maps");

struct
{
  __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
  __uint(max_entries, 1);
  __type(key, __u32);
  __type(value, struct runq_lat_stats);
} watched_runq_lat SEC(".maps");

/* pid -> wakeup timestamp (ns). LRU so a wakeup storm cannot fill it. */
struct
{
  __uint(type, BPF_MAP_TYPE_LRU_HASH);
  __uint(max_entries, 8192);
  __type(key, __u32);
  __type(value, __u64);
} wakeup_ts SEC(".maps");

/* pids to attribute separately (daemon pool members; populated from the
 * exclude-pid file, refreshed when the file changes). */
struct
{
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 64);
  __type(key, __u32);
  __type(value, __u8);
} watched SEC(".maps");

static __always_inline void record_wakeup(__u32 pid)
{
  __u64 ts = bpf_ktime_get_ns();

  bpf_map_update_elem(&wakeup_ts, &pid, &ts, BPF_ANY);
}

SEC("tracepoint/sched/sched_wakeup")
int handle_sched_wakeup(struct trace_event_raw_sched_wakeup_template* ctx)
{
  record_wakeup((__u32)ctx->pid);
  return 0;
}

SEC("tracepoint/sched/sched_wakeup_new")
int handle_sched_wakeup_new(struct trace_event_raw_sched_wakeup_template* ctx)
{
  record_wakeup((__u32)ctx->pid);
  return 0;
}

static __always_inline void acc_lat(struct runq_lat_stats* s, __u64 delta)
{
  s->total_ns += delta;
  s->count++;
  if (delta > s->max_ns)
    s->max_ns = delta;
}

SEC("tracepoint/sched/sched_switch")
int handle_sched_switch(struct trace_event_raw_sched_switch* ctx)
{
  __u32  key = 0;
  __u64* val;

  val = bpf_map_lookup_elem(&ctx_switch_count, &key);
  if (val)
    (*val)++;

  {
    __u32  next = (__u32)ctx->next_pid;
    __u64* ts   = bpf_map_lookup_elem(&wakeup_ts, &next);

    if (ts)
    {
      __u64                  now   = bpf_ktime_get_ns();
      __u64                  delta = now > *ts ? now - *ts : 0;
      struct runq_lat_stats* s;

      bpf_map_delete_elem(&wakeup_ts, &next);

      s = bpf_map_lookup_elem(&runq_lat, &key);
      if (s)
        acc_lat(s, delta);
      if (bpf_map_lookup_elem(&watched, &next))
      {
        s = bpf_map_lookup_elem(&watched_runq_lat, &key);
        if (s)
          acc_lat(s, delta);
      }
    }
  }
  return 0;
}

char LICENSE[] SEC("license") = "GPL";
