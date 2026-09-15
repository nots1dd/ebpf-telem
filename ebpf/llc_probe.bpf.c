// SPDX-License-Identifier: GPL-2.0
//
// llc_probe.bpf.c - minimal CO-RE eBPF probe for the telemetry daemon.
//
// Attaches to the sched/sched_switch tracepoint and counts context switches
// into a per-CPU array. The daemon reads and aggregates the counters every
// --cpu-interval-ms to derive ctx_switches_per_s. Runqueue length is read
// from /proc/stat in user space, so this program stays tiny on purpose.
//
// Build (see ebpf/Makefile):
//   bpftool btf dump file /sys/kernel/btf/vmlinux format c > vmlinux.h
//   clang -target bpf -O2 -g -c llc_probe.bpf.c -o llc_probe.bpf.o
//   bpftool gen skeleton llc_probe.bpf.o > llc_probe.skel.h

#include "vmlinux.h"

#include <bpf/bpf_helpers.h>

struct
{
  __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
  __uint(max_entries, 1);
  __type(key, __u32);
  __type(value, __u64);
} ctx_switch_count SEC(".maps");

SEC("tracepoint/sched/sched_switch")
int handle_sched_switch(struct trace_event_raw_sched_switch* ctx)
{
  __u32  key = 0;
  __u64* val;

  (void)ctx;
  val = bpf_map_lookup_elem(&ctx_switch_count, &key);
  if (val)
    (*val)++;
  return 0;
}

char LICENSE[] SEC("license") = "GPL";
