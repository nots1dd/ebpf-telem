// SPDX-License-Identifier: GPL-2.0
// cpu_cache_monitor.c - eBPF program for monitoring CPU LLC cache misses
// Attaches to perf_event hardware counters for PERF_COUNT_HW_CACHE_MISSES
// and tracepoint for sched_switch

#include <linux/bpf.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

struct cpu_counters {
    __u64 cache_refs;
    __u64 cache_misses;
    __u64 sched_switches;
};

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct cpu_counters);
} cpu_counters SEC(".maps");

#define KEY_CPU_STATS 0

SEC("perf_event")
int handle_cache_ref(struct bpf_perf_event_data *ctx)
{
    __u32 key = KEY_CPU_STATS;
    struct cpu_counters *c = bpf_map_lookup_elem(&cpu_counters, &key);
    if (c) {
        __sync_fetch_and_add(&c->cache_refs, 1);
    }
    return 0;
}

SEC("perf_event")
int handle_cache_miss(struct bpf_perf_event_data *ctx)
{
    __u32 key = KEY_CPU_STATS;
    struct cpu_counters *c = bpf_map_lookup_elem(&cpu_counters, &key);
    if (c) {
        __sync_fetch_and_add(&c->cache_misses, 1);
    }
    return 0;
}

SEC("tp/sched/sched_switch")
int handle_sched_switch(struct trace_event_raw_sched_switch *ctx)
{
    __u32 key = KEY_CPU_STATS;
    struct cpu_counters *c = bpf_map_lookup_elem(&cpu_counters, &key);
    if (c) {
        __sync_fetch_and_add(&c->sched_switches, 1);
    }
    return 0;
}

char LICENSE[] SEC("license") = "GPL";
