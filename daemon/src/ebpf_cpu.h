#ifndef EBPF_CPU_H
#define EBPF_CPU_H

#include "pidfile.h"

/*
 * libbpf wrapper around the llc_probe skeleton: loads and attaches the
 * sched_switch/sched_wakeup tracepoint programs and exposes, per CPU
 * interval:
 *   - ctx_switches_per_s (telemetry only)
 *   - system runqueue latency (all tasks): avg + max ms over the interval
 *   - watched runqueue latency: same, restricted to the watched pid set
 *     (the daemon's own pool members, synced from the exclude-pid file)
 *
 * Loading needs CAP_BPF (kernel.unprivileged_bpf_disabled=2 here). On any
 * load/attach failure the sampler degrades: one stderr log, available=0,
 * metrics reported as null in telemetry, daemon keeps running.
 */

typedef struct
{
  int                available; /* 0 -> null in telemetry */
  double             avg_ms;
  double             max_ms;
  unsigned long long samples; /* switch events with a wakeup timestamp */
} runq_lat_t;

typedef struct ebpf_cpu_s ebpf_cpu_t;

/* Returns a heap handle, never NULL. Call ebpf_cpu_available() after. */
ebpf_cpu_t* ebpf_cpu_init(void);
int         ebpf_cpu_available(const ebpf_cpu_t* e);
/* Context switches per second since the previous call; -1 if unavailable. */
double ebpf_cpu_ctx_rate(ebpf_cpu_t* e);
/* Runqueue latency since the previous call. sys->available /
 * watched->available are 0 when unavailable (no BPF, or empty watched set
 * respectively); watched->avg is 0 when watched pids had no wakeups. */
int ebpf_cpu_runq_lat(ebpf_cpu_t* e, runq_lat_t* sys, runq_lat_t* watched);
/* Sync the BPF watched-pid map from the exclude-pid set. Cheap no-op when
 * the set is unchanged since the last call. Returns 0 on success, -1 when
 * BPF is unavailable. */
int  ebpf_cpu_set_watched(ebpf_cpu_t* e, const pidset_t* ps);
void ebpf_cpu_destroy(ebpf_cpu_t* e);

#endif /* EBPF_CPU_H */
