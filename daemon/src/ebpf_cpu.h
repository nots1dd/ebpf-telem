#ifndef EBPF_CPU_H
#define EBPF_CPU_H

/*
 * libbpf wrapper around the llc_probe skeleton: loads and attaches the
 * sched_switch tracepoint program and derives an aggregate
 * ctx_switches_per_s from the per-CPU counters.
 *
 * Loading needs CAP_BPF (kernel.unprivileged_bpf_disabled=2 here). On any
 * load/attach failure the sampler degrades: one stderr log, available=0,
 * ctx_switches_per_s reported as null in telemetry, daemon keeps running.
 */
typedef struct ebpf_cpu_s ebpf_cpu_t;

/* Returns a heap handle, never NULL. Call ebpf_cpu_available() after. */
ebpf_cpu_t* ebpf_cpu_init(void);
int         ebpf_cpu_available(const ebpf_cpu_t* e);
/* Context switches per second since the previous call; -1 if unavailable. */
double ebpf_cpu_ctx_rate(ebpf_cpu_t* e);
void   ebpf_cpu_destroy(ebpf_cpu_t* e);

#endif /* EBPF_CPU_H */
