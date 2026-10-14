#ifndef SIMULATE_H
#define SIMULATE_H

#include "nvml_gpu.h"
#include "telemetry.h"

/*
 * Simulate mode (docs/INTERFACES.md section 4): read synthetic metric
 * samples from a text file, one sample per line, "key=value" pairs
 * separated by spaces, "#" comments. Keys: runq busy_pct llc_miss_pct
 * temp_c sm_clock_mhz util_gpu_pct mem_used_mb other_proc_mem_mb
 * throttle_reasons sleep_ms, plus other_proc_count (amendment A2: number
 * of foreign GPU processes, drives the state-3 contention gate) and
 * runq_lat_ms / watched_runq_lat_ms (BPF runqueue-latency trigger) and
 * watched_cpu_pct / watched_llc_miss_pct (watched-pool CPU gate + per-pid
 * LLC). Each stays "unavailable" (null) until its key appears once.
 * foreign_hog_count is always available and defaults to 0.
 * Unspecified keys keep their previous value.
 * NVML/eBPF/perf are not touched in this mode; samples go through the same
 * filter + state-machine path as real metrics.
 *
 * Simulate-mode constants (documented simplifications):
 * - mem_free_mb is derived as SIM_MEM_TOTAL_MB - mem_used_mb
 *   (GTX 1650: 4096 MiB, matching the contract's telemetry example).
 * - sm_clock_max_mhz is SIM_SM_CLOCK_MAX_MHZ (GTX 1650 boost clock).
 * - llc_miss_pct stays "unavailable" (null) until the key appears once.
 * - ctx_switches_per_s is always null; per_cpu_busy_pct is an empty array.
 */
#define SIM_MEM_TOTAL_MB     4096ULL
#define SIM_SM_CLOCK_MAX_MHZ 1785U

typedef struct sim_s sim_t;

/* NULL on open/parse setup error. */
sim_t* sim_open(const char* path);
/* Reads the next sample line into cpu/gpu. Returns 1 on a sample, 0 on
 * EOF, -1 on a parse error (line skipped). *sleep_ms is the line's pacing
 * (0 if the key is absent). */
int  sim_next(sim_t* s, cpu_metrics_t* cpu, gpu_sample_t* gpu, int* sleep_ms);
void sim_close(sim_t* s);

#endif /* SIMULATE_H */
