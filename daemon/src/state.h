#ifndef STATE_H
#define STATE_H

#include "config.h"
#include "filter.h"

/* System states, docs/INTERFACES.md section 1. */
enum
{
  STATE_HEALTHY               = 0,
  STATE_CPU_CONTENTION        = 1,
  STATE_VRAM_PRESSURE         = 2,
  STATE_GPU_COMPUTE_CONTENDED = 3,
  STATE_THERMAL_THROTTLED     = 4,
  STATE_COUNT
};

const char* state_name(int state);

/*
 * One evaluation-cycle snapshot. Raw metric values; the state machine owns
 * the EMAs. llc_avail=0 means the LLC metric is unavailable (no
 * CAP_PERFMON): the LLC trigger path is then skipped entirely while the
 * runq/busy path still works.
 */
typedef struct
{
  double runq;
  double busy_pct;
  int    llc_avail;
  double llc_miss_pct;
  /* eBPF runqueue (scheduling) latency, ms. watched_* covers the daemon's
   * own pool pids; state 1 prefers it and falls back to the system-wide
   * value when no watched pids are registered. Both null when BPF is
   * unavailable. */
  int    runq_lat_avail;
  double runq_lat_ms;
  int    watched_runq_lat_avail;
  double watched_runq_lat_ms;
  /* watched pool-member CPU% (of one core) and per-pid LLC miss rate.
   * watched_cpu_avail=0 means no watched pids registered (empty set). */
  int    watched_cpu_avail;
  double watched_cpu_pct;
  int    watched_llc_avail;
  double watched_llc_miss_pct;
  /* foreign CPU hogs (non-pool processes > 50% of a core). Always
   * available; 0 is a valid value. Remediation-independent injury signal:
   * a contained hog stays hungry, so this clears only when it stops. */
  int    foreign_hog_count;
  double util_gpu_pct;
  int    other_proc_count; /* foreign GPU processes (INTERFACES.md §3a A2) */
  double mem_free_mb;
  double other_proc_mem_mb;
  double temp_c;
  double sm_clock_mhz;
  double sm_clock_max_mhz;
  int    throttle_thermal; /* NVML SW/HW thermal slowdown bits active */
} state_input_t;

typedef struct
{
  thresholds_t th;

  /* EMAs (filtered block of the telemetry schema). busy/other_proc EMAs
   * feed decisions but are not part of the printed schema. */
  ema_t runq_ema;
  ema_t busy_ema;
  ema_t llc_ema;
  ema_t runq_lat_ema;
  ema_t watch_cpu_ema;
  ema_t util_ema;
  ema_t mem_free_ema;
  ema_t other_mem_ema;
  ema_t temp_ema;

  /* Per-metric hysteresis blocks. */
  hyst_t h_runq;
  hyst_t h_busy;
  hyst_t h_llc;
  hyst_t h_runq_lat;
  gate_t g_watch_cpu; /* gate: watched pool busy, temporally qualified */
  hyst_t h_hog;       /* injury: foreign hog presence (raw count) */
  hyst_t h_vram_free; /* inverted: active when free VRAM is LOW */
  hyst_t h_vram_other;
  hyst_t h_gpu_util;
  hyst_t h_temp;

  /* Per-state dwell timers. */
  dwell_t d_cpu;
  dwell_t d_vram;
  dwell_t d_gpu;
  dwell_t d_thermal;

  int state;
} state_machine_t;

void state_init(state_machine_t* sm, const thresholds_t* t);
/* Feed one cycle; returns the new state (0-4). */
int state_update(state_machine_t* sm, const state_input_t* in);

#endif /* STATE_H */
