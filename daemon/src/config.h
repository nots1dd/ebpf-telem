#ifndef CONFIG_H
#define CONFIG_H

#include <stdio.h>

/* Set in config.c; --verbose in main.c flips it to 1. */
extern int g_verbose;
#define VLOG(...)                   \
  do                                \
  {                                 \
    if (g_verbose)                  \
      fprintf(stderr, __VA_ARGS__); \
  } while (0)

/*
 * Thresholds for the filter pipeline and state machine. Keys and defaults
 * are exactly docs/INTERFACES.md section 4; do not diverge.
 */
typedef struct
{
  /* CPU_CONTENTION (state 1) */
  int    cpu_runq_enter; /* runq_ema >= this (AND busy) to enter   */
  int    cpu_runq_exit;
  double cpu_busy_enter_pct;
  double cpu_busy_exit_pct;
  double llc_miss_enter_pct; /* alternative trigger when LLC available */
  double llc_miss_exit_pct;
  double cpu_runq_lat_enter_ms; /* alternative trigger: watched/system
                                   runqueue latency EMA (BPF) */
  double cpu_runq_lat_exit_ms;
  double cpu_watch_busy_enter_pct; /* gate: watched pool CPU% (of one core) */
  double cpu_watch_busy_exit_pct;
  int    cpu_watch_enter_dwell_cycles; /* gate enter dwell (NVML cycles):
                                          10 = 500 ms; GPU prompt bursts are
                                          shorter, CPU-inference decode is
                                          seconds-sustained */
  int cpu_require_server_busy;         /* 1 = state 1 needs gate AND injury;
                                          0 = legacy gateless behavior */
  /* VRAM_PRESSURE (state 2) */
  double vram_free_enter_mb; /* free VRAM below this -> enter (inverted) */
  double vram_free_exit_mb;
  double vram_other_enter_mb; /* other-process VRAM above this -> enter */
  double vram_other_exit_mb;
  /* GPU_COMPUTE_CONTENDED (state 3) */
  double gpu_util_enter_pct;
  double gpu_util_exit_pct;
  int    gpu_contend_requires_other; /* A2: 1 = also require a foreign GPU
                                        process, 0 = util alone */
  /* THERMAL_THROTTLED (state 4) */
  int    thermal_temp_enter_c;
  int    thermal_temp_exit_c;
  double thermal_clock_frac; /* sm_clock < frac*max while util > 50% */
  /* filter pipeline */
  double ema_alpha;
  int    enter_dwell_cycles;
  int    exit_dwell_cycles;
} thresholds_t;

void config_defaults(thresholds_t* t);
/* Returns 0 on success, -1 if the file cannot be read. */
int config_load(thresholds_t* t, const char* path);

#endif /* CONFIG_H */
