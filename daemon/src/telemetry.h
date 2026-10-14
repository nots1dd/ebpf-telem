#ifndef TELEMETRY_H
#define TELEMETRY_H

#include "nvml_gpu.h"

#include <stdio.h>

/* CPU-side metrics bundled for one telemetry row. */
typedef struct
{
  int           runq;
  double        busy_pct;
  int           ctx_avail; /* 0 -> ctx_switches_per_s null (no CAP_BPF) */
  long          ctx_per_s;
  const double* per_cpu_busy_pct; /* may be NULL with ncpu 0 (simulate) */
  int           ncpu;
  int           llc_avail; /* 0 -> llc_miss_pct null (no CAP_PERFMON) */
  double        llc_miss_pct;
  int           runq_lat_avail; /* 0 -> runq_lat_ms null (no CAP_BPF) */
  double        runq_lat_ms;
  int           watched_runq_lat_avail; /* 0 -> null (no BPF or no pool pids) */
  double        watched_runq_lat_ms;
  int           watched_cpu_avail; /* 0 -> null (no pool pids registered) */
  double        watched_cpu_pct;
  int           watched_llc_avail; /* 0 -> null (no pool pids / perf denied) */
  double        watched_llc_miss_pct;
  int           foreign_hog_count; /* always present; 0 is valid */
} cpu_metrics_t;

/* One JSONL row, schema of docs/INTERFACES.md section 3. */
typedef struct
{
  long long     ts_ms;
  int           state;
  cpu_metrics_t cpu;
  gpu_sample_t  gpu;
  /* filtered block (post-pipeline values used for decisions) */
  double runq_ema;
  double llc_miss_ema; /* printed only when cpu.llc_avail */
  double util_gpu_ema;
  double mem_free_ema_mb;
  double temp_ema;
} telemetry_row_t;

typedef struct
{
  FILE* f;
  int   echo_stdout; /* --once smoke mode: also print the row to stdout */
} telemetry_t;

/* Opens PATH in append mode. Returns 0 on success, -1 on error. */
int  telemetry_open(telemetry_t* t, const char* path, int echo_stdout);
void telemetry_write(telemetry_t* t, const telemetry_row_t* row);
void telemetry_close(telemetry_t* t);

#endif /* TELEMETRY_H */
