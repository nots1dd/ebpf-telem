#ifndef NVML_GPU_H
#define NVML_GPU_H

#include "pidfile.h"

/*
 * NVML GPU sampler (no CUPTI anywhere). One sample per NVML poll cycle.
 *
 * other_proc_mem_mb: VRAM (MiB) held by GPU processes (compute + graphics)
 * whose PID is NOT in the exclusion set loaded from --exclude-pid-file
 * (docs/INTERFACES.md section 3a: own-pool VRAM accounting). With an empty
 * set it counts every process, preserving pre-3a behavior. mem_used_mb
 * (total) is reported alongside so both views are available.
 */
typedef struct
{
  int available; /* 0 in the NO_NVML build / init failure:
                    every metric is null/unavailable */
  unsigned           temp_c;
  unsigned           sm_clock_mhz;
  unsigned           sm_clock_max_mhz;
  unsigned           mem_clock_mhz;
  unsigned           util_gpu_pct;
  unsigned           util_mem_pct;
  unsigned long long mem_used_mb;
  unsigned long long mem_free_mb;
  unsigned long long other_proc_mem_mb;
  int                other_proc_count; /* foreign GPU processes (deduped) */
  unsigned long long throttle_reasons; /* nvmlClocksEventReasons bitmask */
  int                thermal_active;   /* any SW/HW thermal slowdown bit */
  int                power_avail;      /* 0 on GTX 1650 (N/A) -> null */
  double             power_w;
} gpu_sample_t;

/* Returns 0 on success, -1 on init failure. In the NO_NVML build init is a
 * no-op success and every sample reports available=0. */
int nvml_gpu_init(void);
/* 1 when a real GPU is being sampled (NVML build + init succeeded),
 * 0 in the NO_NVML build or after init failure. */
int nvml_gpu_available(void);
/* exclude may be NULL (empty set: count every GPU process). */
int  nvml_gpu_sample(gpu_sample_t* s, const pidset_t* exclude);
void nvml_gpu_shutdown(void);

#endif /* NVML_GPU_H */
