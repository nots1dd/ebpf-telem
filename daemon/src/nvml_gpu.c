#include "nvml_gpu.h"

#include <stdio.h>
#include <string.h>

#ifdef NO_NVML

/*
 * No-NVML stub (CPU-inference-only hosts): init succeeds, every sample
 * reports all metrics unavailable (available=0), states 2/3/4 never fire.
 */
int nvml_gpu_init(void) { return 0; }

int nvml_gpu_available(void) { return 0; }

int nvml_gpu_sample(gpu_sample_t* s, const pidset_t* exclude)
{
  (void)exclude;
  memset(s, 0, sizeof(*s)); /* available=0, everything null/zero */
  return 0;
}

void nvml_gpu_shutdown(void) {}

#else /* NO_NVML */

#include <nvml.h>

/* SW/HW thermal slowdown bits of the clocks-event-reasons bitmask. The
 * names exist in the NVML 13 header; define fallbacks for older headers. */
#ifndef nvmlClocksEventReasonSwThermalSlowdown
#define nvmlClocksEventReasonSwThermalSlowdown 0x0000000000000020ULL
#endif
#ifndef nvmlClocksThrottleReasonHwThermalSlowdown
#define nvmlClocksThrottleReasonHwThermalSlowdown 0x0000000000000040ULL
#endif
#define THERMAL_MASK                                            \
  ((unsigned long long)nvmlClocksEventReasonSwThermalSlowdown | \
   (unsigned long long)nvmlClocksThrottleReasonHwThermalSlowdown)

#define MB (1024ULL * 1024ULL)

static nvmlDevice_t g_dev;
static int          g_nvml_ok;

int nvml_gpu_init(void)
{
  nvmlReturn_t r = nvmlInit_v2();

  g_nvml_ok = 0;
  if (r != NVML_SUCCESS)
  {
    fprintf(stderr, "nvml: init failed: %s\n", nvmlErrorString(r));
    return -1;
  }
  r = nvmlDeviceGetHandleByIndex_v2(0, &g_dev);
  if (r != NVML_SUCCESS)
  {
    fprintf(stderr, "nvml: device 0: %s\n", nvmlErrorString(r));
    nvmlShutdown();
    return -1;
  }
  g_nvml_ok = 1;
  return 0;
}

int nvml_gpu_available(void) { return g_nvml_ok; }

/* Sum VRAM of all compute + graphics processes into *out_mb, skipping
 * PIDs in the exclusion set (own pool members, INTERFACES.md §3a). A C+G
 * process appears in both NVML lists; dedupe by PID so it counts once.
 * *out_count gets the number of distinct non-excluded GPU processes
 * (process-list presence, independent of how much VRAM they hold). */
static void sum_process_mem(unsigned long long* out_mb, int* out_count, const pidset_t* exclude)
{
  nvmlProcessInfo_t infos[64];
  unsigned int      pids_seen[128];
  size_t            n_seen = 0;
  unsigned int      count, i, pass;
  nvmlReturn_t      r;

  *out_mb    = 0;
  *out_count = 0;
  for (pass = 0; pass < 2; pass++)
  {
    count = 64;
    r     = pass == 0 ? nvmlDeviceGetComputeRunningProcesses(g_dev, &count, infos)
                      : nvmlDeviceGetGraphicsRunningProcesses(g_dev, &count, infos);
    if (r != NVML_SUCCESS)
      continue;
    for (i = 0; i < count; i++)
    {
      size_t j;
      int    dup = 0;

      for (j = 0; j < n_seen; j++)
        if (pids_seen[j] == infos[i].pid)
        {
          dup = 1;
          break;
        }
      if (!dup && n_seen < sizeof(pids_seen) / sizeof(pids_seen[0]))
        pids_seen[n_seen++] = infos[i].pid;
      if (!dup && !pidset_contains(exclude, (pid_t)infos[i].pid))
      {
        *out_mb += infos[i].usedGpuMemory / MB;
        (*out_count)++;
      }
    }
  }
}

int nvml_gpu_sample(gpu_sample_t* s, const pidset_t* exclude)
{
  nvmlMemory_t       mem;
  nvmlUtilization_t  util;
  unsigned long long reasons = 0;
  unsigned int       val;
  nvmlReturn_t       r;

  memset(s, 0, sizeof(*s));
  s->available = g_nvml_ok;
  if (!g_nvml_ok)
    return 0;

  /* NVML 13 deprecated nvmlDeviceGetTemperature in favor of the
   * versioned-struct variant; use whichever the header provides. */
#if defined(NVML_API_VERSION) && NVML_API_VERSION >= 13
  {
    nvmlTemperature_t temp;

    memset(&temp, 0, sizeof(temp));
    temp.version    = nvmlTemperature_v1;
    temp.sensorType = NVML_TEMPERATURE_GPU;
    r               = nvmlDeviceGetTemperatureV(g_dev, &temp);
    if (r == NVML_SUCCESS && temp.temperature >= 0)
      s->temp_c = (unsigned)temp.temperature;
  }
#else
  r = nvmlDeviceGetTemperature(g_dev, NVML_TEMPERATURE_GPU, &val);
  if (r == NVML_SUCCESS)
    s->temp_c = val;
#endif
  r = nvmlDeviceGetClockInfo(g_dev, NVML_CLOCK_SM, &val);
  if (r == NVML_SUCCESS)
    s->sm_clock_mhz = val;
  r = nvmlDeviceGetMaxClockInfo(g_dev, NVML_CLOCK_SM, &val);
  if (r == NVML_SUCCESS)
    s->sm_clock_max_mhz = val;
  r = nvmlDeviceGetClockInfo(g_dev, NVML_CLOCK_MEM, &val);
  if (r == NVML_SUCCESS)
    s->mem_clock_mhz = val;
  r = nvmlDeviceGetUtilizationRates(g_dev, &util);
  if (r == NVML_SUCCESS)
  {
    s->util_gpu_pct = util.gpu;
    s->util_mem_pct = util.memory;
  }
  r = nvmlDeviceGetMemoryInfo(g_dev, &mem);
  if (r == NVML_SUCCESS)
  {
    s->mem_used_mb = mem.used / MB;
    s->mem_free_mb = mem.free / MB;
  }
  sum_process_mem(&s->other_proc_mem_mb, &s->other_proc_count, exclude);

  /* CUDA 13 renamed the throttle-reasons API; use whichever the header
   * at build time provides. */
#if defined(NVML_API_VERSION) && NVML_API_VERSION >= 13
  r = nvmlDeviceGetCurrentClocksEventReasons(g_dev, &reasons);
#else
  r = nvmlDeviceGetCurrentClocksThrottleReasons(g_dev, &reasons);
#endif
  if (r == NVML_SUCCESS)
  {
    s->throttle_reasons = reasons;
    s->thermal_active   = (reasons & THERMAL_MASK) != 0;
  }

  r = nvmlDeviceGetPowerUsage(g_dev, &val);
  if (r == NVML_SUCCESS)
  {
    s->power_avail = 1;
    s->power_w     = (double)val / 1000.0; /* mW -> W */
  }
  else
  {
    s->power_avail = 0; /* GTX 1650: NVML_ERROR_NOT_SUPPORTED */
  }
  return 0;
}

void nvml_gpu_shutdown(void)
{
  if (g_nvml_ok)
    nvmlShutdown();
}

#endif /* NO_NVML */
