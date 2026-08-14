#ifndef EBPF_TELEM_STATE_MACHINE_H
#define EBPF_TELEM_STATE_MACHINE_H

#include "config.h"
#include "filter.h"

typedef enum
{
  HW_STATE_OPTIMISTIC            = 0,
  HW_STATE_CPU_CACHE_STARVED     = 1,
  HW_STATE_GPU_L2_THRASHED       = 2,
  HW_STATE_VRAM_SATURATED        = 3,
  HW_STATE_GPU_THERMAL_THROTTLED = 4,
} hardware_state;

typedef enum
{
  GPU_TIER_DATA_CENTER,
  GPU_TIER_MODERN_CONSUMER,
  GPU_TIER_LEGACY,
} gpu_tier;

typedef struct
{
  double llc_miss_rate_pct;
  double run_queue_length;
  double numa_faults_per_sec;
} cpu_metrics;

typedef struct
{
  int          l2_hit_rate_available;
  double       l2_hit_rate_pct;
  int          dram_read_bw_available;
  double       dram_read_bw_gbps;
  double       dram_max_bw_gbps;
  unsigned int sm_clock_mhz;
  unsigned int max_sm_clock_mhz;
  unsigned int temp_c;
  int          is_throttled; /* 1 when the GPU is thermally throttled (NVML throttle reasons) */
} gpu_metrics;

typedef struct
{
  gpu_tier          tier;
  filter_pipeline   cpu_cache_filter;
  filter_pipeline   l2_filter;
  filter_pipeline   vram_filter;
  dwell_timer       thermal_dwell;
  hardware_state    current_state;
  thresholds_config thresholds;
} state_machine;

void           state_machine_init(state_machine* sm, gpu_tier tier, const filter_config* fcfg,
                                  const thresholds_config* tcfg);
hardware_state state_machine_evaluate(state_machine* sm, const cpu_metrics* cpu,
                                      const gpu_metrics* gpu);
hardware_state state_machine_current(const state_machine* sm);

#endif
