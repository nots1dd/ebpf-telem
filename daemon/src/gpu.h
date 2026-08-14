#ifndef EBPF_TELEM_GPU_H
#define EBPF_TELEM_GPU_H

#include "state_machine.h"

typedef struct
{
  void*        device;
  unsigned int device_index;
  unsigned int max_sm_clock_mhz;
  unsigned int max_mem_clock_mhz;
  double       max_mem_bw_gbps;
  gpu_tier     tier;
} gpu_monitor;

int  gpu_detect_tier(unsigned int device_index, gpu_tier* out);
int  gpu_monitor_init(gpu_monitor* gm, unsigned int device_index, gpu_tier tier);
void gpu_monitor_destroy(gpu_monitor* gm);
int  gpu_monitor_poll(gpu_monitor* gm, gpu_metrics* out);

#endif
