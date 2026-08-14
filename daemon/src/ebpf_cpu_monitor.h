#ifndef EBPF_TELEM_EBPF_CPU_MONITOR_H
#define EBPF_TELEM_EBPF_CPU_MONITOR_H

#include <stdint.h>

#include "perf_counter.h"
#include "state_machine.h"

struct cpu_counters
{
  uint64_t cache_refs;
  uint64_t cache_misses;
};

enum cpu_backend
{
  CPU_BACKEND_EBPF,
  CPU_BACKEND_PERF_COUNTERS,
  CPU_BACKEND_NULL,
};

typedef struct
{
  enum cpu_backend backend;

  struct bpf_object*  obj;
  struct bpf_map*     counters_map;
  int*                perf_event_fds;
  int                 n_perf_event_fds;
  void**              perf_links;
  int                 nr_cpus;
  struct cpu_counters prev;

  perf_counter refs;
  perf_counter misses;

  double    prev_numa_faults;
  long long prev_numa_time_ns;
} cpu_monitor;

int  cpu_monitor_init(cpu_monitor* cm);
void cpu_monitor_destroy(cpu_monitor* cm);
int  cpu_monitor_poll(cpu_monitor* cm, cpu_metrics* out);

#endif
