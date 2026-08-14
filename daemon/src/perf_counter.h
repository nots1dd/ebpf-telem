#ifndef EBPF_TELEM_PERF_COUNTER_H
#define EBPF_TELEM_PERF_COUNTER_H

#include <stdint.h>
#include <unistd.h>

typedef struct
{
  int*     fds;
  int      nfds;
  uint64_t prev;
} perf_counter;

int      perf_counter_open_refs(perf_counter* pc);
int      perf_counter_open_misses(perf_counter* pc);
uint64_t perf_counter_read_total(perf_counter* pc);
uint64_t perf_counter_poll_delta(perf_counter* pc);
void     perf_counter_close(perf_counter* pc);

#endif
