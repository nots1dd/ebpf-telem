#include "perf_llc.h"

#include "config.h"

#include <errno.h>
#include <linux/perf_event.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

static int perf_event_open(struct perf_event_attr* attr, pid_t pid, int cpu, int group_fd,
                           unsigned long flags)
{
  return (int)syscall(__NR_perf_event_open, attr, pid, cpu, group_fd, flags);
}

static int open_counter(__u64 config, int cpu)
{
  struct perf_event_attr attr;

  memset(&attr, 0, sizeof(attr));
  attr.size     = sizeof(attr);
  attr.type     = PERF_TYPE_HARDWARE;
  attr.config   = config;
  attr.disabled = 0;
  return perf_event_open(&attr, -1, cpu, -1, 0);
}

int perf_llc_init(perf_llc_t* pl)
{
  int i;

  memset(pl, 0, sizeof(*pl));
  pl->ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
  if (pl->ncpu <= 0)
    return -1;
  pl->fd_miss = calloc((size_t)pl->ncpu, sizeof(int));
  pl->fd_ref  = calloc((size_t)pl->ncpu, sizeof(int));
  if (!pl->fd_miss || !pl->fd_ref)
    return -1;

  for (i = 0; i < pl->ncpu; i++)
  {
    pl->fd_miss[i] = open_counter(PERF_COUNT_HW_CACHE_MISSES, i);
    pl->fd_ref[i]  = open_counter(PERF_COUNT_HW_CACHE_REFERENCES, i);
    if (pl->fd_miss[i] < 0 || pl->fd_ref[i] < 0)
    {
      fprintf(stderr,
              "perf: perf_event_open failed (%s); need CAP_PERFMON. "
              "degraded: llc_miss_pct unavailable\n",
              strerror(errno));
      perf_llc_destroy(pl);
      return -1;
    }
  }
  pl->available = 1;
  perf_llc_sample(pl); /* prime the delta baseline */
  VLOG("perf: LLC counters open on %d cpus\n", pl->ncpu);
  return 0;
}

double perf_llc_sample(perf_llc_t* pl)
{
  unsigned long long miss = 0, ref = 0, v;
  double             pct;
  int                i;

  if (!pl->available)
    return -1.0;
  for (i = 0; i < pl->ncpu; i++)
  {
    if (read(pl->fd_miss[i], &v, sizeof(v)) == (ssize_t)sizeof(v))
      miss += v;
    if (read(pl->fd_ref[i], &v, sizeof(v)) == (ssize_t)sizeof(v))
      ref += v;
  }
  if (ref <= pl->prev_ref)
    pct = 0.0;
  else
    pct = 100.0 * (double)(miss - pl->prev_miss) / (double)(ref - pl->prev_ref);
  pl->prev_miss = miss;
  pl->prev_ref  = ref;
  return pct;
}

void perf_llc_destroy(perf_llc_t* pl)
{
  int i;

  if (pl->fd_miss)
  {
    for (i = 0; i < pl->ncpu; i++)
      if (pl->fd_miss[i] > 0)
        close(pl->fd_miss[i]);
    free(pl->fd_miss);
  }
  if (pl->fd_ref)
  {
    for (i = 0; i < pl->ncpu; i++)
      if (pl->fd_ref[i] > 0)
        close(pl->fd_ref[i]);
    free(pl->fd_ref);
  }
  pl->fd_miss   = NULL;
  pl->fd_ref    = NULL;
  pl->available = 0;
}
