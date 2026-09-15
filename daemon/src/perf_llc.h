#ifndef PERF_LLC_H
#define PERF_LLC_H

/*
 * LLC miss percentage via perf_event_open: PERF_COUNT_HW_CACHE_MISSES and
 * PERF_COUNT_HW_CACHE_REFERENCES, one cpu-wide counter pair per online CPU
 * (pid=-1, cpu=N). cpu-wide counting needs CAP_PERFMON
 * (kernel.perf_event_paranoid=2 here); on EPERM/EACCES the sampler
 * degrades: one stderr log, available=0, llc_miss_pct reported as null,
 * daemon keeps running.
 */
typedef struct
{
  int                available;
  int                ncpu;
  int*               fd_miss;
  int*               fd_ref;
  unsigned long long prev_miss;
  unsigned long long prev_ref;
} perf_llc_t;

/* Returns 0 if counters are live, -1 when degraded. */
int perf_llc_init(perf_llc_t* pl);
/* LLC misses/references * 100 over the delta since the previous call;
 * -1 when unavailable or when there were no references. */
double perf_llc_sample(perf_llc_t* pl);
void   perf_llc_destroy(perf_llc_t* pl);

#endif /* PERF_LLC_H */
