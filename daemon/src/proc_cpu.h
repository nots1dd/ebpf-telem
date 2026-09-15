#ifndef PROC_CPU_H
#define PROC_CPU_H

/*
 * /proc/stat sampler: procs_running (runqueue length), system-wide busy
 * percent and per-logical-CPU busy percent from jiffy deltas. CPU count is
 * detected dynamically from the cpuN lines.
 */
typedef struct
{
  int     ncpu;
  int     runq;
  double  busy_pct;
  double* per_cpu_busy_pct; /* ncpu entries */

  unsigned long long  prev_total;
  unsigned long long  prev_busy;
  unsigned long long* prev_cpu_total;
  unsigned long long* prev_cpu_busy;
  int                 primed;
} proc_cpu_t;

/* Detects CPU count, allocates arrays, takes the priming snapshot.
 * Returns 0 on success, -1 on error. */
int proc_cpu_init(proc_cpu_t* p);
/* Reads /proc/stat, updates runq/busy_pct/per_cpu_busy_pct from deltas
 * against the previous sample. First sample after init reports 0%. */
int  proc_cpu_sample(proc_cpu_t* p);
void proc_cpu_destroy(proc_cpu_t* p);

#endif /* PROC_CPU_H */
