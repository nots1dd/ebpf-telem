#include "proc_cpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int count_cpus(void)
{
  FILE* f = fopen("/proc/stat", "r");
  char  line[256];
  int   n = 0;

  if (!f)
    return -1;
  while (fgets(line, sizeof(line), f))
  {
    int idx;
    /* cpuN lines only; the aggregate "cpu " line must not match. */
    if (line[0] == 'c' && line[1] == 'p' && line[2] == 'u' && line[3] >= '0' && line[3] <= '9' &&
        sscanf(line, "cpu%d", &idx) == 1)
      n++;
    else if (strncmp(line, "cpu ", 4) != 0)
      break; /* past the cpu block */
  }
  fclose(f);
  return n;
}

static int read_stat(proc_cpu_t* p, unsigned long long* tot, unsigned long long* busy,
                     unsigned long long* cpu_tot, unsigned long long* cpu_busy, int* runq)
{
  FILE* f = fopen("/proc/stat", "r");
  char  line[512];
  int   seen_runq = 0;

  if (!f)
    return -1;
  while (fgets(line, sizeof(line), f))
  {
    if (strncmp(line, "cpu ", 4) == 0)
    {
      unsigned long long user, nice, sys, idle, iow, irq, sirq, steal;

      if (sscanf(line, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", &user, &nice, &sys, &idle,
                 &iow, &irq, &sirq, &steal) < 8)
      {
        fclose(f);
        return -1;
      }
      *busy = user + nice + sys + irq + sirq + steal;
      *tot  = *busy + idle + iow;
    }
    else if (line[0] == 'c' && line[1] == 'p' && line[2] == 'u')
    {
      int                idx;
      unsigned long long user, nice, sys, idle, iow, irq, sirq, steal;

      if (sscanf(line, "cpu%d %llu %llu %llu %llu %llu %llu %llu %llu", &idx, &user, &nice, &sys,
                 &idle, &iow, &irq, &sirq, &steal) != 9)
      {
        fclose(f);
        return -1;
      }
      if (idx >= 0 && idx < p->ncpu)
      {
        cpu_busy[idx] = user + nice + sys + irq + sirq + steal;
        cpu_tot[idx]  = cpu_busy[idx] + idle + iow;
      }
    }
    else if (strncmp(line, "procs_running", 13) == 0)
    {
      if (sscanf(line, "procs_running %d", runq) == 1)
        seen_runq = 1;
    }
  }
  fclose(f);
  return seen_runq ? 0 : -1;
}

int proc_cpu_init(proc_cpu_t* p)
{
  memset(p, 0, sizeof(*p));
  p->ncpu = count_cpus();
  if (p->ncpu <= 0)
    return -1;
  p->per_cpu_busy_pct = calloc((size_t)p->ncpu, sizeof(double));
  p->prev_cpu_total   = calloc((size_t)p->ncpu, sizeof(unsigned long long));
  p->prev_cpu_busy    = calloc((size_t)p->ncpu, sizeof(unsigned long long));
  if (!p->per_cpu_busy_pct || !p->prev_cpu_total || !p->prev_cpu_busy)
    return -1;
  /* Prime so the first real sample produces a meaningful delta. */
  if (read_stat(p, &p->prev_total, &p->prev_busy, p->prev_cpu_total, p->prev_cpu_busy, &p->runq) !=
      0)
    return -1;
  p->primed = 1;
  return 0;
}

int proc_cpu_sample(proc_cpu_t* p)
{
  unsigned long long  tot = 0, busy = 0;
  unsigned long long *cpu_tot, *cpu_busy;
  int                 runq = 0, i;

  if (!p->primed)
    return -1;
  cpu_tot  = calloc((size_t)p->ncpu, sizeof(unsigned long long));
  cpu_busy = calloc((size_t)p->ncpu, sizeof(unsigned long long));
  if (!cpu_tot || !cpu_busy)
  {
    free(cpu_tot);
    free(cpu_busy);
    return -1;
  }
  if (read_stat(p, &tot, &busy, cpu_tot, cpu_busy, &runq) != 0)
  {
    free(cpu_tot);
    free(cpu_busy);
    return -1;
  }

  p->runq = runq;
  if (tot > p->prev_total)
  {
    p->busy_pct = 100.0 * (double)(busy - p->prev_busy) / (double)(tot - p->prev_total);
  }
  else
  {
    p->busy_pct = 0.0;
  }
  for (i = 0; i < p->ncpu; i++)
  {
    if (cpu_tot[i] > p->prev_cpu_total[i])
      p->per_cpu_busy_pct[i] = 100.0 * (double)(cpu_busy[i] - p->prev_cpu_busy[i]) /
                               (double)(cpu_tot[i] - p->prev_cpu_total[i]);
    else
      p->per_cpu_busy_pct[i] = 0.0;
  }

  p->prev_total = tot;
  p->prev_busy  = busy;
  memcpy(p->prev_cpu_total, cpu_tot, (size_t)p->ncpu * sizeof(unsigned long long));
  memcpy(p->prev_cpu_busy, cpu_busy, (size_t)p->ncpu * sizeof(unsigned long long));
  free(cpu_tot);
  free(cpu_busy);
  return 0;
}

void proc_cpu_destroy(proc_cpu_t* p)
{
  free(p->per_cpu_busy_pct);
  free(p->prev_cpu_total);
  free(p->prev_cpu_busy);
  memset(p, 0, sizeof(*p));
}
