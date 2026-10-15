#include "simulate.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* SW/HW thermal slowdown bits (same mask as nvml_gpu.c). */
#define SIM_THERMAL_MASK 0x60ULL

struct sim_s
{
  FILE* f;
  /* previous-value state for unspecified keys */
  double             runq;
  double             busy_pct;
  int                llc_seen;
  double             llc_miss_pct;
  double             temp_c;
  double             sm_clock_mhz;
  double             util_gpu_pct;
  double             mem_used_mb;
  double             other_proc_mem_mb;
  int                other_proc_count;
  double             runq_lat_ms;
  int                runq_lat_seen;
  double             watched_runq_lat_ms;
  int                watched_runq_lat_seen;
  double             watched_cpu_pct;
  int                watched_cpu_seen;
  double             watched_llc_miss_pct;
  int                watched_llc_seen;
  int                foreign_hog_count; /* always available, default 0 */
  unsigned long long throttle_reasons;
  int                lineno;
};

sim_t* sim_open(const char* path)
{
  sim_t* s = calloc(1, sizeof(*s));

  if (!s)
    return NULL;
  s->f = fopen(path, "r");
  if (!s->f)
  {
    free(s);
    return NULL;
  }
  return s;
}

static void apply_kv(sim_t* s, const char* key, const char* val)
{
  if (strcmp(key, "runq") == 0)
    s->runq = strtod(val, NULL);
  else if (strcmp(key, "busy_pct") == 0)
    s->busy_pct = strtod(val, NULL);
  else if (strcmp(key, "llc_miss_pct") == 0)
  {
    s->llc_miss_pct = strtod(val, NULL);
    s->llc_seen     = 1;
  }
  else if (strcmp(key, "temp_c") == 0)
    s->temp_c = strtod(val, NULL);
  else if (strcmp(key, "sm_clock_mhz") == 0)
    s->sm_clock_mhz = strtod(val, NULL);
  else if (strcmp(key, "util_gpu_pct") == 0)
    s->util_gpu_pct = strtod(val, NULL);
  else if (strcmp(key, "mem_used_mb") == 0)
    s->mem_used_mb = strtod(val, NULL);
  else if (strcmp(key, "other_proc_mem_mb") == 0)
    s->other_proc_mem_mb = strtod(val, NULL);
  else if (strcmp(key, "other_proc_count") == 0)
    s->other_proc_count = (int)strtol(val, NULL, 10);
  else if (strcmp(key, "throttle_reasons") == 0)
    s->throttle_reasons = strtoull(val, NULL, 0); /* handles 0x.. */
  else if (strcmp(key, "runq_lat_ms") == 0)
  {
    s->runq_lat_ms   = strtod(val, NULL);
    s->runq_lat_seen = 1;
  }
  else if (strcmp(key, "watched_runq_lat_ms") == 0)
  {
    s->watched_runq_lat_ms   = strtod(val, NULL);
    s->watched_runq_lat_seen = 1;
  }
  else if (strcmp(key, "watched_cpu_pct") == 0)
  {
    s->watched_cpu_pct  = strtod(val, NULL);
    s->watched_cpu_seen = 1;
  }
  else if (strcmp(key, "watched_llc_miss_pct") == 0)
  {
    s->watched_llc_miss_pct = strtod(val, NULL);
    s->watched_llc_seen     = 1;
  }
  else if (strcmp(key, "foreign_hog_count") == 0)
    s->foreign_hog_count = (int)strtol(val, NULL, 10);
}

int sim_next(sim_t* s, cpu_metrics_t* cpu, gpu_sample_t* gpu, int* sleep_ms)
{
  char line[1024];

  while (fgets(line, sizeof(line), s->f))
  {
    char *hash, *tok, *saveptr = NULL;
    int   saw_key = 0;

    s->lineno++;
    *sleep_ms = 0;
    hash      = strchr(line, '#');
    if (hash)
      *hash = '\0';
    for (tok = strtok_r(line, " \t\n", &saveptr); tok; tok = strtok_r(NULL, " \t\n", &saveptr))
    {
      char* eq = strchr(tok, '=');

      if (!eq)
      {
        fprintf(stderr, "simulate: line %d: bad token '%s'\n", s->lineno, tok);
        return -1;
      }
      *eq = '\0';
      if (strcmp(tok, "sleep_ms") == 0)
        *sleep_ms = (int)strtol(eq + 1, NULL, 10);
      else
        apply_kv(s, tok, eq + 1);
      saw_key = 1;
    }
    if (!saw_key)
      continue; /* blank/comment line */

    memset(cpu, 0, sizeof(*cpu));
    cpu->runq                   = (int)s->runq;
    cpu->busy_pct               = s->busy_pct;
    cpu->ctx_avail              = 0; /* eBPF not touched in simulate mode */
    cpu->per_cpu_busy_pct       = NULL;
    cpu->ncpu                   = 0;
    cpu->llc_avail              = s->llc_seen;
    cpu->llc_miss_pct           = s->llc_miss_pct;
    cpu->runq_lat_avail         = s->runq_lat_seen;
    cpu->runq_lat_ms            = s->runq_lat_ms;
    cpu->watched_runq_lat_avail = s->watched_runq_lat_seen;
    cpu->watched_runq_lat_ms    = s->watched_runq_lat_ms;
    cpu->watched_cpu_avail      = s->watched_cpu_seen;
    cpu->watched_cpu_pct        = s->watched_cpu_pct;
    cpu->watched_llc_avail      = s->watched_llc_seen;
    cpu->watched_llc_miss_pct   = s->watched_llc_miss_pct;
    cpu->foreign_hog_count      = s->foreign_hog_count;

    memset(gpu, 0, sizeof(*gpu));
    gpu->available         = 1; /* simulated GPU metrics are real decisions input */
    gpu->temp_c            = (unsigned)s->temp_c;
    gpu->sm_clock_mhz      = (unsigned)s->sm_clock_mhz;
    gpu->sm_clock_max_mhz  = SIM_SM_CLOCK_MAX_MHZ;
    gpu->util_gpu_pct      = (unsigned)s->util_gpu_pct;
    gpu->mem_used_mb       = (unsigned long long)s->mem_used_mb;
    gpu->mem_free_mb       = s->mem_used_mb < (double)SIM_MEM_TOTAL_MB
                               ? SIM_MEM_TOTAL_MB - (unsigned long long)s->mem_used_mb
                               : 0;
    gpu->other_proc_mem_mb = (unsigned long long)s->other_proc_mem_mb;
    gpu->other_proc_count  = s->other_proc_count;
    gpu->throttle_reasons  = s->throttle_reasons;
    gpu->thermal_active    = (s->throttle_reasons & SIM_THERMAL_MASK) != 0;
    gpu->power_avail       = 0;
    return 1;
  }
  return 0;
}

void sim_close(sim_t* s)
{
  if (!s)
    return;
  if (s->f)
    fclose(s->f);
  free(s);
}
