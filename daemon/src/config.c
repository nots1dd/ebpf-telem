#include "config.h"

#include <stdlib.h>
#include <string.h>

int g_verbose = 0;

void config_defaults(thresholds_t* t)
{
  /* Defaults identical to docs/INTERFACES.md section 4. */
  t->cpu_runq_enter               = 12;
  t->cpu_runq_exit                = 8;
  t->cpu_busy_enter_pct           = 90.0;
  t->cpu_busy_exit_pct            = 70.0;
  t->llc_miss_enter_pct           = 35.0;
  t->llc_miss_exit_pct            = 15.0;
  t->cpu_runq_lat_enter_ms        = 5.0; /* BPF runqueue-latency trigger */
  t->cpu_runq_lat_exit_ms         = 2.0;
  t->cpu_watch_busy_enter_pct     = 150.0; /* watched pool busy gate */
  t->cpu_watch_busy_exit_pct      = 75.0;
  t->cpu_watch_enter_dwell_cycles = 10; /* 10 x 50 ms = 500 ms sustained */
  t->cpu_require_server_busy      = 1;
  t->vram_free_enter_mb           = 900.0;
  t->vram_free_exit_mb            = 1500.0;
  t->vram_other_enter_mb          = 1024.0;
  t->vram_other_exit_mb           = 256.0;
  t->gpu_util_enter_pct           = 90.0;
  t->gpu_util_exit_pct            = 60.0;
  t->gpu_contend_requires_other   = 1; /* INTERFACES.md §3a amendment A2 */
  t->thermal_temp_enter_c         = 80;
  t->thermal_temp_exit_c          = 70;
  t->thermal_clock_frac           = 0.6;
  t->ema_alpha                    = 0.3;
  t->enter_dwell_cycles           = 3;
  t->exit_dwell_cycles            = 5;
}

static int set_key(thresholds_t* t, const char* key, const char* val)
{
  double d = strtod(val, NULL);
  long   l = strtol(val, NULL, 10);

  if (strcmp(key, "cpu_runq_enter") == 0)
    t->cpu_runq_enter = (int)l;
  else if (strcmp(key, "cpu_runq_exit") == 0)
    t->cpu_runq_exit = (int)l;
  else if (strcmp(key, "cpu_busy_enter_pct") == 0)
    t->cpu_busy_enter_pct = d;
  else if (strcmp(key, "cpu_busy_exit_pct") == 0)
    t->cpu_busy_exit_pct = d;
  else if (strcmp(key, "llc_miss_enter_pct") == 0)
    t->llc_miss_enter_pct = d;
  else if (strcmp(key, "llc_miss_exit_pct") == 0)
    t->llc_miss_exit_pct = d;
  else if (strcmp(key, "cpu_runq_lat_enter_ms") == 0)
    t->cpu_runq_lat_enter_ms = d;
  else if (strcmp(key, "cpu_runq_lat_exit_ms") == 0)
    t->cpu_runq_lat_exit_ms = d;
  else if (strcmp(key, "cpu_watch_busy_enter_pct") == 0)
    t->cpu_watch_busy_enter_pct = d;
  else if (strcmp(key, "cpu_watch_busy_exit_pct") == 0)
    t->cpu_watch_busy_exit_pct = d;
  else if (strcmp(key, "cpu_watch_enter_dwell_cycles") == 0)
    t->cpu_watch_enter_dwell_cycles = (int)l;
  else if (strcmp(key, "cpu_require_server_busy") == 0)
    t->cpu_require_server_busy = (int)l;
  else if (strcmp(key, "vram_free_enter_mb") == 0)
    t->vram_free_enter_mb = d;
  else if (strcmp(key, "vram_free_exit_mb") == 0)
    t->vram_free_exit_mb = d;
  else if (strcmp(key, "vram_other_enter_mb") == 0)
    t->vram_other_enter_mb = d;
  else if (strcmp(key, "vram_other_exit_mb") == 0)
    t->vram_other_exit_mb = d;
  else if (strcmp(key, "gpu_util_enter_pct") == 0)
    t->gpu_util_enter_pct = d;
  else if (strcmp(key, "gpu_util_exit_pct") == 0)
    t->gpu_util_exit_pct = d;
  else if (strcmp(key, "gpu_contend_requires_other") == 0)
    t->gpu_contend_requires_other = (int)l;
  else if (strcmp(key, "thermal_temp_enter_c") == 0)
    t->thermal_temp_enter_c = (int)l;
  else if (strcmp(key, "thermal_temp_exit_c") == 0)
    t->thermal_temp_exit_c = (int)l;
  else if (strcmp(key, "thermal_clock_frac") == 0)
    t->thermal_clock_frac = d;
  else if (strcmp(key, "ema_alpha") == 0)
    t->ema_alpha = d;
  else if (strcmp(key, "enter_dwell_cycles") == 0)
    t->enter_dwell_cycles = (int)l;
  else if (strcmp(key, "exit_dwell_cycles") == 0)
    t->exit_dwell_cycles = (int)l;
  else
    return -1;
  return 0;
}

int config_load(thresholds_t* t, const char* path)
{
  FILE* f = fopen(path, "r");
  char  line[256];
  int   lineno = 0;

  if (!f)
    return -1;
  while (fgets(line, sizeof(line), f))
  {
    char *p, *eq, *key, *val;

    lineno++;
    p = strchr(line, '#');
    if (p)
      *p = '\0';
    /* trim leading whitespace */
    key = line;
    while (*key == ' ' || *key == '\t')
      key++;
    if (*key == '\0' || *key == '\n')
      continue;
    eq = strchr(key, '=');
    if (!eq)
    {
      fprintf(stderr, "config: %s:%d: missing '='\n", path, lineno);
      continue;
    }
    *eq = '\0';
    val = eq + 1;
    /* trim trailing whitespace on key */
    for (p = eq - 1; p >= key && (*p == ' ' || *p == '\t'); p--)
      *p = '\0';
    /* trim whitespace around value */
    while (*val == ' ' || *val == '\t')
      val++;
    for (p = val + strlen(val) - 1;
         p >= val && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'); p--)
      *p = '\0';
    if (set_key(t, key, val) != 0)
      fprintf(stderr, "config: %s:%d: unknown key '%s' (ignored)\n", path, lineno, key);
  }
  fclose(f);
  return 0;
}
