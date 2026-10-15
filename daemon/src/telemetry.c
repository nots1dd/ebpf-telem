#include "telemetry.h"

#include <string.h>

int telemetry_open(telemetry_t* t, const char* path, int echo_stdout)
{
  t->f           = fopen(path, "a");
  t->echo_stdout = echo_stdout;
  if (!t->f)
    return -1;
  return 0;
}

/* Hand-rolled JSON printer (no deps), exact schema of INTERFACES.md §3. */
static int print_row(char* buf, size_t cap, const telemetry_row_t* r)
{
  int n = 0, i;

  n += snprintf(buf + n, cap - (size_t)n,
                "{\"ts_ms\":%lld,\"state\":%d,\"cpu\":{\"runq\":%d,"
                "\"busy_pct\":%.1f,\"ctx_switches_per_s\":",
                r->ts_ms, r->state, r->cpu.runq, r->cpu.busy_pct);
  if (r->cpu.ctx_avail)
    n += snprintf(buf + n, cap - (size_t)n, "%ld", r->cpu.ctx_per_s);
  else
    n += snprintf(buf + n, cap - (size_t)n, "null");
  n += snprintf(buf + n, cap - (size_t)n, ",\"per_cpu_busy_pct\":[");
  for (i = 0; i < r->cpu.ncpu; i++)
    n += snprintf(buf + n, cap - (size_t)n, "%s%.1f", i ? "," : "", r->cpu.per_cpu_busy_pct[i]);
  n += snprintf(buf + n, cap - (size_t)n, "],\"llc_miss_pct\":");
  if (r->cpu.llc_avail)
    n += snprintf(buf + n, cap - (size_t)n, "%.1f", r->cpu.llc_miss_pct);
  else
    n += snprintf(buf + n, cap - (size_t)n, "null");
  n += snprintf(buf + n, cap - (size_t)n, ",\"runq_lat_ms\":");
  if (r->cpu.runq_lat_avail)
    n += snprintf(buf + n, cap - (size_t)n, "%.3f", r->cpu.runq_lat_ms);
  else
    n += snprintf(buf + n, cap - (size_t)n, "null");
  n += snprintf(buf + n, cap - (size_t)n, ",\"watched_runq_lat_ms\":");
  if (r->cpu.watched_runq_lat_avail)
    n += snprintf(buf + n, cap - (size_t)n, "%.3f", r->cpu.watched_runq_lat_ms);
  else
    n += snprintf(buf + n, cap - (size_t)n, "null");
  n += snprintf(buf + n, cap - (size_t)n, ",\"watched_cpu_pct\":");
  if (r->cpu.watched_cpu_avail)
    n += snprintf(buf + n, cap - (size_t)n, "%.1f", r->cpu.watched_cpu_pct);
  else
    n += snprintf(buf + n, cap - (size_t)n, "null");
  n += snprintf(buf + n, cap - (size_t)n, ",\"watched_llc_miss_pct\":");
  if (r->cpu.watched_llc_avail)
    n += snprintf(buf + n, cap - (size_t)n, "%.1f", r->cpu.watched_llc_miss_pct);
  else
    n += snprintf(buf + n, cap - (size_t)n, "null");
  n += snprintf(buf + n, cap - (size_t)n, ",\"foreign_hog_count\":%d", r->cpu.foreign_hog_count);

  if (!r->gpu.available)
  {
    /* NO_NVML build / init failure: schema intact, all values null. */
    n += snprintf(buf + n, cap - (size_t)n,
                  "},\"gpu\":{\"temp_c\":null,\"sm_clock_mhz\":null,"
                  "\"sm_clock_max_mhz\":null,\"mem_clock_mhz\":null,"
                  "\"util_gpu_pct\":null,\"util_mem_pct\":null,"
                  "\"mem_used_mb\":null,\"mem_free_mb\":null,"
                  "\"other_proc_mem_mb\":null,\"other_proc_count\":0,"
                  "\"throttle_reasons\":null,"
                  "\"thermal_active\":false,\"power_w\":null}");
  }
  else
  {
    n += snprintf(buf + n, cap - (size_t)n,
                  "},\"gpu\":{\"temp_c\":%u,\"sm_clock_mhz\":%u,"
                  "\"sm_clock_max_mhz\":%u,\"mem_clock_mhz\":%u,"
                  "\"util_gpu_pct\":%u,\"util_mem_pct\":%u,"
                  "\"mem_used_mb\":%llu,\"mem_free_mb\":%llu,"
                  "\"other_proc_mem_mb\":%llu,\"other_proc_count\":%d,"
                  "\"throttle_reasons\":\"0x%llx\","
                  "\"thermal_active\":%s,\"power_w\":",
                  r->gpu.temp_c, r->gpu.sm_clock_mhz, r->gpu.sm_clock_max_mhz, r->gpu.mem_clock_mhz,
                  r->gpu.util_gpu_pct, r->gpu.util_mem_pct, r->gpu.mem_used_mb, r->gpu.mem_free_mb,
                  r->gpu.other_proc_mem_mb, r->gpu.other_proc_count, r->gpu.throttle_reasons,
                  r->gpu.thermal_active ? "true" : "false");
    if (r->gpu.power_avail)
      n += snprintf(buf + n, cap - (size_t)n, "%.1f", r->gpu.power_w);
    else
      n += snprintf(buf + n, cap - (size_t)n, "null");
    n += snprintf(buf + n, cap - (size_t)n, "}");
  }

  n += snprintf(buf + n, cap - (size_t)n,
                ",\"filtered\":{\"runq_ema\":%.1f,\"llc_miss_ema\":", r->runq_ema);
  if (r->cpu.llc_avail)
    n += snprintf(buf + n, cap - (size_t)n, "%.1f", r->llc_miss_ema);
  else
    n += snprintf(buf + n, cap - (size_t)n, "null");
  n += snprintf(buf + n, cap - (size_t)n,
                ",\"util_gpu_ema\":%.1f,\"mem_free_ema_mb\":%.1f,"
                "\"temp_ema\":%.1f}}",
                r->util_gpu_ema, r->mem_free_ema_mb, r->temp_ema);
  return n;
}

void telemetry_write(telemetry_t* t, const telemetry_row_t* row)
{
  static char buf[8192];

  print_row(buf, sizeof(buf), row);
  if (t->f)
  {
    fprintf(t->f, "%s\n", buf);
    fflush(t->f);
  }
  if (t->echo_stdout)
    printf("%s\n", buf);
}

void telemetry_close(telemetry_t* t)
{
  if (t->f)
  {
    fclose(t->f);
    t->f = NULL;
  }
}
