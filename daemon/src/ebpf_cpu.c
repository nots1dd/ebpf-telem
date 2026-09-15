#include "ebpf_cpu.h"

#include "config.h"

#include <bpf/bpf.h>
#include <bpf/libbpf.h>

#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "llc_probe.skel.h"

struct ebpf_cpu_s
{
  struct llc_probe_bpf* skel;
  int                   available;
  unsigned long long    prev_total;
  double                prev_ts; /* monotonic seconds */
};

static double now_sec(void)
{
  struct timespec ts;

  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static int libbpf_print(enum libbpf_print_level level, const char* fmt, va_list args)
{
  if (!g_verbose)
    return 0;
  (void)level;
  return vfprintf(stderr, fmt, args);
}

ebpf_cpu_t* ebpf_cpu_init(void)
{
  ebpf_cpu_t* e = calloc(1, sizeof(*e));
  int         err;

  if (!e)
    return NULL;
  libbpf_set_print(libbpf_print);
  e->skel = llc_probe_bpf__open();
  if (!e->skel)
  {
    fprintf(stderr, "ebpf: skeleton open failed; degraded (ctx metrics "
                    "unavailable)\n");
    return e;
  }
  err = llc_probe_bpf__load(e->skel);
  if (err)
  {
    fprintf(stderr,
            "ebpf: BPF load failed (%d); need CAP_BPF. degraded: ctx "
            "metrics unavailable\n",
            err);
    llc_probe_bpf__destroy(e->skel);
    e->skel = NULL;
    return e;
  }
  err = llc_probe_bpf__attach(e->skel);
  if (err)
  {
    fprintf(stderr,
            "ebpf: tracepoint attach failed (%d); degraded: ctx metrics "
            "unavailable\n",
            err);
    llc_probe_bpf__destroy(e->skel);
    e->skel = NULL;
    return e;
  }
  e->available  = 1;
  e->prev_total = 0;
  e->prev_ts    = now_sec();
  VLOG("ebpf: sched_switch probe attached\n");
  return e;
}

int ebpf_cpu_available(const ebpf_cpu_t* e) { return e && e->available; }

double ebpf_cpu_ctx_rate(ebpf_cpu_t* e)
{
  __u32               key = 0;
  int                 ncpu, fd, i;
  unsigned long long *vals, total = 0;
  double              ts, dt, rate;

  if (!e || !e->available)
    return -1.0;
  ncpu = libbpf_num_possible_cpus();
  if (ncpu <= 0)
    return -1.0;
  vals = calloc((size_t)ncpu, sizeof(*vals));
  if (!vals)
    return -1.0;
  fd = bpf_map__fd(e->skel->maps.ctx_switch_count);
  if (bpf_map_lookup_elem(fd, &key, vals) != 0)
  {
    free(vals);
    return -1.0;
  }
  for (i = 0; i < ncpu; i++)
    total += vals[i];
  free(vals);

  ts            = now_sec();
  dt            = ts - e->prev_ts;
  rate          = dt > 0.0 ? (double)(total - e->prev_total) / dt : 0.0;
  e->prev_total = total;
  e->prev_ts    = ts;
  return rate;
}

void ebpf_cpu_destroy(ebpf_cpu_t* e)
{
  if (!e)
    return;
  if (e->skel)
    llc_probe_bpf__destroy(e->skel);
  free(e);
}
