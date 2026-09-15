#include "ebpf_cpu.h"

#include "config.h"

#include <bpf/bpf.h>
#include <bpf/libbpf.h>

#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "llc_probe.skel.h"

/* Mirror of the BPF-side value layout in llc_probe.bpf.c (the skeleton
 * does not carry type definitions). Must stay in sync. */
struct runq_lat_stats
{
  unsigned long long total_ns;
  unsigned long long count;
  unsigned long long max_ns;
};

struct ebpf_cpu_s
{
  struct llc_probe_bpf* skel;
  int                   available;
  unsigned long long    prev_ctx_total;
  double                prev_ts; /* monotonic seconds */
  /* previous runq-latency accumulator sums (all cpus) */
  struct runq_lat_stats prev_sys;
  struct runq_lat_stats prev_watched;
  /* cached watched set for change detection */
  pidset_t watched_cache;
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
            "ebpf: BPF load failed (%d); need CAP_BPF. degraded: ctx and "
            "runq-latency metrics unavailable\n",
            err);
    llc_probe_bpf__destroy(e->skel);
    e->skel = NULL;
    return e;
  }
  err = llc_probe_bpf__attach(e->skel);
  if (err)
  {
    fprintf(stderr,
            "ebpf: tracepoint attach failed (%d); degraded: ctx and "
            "runq-latency metrics unavailable\n",
            err);
    llc_probe_bpf__destroy(e->skel);
    e->skel = NULL;
    return e;
  }
  e->available = 1;
  e->prev_ts   = now_sec();
  VLOG("ebpf: sched_switch + sched_wakeup probes attached\n");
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

  ts                = now_sec();
  dt                = ts - e->prev_ts;
  rate              = dt > 0.0 ? (double)(total - e->prev_ctx_total) / dt : 0.0;
  e->prev_ctx_total = total;
  e->prev_ts        = ts;
  return rate;
}

/* Sum one percpu runq_lat array across all CPUs into *out. */
static int read_lat_map(int fd, int ncpu, struct runq_lat_stats* out)
{
  struct runq_lat_stats* vals;
  int                    i;

  vals = calloc((size_t)ncpu, sizeof(*vals));
  if (!vals)
    return -1;
  __u32 key = 0;
  if (bpf_map_lookup_elem(fd, &key, vals) != 0)
  {
    free(vals);
    return -1;
  }
  memset(out, 0, sizeof(*out));
  for (i = 0; i < ncpu; i++)
  {
    out->total_ns += vals[i].total_ns;
    out->count += vals[i].count;
    if (vals[i].max_ns > out->max_ns)
      out->max_ns = vals[i].max_ns;
  }
  free(vals);
  return 0;
}

static void diff_lat(const struct runq_lat_stats* cur, struct runq_lat_stats* prev, runq_lat_t* out)
{
  unsigned long long dtotal = cur->total_ns - prev->total_ns;
  unsigned long long dcount = cur->count - prev->count;

  out->available = 1;
  out->samples   = dcount;
  out->avg_ms    = dcount > 0 ? (double)dtotal / (double)dcount / 1e6 : 0.0;
  out->max_ms    = (double)cur->max_ns / 1e6; /* since attach */
  *prev          = *cur;
}

int ebpf_cpu_runq_lat(ebpf_cpu_t* e, runq_lat_t* sys, runq_lat_t* watched)
{
  struct runq_lat_stats cur_sys, cur_watched;
  int                   ncpu;

  memset(sys, 0, sizeof(*sys));
  memset(watched, 0, sizeof(*watched));
  if (!e || !e->available)
    return -1;
  ncpu = libbpf_num_possible_cpus();
  if (ncpu <= 0)
    return -1;
  if (read_lat_map(bpf_map__fd(e->skel->maps.runq_lat), ncpu, &cur_sys) != 0 ||
      read_lat_map(bpf_map__fd(e->skel->maps.watched_runq_lat), ncpu, &cur_watched) != 0)
    return -1;
  diff_lat(&cur_sys, &e->prev_sys, sys);
  watched->available = 1;
  diff_lat(&cur_watched, &e->prev_watched, watched);
  return 0;
}

int ebpf_cpu_set_watched(ebpf_cpu_t* e, const pidset_t* ps)
{
  int    fd, changed = 0;
  size_t i;

  if (!e || !e->available || !ps)
    return -1;
  /* change detection against the cached set */
  if (ps->n == e->watched_cache.n)
  {
    for (i = 0; i < ps->n; i++)
      if (ps->pids[i] != e->watched_cache.pids[i])
      {
        changed = 1;
        break;
      }
  }
  else
  {
    changed = 1;
  }
  if (!changed)
    return 0;

  fd = bpf_map__fd(e->skel->maps.watched);
  /* clear: restart the key walk after each delete (map is tiny) */
  for (;;)
  {
    __u32 key;

    if (bpf_map_get_next_key(fd, NULL, &key) != 0)
      break;
    bpf_map_delete_elem(fd, &key);
  }
  for (i = 0; i < ps->n; i++)
  {
    __u32 pid = (__u32)ps->pids[i];
    __u8  one = 1;

    if (bpf_map_update_elem(fd, &pid, &one, BPF_ANY) != 0)
      return -1;
  }

  {
    pid_t* copy = NULL;

    if (ps->n > 0)
    {
      copy = malloc(ps->n * sizeof(pid_t));
      if (!copy)
        return -1;
      memcpy(copy, ps->pids, ps->n * sizeof(pid_t));
    }
    free(e->watched_cache.pids);
    e->watched_cache.pids = copy;
    e->watched_cache.n    = ps->n;
  }
  VLOG("ebpf: watched set updated (%zu pids)\n", ps->n);
  return 0;
}

void ebpf_cpu_destroy(ebpf_cpu_t* e)
{
  if (!e)
    return;
  if (e->skel)
    llc_probe_bpf__destroy(e->skel);
  free(e->watched_cache.pids);
  free(e);
}
