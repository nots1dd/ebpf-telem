#include "watch.h"

#include "config.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/perf_event.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void)
{
  struct timespec ts;

  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static int perf_event_open(struct perf_event_attr* attr, pid_t pid, int cpu, int group_fd,
                           unsigned long flags)
{
  return (int)syscall(__NR_perf_event_open, attr, pid, cpu, group_fd, flags);
}

static int open_pid_counter(__u64 config, pid_t pid)
{
  struct perf_event_attr attr;

  memset(&attr, 0, sizeof(attr));
  attr.size           = sizeof(attr);
  attr.type           = PERF_TYPE_HARDWARE;
  attr.config         = config;
  attr.disabled       = 0;
  attr.exclude_kernel = 1;
  attr.exclude_hv     = 1;
  return perf_event_open(&attr, pid, -1, -1, 0);
}

/* utime+stime (jiffies) from /proc/<pid>/stat; -1 if unreadable. */
static long long read_pid_ticks(pid_t pid)
{
  char      path[64], buf[1024], *rp, *saveptr = NULL, *tok;
  FILE*     f;
  int       field = 3; /* first token after ')' is state = field 3 */
  long long utime = -1, stime = -1;

  snprintf(path, sizeof(path), "/proc/%d/stat", (int)pid);
  f = fopen(path, "r");
  if (!f)
    return -1;
  if (!fgets(buf, sizeof(buf), f))
  {
    fclose(f);
    return -1;
  }
  fclose(f);
  rp = strrchr(buf, ')'); /* comm may contain spaces/parens */
  if (!rp)
    return -1;
  for (tok = strtok_r(rp + 1, " ", &saveptr); tok; tok = strtok_r(NULL, " ", &saveptr))
  {
    if (field == 14)
      utime = strtoll(tok, NULL, 10);
    else if (field == 15)
    {
      stime = strtoll(tok, NULL, 10);
      break;
    }
    field++;
  }
  if (utime < 0 || stime < 0)
    return -1;
  return utime + stime;
}

void watch_init(watch_t* w)
{
  memset(w, 0, sizeof(*w));
  w->hz = sysconf(_SC_CLK_TCK);
  if (w->hz <= 0)
    w->hz = 100;
  w->prev_ts     = now_sec();
  w->hog_prev_ts = w->prev_ts;
  w->self        = getpid();
}

static void entry_close(watch_entry_t* e)
{
  if (e->fd_miss >= 0)
    close(e->fd_miss);
  if (e->fd_ref >= 0)
    close(e->fd_ref);
  e->fd_miss = e->fd_ref = -1;
}

static void entry_open(watch_t* w, watch_entry_t* e, pid_t pid)
{
  unsigned long long v;

  e->pid     = pid;
  e->fd_miss = e->fd_ref = -1;
  e->prev_ticks          = 0;
  e->primed              = 0; /* first successful read only sets the baseline;
                                 a dead pid whose number is later reused must
                                 not count the new process's lifetime ticks */
  e->prev_miss = e->prev_ref = 0;
  {
    long long t = read_pid_ticks(pid);

    if (t >= 0)
    {
      e->prev_ticks = (unsigned long long)t;
      e->primed     = 1;
    }
  }
  if (w->perf_disabled)
    return;
  e->fd_miss = open_pid_counter(PERF_COUNT_HW_CACHE_MISSES, pid);
  e->fd_ref  = open_pid_counter(PERF_COUNT_HW_CACHE_REFERENCES, pid);
  if (e->fd_miss < 0 || e->fd_ref < 0)
  {
    entry_close(e);
    if (errno == EACCES || errno == EPERM)
    {
      fprintf(stderr,
              "watch: per-pid perf_event_open denied (%s); degraded: "
              "watched_llc_miss_pct unavailable\n",
              strerror(errno));
      w->perf_disabled = 1; /* same-uid per-pid perf should not EPERM;
                               if it does, do not retry every cycle */
    }
    return;
  }
  /* prime perf baselines */
  if (read(e->fd_miss, &v, sizeof(v)) == (ssize_t)sizeof(v))
    e->prev_miss = v;
  if (read(e->fd_ref, &v, sizeof(v)) == (ssize_t)sizeof(v))
    e->prev_ref = v;
}

void watch_update_set(watch_t* w, const pidset_t* ps)
{
  watch_entry_t* ne;
  size_t         i, j;
  int            changed;

  if (!ps)
    return;
  /* change detection: same length + same pids in order */
  changed = ps->n != w->n;
  if (!changed)
  {
    for (i = 0; i < ps->n; i++)
      if (ps->pids[i] != w->entries[i].pid)
      {
        changed = 1;
        break;
      }
  }
  if (!changed)
    return;

  ne = calloc(ps->n > 0 ? ps->n : 1, sizeof(*ne));
  if (!ne)
    return;
  /* keep existing entries (and their baselines/fds) for surviving pids */
  for (i = 0; i < ps->n; i++)
  {
    int found = 0;

    for (j = 0; j < w->n; j++)
      if (w->entries[j].pid == ps->pids[i])
      {
        ne[i]                 = w->entries[j];
        w->entries[j].fd_miss = w->entries[j].fd_ref = -1; /* moved */
        found                                        = 1;
        break;
      }
    if (!found)
      entry_open(w, &ne[i], ps->pids[i]);
  }
  for (j = 0; j < w->n; j++)
    entry_close(&w->entries[j]); /* departed or already-moved (-1) */
  free(w->entries);
  w->entries = ne;
  w->n       = ps->n;
  w->prev_ts = now_sec();
  VLOG("watch: tracking %zu pids\n", w->n);
}

void watch_win_add(watch_t* w, double start, double end, unsigned long long ticks)
{
  w->win[w->win_head].start = start;
  w->win[w->win_head].end   = end;
  w->win[w->win_head].ticks = ticks;
  w->win_head               = (w->win_head + 1) % WATCH_WIN_CAP;
  if (w->win_count < WATCH_WIN_CAP)
    w->win_count++;
}

double watch_win_pct(const watch_t* w, double now)
{
  double             cutoff       = now - (double)WATCH_WIN_MS / 1000.0;
  double             oldest_start = now, span;
  unsigned long long ticks        = 0;
  int                i;

  if (w->hz <= 0)
    return 0.0;
  for (i = 0; i < w->win_count; i++)
  {
    int idx = (w->win_head - 1 - i + WATCH_WIN_CAP) % WATCH_WIN_CAP; /* newest first */

    if (w->win[idx].end < cutoff)
      break;
    ticks += w->win[idx].ticks;
    oldest_start = w->win[idx].start;
  }
  /* exact covered interval: each entry carries its own start, so warm-up
   * and gaps do not inflate the percentage. Clamp to one tick minimum. */
  span = now - oldest_start;
  if (span < 1.0 / (double)w->hz)
    span = 1.0 / (double)w->hz;
  return 100.0 * ((double)ticks / (double)w->hz) / span;
}

/* --- foreign hog scanner ---------------------------------------------- */

static hog_entry_t* hog_lookup(watch_t* w, pid_t pid)
{
  size_t i;

  for (i = 0; i < w->n_hogs; i++)
    if (w->hogs[i].pid == pid)
      return &w->hogs[i];
  if (w->n_hogs == w->cap_hogs)
  {
    size_t       ncap = w->cap_hogs ? w->cap_hogs * 2 : HOG_TABLE_INI_CAP;
    hog_entry_t* nh   = realloc(w->hogs, ncap * sizeof(*nh));

    if (!nh)
      return NULL;
    memset(nh + w->cap_hogs, 0, (ncap - w->cap_hogs) * sizeof(*nh));
    w->hogs     = nh;
    w->cap_hogs = ncap;
  }
  w->hogs[w->n_hogs].pid        = pid;
  w->hogs[w->n_hogs].prev_ticks = 0;
  w->hogs[w->n_hogs].seen       = 0;
  return &w->hogs[w->n_hogs++];
}

/* 1 if the pid has an empty cmdline (kernel thread) or is unreadable
 * (also enforces same-UID visibility under hidepid). */
static int is_kernel_thread(pid_t pid)
{
  char path[64];
  int  fd, n;

  snprintf(path, sizeof(path), "/proc/%d/cmdline", (int)pid);
  fd = open(path, O_RDONLY);
  if (fd < 0)
    return 1;
  n = (int)read(fd, path, sizeof(path));
  close(fd);
  return n <= 0;
}

static int is_watched_pid(const watch_t* w, pid_t pid)
{
  size_t i;

  for (i = 0; i < w->n; i++)
    if (w->entries[i].pid == pid)
      return 1;
  return 0;
}

static void hog_scan(watch_t* w, double now)
{
  DIR*           d;
  struct dirent* de;
  double         dt    = now - w->hog_prev_ts;
  int            count = 0;
  size_t         i;
  char*          end;
  long           lp;

  if (dt <= 0.0)
    return;
  for (i = 0; i < w->n_hogs; i++)
    w->hogs[i].seen = 0;

  d = opendir("/proc");
  if (!d)
    return;
  while ((de = readdir(d)))
  {
    hog_entry_t* e;
    long long    t;
    double       pct;
    pid_t        pid;

    lp = strtol(de->d_name, &end, 10);
    if (*end != '\0' || end == de->d_name)
      continue;
    pid = (pid_t)lp;
    if (pid <= 1 || pid == w->self || is_watched_pid(w, pid))
      continue;
    t = read_pid_ticks(pid);
    if (t < 0)
      continue;
    e = hog_lookup(w, pid);
    if (!e)
      break;
    e->seen = 1;
    if (e->prev_ticks == 0)
    {
      e->prev_ticks = (unsigned long long)t; /* first sighting: baseline only */
      continue;
    }
    if ((unsigned long long)t < e->prev_ticks)
    {
      e->prev_ticks = (unsigned long long)t; /* pid number reused */
      continue;
    }
    pct           = 100.0 * ((double)((unsigned long long)t - e->prev_ticks) / (double)w->hz) / dt;
    e->prev_ticks = (unsigned long long)t;
    if (pct > HOG_BUSY_PCT && !is_kernel_thread(pid))
      count++;
  }
  closedir(d);

  /* prune vanished pids */
  for (i = 0; i < w->n_hogs;)
  {
    if (!w->hogs[i].seen)
    {
      w->hogs[i] = w->hogs[w->n_hogs - 1];
      w->n_hogs--;
    }
    else
      i++;
  }
  w->foreign_hog_count = count;
  w->hog_prev_ts       = now;
}

void watch_sample(watch_t* w)
{
  double             ts      = now_sec();
  unsigned long long d_ticks = 0;
  unsigned long long miss = 0, ref = 0, v;
  int                any_perf = 0;
  size_t             i;

  for (i = 0; i < w->n; i++)
  {
    watch_entry_t* e = &w->entries[i];
    long long      t = read_pid_ticks(e->pid);

    if (t >= 0)
    {
      if (!e->primed)
      {
        e->prev_ticks = (unsigned long long)t; /* baseline only */
        e->primed     = 1;
      }
      else if ((unsigned long long)t >= e->prev_ticks)
      {
        d_ticks += (unsigned long long)t - e->prev_ticks;
        e->prev_ticks = (unsigned long long)t;
      }
    } /* else: process gone; zero contribution until set changes */

    if (e->fd_miss >= 0 && e->fd_ref >= 0)
    {
      any_perf = 1;
      if (read(e->fd_miss, &v, sizeof(v)) == (ssize_t)sizeof(v))
      {
        miss += v - e->prev_miss;
        e->prev_miss = v;
      }
      if (read(e->fd_ref, &v, sizeof(v)) == (ssize_t)sizeof(v))
      {
        ref += v - e->prev_ref;
        e->prev_ref = v;
      }
    }
  }

  watch_win_add(w, w->prev_ts, ts, d_ticks);
  w->cpu_pct      = watch_win_pct(w, ts);
  w->llc_avail    = any_perf;
  w->llc_miss_pct = ref > 0 ? 100.0 * (double)miss / (double)ref : 0.0;
  w->prev_ts      = ts;
  if (++w->hog_ctr >= HOG_SCAN_CYCLES)
  {
    w->hog_ctr = 0;
    hog_scan(w, ts);
  }
}

void watch_destroy(watch_t* w)
{
  size_t j;

  for (j = 0; j < w->n; j++)
    entry_close(&w->entries[j]);
  free(w->entries);
  free(w->hogs);
  memset(w, 0, sizeof(*w));
}
