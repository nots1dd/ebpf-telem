#ifndef WATCH_H
#define WATCH_H

#include "pidfile.h"

/*
 * Watched-PID tracker (pool members from the exclude-pid file).
 *
 * Per CPU cycle, for each watched pid:
 *   - /proc/<pid>/stat utime+stime deltas -> watched_cpu_pct (percent of ONE
 *     core; a 4-thread CPU inference server reads ~400%). Pids that exited
 *     are tolerated (zero contribution until the set changes).
 *   - per-pid perf_event_open LLC misses/references (pid=N, cpu=-1,
 *     exclude_kernel=1, exclude_hv=1) -> watched_llc_miss_pct. With
 *     kernel.perf_event_paranoid=2, per-process user-space-only measurement
 *     of same-uid processes needs NO capability; on EPERM/EACCES the metric
 *     degrades to null (one stderr log) like the other perf path.
 *
 * perf fds are opened/closed when the watch set changes.
 *
 * watched_cpu_pct is computed over a TRAILING WINDOW (WATCH_WIN_MS, 500 ms)
 * of per-cycle jiffy deltas, not per cycle: with HZ=100 a thread contributes
 * at most 1 jiffy per 10 ms cycle, so per-cycle percentages quantize to
 * multiples of ~100%/thread and flicker. The window emits
 * (jiffies in window)/HZ/(window wall time)*100. Window warm-up clamps the
 * span to >= 1 tick so the first sample cannot spike.
 */
#define WATCH_WIN_MS  500
#define WATCH_WIN_CAP 64 /* cycles; 64 x 10 ms > WATCH_WIN_MS */

typedef struct
{
  double             start; /* monotonic seconds, start of the cycle */
  double             end;   /* end of the cycle */
  unsigned long long ticks;
} watch_win_ent_t;

typedef struct
{
  pid_t              pid;
  unsigned long long prev_ticks;
  int                primed;  /* 0 until the first successful /proc read */
  int                fd_miss; /* -1 when perf unavailable for this pid */
  int                fd_ref;
  unsigned long long prev_miss;
  unsigned long long prev_ref;
} watch_entry_t;

/* Foreign-hog scanner: every HOG_SCAN_CYCLES CPU cycles, walk /proc and
 * compute per-pid CPU% (of one core) over the scan interval. A FOREIGN HOG
 * is a pid at > 50% that is not a watched pool pid, not a kernel thread
 * (empty cmdline), not PID 1, and not the daemon itself. This is the
 * remediation-independent CPU_CONTENTION injury signal: a contained hog is
 * still hungry (100% of its allotted core), so the signal clears only when
 * the hog actually stops. */
#define HOG_SCAN_CYCLES   30 /* ~300 ms at a 10 ms CPU interval */
#define HOG_BUSY_PCT      50.0
#define HOG_TABLE_INI_CAP 128

typedef struct
{
  pid_t              pid;
  unsigned long long prev_ticks;
  int                seen; /* alive at the latest scan */
} hog_entry_t;

typedef struct
{
  watch_entry_t*  entries;
  size_t          n;
  long            hz;
  double          prev_ts;       /* monotonic seconds */
  int             perf_disabled; /* EPERM seen once: stop retrying, metric stays null */
  watch_win_ent_t win[WATCH_WIN_CAP];
  int             win_head; /* next write index */
  int             win_count;
  /* hog scanner state */
  hog_entry_t* hogs;
  size_t       n_hogs, cap_hogs;
  double       hog_prev_ts;
  int          hog_ctr;
  pid_t        self;
  /* last sample */
  double cpu_pct;
  int    llc_avail;
  double llc_miss_pct;
  int    foreign_hog_count;
} watch_t;

void watch_init(watch_t* w);
/* Sync the tracked pids with the exclude-pid set (no-op when unchanged). */
void watch_update_set(watch_t* w, const pidset_t* ps);
/* One CPU-interval sample; results in w->cpu_pct / w->llc_* */
void watch_sample(watch_t* w);
void watch_destroy(watch_t* w);

/* Trailing-window primitives, exposed for unit tests. Each entry covers the
 * interval [start, end]. */
void   watch_win_add(watch_t* w, double start, double end, unsigned long long ticks);
double watch_win_pct(const watch_t* w, double now);

#endif /* WATCH_H */
