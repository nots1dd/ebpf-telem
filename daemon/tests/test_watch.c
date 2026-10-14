/*
 * Unit tests for the watched-CPU trailing window (watch.c): with HZ=100 a
 * per-cycle read quantizes to multiples of ~100%/thread, which made the
 * state-1 gate flap. The 500 ms window must turn alternating 0%/400%
 * cycles (true mean ~200%) into a smooth signal.
 */
#include "../src/watch.h"

#include <math.h>
#include <stdio.h>

static int g_fail;
static int g_total_fail;

#define CHECK(cond)                                            \
  do                                                           \
  {                                                            \
    if (!(cond))                                               \
    {                                                          \
      printf("  FAIL %s:%d: %s\n", __func__, __LINE__, #cond); \
      g_fail = 1;                                              \
    }                                                          \
  } while (0)

#define RUN(t)                                       \
  do                                                 \
  {                                                  \
    g_fail = 0;                                      \
    t();                                             \
    printf("%s %s\n", g_fail ? "FAIL" : "PASS", #t); \
    if (g_fail)                                      \
      g_total_fail++;                                \
  } while (0)

/* Alternating 0 and 4 ticks per 10 ms cycle (HZ=100: 0%/400%, mean 200%)
   must window to ~200% and never drop near the 75% gate exit threshold. */
static void test_watch_window_smooths_alternating(void)
{
  watch_t w;
  double  ts = 1000.0;
  int     i, dips_below_75 = 0;

  watch_init(&w);
  for (i = 0; i < 100; i++)
  {
    double pct;

    ts += 0.010;
    watch_win_add(&w, ts - 0.010, ts, (i % 2) ? 4 : 0);
    pct = watch_win_pct(&w, ts);
    if (i >= 55) /* past warm-up: full 500 ms window */
    {
      CHECK(pct > 150.0 && pct < 250.0); /* stays near the 200% mean */
      if (pct < 75.0)
        dips_below_75++;
    }
  }
  CHECK(dips_below_75 == 0);
}

/* Constant 4 ticks per cycle = a saturated 4-thread process -> ~400%. */
static void test_watch_window_constant_load(void)
{
  watch_t w;
  double  ts = 1000.0, pct = 0.0;
  int     i;

  watch_init(&w);
  for (i = 0; i < 100; i++)
  {
    ts += 0.010;
    watch_win_add(&w, ts - 0.010, ts, 4);
    pct = watch_win_pct(&w, ts);
  }
  CHECK(fabs(pct - 400.0) < 5.0);
}

/* Warm-up: one tick arriving 0.1 ms after the baseline must not spike
   (span clamped to one tick of wall time). */
static void test_watch_window_warmup_no_spike(void)
{
  watch_t w;
  double  pct;

  watch_init(&w);
  watch_win_add(&w, 1000.0, 1000.0001, 1);
  pct = watch_win_pct(&w, 1000.0001);
  CHECK(pct <= 100.0); /* 1 tick over 10 ms clamp = exactly 100% */
  CHECK(pct > 0.0);
}

/* Idle tail: ticks stop, windowed value decays to 0 as the window slides. */
static void test_watch_window_decays_to_idle(void)
{
  watch_t w;
  double  ts = 1000.0, pct = 1.0;
  int     i;

  watch_init(&w);
  for (i = 0; i < 100; i++)
  {
    ts += 0.010;
    watch_win_add(&w, ts - 0.010, ts, 4);
  }
  for (i = 0; i < 60; i++)
  {
    ts += 0.010;
    watch_win_add(&w, ts - 0.010, ts, 0);
    pct = watch_win_pct(&w, ts);
  }
  CHECK(pct < 10.0);
}

int main(void)
{
  RUN(test_watch_window_smooths_alternating);
  RUN(test_watch_window_constant_load);
  RUN(test_watch_window_warmup_no_spike);
  RUN(test_watch_window_decays_to_idle);

  printf("test_watch: %d failures\n", g_total_fail);
  return g_total_fail ? 1 : 0;
}
