/*
 * Unit tests for the filtering pipeline (EMA, hysteresis, dwell),
 * DESIGN.md section 4 semantics. Tiny assert harness: every test prints
 * PASS/FAIL with its name; the binary exits nonzero on any failure.
 */
#include "../src/filter.h"

#include <math.h>
#include <stdio.h>

static int g_fail; /* set by CHECK inside the current test */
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

static int close_to(double a, double b) { return fabs(a - b) < 1e-6; }

static void test_ema_converges_to_steady_state(void)
{
  ema_t e;
  int   i;

  ema_init(&e, 0.3);
  for (i = 0; i < 50; i++)
    ema_update(&e, 100.0);
  CHECK(close_to(e.value, 100.0));
}

static void test_ema_smooths_spike(void)
{
  ema_t e;
  int   i;

  ema_init(&e, 0.3);
  for (i = 0; i < 50; i++)
    ema_update(&e, 5.0);
  ema_update(&e, 60.0);
  /* DESIGN: 5% -> 60% spike at alpha 0.3 yields ~21, not 60. */
  CHECK(close_to(e.value, 0.3 * 60.0 + 0.7 * 5.0));
  CHECK(e.value < 35.0);
}

static void test_hysteresis_enter_exit(void)
{
  hyst_t h;

  hyst_init(&h, 35.0, 15.0, 0);
  CHECK(hyst_update(&h, 10.0) == 0);
  CHECK(hyst_update(&h, 40.0) == 1); /* crosses enter */
  CHECK(hyst_update(&h, 20.0) == 1); /* deadband: stays active */
  CHECK(hyst_update(&h, 10.0) == 0); /* crosses exit */
}

static void test_hysteresis_deadband(void)
{
  hyst_t h;
  int    i;

  hyst_init(&h, 35.0, 15.0, 0);
  /* hovering just below enter: never activates */
  for (i = 0; i < 20; i++)
    CHECK(hyst_update(&h, 34.5) == 0);
  CHECK(hyst_update(&h, 36.0) == 1);
  /* hovering in the deadband below enter: stays active, no oscillation */
  for (i = 0; i < 20; i++)
    CHECK(hyst_update(&h, 34.5) == 1);
}

static void test_inverted_hysteresis_enter_exit(void)
{
  hyst_t h;

  /* e.g. free VRAM: enter when LOW (<=900), exit when high (>1500) */
  hyst_init(&h, 900.0, 1500.0, 1);
  CHECK(hyst_update(&h, 2000.0) == 0);
  CHECK(hyst_update(&h, 800.0) == 1);  /* crosses enter (down) */
  CHECK(hyst_update(&h, 1200.0) == 1); /* deadband */
  CHECK(hyst_update(&h, 1600.0) == 0); /* crosses exit (up) */
}

static void test_dwell_timer_requires_sustained_condition(void)
{
  dwell_t d;

  dwell_init(&d, 3, 5);
  CHECK(dwell_update(&d, 1) == 0);
  CHECK(dwell_update(&d, 1) == 0);
  CHECK(dwell_update(&d, 1) == 1); /* third sustained cycle switches on */
  CHECK(dwell_update(&d, 1) == 1);
}

static void test_dwell_timer_resets_on_false(void)
{
  dwell_t d;

  dwell_init(&d, 3, 5);
  CHECK(dwell_update(&d, 1) == 0);
  CHECK(dwell_update(&d, 1) == 0);
  CHECK(dwell_update(&d, 0) == 0); /* transient cleared: counter resets */
  CHECK(dwell_update(&d, 1) == 0);
  CHECK(dwell_update(&d, 1) == 0);
  CHECK(dwell_update(&d, 1) == 1);
}

static void test_dwell_timer_exit_requires_clear_period(void)
{
  dwell_t d;
  int     i;

  dwell_init(&d, 3, 5);
  for (i = 0; i < 3; i++)
    dwell_update(&d, 1);
  CHECK(d.on == 1);
  for (i = 0; i < 4; i++)
    CHECK(dwell_update(&d, 0) == 1); /* 4 clear cycles: still on */
  CHECK(dwell_update(&d, 0) == 0);   /* 5th clear cycle switches off */
  /* and a true spike during the clear period resets the exit counter */
  for (i = 0; i < 3; i++)
    dwell_update(&d, 1);
  CHECK(dwell_update(&d, 0) == 1);
  CHECK(dwell_update(&d, 1) == 1);
  CHECK(dwell_update(&d, 0) == 1); /* exit counter restarted */
}

static void test_filter_pipeline_full(void)
{
  filter_t f;
  int      i, on_at = -1;

  filter_init(&f, 0.3, 35.0, 15.0, 0, 3, 5);
  filter_update(&f, 5.0); /* EMA initializes to 5 */
  /* single spike must not confirm: EMA goes to ~21, below enter */
  CHECK(filter_update(&f, 60.0) == 0);
  /* sustained load: EMA ramps past 35, then dwell 3 -> on */
  for (i = 0; i < 20 && on_at < 0; i++)
    if (filter_update(&f, 60.0) == 1)
      on_at = i;
  CHECK(on_at >= 0);
  /* sustained low: EMA falls below 15, then dwell 5 -> off */
  for (i = 0; i < 30; i++)
    filter_update(&f, 2.0);
  CHECK(f.dwell.on == 0);
  CHECK(f.ema.value < 15.0);
}

int main(void)
{
  RUN(test_ema_converges_to_steady_state);
  RUN(test_ema_smooths_spike);
  RUN(test_hysteresis_enter_exit);
  RUN(test_hysteresis_deadband);
  RUN(test_inverted_hysteresis_enter_exit);
  RUN(test_dwell_timer_requires_sustained_condition);
  RUN(test_dwell_timer_resets_on_false);
  RUN(test_dwell_timer_exit_requires_clear_period);
  RUN(test_filter_pipeline_full);

  printf("test_filter: %d failures\n", g_total_fail);
  return g_total_fail ? 1 : 0;
}
