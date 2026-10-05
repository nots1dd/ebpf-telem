/*
 * Unit tests for the priority state machine (docs/INTERFACES.md sections 1
 * and 4): default state, per-state enter/exit, priority order 4>2>3>1>0,
 * metric-unavailable handling. Same tiny harness as test_filter.c.
 */
#include "../src/state.h"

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

static state_machine_t g_sm;

static void setup(void)
{
  thresholds_t t;

  config_defaults(&t);
  state_init(&g_sm, &t);
}

static void setup_no_require_other(void)
{
  thresholds_t t;

  config_defaults(&t);
  t.gpu_contend_requires_other = 0; /* pre-A2 behavior: util alone */
  state_init(&g_sm, &t);
}

/* Nominal baseline input; tests mutate the fields they exercise. */
static state_input_t base(void)
{
  state_input_t in;

  in.runq                   = 1;
  in.busy_pct               = 5;
  in.llc_avail              = 1;
  in.llc_miss_pct           = 5;
  in.runq_lat_avail         = 0;
  in.runq_lat_ms            = 0;
  in.watched_runq_lat_avail = 0;
  in.watched_runq_lat_ms    = 0;
  in.util_gpu_pct           = 5;
  in.other_proc_count       = 0;
  in.mem_free_mb            = 3000;
  in.other_proc_mem_mb      = 0;
  in.temp_c                 = 40;
  in.sm_clock_mhz           = 1785;
  in.sm_clock_max_mhz       = 1785;
  in.throttle_thermal       = 0;
  in.gpu_avail              = 1;
  return in;
}

static int feed(state_input_t* in, int n)
{
  int s = 0, i;

  for (i = 0; i < n; i++)
    s = state_update(&g_sm, in);
  return s;
}

static void test_state_machine_healthy_when_nominal(void)
{
  state_input_t in = base();

  setup();
  CHECK(feed(&in, 10) == STATE_HEALTHY);
}

static void test_state_machine_cpu_contention_enter_exit(void)
{
  state_input_t in = base();

  setup();
  in.runq     = 20;
  in.busy_pct = 95;
  CHECK(feed(&in, 2) == STATE_HEALTHY); /* dwell not reached */
  CHECK(feed(&in, 1) == STATE_CPU_CONTENTION);
  in = base();
  CHECK(feed(&in, 4) == STATE_CPU_CONTENTION); /* exit dwell 5 */
  CHECK(feed(&in, 1) == STATE_HEALTHY);
}

static void test_state_machine_llc_alternative_trigger(void)
{
  state_input_t in = base();

  setup();
  in.llc_miss_pct = 50; /* runq/busy nominal: LLC alone is sufficient */
  CHECK(feed(&in, 3) == STATE_CPU_CONTENTION);
  in              = base();
  in.llc_miss_pct = 0;
  CHECK(feed(&in, 5) == STATE_CPU_CONTENTION); /* deadband + exit dwell */
  CHECK(feed(&in, 5) == STATE_HEALTHY);
}

static void test_state_machine_llc_null_skipped(void)
{
  state_input_t in = base();

  setup();
  in.llc_avail    = 0; /* unavailable: llc value must be ignored entirely */
  in.llc_miss_pct = 99;
  CHECK(feed(&in, 6) == STATE_HEALTHY);
  /* runq/busy path still works with LLC unavailable. EMAs are primed
   * with the baseline above, so the ramp needs several cycles. */
  in.runq     = 20;
  in.busy_pct = 95;
  CHECK(feed(&in, 3) == STATE_HEALTHY); /* EMA still ramping */
  CHECK(feed(&in, 9) == STATE_CPU_CONTENTION);
}

static void test_state_machine_vram_free_enter_exit(void)
{
  state_input_t in = base();

  setup();
  in.mem_free_mb = 500; /* below enter (900) */
  CHECK(feed(&in, 2) == STATE_HEALTHY);
  CHECK(feed(&in, 1) == STATE_VRAM_PRESSURE);
  in.mem_free_mb = 1200; /* deadband between 900/1500: stays */
  CHECK(feed(&in, 3) == STATE_VRAM_PRESSURE);
  in.mem_free_mb = 3000;
  CHECK(feed(&in, 4) == STATE_VRAM_PRESSURE); /* EMA decay + exit dwell */
  CHECK(feed(&in, 2) == STATE_HEALTHY);
}

static void test_state_machine_vram_other_proc_enter(void)
{
  state_input_t in = base();

  setup();
  in.other_proc_mem_mb = 2048; /* above enter (1024) */
  CHECK(feed(&in, 3) == STATE_VRAM_PRESSURE);
}

static void test_state_machine_gpu_contended_enter_exit(void)
{
  state_input_t in = base();

  setup();
  in.util_gpu_pct     = 95;
  in.other_proc_count = 1; /* A2: foreign process required for state 3 */
  CHECK(feed(&in, 3) == STATE_GPU_COMPUTE_CONTENDED);
  in.util_gpu_pct = 10;
  CHECK(feed(&in, 4) == STATE_GPU_COMPUTE_CONTENDED);
  CHECK(feed(&in, 2) == STATE_HEALTHY);
}

/* A2 (a): util ~100% from our own load, no foreign process -> healthy. */
static void test_state_machine_gpu_contended_needs_foreign_process(void)
{
  state_input_t in = base();

  setup();
  in.util_gpu_pct     = 95;
  in.other_proc_count = 0;
  CHECK(feed(&in, 8) == STATE_HEALTHY);
}

/* A2 (b): util high AND a foreign GPU process present -> state 3. */
static void test_state_machine_gpu_contended_with_foreign_process(void)
{
  state_input_t in = base();

  setup();
  in.util_gpu_pct     = 95;
  in.other_proc_count = 1;
  CHECK(feed(&in, 2) == STATE_HEALTHY); /* dwell not reached */
  CHECK(feed(&in, 1) == STATE_GPU_COMPUTE_CONTENDED);
}

/* A2 (c): gpu_contend_requires_other=0 restores util-only behavior. */
static void test_state_machine_gpu_contended_require_other_off(void)
{
  state_input_t in = base();

  setup_no_require_other();
  in.util_gpu_pct     = 95;
  in.other_proc_count = 0;
  CHECK(feed(&in, 3) == STATE_GPU_COMPUTE_CONTENDED);
}

/* A2 exit: foreign process disappears while util stays high -> leave 3. */
static void test_state_machine_gpu_contended_foreign_process_leaves(void)
{
  state_input_t in = base();

  setup();
  in.util_gpu_pct     = 95;
  in.other_proc_count = 1;
  CHECK(feed(&in, 3) == STATE_GPU_COMPUTE_CONTENDED);
  in.other_proc_count = 0; /* util still 95, but no foreign process */
  CHECK(feed(&in, 4) == STATE_GPU_COMPUTE_CONTENDED);
  CHECK(feed(&in, 1) == STATE_HEALTHY);
}

/* Runqueue-latency trigger (watched pool pids): entry + exit. */
static void test_state_machine_runq_lat_watched_enter_exit(void)
{
  state_input_t in = base();

  setup();
  in.watched_runq_lat_avail = 1;
  in.runq_lat_avail         = 1;
  in.watched_runq_lat_ms    = 10.0;     /* >= enter 5.0 */
  CHECK(feed(&in, 2) == STATE_HEALTHY); /* dwell not reached */
  CHECK(feed(&in, 1) == STATE_CPU_CONTENTION);
  in.watched_runq_lat_ms = 0.0;
  CHECK(feed(&in, 5) == STATE_CPU_CONTENTION); /* EMA decay + exit dwell */
  CHECK(feed(&in, 4) == STATE_HEALTHY);
}

/* Fallback: no watched pids -> system runqueue latency drives the path. */
static void test_state_machine_runq_lat_system_fallback(void)
{
  state_input_t in = base();

  setup();
  in.runq_lat_avail = 1;
  in.runq_lat_ms    = 10.0;
  CHECK(feed(&in, 3) == STATE_CPU_CONTENTION);
}

/* Neither latency metric available: values ignored, state stays healthy. */
static void test_state_machine_runq_lat_null_ignored(void)
{
  state_input_t in = base();

  setup();
  in.runq_lat_avail         = 0;
  in.watched_runq_lat_avail = 0;
  in.runq_lat_ms            = 99.0;
  in.watched_runq_lat_ms    = 99.0;
  CHECK(feed(&in, 6) == STATE_HEALTHY);
}

/* Latency below the enter threshold never triggers. */
static void test_state_machine_runq_lat_below_enter(void)
{
  state_input_t in = base();

  setup();
  in.watched_runq_lat_avail = 1;
  in.watched_runq_lat_ms    = 4.0; /* < 5.0 enter */
  CHECK(feed(&in, 6) == STATE_HEALTHY);
}

/* Watched set is preferred over the system value when both are present:
   hot system + cool watched = no contention for our pool. */
static void test_state_machine_runq_lat_watched_preferred(void)
{
  state_input_t in = base();

  setup();
  in.runq_lat_avail         = 1;
  in.runq_lat_ms            = 50.0; /* system hot */
  in.watched_runq_lat_avail = 1;
  in.watched_runq_lat_ms    = 0.5; /* but our pool is fine */
  CHECK(feed(&in, 6) == STATE_HEALTHY);
}

static void test_state_machine_thermal_throttle_bits(void)
{
  state_input_t in = base();

  setup();
  in.throttle_thermal = 1;
  CHECK(feed(&in, 2) == STATE_HEALTHY);
  CHECK(feed(&in, 1) == STATE_THERMAL_THROTTLED);
  in.throttle_thermal = 0;
  CHECK(feed(&in, 5) == STATE_HEALTHY);
}

static void test_state_machine_thermal_temp(void)
{
  state_input_t in = base();

  setup();
  in.temp_c = 85; /* >= thermal_temp_enter_c */
  CHECK(feed(&in, 3) == STATE_THERMAL_THROTTLED);
  in.temp_c = 40;
  CHECK(feed(&in, 5) == STATE_THERMAL_THROTTLED); /* EMA decay + dwell */
  CHECK(feed(&in, 2) == STATE_HEALTHY);
}

static void test_state_machine_thermal_clock_evidence(void)
{
  state_input_t in = base();

  setup();
  /* sm_clock < 0.6*1785 (=1071) while util > 50% */
  in.sm_clock_mhz = 800;
  in.util_gpu_pct = 95; /* also trips state 3; priority picks 4 */
  CHECK(feed(&in, 3) == STATE_THERMAL_THROTTLED);
}

static void test_state_machine_thermal_priority(void)
{
  state_input_t in = base();

  setup();
  /* everything hot at once */
  in.throttle_thermal = 1;
  in.mem_free_mb      = 100;
  in.util_gpu_pct     = 99;
  in.runq             = 30;
  in.busy_pct         = 99;
  in.llc_miss_pct     = 60;
  CHECK(feed(&in, 3) == STATE_THERMAL_THROTTLED);
}

static void test_state_machine_priority_vram_over_gpu_cpu(void)
{
  state_input_t in = base();

  setup();
  in.mem_free_mb  = 100;
  in.util_gpu_pct = 99;
  in.runq         = 30;
  in.busy_pct     = 99;
  CHECK(feed(&in, 3) == STATE_VRAM_PRESSURE);
}

static void test_state_machine_priority_gpu_over_cpu(void)
{
  state_input_t in = base();

  setup();
  in.util_gpu_pct     = 99;
  in.other_proc_count = 1; /* A2: foreign process required for state 3 */
  in.runq             = 30;
  in.busy_pct         = 99;
  CHECK(feed(&in, 3) == STATE_GPU_COMPUTE_CONTENDED);
}

static void test_state_machine_exit_dwell_delays_exit(void)
{
  state_input_t in = base();

  setup();
  in.util_gpu_pct     = 99;
  in.other_proc_count = 1; /* A2 */
  CHECK(feed(&in, 3) == STATE_GPU_COMPUTE_CONTENDED);
  in.util_gpu_pct = 10;
  CHECK(feed(&in, 4) == STATE_GPU_COMPUTE_CONTENDED); /* 4 clears < 5 */
  CHECK(feed(&in, 2) == STATE_HEALTHY);               /* EMA fell below exit at feed 2,
                                                         5 sustained clears reached */
}

static void test_state_machine_gpu_absent_no_false_states(void)
{
  state_input_t in = base();

  setup();
  /* NVML absent: all GPU fields read zero. Zeroed mem_free must NOT look
   * like zero free VRAM; util/temp/clock paths must stay inert too. */
  in.gpu_avail    = 0;
  in.mem_free_mb  = 0;
  in.temp_c       = 0;
  in.sm_clock_mhz = 0;
  in.sm_clock_max_mhz = 0;
  CHECK(feed(&in, 12) == STATE_HEALTHY);
  /* CPU path still works with GPU unavailable. */
  in.runq     = 20;
  in.busy_pct = 95;
  CHECK(feed(&in, 12) == STATE_CPU_CONTENTION);
}

int main(void)
{
  RUN(test_state_machine_healthy_when_nominal);
  RUN(test_state_machine_cpu_contention_enter_exit);
  RUN(test_state_machine_llc_alternative_trigger);
  RUN(test_state_machine_llc_null_skipped);
  RUN(test_state_machine_vram_free_enter_exit);
  RUN(test_state_machine_vram_other_proc_enter);
  RUN(test_state_machine_gpu_contended_enter_exit);
  RUN(test_state_machine_gpu_contended_needs_foreign_process);
  RUN(test_state_machine_gpu_contended_with_foreign_process);
  RUN(test_state_machine_gpu_contended_require_other_off);
  RUN(test_state_machine_gpu_contended_foreign_process_leaves);
  RUN(test_state_machine_runq_lat_watched_enter_exit);
  RUN(test_state_machine_runq_lat_system_fallback);
  RUN(test_state_machine_runq_lat_null_ignored);
  RUN(test_state_machine_runq_lat_below_enter);
  RUN(test_state_machine_runq_lat_watched_preferred);
  RUN(test_state_machine_thermal_throttle_bits);
  RUN(test_state_machine_thermal_temp);
  RUN(test_state_machine_thermal_clock_evidence);
  RUN(test_state_machine_thermal_priority);
  RUN(test_state_machine_priority_vram_over_gpu_cpu);
  RUN(test_state_machine_priority_gpu_over_cpu);
  RUN(test_state_machine_gpu_absent_no_false_states);
  RUN(test_state_machine_exit_dwell_delays_exit);

  printf("test_state: %d failures\n", g_total_fail);
  return g_total_fail ? 1 : 0;
}
