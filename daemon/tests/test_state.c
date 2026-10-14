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

static void setup_no_require_server_busy(void)
{
  thresholds_t t;

  config_defaults(&t);
  t.cpu_require_server_busy = 0; /* legacy gateless behavior */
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
  in.watched_cpu_avail      = 0; /* empty watched set: gate passes */
  in.watched_cpu_pct        = 0;
  in.watched_llc_avail      = 0;
  in.watched_llc_miss_pct   = 0;
  in.foreign_hog_count      = 0;
  in.util_gpu_pct           = 5;
  in.other_proc_count       = 0;
  in.mem_free_mb            = 3000;
  in.other_proc_mem_mb      = 0;
  in.temp_c                 = 40;
  in.sm_clock_mhz           = 1785;
  in.sm_clock_max_mhz       = 1785;
  in.throttle_thermal       = 0;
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

/* Gate: system saturated but the watched pool is idle -> no contention
 * (GPU-bound inference must not fire state 1 on irrelevant host load). */
static void test_state_machine_gate_blocks_when_server_idle(void)
{
  state_input_t in = base();

  setup();
  in.watched_cpu_avail = 1;
  in.watched_cpu_pct   = 20.0; /* pool nearly idle */
  in.runq              = 30;   /* host saturated */
  in.busy_pct          = 99;
  CHECK(feed(&in, 12) == STATE_HEALTHY);
}

/* Gate + injury: pool busy AND watched runqueue latency high -> enter.
 * Gate enter dwell is 10 cycles; d_cpu adds 3 more. */
static void test_state_machine_gate_and_injury_enters(void)
{
  state_input_t in = base();

  setup();
  in.watched_cpu_avail      = 1;
  in.watched_cpu_pct        = 400.0; /* CPU-inference-level busy */
  in.watched_runq_lat_avail = 1;
  in.watched_runq_lat_ms    = 12.0;
  CHECK(feed(&in, 11) == STATE_HEALTHY); /* gate dwell not reached */
  CHECK(feed(&in, 1) == STATE_CPU_CONTENTION);
}

/* Gate drops below exit while injury persists -> exit after dwell. */
static void test_state_machine_gate_drop_exits(void)
{
  state_input_t in = base();

  setup();
  in.watched_cpu_avail      = 1;
  in.watched_cpu_pct        = 400.0;
  in.watched_runq_lat_avail = 1;
  in.watched_runq_lat_ms    = 12.0;
  CHECK(feed(&in, 12) == STATE_CPU_CONTENTION);
  in.watched_cpu_pct = 20.0;                    /* server idle; latency injury still hot */
  CHECK(feed(&in, 10) == STATE_CPU_CONTENTION); /* gate EMA decay + gate exit dwell */
  CHECK(feed(&in, 5) == STATE_HEALTHY);         /* + d_cpu exit dwell */
}

/* cpu_require_server_busy=0: legacy gateless behavior restored exactly -
   system runq/busy alone enters even with an idle watched pool. */
static void test_state_machine_require_server_busy_off(void)
{
  state_input_t in = base();

  setup_no_require_server_busy();
  in.watched_cpu_avail = 1;
  in.watched_cpu_pct   = 20.0;
  in.runq              = 30;
  in.busy_pct          = 99;
  CHECK(feed(&in, 3) == STATE_CPU_CONTENTION);
}

/* Per-pid LLC unavailable (perf denied): value ignored, no spurious entry
 * even with the gate open. */
static void test_state_machine_watched_llc_null_tolerated(void)
{
  state_input_t in = base();

  setup();
  in.llc_avail            = 0; /* isolate the watched LLC path */
  in.watched_cpu_avail    = 1;
  in.watched_cpu_pct      = 400.0; /* gate open */
  in.watched_llc_avail    = 0;
  in.watched_llc_miss_pct = 99.0; /* must be ignored */
  CHECK(feed(&in, 6) == STATE_HEALTHY);
  /* watched LLC injury path when available. Gate needs 10 sustained
   * cycles (6 already accrued), d_cpu adds 3. */
  in.watched_llc_avail    = 1;
  in.watched_llc_miss_pct = 40.0; /* >= llc_miss_enter_pct */
  CHECK(feed(&in, 5) == STATE_HEALTHY);
  CHECK(feed(&in, 1) == STATE_CPU_CONTENTION);
}

/* Empty watched set (watched_cpu unavailable): gate passes, legacy
   standalone-daemon behavior via the system latency fallback. */
static void test_state_machine_empty_watch_set_gate_passes(void)
{
  state_input_t in = base();

  setup();
  in.watched_cpu_avail = 0;
  in.runq_lat_avail    = 1;
  in.runq_lat_ms       = 10.0;
  CHECK(feed(&in, 3) == STATE_CPU_CONTENTION);
}

/* (a) Foreign hog alone, gate satisfied -> enters state 1 (after the
 * 10-cycle gate dwell + 3-cycle d_cpu dwell). */
static void test_state_machine_foreign_hog_enters(void)
{
  state_input_t in = base();

  setup();
  in.watched_cpu_avail = 1;
  in.watched_cpu_pct   = 400.0; /* gate opens at cycle 10 */
  in.foreign_hog_count = 1;
  CHECK(feed(&in, 11) == STATE_HEALTHY);
  CHECK(feed(&in, 1) == STATE_CPU_CONTENTION);
}

/* (b) Oscillation regression: enter via legacy runq/busy, then simulate
 * remediation (runq/busy drop) while the hog persists -> MUST stay in
 * state 1; hog stops -> exits after dwell. */
static void test_state_machine_foreign_hog_no_flap_on_remediation(void)
{
  state_input_t in = base();

  setup();
  in.watched_cpu_avail = 1;
  in.watched_cpu_pct   = 400.0;
  in.runq              = 30; /* host saturated: legacy injury */
  in.busy_pct          = 99;
  CHECK(feed(&in, 12) == STATE_CPU_CONTENTION); /* gate dwell + d_cpu */
  /* governor contains the hog: runq/busy clear, but the hog still runs */
  in.runq              = 0;
  in.busy_pct          = 0;
  in.foreign_hog_count = 1;
  CHECK(feed(&in, 10) == STATE_CPU_CONTENTION); /* no flap */
  /* hog actually stops: injury clears, exit after dwell */
  in.foreign_hog_count = 0;
  CHECK(feed(&in, 4) == STATE_CPU_CONTENTION);
  CHECK(feed(&in, 1) == STATE_HEALTHY);
}

/* (c) Foreign hog with the gate unsatisfied -> no entry. */
static void test_state_machine_foreign_hog_gated(void)
{
  state_input_t in = base();

  setup();
  in.watched_cpu_avail = 1;
  in.watched_cpu_pct   = 20.0; /* pool idle */
  in.foreign_hog_count = 2;
  CHECK(feed(&in, 8) == STATE_HEALTHY);
}

/* Gate enter dwell (a): a 5-cycle prompt-burst spike (220%, 250 ms) with
 * injury present must NOT open the gate -> no state 1. */
static void test_state_machine_gate_dwell_blocks_spike(void)
{
  state_input_t in = base();

  setup();
  in.watched_cpu_avail = 1;
  in.foreign_hog_count = 1; /* injury present the whole time */
  in.watched_cpu_pct   = 220.0;
  CHECK(feed(&in, 5) == STATE_HEALTHY); /* spike: 5 of 10 dwell cycles */
  in.watched_cpu_pct = 20.0;            /* burst over */
  CHECK(feed(&in, 15) == STATE_HEALTHY);
  /* and the counter reset: another 5-cycle spike right after must not
   * accumulate with the first */
  in.watched_cpu_pct = 220.0;
  CHECK(feed(&in, 5) == STATE_HEALTHY);
  in.watched_cpu_pct = 20.0;
  CHECK(feed(&in, 5) == STATE_HEALTHY);
}

/* Gate enter dwell (b): 10+ sustained cycles above enter -> gate passes,
 * injury present -> state 1. */
static void test_state_machine_gate_dwell_sustained_passes(void)
{
  state_input_t in = base();

  setup();
  in.watched_cpu_avail = 1;
  in.foreign_hog_count = 1;
  in.watched_cpu_pct   = 220.0;
  CHECK(feed(&in, 9) == STATE_HEALTHY); /* 9 < 10 dwell cycles */
  CHECK(feed(&in, 1) == STATE_HEALTHY); /* gate on at 10, d_cpu 1/3 */
  CHECK(feed(&in, 2) == STATE_CPU_CONTENTION);
  CHECK(feed(&in, 5) == STATE_CPU_CONTENTION); /* stable */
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
  RUN(test_state_machine_gate_blocks_when_server_idle);
  RUN(test_state_machine_gate_and_injury_enters);
  RUN(test_state_machine_gate_drop_exits);
  RUN(test_state_machine_require_server_busy_off);
  RUN(test_state_machine_watched_llc_null_tolerated);
  RUN(test_state_machine_empty_watch_set_gate_passes);
  RUN(test_state_machine_foreign_hog_enters);
  RUN(test_state_machine_foreign_hog_no_flap_on_remediation);
  RUN(test_state_machine_foreign_hog_gated);
  RUN(test_state_machine_gate_dwell_blocks_spike);
  RUN(test_state_machine_gate_dwell_sustained_passes);
  RUN(test_state_machine_thermal_throttle_bits);
  RUN(test_state_machine_thermal_temp);
  RUN(test_state_machine_thermal_clock_evidence);
  RUN(test_state_machine_thermal_priority);
  RUN(test_state_machine_priority_vram_over_gpu_cpu);
  RUN(test_state_machine_priority_gpu_over_cpu);
  RUN(test_state_machine_exit_dwell_delays_exit);

  printf("test_state: %d failures\n", g_total_fail);
  return g_total_fail ? 1 : 0;
}
