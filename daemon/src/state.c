#include "state.h"

static const char* const NAMES[STATE_COUNT] = {
  "HEALTHY", "CPU_CONTENTION", "VRAM_PRESSURE", "GPU_COMPUTE_CONTENDED", "THERMAL_THROTTLED",
};

const char* state_name(int state)
{
  if (state < 0 || state >= STATE_COUNT)
    return "UNKNOWN";
  return NAMES[state];
}

void state_init(state_machine_t* sm, const thresholds_t* t)
{
  sm->th = *t;

  ema_init(&sm->runq_ema, t->ema_alpha);
  ema_init(&sm->busy_ema, t->ema_alpha);
  ema_init(&sm->llc_ema, t->ema_alpha);
  ema_init(&sm->runq_lat_ema, t->ema_alpha);
  ema_init(&sm->watch_cpu_ema, t->ema_alpha);
  ema_init(&sm->util_ema, t->ema_alpha);
  ema_init(&sm->mem_free_ema, t->ema_alpha);
  ema_init(&sm->other_mem_ema, t->ema_alpha);
  ema_init(&sm->temp_ema, t->ema_alpha);

  hyst_init(&sm->h_runq, t->cpu_runq_enter, t->cpu_runq_exit, 0);
  hyst_init(&sm->h_busy, t->cpu_busy_enter_pct, t->cpu_busy_exit_pct, 0);
  hyst_init(&sm->h_llc, t->llc_miss_enter_pct, t->llc_miss_exit_pct, 0);
  hyst_init(&sm->h_vram_free, t->vram_free_enter_mb, t->vram_free_exit_mb, 1);
  hyst_init(&sm->h_vram_other, t->vram_other_enter_mb, t->vram_other_exit_mb, 0);
  hyst_init(&sm->h_gpu_util, t->gpu_util_enter_pct, t->gpu_util_exit_pct, 0);
  hyst_init(&sm->h_temp, t->thermal_temp_enter_c, t->thermal_temp_exit_c, 0);
  hyst_init(&sm->h_runq_lat, t->cpu_runq_lat_enter_ms, t->cpu_runq_lat_exit_ms, 0);
  gate_init(&sm->g_watch_cpu, t->cpu_watch_busy_enter_pct, t->cpu_watch_busy_exit_pct,
            t->cpu_watch_enter_dwell_cycles, t->exit_dwell_cycles);
  /* presence/absence signal: enter when count >= 1, exit when count == 0.
   * Raw value, no EMA (an EMA of a 0/1 signal never reaches 1.0). */
  hyst_init(&sm->h_hog, 1.0, 1.0, 0);

  dwell_init(&sm->d_cpu, t->enter_dwell_cycles, t->exit_dwell_cycles);
  dwell_init(&sm->d_vram, t->enter_dwell_cycles, t->exit_dwell_cycles);
  dwell_init(&sm->d_gpu, t->enter_dwell_cycles, t->exit_dwell_cycles);
  dwell_init(&sm->d_thermal, t->enter_dwell_cycles, t->exit_dwell_cycles);

  sm->state = STATE_HEALTHY;
}

int state_update(state_machine_t* sm, const state_input_t* in)
{
  const thresholds_t* th = &sm->th;
  int                 a1, a2, a3, a4;

  /* EMAs. */
  ema_update(&sm->runq_ema, in->runq);
  ema_update(&sm->busy_ema, in->busy_pct);
  if (in->llc_avail)
    ema_update(&sm->llc_ema, in->llc_miss_pct);
  ema_update(&sm->util_ema, in->util_gpu_pct);
  ema_update(&sm->mem_free_ema, in->mem_free_mb);
  ema_update(&sm->other_mem_ema, in->other_proc_mem_mb);
  ema_update(&sm->temp_ema, in->temp_c);

  /* State 1 CPU_CONTENTION = GATE AND INJURY (unless
   * cpu_require_server_busy=0, which restores the gateless legacy
   * behavior exactly).
   *   Gate:   watched pool CPU% EMA >= cpu_watch_busy_enter_pct sustained
   *           for cpu_watch_enter_dwell_cycles consecutive cycles (default
   *           10 x 50 ms = 500 ms: GPU prompt bursts are shorter, CPU
   *           decode is seconds-long); drops below cpu_watch_busy_exit_pct
   *           for exit_dwell_cycles to close. Empty watched set ->
   *           gate passes (legacy standalone-daemon behavior).
   *   Injury: watched (fallback: system) runqueue latency high, OR
   *           watched (fallback: system) LLC miss rate high, OR the
   *           legacy system path (runq AND busy), OR at least one foreign
   *           CPU hog exists (remediation-independent: a contained hog is
   *           still at 100% of its allotted core, so it does not clear
   *           when the controller's containment works).
   * Exit when the gate drops below its exit threshold OR all injury paths
   * have cleared, via the shared dwell timer. */
  {
    int h_runq    = hyst_update(&sm->h_runq, sm->runq_ema.value);
    int h_busy    = hyst_update(&sm->h_busy, sm->busy_ema.value);
    int h_llc     = 0;
    int h_lat     = 0;
    int gate_pass = 1;
    int injury;

    if (in->watched_llc_avail || in->llc_avail)
    {
      double v = in->watched_llc_avail ? in->watched_llc_miss_pct : in->llc_miss_pct;
      ema_update(&sm->llc_ema, v);
      h_llc = hyst_update(&sm->h_llc, sm->llc_ema.value);
    }
    if (in->watched_runq_lat_avail || in->runq_lat_avail)
    {
      double lat = in->watched_runq_lat_avail ? in->watched_runq_lat_ms : in->runq_lat_ms;
      ema_update(&sm->runq_lat_ema, lat);
      h_lat = hyst_update(&sm->h_runq_lat, sm->runq_lat_ema.value);
    }
    if (th->cpu_require_server_busy && in->watched_cpu_avail)
    {
      ema_update(&sm->watch_cpu_ema, in->watched_cpu_pct);
      gate_pass = gate_update(&sm->g_watch_cpu, sm->watch_cpu_ema.value);
    }
    {
      int h_hog = hyst_update(&sm->h_hog, (double)in->foreign_hog_count);
      injury    = (h_runq && h_busy) || h_llc || h_lat || h_hog;
    }
    a1 = dwell_update(&sm->d_cpu, gate_pass && injury);
  }

  /* State 2 VRAM_PRESSURE: free VRAM low OR other-process VRAM high. */
  {
    int h_free  = hyst_update(&sm->h_vram_free, sm->mem_free_ema.value);
    int h_other = hyst_update(&sm->h_vram_other, sm->other_mem_ema.value);
    a2          = dwell_update(&sm->d_vram, h_free || h_other);
  }

  /* State 3 GPU_COMPUTE_CONTENDED: SM utilization high AND (per amendment
   * A2) at least one foreign GPU process present, so our own inference
   * load at ~100% util does not count as contention. */
  {
    int h_util  = hyst_update(&sm->h_gpu_util, sm->util_ema.value);
    int foreign = !th->gpu_contend_requires_other || in->other_proc_count > 0;
    a3          = dwell_update(&sm->d_gpu, h_util && foreign);
  }

  /* State 4 THERMAL_THROTTLED: throttle bits OR temp high OR clock
   * evidence (sm_clock < frac*max while util > 50%). */
  {
    int h_temp   = hyst_update(&sm->h_temp, sm->temp_ema.value);
    int clock_ev = in->sm_clock_max_mhz > 0.0 &&
                   in->sm_clock_mhz < th->thermal_clock_frac * in->sm_clock_max_mhz &&
                   sm->util_ema.value > 50.0;
    a4 = dwell_update(&sm->d_thermal, in->throttle_thermal || h_temp || clock_ev);
  }

  /* Priority (highest first): 4, 2, 3, 1, 0. */
  if (a4)
    sm->state = STATE_THERMAL_THROTTLED;
  else if (a2)
    sm->state = STATE_VRAM_PRESSURE;
  else if (a3)
    sm->state = STATE_GPU_COMPUTE_CONTENDED;
  else if (a1)
    sm->state = STATE_CPU_CONTENTION;
  else
    sm->state = STATE_HEALTHY;
  return sm->state;
}
