#include "state_machine.h"

void state_machine_init(state_machine *sm, gpu_tier tier, const filter_config *fcfg,
                        const thresholds_config *tcfg)
{
    sm->tier = tier;
    sm->thresholds = *tcfg;
    sm->current_state = HW_STATE_OPTIMISTIC;

    filter_pipeline_init(&sm->cpu_cache_filter, fcfg->ema_alpha,
                         tcfg->cpu_cache_starved_enter_pct, tcfg->cpu_cache_starved_exit_pct,
                         fcfg->enter_dwell_cycles, fcfg->exit_dwell_cycles, 0);

    filter_pipeline_init(&sm->l2_filter, fcfg->ema_alpha, tcfg->gpu_l2_thrashed_enter_pct,
                         tcfg->gpu_l2_thrashed_exit_pct, fcfg->enter_dwell_cycles,
                         fcfg->exit_dwell_cycles, 1);

    filter_pipeline_init(&sm->vram_filter, fcfg->ema_alpha, tcfg->vram_saturated_enter_pct,
                         tcfg->vram_saturated_exit_pct, fcfg->enter_dwell_cycles,
                         fcfg->exit_dwell_cycles, 0);

    dwell_timer_init(&sm->thermal_dwell, fcfg->enter_dwell_cycles, fcfg->exit_dwell_cycles);
}

static int check_thermal(state_machine *sm, const gpu_metrics *gpu)
{
    return dwell_timer_update(&sm->thermal_dwell, gpu->is_throttled);
}

static int check_vram(state_machine *sm, const gpu_metrics *gpu)
{
    if (sm->tier == GPU_TIER_LEGACY || gpu->dram_max_bw_gbps <= 0.0 ||
        !gpu->dram_read_bw_available) {
        return 0;
    }
    double utilization_pct = (gpu->dram_read_bw_gbps / gpu->dram_max_bw_gbps) * 100.0;
    return filter_pipeline_update(&sm->vram_filter, utilization_pct);
}

static int check_l2(state_machine *sm, const gpu_metrics *gpu)
{
    if (sm->tier == GPU_TIER_LEGACY || !gpu->l2_hit_rate_available) {
        return 0;
    }
    return filter_pipeline_update(&sm->l2_filter, gpu->l2_hit_rate_pct);
}

static int check_cpu_cache(state_machine *sm, const cpu_metrics *cpu)
{
    return filter_pipeline_update(&sm->cpu_cache_filter, cpu->llc_miss_rate_pct);
}

hardware_state state_machine_evaluate(state_machine *sm, const cpu_metrics *cpu,
                                      const gpu_metrics *gpu)
{
    int thermal = check_thermal(sm, gpu);
    int vram = check_vram(sm, gpu);
    int l2 = check_l2(sm, gpu);
    int cpu_starved = check_cpu_cache(sm, cpu);

    if (thermal) {
        sm->current_state = HW_STATE_GPU_THERMAL_THROTTLED;
    } else if (vram) {
        sm->current_state = HW_STATE_VRAM_SATURATED;
    } else if (l2 && sm->tier != GPU_TIER_LEGACY) {
        sm->current_state = HW_STATE_GPU_L2_THRASHED;
    } else if (cpu_starved) {
        sm->current_state = HW_STATE_CPU_CACHE_STARVED;
    } else {
        sm->current_state = HW_STATE_OPTIMISTIC;
    }

    return sm->current_state;
}

hardware_state state_machine_current(const state_machine *sm)
{
    return sm->current_state;
}
