#include <string.h>

#include "state_machine.h"
#include "test.h"

static filter_config default_filter_config(void)
{
    filter_config c;
    c.ema_alpha = 0.3;
    c.enter_dwell_cycles = 3;
    c.exit_dwell_cycles = 5;
    return c;
}

static thresholds_config default_thresholds(void)
{
    thresholds_config t;
    t.cpu_cache_starved_enter_pct = 35.0;
    t.cpu_cache_starved_exit_pct = 15.0;
    t.gpu_l2_thrashed_enter_pct = 20.0;
    t.gpu_l2_thrashed_exit_pct = 50.0;
    t.vram_saturated_enter_pct = 85.0;
    t.vram_saturated_exit_pct = 60.0;
    return t;
}

static cpu_metrics healthy_cpu(void)
{
    cpu_metrics c;
    c.llc_miss_rate_pct = 5.0;
    c.run_queue_length = 1.0;
    c.numa_faults_per_sec = 0.0;
    return c;
}

static gpu_metrics healthy_gpu(void)
{
    gpu_metrics g;
    memset(&g, 0, sizeof(g));
    g.l2_hit_rate_available = 1;
    g.l2_hit_rate_pct = 70.0;
    g.dram_read_bw_available = 1;
    g.dram_read_bw_gbps = 200.0;
    g.dram_max_bw_gbps = 900.0;
    g.sm_clock_mhz = 1410;
    g.max_sm_clock_mhz = 1410;
    g.temp_c = 65;
    g.is_throttled = 0;
    return g;
}

static void test_state_machine_optimistic_when_healthy(void)
{
    state_machine sm;
    filter_config fc = default_filter_config();
    thresholds_config tc = default_thresholds();
    state_machine_init(&sm, GPU_TIER_DATA_CENTER, &fc,
                       &tc);

    cpu_metrics cpu = healthy_cpu();
    gpu_metrics gpu = healthy_gpu();
    CHECK(state_machine_evaluate(&sm, &cpu, &gpu) == HW_STATE_OPTIMISTIC);
}

static void test_state_machine_thermal_priority(void)
{
    state_machine sm;
    filter_config fc = default_filter_config();
    thresholds_config tc = default_thresholds();
    state_machine_init(&sm, GPU_TIER_DATA_CENTER, &fc,
                       &tc);

    cpu_metrics cpu = healthy_cpu();
    cpu.llc_miss_rate_pct = 50.0;
    gpu_metrics gpu = healthy_gpu();
    gpu.l2_hit_rate_pct = 10.0;
    gpu.dram_read_bw_gbps = 800.0;
    gpu.sm_clock_mhz = 1000;
    gpu.max_sm_clock_mhz = 1410;
    gpu.temp_c = 90;
    gpu.is_throttled = 1;

    int seen = 0;
    for (int i = 0; i < 10; i++) {
        if (state_machine_evaluate(&sm, &cpu, &gpu) == HW_STATE_GPU_THERMAL_THROTTLED) {
            seen = 1;
            break;
        }
    }
    CHECK(seen);
}

static void test_state_machine_priority_order(void)
{
    state_machine sm;
    filter_config fc = default_filter_config();
    thresholds_config tc = default_thresholds();
    state_machine_init(&sm, GPU_TIER_DATA_CENTER, &fc,
                       &tc);

    cpu_metrics cpu = healthy_cpu();
    cpu.llc_miss_rate_pct = 50.0;
    gpu_metrics gpu = healthy_gpu();
    gpu.l2_hit_rate_available = 1;
    gpu.l2_hit_rate_pct = 10.0;
    gpu.dram_read_bw_available = 1;
    gpu.dram_read_bw_gbps = 850.0;
    gpu.dram_max_bw_gbps = 900.0;
    gpu.sm_clock_mhz = 1000;
    gpu.max_sm_clock_mhz = 1410;
    gpu.temp_c = 90;
    gpu.is_throttled = 1;

    for (int i = 0; i < 10; i++) {
        if (state_machine_evaluate(&sm, &cpu, &gpu) == HW_STATE_GPU_THERMAL_THROTTLED) {
            break;
        }
    }
    CHECK(state_machine_current(&sm) == HW_STATE_GPU_THERMAL_THROTTLED);

    gpu_metrics gpu_ok_thermal = gpu;
    gpu_ok_thermal.sm_clock_mhz = 1400;
    gpu_ok_thermal.temp_c = 60;
    gpu_ok_thermal.is_throttled = 0;
    for (int i = 0; i < 10; i++) {
        state_machine_evaluate(&sm, &cpu, &gpu_ok_thermal);
    }
    CHECK(state_machine_current(&sm) == HW_STATE_VRAM_SATURATED);

    gpu_metrics gpu_ok_vram = gpu_ok_thermal;
    gpu_ok_vram.dram_read_bw_gbps = 400.0;
    for (int i = 0; i < 10; i++) {
        state_machine_evaluate(&sm, &cpu, &gpu_ok_vram);
    }
    CHECK(state_machine_current(&sm) == HW_STATE_GPU_L2_THRASHED);

    gpu_metrics gpu_ok_l2 = gpu_ok_vram;
    gpu_ok_l2.l2_hit_rate_pct = 70.0;
    for (int i = 0; i < 10; i++) {
        state_machine_evaluate(&sm, &cpu, &gpu_ok_l2);
    }
    CHECK(state_machine_current(&sm) == HW_STATE_CPU_CACHE_STARVED);

    cpu_metrics cpu_ok = cpu;
    cpu_ok.llc_miss_rate_pct = 5.0;
    for (int i = 0; i < 10; i++) {
        state_machine_evaluate(&sm, &cpu_ok, &gpu_ok_l2);
    }
    CHECK(state_machine_current(&sm) == HW_STATE_OPTIMISTIC);
}

static void test_state_machine_cupti_none_skips_l2_and_vram(void)
{
    state_machine sm;
    filter_config fc = default_filter_config();
    thresholds_config tc = default_thresholds();
    state_machine_init(&sm, GPU_TIER_DATA_CENTER, &fc,
                       &tc);

    cpu_metrics cpu = healthy_cpu();
    cpu.llc_miss_rate_pct = 50.0;
    gpu_metrics gpu = healthy_gpu();
    gpu.l2_hit_rate_available = 0;
    gpu.dram_read_bw_available = 0;
    gpu.sm_clock_mhz = 1000;
    gpu.max_sm_clock_mhz = 1410;
    gpu.temp_c = 90;
    gpu.is_throttled = 1;

    for (int i = 0; i < 10; i++) {
        state_machine_evaluate(&sm, &cpu, &gpu);
    }
    CHECK(state_machine_current(&sm) == HW_STATE_GPU_THERMAL_THROTTLED);

    gpu_metrics gpu_ok = gpu;
    gpu_ok.sm_clock_mhz = 1400;
    gpu_ok.temp_c = 60;
    gpu_ok.is_throttled = 0;
    for (int i = 0; i < 10; i++) {
        state_machine_evaluate(&sm, &cpu, &gpu_ok);
    }
    CHECK(state_machine_current(&sm) == HW_STATE_CPU_CACHE_STARVED);
}

static void test_state_machine_skips_l2_on_legacy(void)
{
    state_machine sm;
    filter_config fc = default_filter_config();
    thresholds_config tc = default_thresholds();
    state_machine_init(&sm, GPU_TIER_LEGACY, &fc,
                       &tc);

    cpu_metrics cpu = healthy_cpu();
    gpu_metrics gpu = healthy_gpu();
    gpu.l2_hit_rate_available = 1;
    gpu.l2_hit_rate_pct = 5.0;
    gpu.dram_read_bw_available = 1;
    gpu.dram_read_bw_gbps = 0.0;
    gpu.dram_max_bw_gbps = 0.0;

    for (int i = 0; i < 10; i++) {
        hardware_state s = state_machine_evaluate(&sm, &cpu, &gpu);
        CHECK(s != HW_STATE_GPU_L2_THRASHED);
        CHECK(s != HW_STATE_VRAM_SATURATED);
    }
}

int main(void)
{
    RUN_TEST(test_state_machine_optimistic_when_healthy);
    RUN_TEST(test_state_machine_thermal_priority);
    RUN_TEST(test_state_machine_priority_order);
    RUN_TEST(test_state_machine_cupti_none_skips_l2_and_vram);
    RUN_TEST(test_state_machine_skips_l2_on_legacy);
    return g_failures == 0 ? 0 : 1;
}
