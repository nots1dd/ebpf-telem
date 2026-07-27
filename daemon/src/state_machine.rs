use crate::config::{FilterConfig, Thresholds};
use crate::filter::FilterPipeline;
use crate::gpu::GpuTier;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HardwareState {
    Optimistic = 0,
    CpuCacheStarved = 1,
    GpuL2Thrashed = 2,
    VramSaturated = 3,
    GpuThermalThrottled = 4,
}

pub struct CpuMetrics {
    pub llc_miss_rate_pct: f64,
    pub run_queue_length: f64,
    pub numa_faults_per_sec: f64,
}

pub struct GpuMetrics {
    pub l2_hit_rate_pct: f64,
    pub dram_read_bw_gbps: f64,
    pub dram_max_bw_gbps: f64,
    pub sm_clock_mhz: u32,
    pub max_sm_clock_mhz: u32,
    pub temp_c: u32,
    pub is_throttled: bool,
}

pub struct StateMachine {
    tier: GpuTier,
    cpu_cache_filter: FilterPipeline,
    l2_filter: FilterPipeline,
    vram_filter: FilterPipeline,
    thermal_filter: FilterPipeline,
    current_state: HardwareState,
    config: Thresholds,
}

impl StateMachine {
    pub fn new(tier: GpuTier, filter_cfg: &FilterConfig, thresholds: Thresholds) -> Self {
        let alpha = filter_cfg.ema_alpha;
        let enter_dwell = filter_cfg.enter_dwell_cycles;
        let exit_dwell = filter_cfg.exit_dwell_cycles;
        let _ = exit_dwell;

        Self {
            tier,
            cpu_cache_filter: FilterPipeline::new(
                alpha,
                thresholds.cpu_cache_starved_enter_pct,
                thresholds.cpu_cache_starved_exit_pct,
                enter_dwell,
            ),
            l2_filter: FilterPipeline::new(
                alpha,
                thresholds.gpu_l2_thrashed_enter_pct,
                thresholds.gpu_l2_thrashed_exit_pct,
                enter_dwell,
            ),
            vram_filter: FilterPipeline::new(
                alpha,
                thresholds.vram_saturated_enter_pct,
                thresholds.vram_saturated_exit_pct,
                enter_dwell,
            ),
            thermal_filter: FilterPipeline::new(
                alpha,
                thresholds.thermal_clock_drop_pct,
                thresholds.thermal_clock_recovery_pct,
                enter_dwell,
            ),
            current_state: HardwareState::Optimistic,
            config: thresholds,
        }
    }

    pub fn evaluate(&mut self, cpu: &CpuMetrics, gpu: &GpuMetrics) -> HardwareState {
        let thermal_throttled = self.check_thermal(gpu);
        let vram_saturated = self.check_vram(gpu);
        let l2_thrashed = self.check_l2(gpu);
        let cpu_starved = self.check_cpu_cache(cpu);

        self.current_state = if thermal_throttled {
            HardwareState::GpuThermalThrottled
        } else if vram_saturated {
            HardwareState::VramSaturated
        } else if l2_thrashed && self.tier != GpuTier::Legacy {
            HardwareState::GpuL2Thrashed
        } else if cpu_starved {
            HardwareState::CpuCacheStarved
        } else {
            HardwareState::Optimistic
        };

        self.current_state
    }

    fn check_thermal(&mut self, gpu: &GpuMetrics) -> bool {
        if gpu.sm_clock_mhz == 0 || gpu.max_sm_clock_mhz == 0 {
            return false;
        }
        let clock_pct = (gpu.sm_clock_mhz as f64 / gpu.max_sm_clock_mhz as f64) * 100.0;
        self.thermal_filter.update(clock_pct)
    }

    fn check_vram(&mut self, gpu: &GpuMetrics) -> bool {
        if self.tier == GpuTier::Legacy || gpu.dram_max_bw_gbps == 0.0 {
            return false;
        }
        let utilization_pct = (gpu.dram_read_bw_gbps / gpu.dram_max_bw_gbps) * 100.0;
        self.vram_filter.update(utilization_pct)
    }

    fn check_l2(&mut self, gpu: &GpuMetrics) -> bool {
        if self.tier == GpuTier::Legacy {
            return false;
        }
        self.l2_filter.update(gpu.l2_hit_rate_pct)
    }

    fn check_cpu_cache(&mut self, cpu: &CpuMetrics) -> bool {
        self.cpu_cache_filter.update(cpu.llc_miss_rate_pct)
    }

    pub fn current_state(&self) -> HardwareState {
        self.current_state
    }
}
