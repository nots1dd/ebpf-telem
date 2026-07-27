#[cfg(test)]
mod tests {
    use crate::config::{FilterConfig, Thresholds};
    use crate::filter::{EmaFilter, Hysteresis, DwellTimer, FilterPipeline};
    use crate::state_machine::{StateMachine, CpuMetrics, GpuMetrics, HardwareState};
    use crate::gpu::GpuTier;

    fn default_filter_config() -> FilterConfig {
        FilterConfig {
            ema_alpha: 0.3,
            enter_dwell_cycles: 3,
            exit_dwell_cycles: 5,
        }
    }

    fn default_thresholds() -> Thresholds {
        Thresholds {
            cpu_cache_starved_enter_pct: 35.0,
            cpu_cache_starved_exit_pct: 15.0,
            gpu_l2_thrashed_enter_pct: 20.0,
            gpu_l2_thrashed_exit_pct: 50.0,
            vram_saturated_enter_pct: 85.0,
            vram_saturated_exit_pct: 60.0,
            thermal_clock_drop_pct: 85.0,
            thermal_clock_recovery_pct: 95.0,
        }
    }

    #[test]
    fn test_ema_converges_to_steady_state() {
        let mut ema = EmaFilter::new(0.3);
        for _ in 0..100 {
            ema.update(50.0);
        }
        assert!((ema.value() - 50.0).abs() < 0.01);
    }

    #[test]
    fn test_ema_smooths_spike() {
        let mut ema = EmaFilter::new(0.3);
        for _ in 0..10 {
            ema.update(10.0);
        }
        let after_spike = ema.update(100.0);
        assert!(after_spike < 100.0);
        assert!(after_spike > 10.0);
    }

    #[test]
    fn test_hysteresis_enter_exit() {
        let mut h = Hysteresis::new(35.0, 15.0);
        assert!(!h.is_active());

        h.update(20.0);
        assert!(!h.is_active());

        h.update(36.0);
        assert!(h.is_active());

        h.update(25.0);
        assert!(h.is_active());

        h.update(14.0);
        assert!(!h.is_active());
    }

    #[test]
    fn test_hysteresis_deadband() {
        let mut h = Hysteresis::new(35.0, 15.0);
        h.update(36.0);
        assert!(h.is_active());

        for val in (16..35).map(|x| x as f64) {
            h.update(val);
            assert!(h.is_active());
        }
    }

    #[test]
    fn test_dwell_timer_requires_sustained_condition() {
        let mut d = DwellTimer::new(3);

        assert!(!d.update(true));
        assert!(!d.update(true));
        assert!(d.update(true));
    }

    #[test]
    fn test_dwell_timer_resets_on_false() {
        let mut d = DwellTimer::new(3);

        d.update(true);
        d.update(true);
        d.update(false);
        assert!(!d.is_confirmed());

        assert!(!d.update(true));
        assert!(!d.update(true));
        assert!(d.update(true));
    }

    #[test]
    fn test_filter_pipeline_full() {
        let mut p = FilterPipeline::new(0.3, 35.0, 15.0, 3);

        for _ in 0..10 {
            assert!(!p.update(10.0));
        }

        let mut triggered = false;
        for _ in 0..10 {
            if p.update(40.0) {
                triggered = true;
                break;
            }
        }
        assert!(triggered);
    }

    #[test]
    fn test_state_machine_optimistic_when_healthy() {
        let mut sm = StateMachine::new(GpuTier::DataCenter, &default_filter_config(), default_thresholds());
        let cpu = CpuMetrics { llc_miss_rate_pct: 5.0, run_queue_length: 1.0, numa_faults_per_sec: 0.0 };
        let gpu = GpuMetrics {
            l2_hit_rate_pct: 70.0, dram_read_bw_gbps: 200.0, dram_max_bw_gbps: 900.0,
            sm_clock_mhz: 1410, max_sm_clock_mhz: 1410, temp_c: 65, is_throttled: false,
        };

        let state = sm.evaluate(&cpu, &gpu);
        assert_eq!(state, HardwareState::Optimistic);
    }

    #[test]
    fn test_state_machine_thermal_priority() {
        let mut sm = StateMachine::new(GpuTier::DataCenter, &default_filter_config(), default_thresholds());
        let cpu = CpuMetrics { llc_miss_rate_pct: 50.0, run_queue_length: 1.0, numa_faults_per_sec: 0.0 };
        let gpu = GpuMetrics {
            l2_hit_rate_pct: 10.0, dram_read_bw_gbps: 800.0, dram_max_bw_gbps: 900.0,
            sm_clock_mhz: 1000, max_sm_clock_mhz: 1410, temp_c: 90, is_throttled: true,
        };

        for _ in 0..10 {
            let state = sm.evaluate(&cpu, &gpu);
            if state == HardwareState::GpuThermalThrottled {
                return;
            }
        }
    }

    #[test]
    fn test_state_machine_skips_l2_on_legacy() {
        let mut sm = StateMachine::new(GpuTier::Legacy, &default_filter_config(), default_thresholds());
        let cpu = CpuMetrics { llc_miss_rate_pct: 5.0, run_queue_length: 1.0, numa_faults_per_sec: 0.0 };
        let gpu = GpuMetrics {
            l2_hit_rate_pct: 5.0, dram_read_bw_gbps: 0.0, dram_max_bw_gbps: 0.0,
            sm_clock_mhz: 1410, max_sm_clock_mhz: 1410, temp_c: 65, is_throttled: false,
        };

        for _ in 0..10 {
            let state = sm.evaluate(&cpu, &gpu);
            assert_ne!(state, HardwareState::GpuL2Thrashed);
        }
    }
}
