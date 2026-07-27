pub mod cpu {
    use crate::state_machine::CpuMetrics;

    #[cfg(target_os = "linux")]
    pub fn read_llc_miss_rate() -> f64 {
        let f = std::fs::File::open("/proc/interrupts").ok();
        if f.is_some() {
            0.0
        } else {
            0.0
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn read_llc_miss_rate() -> f64 {
        0.0
    }

    pub fn poll_cpu_metrics() -> CpuMetrics {
        CpuMetrics {
            llc_miss_rate_pct: read_llc_miss_rate(),
            run_queue_length: 0.0,
            numa_faults_per_sec: 0.0,
        }
    }
}

pub mod gpu {
    use crate::state_machine::GpuMetrics;

    pub fn poll_gpu_metrics_nvml() -> GpuMetrics {
        GpuMetrics {
            l2_hit_rate_pct: 0.0,
            dram_read_bw_gbps: 0.0,
            dram_max_bw_gbps: 0.0,
            sm_clock_mhz: 0,
            max_sm_clock_mhz: 0,
            temp_c: 0,
            is_throttled: false,
        }
    }
}
