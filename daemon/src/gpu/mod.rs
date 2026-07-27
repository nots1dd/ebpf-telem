use anyhow::Result;

pub mod cupti_monitor;
pub mod nvml_ffi;
pub mod nvml_monitor;

pub use cupti_monitor::CuptiMonitor;
pub use nvml_monitor::NvmlMonitor;

use nvml_ffi::NvmlGuard;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GpuTier {
    DataCenter,
    ModernConsumer,
    Legacy,
}

pub fn detect_tier(gpu_index: u32) -> Result<GpuTier> {
    let _guard = NvmlGuard::init()?;

    let mut device: nvml_ffi::NvmlDevice = std::ptr::null_mut();
    let ret = unsafe {
        nvml_ffi::nvmlDeviceGetHandleByIndex_v2(gpu_index, &mut device)
    };
    nvml_ffi::check_nvml(ret, "nvmlDeviceGetHandleByIndex_v2")?;

    let mut arch: u32 = 0;
    let ret = unsafe { nvml_ffi::nvmlDeviceGetArchitecture(device, &mut arch) };
    if ret != nvml_ffi::NVML_SUCCESS {
        return Ok(GpuTier::Legacy);
    }

    let tier = match arch {
        nvml_ffi::NVML_DEVICE_ARCH_HOPPER
        | nvml_ffi::NVML_DEVICE_ARCH_BLACKWELL
        | nvml_ffi::NVML_DEVICE_ARCH_RUBIN => GpuTier::DataCenter,

        nvml_ffi::NVML_DEVICE_ARCH_AMPERE
        | nvml_ffi::NVML_DEVICE_ARCH_ADA => GpuTier::ModernConsumer,

        _ => GpuTier::Legacy,
    };

    Ok(tier)
}

pub struct GpuMonitor {
    tier: GpuTier,
    nvml: NvmlMonitor,
    cupti: Option<CuptiMonitor>,
}

impl GpuMonitor {
    pub fn new(gpu_index: u32, tier: GpuTier, _cfg: &crate::config::Config) -> Result<Self> {
        let nvml = NvmlMonitor::new(gpu_index)?;
        let cupti = match tier {
            GpuTier::Legacy => None,
            _ => Some(CuptiMonitor::new(gpu_index)?),
        };
        Ok(Self {
            tier,
            nvml,
            cupti,
        })
    }

    pub fn poll(&mut self) -> Result<crate::state_machine::GpuMetrics> {
        let nvml_metrics = self.nvml.poll()?;
        let cupti_metrics = self.cupti.as_mut().map(|c| c.poll()).transpose()?;

        Ok(crate::state_machine::GpuMetrics {
            l2_hit_rate_pct: cupti_metrics.as_ref().map(|m| m.l2_hit_rate).unwrap_or(0.0),
            dram_read_bw_gbps: cupti_metrics
                .as_ref()
                .map(|m| m.dram_read_bw_gbps)
                .unwrap_or(0.0),
            dram_max_bw_gbps: self.nvml.max_mem_bw_gbps(),
            sm_clock_mhz: nvml_metrics.sm_clock_mhz,
            max_sm_clock_mhz: nvml_metrics.max_sm_clock_mhz,
            temp_c: nvml_metrics.temp_c,
            is_throttled: nvml_metrics.is_throttled,
        })
    }
}
