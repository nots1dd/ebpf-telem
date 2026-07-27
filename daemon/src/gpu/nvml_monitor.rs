use super::nvml_ffi;
use super::nvml_ffi::{NvmlDevice, NvmlGuard};
use anyhow::Result;

pub struct NvmlMetrics {
    pub sm_clock_mhz: u32,
    pub max_sm_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub max_mem_clock_mhz: u32,
    pub temp_c: u32,
    pub is_throttled: bool,
    pub throttle_reasons: u64,
    pub mem_bus_width: u32,
}

pub struct NvmlMonitor {
    _guard: NvmlGuard,
    device: NvmlDevice,
    device_index: u32,
    max_sm_clock_mhz: u32,
    max_mem_clock_mhz: u32,
    max_mem_bw_gbps: f64,
}

impl NvmlMonitor {
    pub fn new(device_index: u32) -> Result<Self> {
        let _guard = NvmlGuard::init()?;

        let mut device: NvmlDevice = std::ptr::null_mut();
        let ret = unsafe {
            nvml_ffi::nvmlDeviceGetHandleByIndex_v2(device_index, &mut device)
        };
        nvml_ffi::check_nvml(ret, "nvmlDeviceGetHandleByIndex_v2")?;

        let max_sm = Self::read_max_clock(device, nvml_ffi::NVML_CLOCK_SM)?;
        let max_mem = Self::read_max_clock(device, nvml_ffi::NVML_CLOCK_MEM)?;
        let mem_bus_width = Self::read_mem_bus_width(device);

        let max_mem_bw_gbps = compute_max_mem_bw_gbps(max_mem, mem_bus_width);

        Ok(Self {
            _guard,
            device,
            device_index,
            max_sm_clock_mhz: max_sm,
            max_mem_clock_mhz: max_mem,
            max_mem_bw_gbps,
        })
    }

    pub fn poll(&mut self) -> Result<NvmlMetrics> {
        let sm_clock = Self::read_clock(self.device, nvml_ffi::NVML_CLOCK_SM)?;
        let mem_clock = Self::read_clock(self.device, nvml_ffi::NVML_CLOCK_MEM)?;
        let temp = Self::read_temp(self.device)?;

        let is_throttled = if self.max_sm_clock_mhz > 0 {
            (sm_clock as f64 / self.max_sm_clock_mhz as f64) < 0.85
        } else {
            false
        };

        Ok(NvmlMetrics {
            sm_clock_mhz: sm_clock,
            max_sm_clock_mhz: self.max_sm_clock_mhz,
            mem_clock_mhz: mem_clock,
            max_mem_clock_mhz: self.max_mem_clock_mhz,
            temp_c: temp,
            is_throttled,
            throttle_reasons: 0,
            mem_bus_width: Self::read_mem_bus_width(self.device),
        })
    }

    pub fn max_mem_bw_gbps(&self) -> f64 {
        self.max_mem_bw_gbps
    }

    fn read_clock(device: NvmlDevice, clock_type: u32) -> Result<u32> {
        let mut clock: u32 = 0;
        let ret = unsafe {
            nvml_ffi::nvmlDeviceGetClock(
                device,
                clock_type,
                nvml_ffi::NVML_CLOCK_ID_CURRENT,
                &mut clock,
            )
        };
        if ret != nvml_ffi::NVML_SUCCESS {
            Ok(0)
        } else {
            Ok(clock)
        }
    }

    fn read_max_clock(device: NvmlDevice, clock_type: u32) -> Result<u32> {
        let mut clock: u32 = 0;
        let ret = unsafe { nvml_ffi::nvmlDeviceGetMaxClockInfo(device, clock_type, &mut clock) };
        nvml_ffi::check_nvml(ret, "nvmlDeviceGetMaxClockInfo")?;
        Ok(clock)
    }

    fn read_temp(device: NvmlDevice) -> Result<u32> {
        let mut temp: u32 = 0;
        let ret = unsafe {
            nvml_ffi::nvmlDeviceGetTemperature(device, nvml_ffi::NVML_TEMPERATURE_GPU, &mut temp)
        };
        if ret != nvml_ffi::NVML_SUCCESS {
            Ok(0)
        } else {
            Ok(temp)
        }
    }

    fn read_mem_bus_width(device: NvmlDevice) -> u32 {
        let mut bus_width: u32 = 0;
        let ret = unsafe { nvml_ffi::nvmlDeviceGetMemoryBusWidth(device, &mut bus_width) };
        if ret != nvml_ffi::NVML_SUCCESS {
            0
        } else {
            bus_width
        }
    }
}

fn compute_max_mem_bw_gbps(max_mem_clock_mhz: u32, mem_bus_width: u32) -> f64 {
    if max_mem_clock_mhz == 0 || mem_bus_width == 0 {
        return 0.0;
    }
    let effective_width = mem_bus_width as f64 / 8.0;
    let transfers_per_sec = max_mem_clock_mhz as f64 * 1_000_000.0;
    (effective_width * transfers_per_sec) / 1_000_000_000.0
}
