use std::os::raw::{c_char, c_uint};

pub type NvmlReturn = c_uint;
pub type NvmlDevice = *mut std::ffi::c_void;

pub const NVML_SUCCESS: NvmlReturn = 0;

pub const NVML_TEMPERATURE_GPU: c_uint = 0;

pub const NVML_CLOCK_GRAPHICS: c_uint = 0;
pub const NVML_CLOCK_SM: c_uint = 1;
pub const NVML_CLOCK_MEM: c_uint = 2;

pub const NVML_CLOCK_ID_CURRENT: c_uint = 0;

pub const NVML_DEVICE_ARCH_KEPLER: c_uint = 2;
pub const NVML_DEVICE_ARCH_MAXWELL: c_uint = 3;
pub const NVML_DEVICE_ARCH_PASCAL: c_uint = 4;
pub const NVML_DEVICE_ARCH_VOLTA: c_uint = 5;
pub const NVML_DEVICE_ARCH_TURING: c_uint = 6;
pub const NVML_DEVICE_ARCH_AMPERE: c_uint = 7;
pub const NVML_DEVICE_ARCH_ADA: c_uint = 8;
pub const NVML_DEVICE_ARCH_HOPPER: c_uint = 9;
pub const NVML_DEVICE_ARCH_BLACKWELL: c_uint = 10;
pub const NVML_DEVICE_ARCH_RUBIN: c_uint = 13;
pub const NVML_DEVICE_ARCH_UNKNOWN: c_uint = 0xffffffff;

#[link(name = "nvidia-ml")]
extern "C" {
    pub fn nvmlInit_v2() -> NvmlReturn;
    pub fn nvmlShutdown() -> NvmlReturn;
    pub fn nvmlErrorString(result: NvmlReturn) -> *const c_char;
    pub fn nvmlDeviceGetHandleByIndex_v2(index: c_uint, device: *mut NvmlDevice) -> NvmlReturn;
    pub fn nvmlDeviceGetTemperature(
        device: NvmlDevice,
        sensorType: c_uint,
        temp: *mut c_uint,
    ) -> NvmlReturn;
    pub fn nvmlDeviceGetClock(
        device: NvmlDevice,
        clockType: c_uint,
        clockId: c_uint,
        clockMHz: *mut c_uint,
    ) -> NvmlReturn;
    pub fn nvmlDeviceGetMaxClockInfo(device: NvmlDevice, type_: c_uint, clock: *mut c_uint)
        -> NvmlReturn;
    pub fn nvmlDeviceGetArchitecture(
        device: NvmlDevice,
        arch: *mut c_uint,
    ) -> NvmlReturn;
    pub fn nvmlDeviceGetMemoryBusWidth(
        device: NvmlDevice,
        busWidth: *mut c_uint,
    ) -> NvmlReturn;
    pub fn nvmlDeviceGetMaxPcieLinkGeneration(
        device: NvmlDevice,
        maxLinkGen: *mut c_uint,
    ) -> NvmlReturn;
}

pub fn check_nvml(ret: NvmlReturn, op: &str) -> anyhow::Result<()> {
    if ret != NVML_SUCCESS {
        unsafe {
            let msg = nvmlErrorString(ret);
            let cstr = std::ffi::CStr::from_ptr(msg);
            let s = cstr.to_string_lossy();
            anyhow::bail!("{}: NVML error {}", op, s);
        }
    }
    Ok(())
}

pub struct NvmlGuard;

impl NvmlGuard {
    pub fn init() -> anyhow::Result<Self> {
        let ret = unsafe { nvmlInit_v2() };
        check_nvml(ret, "nvmlInit_v2")?;
        Ok(Self)
    }
}

impl Drop for NvmlGuard {
    fn drop(&mut self) {
        unsafe {
            nvmlShutdown();
        }
    }
}
