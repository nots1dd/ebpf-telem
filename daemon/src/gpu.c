#include "gpu.h"

#include "log.h"

#include <nvml.h>
#include <string.h>

static double compute_max_mem_bw_gbps(unsigned int max_mem_clock_mhz,
                                      unsigned int mem_bus_width)
{
    if (max_mem_clock_mhz == 0 || mem_bus_width == 0) {
        return 0.0;
    }
    double effective_width = (double)mem_bus_width / 8.0;
    double transfers_per_sec = (double)max_mem_clock_mhz * 2.0 * 1000000.0;
    return (effective_width * transfers_per_sec) / 1000000000.0;
}

static unsigned int read_clock(nvmlDevice_t device, unsigned int clock_type)
{
    unsigned int clock = 0;
    if (nvmlDeviceGetClock(device, clock_type, NVML_CLOCK_ID_CURRENT, &clock) != NVML_SUCCESS) {
        return 0;
    }
    return clock;
}

static unsigned int read_max_clock(nvmlDevice_t device, unsigned int clock_type)
{
    unsigned int clock = 0;
    if (nvmlDeviceGetMaxClockInfo(device, clock_type, &clock) != NVML_SUCCESS) {
        return 0;
    }
    return clock;
}

static unsigned int read_temp(nvmlDevice_t device)
{
    nvmlTemperature_t temp;
    memset(&temp, 0, sizeof(temp));
    temp.version = nvmlTemperature_v1;
    temp.sensorType = NVML_TEMPERATURE_GPU;
    if (nvmlDeviceGetTemperatureV(device, &temp) != NVML_SUCCESS) {
        return 0;
    }
    return (unsigned int)temp.temperature;
}

static unsigned int read_mem_bus_width(nvmlDevice_t device)
{
    unsigned int width = 0;
    if (nvmlDeviceGetMemoryBusWidth(device, &width) != NVML_SUCCESS) {
        return 0;
    }
    return width;
}

static int is_thermal_throttled(nvmlDevice_t device)
{
    unsigned long long reasons = 0;
    nvmlReturn_t ret;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    ret = nvmlDeviceGetCurrentClocksThrottleReasons(device, &reasons);
#pragma GCC diagnostic pop
    if (ret == NVML_SUCCESS) {
        unsigned long long thermal_bits = nvmlClocksEventReasonSwThermalSlowdown |
                                          nvmlClocksThrottleReasonHwThermalSlowdown;
        return (reasons & thermal_bits) != 0;
    }

    /* Fallback: compare current temperature against the driver's slowdown
     * threshold. This avoids the old clock-ratio heuristic, which flagged
     * idle GPUs as thermally throttled (idle downclocking != throttling). */
    unsigned int slowdown_temp = 0;
    if (nvmlDeviceGetTemperatureThreshold(device, NVML_TEMPERATURE_THRESHOLD_SLOWDOWN,
                                          &slowdown_temp) == NVML_SUCCESS &&
        slowdown_temp > 0) {
        unsigned int temp = read_temp(device);
        return temp >= slowdown_temp;
    }

    return 0;
}

int gpu_detect_tier(unsigned int device_index, gpu_tier *out)
{
    if (nvmlInit_v2() != NVML_SUCCESS) {
        return -1;
    }

    nvmlDevice_t device;
    nvmlReturn_t ret = nvmlDeviceGetHandleByIndex_v2(device_index, &device);

    nvmlDeviceArchitecture_t arch = NVML_DEVICE_ARCH_UNKNOWN;
    if (ret == NVML_SUCCESS) {
        ret = nvmlDeviceGetArchitecture(device, &arch);
    }

    nvmlShutdown();

    if (ret != NVML_SUCCESS) {
        *out = GPU_TIER_LEGACY;
        return 0;
    }

    switch (arch) {
    case NVML_DEVICE_ARCH_HOPPER:
    case NVML_DEVICE_ARCH_BLACKWELL:
    case NVML_DEVICE_ARCH_RUBIN:
        *out = GPU_TIER_DATA_CENTER;
        break;
    case NVML_DEVICE_ARCH_AMPERE:
    case NVML_DEVICE_ARCH_ADA:
        *out = GPU_TIER_MODERN_CONSUMER;
        break;
    default:
        *out = GPU_TIER_LEGACY;
        break;
    }

    return 0;
}

int gpu_monitor_init(gpu_monitor *gm, unsigned int device_index, gpu_tier tier)
{
    memset(gm, 0, sizeof(*gm));
    gm->device_index = device_index;
    gm->tier = tier;

    if (nvmlInit_v2() != NVML_SUCCESS) {
        LOG_WARN("nvmlInit_v2 failed; GPU metrics will read zero");
        return 0;
    }

    nvmlDevice_t device;
    if (nvmlDeviceGetHandleByIndex_v2(device_index, &device) != NVML_SUCCESS) {
        LOG_WARN("nvmlDeviceGetHandleByIndex_v2(%u) failed; GPU metrics will read zero",
                 device_index);
        nvmlShutdown();
        return 0;
    }

    gm->device = device;
    gm->max_sm_clock_mhz = read_max_clock(device, NVML_CLOCK_SM);
    gm->max_mem_clock_mhz = read_max_clock(device, NVML_CLOCK_MEM);
    gm->max_mem_bw_gbps =
        compute_max_mem_bw_gbps(gm->max_mem_clock_mhz, read_mem_bus_width(device));

    LOG_INFO("GPU device %u: max SM clock %u MHz, max mem BW %.1f GB/s", device_index,
             gm->max_sm_clock_mhz, gm->max_mem_bw_gbps);

    if (tier != GPU_TIER_LEGACY) {
        LOG_WARN("CUPTI monitoring is a stub; L2/DRAM states stay inactive until CUPTI PM "
                 "sampling is implemented");
    }

    return 0;
}

void gpu_monitor_destroy(gpu_monitor *gm)
{
    if (gm->device != NULL) {
        nvmlShutdown();
    }
    gm->device = NULL;
}

int gpu_monitor_poll(gpu_monitor *gm, gpu_metrics *out)
{
    memset(out, 0, sizeof(*out));

    if (gm->device == NULL) {
        return 0;
    }

    unsigned int sm_clock = read_clock(gm->device, NVML_CLOCK_SM);

    out->l2_hit_rate_available = 0;
    out->dram_read_bw_available = 0;
    out->dram_max_bw_gbps = gm->max_mem_bw_gbps;
    out->sm_clock_mhz = sm_clock;
    out->max_sm_clock_mhz = gm->max_sm_clock_mhz;
    out->temp_c = read_temp(gm->device);
    out->is_throttled = is_thermal_throttled(gm->device);

    return 0;
}
