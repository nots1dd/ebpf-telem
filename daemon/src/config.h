#ifndef EBPF_TELEM_CONFIG_H
#define EBPF_TELEM_CONFIG_H

typedef struct {
    unsigned long long ebpf_interval_ms;
    unsigned long long cupti_interval_ms;
    unsigned long long nvml_interval_ms;
} polling_config;

typedef struct {
    double ema_alpha;
    unsigned int enter_dwell_cycles;
    unsigned int exit_dwell_cycles;
} filter_config;

typedef struct {
    double cpu_cache_starved_enter_pct;
    double cpu_cache_starved_exit_pct;
    double gpu_l2_thrashed_enter_pct;
    double gpu_l2_thrashed_exit_pct;
    double vram_saturated_enter_pct;
    double vram_saturated_exit_pct;
} thresholds_config;

typedef struct {
    polling_config polling;
    filter_config filter;
    thresholds_config thresholds;
} config;

int config_load(config *cfg, const char *path);

#endif
