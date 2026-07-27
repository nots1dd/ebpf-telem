use anyhow::Result;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct Config {
    pub polling: PollingConfig,
    pub filter: FilterConfig,
    pub thresholds: Thresholds,
}

#[derive(Debug, Deserialize)]
pub struct PollingConfig {
    pub ebpf_interval_ms: u64,
    pub cupti_interval_ms: u64,
    pub nvml_interval_ms: u64,
}

#[derive(Debug, Deserialize)]
pub struct FilterConfig {
    pub ema_alpha: f64,
    pub enter_dwell_cycles: u32,
    pub exit_dwell_cycles: u32,
}

#[derive(Debug, Deserialize)]
pub struct Thresholds {
    pub cpu_cache_starved_enter_pct: f64,
    pub cpu_cache_starved_exit_pct: f64,
    pub gpu_l2_thrashed_enter_pct: f64,
    pub gpu_l2_thrashed_exit_pct: f64,
    pub vram_saturated_enter_pct: f64,
    pub vram_saturated_exit_pct: f64,
    pub thermal_clock_drop_pct: f64,
    pub thermal_clock_recovery_pct: f64,
}

pub fn load(path: &str) -> Result<Config> {
    let content = std::fs::read_to_string(path)?;
    let cfg: Config = toml::from_str(&content)?;
    Ok(cfg)
}
