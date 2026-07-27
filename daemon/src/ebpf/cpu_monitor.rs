use crate::config::Config;
use crate::state_machine::CpuMetrics;
use anyhow::{Context, Result};
use log::{info, warn};

const EBPF_BYTES: &[u8] = include_bytes!("../../../ebpf/cpu_cache_monitor.o");

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
struct CpuCounters {
    cache_refs: u64,
    cache_misses: u64,
    sched_switches: u64,
}

unsafe impl aya::Pod for CpuCounters {}

enum Backend {
    Ebpf {
        _bpf: aya::Ebpf,
        counters: aya::maps::PerCpuArray<aya::maps::MapData, CpuCounters>,
        prev: CpuCounters,
    },
    Sysfs {
        prev_refs: u64,
        prev_misses: u64,
    },
}

pub struct CpuMonitor {
    backend: Backend,
}

impl CpuMonitor {
    pub fn new(_cfg: &Config) -> Result<Self> {
        match Self::try_ebpf() {
            Ok(m) => Ok(m),
            Err(e) => {
                warn!("eBPF unavailable ({}), falling back to sysfs counters", e);
                Ok(Self {
                    backend: Backend::Sysfs {
                        prev_refs: 0,
                        prev_misses: 0,
                    },
                })
            }
        }
    }

    fn try_ebpf() -> Result<Self> {
        let mut bpf = aya::Ebpf::load(EBPF_BYTES)
            .context("failed to load eBPF program")?;

        Self::attach_programs(&mut bpf)?;

        let counters = aya::maps::PerCpuArray::try_from(
            bpf.take_map("cpu_counters").context("map cpu_counters not found")?,
        )
        .context("failed to create typed PerCpuArray")?;

        let nr_cpus = aya::util::nr_cpus().map_err(|e| anyhow::anyhow!("failed to get nr_cpus: {}", e.1))?;
        info!("eBPF loaded — {} CPUs, perf events attached", nr_cpus);

        Ok(Self {
            backend: Backend::Ebpf {
                _bpf: bpf,
                counters,
                prev: CpuCounters::default(),
            },
        })
    }

    fn attach_programs(bpf: &mut aya::Ebpf) -> Result<()> {
        use aya::programs::perf_event::{
            HwCacheEvent, HwCacheOp, HwCacheResult, PerfEventConfig, PerfEventScope, SamplePolicy,
        };
        use aya::programs::{PerfEvent, TracePoint};

        let nr_cpus = aya::util::nr_cpus()
            .map(|n| n as u32)
            .map_err(|e| anyhow::anyhow!("failed to get nr_cpus: {}", e.1))?;

        for (name, prog) in bpf.programs_mut() {
            match name {
                "handle_cache_ref" => {
                    let p: &mut PerfEvent = prog.try_into().context("downcast handle_cache_ref")?;
                    p.load().context("load handle_cache_ref")?;
                    for cpu in 0..nr_cpus {
                        p.attach(
                            PerfEventConfig::HwCache {
                                event: HwCacheEvent::Ll,
                                operation: HwCacheOp::Read,
                                result: HwCacheResult::Access,
                            },
                            PerfEventScope::AllProcessesOneCpu { cpu },
                            SamplePolicy::Period(1),
                            true,
                        )
                        .with_context(|| format!("attach handle_cache_ref cpu {}", cpu))?;
                    }
                    info!("attached handle_cache_ref to LLC cache-ref on all CPUs");
                }
                "handle_cache_miss" => {
                    let p: &mut PerfEvent = prog.try_into().context("downcast handle_cache_miss")?;
                    p.load().context("load handle_cache_miss")?;
                    for cpu in 0..nr_cpus {
                        p.attach(
                            PerfEventConfig::HwCache {
                                event: HwCacheEvent::Ll,
                                operation: HwCacheOp::Read,
                                result: HwCacheResult::Miss,
                            },
                            PerfEventScope::AllProcessesOneCpu { cpu },
                            SamplePolicy::Period(1),
                            true,
                        )
                        .with_context(|| format!("attach handle_cache_miss cpu {}", cpu))?;
                    }
                    info!("attached handle_cache_miss to LLC cache-miss on all CPUs");
                }
                "handle_sched_switch" => {
                    let p: &mut TracePoint = prog.try_into().context("downcast handle_sched_switch")?;
                    p.load().context("load handle_sched_switch")?;
                    p.attach("sched", "sched_switch")
                        .context("attach sched:sched_switch")?;
                    info!("attached handle_sched_switch to sched:sched_switch");
                }
                other => {
                    warn!("unknown eBPF program: {}, skipping", other);
                }
            }
        }

        Ok(())
    }

    pub fn poll(&mut self) -> Result<CpuMetrics> {
        match &mut self.backend {
            Backend::Ebpf { counters, prev, .. } => {
                let per_cpu = counters
                    .get(&0u32, 0)
                    .context("failed to read cpu_counters map")?;

                let mut current = CpuCounters::default();
                for cpu_val in per_cpu.iter() {
                    current.cache_refs += cpu_val.cache_refs;
                    current.cache_misses += cpu_val.cache_misses;
                    current.sched_switches += cpu_val.sched_switches;
                }

                let delta_refs = current.cache_refs.saturating_sub(prev.cache_refs);
                let delta_misses = current.cache_misses.saturating_sub(prev.cache_misses);
                let llc_miss_rate = if delta_refs > 0 {
                    (delta_misses as f64 / delta_refs as f64) * 100.0
                } else {
                    0.0
                };
                *prev = current;

                Ok(CpuMetrics {
                    llc_miss_rate_pct: llc_miss_rate,
                    run_queue_length: read_run_queue_length(),
                    numa_faults_per_sec: read_numa_faults(),
                })
            }
            Backend::Sysfs { prev_refs, prev_misses } => {
                let (refs, misses) = read_perf_cache_counters()?;
                let delta_refs = refs.saturating_sub(*prev_refs);
                let delta_misses = misses.saturating_sub(*prev_misses);
                let llc_miss_rate = if delta_refs > 0 {
                    (delta_misses as f64 / delta_refs as f64) * 100.0
                } else {
                    0.0
                };
                *prev_refs = refs;
                *prev_misses = misses;

                Ok(CpuMetrics {
                    llc_miss_rate_pct: llc_miss_rate,
                    run_queue_length: read_run_queue_length(),
                    numa_faults_per_sec: read_numa_faults(),
                })
            }
        }
    }
}

fn read_perf_cache_counters() -> Result<(u64, u64)> {
    let mut refs: u64 = 0;
    let mut misses: u64 = 0;

    if let Ok(f) = std::fs::File::open("/sys/bus/event_source/devices/cpu/events/cache-references") {
        let reader = std::io::BufReader::new(f);
        use std::io::BufRead;
        for line in reader.lines().flatten() {
            if let Some(val) = line.strip_prefix("event=") {
                if let Ok(v) = val.parse::<u64>() {
                    refs = v;
                }
            }
        }
    }

    if let Ok(f) = std::fs::File::open("/sys/bus/event_source/devices/cpu/events/cache-misses") {
        let reader = std::io::BufReader::new(f);
        use std::io::BufRead;
        for line in reader.lines().flatten() {
            if let Some(val) = line.strip_prefix("event=") {
                if let Ok(v) = val.parse::<u64>() {
                    misses = v;
                }
            }
        }
    }

    Ok((refs, misses))
}

fn read_run_queue_length() -> f64 {
    if let Ok(f) = std::fs::File::open("/proc/stat") {
        let reader = std::io::BufReader::new(f);
        use std::io::BufRead;
        for line in reader.lines().flatten() {
            if line.starts_with("procs_running") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    return parts[1].parse::<f64>().unwrap_or(0.0);
                }
            }
        }
    }
    0.0
}

fn read_numa_faults() -> f64 {
    if let Ok(f) = std::fs::File::open("/proc/vmstat") {
        let reader = std::io::BufReader::new(f);
        use std::io::BufRead;
        for line in reader.lines().flatten() {
            if line.starts_with("numa_fault") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    return parts[1].parse::<f64>().unwrap_or(0.0);
                }
            }
        }
    }
    0.0
}
