mod config;
mod ebpf;
mod filter;
mod gpu;
mod shm;
mod state_machine;
mod telemetry;
mod tests;

use anyhow::Result;
use clap::Parser;
use log::info;
use std::thread;
use std::time::Duration;

#[derive(Parser)]
#[command(name = "ebpf-telem-daemon")]
#[command(about = "Unified Telemetry Daemon for Adaptive LLM Inference")]
struct Cli {
    #[arg(short, long, default_value = "/dev/shm/ebpf-telem-state")]
    shm_path: String,

    #[arg(short, long, default_value = "0")]
    gpu_index: u32,

    #[arg(short, long, default_value = "config.toml")]
    config: String,
}

fn main() -> Result<()> {
    env_logger::init();
    let cli = Cli::parse();

    info!("Starting eBPF Telemetry Daemon");
    info!("GPU index: {}, SHM path: {}", cli.gpu_index, cli.shm_path);

    let cfg = config::load(&cli.config)?;

    let tier = gpu::detect_tier(cli.gpu_index)?;
    info!("Detected GPU tier: {:?}", tier);

    let mut shm = shm::ShmWriter::open(&cli.shm_path)?;

    let mut ebpf_ctx = ebpf::CpuMonitor::new(&cfg)?;

    let mut gpu_ctx = gpu::GpuMonitor::new(cli.gpu_index, tier, &cfg)?;

    let mut state_machine = state_machine::StateMachine::new(tier, &cfg.filter, cfg.thresholds);

    let poll_interval = Duration::from_millis(cfg.polling.ebpf_interval_ms);
    info!("Entering main polling loop (interval: {:?})", poll_interval);

    loop {
        let cpu_metrics = ebpf_ctx.poll()?;
        let gpu_metrics = gpu_ctx.poll()?;

        let unified_state = state_machine.evaluate(&cpu_metrics, &gpu_metrics);

        shm.write_state(unified_state)?;

        thread::sleep(poll_interval);
    }
}
