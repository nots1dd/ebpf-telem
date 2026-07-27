use anyhow::Result;

pub struct CuptiMetrics {
    pub l2_hit_rate: f64,
    pub dram_read_bw_gbps: f64,
    pub dram_utilization_pct: f64,
}

pub struct CuptiMonitor {
    device_index: u32,
}

impl CuptiMonitor {
    pub fn new(device_index: u32) -> Result<Self> {
        Ok(Self { device_index })
    }

    pub fn poll(&mut self) -> Result<CuptiMetrics> {
        let _ = self.device_index;
        Ok(CuptiMetrics {
            l2_hit_rate: 0.0,
            dram_read_bw_gbps: 0.0,
            dram_utilization_pct: 0.0,
        })
    }
}
