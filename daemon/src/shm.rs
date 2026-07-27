use crate::state_machine::HardwareState;
use anyhow::{Context, Result};
use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};

pub struct ShmWriter {
    file: std::fs::File,
}

impl ShmWriter {
    pub fn open(path: &str) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(path)
            .with_context(|| format!("Failed to open shared memory at {}", path))?;

        file.set_len(1)?;

        Ok(Self { file })
    }

    pub fn write_state(&mut self, state: HardwareState) -> Result<()> {
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&[state as u8])?;
        self.file.sync_all()?;
        Ok(())
    }
}

pub fn read_state(path: &str) -> Result<HardwareState> {
    let mut file = OpenOptions::new().read(true).open(path)?;
    let mut buf = [0u8; 1];
    std::io::Read::read_exact(&mut file, &mut buf)?;
    match buf[0] {
        0 => Ok(HardwareState::Optimistic),
        1 => Ok(HardwareState::CpuCacheStarved),
        2 => Ok(HardwareState::GpuL2Thrashed),
        3 => Ok(HardwareState::VramSaturated),
        4 => Ok(HardwareState::GpuThermalThrottled),
        _ => Ok(HardwareState::Optimistic),
    }
}
