//! Test paths: `TempPath` lives in iris-base (its `test-support`); this adds
//! the one helper that needs a machine config.

use std::path::Path;

pub(crate) use iris_base::test_temp::TempPath;

/// Point a machine's NVRAM and EEPROM files into `dir`. A config that leaves
/// them at their defaults writes `nvram.bin` and `nveeprom.bin` into the
/// working directory when the machine stops, which under cargo is the
/// package root.
pub(crate) fn nvram_in(cfg: &mut crate::config::MachineConfig, dir: &Path) {
    cfg.nvram = dir.join("nvram").to_string_lossy().into_owned();
    cfg.nveeprom = dir.join("nveeprom").to_string_lossy().into_owned();
}
