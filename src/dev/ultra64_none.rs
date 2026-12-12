//! The N64 development board on a host that cannot have one.
//!
//! The board is a bridge to an N64 emulator in another process, over shared
//! memory ([`super::ultra64`] elsewhere). An iOS app has no other process to
//! share with, so [`Ultra64::new`] always fails and the machine runs without
//! the board, as it does when the bridge cannot be set up.

use crate::irq::IrqLine;
use crate::traits::{BusDevice, Device};

pub const GIO_SLOT0_BASE: u32 = 0x1F40_0000;
pub const RAMROM_BASE: u32 = 0x1F50_0000;
pub const RAMROM_SIZE: u32 = 0x10_0000;

/// Never made.
pub enum Ultra64 {}

impl Ultra64 {
    pub fn new(_irq: IrqLine) -> Result<Self, String> {
        Err("the N64 bridge needs a second process, which this host does not allow".into())
    }
}

impl Device for Ultra64 {
    fn step(&self, _cycles: u64) {
        match *self {}
    }

    fn stop(&self) {
        match *self {}
    }

    fn start(&self) {
        match *self {}
    }

    fn is_running(&self) -> bool {
        match *self {}
    }
}

impl BusDevice for Ultra64 {}
