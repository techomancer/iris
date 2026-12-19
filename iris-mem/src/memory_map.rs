//! Where a machine has memory: its RAM, what aliases RAM, and its boot ROM.
//!
//! Each machine builds one of these when it is constructed, from its own
//! address map and configuration, and hands it to whatever needs to tell
//! memory from everything else: the CPU's undo buffer, the JIT's page table,
//! and the monitor. That code then works on every machine without knowing
//! where any of them keep their RAM.
//!
//! A range says where the memory controller can answer, which is not always
//! what is mapped at this moment. The firmware programs the controller at boot,
//! and until it does, or in a bank it has not filled, an address in a range may
//! have nothing behind it. Asking the bus remains the way to find out.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemKind {
    Ram,
    /// RAM again at a second address, with the same contents.
    Alias,
    Rom,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemRange {
    pub name: &'static str,
    pub kind: MemKind,
    pub base: u64,
    pub size: u64,
}

impl MemRange {
    pub fn new(name: &'static str, kind: MemKind, base: u64, end: u64) -> Self {
        Self { name, kind, base, size: end - base }
    }

    pub fn end(&self) -> u64 {
        self.base + self.size
    }

    pub fn contains(&self, addr: u64) -> bool {
        (self.base..self.end()).contains(&addr)
    }
}

impl fmt::Display for MemRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {:#x}..{:#x}", self.name, self.base, self.end())
    }
}

/// A machine's memory ranges, lowest address first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryMap {
    ranges: Vec<MemRange>,
}

impl MemoryMap {
    /// Panics on overlapping ranges: each machine's list is written by hand,
    /// and an address has to belong to one range.
    pub fn new(mut ranges: Vec<MemRange>) -> Self {
        ranges.sort_by_key(|r| r.base);
        for pair in ranges.windows(2) {
            assert!(pair[0].end() <= pair[1].base, "{} overlaps {}", pair[0], pair[1]);
        }
        Self { ranges }
    }

    pub fn ranges(&self) -> &[MemRange] {
        &self.ranges
    }

    pub fn find(&self, addr: u64) -> Option<&MemRange> {
        self.ranges.iter().find(|r| r.contains(addr))
    }

    pub fn contains(&self, addr: u64) -> bool {
        self.find(addr).is_some()
    }

    /// True for RAM and for its aliases.
    pub fn is_ram(&self, addr: u64) -> bool {
        self.find(addr).is_some_and(|r| r.kind != MemKind::Rom)
    }

    /// The address just past the highest range.
    pub fn end(&self) -> u64 {
        self.ranges.last().map_or(0, MemRange::end)
    }
}

impl fmt::Display for MemoryMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, r) in self.ranges.iter().enumerate() {
            if i != 0 { f.write_str(", ")?; }
            write!(f, "{r}")?;
        }
        Ok(())
    }
}

/// The Indy, Indigo2 and IP28 memory map: what the MC answers with memory.
/// The machine (`ip22_bus`) and the CPU's own default configuration both use it.
pub mod ip22 {
    use super::{MemKind, MemRange, MemoryMap};

    /// Low memory (256 MB at 0x08000000).
    pub const LOMEM_BASE: u32 = 0x08000000;
    pub const LOMEM_END: u32  = 0x18000000;
    /// High memory (256 MB at 0x20000000).
    pub const HIMEM_BASE: u32 = 0x20000000;
    pub const HIMEM_END: u32  = 0x30000000;
    /// PROM (1 MB at 0x1FC00000).
    pub const PROM_BASE: u32 = 0x1FC00000;
    pub const PROM_END: u32  = 0x1FD00000;
    /// Alias (512 KB at 0): the bottom 512 KB of memory is the memory at 0x08000000.
    pub const ALIAS_BASE: u32 = 0x00000000;
    pub const ALIAS_END: u32  = 0x00080000;
    /// Where an IP28 can have RAM: from himem, up to four 512 MB banks.
    pub const IP28_RAM_END: u32 = 0xA000_0000;

    /// Where the MC can answer with memory on an Indy, an Indigo2 or an IP28.
    pub fn memory_map(ip28: bool) -> MemoryMap {
        let range = |name, kind, base: u32, end: u32| MemRange::new(name, kind, base as u64, end as u64);
        let mut ranges = vec![
            range("low alias", MemKind::Alias, ALIAS_BASE, ALIAS_END),
            range("prom", MemKind::Rom, PROM_BASE, PROM_END),
        ];
        if ip28 {
            ranges.push(range("ram", MemKind::Ram, HIMEM_BASE, IP28_RAM_END));
        } else {
            ranges.push(range("lomem", MemKind::Ram, LOMEM_BASE, LOMEM_END));
            ranges.push(range("himem", MemKind::Ram, HIMEM_BASE, HIMEM_END));
        }
        MemoryMap::new(ranges)
    }
}
