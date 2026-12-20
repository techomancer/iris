//! Bedrock's boot flash: two independent 8 MiB arrays, selected 32 MiB
//! apart, with the AMD command set and CFI query data.
//!
//! Boot aliases and executable views share the same array bytes. Each array
//! has its own command state; instruction fetches read stored bytes even
//! while register reads return command status.
//!
//! Ported from hw/misc/sgi-bedrock-flash.c and hw/mips/sgi/initial-flash.c
//! in jamesbraid/qemu-sgi-origami.

#![warn(dead_code)]



use super::sflash::amd::{AmdCore, Effect, SECTOR_SIZE};
use super::sflash::storage::FlashBacking;
use crate::cpu::parts;
use crate::hptimer::{Timer, TimerManager};
use crate::snapshot::{field, StateTable};
use crate::traits::{
    BusDevice, BusRead16, BusRead32, BusRead64, BusRead8, Device, Resettable, Saveable, BUS_ERR, BUS_OK,
};
use parking_lot::RwLock;
use std::io;
use std::path::Path;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

pub const PART_SIZE: usize = 8 << 20;
pub const FLASH_SIZE: usize = 2 * PART_SIZE;

/// The environment records marking the processor positions `absent` (letters A to D) disabled, at
/// consecutive 64-byte slots: what the PROM writes itself after giving up on an empty position,
/// sparing three power cycles each. A model policy, not a recovered image; the third record's
/// offset is extended from two captured Origin 300 records.
///
/// Ported from tests/functional/mips64/lib_origin300.py in jamesbraid/qemu-sgi-origami.
pub fn disabled_positions_environment(absent: &str) -> Vec<(usize, Vec<u8>)> {
    const VALUE: &[u8] = b"32: CPU failed early init.";
    let record = |position: u8| {
        let mut bytes = vec![0x10];
        bytes.extend_from_slice(b"Disable");
        bytes.push(position);
        bytes.extend_from_slice(&[0; 7]);
        bytes.extend_from_slice(VALUE);
        bytes.extend_from_slice(&[0; 22]);
        bytes
    };
    absent.bytes().enumerate().map(|(slot, position)| (SEEDED_RECORDS + slot * 0x40, record(position))).collect()
}

/// Where [`disabled_positions_environment`] puts its first record.
const SEEDED_RECORDS: usize = PART_SIZE + 0x1e0100;

/// End, in `data` (a store that already existed), the records an earlier seeding left for positions
/// that `records` (the seeding for the board as it is now) no longer lists: a board repopulated
/// with more processors would otherwise keep them disabled. A record ends when its tag byte is
/// programmed to zero; the PROM then reports the position as present and enabled (observed with
/// PROM 6.210). Only records exactly as the seeding wrote them, where it wrote them, are ended.
/// Returns the positions ended.
fn end_stale_seeded_records(data: &mut [u8], records: &[(usize, Vec<u8>)]) -> String {
    let mut ended = String::new();
    for slot in 0..3 {
        let at = SEEDED_RECORDS + slot * 0x40;
        let position = data[at + 8];
        let Some((_, seeded)) = disabled_positions_environment(std::str::from_utf8(&[position]).unwrap_or("")).pop() else { continue };
        let still_absent = records.iter().any(|(_, r)| r.get(8) == Some(&position));
        if data[at..at + seeded.len()] == seeded[..] && !still_absent {
            data[at] = 0;
            ended.push(position as char);
        }
    }
    ended
}
pub const SECOND_POSITION: u64 = 32 << 20;

fn sum(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0u8, |s, b| s.wrapping_add(*b))
}

/// The board-dependent fields of the PROM's 80-byte configuration block at flash 0x60. The PROM
/// checks the mode word against the CPU before initialising it; values are not a flash dump.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirmwareRecord {
    /// The CPU boot-mode word the PROM compares with the processor's mode; bits 24:0 are
    /// latched into Config at reset. The Fuel's 500 MHz value is chosen, not read from a Fuel.
    pub cpu_mode_word: u32,
    /// The processor clock the PROM reports and times against, in Hz.
    pub cpu_clock_hz: u32,
    /// The record's word at +0x30, the machine class the PROM derives from the board word's top
    /// nibble (4 gives 2, 8 gives 1, else 0). The Fuel's 2 is established from PROM 6.210; 1 prints
    /// "CPU configuration values from board EEPROM/PSC did not match". The name SN11 is inferred
    /// from a public flash transcript.
    pub machine_type: u32,
    /// How the record reaches the configuration block.
    pub header: Header,
}

/// How a board's record is put into the configuration block at 0x60.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Header {
    /// Rewrite the board's fields over the payload's own block, keeping its byte sum, whenever a
    /// store is opened.
    Refreshed,
    /// Replace the whole block once, when a store is formatted, with the PROM editor's compensation
    /// byte; an opened store keeps its block so a PROM flash update survives.
    Authored,
}

impl FirmwareRecord {
    /// The Fuel's 500 MHz R14000 with a 2 MiB secondary cache.
    pub const FUEL: Self = Self {
        cpu_mode_word: parts::R14000_500_SYSCLK_200.mode_word,
        cpu_clock_hz: 500_000_000,
        machine_type: 2,
        header: Header::Refreshed,
    };
    /// The Tezro's 700 MHz R16000, 4 MiB cache: the stock PROM's speed-table mode word
    /// (established). Machine type 0, the class the PROM derives for the Tezro's board word, not
    /// the table row's 2, which makes it print "CPU configuration values from board EEPROM/PSC did
    /// not match" (flash contents inferred).
    pub const TEZRO: Self = Self::tezro(parts::R16000_700_EARLY_SYSCLK_200.mode_word, 700_000_000);
    /// The Tezro's 800 MHz R16000, 4 MiB cache: the speed table's tap 0xa row (established).
    pub const TEZRO_800: Self = Self::tezro(parts::R16000_800_SYSCLK_200.mode_word, 800_000_000);
    /// The Tezro's 900 MHz R16000, 8 MiB cache: the table's only 900 MHz row; no Tezro is known
    /// sold with it.
    pub const TEZRO_900: Self = Self::tezro(parts::R16000_900_SYSCLK_200.mode_word, 900_000_000);
    /// The Tezro's 1 GHz R16000, 16 MiB cache. The table has no row and no capture records
    /// the word: approximated by the formulas the other rows decode by, with bit 23 set.
    pub const TEZRO_1000: Self = Self::tezro(parts::R16000_1000_SYSCLK_200.mode_word, 1_000_000_000);

    const fn tezro(cpu_mode_word: u32, cpu_clock_hz: u32) -> Self {
        Self { cpu_mode_word, cpu_clock_hz, machine_type: 0, header: Header::Authored }
    }

    /// The mode bits the processor latches into Config at reset: the mode
    /// word's bits 24:0.
    pub const fn reset_mode(&self) -> u32 {
        self.cpu_mode_word & 0x01ff_ffff
    }

    /// The block written into an IP53 seed (PROM editor layout; compensation byte left zero for the
    /// caller).
    fn authored_block(&self) -> [u8; CONFIG_LEN] {
        let mut block = [0u8; CONFIG_LEN];
        let mut put = |offset: usize, bytes: &[u8]| block[offset..offset + bytes.len()].copy_from_slice(bytes);
        put(0x00, &21u32.to_be_bytes());
        put(0x04, &self.cpu_mode_word.to_be_bytes());
        put(0x08, b"ip27conf");
        put(0x10, &u64::from(self.cpu_clock_hz).to_be_bytes());
        put(0x18, &200_000_000u64.to_be_bytes());
        put(0x20, &1_250_000u64.to_be_bytes());
        for (offset, value) in [
            (0x28, 1),
            (0x2c, 16),
            (0x30, self.machine_type),
            (0x34, 0),
            (0x38, 1),
            (0x3c, 16),
            (0x40, 6),
            (0x44, 210),
            (0x48, 0),
        ] {
            put(offset, &u32::to_be_bytes(value));
        }
        block
    }
}

/// Where the PROM's configuration block sits in the payload, and its size.
const CONFIG_BASE: usize = 0x60;
const CONFIG_LEN: usize = 0x50;

/// Put the board's record into a store being formatted.
fn format_header(data: &mut [u8], record: &FirmwareRecord) {
    match record.header {
        Header::Refreshed => configure(data, record),
        Header::Authored => {
            // The compensation byte is the PROM editor's rule: the new block sums to what the old
            // one did, so the image sums to zero.
            let old = sum(&data[CONFIG_BASE..CONFIG_BASE + CONFIG_LEN]);
            let mut block = record.authored_block();
            block[0x37] = old.wrapping_sub(sum(&block));
            data[CONFIG_BASE..CONFIG_BASE + CONFIG_LEN].copy_from_slice(&block);
        }
    }
}

/// Put the board's record into a store that was opened rather than formatted.
fn reopen_header(data: &mut [u8], record: &FirmwareRecord) {
    match record.header {
        Header::Refreshed => configure(data, record),
        Header::Authored => {}
    }
}

/// Apply the board's firmware record while retaining the configuration sum.
fn configure(data: &mut [u8], record: &FirmwareRecord) {
    let config = &mut data[CONFIG_BASE..CONFIG_BASE + CONFIG_LEN];
    let old = sum(config);
    config[0x34..0x38].fill(0);
    config[4..8].copy_from_slice(&record.cpu_mode_word.to_be_bytes());
    config[0x14..0x18].copy_from_slice(&record.cpu_clock_hz.to_be_bytes());
    config[0x30..0x34].copy_from_slice(&record.machine_type.to_be_bytes());
    config[0x38..0x3c].copy_from_slice(&1u32.to_be_bytes());
    let adjustment = old.wrapping_sub(sum(config));
    config[0x34..0x38].copy_from_slice(&(adjustment as u32).to_be_bytes());
}

struct State {
    data: Vec<u8>,
    parts: [AmdCore; 2],
    backing: Option<FlashBacking>,
}

impl State {
    fn new(data: Vec<u8>) -> Self {
        Self {
            data,
            parts: std::array::from_fn(|_| AmdCore::default()),
            backing: None,
        }
    }
    // Keep the in-memory array unchanged until the backing write succeeds.
    fn persist(&mut self, ranges: &[(usize, &[u8])]) -> io::Result<()> {
        let Some(backing) = &mut self.backing else {
            return Ok(());
        };
        for &(offset, bytes) in ranges {
            backing.write_range(offset, bytes)?;
        }
        Ok(())
    }
    fn replace(&mut self, offset: usize, bytes: &[u8]) -> io::Result<bool> {
        if self.data[offset..offset + bytes.len()] == *bytes {
            return Ok(false);
        }
        self.persist(&[(offset, bytes)])?;
        self.data[offset..offset + bytes.len()].copy_from_slice(bytes);
        Ok(true)
    }
    fn erase(&mut self, part: usize, sectors: &[usize]) -> io::Result<bool> {
        let erased = vec![0xff; SECTOR_SIZE];
        let ranges: Vec<_> = sectors
            .iter()
            .map(|sector| (part * PART_SIZE + sector * SECTOR_SIZE, erased.as_slice()))
            .collect();
        self.persist(&ranges)?;
        let mut changed = false;
        for (offset, bytes) in ranges {
            let data = &mut self.data[offset..offset + bytes.len()];
            changed |= data.iter().any(|byte| *byte != 0xff);
            data.fill(0xff);
        }
        Ok(changed)
    }
}

pub struct Flash {
    /// A reader lock: every processor fetches PROM code at once. Status and query reads toggle part
    /// state and take the writer lock, as do commands, resets and erase completion.
    st: RwLock<State>,
    gen: AtomicU64,
    /// JIT v2: the flash's identity in a page key.
    #[cfg(feature = "jitv2")]
    code_bank: crate::traits::CodeBank,
    /// One per part: the erase completing, so it reaches the backing file with the CPU idle.
    timers: [Timer; 2],
}

impl Flash {
    /// Format a fresh two-position store from a decoded payload, with the
    /// board's firmware record.
    pub fn new(payload: &[u8], record: FirmwareRecord, tm: &Arc<TimerManager>) -> io::Result<Arc<Self>> {
        Self::seeded(payload, record, &[], tm)
    }

    /// [`Self::new`], with environment `records` written into the volume
    /// after its label, each at its own offset into the store.
    pub fn seeded(payload: &[u8], record: FirmwareRecord, records: &[(usize, Vec<u8>)], tm: &Arc<TimerManager>) -> io::Result<Arc<Self>> {
        Ok(Self::with_state(State::new(Self::image(payload, record, records)?), tm))
    }

    fn image(payload: &[u8], record: FirmwareRecord, records: &[(usize, Vec<u8>)]) -> io::Result<Vec<u8>> {
        if payload.len() > PART_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "PROM payload exceeds 8 MiB",
            ));
        }
        let mut data = vec![0xff; FLASH_SIZE];
        data[..payload.len()].copy_from_slice(payload);
        let label = PART_SIZE + 0x1e0000;
        data[label + 0x10..label + 0x14].copy_from_slice(&0x504c4f49u32.to_be_bytes());
        data[label + 0x14..label + 0x18].copy_from_slice(&1u32.to_be_bytes());
        data[label + 0x18..label + 0x1c].copy_from_slice(&1u32.to_be_bytes());
        format_header(&mut data, &record);
        for (offset, bytes) in records {
            data[*offset..offset + bytes.len()].copy_from_slice(bytes);
        }
        Ok(data)
    }

    fn with_state(st: State, tm: &Arc<TimerManager>) -> Arc<Self> {
        Arc::new_cyclic(|me| Self {
            st: RwLock::new(st),
            gen: AtomicU64::new(0),
            #[cfg(feature = "jitv2")]
            code_bank: crate::traits::CodeBank::new(),
            timers: std::array::from_fn(|_| Timer::new(tm, me, Self::erase_timer)),
        })
    }

    /// Load an exact 16 MiB store, or seed a missing or empty one; wrong sizes are refused without
    /// writes. Reopening reapplies a refreshed record and keeps an authored one. Completed
    /// programming and erasure write through.
    pub fn with_file(payload: &[u8], path: impl AsRef<Path>, record: FirmwareRecord, tm: &Arc<TimerManager>) -> io::Result<Arc<Self>> {
        Self::with_file_seeded(payload, path, record, &[], tm)
    }

    /// [`Self::with_file`], seeding a missing or empty store with `records`
    /// as [`Self::seeded`] does. A store that exists keeps what it holds,
    /// except seeded records of positions `records` no longer names, which
    /// are ended ([`end_stale_seeded_records`]).
    pub fn with_file_seeded(payload: &[u8], path: impl AsRef<Path>, record: FirmwareRecord, records: &[(usize, Vec<u8>)], tm: &Arc<TimerManager>) -> io::Result<Arc<Self>> {
        let mut data = Self::image(payload, record, records)?;
        let mut backing = FlashBacking::open(path.as_ref(), &mut data).map_err(|error| {
            if error.kind() == io::ErrorKind::InvalidData {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "flash store must be exactly 16 MiB (or empty)",
                )
            } else {
                error
            }
        })?;
        reopen_header(&mut data, &record);
        let ended = end_stale_seeded_records(&mut data, records);
        if !ended.is_empty() {
            eprintln!("iris: {}: processor position(s) {ended} are populated now; their disable records are ended", path.as_ref().display());
        }
        // Opening an existing store loads it before a refreshed record's
        // fields are applied; an empty store was seeded from this same data.
        backing.write_range(0, &data)?;
        let mut st = State::new(data);
        st.backing = Some(backing);
        Ok(Self::with_state(st, tm))
    }

    pub fn contents(&self) -> Vec<u8> {
        self.st.read().data.clone()
    }
    pub fn generation(&self) -> u64 {
        self.gen.load(Ordering::Acquire)
    }
    pub fn reset(&self) {
        let mut st = self.st.write();
        for part in &mut st.parts {
            part.reset();
        }
        self.gen.fetch_add(1, Ordering::Release);
        self.rearm(&st);
    }
    /// Commit every erase whose time has come to the array and the backing file.
    fn settle(&self, st: &mut State) {
        let now = self.timers[0].now();
        for part in 0..2 {
            if st.parts[part].erase_due().is_none_or(|due| now < due) {
                continue;
            }
            let sectors: Vec<_> = st.parts[part].selected_sectors().collect();
            let success = match st.erase(part, &sectors) {
                Ok(_) => true,
                Err(e) => {
                    log::error!("bedrock-flash: position {part} erase backing write failed: {e}");
                    false
                }
            };
            st.parts[part].finish_erase(success);
            self.gen.fetch_add(1, Ordering::Release);
        }
    }
    /// Arm each part's timer for its erase, under the `st` lock the deadlines were read with.
    fn rearm(&self, st: &State) {
        for (timer, core) in self.timers.iter().zip(&st.parts) {
            timer.set_due(core.erase_due());
        }
    }
    fn erase_timer(&self, _due: u64) {
        let mut st = self.st.write();
        self.settle(&mut st);
        self.rearm(&st);
    }
    pub fn register_locks(self: &Arc<Self>) {
        crate::locks::register_mutex_fn("bedrock_flash::data", self, |f| f.st.is_locked());
    }
    /// Use the same shared flash for local and remote boot spaces.
    pub fn boot_view(self: &Arc<Self>) -> FlashView {
        FlashView {
            flash: self.clone(),
            range: None,
        }
    }
    /// A contiguous executable alias. Offsets refer to the 16 MiB backing.
    pub fn array_view(self: &Arc<Self>, offset: usize, len: usize) -> io::Result<FlashView> {
        if offset.checked_add(len).is_none_or(|end| end > FLASH_SIZE) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Fuel flash alias exceeds backing",
            ));
        }
        Ok(FlashView {
            flash: self.clone(),
            range: Some((offset, len)),
        })
    }
}
/// The flash for a snapshot: each part's command state ([`AmdCore::save`]), an erase in flight
/// included, its deadline a machine clock reading (a load sets the clock back to the saved reading
/// first), so the erase completes after the load as it would have. The array's 16 MiB are the
/// machine's to keep as a file of their own, through [`Flash::contents`], and come back through
/// [`Flash::restore_contents`], which rewrites the backing file too.
///
/// Not saved: the backing file's path and the firmware record (the machine's configuration), and
/// the generation counter, which only has to move on a load.
impl Saveable for Flash {
    fn save_state(&self) -> toml::Value {
        let st = self.st.read();
        StateTable::new()
            .value("parts", toml::Value::Array(st.parts.iter().map(AmdCore::save).collect()))
            .build()
    }

    /// Called with the machine stopped, its clock restored and the flash powered on. The erase
    /// timers take the loaded deadlines and run again when the machine starts the flash.
    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let saved = match field(v, "parts")? {
            toml::Value::Array(a) if a.len() == 2 => a,
            _ => return Err("parts: expected the two parts' states".into()),
        };
        let mut parts: [AmdCore; 2] = std::array::from_fn(|_| AmdCore::default());
        for (n, (part, v)) in parts.iter_mut().zip(saved).enumerate() {
            part.load(v).map_err(|e| format!("parts[{n}]: {e}"))?;
        }
        let mut st = self.st.write();
        st.parts = parts;
        self.gen.fetch_add(1, Ordering::Release);
        self.rearm(&st);
        Ok(())
    }
}

impl Flash {
    /// Put back the bytes [`Self::contents`] took for a snapshot and rewrite the backing file with
    /// them: after a restore the file holds what the guest's flash holds.
    pub fn restore_contents(&self, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() != FLASH_SIZE {
            return Err(format!("saved boot flash is {} bytes, the store holds {FLASH_SIZE}", bytes.len()));
        }
        let mut st = self.st.write();
        st.data.copy_from_slice(bytes);
        let State { data, backing, .. } = &mut *st;
        let written = match backing {
            Some(b) => b.write_range(0, data).map_err(|e| format!("boot flash: rewriting the backing file: {e}")),
            None => Ok(()),
        };
        self.gen.fetch_add(1, Ordering::Release);
        written
    }
}

/// The node flash's part in an SN snapshot: [`Saveable`] for the command state, the array as the
/// snapshot's flash file. Nothing refuses: an erase in flight saves as its deadline.
impl crate::sn::NodeSnapshot for Flash {
    fn snapshot_refusal(&self) -> Option<String> {
        None
    }
    fn save_node(&self) -> toml::Value {
        self.save_state()
    }
    fn load_node(&self, v: &toml::Value) -> Result<(), String> {
        self.load_state(v)
    }
    fn contents(&self) -> Option<Vec<u8>> {
        Some(Flash::contents(self))
    }
    fn contents_len(&self) -> Option<usize> {
        Some(FLASH_SIZE)
    }
    fn restore_contents(&self, bytes: &[u8]) -> Result<(), String> {
        Flash::restore_contents(self, bytes)
    }
}

impl Resettable for Flash {
    fn power_on(&self) {
        self.reset();
    }
}

impl Device for Flash {
    fn step(&self, _: u64) {}
    /// The machine's clock holds while it is stopped, so the erase timers go and come back with it.
    fn start(&self) {
        self.timers.iter().for_each(Timer::start);
    }
    fn stop(&self) {
        self.timers.iter().for_each(Timer::stop);
    }
    fn is_running(&self) -> bool {
        false
    }
}

pub struct FlashView {
    flash: Arc<Flash>,
    range: Option<(usize, usize)>,
}
impl FlashView {
    fn offset(&self, addr: u64, width: usize) -> Option<usize> {
        if let Some((base, len)) = self.range {
            let off = usize::try_from(addr).ok()?;
            return off
                .checked_add(width)
                .filter(|end| *end <= len)
                .map(|_| base + off);
        }
        let (base, within) = if addr < PART_SIZE as u64 {
            (0, addr)
        } else if addr >= SECOND_POSITION {
            (PART_SIZE, addr - SECOND_POSITION)
        } else {
            return None;
        };
        let within = usize::try_from(within).ok()?;
        within
            .checked_add(width)
            .filter(|end| *end <= PART_SIZE)
            .map(|_| base + within)
    }
    fn read(&self, addr: u64, width: usize) -> Option<u64> {
        let off = self.offset(addr, width)?;
        let st = self.flash.st.read();
        if self.range.is_none() {
            let part = off / PART_SIZE;
            if !st.parts[part].array_reads() {
                // A status or query read toggles the part's state: the
                // writer lock, and the mode is checked again under it.
                drop(st);
                let mut w = self.flash.st.write();
                self.flash.settle(&mut w);
                if !w.parts[part].array_reads() {
                    if width != 2 || off & 1 != 0 {
                        return None;
                    }
                    if let Some(value) = w.parts[part].read16_at(off % PART_SIZE, self.flash.timers[0].now()) {
                        return Some(value as u64);
                    }
                }
                return Some(Self::array(&w, off, width));
            }
        }
        Some(Self::array(&st, off, width))
    }
    /// The stored bytes at `off`, big-endian as the bus sees them.
    fn array(st: &State, off: usize, width: usize) -> u64 {
        st.data[off..off + width]
            .iter()
            .fold(0, |v, b| (v << 8) | *b as u64)
    }
    fn refuse(&self, addr: u64, width: usize, value: u64) -> u32 {
        crate::dlog!(
            crate::devlog::LogModule::Bedrock,
            "bedrock-flash: unsupported {width}-byte store {value:#x} at {addr:#x}; invalid bus cycle or executable view"
        );
        BUS_ERR
    }
}
impl BusDevice for FlashView {
    fn read8(&self, a: u64) -> BusRead8 {
        self.read(a, 1)
            .map_or_else(BusRead8::err, |v| BusRead8::ok(v as u8))
    }
    fn read16(&self, a: u64) -> BusRead16 {
        self.read(a, 2)
            .map_or_else(BusRead16::err, |v| BusRead16::ok(v as u16))
    }
    fn read32(&self, a: u64) -> BusRead32 {
        self.read(a, 4)
            .map_or_else(BusRead32::err, |v| BusRead32::ok(v as u32))
    }
    fn read64(&self, a: u64) -> BusRead64 {
        self.read(a, 8).map_or_else(BusRead64::err, BusRead64::ok)
    }
    fn write8(&self, a: u64, v: u8) -> u32 {
        self.refuse(a, 1, v as u64)
    }
    fn write16(&self, a: u64, v: u16) -> u32 {
        self.refuse(a, 2, v as u64)
    }
    fn write32(&self, a: u64, v: u32) -> u32 {
        self.refuse(a, 4, v as u64)
    }
    fn write64(&self, a: u64, v: u64) -> u32 {
        if self.range.is_some() || a & 7 != 0 || v > u16::MAX as u64 {
            return self.refuse(a, 8, v);
        }
        let (part, within) = if a < SECOND_POSITION {
            (0, a)
        } else {
            (1, a - SECOND_POSITION)
        };
        let Some(end) = within.checked_add(8) else {
            return self.refuse(a, 8, v);
        };
        if end > SECOND_POSITION {
            return self.refuse(a, 8, v);
        }
        let offset = (within / 4) as usize;
        let mut st = self.flash.st.write();
        self.flash.settle(&mut st);
        let effect = match st.parts[part].write16_at(offset, v as u16, self.flash.timers[0].now()) {
            Ok(effect) => effect,
            Err(()) => {
                self.flash.gen.fetch_add(1, Ordering::Release);
                self.flash.rearm(&st);
                return BUS_ERR;
            }
        };
        if let Effect::Program { offset, value } = effect {
            let backing = part * PART_SIZE + offset;
            let old = u16::from_be_bytes([st.data[backing], st.data[backing + 1]]);
            match st.replace(backing, &(old & value).to_be_bytes()) {
                Ok(_) => {}
                Err(e) => {
                    log::error!("bedrock-flash: program backing write at {backing:#x} failed: {e}");
                    self.flash.gen.fetch_add(1, Ordering::Release);
                    return BUS_ERR;
                }
            }
        }
        self.flash.gen.fetch_add(1, Ordering::Release);
        self.flash.rearm(&st);
        BUS_OK
    }
    #[cfg(feature = "jitv2")]
    fn gen_ptr(&self, _addr: u64) -> *const AtomicU64 {
        &self.flash.gen
    }
    #[cfg(feature = "jitv2")]
    fn code_page(&self, addr: u64) -> Option<crate::traits::CodePage> {
        self.offset(addr, 1).map(|off| self.flash.code_bank.page(off as u64, &self.flash.gen))
    }
}

#[cfg(test)]
mod tests {
    // Cases follow tests/qtest/sn1-bedrock-flash-test.c in jamesbraid/qemu-sgi-origami: program,
    // sector-erase, erase-polling, reset-states and backing-file.
    use super::*;
    fn unlock(v: &FlashView, part: u64) {
        assert_eq!(v.write64(part + 8 * 0x555, 0xaa), crate::traits::BUS_OK);
        assert_eq!(v.write64(part + 8 * 0x2aa, 0x55), crate::traits::BUS_OK);
    }
    fn program(v: &FlashView, part: u64, off: u64, value: u16) {
        unlock(v, part);
        assert_eq!(v.write64(part + 8 * 0x555, 0xa0), crate::traits::BUS_OK);
        assert_eq!(
            v.write64(part + 4 * off, value as u64),
            crate::traits::BUS_OK
        );
    }
    fn tm() -> Arc<TimerManager> {
        Arc::new(TimerManager::new())
    }
    fn erase_select(v: &FlashView, part: u64, offset: u64) {
        unlock(v, part);
        assert_eq!(v.write64(part + 8 * 0x555, 0x80), BUS_OK);
        unlock(v, part);
        assert_eq!(v.write64(part + 4 * offset, 0x30), BUS_OK);
    }

    /// A board names its empty positions (B and D give an Origin 300's two records) and an existing
    /// store keeps what it holds.
    #[test]
    fn a_board_names_its_empty_positions() {
        let records = disabled_positions_environment("BD");
        let bytes = Flash::seeded(&[], FirmwareRecord::TEZRO, &records, &tm()).unwrap().contents();
        let mut expected = vec![0x10];
        expected.extend_from_slice(b"DisableB\0\0\0\0\0\0\032: CPU failed early init.");
        expected.extend_from_slice(&[0; 22]);
        assert_eq!(&bytes[0x9e0100..0x9e0140], expected.as_slice());
        expected[8] = b'D';
        assert_eq!(&bytes[0x9e0140..0x9e0180], expected.as_slice());
        assert!(bytes[0x9e0180..0x9e0200].iter().all(|&b| b == 0xff));

        let records = disabled_positions_environment("BCD");
        assert_eq!(records.len(), 3);
        let bytes = Flash::seeded(&[], FirmwareRecord::FUEL, &records, &tm()).unwrap().contents();
        for (slot, position) in ['B', 'C', 'D'].into_iter().enumerate() {
            let at = PART_SIZE + 0x1e0100 + slot * 0x40;
            assert_eq!(bytes[at], 0x10);
            assert_eq!(&bytes[at + 1..at + 9], format!("Disable{position}").as_bytes());
            assert_eq!(&bytes[at + 16..at + 42], b"32: CPU failed early init.");
        }
        assert!(bytes[PART_SIZE + 0x1e0100 + 3 * 0x40..PART_SIZE + 0x1e0100 + 4 * 0x40].iter().all(|b| *b == 0xff));

        for record in [FirmwareRecord::FUEL, FirmwareRecord::TEZRO] {
            assert_eq!(Flash::new(&[], record, &tm()).unwrap().contents()[0x9e0100], 0xff, "new seeds nothing");
        }
    }

    /// A store file that already exists keeps what it holds; a missing one is seeded.
    #[test]
    fn an_existing_store_file_keeps_what_it_holds() {
        let dir = crate::test_temp::TempPath::dir("flash-seed");
        let path = dir.join("flash.bin");
        let records = disabled_positions_environment("BD");
        let fresh = Flash::with_file_seeded(&[], &path, FirmwareRecord::TEZRO, &records, &tm()).unwrap();
        assert_eq!(fresh.contents()[0x9e0100 + 8], b'B', "a missing store is seeded");
        drop(fresh);
        let mut held = std::fs::read(&path).unwrap();
        held[0x9e0100 + 8] = b'X';
        std::fs::write(&path, &held).unwrap();
        let again = Flash::with_file_seeded(&[], &path, FirmwareRecord::TEZRO, &records, &tm()).unwrap();
        assert_eq!(again.contents()[0x9e0100 + 8], b'X', "an existing store keeps what it holds");
        drop(again);
    }

    /// A store seeded for one processor and reopened by a board with more: the records of the
    /// positions now populated are ended, the others kept, and nothing else is touched.
    #[test]
    fn reopening_with_more_processors_ends_the_records_of_the_new_ones() {
        let dir = crate::test_temp::TempPath::dir("flash-repopulate");
        let path = dir.join("flash.bin");
        let at = |slot: usize| 0x9e0100 + slot * 0x40;
        drop(Flash::with_file_seeded(&[], &path, FirmwareRecord::TEZRO, &disabled_positions_environment("BCD"), &tm()).unwrap());
        // Two processors: A and C run, B and D stay empty.
        let two = Flash::with_file_seeded(&[], &path, FirmwareRecord::TEZRO, &disabled_positions_environment("BD"), &tm()).unwrap().contents();
        assert_eq!([two[at(0)], two[at(1)], two[at(2)]], [0x10, 0, 0x10]);
        assert_eq!(&two[at(1) + 1..at(1) + 9], b"DisableC", "an ended record keeps its text");
        // Four: every record is ended, and a record the PROM wrote in its own words is not.
        let mut held = std::fs::read(&path).unwrap();
        held[at(2) + 16] = b'9';
        std::fs::write(&path, &held).unwrap();
        let four = Flash::with_file_seeded(&[], &path, FirmwareRecord::TEZRO, &[], &tm()).unwrap().contents();
        assert_eq!([four[at(0)], four[at(1)], four[at(2)]], [0, 0, 0x10]);
        // Back to one: nothing is rewritten; the PROM finds the empty positions itself.
        let one = Flash::with_file_seeded(&[], &path, FirmwareRecord::TEZRO, &disabled_positions_environment("BCD"), &tm()).unwrap().contents();
        assert_eq!(one, four);
    }

    /// The PROM reads CPU configuration and the volume label from its boot flash.
    #[test]
    fn the_seed_exposes_fuel_configuration_and_volume_label() {
        let seed = vec![0x21; 0xb0];
        let f = Flash::new(&seed, FirmwareRecord::FUEL, &tm()).unwrap();
        let bytes = f.contents();
        assert_eq!(sum(&bytes[0x60..0xb0]), sum(&seed[0x60..0xb0]));
        assert_eq!(&bytes[0x64..0x68], &0x549aa985u32.to_be_bytes());
        assert_eq!(&bytes[0x74..0x78], &500_000_000u32.to_be_bytes());
        assert_eq!(&bytes[0x90..0x94], &2u32.to_be_bytes(), "machine type: SN11");
        let label = PART_SIZE + 0x1e0000;
        assert_eq!(&bytes[label..label + 16], &[0xff; 16]);
        assert_eq!(
            &bytes[label + 16..label + 28],
            &[0x50, 0x4c, 0x4f, 0x49, 0, 0, 0, 1, 0, 0, 0, 1]
        );
        assert!(bytes[label + 28..].iter().all(|b| *b == 0xff));
        assert!(Flash::new(&vec![0; PART_SIZE + 1], FirmwareRecord::FUEL, &tm()).is_err());
    }
    /// The stock image's factory block: the 400 MHz mode word, machine type 0
    /// and a zero check adjustment, before any board configures it.
    fn factory_block() -> Vec<u8> {
        let mut image = vec![0x21; 0xb0];
        image[0x60..0xb0].fill(0);
        image[0x64..0x68].copy_from_slice(&0x5219a785u32.to_be_bytes());
        image[0x70..0x78].copy_from_slice(&400_000_000u64.to_be_bytes());
        image
    }

    /// A refreshed record leaves the block's byte sum unchanged.
    #[test]
    fn a_refreshed_record_configures_the_block_and_keeps_its_byte_sum() {
        let record = FirmwareRecord::FUEL;
        let image = factory_block();
        let bytes = Flash::new(&image, record, &tm()).unwrap().contents();
        let block = &bytes[0x60..0xb0];
        assert_eq!(&block[4..8], &record.cpu_mode_word.to_be_bytes());
        assert_eq!(&block[0x14..0x18], &record.cpu_clock_hz.to_be_bytes());
        assert_eq!(&block[0x30..0x34], &record.machine_type.to_be_bytes());
        assert_eq!(&block[0x38..0x3c], &1u32.to_be_bytes(), "flash program count");
        assert_eq!(&block[0x34..0x38], &[0, 0, 0, 0x9b]);
        assert_eq!(sum(block), sum(&image[0x60..0xb0]));
    }

    /// The CPU's reset Config carries the mode word's low 25 bits, so the PROM's check passes: the
    /// Fuel gives 0x6c9aa985.
    #[test]
    fn the_reset_config_carries_the_mode_words_low_bits() {
        assert_eq!(FirmwareRecord::FUEL.reset_mode(), 0x009a_a985);
        assert_eq!(crate::cpu::parts::R14000_500_SYSCLK_200.config(), 0x6c9a_a985);
        let other = FirmwareRecord { cpu_mode_word: 0xfe00_0000 | 0x0012_3456, ..FirmwareRecord::FUEL };
        assert_eq!(other.reset_mode(), 0x0012_3456);
    }

    const TEZRO_RECORDS: [(&str, FirmwareRecord); 4] = [
        ("700", FirmwareRecord::TEZRO),
        ("800", FirmwareRecord::TEZRO_800),
        ("900", FirmwareRecord::TEZRO_900),
        ("1000", FirmwareRecord::TEZRO_1000),
    ];

    /// The stock PROM block: 400 MHz R10000/R12000 row, machine type 0, edit counter 0, byte sum
    /// 0xac; built field by field.
    fn stock_block() -> [u8; CONFIG_LEN] {
        let mut block = FirmwareRecord { cpu_mode_word: 0x5219_a785, cpu_clock_hz: 400_000_000, machine_type: 0, ..FirmwareRecord::TEZRO }
            .authored_block();
        block[0x38..0x3c].fill(0);
        assert_eq!(sum(&block), 0xac, "the stock block's byte sum");
        block
    }

    /// An image whose configuration block is the stock one, as the PROM's own
    /// image has it.
    fn stock_image() -> Vec<u8> {
        let mut image = vec![0x21; 0x200];
        image[0x60..0xb0].copy_from_slice(&stock_block());
        image
    }

    /// The seed follows the PROM editor's layout, machine type 0, and a compensation byte keeping
    /// the stock sum 0xac.
    #[test]
    fn the_tezro_seed_writes_the_blocks_the_proms_editor_would() {
        let image = stock_image();
        for ((name, record), compensation) in TEZRO_RECORDS.iter().zip([0xdau8, 0xff, 0x1e, 0xfa]) {
            let bytes = Flash::new(&image, *record, &tm()).unwrap().contents();
            let block = &bytes[0x60..0xb0];
            assert_eq!(&block[0..4], &21u32.to_be_bytes(), "{name}");
            assert_eq!(&block[4..8], &record.cpu_mode_word.to_be_bytes(), "{name}");
            assert_eq!(&block[8..16], b"ip27conf", "{name}");
            assert_eq!(&block[0x10..0x18], &u64::from(record.cpu_clock_hz).to_be_bytes(), "{name}");
            assert_eq!(&block[0x18..0x20], &200_000_000u64.to_be_bytes(), "{name}: Bedrock clock");
            assert_eq!(&block[0x20..0x28], &1_250_000u64.to_be_bytes(), "{name}: real-time clock");
            assert_eq!(&block[0x30..0x34], &0u32.to_be_bytes(), "{name}: the board word's machine class");
            assert_eq!(&block[0x38..0x3c], &1u32.to_be_bytes(), "{name}: one edit");
            assert_eq!(sum(block), 0xac, "{name}: the stock block's sum");
            assert_eq!(block[0x37], compensation, "{name}: the compensation the PROM editor computes");
            assert_eq!(&bytes[..0x60], &image[..0x60], "{name}: the payload around the block is untouched");
            assert_eq!(&bytes[0xb0..image.len()], &image[0xb0..]);
        }
    }

    /// The compensation keeps the image's byte sum whatever block the payload carried; changing any
    /// seeded byte breaks it.
    #[test]
    fn the_compensation_byte_keeps_the_images_sum_and_any_change_breaks_it() {
        // An image that sums to zero, as the PROM's own does, still sums to zero once seeded.
        let mut factory_zero = vec![0x21; 0x200];
        factory_zero[0x60..0xb0].copy_from_slice(&factory_block()[0x60..0xb0]);
        let mut stock_zero = stock_image();
        let records = [("fuel", FirmwareRecord::FUEL)].into_iter().chain(TEZRO_RECORDS);
        for zero in [&mut factory_zero, &mut stock_zero] {
            zero[0x1ff] = 0u8.wrapping_sub(sum(&zero[..0x1ff]));
            assert_eq!(sum(zero), 0);
            for (name, record) in records.clone() {
                assert_eq!(sum(&Flash::new(zero, record, &tm()).unwrap().contents()[..0x200]), 0, "{name}: the seeded image sums to zero");
            }
        }
        for payload in [stock_image(), vec![0x5a; 0x200], factory_block()] {
            let before = sum(&payload[..0x200.min(payload.len())]);
            for (name, record) in records.clone() {
                let bytes = Flash::new(&payload, record, &tm()).unwrap().contents();
                let end = 0x200.min(payload.len());
                assert_eq!(sum(&bytes[..end]), before, "{name}: the image's byte sum");
                // A record that differs in one field is compensated to the same sum.
                let other = FirmwareRecord { cpu_mode_word: record.cpu_mode_word ^ 0x0100_0000, ..record };
                assert_eq!(sum(&Flash::new(&payload, other, &tm()).unwrap().contents()[..end]), before, "{name}: another mode word");
                for at in 0x60..0xb0 {
                    let mut broken = bytes[..end].to_vec();
                    broken[at] ^= 1;
                    assert_ne!(sum(&broken), before, "{name}: byte {at:#x}");
                }
            }
        }
    }

    /// The Tezro records carry the PROM table's mode words, matching the CPU's reset Config; the 1
    /// GHz one decodes by the formulas.
    #[test]
    fn the_tezro_records_carry_their_mode_words_and_the_configs_they_imply() {
        // Config bits 24:0 are the mode inputs; the cache sizes above are fixed.
        const CONFIG0_MODE_MASK: u32 = 0x01ff_ffff;
        // (mode word, clock MHz, Bedrock MHz = 200): the PROM table's rows.
        let rows = [(0x589bad85u32, 700u32, 0x6c9b_ad85u32), (0x549baf85, 800, 0x6c9b_af85), (0x569cb185, 900, 0x6c9c_b185)];
        let modules = [
            &crate::cpu::parts::R16000_700_EARLY_SYSCLK_200,
            &crate::cpu::parts::R16000_800_SYSCLK_200,
            &crate::cpu::parts::R16000_900_SYSCLK_200,
        ];
        for (((_, record), module), (word, mhz, config)) in TEZRO_RECORDS.iter().zip(modules).zip(rows) {
            assert_eq!(record.cpu_mode_word, word);
            assert_eq!(record.cpu_clock_hz, mhz * 1_000_000);
            assert_eq!(module.config(), config);
        }
        let field = |word: u32, lo: u32, bits: u32| (word >> lo) & ((1 << bits) - 1);
        let decoded = [(350, 4u32 << 20), (400, 4 << 20), (450, 8 << 20), (333, 16 << 20)];
        for ((name, r), (cache_mhz, cache_bytes)) in TEZRO_RECORDS.iter().zip(decoded) {
            let (w, mhz) = (r.cpu_mode_word, r.cpu_clock_hz / 1_000_000);
            assert_eq!(w & CONFIG0_MODE_MASK, r.reset_mode(), "{name}");
            assert_eq!((field(w, 0, 3), field(w, 7, 2), field(w, 13, 1), field(w, 15, 1)), (5, 3, 1, 1), "{name}: K0 PM SB BE");
            assert_eq!(field(w, 9, 4), 2 * mhz / 200 - 1, "{name}: EC = 2 * CPU / Bedrock - 1");
            assert_eq!(2 * mhz / (field(w, 19, 3) + 1), cache_mhz, "{name}: cache clock = 2 * CPU / (SC + 1)");
            assert_eq!(1u32 << (field(w, 16, 3) + 19), cache_bytes, "{name}: SS is 512 KiB << SS");
        }
        // The tap the PROM prints: tap[3:0] in bits 28:25, tap[4] at bit 22.
        let tap = |word: u32| field(word, 25, 4) | (field(word, 22, 1) << 4);
        assert_eq!(TEZRO_RECORDS.map(|(_, r)| tap(r.cpu_mode_word)), [0xc, 0xa, 0xb, 0x15]);
        assert_eq!(FirmwareRecord::TEZRO_1000.cpu_mode_word, 0x4aed_b385);
        assert_eq!(crate::cpu::parts::R16000_1000_SYSCLK_200.config(), 0x6ced_b385);
    }

    /// Reopening reapplies a refreshed record (a Fuel) and keeps an authored block (a Tezro's PROM
    /// rewrite) as stored.
    #[test]
    fn reopening_keeps_a_tezros_stored_block_and_refreshes_a_fuels() {
        let dir = crate::test_temp::TempPath::dir("flash-record");
        let fuel_path = dir.join("fuel.bin");
        drop(Flash::with_file(&factory_block(), &fuel_path, FirmwareRecord::TEZRO, &tm()).unwrap());
        let fuel = Flash::with_file(&[], &fuel_path, FirmwareRecord::FUEL, &tm()).unwrap().contents();
        assert_eq!(&fuel[0x64..0x68], &0x549aa985u32.to_be_bytes());
        assert_eq!(&fuel[0x90..0x94], &2u32.to_be_bytes(), "machine type: SN11");
        assert_eq!(std::fs::read(&fuel_path).unwrap(), fuel, "the store holds what the machine sees");
        let tezro_path = dir.join("tezro.bin");
        let seeded = Flash::with_file(&factory_block(), &tezro_path, FirmwareRecord::TEZRO, &tm()).unwrap().contents();
        assert_eq!(std::fs::read(&tezro_path).unwrap(), seeded, "the seed is what the store holds");
        let mut stored = seeded.clone();
        stored[0x64..0x68].copy_from_slice(&0x1234_5678u32.to_be_bytes());
        std::fs::write(&tezro_path, &stored).unwrap();
        let reopened = Flash::with_file(&factory_block(), &tezro_path, FirmwareRecord::TEZRO, &tm()).unwrap().contents();
        assert_eq!(reopened, stored);
    }
    /// The PROM programs through one view while executable aliases keep reading array bytes.
    #[test]
    fn programming_changes_shared_bytes_without_exposing_status_to_instruction_fetches() {
        {
            let f = Flash::new(&[], FirmwareRecord::FUEL, &tm()).unwrap();
            let local = f.boot_view();
            let remote = f.boot_view();
            let execute = f.array_view(0, PART_SIZE).unwrap();
            assert_eq!(local.write64(SECOND_POSITION, 0xf0), crate::traits::BUS_OK);
            for part in [0, SECOND_POSITION] {
                assert_eq!(local.write64(part + 8 * 0x55, 0x98), crate::traits::BUS_OK);
                assert_eq!(remote.read16(part + 0x20).data, b'Q' as u16);
                assert_eq!(remote.read16((SECOND_POSITION - part) + 0x20).data, 0xffff);
                assert_eq!(execute.read16(0x20).data, 0xffff);
                assert_eq!(remote.write64(part, 0xf0), crate::traits::BUS_OK);
                assert_eq!(local.write64(part + 8 * 0x555, 0xaa), crate::traits::BUS_OK);
                assert_eq!(
                    remote.write64(part + 8 * 0x2aa, 0x55),
                    crate::traits::BUS_OK
                );
                assert_eq!(local.write64(part + 8 * 0x555, 0xa0), crate::traits::BUS_OK);
                assert_eq!(
                    remote.write64(part + 4 * 0x200, 0x1234),
                    crate::traits::BUS_OK
                );
                assert_eq!(local.read16(part + 0x200).data, 0x1234);
            }
            assert_eq!(execute.read16(0x200).data, 0x1234);
            assert!(!local.read8(PART_SIZE as u64).is_ok());
        }
        {
            let f = Flash::new(&[], FirmwareRecord::FUEL, &tm()).unwrap();
            let v = f.boot_view();
            program(&v, 0, 0x200, 0x1234);
            program(&v, 0, 0x200, 0xf0ff);
            assert_eq!(v.read16(0x200).data, 0x1034);
            unlock(&v, 0);
            assert_eq!(v.write64(8 * 0x555, 0xa0), crate::traits::BUS_OK);
            let gen = f.generation();
            for (addr, value) in [
                (0x800, 0x10000),
                (0x804, 0),
                (64 << 20, 0),
            ] {
                assert_eq!(v.write64(addr, value), BUS_ERR);
            }
            assert_eq!(v.write16(0x800, 0), BUS_ERR);
            assert_eq!(f.generation(), gen);
            assert_eq!(v.write64(0x800, 0x00ff), crate::traits::BUS_OK);
            assert_eq!(v.read16(0x200).data, 0x0034);
            let execute = f.array_view(0, PART_SIZE).unwrap();
            unlock(&v, 0);
            assert_eq!(execute.write64(8 * 0x555, 0xa0), BUS_ERR);
            assert_eq!(v.write64(8 * 0x555, 0xa0), crate::traits::BUS_OK);
            assert_eq!(v.write64(0x808, 0x5555), crate::traits::BUS_OK);
            assert_eq!(execute.read16(0x202).data, 0x5555);
        }
        {
            let f = Flash::new(&[], FirmwareRecord::FUEL, &tm()).unwrap();
            let v = f.boot_view();
            assert_eq!(v.write64(0x550, 0x98), BUS_ERR);
            assert_eq!(v.read16(0x20).data, 0xffff);
            assert_eq!(v.write64(8 * 0x55, 0x98), BUS_OK);
            let expected = [
                0x51, 0x52, 0x59, 2, 0, 0, 0, 0, 0, 0, 0, 0x27, 0x36, 0, 0, 3, 0, 9, 0, 4, 0, 4, 0, 23,
                1, 0, 0, 0, 1, 0x7f, 0, 0, 1,
            ];
            for (index, value) in expected.into_iter().enumerate() {
                assert_eq!(v.read16(((index + 0x10) * 2) as u64).data, value);
            }
            assert_eq!(v.read16(0x100).data, 0);
            assert!(!v.read8(0x20).is_ok());
            assert!(!v.read16(0x21).is_ok());
            f.reset();
            assert_eq!(v.read16(0x20).data, 0xffff);
        }
    }
    /// Array reads share the reader lock; a busy part's status read takes the writer lock and
    /// toggles once.
    #[test]
    fn status_reads_toggle_once_each_while_other_threads_read_the_array() {
        let clock = crate::test_board::Stepped::new();
        let f = Flash::new(&[], FirmwareRecord::FUEL, &clock.tm).unwrap();
        let v = f.boot_view();
        program(&v, 0, 0x200, 0x1234);
        program(&v, SECOND_POSITION, 0x200, 0x5678);
        erase_select(&v, 0, 0x200);
        let execute = f.array_view(0, PART_SIZE).unwrap();
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    let (mut fetches, mut erased) = (0u32, false);
                    while fetches < 1000 || !done.load(Ordering::Acquire) {
                        // The stored word, until the erase lands; then erased.
                        match execute.read16(0x200).data {
                            0x1234 => assert!(!erased, "an erased word came back"),
                            0xffff => erased = true,
                            other => panic!("the alias read {other:#x}, not the array"),
                        }
                        assert_eq!(v.read16(SECOND_POSITION + 0x200).data, 0x5678, "the other position is in array mode");
                        fetches += 1;
                    }
                });
            }
            let mut last = v.read16(0x200).data;
            for _ in 0..20_000 {
                let now = v.read16(0x200).data;
                assert_eq!((last ^ now) & 0x44, 0x44, "each status read toggles once");
                last = now;
            }
            // The erase commits under the writer lock with readers about.
            clock.step(50_000 + 512_000_000);
            done.store(true, Ordering::Release);
        });
        assert_eq!(v.read16(0x200).data, 0xffff, "the erase completed");
        assert_eq!(execute.read16(0x200).data, 0xffff);
    }
    /// The erase timer's callback commits an erase to the array and the backing file with nothing touching the flash.
    #[test]
    fn an_erase_completes_with_the_cpu_idle() {
        let clock = crate::test_board::Stepped::new();
        let f = Flash::new(&[], FirmwareRecord::FUEL, &clock.tm).unwrap();
        let v = f.boot_view();
        program(&v, 0, 0x200, 0);
        erase_select(&v, 0, 0x200);
        f.erase_timer(0);
        assert_eq!(f.contents()[0x200], 0, "not before its time");
        clock.step(50_000 + 512_000_000);
        f.erase_timer(0);
        assert_eq!(f.contents()[0x200], 0xff);
    }
    /// The PROM polls erase completion and can reset the chip before selected sectors change.
    #[test]
    fn erase_completes_only_for_selected_sectors_and_reset_cancels_it() {
        let clock = crate::test_board::Stepped::new();
        let f = Flash::new(&[], FirmwareRecord::FUEL, &clock.tm).unwrap();
        let v = f.boot_view();
        program(&v, 0, 0x200, 0);
        program(&v, 0, 0x10000, 0);
        erase_select(&v, 0, 0x200);
        assert!(!v.read8(0x200).is_ok());
        let a = v.read16(0x200).data;
        let b = v.read16(0x200).data;
        assert_eq!((a ^ b) & 0x44, 0x44);
        let a = v.read16(0x10000).data;
        let b = v.read16(0x10000).data;
        assert_eq!((a ^ b) & 0x44, 0x40);
        clock.step(40_000);
        assert_eq!(v.write64(4 * 0x10000, 0x30), BUS_OK);
        clock.step(40_000);
        assert_eq!(v.read16(0x10000).data & 8, 0);
        assert_eq!(v.write64(SECOND_POSITION + 8 * 0x55, 0x98), BUS_OK);
        assert_eq!(v.read16(SECOND_POSITION + 0x20).data, b'Q' as u16);
        clock.step(10_000);
        assert_eq!(v.read16(0x200).data & 8, 8);
        assert_eq!(v.write64(0, 0xf0), BUS_OK);
        assert_eq!(v.read16(0x200).data & 0x80, 0);
        f.reset();
        clock.step(1 << 40);
        assert_eq!(v.read16(0x200).data, 0);
        assert_eq!(v.read16(0x10000).data, 0);
        assert_eq!(v.read16(SECOND_POSITION + 0x20).data, 0xffff);
        erase_select(&v, 0, 0x200);
        assert_eq!(v.write64(0, 0xf0), BUS_OK);
        clock.step(1 << 40);
        assert_eq!(v.read16(0x200).data, 0);
        erase_select(&v, 0, 0x200);
        assert_eq!(v.write64(4 * 0x10000, 0x30), BUS_OK);
        clock.step(50_000 + 512_000_000);
        assert_eq!(v.read16(0x200).data, 0xffff);
        assert_eq!(v.read16(0x10000).data, 0xffff);
        unlock(&v, 0);
        assert_eq!(v.write64(8 * 0x555, 0xa0), BUS_OK);
        f.reset();
        assert_eq!(v.write64(4 * 0x200, 0x1234), BUS_ERR);
        assert_eq!(v.read16(0x200).data, 0xffff);
        program(&v, 0, 0x200, 0);
        program(&v, 0, 0x10000, 0x3456);
        erase_select(&v, 0, 0x200);
        clock.step(50_000 + 512_000_000);
        assert_eq!(v.read16(0x200).data, 0xffff);
        assert_eq!(v.read16(0x10000).data, 0x3456);
    }
    /// Firmware updates persist across restarts without overwriting a supplied image.
    #[test]
    fn completed_programming_and_erases_survive_reopening_the_backing_file() {
        {
            let path = crate::test_temp::TempPath::new("bedrock-store");
            let mut bytes = vec![0x5a; FLASH_SIZE];
            bytes[PART_SIZE] = 0xc7;
            std::fs::write(&path, &bytes).unwrap();
            let f = Flash::with_file(&[0x11], &path, FirmwareRecord::FUEL, &tm()).unwrap();
            assert_eq!(f.contents()[0], 0x5a);
            assert_eq!(f.contents()[PART_SIZE], 0xc7);
            assert_eq!(std::fs::read(&path).unwrap(), f.contents());
            drop(f);
            std::fs::write(&path, [1, 2, 3]).unwrap();
            assert!(Flash::with_file(&[], &path, FirmwareRecord::FUEL, &tm()).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), [1, 2, 3]);
            std::fs::write(&path, []).unwrap();
            let g = Flash::with_file(&[0x34], &path, FirmwareRecord::FUEL, &tm()).unwrap();
            assert_eq!(g.contents()[0], 0x34);
            assert_eq!(std::fs::metadata(&path).unwrap().len(), FLASH_SIZE as u64);
            drop(g);
        }
        {
            let path = crate::test_temp::TempPath::new("amd-persist");
            std::fs::write(&path, []).unwrap();
            let f = Flash::with_file(&[], &path, FirmwareRecord::FUEL, &tm()).unwrap();
            let v = f.boot_view();
            program(&v, 0, 0x200, 0x1234);
            program(&v, SECOND_POSITION, (PART_SIZE - 2) as u64, 0x5678);
            drop(v);
            drop(f);
            let clock = crate::test_board::Stepped::new();
            let f = Flash::with_file(&[], &path, FirmwareRecord::FUEL, &clock.tm).unwrap();
            let v = f.boot_view();
            assert_eq!(v.read16(0x200).data, 0x1234);
            assert_eq!(
                v.read16(SECOND_POSITION + PART_SIZE as u64 - 2).data,
                0x5678
            );
            unlock(&v, SECOND_POSITION);
            assert_eq!(v.write64(SECOND_POSITION + 8 * 0x555, 0x80), BUS_OK);
            unlock(&v, SECOND_POSITION);
            assert_eq!(
                v.write64(SECOND_POSITION + 4 * (PART_SIZE as u64 - 2), 0x30),
                BUS_OK
            );
            clock.step(50_000 + 512_000_000);
            let _ = v.read16(SECOND_POSITION);
            drop(v);
            drop(f);
            let f = Flash::with_file(&[], &path, FirmwareRecord::FUEL, &tm()).unwrap();
            let v = f.boot_view();
            assert_eq!(v.read16(0x200).data, 0x1234);
            assert_eq!(
                v.read16(SECOND_POSITION + PART_SIZE as u64 - 2).data,
                0xffff
            );
        }
    }

    /// A host write failure preserves flash contents and is visible to the guest.
    #[test]
    fn failed_backing_writes_leave_array_bytes_unchanged() {
        {
            let f = Flash::new(&[], FirmwareRecord::FUEL, &tm()).unwrap();
            // A read-only descriptor makes writes fail without a special backend.
            let path = crate::test_temp::TempPath::new("amd-read-only");
            std::fs::write(&path, []).unwrap();
            f.st.write().backing = Some(FlashBacking::from_file(
                std::fs::File::open(&path).unwrap(),
                FLASH_SIZE,
            ));
            let v = f.boot_view();
            unlock(&v, 0);
            assert_eq!(v.write64(8 * 0x555, 0xa0), BUS_OK);
            assert_eq!(v.write64(4 * 0x200, 0x1234), BUS_ERR);
            assert_eq!(v.read16(0x200).data, 0xffff);
        }
        {
            let clock = crate::test_board::Stepped::new();
            let f = Flash::new(&[], FirmwareRecord::FUEL, &clock.tm).unwrap();
            let v = f.boot_view();
            program(&v, 0, 0x200, 0);
            let path =
                crate::test_temp::TempPath::new("amd-erase-failure");
            std::fs::write(&path, []).unwrap();
            f.st.write().backing = Some(FlashBacking::from_file(
                std::fs::File::open(&path).unwrap(),
                FLASH_SIZE,
            ));
            erase_select(&v, 0, 0x200);
            clock.step(50_000 + 512_000_000);
            assert_eq!(v.read16(0x200).data & 0x20, 0x20);
            assert_eq!(f.contents()[0x200], 0);
            assert_eq!(v.write64(0, 0xf0), BUS_OK);
            assert_eq!(v.read16(0x200).data, 0);
        }
    }

    /// A flash with an erase in flight on its first part and a program half unlocked on its second
    /// saves, loads into a fresh store with its clock restored, and saves again to the same state;
    /// the restored bytes land in the backing file, and both then finish the erase at the same
    /// time and take the same program.
    #[test]
    fn save_load_save_round_trips_an_erase_in_flight() {
        let a = crate::test_board::Stepped::new();
        let src = Flash::new(&[], FirmwareRecord::FUEL, &a.tm).unwrap();
        src.start();
        let sv = src.boot_view();
        a.step(1_000_000);
        program(&sv, 0, 0x200, 0);
        program(&sv, SECOND_POSITION, 0x40, 0x1234);
        erase_select(&sv, 0, 0x200);
        unlock(&sv, SECOND_POSITION);
        a.step(20_000);
        let saved = src.save_state();
        src.stop();

        let dir = crate::test_temp::TempPath::dir("bedrock-flash-snap");
        let path = dir.join("flash.bin");
        let b = crate::test_board::Stepped::new();
        b.step(1_020_000);
        let dst = Flash::with_file(&[0x77], &path, FirmwareRecord::FUEL, &b.tm).unwrap();
        dst.power_on();
        dst.restore_contents(&src.contents()).unwrap();
        dst.load_state(&saved).unwrap();
        assert_eq!(dst.save_state(), saved);
        assert_eq!(std::fs::read(&path).unwrap(), src.contents(), "the backing file holds the restored bytes");
        assert!(dst.restore_contents(&[0; 3]).is_err());

        src.start();
        dst.start();
        let dv = dst.boot_view();
        for _ in 0..2 {
            assert_eq!(dv.read16(0x200).data, sv.read16(0x200).data, "the same status toggle");
        }
        assert_ne!(dv.read16(0x200).data, 0xffff, "the erase is still running");
        let _ = sv.read16(0x200);
        for (clock, v) in [(&a, &sv), (&b, &dv)] {
            assert_eq!(v.write64(SECOND_POSITION + 8 * 0x555, 0xa0), BUS_OK);
            assert_eq!(v.write64(SECOND_POSITION + 4 * 0x42, 0x00ff), BUS_OK);
            clock.step(50_000 + 512_000_000);
        }
        assert_eq!(dst.contents(), src.contents());
        assert_eq!(dv.read16(0x200).data, 0xffff, "the erase completed after the load");
        assert_eq!(dv.read16(SECOND_POSITION + 0x42).data, 0x00ff);
        assert_eq!(std::fs::read(&path).unwrap(), dst.contents());
        assert_eq!(dst.save_state(), src.save_state());
        assert!(crate::sn::NodeSnapshot::snapshot_refusal(&*dst).is_none());
        assert!(dst.load_state(&StateTable::new().value("parts", toml::Value::Array(vec![])).build()).is_err());
        dst.stop();
        src.stop();
    }
}
