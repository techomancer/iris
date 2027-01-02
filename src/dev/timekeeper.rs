//! The M48T35-compatible Timekeeper (the Origin, Onyx2 and Fuel system boards')
//! exposes 32 KiB of byte-wide NVRAM and calendar registers at the end of that
//! window. The guest reads the clock independently of processor byte order, and
//! software can stage clock changes through the control register before
//! committing them.
//!
//! # What is approximated here
//!
//! Host time and a persisted sidecar stand in for the battery-backed clock.
//! The model does not reproduce the physical oscillator or battery behavior.
//!
//! Ported from hw/rtc/m48t35.c in jamesbraid/qemu-sgi-origami.

use crate::traits::{BusDevice, BusRead8, Device, Resettable, Saveable, BUS_ERR, BUS_OK};
use crate::snapshot::{field_bool, field_bytes, field_u64, field_u64s, StateTable};
use parking_lot::Mutex;
use crate::dev::battery_clock::{self, unix_now, YearBase};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::clock::Clock;

pub const SIZE: usize = 0x8000;
pub mod reg {
    pub const CONTROL: usize = 0x7ff8;
    pub const SECONDS: usize = 0x7ff9;
    pub const MINUTES: usize = 0x7ffa;
    pub const HOURS: usize = 0x7ffb;
    pub const CLOCK_WRITE: usize = 0x7ffc;
    pub const DAY: usize = 0x7ffd;
    pub const MONTH: usize = 0x7ffe;
    pub const YEAR: usize = 0x7fff;
}
pub const CONTROL: usize = reg::CONTROL;
/// Where the IP27 and IP35 PROMs keep the letter of their `console` variable:
/// `d` for the serial port, `g` for the graphics board. Read out of the files
/// the built-in PROMs write (BaseIO 6.156, IP35 6.210).
pub const PROM_CONSOLE: usize = 0xf;
/// How long a new store goes unwritten before the firmware is taken to have
/// finished writing its defaults. The PROMs write them within a second, each
/// followed by a read of the whole store for the checksum.
const SETTLED: std::time::Duration = std::time::Duration::from_secs(2);
const CENTURY: i64 = 36525 * 86400;
const MAGIC: &[u8; 8] = b"M48TREF1";
const NS_PER_SEC: i64 = 1_000_000_000;
fn bcd(v: i64) -> u8 {
    ((v / 10) * 16 + v % 10) as u8
}
fn unbcd(v: u8) -> i64 {
    i64::from((v >> 4) * 10 + (v & 15))
}
fn month_days(y: i64, m: i64) -> i64 {
    match m {
        2 => 28 + i64::from(y % 4 == 0),
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}
#[derive(Clone, Copy)]
struct Calendar {
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
    second: i64,
}
impl Calendar {
    fn seconds(self) -> i64 {
        let year = (self.year + (self.month - 1).div_euclid(12)).rem_euclid(100);
        let month = (self.month - 1).rem_euclid(12) + 1;
        let mut days = year * 365 + (year + 3) / 4 + self.day - 1;
        for m in 1..month {
            days += month_days(year, m);
        }
        (days * 86400 + self.hour * 3600 + self.minute * 60 + self.second).rem_euclid(CENTURY)
    }
    fn from_seconds(t: i64) -> Self {
        let t = t.rem_euclid(CENTURY);
        let mut days = t / 86400;
        let mut year = 0;
        while days >= 365 + i64::from(year % 4 == 0) {
            days -= 365 + i64::from(year % 4 == 0);
            year += 1;
        }
        let mut month = 1;
        while days >= month_days(year, month) {
            days -= month_days(year, month);
            month += 1;
        }
        Self {
            year,
            month,
            day: days + 1,
            hour: t / 3600 % 24,
            minute: t / 60 % 60,
            second: t % 60,
        }
    }
}
fn saved_calendar(image: &[u8]) -> Option<Calendar> {
    if image.len() != SIZE {
        return None;
    }
    let values = [
        image[0x7ff9] & 0x7f,
        image[0x7ffa],
        image[0x7ffb],
        image[0x7ffd],
        image[0x7ffe],
        image[0x7fff],
    ];
    let limits = [(0, 59), (0, 59), (0, 23), (1, 31), (1, 12), (0, 99)];
    let valid = values
        .iter()
        .zip(limits)
        .all(|(&v, (lo, hi))| v & 15 <= 9 && v >> 4 <= 9 && (lo..=hi).contains(&unbcd(v)));
    if !valid {
        return None;
    }
    Some(Calendar {
        second: unbcd(values[0]),
        minute: unbcd(values[1]),
        hour: unbcd(values[2]),
        day: unbcd(values[3]),
        month: unbcd(values[4]),
        year: unbcd(values[5]),
    })
}
struct State {
    cells: Vec<u8>,
    offset: i64,
    stopped: Option<i64>,
    frozen: Option<i64>,
    staged: Option<(Calendar, bool)>,
    file: Option<PathBuf>,
    /// The machine clock's reading when the part's seconds started counting.
    /// Signed: a snapshot loaded early in a clock's life puts it before zero.
    born_ns: i64,
    /// The backing file did not exist, or held nothing, when it was bound:
    /// the firmware will find the store empty and write its defaults.
    fresh: bool,
    /// The console letter the store starts with in place of the firmware's
    /// `d`, while the store is still as new ([`Timekeeper::restart_on_console`]).
    console: Option<u8>,
    /// The firmware is writing its defaults into the new store, the console
    /// letter among them: when the store was last written (the machine
    /// clock), for the restart that follows once it has gone quiet.
    settling: Option<u64>,
    /// How to reset the machine, and the timers the wait runs on.
    restart: Option<Restart>,
}
type Restart = (Arc<crate::hptimer::TimerManager>, Arc<dyn Fn() + Send + Sync>, std::sync::Weak<Timekeeper>);
impl State {
    fn running(&self, host: i64) -> i64 {
        self.stopped
            .unwrap_or_else(|| (host + self.offset).rem_euclid(CENTURY))
    }
    fn calendar(&self, host: i64) -> Calendar {
        Calendar::from_seconds(self.frozen.unwrap_or_else(|| self.running(host)))
    }
}

/// The part has no century digits, so only a year to count from will do.
fn first_year(base: YearBase) -> Result<i64, String> {
    match base {
        YearBase::From(year) => Ok(i64::from(year)),
        YearBase::Gregorian => Err("Timekeeper: the M48T35 has no century digits, so it needs YearBase::From".into()),
    }
}

/// Ordinary storage starts blank; the guest owns it.
/// The lower candidate clock addresses are independent RAM, with no aliases.
pub struct Timekeeper {
    initial_epoch: i64,
    st: Mutex<State>,
    /// The machine clock, and its reading when the part was made.
    clock: Clock,
}
impl Timekeeper {
    /// The part seeded with the host's date, running on the machine `clock`.
    /// `base` is the year the two-digit year cell counts from.
    pub fn new_on(clock: Clock, base: YearBase) -> Result<Self, String> {
        let host = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_secs() as i64;
        // Gregorian host date, used only to initialize the part's own calendar.
        let mut days = host / 86400;
        let mut year = 1970;
        loop {
            let n = 365 + i64::from(year % 4 == 0 && (year % 100 != 0 || year % 400 == 0));
            if days < n {
                break;
            }
            days -= n;
            year += 1;
        }
        let mut month = 1;
        while days >= month_days(year, month) {
            days -= month_days(year, month);
            month += 1;
        }
        let t = Self::at_on(
            clock,
            base,
            year,
            month,
            days + 1,
            host / 3600 % 24,
            host / 60 % 60,
            host % 60,
        )?;
        Ok(t)
    }
    /// Open authoritative saved clock state before applying new-store year limits.
    pub fn with_nvram_file(path: &Path, base: YearBase, clock: Clock) -> Result<Self, String> {
        Self::backed(path, base, Self::new_on(clock.clone(), base), clock)
    }
    fn backed(path: &Path, base: YearBase, initial: Result<Self, String>, clock: Clock) -> Result<Self, String> {
        let saved = match std::fs::read(path) {
            Ok(v) => v,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e.to_string()),
        };
        let part = if saved_calendar(&saved).is_some() {
            // This seed is replaced by the authoritative image before exposure.
            Self::at_on(clock, base, first_year(base)?, 1, 1, 0, 0, 0)?
        } else {
            initial?
        };
        part.set_nvram_file(path)?;
        Ok(part)
    }
    /// A deterministic initial date; subsequent seconds follow the machine `clock`.
    pub fn at_on(
        clock: Clock,
        base: YearBase,
        year: i64,
        month: i64,
        day: i64,
        hour: i64,
        minute: i64,
        second: i64,
    ) -> Result<Self, String> {
        let base = first_year(base)?;
        if !(base..base + 100).contains(&year) {
            return Err(format!("Timekeeper: initial year is outside {base}-{}", base + 99));
        }
        if !(1..=12).contains(&month)
            || !(1..=month_days(year, month)).contains(&day)
            || !(0..24).contains(&hour)
            || !(0..60).contains(&minute)
            || !(0..60).contains(&second)
        {
            return Err("Timekeeper: invalid initial calendar".into());
        }
        let epoch = Calendar {
            year: year - base,
            month,
            day,
            hour,
            minute,
            second,
        }
        .seconds();
        let born_ns = clock.now() as i64;
        Ok(Self {
            initial_epoch: epoch,
            st: Mutex::new(State {
                cells: vec![0; SIZE],
                offset: epoch,
                stopped: None,
                frozen: None,
                staged: None,
                file: None,
                born_ns,
                fresh: false,
                console: None,
                settling: None,
                restart: None,
            }),
            clock,
        })
    }
    fn host(&self, st: &State) -> i64 {
        (self.clock.now() as i64 - st.born_ns).div_euclid(NS_PER_SEC)
    }
    #[cfg(test)]
    fn advance_for_test(&self, seconds: i64) {
        self.clock.step(seconds as u64 * 1_000_000_000);
    }

    fn image(st: &State, host: i64, saved_at: i64) -> (Vec<u8>, [u8; 16]) {
        let c = Calendar::from_seconds(st.running(host));
        let mut image = st.cells.clone();
        image[CONTROL + 1] = bcd(c.second) | if st.stopped.is_some() { 0x80 } else { 0 };
        image[CONTROL + 2] = bcd(c.minute);
        image[CONTROL + 3] = bcd(c.hour);
        image[CONTROL + 5] = bcd(c.day);
        image[CONTROL + 6] = bcd(c.month);
        image[CONTROL + 7] = bcd(c.year);
        let reference = battery_clock::encode(MAGIC, saved_at, None).try_into().unwrap();
        (image, reference)
    }
    /// Export the exact raw image and companion clock reference, without changing RAM.
    pub fn persistence_image_at(&self, saved_at: i64) -> (Vec<u8>, [u8; 16]) {
        let st = self.st.lock();
        Self::image(&st, self.host(&st), saved_at)
    }
    /// Restore validated storage. Invalid/unwritten clock cells keep the initial clock.
    /// A missing/invalid reference adds no elapsed time, matching the model's policy.
    pub fn restore_image_at(
        &self,
        image: &[u8],
        reference: Option<&[u8]>,
        now: i64,
    ) -> Result<(), String> {
        if image.len() != SIZE {
            return Err(format!(
                "Timekeeper: backing image has {} bytes, expected {SIZE}",
                image.len()
            ));
        }
        if reference.is_some_and(|r| r.len() < 16) {
            return Err("Timekeeper: clock reference is shorter than 16 bytes".into());
        }
        let mut st = self.st.lock();
        st.cells.copy_from_slice(image);
        st.frozen = None;
        st.staged = None;
        st.stopped = None;
        if let Some(c) = saved_calendar(image) {
            let stopped = image[0x7ff9] & 0x80 != 0;
            let elapsed = reference
                .and_then(|r| battery_clock::decode(r, MAGIC, false))
                .map_or(0, |r| r.elapsed(now));
            let epoch = (c.seconds()
                + if stopped {
                    0
                } else {
                    elapsed.rem_euclid(CENTURY)
                })
            .rem_euclid(CENTURY);
            st.offset = epoch - self.host(&st);
            if stopped {
                st.stopped = Some(epoch);
            }
        } else {
            st.offset = self.initial_epoch;
            crate::dlog!(crate::devlog::LogModule::Rtc, "Timekeeper: unwritten or invalid clock cells; following initial clock");
        }
        Ok(())
    }
    /// Bind a raw store and its `.clock` companion. Validate both before creating either.
    pub fn set_nvram_file(&self, path: &Path) -> Result<(), String> {
        let clock_path = battery_clock::companion(path);
        let image = match std::fs::read(path) {
            Ok(v) => Some(v),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.to_string()),
        };
        if image.as_ref().is_some_and(|v| v.len() != SIZE) {
            return Err("Timekeeper: backing image must contain exactly 32768 bytes".into());
        }
        let reference = match std::fs::read(&clock_path) {
            Ok(v) => Some(v),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.to_string()),
        };
        if reference.as_ref().is_some_and(|v| v.len() < 16) {
            return Err("Timekeeper: clock reference is shorter than 16 bytes".into());
        }
        if let Some(image) = image.as_ref() {
            self.restore_image_at(image, reference.as_deref(), unix_now())?;
        }
        self.st.lock().fresh = image.as_ref().is_none_or(|v| v.iter().all(|&b| b == 0));
        use std::io::Write;
        if image.is_none() {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .and_then(|mut f| f.write_all(&vec![0; SIZE]))
                .map_err(|e| e.to_string())?;
        }
        if reference.is_none() {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(clock_path)
                .and_then(|mut f| f.write_all(&[0; 16]))
                .map_err(|e| e.to_string())?;
        }
        self.st.lock().file = Some(path.to_path_buf());
        Ok(())
    }
    /// A machine with a graphics board and a keyboard leaves the factory with
    /// its console on them. The IP27 and IP35 PROMs write `console=d` when
    /// they find the store empty, and a machine then shows its menu on the
    /// serial port and nothing on the screen until someone types `setenv
    /// console g` there. So while the store is as new, the `d` the firmware
    /// writes at [`PROM_CONSOLE`] is kept as `letter`. The PROM works its
    /// checksum out from what it reads back, so the store stays valid. It
    /// has chosen its console by then, though, so once it has written the
    /// rest of its defaults ([`SETTLED`] without a write) the machine is
    /// reset through `reset`, and comes up on the console the store names.
    /// A store with anything in it is left alone.
    pub fn restart_on_console(self: &Arc<Self>, letter: u8, timers: &Arc<crate::hptimer::TimerManager>, reset: Box<dyn Fn() + Send + Sync>) {
        let mut st = self.st.lock();
        if st.fresh {
            st.console = Some(letter);
            st.restart = Some((timers.clone(), Arc::from(reset), Arc::downgrade(self)));
        }
    }
    /// The firmware wrote the console letter: wait for the store to go quiet,
    /// then reset the machine.
    fn settle((timers, reset, me): Restart) {
        timers.add_one_shot(SETTLED, move || {
            use crate::hptimer::TimerReturn;
            let Some(me) = me.upgrade() else { return TimerReturn::Delete };
            let mut st = me.st.lock();
            let Some(last) = st.settling else { return TimerReturn::Delete };
            let quiet = std::time::Duration::from_nanos(me.clock.now().saturating_sub(last));
            if quiet < SETTLED {
                return TimerReturn::RescheduleOneShot(SETTLED - quiet);
            }
            st.settling = None;
            drop(st);
            reset();
            TimerReturn::Delete
        });
    }
    pub fn flush_nvram(&self) -> Result<(), String> {
        let st = self.st.lock();
        if let Some(path) = &st.file {
            let (image, reference) = Self::image(&st, self.host(&st), unix_now());
            crate::nv_storage::save(&path.to_string_lossy(), &image).map_err(|e| e.to_string())?;
            use std::io::Write;
            std::fs::OpenOptions::new()
                .write(true)
                .open(battery_clock::companion(path))
                .and_then(|mut f| f.write_all(&reference))
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}
impl BusDevice for Timekeeper {
    fn read8(&self, addr: u64) -> BusRead8 {
        let Ok(a) = usize::try_from(addr) else {
            return BusRead8::err();
        };
        if a >= SIZE {
            return BusRead8::err();
        }
        let st = self.st.lock();
        let c = st.calendar(self.host(&st));
        let data = match a {
            reg::SECONDS => bcd(c.second) | if st.stopped.is_some() { 0x80 } else { 0 },
            reg::MINUTES => bcd(c.minute),
            reg::HOURS => bcd(c.hour),
            reg::DAY => bcd(c.day),
            reg::MONTH => bcd(c.month),
            reg::YEAR => bcd(c.year),
            _ => st.cells[a],
        };
        BusRead8 {
            status: BUS_OK,
            data,
        }
    }
    fn write8(&self, addr: u64, val: u8) -> u32 {
        let Ok(a) = usize::try_from(addr) else {
            return BUS_ERR;
        };
        if a >= SIZE {
            return BUS_ERR;
        }
        let mut st = self.st.lock();
        let host = self.host(&st);
        let old_control = st.cells[CONTROL];
        let transfer = a == CONTROL && st.cells[CONTROL] & 0x80 != 0 && val & 0x80 == 0;
        let mut started = None;
        if a == CONTROL {
            let old = st.cells[a];
            if val & 0x40 != 0 && old & 0x40 == 0 {
                st.frozen = Some(st.running(host));
            } else if val & 0x40 == 0 {
                st.frozen = None;
            }
            if val & 0x80 != 0 && old & 0x80 == 0 {
                st.staged = Some((st.calendar(host), st.stopped.is_some()));
            } else if val & 0x80 == 0 && old & 0x80 != 0 {
                if let Some((c, stop)) = st.staged.take() {
                    let t = c.seconds();
                    st.offset = t - host;
                    st.stopped = if stop { Some(t) } else { None };
                }
            }
            st.cells[a] = val;
        } else if a > CONTROL {
            if a == reg::CLOCK_WRITE && st.staged.is_some() {
                st.cells[a] = val;
            } else if let Some((c, stop)) = &mut st.staged {
                match a {
                    reg::SECONDS => {
                        c.second = unbcd(val & 0x7f);
                        *stop = val & 0x80 != 0;
                    }
                    reg::MINUTES => c.minute = unbcd(val),
                    reg::HOURS => c.hour = unbcd(val),
                    reg::DAY => c.day = unbcd(val),
                    reg::MONTH => c.month = unbcd(val),
                    reg::YEAR => c.year = unbcd(val),
                    _ => {}
                }
            } else {
                crate::dlog!(crate::devlog::LogModule::Rtc, "Timekeeper: clock write at {a:#x} without write enable");
            }
        } else {
            st.cells[a] = match st.console {
                Some(letter) if a == PROM_CONSOLE && val == b'd' => {
                    st.console = None;
                    started = st.restart.take();
                    st.settling = Some(self.clock.now());
                    letter
                }
                _ => val,
            };
            if st.settling.is_some() {
                st.settling = Some(self.clock.now());
            }
        }
        if !transfer
            && (a < CONTROL
                || a == CONTROL && (old_control ^ val) & !0xc0 != 0
                || a == reg::CLOCK_WRITE && st.staged.is_some())
        {
            // Ordinary storage writes must not save or replace the clock cells.
            if let Some(path) = &st.file {
                use std::io::{Seek, SeekFrom, Write};
                let result =
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(path)
                        .and_then(|mut f| {
                            f.seek(SeekFrom::Start(a as u64))?;
                            f.write_all(&[st.cells[a]])
                        });
                if let Err(e) = result {
                    log::error!("Timekeeper: backing write failed: {e}");
                }
            }
        }
        drop(st);
        if let Some(restart) = started {
            Self::settle(restart);
        }
        if transfer {
            if let Err(e) = self.flush_nvram() {
                log::error!("Timekeeper: clock save failed: {e}");
            }
        }
        BUS_OK
    }
}
impl Resettable for Timekeeper {
    fn power_on(&self) {
        let mut st = self.st.lock();
        st.frozen = None;
        st.staged = None;
        st.cells[CONTROL] &= !0xc0;
    }
}
/// The part for a snapshot: every cell, and the clock as the offset of its
/// seconds from the machine clock plus how far into the current second the
/// machine clock was, so a restored clock runs on from the very moment of the
/// save. A read freeze, a stop and a staged clock write in progress are kept.
/// Loading also rewrites the configured NVRAM file and its clock reference,
/// so the file holds what the guest's part holds.
///
/// Not saved: the backing file's path (the machine's configuration) and the
/// initial date the part was built with, which only an unwritten image falls
/// back to when a file is opened.
impl Saveable for Timekeeper {
    fn save_state(&self) -> toml::Value {
        let st = self.st.lock();
        let elapsed = self.clock.now() as i64 - st.born_ns;
        let (staged, (cal, staged_stop)) = match st.staged {
            Some(s) => (true, s),
            None => (false, (Calendar::from_seconds(0), false)),
        };
        StateTable::new()
            .u8s("cells", &st.cells)
            .u64("offset", st.offset as u64)
            .u64("elapsed_ns", elapsed as u64)
            .bool("stopped", st.stopped.is_some())
            .u64("stopped_at", st.stopped.unwrap_or(0) as u64)
            .bool("frozen", st.frozen.is_some())
            .u64("frozen_at", st.frozen.unwrap_or(0) as u64)
            .bool("staged", staged)
            .u64s("staged_calendar", &[cal.year, cal.month, cal.day, cal.hour, cal.minute, cal.second].map(|v| v as u64))
            .bool("staged_stop", staged_stop)
            .build()
    }

    /// Called with the machine stopped, its clock restored, and the part powered on.
    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let cells = field_bytes(v, "cells")?;
        if cells.len() != SIZE {
            return Err(format!("cells: {} bytes, expected {SIZE}", cells.len()));
        }
        let offset = field_u64(v, "offset")? as i64;
        let elapsed = field_u64(v, "elapsed_ns")? as i64;
        let stopped = field_bool(v, "stopped")?.then_some(field_u64(v, "stopped_at")? as i64);
        let frozen = field_bool(v, "frozen")?.then_some(field_u64(v, "frozen_at")? as i64);
        let staged = if field_bool(v, "staged")? {
            let [year, month, day, hour, minute, second] = field_u64s::<6>(v, "staged_calendar")?.map(|v| v as i64);
            Some((Calendar { year, month, day, hour, minute, second }, field_bool(v, "staged_stop")?))
        } else {
            None
        };
        {
            let mut st = self.st.lock();
            st.cells.copy_from_slice(&cells);
            st.offset = offset;
            st.born_ns = (self.clock.now() as i64).wrapping_sub(elapsed);
            st.stopped = stopped;
            st.frozen = frozen;
            st.staged = staged;
            // A loaded store is not the new one the firmware would set up.
            st.fresh = false;
            st.console = None;
            st.restart = None;
        }
        self.flush_nvram().map_err(|e| format!("Timekeeper: rewriting the NVRAM file: {e}"))
    }
}

impl Device for Timekeeper {
    fn start(&self) {}
    fn step(&self, _cycles: u64) {}
    fn is_running(&self) -> bool {
        false
    }
    fn stop(&self) {
        if let Err(e) = self.flush_nvram() {
            log::error!("Timekeeper: saving failed: {e}");
        }
    }
}
impl Drop for Timekeeper {
    fn drop(&mut self) {
        Device::stop(self);
    }
}
#[cfg(test)]
mod tests {
    // Cases ported from tests/qtest/sn1-fuel-test.c in jamesbraid/qemu-sgi-origami.
    use super::*;
    use crate::traits::{BusDevice, Resettable};

    fn at(year: i64, month: i64, day: i64, hour: i64, minute: i64, second: i64) -> Result<Timekeeper, String> {
        Timekeeper::at_on(Clock::stepped(), YearBase::From(1968), year, month, day, hour, minute, second)
    }

    /// With no century digits the part cannot count from the host's own year.
    #[test]
    fn a_gregorian_year_base_is_refused() {
        assert!(Timekeeper::at_on(Clock::stepped(), YearBase::Gregorian, 2026, 1, 1, 0, 0, 0).is_err());
    }

    /// A snapshot loaded into a new store brings a store the firmware has already set
    /// up: its `d` is the user's, and nothing restarts the machine.
    #[test]
    fn a_loaded_store_is_not_new() {
        let dir = crate::test_temp::TempPath::dir("timekeeper-console-load");
        let timers = Arc::new(crate::hptimer::TimerManager::new());
        let saved = Timekeeper::with_nvram_file(&dir.join("old.bin"), YearBase::From(1968), Clock::stepped()).unwrap();
        saved.write8(PROM_CONSOLE as u64, b'd');
        let state = saved.save_state();
        let t = Arc::new(Timekeeper::with_nvram_file(&dir.join("new.bin"), YearBase::From(1968), Clock::stepped()).unwrap());
        t.restart_on_console(b'g', &timers, Box::new(|| panic!("a loaded store restarts nothing")));
        t.load_state(&state).unwrap();
        t.write8(PROM_CONSOLE as u64, b'd');
        assert_eq!(t.read8(PROM_CONSOLE as u64).data, b'd');
    }

    /// A new store keeps the console letter it was given where the PROM writes
    /// its `d`, once, and the machine is reset when the store has gone quiet.
    /// A store that holds anything keeps what the PROM writes.
    #[test]
    fn a_new_store_starts_on_the_console_it_is_given() {
        use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
        let dir = crate::test_temp::TempPath::dir("timekeeper-console");
        let timers = Arc::new(crate::hptimer::TimerManager::new());
        let resets = Arc::new(AtomicU32::new(0));
        let part = |name: &str, clock: Clock| {
            let t = Arc::new(Timekeeper::with_nvram_file(&dir.join(name), YearBase::From(1968), clock).unwrap());
            let resets = resets.clone();
            t.restart_on_console(b'g', &timers, Box::new(move || {
                resets.fetch_add(1, SeqCst);
            }));
            t
        };
        let clock = Clock::stepped();
        let new = part("new.bin", clock.clone());
        new.write8(0x10, b'/');
        new.write8(PROM_CONSOLE as u64, b'd');
        assert_eq!(new.read8(PROM_CONSOLE as u64).data, b'g');
        assert_eq!(std::fs::read(dir.join("new.bin")).unwrap()[PROM_CONSOLE], b'g', "the file has what the PROM reads back");
        new.write8(PROM_CONSOLE as u64, b'd');
        assert_eq!(new.read8(PROM_CONSOLE as u64).data, b'd', "a later `setenv console d` is the user's");
        assert_eq!(resets.load(SeqCst), 0, "not while the PROM may still be writing");
        clock.step(3_000_000_000);
        let waited = std::time::Instant::now();
        while resets.load(SeqCst) == 0 && waited.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(resets.load(SeqCst), 1);

        let mut image = vec![0u8; SIZE];
        image[PROM_CONSOLE] = b'd';
        std::fs::write(dir.join("used.bin"), &image).unwrap();
        let used = part("used.bin", Clock::stepped());
        used.write8(PROM_CONSOLE as u64, b'd');
        assert_eq!(used.read8(PROM_CONSOLE as u64).data, b'd');
        std::thread::sleep(SETTLED + std::time::Duration::from_millis(300));
        assert_eq!(resets.load(SeqCst), 1, "a store in use resets nothing");
    }

    /// The guest can freeze, stop, stage, and resume the M48T35 calendar.
    #[test]
    fn clock_control_freezes_stops_and_resets_the_calendar() {
        let t = at(2067, 12, 31, 23, 59, 59).unwrap();
        t.write8(0x7f8, 0x42);
        t.write8(CONTROL as u64, 0x40);
        t.advance_for_test(2);
        assert_eq!(t.read8(reg::YEAR as u64).data, 0x99);
        t.power_on();
        assert_eq!(t.read8(CONTROL as u64).data, 0);
        assert_eq!(t.read8(reg::YEAR as u64).data, 0);
        assert_eq!(t.read8(reg::MONTH as u64).data, 1);
        assert_eq!(t.read8(reg::DAY as u64).data, 1);
        assert_eq!(t.read8(0x7f8).data, 0x42);
        t.write8(CONTROL as u64, 0x80);
        t.write8(reg::SECONDS as u64, 0x89);
        t.write8(CONTROL as u64, 0);
        t.advance_for_test(60);
        assert_eq!(t.read8(reg::SECONDS as u64).data, 0x89);
    }

    /// A restored guest clock advances by host elapsed time unless its stop bit was saved.
    #[test]
    fn restored_clock_accounts_for_elapsed_time_unless_stopped() {
        for stopped in [false, true] {
            let t = at(2024, 2, 28, 23, 59, 59).unwrap();
            t.write8(0x7ff0, 0xa5);
            if stopped {
                t.write8(CONTROL as u64, 0x80);
                t.write8(reg::SECONDS as u64, 0x85);
                t.write8(CONTROL as u64, 0);
            }
            let (image, reference) = t.persistence_image_at(100);
            let restored = at(2026, 1, 1, 0, 0, 0).unwrap();
            restored.restore_image_at(&image, Some(&reference), 102).unwrap();
            assert_eq!(restored.read8(reg::DAY as u64).data, if stopped { 0x28 } else { 0x29 });
            assert_eq!(restored.read8(reg::SECONDS as u64).data, if stopped { 0x85 } else { 1 });
            assert_eq!(restored.read8(0x7ff0).data, 0xa5);
            assert!(restored.restore_image_at(&image[..2048], None, 102).is_err());
        }
    }

    /// NVRAM persists across emulator restarts, and malformed backing images are rejected.
    #[test]
    fn backed_nvram_preserves_saved_state_and_rejects_invalid_images() {
        let dir = std::env::current_exe().unwrap().parent().unwrap()
            .join(format!("timekeeper-test-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("nvram");
        let t = at(2026, 1, 1, 0, 0, 0).unwrap();
        t.set_nvram_file(&path).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), vec![0; SIZE]);
        t.write8(0x7f8, 0x42);
        assert_eq!(std::fs::read(&path).unwrap()[0x7f8], 0x42);
        t.flush_nvram().unwrap();
        drop(t);
        // Saved clock state is authoritative even if the host date is out of range.
        let restored = Timekeeper::backed(&path, YearBase::From(1968), at(2068, 1, 1, 0, 0, 0), Clock::stepped()).unwrap();
        restored.power_on();
        assert_eq!(restored.read8(0x7f8).data, 0x42);
        assert_eq!(restored.read8(reg::YEAR as u64).data, 0x58);
        drop(restored);
        std::fs::remove_file(dir.join("nvram.clock")).unwrap();
        std::fs::write(&path, [0xa5; 2048]).unwrap();
        assert!(Timekeeper::backed(&path, YearBase::From(1968), at(2026, 1, 1, 0, 0, 0), Clock::stepped()).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), vec![0xa5; 2048]);
        assert!(!dir.join("nvram.clock").exists());
        std::fs::remove_file(&path).unwrap();
        assert!(Timekeeper::backed(&path, YearBase::From(1968), at(2068, 1, 1, 0, 0, 0), Clock::stepped()).is_err());
        assert!(!path.exists());
        std::fs::remove_dir(dir).unwrap();
    }

    /// A snapshot carries every cell, the running clock to the nanosecond, a
    /// read freeze and a staged clock write: save, load into a fresh part on a
    /// clock at another time, and save again gives the same state, the guest
    /// reads the same bytes, the two clocks tick over together, and the
    /// configured NVRAM file is rewritten with the loaded cells.
    #[test]
    fn save_load_save_round_trips_and_rewrites_the_file() {
        let clock = Clock::stepped();
        let src = Timekeeper::at_on(clock.clone(), YearBase::From(1968), 2026, 3, 4, 5, 6, 7).unwrap();
        src.write8(0x100, 0x5a);
        src.write8(0x7ff0, 0xa5);
        clock.step(700_000_000);
        src.write8(CONTROL as u64, 0x40);
        src.write8(CONTROL as u64, 0xc0);
        src.write8(reg::MINUTES as u64, 0x30);
        let saved = src.save_state();

        let dir = std::env::temp_dir().join(format!("iris-timekeeper-snap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nvram");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(dir.join("nvram.clock"));
        let clock2 = Clock::stepped();
        clock2.step(3_300_000_000);
        let dst = Timekeeper::at_on(clock2.clone(), YearBase::From(1968), 2040, 1, 1, 0, 0, 0).unwrap();
        dst.set_nvram_file(&path).unwrap();
        dst.power_on();
        dst.load_state(&saved).unwrap();
        assert_eq!(dst.save_state(), saved);
        assert_eq!(std::fs::read(&path).unwrap()[0x100], 0x5a);
        assert_eq!(std::fs::read(&path).unwrap()[0x7ff0], 0xa5);

        let cells = |t: &Timekeeper| -> Vec<u8> { (0x7ff0..SIZE as u64).map(|a| t.read8(a).data).collect() };
        assert_eq!(cells(&dst), cells(&src));
        assert_eq!(dst.read8(0x100).data, 0x5a);
        // Close the write window: the staged minute lands on both.
        src.write8(CONTROL as u64, 0);
        dst.write8(CONTROL as u64, 0);
        assert_eq!(cells(&dst), cells(&src));
        assert_eq!(src.read8(reg::MINUTES as u64).data, 0x30);
        // 0.7 s into the second at the save: 0.2 s more stays, 0.1 s more ticks.
        clock.step(200_000_000);
        clock2.step(200_000_000);
        assert_eq!(cells(&dst), cells(&src));
        let before = src.read8(reg::SECONDS as u64).data;
        clock.step(100_000_000);
        clock2.step(100_000_000);
        assert_ne!(src.read8(reg::SECONDS as u64).data, before);
        assert_eq!(cells(&dst), cells(&src));
        drop(dst);
        let _ = std::fs::remove_dir_all(&dir);
    }

    const WEEKDAY: u64 = reg::CLOCK_WRITE as u64;

    fn clock_cells(t: &Timekeeper) -> [u8; 7] {
        std::array::from_fn(|i| t.read8(reg::SECONDS as u64 + i as u64).data)
    }

    fn set_clock(t: &Timekeeper, cells: [u8; 7]) {
        t.write8(CONTROL as u64, 0x80);
        for (i, v) in cells.into_iter().enumerate() {
            t.write8(reg::SECONDS as u64 + i as u64, v);
        }
        t.write8(CONTROL as u64, 0);
    }

    // Cells are seconds, minutes, hours, weekday, day, month, year, all BCD.

    /// The PROM and kernel derive file timestamps from this calendar, so
    /// 2024 must have a 29 February and 2026 must not.
    #[test]
    fn the_calendar_rolls_over_february_in_leap_years_only() {
        let t = at(2026, 1, 1, 0, 0, 0).unwrap();
        set_clock(&t, [0x59, 0x59, 0x23, 0x05, 0x28, 0x02, 0x56]);
        t.advance_for_test(1);
        assert_eq!(clock_cells(&t), [0, 0, 0, 0x05, 0x29, 0x02, 0x56]);
        set_clock(&t, [0x59, 0x59, 0x23, 0x05, 0x28, 0x02, 0x58]);
        t.advance_for_test(1);
        assert_eq!(clock_cells(&t), [0, 0, 0, 0x05, 0x01, 0x03, 0x58]);
    }

    /// The part counts a two-digit year from 1968, so the calendar wraps after
    /// 2067; the guest must see year 00 again, not garbage.
    #[test]
    fn the_year_wraps_from_2067_to_1968() {
        let t = at(2026, 1, 1, 0, 0, 0).unwrap();
        set_clock(&t, [0x59, 0x59, 0x23, 0x05, 0x31, 0x12, 0x99]);
        assert_eq!(t.read8(reg::YEAR as u64).data, 0x99);
        t.advance_for_test(1);
        assert_eq!(clock_cells(&t), [0, 0, 0, 0x05, 0x01, 0x01, 0]);
    }

    /// A guest reading the clock one byte at a time needs the read bit to
    /// freeze every counter at once, or a rollover tears the timestamp.
    #[test]
    fn the_read_bit_freezes_all_counters_until_it_is_cleared() {
        let t = at(2026, 1, 1, 0, 0, 0).unwrap();
        let end_of_century = [0x59, 0x59, 0x23, 0x05, 0x31, 0x12, 0x99];
        set_clock(&t, end_of_century);
        t.write8(CONTROL as u64, 0x40);
        assert_eq!(t.read8(CONTROL as u64).data, 0x40);
        t.advance_for_test(2);
        assert_eq!(clock_cells(&t), end_of_century);
        t.write8(CONTROL as u64, 0);
        assert_eq!(clock_cells(&t), [0x01, 0, 0, 0x05, 0x01, 0x01, 0]);
    }

    /// Writes in the write-enable window are staged: the guest sets six
    /// counters and the weekday, and nothing but the weekday is visible until
    /// the window closes.
    #[test]
    fn staged_clock_writes_apply_only_when_the_write_bit_clears() {
        let t = at(2026, 1, 2, 3, 4, 5).unwrap();
        let before = clock_cells(&t);
        t.write8(CONTROL as u64, 0x80);
        for (i, v) in [0x59u8, 0x58, 0x17, 0x03, 0x15, 0x06, 0x30].into_iter().enumerate() {
            t.write8(reg::SECONDS as u64 + i as u64, v);
        }
        let during = clock_cells(&t);
        for i in (0..7).filter(|&i| i != 3) {
            assert_eq!(during[i], before[i], "cell {i}");
        }
        assert_eq!(t.read8(WEEKDAY).data, 0x03);
        t.write8(CONTROL as u64, 0);
        assert_eq!(clock_cells(&t), [0x59, 0x58, 0x17, 0x03, 0x15, 0x06, 0x30]);
    }

    /// The stop bit is how a guest parks the oscillator while it sets the time;
    /// the clock must hold until the guest clears it, then continue from there.
    #[test]
    fn the_stop_bit_holds_the_seconds_until_it_is_cleared() {
        let t = at(2026, 1, 1, 0, 0, 0).unwrap();
        t.write8(CONTROL as u64, 0x80);
        t.write8(reg::SECONDS as u64, 0x82);
        t.write8(CONTROL as u64, 0);
        t.advance_for_test(3);
        assert_eq!(t.read8(reg::SECONDS as u64).data, 0x82);
        t.write8(CONTROL as u64, 0x80);
        t.write8(reg::SECONDS as u64, 0x02);
        t.write8(CONTROL as u64, 0);
        t.advance_for_test(1);
        assert_eq!(t.read8(reg::SECONDS as u64).data, 0x03);
    }

    /// The 32 KiB window ends at the year register; an access past it must
    /// fault, and ordinary storage must keep its contents across clock writes.
    #[test]
    fn accesses_past_the_window_fault_and_ordinary_storage_is_untouched() {
        let t = at(2026, 1, 1, 0, 0, 0).unwrap();
        t.write8(0, 0x5a);
        t.write8(0x7ff7, 0xa5);
        assert_eq!(t.write8(SIZE as u64, 0x69), BUS_ERR);
        assert_ne!(t.read8(SIZE as u64).status, BUS_OK);
        set_clock(&t, [0, 0, 0, 0x05, 0x01, 0x03, 0x58]);
        assert_eq!(t.read8(0).data, 0x5a);
        assert_eq!(t.read8(0x7ff7).data, 0xa5);
    }
}
