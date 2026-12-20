//! DS1744-compatible timekeeping SRAM: 32 KiB of battery-backed bytes whose
//! last eight are a BCD calendar.
//!
//! The Tezro's IO9 maps one in the IOC4's BAR (byte-bus
//! select 0 of the IOC4). The part reads like the Fuel's M48T35 [`Timekeeper`](crate::dev::timekeeper::Timekeeper) at a
//! glance, and has the same geometry and clock offsets, but differs where
//! software looks: the control register carries the century beside the
//! write and read bits, the day register holds a weekday that advances
//! with the calendar, an oscillator-stop bit rides in the seconds, a commit
//! with an impossible date is refused, and a test-mode bit makes the
//! seconds' low bit run at 1024 Hz. Those are a different calendar rather
//! than a flag on the M48T35's, so this is its own model.
//!
//! The guest's write bit stages a calendar image and the clearing of it
//! commits it; the read bit freezes the visible calendar while the real one
//! runs on.
//!
//! # What is approximated here
//!
//! * The IO9 part and its physical address wiring are unknown. The
//!   32 KiB geometry is the profile's choice.
//! * With a fresh-year base of 1968 the guest's year digits count from that
//!   year, as its driver expects: the host date is shifted into 2000 to
//!   2099 and the weekday comes from the unshifted date, so the weekday
//!   follows the host's real calendar while the digits follow the shifted
//!   one.
//! * Host time and a backing file stand in for the oscillator and battery.
//!   A restart restores a completed calendar and lets host time pass; an
//!   unfinished write or read transaction is not restored.
//!
//! Ported from hw/rtc/ds1742.c in jamesbraid/qemu-sgi-origami.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use crate::clock::Clock;

use parking_lot::Mutex;

use crate::config::{civil_from_days, days_from_civil};
use crate::dev::battery_clock::{self, YearBase};
use crate::snapshot::{field_bool, field_bytes, field_u64, field_u8, field_u8s, StateTable};
use crate::traits::{BusDevice, BusRead8, Saveable, BUS_ERR, BUS_OK};

pub const SIZE: usize = 0x8000;
/// The control register, first of the eight calendar bytes.
pub const CONTROL: usize = 0x7ff8;
const WRITE: u8 = 0x80;
const READ: u8 = 0x40;
/// Seconds bit 7: the oscillator is stopped.
const OSCILLATOR_STOP: u8 = 0x80;
/// Day bit 6: test mode; bit 7: the battery flag, read-only and always set.
const TEST_MODE: u8 = 0x40;
const BATTERY_FLAG: u8 = 0x80;
/// Names this part in its clock file (see [`battery_clock`]).
const CLOCK_TAG: &[u8; 8] = b"DS1742R1";
/// Test mode flips the seconds' low bit every 976562 ns.
const TEST_BIT_NS: i64 = 976_562;

fn bcd(v: i64) -> u8 {
    ((v / 10) * 16 + v % 10) as u8
}

fn from_bcd(v: u8) -> i64 {
    i64::from((v >> 4) * 10 + (v & 15))
}

fn bcd_in(v: u8, lo: i64, hi: i64) -> bool {
    v & 15 < 10 && v >> 4 < 10 && (lo..=hi).contains(&from_bcd(v))
}

fn is_leap(year: i64) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

fn month_days(year: i64, month: i64) -> i64 {
    match month {
        2 => 28 + i64::from(is_leap(year)),
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Day number of `seconds`, rounding down.
fn day_index(seconds: i64) -> i64 {
    seconds.div_euclid(86_400)
}

/// The 1-based weekday (Sunday is 1) of a count of days since 1970-01-01,
/// a Thursday.
fn weekday_of_day(days: i64) -> u8 {
    (days + 4).rem_euclid(7) as u8 + 1
}

struct State {
    ram: Vec<u8>,
    control: u8,
    /// Test-mode flag and weekday as last written (FT and bits 2:0).
    weekday: u8,
    staged: [u8; 8],
    frozen: [u8; 8],
    frozen_valid: bool,
    /// Unix seconds of the calendar when it was last set.
    epoch: i64,
    /// Clock reading (ns) when it was last set.
    reference_ns: i64,
    stopped: bool,
    file: Option<PathBuf>,
    /// A backing write failed; the next equal write retries it.
    storage_failed: bool,
}

pub struct Ds1744 {
    st: Mutex<State>,
    clock: Clock,
}

impl Ds1744 {
    /// A part whose calendar starts at the host's date and time.
    pub fn new(base: YearBase, clock: Clock) -> Result<Ds1744, String> {
        Ds1744::with_clock(battery_clock::unix_now(), base, clock)
    }

    /// A part seeded with `host_unix_secs` and running on the machine `clock`.
    pub fn with_clock(host_unix_secs: i64, base: YearBase, clock: Clock) -> Result<Ds1744, String> {
        let mut epoch = host_unix_secs;
        let (year, month, day) = civil_from_days(day_index(host_unix_secs));
        let mut control = bcd(year / 100);
        let weekday = weekday_of_day(day_index(host_unix_secs));
        match base {
            YearBase::Gregorian => {}
            YearBase::From(1968) => {
                let base = 1968;
                if !(base..=base + 99).contains(&year) {
                    return Err(format!("ds1744: fresh-year-base={base} cannot seed host year {year}"));
                }
                let shifted = 2000 + (year - base) % 100;
                // A leap day in a shifted year without one is the next day.
                epoch = days_from_civil(shifted, month, day) * 86_400 + host_unix_secs.rem_euclid(86_400);
                control = bcd(shifted / 100);
            }
            YearBase::From(other) => return Err(format!("ds1744: fresh-year-base must be 0 or 1968, not {other}")),
        }
        let now = clock.now() as i64;
        Ok(Ds1744 {
            st: Mutex::new(State {
                ram: vec![0; CONTROL],
                control,
                weekday,
                staged: [0; 8],
                frozen: [0; 8],
                frozen_valid: false,
                epoch,
                reference_ns: now,
                stopped: false,
                file: None,
                storage_failed: false,
            }),
            clock,
        })
    }

    fn now_ns(&self) -> i64 {
        self.clock.now() as i64
    }

    fn seconds(&self, st: &State) -> i64 {
        st.epoch + if st.stopped { 0 } else { (self.now_ns() - st.reference_ns) / 1_000_000_000 }
    }

    /// The calendar bytes as the part would show them now.
    fn image(&self, st: &State) -> [u8; 8] {
        let now = self.seconds(st);
        let (year, month, day) = civil_from_days(day_index(now));
        let sec = now.rem_euclid(86_400);
        let weekday = ((i64::from(st.weekday & 7) - 1 + day_index(now) - day_index(st.epoch)).rem_euclid(7)) as u8;
        [
            (st.control & 0xc0) | bcd(year / 100),
            bcd(sec % 60) | if st.stopped { OSCILLATOR_STOP } else { 0 },
            bcd(sec / 60 % 60),
            bcd(sec / 3600),
            BATTERY_FLAG | (st.weekday & TEST_MODE) | (weekday + 1),
            bcd(day),
            bcd(month),
            bcd(year % 100),
        ]
    }

    /// Make the staged image the calendar, if it is a date. A refusal leaves
    /// the calendar as it was.
    fn commit(&self, st: &mut State, century: u8) -> bool {
        let s = st.staged;
        let valid = bcd_in(century, 0, 39)
            && bcd_in(s[1] & 0x7f, 0, 59)
            && bcd_in(s[2], 0, 59)
            && bcd_in(s[3], 0, 23)
            && bcd_in(s[4] & 7, 1, 7)
            && bcd_in(s[5], 1, 31)
            && bcd_in(s[6], 1, 12)
            && bcd_in(s[7], 0, 99);
        if !valid {
            crate::dlog!(crate::devlog::LogModule::Rtc, "DS1744: invalid calendar write");
            return false;
        }
        let year = from_bcd(century) * 100 + from_bcd(s[7]);
        let (month, day) = (from_bcd(s[6]), from_bcd(s[5]));
        if day > month_days(year, month) {
            crate::dlog!(crate::devlog::LogModule::Rtc, "DS1744: unsupported calendar date {year:04}-{month:02}-{day:02}");
            return false;
        }
        st.epoch = days_from_civil(year, month, day) * 86_400
            + from_bcd(s[3]) * 3600
            + from_bcd(s[2]) * 60
            + from_bcd(s[1] & 0x7f);
        // A running oscillator keeps its phase through a time write; one that was stopped starts fresh.
        let now = self.now_ns();
        let running = !st.stopped && s[1] & OSCILLATOR_STOP == 0;
        st.reference_ns = if running { now - (now - st.reference_ns).rem_euclid(1_000_000_000) } else { now };
        st.weekday = s[4] & (TEST_MODE | 7);
        st.stopped = s[1] & OSCILLATOR_STOP != 0;
        true
    }

    // ----- backing file -----

    /// Back the part with a 32 KiB file and the clock file beside it (see
    /// [`battery_clock`]). A missing file starts blank and is created; a file
    /// of another size is refused. A saved calendar is restored and lets the
    /// host time since it was saved pass; a blank one keeps the seed.
    pub fn set_nvram_file(&self, path: &Path) -> Result<(), String> {
        let image = match std::fs::read(path) {
            Ok(v) if v.len() == SIZE => Some(v),
            Ok(_) => return Err("DS1744: backing image must contain exactly 32768 bytes".into()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.to_string()),
        };
        let reference = battery_clock::read_or_warn(&battery_clock::companion(path))
            .and_then(|r| battery_clock::decode(&r, CLOCK_TAG, false));
        let mut st = self.st.lock();
        if let Some(image) = image {
            st.ram.copy_from_slice(&image[..CONTROL]);
            let cal: [u8; 8] = image[CONTROL..].try_into().expect("eight calendar bytes");
            if [cal[1], cal[2], cal[3], cal[5], cal[6], cal[7]].iter().any(|&b| b != 0) {
                self.restore_clock(&mut st, cal, reference);
            }
        }
        st.file = Some(path.to_path_buf());
        let _ = self.save_clock(&mut st);
        Ok(())
    }

    fn restore_clock(&self, st: &mut State, cal: [u8; 8], reference: Option<battery_clock::Reference>) {
        st.staged = cal;
        if !self.commit(st, cal[0] & 0x3f) {
            crate::dlog!(crate::devlog::LogModule::Rtc, "DS1744: invalid saved calendar; using the seed");
            return;
        }
        st.control = cal[0] & 0x3f;
        let elapsed = match reference {
            Some(r) if !st.stopped => r.elapsed(battery_clock::unix_now()),
            _ => 0,
        };
        if elapsed != 0 {
            let days = day_index(st.epoch + elapsed) - day_index(st.epoch);
            st.weekday = (st.weekday & TEST_MODE) | (((i64::from(st.weekday & 7) - 1 + days % 7) % 7) as u8 + 1);
            st.epoch += elapsed;
        }
    }

    /// Write the whole image and the clock reference. Errors are reported
    /// and remembered so an equal write retries them.
    fn save_clock(&self, st: &mut State) -> Result<(), String> {
        let Some(path) = st.file.clone() else { return Ok(()) };
        let mut image = st.ram.clone();
        image.extend_from_slice(&self.image(st));
        let reference = battery_clock::encode(CLOCK_TAG, battery_clock::unix_now(), None);
        let result = crate::nv_storage::save(&path.to_string_lossy(), &image)
            .and_then(|()| battery_clock::write(&battery_clock::companion(&path), &reference));
        st.storage_failed = result.is_err();
        result.map_err(|e| {
            log::error!("DS1744: could not save {}: {e}", path.display());
            format!("{}: {e}", path.display())
        })
    }

    /// Save the calendar now, as a stop or shutdown does.
    pub fn flush(&self) -> Result<(), String> {
        let mut st = self.st.lock();
        self.save_clock(&mut st)
    }

    fn read(&self, a: usize) -> u8 {
        let st = self.st.lock();
        if a < CONTROL {
            return st.ram[a];
        }
        let image = self.image(&st);
        if a == CONTROL {
            return if st.control & WRITE != 0 {
                st.control
            } else if st.frozen_valid {
                (st.control & 0xc0) | (st.frozen[0] & 0x3f)
            } else {
                image[0]
            };
        }
        let i = a - CONTROL;
        let mut value = if st.control & WRITE != 0 {
            st.staged[i]
        } else if st.frozen_valid {
            st.frozen[i]
        } else {
            image[i]
        };
        if i == 4 {
            value |= BATTERY_FLAG;
        }
        if i == 1 && st.weekday & TEST_MODE != 0 && !st.stopped {
            value = (value & !1) | ((self.now_ns() / TEST_BIT_NS) & 1) as u8;
        }
        value
    }

    fn write(&self, a: usize, value: u8) {
        let mut st = self.st.lock();
        if a < CONTROL {
            if st.ram[a] == value && !st.storage_failed {
                return;
            }
            st.ram[a] = value;
            if let Some(path) = &st.file {
                use std::io::{Seek, SeekFrom, Write};
                let result = std::fs::OpenOptions::new().write(true).open(path).and_then(|mut f| {
                    f.seek(SeekFrom::Start(a as u64))?;
                    f.write_all(&[value])
                });
                st.storage_failed = result.is_err();
                if let Err(e) = result {
                    log::error!("DS1744: could not save SRAM byte at {a:#x}: {e}");
                }
            }
            return;
        }
        if a != CONTROL {
            if st.control & WRITE != 0 {
                st.staged[a - CONTROL] = value;
            } else {
                crate::dlog!(crate::devlog::LogModule::Rtc, "DS1744: calendar write with W clear at {a:#x}");
            }
            return;
        }
        if st.control & (WRITE | READ) == 0 {
            st.control = self.image(&st)[0];
        }
        let old = st.control;
        if value & READ != 0 && old & READ == 0 {
            st.frozen = self.image(&st);
            st.frozen_valid = true;
        } else if value & READ == 0 {
            st.frozen_valid = false;
        }
        if value & WRITE != 0 && old & WRITE == 0 {
            st.staged = self.image(&st);
        }
        if value & WRITE == 0 && old & WRITE != 0 {
            let valid = self.commit(&mut st, value & 0x3f);
            st.control = (value & 0xc0) | if valid { value & 0x3f } else { old & 0x3f };
            if valid {
                let _ = self.save_clock(&mut st);
            }
            return;
        }
        // The control rules preserve the century while W or R is set.
        st.control = (value & 0xc0) | (old & 0x3f);
    }
}

impl BusDevice for Ds1744 {
    fn read8(&self, addr: u64) -> BusRead8 {
        match usize::try_from(addr) {
            Ok(a) if a < SIZE => BusRead8 { status: BUS_OK, data: self.read(a) },
            _ => BusRead8::err(),
        }
    }

    fn write8(&self, addr: u64, val: u8) -> u32 {
        match usize::try_from(addr) {
            Ok(a) if a < SIZE => {
                self.write(a, val);
                BUS_OK
            }
            _ => BUS_ERR,
        }
    }
}

/// The part for a snapshot: the SRAM, the control byte, the weekday and test-mode byte, a staged
/// write and a frozen read in progress, and the calendar as its seconds when last set plus the
/// machine time since then (`elapsed_ns`), so a restored clock keeps its phase within the second.
/// Loading also rewrites the configured backing file and its clock file, so the file holds what
/// the guest's part holds.
///
/// Not saved: the backing file's path (the machine's configuration) and whether its last write
/// failed (the load's own write settles that).
impl Saveable for Ds1744 {
    fn save_state(&self) -> toml::Value {
        let st = self.st.lock();
        let elapsed = self.now_ns().wrapping_sub(st.reference_ns);
        StateTable::new()
            .u8s("ram", &st.ram)
            .u8("control", st.control)
            .u8("weekday", st.weekday)
            .u8s("staged", &st.staged)
            .u8s("frozen", &st.frozen)
            .bool("frozen_valid", st.frozen_valid)
            .u64("epoch", st.epoch as u64)
            .u64("elapsed_ns", elapsed as u64)
            .bool("stopped", st.stopped)
            .build()
    }

    /// Called with the machine stopped and its clock restored.
    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let ram = field_bytes(v, "ram")?;
        if ram.len() != CONTROL {
            return Err(format!("ram: {} bytes, expected {CONTROL}", ram.len()));
        }
        let control = field_u8(v, "control")?;
        let weekday = field_u8(v, "weekday")?;
        let staged = field_u8s::<8>(v, "staged")?;
        let frozen = field_u8s::<8>(v, "frozen")?;
        let frozen_valid = field_bool(v, "frozen_valid")?;
        let epoch = field_u64(v, "epoch")? as i64;
        let elapsed = field_u64(v, "elapsed_ns")? as i64;
        let stopped = field_bool(v, "stopped")?;
        let mut st = self.st.lock();
        st.ram.copy_from_slice(&ram);
        st.control = control;
        st.weekday = weekday;
        st.staged = staged;
        st.frozen = frozen;
        st.frozen_valid = frozen_valid;
        st.epoch = epoch;
        st.reference_ns = self.now_ns().wrapping_sub(elapsed);
        st.stopped = stopped;
        st.storage_failed = false;
        self.save_clock(&mut st).map_err(|e| format!("DS1744: rewriting the backing file: {e}"))
    }
}

impl Drop for Ds1744 {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

#[cfg(test)]
#[path = "ds1744_tests.rs"]
mod tests;
