//! A host six-degree-of-freedom input device (a 3Dconnexion SpaceNavigator,
//! SpacePilot, SpaceExplorer, SpaceMouse and the like) read as a USB HID device.
//!
//! Nothing here is specific to one model. [`HidLayout::parse`] reads the
//! device's own HID report descriptor and finds where the six axes (Generic
//! Desktop X, Y, Z, Rx, Ry, Rz) and the buttons (the Button page) are, so a
//! device that splits translation and rotation over two reports (the
//! SpaceNavigator, the SpacePilot) and one that sends all six in one report
//! (later SpaceMouse models) both work. [`HidLayout::apply`] folds one input
//! report into a [`SixDofState`].
//!
//! On Linux the device is read from its `hidraw` node, which gives every report
//! as the device sent it. The event device is not used: without the
//! `hid-logitech` quirk the axes show up as relative, and Linux drops a relative
//! event whose value is zero, so an axis can miss its return to rest.
//! [`Source`] reads on a thread of its own, finds the device again if it is
//! unplugged and plugged back in, and reports all axes at rest while it is gone.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use parking_lot::Mutex;

use super::EV_6DOF;

/// What a 6DOF device shows now, in its own frame: X, Y, Z, Rx, Ry, Rz in
/// device counts, and button `n` (from 1) as bit `n - 1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SixDofState {
    pub axes: [i32; 6],
    pub buttons: u32,
    /// The device's full scale (its axes' logical maximum); 0 while no device is there.
    pub range: i32,
}

/// One value in an input report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Field {
    /// The report it is in; 0 when the device uses no report IDs.
    report: u8,
    /// Bit offset from the start of the report's data, after the ID byte.
    bit: u32,
    size: u32,
    signed: bool,
    what: Target,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    /// Axis 0..5: X, Y, Z, Rx, Ry, Rz.
    Axis(usize),
    /// Button 1..32.
    Button(u32),
}

/// Where a device's axes and buttons are in its input reports.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HidLayout {
    fields: Vec<Field>,
    /// Reports start with an ID byte.
    ids: bool,
    /// The axes' logical maximum, for the monitor (the largest seen in the descriptor).
    pub axis_max: i32,
    /// How many buttons the device has.
    pub buttons: u32,
}

const PAGE_DESKTOP: u32 = 0x01;
const PAGE_BUTTON: u32 = 0x09;
/// Generic Desktop X; Y, Z, Rx, Ry, Rz follow.
const USAGE_X: u32 = 0x30;

impl HidLayout {
    /// Read a HID report descriptor. Only input items are kept; output and
    /// feature reports (LEDs, an LCD, vendor settings) are skipped.
    pub fn parse(desc: &[u8]) -> Result<HidLayout, String> {
        #[derive(Clone, Copy, Default)]
        struct Global {
            page: u32,
            lmin: i32,
            lmax: i32,
            size: u32,
            count: u32,
            report: u8,
        }
        let mut g = Global::default();
        let mut stack: Vec<Global> = Vec::new();
        let mut usages: Vec<u32> = Vec::new();
        let (mut umin, mut umax): (Option<u32>, Option<u32>) = (None, None);
        // Bit offset of the next input field, per report ID.
        let mut offset = [0u32; 256];
        let mut out = HidLayout::default();
        let mut i = 0;
        while i < desc.len() {
            let prefix = desc[i];
            if prefix == 0xfe {
                // A long item: its size, its tag, then its data.
                let n = *desc.get(i + 1).ok_or("the descriptor ends inside a long item")? as usize;
                i += 3 + n;
                continue;
            }
            let n = [0, 1, 2, 4][(prefix & 3) as usize];
            let data = desc.get(i + 1..i + 1 + n).ok_or("the descriptor ends inside an item")?;
            i += 1 + n;
            let u = data.iter().rev().fold(0u32, |v, &b| (v << 8) | b as u32);
            // The same bits sign-extended from the item's own size.
            let s = match n {
                1 => data[0] as i8 as i32,
                2 => i16::from_le_bytes([data[0], data[1]]) as i32,
                4 => u as i32,
                _ => 0,
            };
            // A 4-byte usage carries its own page in the high half.
            let full = |u: u32| if n == 4 { u } else { (g.page << 16) | u };
            match (prefix >> 2) & 3 {
                // Main.
                0 => {
                    match prefix >> 4 {
                        0x8 => {
                            out.ids |= g.report != 0;
                            let constant = u & 1 != 0;
                            for k in 0..g.count {
                                let usage = if let Some(lo) = umin {
                                    Some((lo + k).min(umax.unwrap_or(lo + k)))
                                } else {
                                    usages.get(k as usize).or(usages.last()).copied()
                                };
                                let bit = offset[g.report as usize];
                                offset[g.report as usize] += g.size;
                                let (Some(usage), false) = (usage, constant) else { continue };
                                let (page, id) = (usage >> 16, usage & 0xffff);
                                let what = match page {
                                    PAGE_DESKTOP if (USAGE_X..USAGE_X + 6).contains(&id) => Target::Axis((id - USAGE_X) as usize),
                                    PAGE_BUTTON if (1..=32).contains(&id) => Target::Button(id),
                                    _ => continue,
                                };
                                if let Target::Axis(_) = what {
                                    out.axis_max = out.axis_max.max(g.lmax);
                                }
                                if let Target::Button(b) = what {
                                    out.buttons = out.buttons.max(b);
                                }
                                out.fields.push(Field { report: g.report, bit, size: g.size, signed: g.lmin < 0, what });
                            }
                        }
                        0x9 | 0xb | 0xa | 0xc => {}
                        _ => {}
                    }
                    usages.clear();
                    (umin, umax) = (None, None);
                }
                // Global.
                1 => match prefix >> 4 {
                    0x0 => g.page = u,
                    0x1 => g.lmin = s,
                    // A maximum is unsigned unless the minimum is negative.
                    0x2 => g.lmax = if g.lmin < 0 { s } else { u as i32 },
                    0x7 => g.size = u,
                    0x8 => g.report = u as u8,
                    0x9 => g.count = u,
                    0xa => stack.push(g),
                    0xb => g = stack.pop().ok_or("Pop with nothing pushed")?,
                    _ => {}
                },
                // Local.
                2 => match prefix >> 4 {
                    0x0 => usages.push(full(u)),
                    0x1 => umin = Some(full(u)),
                    0x2 => umax = Some(full(u)),
                    _ => {}
                },
                _ => {}
            }
        }
        Ok(out)
    }

    /// The device has all six axes: a 6DOF device.
    pub fn is_6dof(&self) -> bool {
        (0..6).all(|a| self.fields.iter().any(|f| f.what == Target::Axis(a)))
    }

    /// Fold one input report, as `hidraw` gives it (with its ID byte when the
    /// device uses IDs), into `state`. Fields of other reports keep their values.
    pub fn apply(&self, report: &[u8], state: &mut SixDofState) {
        let (id, data) = match (self.ids, report.split_first()) {
            (true, Some((&id, rest))) => (id, rest),
            (false, _) => (0, report),
            (true, None) => return,
        };
        for f in self.fields.iter().filter(|f| f.report == id) {
            let Some(v) = bits(data, f.bit, f.size) else { continue };
            match f.what {
                Target::Axis(a) => {
                    state.axes[a] = if f.signed && f.size < 32 && v & (1 << (f.size - 1)) != 0 { (v as i64 - (1i64 << f.size)) as i32 } else { v as i32 };
                }
                Target::Button(b) => {
                    let bit = 1u32 << (b - 1);
                    state.buttons = if v != 0 { state.buttons | bit } else { state.buttons & !bit };
                }
            }
        }
    }
}

/// `size` bits at bit `at` of `data`, little-endian as HID packs them; `None` past the end.
fn bits(data: &[u8], at: u32, size: u32) -> Option<u32> {
    if size == 0 || size > 32 || (at + size).div_ceil(8) as usize > data.len() {
        return None;
    }
    let mut v = 0u64;
    for k in 0..size.div_ceil(8) + 1 {
        if let Some(&b) = data.get((at / 8 + k) as usize) {
            v |= (b as u64) << (8 * k);
        }
    }
    Some(((v >> (at % 8)) & ((1u64 << size) - 1)) as u32)
}

/// A host 6DOF device found on the system.
#[derive(Debug, Clone)]
pub struct Found {
    /// Its node, such as `/dev/hidraw9`.
    pub node: String,
    /// The device's name, such as `3Dconnexion SpacePilot`.
    pub name: String,
    pub vid: u16,
    pub pid: u16,
    pub layout: HidLayout,
}

impl Found {
    /// Whether it is the device `want` names: empty or `auto` (any), a node
    /// (`/dev/hidraw9`), `VID:PID` in hex (`046d:c626`), or part of its name
    /// (`SpacePilot`, any case).
    pub fn matches(&self, want: &str) -> bool {
        let want = want.trim();
        if want.is_empty() || want == "auto" {
            return true;
        }
        if want.starts_with('/') {
            return self.node == want;
        }
        if let Some((v, p)) = want.split_once(':') {
            if let (Ok(v), Ok(p)) = (u16::from_str_radix(v, 16), u16::from_str_radix(p, 16)) {
                return (v, p) == (self.vid, self.pid);
            }
        }
        self.name.to_lowercase().contains(&want.to_lowercase())
    }
}

/// The host's 6DOF devices, in node order.
#[cfg(target_os = "linux")]
pub fn scan() -> Vec<Found> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/sys/class/hidraw") else { return out };
    for e in dir.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let sys = e.path().join("device");
        let Ok(desc) = std::fs::read(sys.join("report_descriptor")) else { continue };
        let Ok(layout) = HidLayout::parse(&desc) else { continue };
        if !layout.is_6dof() {
            continue;
        }
        let uevent = std::fs::read_to_string(sys.join("uevent")).unwrap_or_default();
        let key = |k: &str| uevent.lines().find_map(|l| l.strip_prefix(k)).unwrap_or("").to_string();
        // HID_ID=0003:0000046D:0000C626
        let id: Vec<u32> = key("HID_ID=").split(':').filter_map(|h| u32::from_str_radix(h, 16).ok()).collect();
        let (vid, pid) = (id.get(1).copied().unwrap_or(0) as u16, id.get(2).copied().unwrap_or(0) as u16);
        out.push(Found { node: format!("/dev/{name}"), name: key("HID_NAME="), vid, pid, layout });
    }
    out.sort_by_key(|f| f.node.trim_start_matches("/dev/hidraw").parse::<u32>().unwrap_or(u32::MAX));
    out
}

#[cfg(not(target_os = "linux"))]
pub fn scan() -> Vec<Found> {
    Vec::new()
}

/// What the reading thread shares.
pub struct SourceShared {
    pub state: Mutex<SixDofState>,
    /// Bumped on every change of `state`.
    pub seq: AtomicU64,
    /// The device being read (`name` at `node`), or none while it is missing.
    pub device: Mutex<Option<String>>,
    pub(super) running: AtomicBool,
    /// Called after every change, to wake whoever consumes the state.
    notify: Box<dyn Fn() + Send + Sync>,
}

impl SourceShared {
    pub(super) fn set(&self, s: SixDofState) {
        let mut st = self.state.lock();
        if *st != s {
            *st = s;
            self.seq.fetch_add(1, Ordering::Release);
            crate::dlog!(crate::devlog::LogModule::Serdev, EV_6DOF, "6dof: T {:?} R {:?} buttons {:#x}", &s.axes[..3], &s.axes[3..], s.buttons);
            drop(st);
            (self.notify)();
        }
    }
}

/// A host 6DOF device, read on a thread of its own: from its `hidraw` node, or
/// through the spacenavd daemon ([`spnav`](super::spnav)).
pub struct Source {
    pub shared: Arc<SourceShared>,
    thread: Option<JoinHandle<()>>,
}

impl Source {
    /// Read the device `want` names (see [`Found::matches`]), or with
    /// `spacenavd` (`spacenavd:SOCKET`) whatever spacenavd reports, calling
    /// `notify` after each change. A device or daemon that is not there yet is
    /// waited for.
    pub fn open(want: &str, notify: Box<dyn Fn() + Send + Sync>) -> Result<Source, String> {
        let spnav = super::spnav::socket(want).map(str::to_string);
        if spnav.is_none() && cfg!(not(target_os = "linux")) {
            return Err("a host 6DOF device is read from Linux hidraw, or through spacenavd (path = \"spacenavd\")".into());
        }
        if spnav.is_some() && cfg!(not(unix)) {
            return Err("spacenavd's socket is a Unix socket; this host has none".into());
        }
        let shared = Arc::new(SourceShared {
            state: Mutex::new(SixDofState::default()),
            seq: AtomicU64::new(0),
            device: Mutex::new(None),
            running: AtomicBool::new(true),
            notify,
        });
        let (s, want) = (shared.clone(), want.to_string());
        let thread = std::thread::Builder::new()
            .name("6DOF input".into())
            .spawn(move || match spnav {
                Some(sock) => super::spnav::read_loop(&s, &sock),
                None => read_loop(&s, &want),
            })
            .map_err(|e| format!("6DOF thread: {e}"))?;
        Ok(Source { shared, thread: Some(thread) })
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        self.shared.running.store(false, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// How often a missing device is looked for, and how long a read waits before checking it should stop.
const RESCAN_MS: i32 = 1000;
const POLL_MS: i32 = 200;

#[cfg(target_os = "linux")]
fn read_loop(s: &SourceShared, want: &str) {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    let mut told_missing = false;
    while s.running.load(Ordering::Relaxed) {
        let Some(dev) = scan().into_iter().find(|f| f.matches(want)) else {
            if !told_missing {
                log::warn!("6DOF: no host device matches \"{want}\"; waiting for one");
                told_missing = true;
            }
            std::thread::sleep(std::time::Duration::from_millis(RESCAN_MS as u64));
            continue;
        };
        let file = match std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NONBLOCK).open(&dev.node) {
            Ok(f) => f,
            Err(e) => {
                if !told_missing {
                    log::warn!("6DOF: {} ({}): {e}; is the user in the group that owns it?", dev.node, dev.name);
                    told_missing = true;
                }
                std::thread::sleep(std::time::Duration::from_millis(RESCAN_MS as u64));
                continue;
            }
        };
        told_missing = false;
        log::info!("6DOF: reading {} at {} ({:04x}:{:04x}, {} buttons, axes to ±{})", dev.name, dev.node, dev.vid, dev.pid, dev.layout.buttons, dev.layout.axis_max);
        *s.device.lock() = Some(format!("{} at {}", dev.name, dev.node));
        let mut state = SixDofState { range: dev.layout.axis_max, ..SixDofState::default() };
        let mut buf = [0u8; 64];
        while s.running.load(Ordering::Relaxed) {
            let mut pfd = libc::pollfd { fd: file.as_raw_fd(), events: libc::POLLIN, revents: 0 };
            // SAFETY: one valid pollfd for the open file.
            let r = unsafe { libc::poll(&mut pfd, 1, POLL_MS) };
            if r == 0 || (r < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted) {
                continue;
            }
            // SAFETY: reads into a buffer of its stated length.
            let n = unsafe { libc::read(file.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
            if n > 0 {
                dev.layout.apply(&buf[..n as usize], &mut state);
                s.set(state);
                continue;
            }
            let e = std::io::Error::last_os_error();
            if n < 0 && e.kind() == std::io::ErrorKind::WouldBlock {
                continue;
            }
            log::warn!("6DOF: {} is gone ({e}); at rest until it is back", dev.node);
            break;
        }
        *s.device.lock() = None;
        s.set(SixDofState::default());
    }
}

#[cfg(not(target_os = "linux"))]
fn read_loop(_: &SourceShared, _: &str) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    /// The SpaceNavigator (046d:c626) as read from sysfs.
    const SPACENAVIGATOR: &str = "05010908a101a1008501160cfe26f40136008046ff7f093009310932751095038106c0a1008502093309340935751095038106c0a10285030501050919012902150025013500450175019502810295068103c0a10285040508094b15002501950175019102950175079103c00600ff0901a1021580257f7508093aa102850509209501b102c0a102850609219501b102c0a102850709229501b102c0a102850809239507b102c0a102850909249507b102c0a102850a09259507b102c0a102850b09269501b102c0c0c0";
    /// The SpacePilot (046d:c625): the same axes, 21 buttons, and an LCD's feature reports.
    const SPACEPILOT: &str = "05010908a101a1008501160cfe26f40136008046ff7f093009310932751095038106c0a1008502093309340935751095038106c0a10285030501050919012915150025013500450175019515810295038103c0a10285040508194b294e15002501950475019102950175049103c00600ff0901a1021580257f7508093aa102850509209501b102c0a102850609219501b102c0a102850709229501b102c0a102850809239507b102c0a102850909249507b102c0a102850a09259507b102c0a102850b09269501b102c0a102850c09279503b102c0a102850d09289507b102c0a102850e09299506b102c0a102850f092a9501b102c0a1028510092c9501b102c0a1028511092c9501b102c0a1028512092b9506b102c0c0c0";

    /// Translation is report 1 and rotation report 2, each three signed 16-bit values; the other's values stay.
    #[test]
    fn the_spacenavigator_splits_translation_and_rotation() {
        let l = HidLayout::parse(&hex(SPACENAVIGATOR)).unwrap();
        assert!(l.is_6dof());
        assert_eq!((l.buttons, l.axis_max), (2, 500));
        let mut s = SixDofState::default();
        l.apply(&[1, 0x10, 0x00, 0xf0, 0xff, 0xf4, 0x01], &mut s);
        assert_eq!(s.axes, [16, -16, 500, 0, 0, 0]);
        l.apply(&[2, 0x0c, 0xfe, 0x01, 0x00, 0x00, 0x80], &mut s);
        assert_eq!(s.axes, [16, -16, 500, -500, 1, -32768]);
        l.apply(&[3, 0x02], &mut s);
        assert_eq!(s.buttons, 0b10);
        l.apply(&[3, 0x01], &mut s);
        assert_eq!(s.buttons, 0b01);
    }

    /// All 21 buttons are found, past the first byte, and the output and feature reports add nothing.
    #[test]
    fn the_spacepilot_has_21_buttons() {
        let l = HidLayout::parse(&hex(SPACEPILOT)).unwrap();
        assert!(l.is_6dof());
        assert_eq!(l.buttons, 21);
        assert_eq!(l.fields.len(), 6 + 21);
        let mut s = SixDofState::default();
        l.apply(&[3, 0x00, 0x00, 0x10], &mut s);
        assert_eq!(s.buttons, 1 << 20, "button 21");
        l.apply(&[3, 0x81, 0x01, 0x00], &mut s);
        assert_eq!(s.buttons, 1 | 1 << 7 | 1 << 8);
    }

    /// A device that sends all six axes in one report with no report IDs, as some later models do.
    #[test]
    fn six_axes_in_one_report_without_ids() {
        // Usage Page Desktop, Usage MultiAxis, Collection; Logical -350..350, size 16, count 6, usages X..Rz; Input.
        let desc = hex("05010908a101 16a2fe265e01 7510 9506 093009310932093309340935 8102 c0".replace(' ', "").as_str());
        let l = HidLayout::parse(&desc).unwrap();
        assert!(l.is_6dof() && !l.ids);
        let mut s = SixDofState::default();
        l.apply(&[1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 0xff, 0xff], &mut s);
        assert_eq!(s.axes, [1, 2, 3, 4, 5, -1]);
    }

    /// A device is chosen by node, VID:PID or part of its name.
    #[test]
    fn a_device_is_chosen_by_node_id_or_name() {
        let f = Found { node: "/dev/hidraw9".into(), name: "3Dconnexion SpacePilot".into(), vid: 0x046d, pid: 0xc625, layout: HidLayout::default() };
        for yes in ["", "auto", "/dev/hidraw9", "046d:c625", "spacepilot", "3Dconnexion"] {
            assert!(f.matches(yes), "{yes}");
        }
        for no in ["/dev/hidraw1", "046d:c626", "SpaceNavigator"] {
            assert!(!f.matches(no), "{no}");
        }
    }
}
