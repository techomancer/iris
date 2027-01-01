//! `midi_raw` on a Mac: a guest serial port as a CoreMIDI device.
//!
//! `"coremidi"` makes virtual ports named IRIS, which other programs send to
//! and receive from. `"coremidi:NAME"` connects to a MIDI device or bus that is
//! there, and again when it comes back. MIDI In and MIDI Out are each put on
//! one or the other, or on nothing, and changed while the guest runs.

use std::collections::VecDeque;
use std::ffi::{c_char, c_void, CStr};
use std::io;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, OnceLock, Weak};
use std::time::Duration;

use block2::RcBlock;
use objc2::rc::{autoreleasepool, Retained};
use objc2_foundation::NSString;
use parking_lot::Mutex;

use super::midi::{MidiMessage, MidiParser};
use super::{MidiPlug, MidiSide};
use crate::dev::serial_host::SerialBackend;
use crate::hptimer::{Timer, TimerManager};
use crate::net::wake::host_io;

/// The virtual ports' name in other programs.
const NAME: &str = "IRIS";
/// Bytes kept for a guest that does not read. It has the port open at 31250
/// baud, 3125 bytes a second; past this the newest are dropped.
const RX_MAX: usize = 16 * 1024;

mod sys {
    #![allow(non_upper_case_globals)]
    use std::ffi::c_void;

    pub type Ref = u32;
    pub type ReadProc = unsafe extern "C" fn(list: *const c_void, client: *mut c_void, source: *mut c_void);

    #[link(name = "CoreMIDI", kind = "framework")]
    unsafe extern "C" {
        pub static kMIDIPropertyDisplayName: *const c_void;
        pub static kMIDIPropertyUniqueID: *const c_void;
        pub fn MIDIClientCreateWithBlock(name: *const c_void, client: *mut Ref, notify: *const c_void) -> i32;
        pub fn MIDIClientDispose(client: Ref) -> i32;
        pub fn MIDIInputPortCreate(client: Ref, name: *const c_void, read: ReadProc, context: *mut c_void, port: *mut Ref) -> i32;
        pub fn MIDIOutputPortCreate(client: Ref, name: *const c_void, port: *mut Ref) -> i32;
        pub fn MIDIDestinationCreate(client: Ref, name: *const c_void, read: ReadProc, context: *mut c_void, endpoint: *mut Ref) -> i32;
        pub fn MIDISourceCreate(client: Ref, name: *const c_void, endpoint: *mut Ref) -> i32;
        pub fn MIDIEndpointDispose(endpoint: Ref) -> i32;
        pub fn MIDIPortConnectSource(port: Ref, source: Ref, context: *mut c_void) -> i32;
        pub fn MIDIPortDisconnectSource(port: Ref, source: Ref) -> i32;
        pub fn MIDIGetNumberOfSources() -> usize;
        pub fn MIDIGetSource(index: usize) -> Ref;
        pub fn MIDIGetNumberOfDestinations() -> usize;
        pub fn MIDIGetDestination(index: usize) -> Ref;
        pub fn MIDIObjectGetStringProperty(object: Ref, property: *const c_void, value: *mut *const c_void) -> i32;
        pub fn MIDIObjectSetIntegerProperty(object: Ref, property: *const c_void, value: i32) -> i32;
        pub fn MIDISend(port: Ref, destination: Ref, list: *const c_void) -> i32;
        pub fn MIDIReceived(source: Ref, list: *const c_void) -> i32;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        pub fn CFRunLoopRun();
    }

    unsafe extern "C" {
        pub fn mach_absolute_time() -> u64;
        pub fn mach_timebase_info(ratio: *mut [u32; 2]) -> i32;
    }
}

/// The host's clock, in the ticks CoreMIDI stamps messages with.
fn now() -> u64 {
    unsafe { sys::mach_absolute_time() }
}

/// `ticks` of the host's clock in nanoseconds.
fn nanos(ticks: u64) -> u64 {
    static RATIO: OnceLock<[u32; 2]> = OnceLock::new();
    let [n, d] = *RATIO.get_or_init(|| {
        let mut r = [1, 1];
        unsafe { sys::mach_timebase_info(&mut r) };
        r
    });
    (u128::from(ticks) * u128::from(n) / u128::from(d)) as u64
}

fn cf(s: &NSString) -> *const c_void {
    // NSString and CFString are the same object.
    std::ptr::from_ref(s).cast()
}

fn display_name(object: sys::Ref) -> String {
    let mut s: *const c_void = std::ptr::null();
    if unsafe { sys::MIDIObjectGetStringProperty(object, sys::kMIDIPropertyDisplayName, &mut s) } != 0 || s.is_null() {
        return String::new();
    }
    // The property is a copy, which is ours to release, and its text goes with
    // the pool: the threads here have none.
    autoreleasepool(|_| {
        unsafe { Retained::from_raw(s.cast_mut().cast::<NSString>()) }.map_or_else(String::new, |s| {
            let utf8: *const c_char = s.UTF8String();
            if utf8.is_null() { String::new() } else { unsafe { CStr::from_ptr(utf8) }.to_string_lossy().into_owned() }
        })
    })
}

type Endpoints = Vec<(sys::Ref, String)>;

/// What a MIDI In can hear and what a MIDI Out can play to, until the watch
/// hears of a change: each name is a question to the MIDI server.
static THERE: Mutex<Option<Arc<[Endpoints; 2]>>> = Mutex::new(None);

fn there() -> Arc<[Endpoints; 2]> {
    let named = |r| (r, display_name(r));
    THERE.lock().get_or_insert_with(|| {
        let sources = (0..unsafe { sys::MIDIGetNumberOfSources() }).map(|i| named(unsafe { sys::MIDIGetSource(i) })).collect();
        let destinations = (0..unsafe { sys::MIDIGetNumberOfDestinations() }).map(|i| named(unsafe { sys::MIDIGetDestination(i) })).collect();
        Arc::new([sources, destinations])
    }).clone()
}

fn find(list: &Endpoints, name: &str) -> sys::Ref {
    list.iter().find(|e| e.1.eq_ignore_ascii_case(name)).map_or(0, |e| e.0)
}

/// The devices, buses and other programs' ports there are for `side`, by name.
pub fn devices(side: MidiSide) -> Vec<String> {
    if start() != 0 {
        return Vec::new();
    }
    let mut names: Vec<String> = Vec::new();
    for (_, name) in &there()[side as usize] {
        // Of two with one name the first is the one connected.
        if name != NAME && !name.is_empty() && !names.contains(name) {
            names.push(name.clone());
        }
    }
    names
}

/// Who is told that a device came or went.
static WATCHERS: Mutex<Vec<Weak<Shared>>> = Mutex::new(Vec::new());

/// Open CoreMIDI for the process. It reports changes, and brings its own list
/// of devices up to date, only through the run loop of the thread that made
/// the first client: that has to be a thread that runs one for good.
fn start() -> i32 {
    static STATUS: OnceLock<i32> = OnceLock::new();
    *STATUS.get_or_init(|| {
        let (tell, told) = mpsc::channel();
        let run = move || {
            let title = NSString::from_str("IRIS watch");
            let changed = RcBlock::new(|_message: *const c_void| {
                *THERE.lock() = None;
                let all: Vec<_> = WATCHERS.lock().iter().filter_map(Weak::upgrade).collect();
                all.iter().for_each(|s| s.connect());
            });
            let mut client = 0;
            let status = unsafe { sys::MIDIClientCreateWithBlock(cf(&title), &mut client, RcBlock::as_ptr(&changed).cast()) };
            let _ = tell.send(status);
            while status == 0 {
                unsafe { sys::CFRunLoopRun() };
                std::thread::sleep(Duration::from_secs(1));
            }
        };
        match std::thread::Builder::new().name("CoreMIDI".into()).spawn(run) {
            Ok(_) => told.recv().unwrap_or(-1),
            Err(_) => -1,
        }
    })
}

/// A packet list read into `(time, bytes)`. `MIDIPacketList` is a count and
/// packets of time (8 bytes), length (2) and data, packed to 4 bytes; on
/// Apple silicon each packet starts on a multiple of 4.
///
/// # Safety
/// `list` is a packet list CoreMIDI handed to a read callback.
unsafe fn packets(list: *const c_void, mut each: impl FnMut(u64, &[u8])) {
    let p = list.cast::<u8>();
    let count = unsafe { p.cast::<u32>().read_unaligned() };
    let mut at = unsafe { p.add(4) };
    for _ in 0..count {
        let time = unsafe { at.cast::<u64>().read_unaligned() };
        let len = unsafe { at.add(8).cast::<u16>().read_unaligned() } as usize;
        each(time, unsafe { std::slice::from_raw_parts(at.add(10), len) });
        at = unsafe { at.add(10 + len) };
        if cfg!(target_arch = "aarch64") {
            at = unsafe { at.add(at.align_offset(4)) };
        }
    }
}

/// `bytes` as a packet list to send now, one packet or several.
fn packet_list(bytes: &[u8]) -> Vec<u32> {
    // A packet's length is 16 bits; CoreMIDI takes a SysEx in parts.
    let parts: Vec<&[u8]> = bytes.chunks(32 * 1024).collect();
    let mut out = (parts.len() as u32).to_ne_bytes().to_vec();
    for p in parts {
        out.extend(0u64.to_ne_bytes());
        out.extend((p.len() as u16).to_ne_bytes());
        out.extend(p);
        if cfg!(target_arch = "aarch64") {
            out.resize(out.len().next_multiple_of(4), 0);
        }
    }
    out.resize(out.len().next_multiple_of(4), 0);
    out.chunks_exact(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect()
}

/// What a side is connected to now: a port of IRIS's own, another's, or (0)
/// nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Jack {
    own: bool,
    at: sys::Ref,
}

struct Shared {
    /// What is wanted on MIDI In and MIDI Out. Held while the jacks follow:
    /// the watch and who changes it both see to that.
    plugs: Mutex<[MidiPlug; 2]>,
    jacks: Mutex<[Jack; 2]>,
    /// Bytes for the guest, each with the host time it is for, in the order
    /// of those: a sequencer can send its clock ahead.
    rx: Mutex<VecDeque<(u64, u8)>>,
    /// Has the UART look again when the first byte's time comes.
    timer: OnceLock<Timer>,
    in_port: AtomicU32,
    out_port: AtomicU32,
    received: AtomicU64,
    clocks: AtomicU64,
    sent: AtomicU64,
    dropped: AtomicU64,
}

impl Shared {
    /// Queue `bytes` for host time `time`, or for now if it is 0. The UART
    /// is told by [`read`], once for all the packets of a call.
    fn take(&self, time: u64, bytes: &[u8]) {
        let time = if time == 0 { now() } else { time };
        let mut rx = self.rx.lock();
        if rx.len() + bytes.len() > RX_MAX {
            self.dropped.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            return;
        }
        // Nearly always at the end. A packet holds whole messages, or part of
        // a SysEx whose other parts have no earlier time.
        let at = rx.partition_point(|e| e.0 <= time);
        for (i, b) in bytes.iter().enumerate() {
            rx.insert(at + i, (time, *b));
        }
        let clocks = bytes.iter().filter(|b| **b == 0xf8).count() as u64;
        self.clocks.fetch_add(clocks, Ordering::Relaxed);
        self.received.fetch_add(bytes.len() as u64 - clocks, Ordering::Relaxed);
    }

    /// Find the wanted devices again: one may have come, gone or changed.
    fn connect(&self) {
        self.connect_to(&self.plugs.lock());
    }

    fn connect_to(&self, plugs: &[MidiPlug; 2]) {
        let there = there();
        for side in [MidiSide::In, MidiSide::Out] {
            let MidiPlug::Device(name) = &plugs[side as usize] else { continue };
            let was = self.jacks.lock()[side as usize].at;
            let mut at = find(&there[side as usize], name);
            if at == was {
                continue;
            }
            if side == MidiSide::In {
                let port = self.in_port.load(Ordering::SeqCst);
                if was != 0 {
                    unsafe { sys::MIDIPortDisconnectSource(port, was) };
                }
                if at != 0 && unsafe { sys::MIDIPortConnectSource(port, at, std::ptr::null_mut()) } != 0 {
                    at = 0;
                }
            }
            self.jacks.lock()[side as usize].at = at;
            log::info!("midi_raw: {name}: {}", if at == 0 { "gone; waiting for it" } else { "connected" });
        }
    }

    /// Take what is on `side` off.
    fn unplug(&self, side: MidiSide) {
        let was = std::mem::take(&mut self.jacks.lock()[side as usize]);
        if was.own {
            unsafe { sys::MIDIEndpointDispose(was.at) };
        } else if side == MidiSide::In && was.at != 0 {
            unsafe { sys::MIDIPortDisconnectSource(self.in_port.load(Ordering::SeqCst), was.at) };
        }
    }

    fn send(&self, bytes: &[u8]) {
        let to = self.jacks.lock()[MidiSide::Out as usize];
        if to.at == 0 {
            return;
        }
        let list = packet_list(bytes);
        let list = list.as_ptr().cast();
        if to.own {
            unsafe { sys::MIDIReceived(to.at, list) };
        } else {
            unsafe { sys::MIDISend(self.out_port.load(Ordering::SeqCst), to.at, list) };
        }
        self.sent.fetch_add(bytes.len() as u64, Ordering::Relaxed);
    }
}

/// CoreMIDI's read callback, on a thread of its own.
unsafe extern "C" fn read(list: *const c_void, client: *mut c_void, _source: *mut c_void) {
    let shared = unsafe { &*client.cast::<Shared>() };
    unsafe { packets(list, |time, bytes| shared.take(time, bytes)) };
    // Nothing else has the UART take its input.
    host_io().wake.notify();
}

/// CoreMIDI as what is on a serial port.
pub struct CoreMidi {
    client: sys::Ref,
    /// The virtual ports' name.
    own: String,
    shared: Arc<Shared>,
    tx: Mutex<MidiParser>,
}

fn check(what: &str, status: i32) -> io::Result<()> {
    if status == 0 { Ok(()) } else { Err(io::Error::other(format!("CoreMIDI: {what}: error {status}"))) }
}

impl CoreMidi {
    /// A port with `plugs` on its MIDI In and its MIDI Out.
    pub fn open(plugs: &[MidiPlug; 2]) -> io::Result<Self> {
        Self::open_as(NAME, plugs)
    }

    pub(super) fn open_as(own: &str, plugs: &[MidiPlug; 2]) -> io::Result<Self> {
        let this = Self::named(own)?;
        this.plug(plugs)?;
        Ok(this)
    }

    /// A port with nothing plugged in.
    pub(super) fn new() -> io::Result<Self> {
        Self::named(NAME)
    }

    fn named(own: &str) -> io::Result<Self> {
        let shared = Arc::new(Shared {
            plugs: Mutex::new([MidiPlug::Off, MidiPlug::Off]),
            jacks: Mutex::default(),
            rx: Mutex::new(VecDeque::new()),
            timer: OnceLock::new(),
            in_port: AtomicU32::new(0),
            out_port: AtomicU32::new(0),
            received: AtomicU64::new(0),
            clocks: AtomicU64::new(0),
            sent: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        });
        let title = NSString::from_str(own);
        check("start", start())?;
        let mut client = 0;
        check("client", unsafe { sys::MIDIClientCreateWithBlock(cf(&title), &mut client, std::ptr::null()) })?;
        // Kept for good: nothing says a read callback under way has ended
        // when the client is disposed of.
        std::mem::forget(shared.clone());
        let this = Self { client, own: own.into(), shared, tx: Mutex::new(MidiParser::new()) };
        let s = &this.shared;
        let mut made = 0;
        check("input port", unsafe { sys::MIDIInputPortCreate(client, cf(&title), read, this.context(), &mut made) })?;
        s.in_port.store(made, Ordering::SeqCst);
        check("output port", unsafe { sys::MIDIOutputPortCreate(client, cf(&title), &mut made) })?;
        s.out_port.store(made, Ordering::SeqCst);
        let mut watchers = WATCHERS.lock();
        watchers.retain(|w| w.strong_count() > 0);
        watchers.push(Arc::downgrade(s));
        drop(watchers);
        Ok(this)
    }

    /// Forget what was on its way when the last device went: the guest's line has been used for something else since.
    pub(super) fn clear(&self) {
        *self.tx.lock() = MidiParser::new();
        self.shared.rx.lock().clear();
    }

    /// What a read callback gets.
    fn context(&self) -> *mut c_void {
        Arc::as_ptr(&self.shared).cast_mut().cast()
    }

    /// What is wanted on MIDI In and MIDI Out.
    pub fn plugs(&self) -> [MidiPlug; 2] {
        self.shared.plugs.lock().clone()
    }

    /// Put `plugs` on MIDI In and MIDI Out. A side that has its own already is
    /// left alone: a program that uses the virtual ports does not lose them.
    pub fn plug(&self, plugs: &[MidiPlug; 2]) -> io::Result<()> {
        let s = &self.shared;
        let mut on = s.plugs.lock();
        for side in [MidiSide::In, MidiSide::Out] {
            let (i, new) = (side as usize, &plugs[side as usize]);
            if on[i] == *new {
                continue;
            }
            s.unplug(side);
            on[i] = MidiPlug::Off;
            if *new == MidiPlug::Own {
                s.jacks.lock()[i] = Jack { own: true, at: self.virtual_port(side)? };
            }
            on[i] = new.clone();
        }
        // CoreMIDI lists a new port at once, and the watch hears of it a quarter of a second later.
        *THERE.lock() = None;
        s.connect_to(&on);
        for side in [MidiSide::In, MidiSide::Out] {
            if let (MidiPlug::Device(name), 0) = (&on[side as usize], s.jacks.lock()[side as usize].at) {
                log::warn!("midi_raw: no MIDI device named \"{name}\" yet; there are: {}", devices(side).join(", "));
            }
        }
        Ok(())
    }

    fn virtual_port(&self, side: MidiSide) -> io::Result<sys::Ref> {
        let (title, mut made) = (NSString::from_str(&self.own), 0);
        // The same ids every time, so that programs find the ports again.
        let id = self.own.bytes().fold(0x4952_4953i32, |h, b| h.wrapping_mul(31).wrapping_add(b as i32)) & 0x7fff_fffe;
        match side {
            MidiSide::In => check("virtual input", unsafe { sys::MIDIDestinationCreate(self.client, cf(&title), read, self.context(), &mut made) })?,
            MidiSide::Out => check("virtual output", unsafe { sys::MIDISourceCreate(self.client, cf(&title), &mut made) })?,
        }
        unsafe { sys::MIDIObjectSetIntegerProperty(made, sys::kMIDIPropertyUniqueID, id + side as i32) };
        Ok(made)
    }
}

impl SerialBackend for CoreMidi {
    /// CoreMIDI takes whole messages: a byte goes once it completes one.
    fn send_byte(&self, byte: u8) {
        let Some(m) = self.tx.lock().push(byte) else { return };
        match m {
            MidiMessage::Channel { status, data1, .. } if matches!(status, 0xc0..=0xdf) => self.shared.send(&[status, data1]),
            MidiMessage::Channel { status, data1, data2 } => self.shared.send(&[status, data1, data2]),
            MidiMessage::Common { status: status @ 0xf2, data } => self.shared.send(&[status, data[0], data[1]]),
            MidiMessage::Common { status: status @ (0xf1 | 0xf3), data } => self.shared.send(&[status, data[0]]),
            MidiMessage::Common { status, .. } | MidiMessage::RealTime(status) => self.shared.send(&[status]),
            MidiMessage::SysEx(x) => self.shared.send(&x),
        }
    }

    fn recv_byte(&self) -> io::Result<u8> {
        let mut rx = self.shared.rx.lock();
        if let Some((time, byte)) = rx.front().copied() {
            let early = time.saturating_sub(now());
            if early == 0 {
                rx.pop_front();
                return Ok(byte);
            }
            if let Some(t) = self.shared.timer.get() {
                t.set_due(Some(t.now() + nanos(early)));
            }
        }
        Err(io::ErrorKind::WouldBlock.into())
    }

    fn bind_timers(&self, tm: &Arc<TimerManager>) {
        self.shared.timer.get_or_init(|| {
            let t = Timer::new(tm, &Arc::downgrade(&self.shared), |_: &Shared, _| host_io().wake.notify());
            t.start();
            t
        });
    }

    fn raw(&self) -> bool {
        true
    }

    fn describe(&self) -> String {
        let s = &self.shared;
        let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let (plugs, jacks) = (s.plugs.lock().clone(), *s.jacks.lock());
        let end = |side: MidiSide| match &plugs[side as usize] {
            MidiPlug::Off => "nothing".to_string(),
            MidiPlug::Own => format!("its port \"{}\"", self.own),
            MidiPlug::Device(d) => format!("\"{d}\"{}", if jacks[side as usize].at == 0 { ", not there" } else { "" }),
        };
        let (from, to) = (end(MidiSide::In), end(MidiSide::Out));
        let what = if from == to { format!("CoreMIDI {from}") } else { format!("CoreMIDI from {from}, to {to}") };
        let dropped = if n(&s.dropped) == 0 { String::new() } else { format!(", {} dropped", n(&s.dropped)) };
        format!("{what}; in {} clocks and {} other bytes{dropped}, out {} bytes", n(&s.clocks), n(&s.received), n(&s.sent))
    }
}

impl Drop for CoreMidi {
    fn drop(&mut self) {
        WATCHERS.lock().retain(|w| !std::ptr::eq(w.as_ptr(), Arc::as_ptr(&self.shared)));
        unsafe { sys::MIDIClientDispose(self.client) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn both(name: &str) -> [MidiPlug; 2] {
        [(); 2].map(|_| MidiPlug::Device(name.into()))
    }

    const OWN: [MidiPlug; 2] = [MidiPlug::Own, MidiPlug::Own];

    #[test]
    fn a_packet_list_reads_back() {
        let long = vec![0x55u8; 70_001];
        for bytes in [&[0xf8u8][..], &[0x90, 60, 100], &long] {
            let list = packet_list(bytes);
            let mut got = Vec::new();
            unsafe { packets(list.as_ptr().cast(), |t, b| { assert_eq!(t, 0); got.extend_from_slice(b) }) };
            assert_eq!(got, bytes);
        }
    }

    fn read_n(m: &CoreMidi, n: usize) -> Vec<u8> {
        let end = Instant::now() + Duration::from_secs(3);
        let mut got = Vec::new();
        while got.len() < n && Instant::now() < end {
            match m.recv_byte() {
                Ok(b) => got.push(b),
                Err(_) => std::thread::sleep(Duration::from_millis(1)),
            }
        }
        got
    }

    /// Two guests on one Mac: one with the virtual ports, the other connected
    /// to them by name before they exist.
    #[test]
    fn bytes_pass_both_ways_and_a_late_device_is_found() {
        let own = format!("IRIS test {}", std::process::id());
        let Ok(late) = CoreMidi::open_as("IRIS test peer", &both(&own)) else { return };     // no MIDI server
        assert!(late.describe().contains("not there"), "{}", late.describe());
        late.send_byte(0xf8);
        let ports = CoreMidi::open_as(&own, &OWN).unwrap();
        let end = Instant::now() + Duration::from_secs(5);
        while late.describe().contains("not there") && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(100));
        for b in [0xfa, 0xf8, 0x90, 60, 100, 62, 0] {
            late.send_byte(b);
        }
        assert_eq!(read_n(&ports, 8), [0xfa, 0xf8, 0x90, 60, 100, 0x90, 62, 0], "running status is written out");
        for b in [0xc0, 5, 0xf0, 1, 2, 3, 0xf7, 0xf2, 4, 5] {
            ports.send_byte(b);
        }
        assert_eq!(read_n(&late, 10), [0xc0, 5, 0xf0, 1, 2, 3, 0xf7, 0xf2, 4, 5]);
        assert!(ports.describe().contains("in 1 clocks"), "{}", ports.describe());
        drop(ports);
        let end = Instant::now() + Duration::from_secs(5);
        while !late.describe().contains("not there") && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(late.describe().contains("not there"), "{}", late.describe());
    }

    /// One side changes and the other goes on: its virtual port stays the one that programs have open.
    #[test]
    fn a_side_changes_while_the_other_goes_on() {
        let own = format!("IRIS side {}", std::process::id());
        let Ok(ports) = CoreMidi::open_as(&own, &OWN) else { return };
        let peer = CoreMidi::open_as("IRIS side peer", &both(&own)).unwrap();
        assert!(!peer.describe().contains("not there"), "{}", peer.describe());
        let jacks = || *ports.shared.jacks.lock();
        let before = jacks();
        ports.plug(&[MidiPlug::Own, MidiPlug::Off]).unwrap();
        assert_eq!(jacks(), [before[0], Jack::default()]);
        ports.send_byte(0xfa);
        peer.send_byte(0xf8);
        assert_eq!(read_n(&ports, 1), [0xf8], "MIDI In goes on");
        ports.plug(&OWN).unwrap();
        let (end, hears) = (Instant::now() + Duration::from_secs(5), || peer.shared.jacks.lock()[MidiSide::In as usize].at);
        while hears() != jacks()[MidiSide::Out as usize].at && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(100));
        ports.send_byte(0xfc);
        assert_eq!(read_n(&peer, 1), [0xfc], "and nothing was sent while MIDI Out was off");
        peer.plug(&[MidiPlug::Off, MidiPlug::Off]).unwrap();
        ports.send_byte(0xfa);
        std::thread::sleep(Duration::from_millis(50));
        assert!(peer.recv_byte().is_err(), "a device taken off is not heard");
    }

    #[test]
    fn a_byte_waits_for_its_time() {
        let Ok(m) = CoreMidi::open_as("IRIS test clock", &both("no such device")) else { return };
        let later = now() + (1 << 40);
        m.shared.take(later, &[0xf8]);
        m.shared.take(0, &[0x90, 60, 100]);
        m.shared.take(0, &[0xfa]);
        assert_eq!([(); 4].map(|_| m.recv_byte().unwrap()), [0x90, 60, 100, 0xfa], "what is due goes ahead of a later byte");
        assert!(m.recv_byte().is_err());
        m.shared.take(0, &vec![0; RX_MAX]);
        assert_eq!(m.shared.rx.lock().len(), 1, "a full queue refuses");
    }

    /// The thread that runs the UARTs' receive side sleeps until it is woken:
    /// by a message that comes, and by the timer for one that came early.
    #[test]
    fn a_message_wakes_the_uart_and_an_early_one_does_at_its_time() {
        let own = format!("IRIS wake {}", std::process::id());
        let Ok(m) = CoreMidi::open_as(&own, &OWN) else { return };
        let timers = Arc::new(TimerManager::new());
        m.bind_timers(&timers);
        let m = Arc::new(m);
        let peer = CoreMidi::open_as("IRIS wake peer", &both(&own)).unwrap();
        let (tx, rx) = mpsc::channel();
        let line = m.clone();
        let _pump = host_io().add(move || line.recv_byte().is_ok_and(|b| tx.send((b, now())).is_ok()));
        let mut slowest = 0;
        for i in 0..20 {
            std::thread::sleep(Duration::from_millis(20));      // the thread sleeps again
            let sent = now();
            peer.send_byte(0xf8);
            let (b, at) = rx.recv_timeout(Duration::from_secs(10)).unwrap_or_else(|_| panic!("clock {i} never reached the UART"));
            assert_eq!(b, 0xf8);
            slowest = slowest.max(nanos(at - sent));
        }
        assert!(slowest < 5_000_000_000, "{slowest} ns");
        let due = now() + (1 << 20);        // 44 ms on Apple silicon, 1 ms on an Intel Mac
        m.shared.take(due, &[0xfa]);
        host_io().wake.notify();
        let (b, at) = rx.recv_timeout(Duration::from_secs(10)).expect("the timer never woke the UART");
        assert!(b == 0xfa && at >= due);
    }
}
