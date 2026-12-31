//! `midi_raw` on a Mac: a guest serial port as a CoreMIDI device.
//!
//! `path = "coremidi"` makes virtual ports named IRIS, which other programs
//! send to and receive from. `"coremidi:NAME"` connects to a MIDI device or
//! bus that is there, both ways, and again when it comes back.

use std::collections::VecDeque;
use std::ffi::{c_char, c_void, CStr};
use std::io;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, OnceLock, Weak};
use std::time::Duration;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2_foundation::NSString;
use parking_lot::Mutex;

use super::midi::{MidiMessage, MidiParser};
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

/// The name after `coremidi:`, or none for the virtual ports; `None` if
/// `path` is not CoreMIDI's.
pub fn wanted(path: &str) -> Option<Option<&str>> {
    let rest = path.strip_prefix("coremidi")?;
    match rest.strip_prefix(':') {
        Some(name) if !name.trim().is_empty() => Some(Some(name.trim())),
        None if !rest.is_empty() => None,
        _ => Some(None),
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
    // The property is a copy, which is ours to release.
    unsafe { Retained::from_raw(s.cast_mut().cast::<NSString>()) }.map_or_else(String::new, |s| {
        let utf8: *const c_char = s.UTF8String();
        if utf8.is_null() { String::new() } else { unsafe { CStr::from_ptr(utf8) }.to_string_lossy().into_owned() }
    })
}

fn sources() -> Vec<(sys::Ref, String)> {
    (0..unsafe { sys::MIDIGetNumberOfSources() }).map(|i| unsafe { sys::MIDIGetSource(i) }).map(|r| (r, display_name(r))).collect()
}

fn destinations() -> Vec<(sys::Ref, String)> {
    (0..unsafe { sys::MIDIGetNumberOfDestinations() }).map(|i| unsafe { sys::MIDIGetDestination(i) }).map(|r| (r, display_name(r))).collect()
}

fn find(list: &[(sys::Ref, String)], name: &str) -> sys::Ref {
    list.iter().find(|e| e.1.eq_ignore_ascii_case(name)).map_or(0, |e| e.0)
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

struct Shared {
    /// The device wanted, or none for the virtual ports.
    name: Option<String>,
    /// Bytes for the guest, each with the host time it is for, in the order
    /// of those: a sequencer can send its clock ahead.
    rx: Mutex<VecDeque<(u64, u8)>>,
    /// Has the UART look again when the first byte's time comes.
    timer: OnceLock<Timer>,
    /// Held while it looks for the device: the watch and the opener both do.
    connecting: Mutex<()>,
    in_port: AtomicU32,
    out_port: AtomicU32,
    source: AtomicU32,
    destination: AtomicU32,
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

    /// Find the wanted device again: it may have come, gone or changed.
    fn connect(&self) {
        let Some(name) = self.name.as_deref() else { return };
        let _one = self.connecting.lock();
        let (source, destination) = (find(&sources(), name), find(&destinations(), name));
        let was = self.source.swap(source, Ordering::SeqCst);
        if was != source {
            let port = self.in_port.load(Ordering::SeqCst);
            if was != 0 {
                unsafe { sys::MIDIPortDisconnectSource(port, was) };
            }
            if source != 0 && unsafe { sys::MIDIPortConnectSource(port, source, std::ptr::null_mut()) } != 0 {
                self.source.store(0, Ordering::SeqCst);
            }
        }
        let had = self.destination.swap(destination, Ordering::SeqCst);
        if (was, had) != (source, destination) {
            log::info!("midi_raw: {name}: {}", if source | destination == 0 { "gone; waiting for it" } else { "connected" });
        }
    }

    fn send(&self, bytes: &[u8]) {
        let list = packet_list(bytes);
        let list = list.as_ptr().cast();
        let to = self.destination.load(Ordering::SeqCst);
        match self.name {
            None => unsafe { sys::MIDIReceived(self.source.load(Ordering::SeqCst), list) },
            Some(_) if to == 0 => return,
            Some(_) => unsafe { sys::MIDISend(self.out_port.load(Ordering::SeqCst), to, list) },
        };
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

/// A CoreMIDI device as what is on a serial port.
pub struct CoreMidi {
    client: sys::Ref,
    shared: Arc<Shared>,
    tx: Mutex<MidiParser>,
}

fn check(what: &str, status: i32) -> io::Result<()> {
    if status == 0 { Ok(()) } else { Err(io::Error::other(format!("CoreMIDI: {what}: error {status}"))) }
}

impl CoreMidi {
    /// The virtual ports, or with a `name` the device that has it, now or
    /// when it comes.
    pub fn open(name: Option<&str>) -> io::Result<Self> {
        Self::open_as(NAME, name)
    }

    fn open_as(own: &str, name: Option<&str>) -> io::Result<Self> {
        let shared = Arc::new(Shared {
            name: name.map(str::to_string),
            rx: Mutex::new(VecDeque::new()),
            timer: OnceLock::new(),
            connecting: Mutex::new(()),
            in_port: AtomicU32::new(0),
            out_port: AtomicU32::new(0),
            source: AtomicU32::new(0),
            destination: AtomicU32::new(0),
            received: AtomicU64::new(0),
            clocks: AtomicU64::new(0),
            sent: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        });
        let title = NSString::from_str(own);
        check("start", start())?;
        let mut client = 0;
        check("client", unsafe { sys::MIDIClientCreateWithBlock(cf(&title), &mut client, std::ptr::null()) })?;
        let this = Self { client, shared, tx: Mutex::new(MidiParser::new()) };
        let s = &this.shared;
        // Kept for good: nothing says a read callback under way has ended
        // when the client is disposed of.
        let context = Arc::into_raw(s.clone()).cast_mut().cast::<c_void>();
        let mut made = 0;
        if name.is_some() {
            check("input port", unsafe { sys::MIDIInputPortCreate(client, cf(&title), read, context, &mut made) })?;
            s.in_port.store(made, Ordering::SeqCst);
            check("output port", unsafe { sys::MIDIOutputPortCreate(client, cf(&title), &mut made) })?;
            s.out_port.store(made, Ordering::SeqCst);
            let mut watchers = WATCHERS.lock();
            watchers.retain(|w| w.strong_count() > 0);
            watchers.push(Arc::downgrade(s));
            drop(watchers);
            s.connect();
            if s.source.load(Ordering::SeqCst) | s.destination.load(Ordering::SeqCst) == 0 {
                let mut have: Vec<String> = sources().into_iter().chain(destinations()).map(|e| e.1).collect();
                have.sort();
                have.dedup();
                log::warn!("midi_raw: no MIDI device named \"{}\" yet; there are: {}", name.unwrap_or_default(), have.join(", "));
            }
        } else {
            // The same ids every time, so that programs find the ports again.
            let id = own.bytes().fold(0x4952_4953i32, |h, b| h.wrapping_mul(31).wrapping_add(b as i32)) & 0x7fff_fffe;
            check("virtual input", unsafe { sys::MIDIDestinationCreate(client, cf(&title), read, context, &mut made) })?;
            unsafe { sys::MIDIObjectSetIntegerProperty(made, sys::kMIDIPropertyUniqueID, id) };
            s.destination.store(made, Ordering::SeqCst);
            check("virtual output", unsafe { sys::MIDISourceCreate(client, cf(&title), &mut made) })?;
            unsafe { sys::MIDIObjectSetIntegerProperty(made, sys::kMIDIPropertyUniqueID, id + 1) };
            s.source.store(made, Ordering::SeqCst);
        }
        Ok(this)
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
        let what = match &s.name {
            None => format!("CoreMIDI ports \"{NAME}\""),
            Some(d) if s.source.load(Ordering::Relaxed) | s.destination.load(Ordering::Relaxed) == 0 => format!("CoreMIDI \"{d}\", not there"),
            Some(d) => format!("CoreMIDI \"{d}\""),
        };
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

    #[test]
    fn a_path_names_the_ports() {
        assert_eq!(wanted("coremidi"), Some(None));
        assert_eq!(wanted("coremidi:"), Some(None));
        assert_eq!(wanted("coremidi:IAC Driver Bus 1"), Some(Some("IAC Driver Bus 1")));
        assert_eq!(wanted("/dev/snd/midiC1D0"), None);
        assert_eq!(wanted("coremidix"), None);
    }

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
        let Ok(late) = CoreMidi::open_as("IRIS test peer", Some(&own)) else { return };     // no MIDI server
        assert!(late.describe().contains("not there"), "{}", late.describe());
        late.send_byte(0xf8);
        let ports = CoreMidi::open_as(&own, None).unwrap();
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

    #[test]
    fn a_byte_waits_for_its_time() {
        let Ok(m) = CoreMidi::open_as("IRIS test clock", Some("no such device")) else { return };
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
        let Ok(m) = CoreMidi::open_as(&own, None) else { return };
        let timers = Arc::new(TimerManager::new());
        m.bind_timers(&timers);
        let m = Arc::new(m);
        let peer = CoreMidi::open_as("IRIS wake peer", Some(&own)).unwrap();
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
