//! Host call 3001 (`iris_hostcall::VIDEO`): the picture at the machine's video
//! input, in whole frames of the size a program asks for, straight into its
//! memory, and a program's own picture out to the host's applications. A video board gives fields of broadcast size; this is for programs
//! in the guest that want the host's detail. No SGI hardware did it.
//!
//! The source is the machine's first `camera` entry. It is opened by the
//! first [`GRAB`] and closed when none has come for a while, as a board's is
//! by its capture. The board may use the same source meanwhile.
//!
//! | operation | arguments | result |
//! |---|---|---|
//! | [`VERSION`] | | 2 |
//! | [`GRAB`] | width, height, a frame's number or 0 | the newest frame's number, the one given if there is no newer, 0 before the first |
//! | [`ROWS`] | the frame's number, first row, rows, address | the rows copied: R, G, B, A bytes, the top row first |
//!
//! | [`PUT`] | width, height, first row, rows, address | the rows taken into the next picture out: R, G, B, A bytes, the bottom row first, as OpenGL reads them |
//! | [`SHOW`] | width, height, address and length of a name | 0: that picture is published as the Syphon server of that name. With width 0 the server goes; ENODEV without Syphon |
//!
//! The picture out needs no window on the guest's screen, so nothing covers
//! it, and it keeps all its colours where the screen has fewer.
//!
//! [`GRAB`] holds its frame for the [`ROWS`] that follow, so a picture is
//! never made of two. Errors: ENODEV, no camera entry; EIO, it does not open;
//! EAGAIN, another grab has replaced the frame; EINVAL.
//!
//! A program should ask for few enough rows at once that their pages fit the
//! TLB, and touch those pages first: every page that is not there costs a
//! need-page answer and the call over again.
//!
//! The source is changed for the whole machine, the board too
//! ([`crate::video_switch`]):
//!
//! | operation | arguments | result |
//! |---|---|---|
//! | [`SOURCE`] | a number from 1, or 0 | that source is on, or with 0 the one after what was; its number |
//! | [`SOURCE_NAMED`] | address and length of a `backend` | that source is on; its number |
//! | [`SOURCE_NAME`] | a number from 1, or 0 for the one that is on, address, size | its number; its `backend` is written there with a 0 after it, cut to fit |

use std::sync::Arc;
use std::time::{Duration, Instant};

use iris_hostcall::{GuestMemory, Reply, Service};
use parking_lot::Mutex;

use crate::config::{CameraDevice, MachineConfig, VinoSource};
use crate::dev::camera::CameraSource;
use crate::syphon_out::Picture;
use crate::video_switch::{self, Switch};

pub const VERSION: u64 = 0;
pub const GRAB: u64 = 1;
pub const ROWS: u64 = 2;
pub const PUT: u64 = 3;
pub const SHOW: u64 = 4;
pub const SOURCE: u64 = 5;
pub const SOURCE_NAMED: u64 = 6;
pub const SOURCE_NAME: u64 = 7;

const EIO: u64 = 5;
const EAGAIN: u64 = 11;
const ENODEV: u64 = 19;
const EINVAL: u64 = 22;

/// The source closes when nothing was asked for so long.
const IDLE: Duration = Duration::from_secs(2);
/// Test pictures come this often.
const PATTERN: Duration = Duration::from_millis(33);

enum Source {
    Camera(CameraSource),
    Pattern(Instant),
    Black,
}

struct Open {
    source: Source,
    size: (u32, u32),
    /// Where the switch was.
    turn: u64,
    began: Instant,
    asked: Instant,
}

struct Held {
    number: u64,
    /// The source's own number, and whose source it was.
    from: (u64, u64),
    size: (u32, u32),
    pixels: Arc<Vec<u8>>,
}

/// The server of the picture out.
struct Out {
    name: String,
    picture: Picture,
    shown: Instant,
}

/// Empty `slot` from a thread of its own once `idle` says so; `old` too, what
/// was in it: dropping a camera waits for its thread, which the CPU must not.
fn keep<T: Send + 'static>(slot: &Arc<Mutex<Option<T>>>, old: Option<T>, idle: fn(&T) -> bool) -> std::io::Result<()> {
    let slot = Arc::downgrade(slot);
    std::thread::Builder::new().name("iris-host-video".into()).spawn(move || {
        drop(old);
        while let Some(slot) = slot.upgrade() {
            let gone = {
                let mut s = slot.lock();
                if s.as_ref().is_none_or(idle) { Some(s.take()) } else { None }
            };
            if gone.is_some() {
                return;
            }
            drop(slot);
            std::thread::sleep(IDLE / 4);
        }
    }).map(|_| ())
}

struct HostVideo {
    out: Arc<Mutex<Option<Out>>>,
    /// The picture being put together, top row first, and its size.
    next: (Vec<u32>, (u64, u64)),
    switch: Option<Arc<Switch>>,
    open: Arc<Mutex<Option<Open>>>,
    held: Option<Held>,
    /// Sources opened and frames given so far.
    opened: u64,
    given: u64,
}

/// Answer the call with the first `camera` of `cfg` from now on.
pub fn register(cfg: &MachineConfig) {
    iris_hostcall::register(iris_hostcall::VIDEO, Box::new(HostVideo::new(cfg.any_camera().cloned())));
}

impl HostVideo {
    fn new(camera: Option<CameraDevice>) -> Self {
        Self { out: Arc::default(), next: Default::default(), switch: camera.map(Switch::new), open: Arc::default(), held: None, opened: 0, given: 0 }
    }

    /// Open the source, and close it once it is no longer asked for.
    fn start(&mut self, w: u32, h: u32) -> Result<(), u64> {
        let (turn, camera) = self.switch.as_ref().ok_or(ENODEV)?.now();
        let (source, index) = camera.end().map_err(|_| EINVAL)?;
        let source = match source {
            VinoSource::TestPattern => Source::Pattern(Instant::now()),
            VinoSource::Black | VinoSource::Off => Source::Black,
            other => Source::Camera(CameraSource::progressive(&other, index, w, h).map_err(|e| {
                eprintln!("host video: {e}");
                EIO
            })?),
        };
        let old = self.open.lock().replace(Open { source, size: (w, h), turn, began: Instant::now(), asked: Instant::now() });
        self.opened += 1;
        keep(&self.open, old, |o| o.asked.elapsed() >= IDLE).map_err(|_| EIO)?;
        Ok(())
    }

    fn grab(&mut self, w: u64, h: u64, last: u64) -> Result<u64, u64> {
        if !(64..=2048).contains(&w) || !(64..=2048).contains(&h) || (w | h) & 1 != 0 {
            return Err(EINVAL);
        }
        let size = (w as u32, h as u32);
        let turn = self.switch.as_ref().ok_or(ENODEV)?.turn();
        if self.open.lock().as_ref().map(|o| (o.size, o.turn)) != Some((size, turn)) {
            self.start(size.0, size.1)?;
        }
        let mut open = self.open.lock();
        let Some(o) = open.as_mut() else { return Ok(last) };
        o.asked = Instant::now();
        let held = self.held.as_ref().filter(|h| h.size == size && h.from.0 == self.opened);
        let fresh = |n: u64| held.is_none_or(|h| h.from.1 != n);
        let black = || Arc::new([0, 0, 0, 255].repeat((w * h) as usize));
        let new = match &o.source {
            Source::Camera(c) => {
                if let (Some(_), None) = (c.error(), c.frame()) {
                    return Err(EIO);
                }
                // The last picture of the source before stays until this one
                // has its first, but not for good.
                c.frame().or_else(|| (o.began.elapsed() >= IDLE).then(|| (0, black()))).filter(|(n, _)| fresh(*n))
            }
            Source::Pattern(since) => {
                let n = (since.elapsed().as_millis() / PATTERN.as_millis()) as u64;
                fresh(n).then(|| (n, Arc::new(pattern(size.0, size.1, n))))
            }
            Source::Black => fresh(0).then(|| (0, black())),
        };
        drop(open);
        if let Some((n, pixels)) = new {
            // A program keeps it in a signed int; 0 means none.
            self.given = self.given % 0x7fff_ffff + 1;
            self.held = Some(Held { number: self.given, from: (self.opened, n), size, pixels });
        }
        Ok(self.held.as_ref().filter(|h| h.size == size).map_or(0, |h| h.number))
    }
}

fn size_ok(w: u64, h: u64) -> bool {
    (1..=2048).contains(&w) && (1..=2048).contains(&h)
}

impl HostVideo {
    fn source_named(&self, mem: &mut dyn GuestMemory, addr: u64, len: u64) -> Reply {
        if self.switch.is_none() {
            return Reply::Err(ENODEV);
        }
        if !(1..=256).contains(&len) {
            return Reply::Err(EINVAL);
        }
        let mut name = vec![0; len as usize];
        if let Err(fault) = mem.read(addr, &mut name) {
            return fault.into();
        }
        match std::str::from_utf8(&name).map_err(|e| e.to_string()).and_then(video_switch::set) {
            Ok(()) => Reply::Ok(video_switch::choices().1.map_or(0, |i| i as u64 + 1), 0),
            Err(e) => {
                eprintln!("host video: {e}");
                Reply::Err(EINVAL)
            }
        }
    }

    fn source_name(&self, mem: &mut dyn GuestMemory, n: u64, addr: u64, size: u64) -> Reply {
        if self.switch.is_none() {
            return Reply::Err(ENODEV);
        }
        let (all, on) = video_switch::choices();
        let i = if n == 0 { on.unwrap_or(0) as u64 } else { n - 1 };
        let Some(c) = usize::try_from(i).ok().and_then(|i| all.get(i)) else { return Reply::Err(EINVAL) };
        if size == 0 {
            return Reply::Err(EINVAL);
        }
        let mut name = c.backend.clone().into_bytes();
        name.truncate((size - 1).min(1023) as usize);
        name.push(0);
        match mem.write(addr, &name) {
            Ok(()) => Reply::Ok(i + 1, 0),
            Err(fault) => fault.into(),
        }
    }

    fn put(&mut self, mem: &mut dyn GuestMemory, args: &[u64; 8]) -> Reply {
        let (w, h, first, rows, addr) = (args[1], args[2], args[3], args[4], args[5]);
        if !size_ok(w, h) || first >= h || rows > h - first {
            return Reply::Err(EINVAL);
        }
        let mut bytes = vec![0; (rows * w * 4) as usize];
        if let Err(fault) = mem.read(addr, &mut bytes) {
            return fault.into();
        }
        let (pixels, size) = &mut self.next;
        if *size != (w, h) {
            *size = (w, h);
            pixels.clear();
            pixels.resize((w * h) as usize, 0xff00_0000);
        }
        let line = w as usize;
        for (k, row) in bytes.chunks_exact(line * 4).enumerate() {
            let y = (h - 1 - first) as usize - k;
            for (to, p) in pixels[y * line..][..line].iter_mut().zip(row.chunks_exact(4)) {
                *to = 0xff00_0000 | (p[2] as u32) << 16 | (p[1] as u32) << 8 | p[0] as u32;
            }
        }
        Reply::Ok(rows, 0)
    }

    fn show(&mut self, mem: &mut dyn GuestMemory, args: &[u64; 8]) -> Reply {
        let (w, h, addr, len) = (args[1], args[2], args[3], args[4]);
        if !Picture::POSSIBLE {
            return Reply::Err(ENODEV);
        }
        if w == 0 {
            *self.out.lock() = None;
            return Reply::Ok(0, 0);
        }
        if self.next.1 != (w, h) || !(1..=64).contains(&len) {
            return Reply::Err(EINVAL);
        }
        let mut name = vec![0; len as usize];
        if let Err(fault) = mem.read(addr, &mut name) {
            return fault.into();
        }
        let name: String = String::from_utf8_lossy(&name).chars().filter(|c| !c.is_control()).collect();
        let mut out = self.out.lock();
        if out.as_ref().is_none_or(|o| o.name != name) {
            let Some(picture) = Picture::new(&name) else { return Reply::Err(EIO) };
            let old = out.replace(Out { name, picture, shown: Instant::now() });
            if keep(&self.out, old, |o| o.shown.elapsed() >= IDLE).is_err() {
                return Reply::Err(EIO);
            }
        }
        let o = out.as_mut().expect("just made");
        o.shown = Instant::now();
        o.picture.publish(&self.next.0, w as usize, h as usize);
        Reply::Ok(0, 0)
    }
}

impl Service for HostVideo {
    fn call(&mut self, mem: &mut dyn GuestMemory, args: &[u64; 8]) -> Reply {
        match args[0] {
            VERSION => Reply::Ok(2, 0),
            SOURCE => match video_switch::choose(args[1].min(u32::MAX as u64) as usize) {
                Ok(n) => Reply::Ok(n as u64, 0),
                Err(_) => Reply::Err(if self.switch.is_some() { EINVAL } else { ENODEV }),
            },
            SOURCE_NAMED => self.source_named(mem, args[1], args[2]),
            SOURCE_NAME => self.source_name(mem, args[1], args[2], args[3]),
            PUT => self.put(mem, args),
            SHOW => self.show(mem, args),
            GRAB => match self.grab(args[1], args[2], args[3]) {
                Ok(n) => Reply::Ok(n, 0),
                Err(e) => Reply::Err(e),
            },
            ROWS => {
                let (number, first, rows, addr) = (args[1], args[2], args[3], args[4]);
                let Some(held) = self.held.as_ref().filter(|h| h.number == number) else { return Reply::Err(EAGAIN) };
                let (w, h) = held.size;
                if first >= h as u64 || rows > h as u64 - first {
                    return Reply::Err(EINVAL);
                }
                let line = w as usize * 4;
                match mem.write(addr, &held.pixels[first as usize * line..][..rows as usize * line]) {
                    Ok(()) => Reply::Ok(rows, 0),
                    Err(fault) => fault.into(),
                }
            }
            _ => Reply::Err(EINVAL),
        }
    }
}

/// Colour bars, lines one pixel wide to see the sharpness by, and a bar that
/// crosses the picture in four seconds.
fn pattern(w: u32, h: u32, n: u64) -> Vec<u8> {
    let bar = (n * w as u64 / 120 % w as u64) as u32;
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let c = 7 - x * 8 / w;
            out.extend_from_slice(&if x.abs_diff(bar) < 4 {
                [255, 255, 255, 255]
            } else if y >= h * 3 / 4 {
                let on = if x < w / 2 { x & 1 } else { y & 1 };
                [on as u8 * 255, on as u8 * 255, on as u8 * 255, 255]
            } else {
                [(c >> 1 & 1) as u8 * 191, (c >> 2 & 1) as u8 * 191, (c & 1) as u8 * 191, 255]
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use iris_hostcall::Fault;

    /// Memory from address 0, all there.
    struct Flat(Vec<u8>);
    impl GuestMemory for Flat {
        fn read(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), Fault> {
            buf.copy_from_slice(&self.0[addr as usize..][..buf.len()]);
            Ok(())
        }
        fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), Fault> {
            self.0[addr as usize..][..data.len()].copy_from_slice(data);
            Ok(())
        }
    }

    fn service(backend: &str) -> HostVideo {
        HostVideo::new(Some(CameraDevice { backend: backend.into(), ..Default::default() }))
    }

    fn call(v: &mut HostVideo, mem: &mut Flat, args: &[u64]) -> Reply {
        let mut a = [0; 8];
        a[..args.len()].copy_from_slice(args);
        v.call(mem, &a)
    }

    #[test]
    fn a_frame_is_held_until_the_next_grab() {
        let mut v = service("test_pattern");
        let mut mem = Flat(vec![0; 128 * 64 * 4 + 8]);
        let Reply::Ok(n, _) = call(&mut v, &mut mem, &[GRAB, 128, 64, 0]) else { panic!() };
        assert!(n > 0);
        assert_eq!(call(&mut v, &mut mem, &[ROWS, n, 0, 32, 8]), Reply::Ok(32, 0));
        std::thread::sleep(PATTERN * 2);
        assert_eq!(call(&mut v, &mut mem, &[ROWS, n, 32, 32, 8 + 128 * 32 * 4]), Reply::Ok(32, 0));
        assert_eq!(mem.0[8..], pattern(128, 64, v.held.as_ref().unwrap().from.1)[..]);
        assert_eq!(mem.0[..8], [0; 8]);
        // A newer one comes by a new grab only, and the old one is gone then.
        let Reply::Ok(next, _) = call(&mut v, &mut mem, &[GRAB, 128, 64, n]) else { panic!() };
        assert!(next > n);
        assert_eq!(call(&mut v, &mut mem, &[ROWS, n, 0, 1, 0]), Reply::Err(EAGAIN));
    }

    #[test]
    fn nothing_new_gives_the_same_number() {
        let mut v = service("black");
        let mut mem = Flat(vec![1; 64 * 64 * 4]);
        assert_eq!(call(&mut v, &mut mem, &[GRAB, 64, 64, 0]), Reply::Ok(1, 0));
        assert_eq!(call(&mut v, &mut mem, &[GRAB, 64, 64, 1]), Reply::Ok(1, 0));
        assert_eq!(call(&mut v, &mut mem, &[ROWS, 1, 0, 64, 0]), Reply::Ok(64, 0));
        assert!(mem.0.chunks_exact(4).all(|p| p == [0, 0, 0, 255]));
        assert_eq!(call(&mut v, &mut mem, &[GRAB, 128, 64, 1]), Reply::Ok(2, 0));
    }

    #[test]
    fn wrong_calls_are_refused() {
        let mut mem = Flat(vec![0; 16]);
        let mut none = HostVideo::new(None);
        assert_eq!(call(&mut none, &mut mem, &[VERSION]), Reply::Ok(2, 0));
        assert_eq!(call(&mut none, &mut mem, &[GRAB, 64, 64, 0]), Reply::Err(ENODEV));
        let mut v = service("black");
        for (w, h) in [(0, 64), (65, 64), (64, 4096), (u64::MAX, 64)] {
            assert_eq!(call(&mut v, &mut mem, &[GRAB, w, h, 0]), Reply::Err(EINVAL));
        }
        call(&mut v, &mut mem, &[GRAB, 64, 64, 0]);
        for (first, rows) in [(0, 65), (64, 1), (63, 2), (1, u64::MAX)] {
            assert_eq!(call(&mut v, &mut mem, &[ROWS, 1, first, rows, 0]), Reply::Err(EINVAL));
        }
        assert_eq!(call(&mut v, &mut mem, &[9]), Reply::Err(EINVAL));
    }

    /// Another source takes over in the middle of a program's grabs.
    #[test]
    fn the_frames_follow_the_switch() {
        let mut v = service("black");
        let mut mem = Flat(vec![0; 64 * 64 * 4]);
        let Reply::Ok(n, _) = call(&mut v, &mut mem, &[GRAB, 64, 64, 0]) else { panic!() };
        assert_eq!(call(&mut v, &mut mem, &[ROWS, n, 0, 1, 0]), Reply::Ok(1, 0));
        assert_eq!(mem.0[..4], [0, 0, 0, 255]);
        v.switch.as_ref().unwrap().set("test_pattern");
        let Reply::Ok(m, _) = call(&mut v, &mut mem, &[GRAB, 64, 64, n]) else { panic!() };
        assert_ne!(m, n);
        assert_eq!(call(&mut v, &mut mem, &[ROWS, m, 0, 1, 0]), Reply::Ok(1, 0));
        assert_ne!(mem.0[8 * 4..][..4], [0, 0, 0, 255]);
        assert_eq!(call(&mut HostVideo::new(None), &mut mem, &[SOURCE_NAMED, 0, 4]), Reply::Err(ENODEV));
        assert_eq!(call(&mut v, &mut mem, &[SOURCE_NAME, 10_000, 0, 8]), Reply::Err(EINVAL));
    }

    /// Rows come bottom first and go out top first, opaque.
    #[test]
    fn a_picture_out_is_turned_over() {
        let mut v = service("black");
        let mut mem = Flat((0..32u8).collect());
        assert_eq!(call(&mut v, &mut mem, &[PUT, 2, 4, 0, 1, 0]), Reply::Ok(1, 0));
        assert_eq!(call(&mut v, &mut mem, &[PUT, 2, 4, 1, 3, 8]), Reply::Ok(3, 0));
        let px = |n: u32| 0xff00_0000 | (n + 2) << 16 | (n + 1) << 8 | n;
        assert_eq!(v.next.0, [24, 28, 16, 20, 8, 12, 0, 4].map(px));
        for bad in [[PUT, 2, 4, 1, 4, 0], [PUT, 0, 4, 0, 1, 0], [PUT, 2, 4096, 0, 1, 0], [PUT, 2, 4, u64::MAX, 2, 0]] {
            assert_eq!(call(&mut v, &mut mem, &bad), Reply::Err(EINVAL));
        }
        // A picture of another size than was put together is refused, or all are.
        assert!(matches!(call(&mut v, &mut mem, &[SHOW, 4, 4, 0, 4]), Reply::Err(_)));
        let closed = if Picture::POSSIBLE { Reply::Ok(0, 0) } else { Reply::Err(ENODEV) };
        assert_eq!(call(&mut v, &mut mem, &[SHOW, 0]), closed);
    }

    #[test]
    fn the_source_closes_when_nobody_asks() {
        let mut v = service("test_pattern");
        let mut mem = Flat(Vec::new());
        call(&mut v, &mut mem, &[GRAB, 64, 64, 0]);
        assert!(v.open.lock().is_some());
        let end = Instant::now() + IDLE * 3;
        while v.open.lock().is_some() && Instant::now() < end {
            std::thread::sleep(IDLE / 10);
        }
        assert!(v.open.lock().is_none());
        // And opens again.
        assert!(matches!(call(&mut v, &mut mem, &[GRAB, 64, 64, 1]), Reply::Ok(n, _) if n > 1));
    }

    /// Takes frames from the host's camera 0:
    /// `cargo test --lib --features syphon,hostcall live_host_video -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn live_host_video_delivers_frames() {
        let mut v = service("webcam:0");
        let mut mem = Flat(vec![0; 1024 * 576 * 4]);
        let (mut last, mut frames) = (0, 0);
        let end = Instant::now() + Duration::from_secs(6);
        while Instant::now() < end {
            match call(&mut v, &mut mem, &[GRAB, 1024, 576, last]) {
                Reply::Ok(n, _) if n != last => {
                    last = n;
                    frames += 1;
                    assert_eq!(call(&mut v, &mut mem, &[ROWS, n, 0, 576, 0]), Reply::Ok(576, 0));
                }
                Reply::Ok(..) => std::thread::sleep(Duration::from_millis(2)),
                other => panic!("{other:?}"),
            }
        }
        eprintln!("{frames} frames in 6 s, middle pixel {:?}", &mem.0[(288 * 1024 + 512) * 4..][..4]);
        assert!(frames > 0);
    }
}
