//! Host call 3001 (`iris_hostcall::VIDEO`): the picture at the machine's video
//! input, in whole frames of the size a program asks for, straight into its
//! memory, and a program's own picture out to the host's applications. A video
//! board gives fields of broadcast size; this is for programs in the guest
//! that want the host's detail. No SGI hardware did it.
//!
//! The source is the machine's first `camera` entry. The first [`GRAB`] opens
//! it, and it closes when none has come for a while, as a board's does with its
//! capture. The board may use the same source meanwhile on macOS; Linux and
//! Windows usually refuse a second open of a camera the board already has, and
//! then grabs fail with EIO until the board lets it go. One open camera gives
//! every size that is asked for. Its mode goes by the size, so a larger one
//! opens it again, but not before it has run for two seconds.
//!
//! | operation | arguments | result |
//! |---|---|---|
//! | [`VERSION`] | | 2 |
//! | [`GRAB`] | width, height | the newest frame's number: the same again if there is no newer, 0 before the first |
//! | [`ROWS`] | the frame's number, first row, rows, address | the rows copied: R, G, B, A bytes, the top row first |
//! | [`PUT`] | width, height, first row, rows, address | the rows taken into the next picture out: R, G, B, A bytes, the bottom row first, as OpenGL reads them; ENODEV without Syphon |
//! | [`SHOW`] | width, height, address and length of a name | 0: that picture is published as the Syphon server of that name. With width 0 the server goes, or every one if there is no name; ENODEV without Syphon |
//!
//! The picture out needs no window on the guest's screen, so nothing covers
//! it, and it keeps all its colours where the screen has fewer. It is put
//! together from all the rows that come: one program at a time.
//!
//! [`GRAB`] holds its frame for the [`ROWS`] that follow, so a picture is
//! never made of two. Every size holds its own: programs that take different
//! sizes do not disturb each other. Errors: ENODEV, no camera entry; EIO, it
//! does not open; EAGAIN, another grab has replaced the frame; EINVAL.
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

use std::sync::{Arc, Weak};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

use iris_hostcall::{GuestMemory, Reply, Service};
use parking_lot::Mutex;

use crate::config::{CameraDevice, MachineConfig, VinoSource};
use crate::dev::camera::{CameraSource, SIZES};
use crate::syphon_out::Picture;
use crate::video_switch::{self, CLOSING, Switch};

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

/// The source closes when nothing was asked for so long. It is also the least
/// time between two openings of a camera for a larger size.
const IDLE: Duration = Duration::from_millis(if cfg!(test) { 500 } else { 2000 });
/// A picture out stays so long after its last [`SHOW`]. The applications that
/// show it keep the last picture while a guest stands still for a moment.
const STAYS: Duration = Duration::from_millis(if cfg!(test) { 1000 } else { 10_000 });
/// So many pictures out at once. One more takes the place of the one shown
/// longest ago.
const SERVERS: usize = 4;
/// Test pictures come this often.
const PATTERN: Duration = Duration::from_millis(33);

enum Source {
    Camera(CameraSource),
    Pattern(Instant),
    Black,
    Failed,
}

struct Open {
    source: Source,
    /// For a host's camera, the size its mode was chosen for.
    mode: Option<(u32, u32)>,
    /// Where the switch was.
    turn: u64,
    began: Instant,
    asked: Instant,
}

/// A size a program takes, and the frame of it that it has.
struct Grabbed {
    size: (u32, u32),
    asked: Instant,
    /// 0 before the first.
    number: u64,
    /// Which source gave it, by `HostVideo::opened`, and that source's number.
    from: (u64, u64),
    pixels: Arc<Vec<u8>>,
}

/// The server of a picture out.
struct Out {
    name: Vec<u8>,
    picture: Picture,
    shown: Instant,
}

/// What is open. The guest's processor opens and uses it, a thread of its own
/// closes it when that stops.
#[derive(Default)]
struct Slots {
    source: Mutex<Option<Open>>,
    /// The thread of the camera that was let go last, and when.
    closing: Mutex<Option<(JoinHandle<()>, Instant)>>,
    out: Mutex<Vec<Out>>,
}

impl Slots {
    /// Let a source go. That does not wait: a camera's thread closes it, which
    /// takes a frame's time, or for ever if the camera hangs.
    fn close(&self, open: Open) {
        if let Source::Camera(c) = open.source {
            *self.closing.lock() = c.let_go().map(|thread| (thread, Instant::now()));
        }
    }

    /// Whether the camera before still closes. The next may be the same one,
    /// which not every system opens twice.
    fn closing(&self) -> bool {
        let mut c = self.closing.lock();
        c.take_if(|(thread, since)| thread.is_finished() || since.elapsed() >= CLOSING);
        c.is_some()
    }

    /// Close what is no longer used. Whether anything is left.
    fn tidy(&self) -> bool {
        let idle = self.source.lock().take_if(|o| o.asked.elapsed() >= IDLE);
        if let Some(o) = idle {
            self.close(o);
        }
        // Dropped once the lock is free: that ends the servers.
        let gone: Vec<Out> = self.out.lock().extract_if(.., |o| o.shown.elapsed() >= STAYS).collect();
        drop(gone);
        self.source.lock().is_some() || !self.out.lock().is_empty()
    }
}

/// The thread that tidies, for as long as the service lives. It sleeps while
/// nothing is open.
fn closer(slots: Weak<Slots>) -> std::io::Result<Thread> {
    let thread = std::thread::Builder::new().name("iris-host-video".into()).spawn(move || {
        while let Some(s) = slots.upgrade() {
            let open = s.tidy();
            drop(s);
            if open { std::thread::park_timeout(IDLE / 4) } else { std::thread::park() }
        }
    })?;
    Ok(thread.thread().clone())
}

type OpenCamera = dyn Fn(&VinoSource, u32, (u32, u32)) -> Result<CameraSource, String> + Send;

struct HostVideo {
    switch: Option<Arc<Switch>>,
    camera: Box<OpenCamera>,
    slots: Arc<Slots>,
    closer: Option<Thread>,
    /// The sizes that are taken, the one asked for last at the end.
    grabs: Vec<Grabbed>,
    /// Sources opened and frames given so far.
    opened: u64,
    given: u64,
    /// The picture out being put together, the top row first, and its size.
    next: (Vec<u32>, (u64, u64)),
    /// Rows on their way into it, as the guest has them.
    rows: Vec<u8>,
}

/// Answer the call with the first `camera` of `cfg` from now on.
pub fn register(cfg: &MachineConfig) {
    iris_hostcall::register(iris_hostcall::VIDEO, Box::new(HostVideo::new(cfg.any_camera().cloned())));
}

impl Drop for HostVideo {
    fn drop(&mut self) {
        if let Some(o) = self.slots.source.lock().take() {
            self.slots.close(o);
        }
        // The closer ends when it finds them gone.
        drop(std::mem::take(&mut self.slots));
        if let Some(t) = &self.closer {
            t.unpark();
        }
    }
}

/// The buffer in `p`, or a new one if somebody else reads that.
fn own(p: &mut Arc<Vec<u8>>) -> &mut Vec<u8> {
    if Arc::get_mut(p).is_none() {
        *p = Arc::default();
    }
    Arc::get_mut(p).expect("nobody else holds it")
}

impl HostVideo {
    fn new(camera: Option<CameraDevice>) -> Self {
        Self {
            switch: camera.map(Switch::new), camera: Box::new(CameraSource::progressive), slots: Arc::default(), closer: None,
            grabs: Vec::new(), opened: 0, given: 0, next: Default::default(), rows: Vec::new(),
        }
    }

    /// Have the closer look after what was just opened.
    fn watch(&mut self) -> Result<(), u64> {
        match &self.closer {
            Some(t) => t.unpark(),
            None => self.closer = Some(closer(Arc::downgrade(&self.slots)).map_err(|_| EIO)?),
        }
        Ok(())
    }

    /// Have the source open that the switch is at, in a mode that is good
    /// enough for every size that is taken. Nothing is open for a moment while
    /// a camera closes.
    fn tune(&mut self) -> Result<(), u64> {
        let switch = self.switch.as_ref().ok_or(ENODEV)?;
        let size = self.grabs.iter().fold((0, 0), |m, g| (m.0.max(g.size.0), m.1.max(g.size.1)));
        let mut slot = self.slots.source.lock();
        if let Some(o) = &*slot {
            let small = o.mode.is_some_and(|m| size.0 > m.0 || size.1 > m.1);
            if o.turn == switch.turn() && !(small && o.began.elapsed() >= IDLE) {
                return Ok(());
            }
        }
        if let Some(o) = slot.take() {
            self.slots.close(o);
        }
        if self.slots.closing() {
            return Ok(());
        }
        let (turn, camera) = switch.now();
        let (source, index) = camera.end().map_err(|_| EINVAL)?;
        let mode = matches!(source, VinoSource::Camera | VinoSource::NamedCamera(_)).then_some(size);
        let now = Instant::now();
        let source = match source {
            VinoSource::TestPattern => Source::Pattern(now),
            VinoSource::Black | VinoSource::Off => Source::Black,
            other => (self.camera)(&other, index, size).map_or_else(|e| {
                eprintln!("host video: {e}");
                Source::Failed
            }, Source::Camera),
        };
        *slot = Some(Open { source, mode, turn, began: now, asked: now });
        self.opened += 1;
        drop(slot);
        self.watch()
    }

    fn grab(&mut self, w: u64, h: u64) -> Result<u64, u64> {
        if !(64..=2048).contains(&w) || !(64..=2048).contains(&h) || (w | h) & 1 != 0 {
            return Err(EINVAL);
        }
        let (size, now) = ((w as u32, h as u32), Instant::now());
        let mut g = match self.grabs.iter().position(|g| g.size == size) {
            Some(i) => self.grabs.remove(i),
            None => Grabbed { size, asked: now, number: 0, from: (0, 0), pixels: Arc::default() },
        };
        g.asked = now;
        self.grabs.retain(|g| now - g.asked < IDLE);
        if self.grabs.len() == SIZES {
            self.grabs.remove(0);
        }
        self.grabs.push(g);
        self.tune()?;

        let g = self.grabs.last_mut().expect("just put there");
        let mut slot = self.slots.source.lock();
        let Some(o) = slot.as_mut() else { return Ok(g.number) };
        let had = (g.number != 0).then_some(g.from);
        let fresh = |n: u64| had != Some((self.opened, n));
        let black = |g: &mut Grabbed| {
            let p = own(&mut g.pixels);
            p.resize((w * h * 4) as usize, 0);
            p.as_chunks_mut().0.fill([0, 0, 0, 255]);
            0
        };
        let new = match &o.source {
            Source::Camera(c) => match c.frame(size) {
                Ok((n, pixels)) => fresh(n).then(|| {
                    g.pixels = pixels;
                    n
                }),
                Err(_) if c.error().is_some() => return Err(EIO),
                // The last picture of the source before stays until this one
                // has its first, but not for good.
                Err(waited) => (waited >= IDLE && fresh(0)).then(|| black(g)),
            },
            Source::Pattern(since) => {
                let n = (since.elapsed().as_millis() / PATTERN.as_millis()) as u64;
                fresh(n).then(|| {
                    pattern(own(&mut g.pixels), size.0, size.1, n);
                    n
                })
            }
            Source::Black => fresh(0).then(|| black(g)),
            Source::Failed => return Err(EIO),
        };
        // Only a source that works is kept open by asking: one that failed
        // closes after `IDLE`, and the next grab tries again.
        o.asked = now;
        if let Some(n) = new {
            // A program keeps it in a signed int; 0 means none.
            self.given = self.given % 0x7fff_ffff + 1;
            (g.number, g.from) = (self.given, (self.opened, n));
        }
        Ok(g.number)
    }

    fn copy_rows(&self, mem: &mut dyn GuestMemory, args: &[u64; 8]) -> Reply {
        let (number, first, rows, addr) = (args[1], args[2], args[3], args[4]);
        let Some(g) = self.grabs.iter().find(|g| g.number == number && number != 0) else { return Reply::Err(EAGAIN) };
        let (w, h) = g.size;
        if first >= h as u64 || rows > h as u64 - first {
            return Reply::Err(EINVAL);
        }
        let line = w as usize * 4;
        match mem.write(addr, &g.pixels[first as usize * line..][..rows as usize * line]) {
            Ok(()) => Reply::Ok(rows, 0),
            Err(fault) => fault.into(),
        }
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
        // Without Syphon no picture goes out, so the rows are not read.
        if !Picture::POSSIBLE && !cfg!(test) {
            return Reply::Err(ENODEV);
        }
        let (w, h, first, rows, addr) = (args[1], args[2], args[3], args[4], args[5]);
        if !size_ok(w, h) || first >= h || rows > h - first {
            return Reply::Err(EINVAL);
        }
        self.rows.resize((rows * w * 4) as usize, 0);
        if let Err(fault) = mem.read(addr, &mut self.rows) {
            return fault.into();
        }
        let (pixels, size) = &mut self.next;
        if *size != (w, h) {
            *size = (w, h);
            pixels.clear();
            pixels.resize((w * h) as usize, 0xff00_0000);
        }
        let line = w as usize;
        for (k, row) in self.rows.chunks_exact(line * 4).enumerate() {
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
        if len > 64 || (w != 0 && (len == 0 || self.next.1 != (w, h))) {
            return Reply::Err(EINVAL);
        }
        let mut name = [0; 64];
        let name = &mut name[..len as usize];
        if let Err(fault) = mem.read(addr, name) {
            return fault.into();
        }
        if w == 0 {
            self.slots.out.lock().retain(|o| !name.is_empty() && o.name != name);
            return Reply::Ok(0, 0);
        }
        let mut out = self.slots.out.lock();
        let at = out.iter().position(|o| o.name == name);
        let new = at.is_none();
        let at = match at {
            Some(i) => i,
            None => {
                let text: String = String::from_utf8_lossy(name).chars().filter(|c| !c.is_control()).collect();
                let Some(picture) = Picture::new(&text) else { return Reply::Err(EIO) };
                if out.len() == SERVERS {
                    let oldest = (0..SERVERS).min_by_key(|&i| out[i].shown).unwrap_or(0);
                    out.swap_remove(oldest);
                }
                out.push(Out { name: name.to_vec(), picture, shown: Instant::now() });
                out.len() - 1
            }
        };
        out[at].shown = Instant::now();
        out[at].picture.publish(&self.next.0, w as usize, h as usize);
        drop(out);
        let watched = if new { self.watch() } else { Ok(()) };
        watched.map_or_else(Reply::Err, |()| Reply::Ok(0, 0))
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
            GRAB => match self.grab(args[1], args[2]) {
                Ok(n) => Reply::Ok(n, 0),
                Err(e) => Reply::Err(e),
            },
            ROWS => self.copy_rows(mem, args),
            _ => Reply::Err(EINVAL),
        }
    }
}

/// Colour bars, lines one pixel wide to see the sharpness by, and a bar that
/// crosses the picture in four seconds.
fn pattern(out: &mut Vec<u8>, w: u32, h: u32, n: u64) {
    let bar = (n * w as u64 / 120 % w as u64) as u32;
    out.clear();
    out.reserve((w * h * 4) as usize);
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use iris_hostcall::Fault;
    use std::sync::atomic::{AtomicUsize, Ordering};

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
        let mut want = Vec::new();
        pattern(&mut want, 128, 64, v.grabs[0].from.1);
        assert!(mem.0[8..] == want[..]);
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

    fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
        let end = Instant::now() + Duration::from_secs(20);
        while !done() {
            assert!(Instant::now() < end, "{what}");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn the_source_closes_when_nobody_asks() {
        let mut v = service("test_pattern");
        let mut mem = Flat(Vec::new());
        for n in 1..=2 {
            // It opens again too, and the same thread closes it.
            assert!(matches!(call(&mut v, &mut mem, &[GRAB, 64, 64]), Reply::Ok(m, _) if m >= n));
            let (slots, closer) = (v.slots.clone(), v.closer.as_ref().unwrap().id());
            wait_for("closed", || slots.source.lock().is_none());
            assert_eq!((v.opened, v.closer.as_ref().unwrap().id()), (n, closer));
        }
        // What waits for it ends with the service.
        let slots = Arc::downgrade(&v.slots);
        drop(v);
        wait_for("gone", || slots.strong_count() == 0);
    }

    /// What became of a camera's openings.
    #[derive(Default)]
    struct Seen {
        sizes: Mutex<Vec<(u32, u32)>>,
        open: AtomicUsize,
        most: AtomicUsize,
    }

    /// A service whose camera gives a small grey picture every few
    /// milliseconds and takes a while to close, or never does.
    fn with_camera(hangs: bool) -> (HostVideo, Arc<Seen>) {
        let (mut v, seen) = (service("webcam:0"), Arc::new(Seen::default()));
        let s = seen.clone();
        v.camera = Box::new(move |_, _, size| {
            s.sizes.lock().push(size);
            let s = s.clone();
            CameraSource::whole_frames(size, move |shared, _, _, running| {
                s.most.fetch_max(s.open.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                while running.load(Ordering::Relaxed) {
                    crate::dev::camera::publish_argb(&shared, &[0xff80_8080; 32 * 18], 32, 18, 0, 0);
                    std::thread::sleep(Duration::from_millis(3));
                }
                while hangs && Arc::strong_count(&s) > 1 {
                    std::thread::sleep(Duration::from_millis(3));
                }
                std::thread::sleep(Duration::from_millis(20));
                s.open.fetch_sub(1, Ordering::SeqCst);
            })
        });
        (v, seen)
    }

    /// Two programs grab by turns, each in its size: one camera serves both.
    #[test]
    fn sizes_by_turns_share_one_camera() {
        let (mut v, seen) = with_camera(false);
        let mut mem = Flat(vec![0; 128 * 72 * 4]);
        let sizes = [(64, 64), (128, 72)];
        let (mut last, mut frames, mut calls) = ([0; 2], [0; 2], 0);
        let began = Instant::now();
        while began.elapsed() < IDLE * 3 {
            for (i, &(w, h)) in sizes.iter().enumerate() {
                let Reply::Ok(n, _) = call(&mut v, &mut mem, &[GRAB, w, h]) else { panic!() };
                calls += 1;
                if n != last[i] {
                    (last[i], frames[i]) = (n, frames[i] + 1);
                    assert_eq!(call(&mut v, &mut mem, &[ROWS, n, h / 2, 1, 0]), Reply::Ok(1, 0));
                    assert_eq!(mem.0[w as usize / 2 * 4..][..4], [128, 128, 128, 255]);
                    // The other one's frame is still there.
                    if last[1 - i] != 0 {
                        assert_eq!(call(&mut v, &mut mem, &[ROWS, last[1 - i], 0, 1, 0]), Reply::Ok(1, 0));
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let opened = seen.sizes.lock().clone();
        assert!(frames.iter().all(|f| *f > 10), "{frames:?} frames in {calls} calls, opened for {opened:?}");
        // Opened for the first size and once more for the larger one; more
        // often only if this thread was held up for so long that it closed.
        assert_eq!((opened[0], opened[1]), ((64, 64), (128, 72)));
        assert!(opened.len() as u128 <= 2 + began.elapsed().as_millis() / IDLE.as_millis(), "{calls} calls, opened for {opened:?}");
        assert_eq!(seen.most.load(Ordering::SeqCst), 1, "two open at once");
        drop(v);
        wait_for("closed", || seen.open.load(Ordering::SeqCst) == 0);
    }

    /// A program that turns the source all the time does not pile up cameras.
    #[test]
    fn a_source_opens_when_the_one_before_is_closed() {
        let (mut v, seen) = with_camera(false);
        let mut mem = Flat(vec![0; 64 * 4]);
        let Reply::Ok(first, _) = call(&mut v, &mut mem, &[GRAB, 64, 64]) else { panic!() };
        assert_eq!(first, 0);
        let mut last = 0;
        wait_for("a frame", || matches!(call(&mut v, &mut mem, &[GRAB, 64, 64]), Reply::Ok(n, _) if { last = n; n != 0 }));
        for _ in 0..200 {
            v.switch.as_ref().unwrap().set("webcam:1");
            // The picture stays meanwhile.
            assert!(matches!(call(&mut v, &mut mem, &[GRAB, 64, 64]), Reply::Ok(n, _) if n >= last));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(seen.most.load(Ordering::SeqCst), 1, "two open at once");
        // One that does not close holds the next up for a while only.
        let (mut v, seen) = with_camera(true);
        wait_for("a frame", || !matches!(call(&mut v, &mut mem, &[GRAB, 64, 64]), Reply::Ok(0, _)));
        v.switch.as_ref().unwrap().set("webcam:1");
        wait_for("the next", || {
            assert!(matches!(call(&mut v, &mut mem, &[GRAB, 64, 64]), Reply::Ok(n, _) if n != 0));
            seen.sizes.lock().len() == 2
        });
        v.switch.as_ref().unwrap().set("black");
        wait_for("black", || {
            let Reply::Ok(n, _) = call(&mut v, &mut mem, &[GRAB, 64, 64]) else { panic!() };
            assert_eq!(call(&mut v, &mut mem, &[ROWS, n, 32, 1, 0]), Reply::Ok(1, 0));
            mem.0[32 * 4..][..4] == [0, 0, 0, 255]
        });
    }

    /// Every name has its server, which stays while it is shown. These are
    /// real ones: other applications see them for a moment.
    #[test]
    fn names_by_turns_keep_their_servers() {
        if !Picture::POSSIBLE {
            return;
        }
        let mut v = service("black");
        let mut mem = Flat(b"iris test 1iris test 2".to_vec());
        mem.0.resize(2 * 2 * 4 + 32, 0);
        assert_eq!(call(&mut v, &mut mem, &[PUT, 2, 2, 0, 2, 32]), Reply::Ok(2, 0));
        for _ in 0..50 {
            for at in [0, 11] {
                assert_eq!(call(&mut v, &mut mem, &[SHOW, 2, 2, at, 11]), Reply::Ok(0, 0));
            }
        }
        let names = |v: &HostVideo| v.slots.out.lock().iter().map(|o| o.name.clone()).collect::<Vec<_>>();
        assert_eq!(names(&v), [b"iris test 1", b"iris test 2"]);
        assert_eq!(call(&mut v, &mut mem, &[SHOW, 0, 0, 0, 11]), Reply::Ok(0, 0));
        assert_eq!(names(&v), [b"iris test 2"]);
        // The other goes by itself when nothing is shown any more.
        wait_for("gone", || names(&v).is_empty());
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
            match call(&mut v, &mut mem, &[GRAB, 1024, 576]) {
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
