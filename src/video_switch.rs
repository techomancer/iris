//! The picture at the video input, changed while the machine runs.
//!
//! A `camera` entry says what a machine starts with. Its video board and host
//! call 3001 each hold a [`Switch`] made from it, and [`set`] turns them all:
//! the guest keeps capturing and sees the picture change. Nothing is written
//! to the configuration.
//!
//! Choosing the source that is on already opens it anew, which is what helps
//! when a camera or its application hangs.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::config::{CameraDevice, VinoSource};
use crate::dev::camera::{self, CameraSource};
use crate::video_source::{BlackSource, Field, TestPatternSource, VideoSource, VideoStandard};

/// The switches of the machine there is, the newest last.
static LIVE: Mutex<Vec<Weak<Switch>>> = Mutex::new(Vec::new());

/// One user of the video input.
pub struct Switch {
    camera: Mutex<CameraDevice>,
    turn: AtomicU64,
}

impl Switch {
    /// Set as `camera` says; [`set`] turns it from now on.
    pub fn new(camera: CameraDevice) -> Arc<Self> {
        let s = Arc::new(Self { camera: Mutex::new(camera), turn: AtomicU64::new(0) });
        let mut live = LIVE.lock();
        live.retain(|w| w.strong_count() > 0);
        live.push(Arc::downgrade(&s));
        s
    }

    /// Where it is, and a number that is another after each turn.
    pub fn now(&self) -> (u64, CameraDevice) {
        let camera = self.camera.lock();
        (self.turn(), camera.clone())
    }

    pub fn turn(&self) -> u64 {
        self.turn.load(Ordering::Acquire)
    }

    pub(crate) fn set(&self, backend: &str) {
        let mut camera = self.camera.lock();
        camera.backend = backend.into();
        self.turn.fetch_add(1, Ordering::AcqRel);
    }
}

fn live() -> Vec<Arc<Switch>> {
    LIVE.lock().iter().filter_map(Weak::upgrade).collect()
}

/// The `backend` of the picture now. None: the machine has no video input.
pub fn current() -> Option<String> {
    live().last().map(|s| s.now().1.backend)
}

/// Turn the running machine's video input to `backend`, as in a `camera` entry.
pub fn set(backend: &str) -> Result<(), String> {
    check(backend)?;
    let live = live();
    if live.is_empty() {
        return Err("the machine has no video input: it needs a camera entry".into());
    }
    live.iter().for_each(|s| s.set(backend));
    Ok(())
}

fn check(backend: &str) -> Result<(), String> {
    let (source, _) = CameraDevice { backend: backend.into(), ..Default::default() }.end()?;
    match source {
        VinoSource::Syphon(_) if !camera::SYPHON => Err("this IRIS has no Syphon".into()),
        VinoSource::NamedCamera(name) => camera::camera_number(&name).map(|_| ()),
        _ => Ok(()),
    }
}

/// Something the input can be turned to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    pub backend: String,
    pub kind: Kind,
    /// The host's name for it, or `backend`.
    pub name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind { Camera, Syphon, TestPattern, Black }

/// What there is to choose now, and which of them is on.
pub fn choices() -> (Vec<Choice>, Option<usize>) {
    list(current().as_deref(), &camera::camera_names(), &camera::syphon_servers())
}

fn list(on: Option<&str>, cameras: &[String], servers: &[String]) -> (Vec<Choice>, Option<usize>) {
    let choice = |kind, backend: String, name: &str| Choice { backend, kind, name: name.into() };
    let mut all: Vec<Choice> = cameras.iter().map(|n| choice(Kind::Camera, format!("webcam:{n}"), n)).collect();
    // Not our own output: the picture would go round.
    let others = servers.iter().filter(|s| !s.to_lowercase().starts_with("iris/"));
    all.extend(others.map(|n| choice(Kind::Syphon, format!("syphon:{n}"), n)));
    all.push(choice(Kind::TestPattern, "test_pattern".into(), "test_pattern"));
    all.push(choice(Kind::Black, "black".into(), "black"));
    let Some(on) = on else { return (all, None) };
    // A camera by its number is the one of that name.
    let numbered = on.strip_prefix("webcam:").and_then(|n| n.parse::<usize>().ok()).filter(|n| *n < cameras.len());
    // `syphon:App` is any server of it.
    let any = format!("{}/", on.trim_end_matches('/')).to_lowercase();
    let at = numbered.or_else(|| all.iter().position(|c| c.backend.eq_ignore_ascii_case(on)))
        .or_else(|| on.starts_with("syphon:").then(|| all.iter().position(|c| c.backend.to_lowercase().starts_with(&any))).flatten());
    let at = at.unwrap_or_else(|| {
        let kind = if on.starts_with("syphon:") { Kind::Syphon } else { Kind::Camera };
        all.insert(0, choice(kind, on.into(), on));
        0
    });
    (all, Some(at))
}

/// Turn to choice `n` from 1, or with 0 to the one after what is on. Returns
/// its number.
pub fn choose(n: usize) -> Result<usize, String> {
    let (all, on) = choices();
    let i = match n {
        0 => on.map_or(0, |i| (i + 1) % all.len()),
        n => n - 1,
    };
    let c = all.get(i).ok_or_else(|| format!("no source {n}; there are {}", all.len()))?;
    set(&c.backend)?;
    Ok(i + 1)
}

/// The monitor's `video-source`.
pub fn command(args: &[&str], w: &mut dyn std::io::Write) -> Result<(), String> {
    match args {
        [] => {}
        ["next"] => { choose(0)?; }
        [n] if n.parse::<usize>().is_ok_and(|n| n > 0) => { choose(n.parse().expect("just parsed"))?; }
        words => set(&words.join(" "))?,
    }
    let (all, on) = choices();
    if on.is_none() {
        return Err("the machine has no video input: it needs a camera entry".into());
    }
    for (i, c) in all.iter().enumerate() {
        let _ = writeln!(w, "{} {} {}", if on == Some(i) { '*' } else { ' ' }, i + 1, c.backend);
    }
    Ok(())
}

/// A camera that is let go may take so long to close before the next one is
/// opened all the same: one that hangs never does.
pub const CLOSING: Duration = Duration::from_secs(2);

/// Fields of whatever a [`Switch`] is turned to.
pub struct Switched {
    switch: Arc<Switch>,
    standard: VideoStandard,
    open: Box<dyn Fn(&CameraDevice) -> Opened + Send + Sync>,
    black: Arc<dyn VideoSource>,
    now: Mutex<Now>,
}

/// A source, and whether it takes a while to close.
type Opened = (Arc<dyn VideoSource>, bool);

struct Now {
    turn: u64,
    source: Opened,
    /// The thread that closes the source before, and since when.
    closing: Option<(JoinHandle<()>, Instant)>,
}

impl Switched {
    /// `board` is named in a message about a source that will not open.
    pub fn new(switch: Arc<Switch>, standard: VideoStandard, size: (u32, u32), board: &'static str) -> Self {
        let black = Arc::new(BlackSource::with_field_size(standard, size));
        Self::with(switch, black, Box::new(move |camera| open(camera, standard, size, board)))
    }

    fn with(switch: Arc<Switch>, black: Arc<dyn VideoSource>, open: Box<dyn Fn(&CameraDevice) -> Opened + Send + Sync>) -> Self {
        let (turn, camera) = switch.now();
        let now = Now { turn, source: open(&camera), closing: None };
        Self { switch, standard: black.standard(), open, black, now: Mutex::new(now) }
    }

    fn source(&self) -> Arc<dyn VideoSource> {
        let mut now = self.now.lock();
        if now.turn != self.switch.turn() {
            let (old, slow) = std::mem::replace(&mut now.source, (self.black.clone(), false));
            if slow {
                // A camera waits for its thread when it goes; the fields do
                // not. Without a thread for it the closure drops it here.
                let thread = std::thread::Builder::new().name("iris-video-close".into()).spawn(move || drop(old));
                now.closing = thread.ok().map(|t| (t, Instant::now()));
            }
            // The next may be the same camera, which not every system opens
            // twice. The picture is black meanwhile.
            now.closing.take_if(|(thread, since)| thread.is_finished() || since.elapsed() >= CLOSING);
            if now.closing.is_none() {
                let (turn, camera) = self.switch.now();
                (now.turn, now.source) = (turn, (self.open)(&camera));
            }
        }
        now.source.0.clone()
    }
}

impl VideoSource for Switched {
    fn standard(&self) -> VideoStandard { self.standard }
    fn next_field(&self) -> Field { self.source().next_field() }
    fn ready(&self) -> bool { self.source().ready() }
    fn status(&self) -> String { self.source().status() }
}

fn open(camera: &CameraDevice, standard: VideoStandard, size: (u32, u32), board: &str) -> Opened {
    let captured = |c: Result<CameraSource, String>| c.map(|c| (Arc::new(c) as Arc<dyn VideoSource>, true));
    let source = camera.end().and_then(|(source, index)| match source {
        VinoSource::Camera => captured(CameraSource::with_field_size(standard, index, size, camera.fit))
            .map_err(|e| format!("camera {index} unavailable ({e})")),
        VinoSource::NamedCamera(name) => camera::camera_number(&name)
            .and_then(|n| captured(CameraSource::with_field_size(standard, n, size, camera.fit))),
        VinoSource::Syphon(name) => captured(CameraSource::syphon(standard, &name, size, camera.fit))
            .map_err(|e| format!("Syphon server {name}: {e}")),
        VinoSource::TestPattern => Ok((Arc::new(TestPatternSource::with_field_size(standard, size)) as _, false)),
        VinoSource::Black | VinoSource::Off => Ok((Arc::new(BlackSource::with_field_size(standard, size)) as _, false)),
    });
    source.unwrap_or_else(|e| {
        eprintln!("{board}: {e}; the picture stays black");
        (Arc::new(BlackSource::with_field_size(standard, size)), false)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_source::FieldParity;
    use std::sync::atomic::AtomicUsize;

    fn camera(backend: &str) -> CameraDevice {
        CameraDevice { backend: backend.into(), ..Default::default() }
    }

    #[test]
    fn the_picture_follows_the_switch() {
        let switch = Switch::new(camera("black"));
        let s = Switched::new(switch.clone(), VideoStandard::Ntsc, (720, 243), "test");
        let black = s.next_field();
        assert_eq!((black.width, black.height), (720, 243));
        switch.set("test_pattern");
        let bars = s.next_field();
        assert_eq!((bars.width, bars.height), (720, 243));
        assert_ne!(bars.pixels, black.pixels);
        switch.set("black");
        assert_eq!(s.next_field().pixels, black.pixels);
    }

    /// The same source again is a new one: that is how a hung camera is let go.
    #[test]
    fn choosing_what_is_on_opens_it_again() {
        let switch = Switch::new(camera("black"));
        let s = Switched::new(switch.clone(), VideoStandard::Pal, (720, 288), "test");
        let first = s.source();
        assert!(Arc::ptr_eq(&first, &s.source()));
        switch.set("black");
        assert!(!Arc::ptr_eq(&first, &s.source()));
    }

    #[test]
    fn the_list_has_what_is_on_and_not_our_own_output() {
        let cams = ["A Camera".to_string(), "B".to_string()];
        let servers = ["IRIS/Screen".to_string(), "VDMX6/Main".to_string()];
        let (all, on) = list(Some("webcam:1"), &cams, &servers);
        let names: Vec<&str> = all.iter().map(|c| c.backend.as_str()).collect();
        assert_eq!(names, ["webcam:A Camera", "webcam:B", "syphon:VDMX6/Main", "test_pattern", "black"]);
        assert_eq!(on, Some(1));
        assert_eq!(list(Some("webcam:a camera"), &cams, &servers).1, Some(0));
        assert_eq!(list(Some("syphon:VDMX6"), &cams, &servers).1, Some(2));
        // Gone, but still what is on.
        let (all, on) = list(Some("syphon:Other/X"), &cams, &servers);
        assert_eq!((all[0].backend.as_str(), all[0].kind, on), ("syphon:Other/X", Kind::Syphon, Some(0)));
        assert_eq!(list(None, &[], &[]).1, None);
    }

    /// The O2's camera is at its A/V board, not at a port of the machine.
    #[test]
    fn a_camera_at_a_board_is_a_video_input() {
        let o2 = "[machine]\nprofile = \"o2_ip32\"\n[[devices]]\ntype = \"av1\"\nat = \"av\"\n[[devices]]\ntype = \"camera\"\nat = \"av/video\"\nbackend = \"black\"\n";
        let cfg: crate::config::MachineConfig = toml::from_str(o2).unwrap();
        assert_eq!(cfg.any_camera().map(|c| c.backend.as_str()), Some("black"));
        assert!(cfg.camera().is_none());
        assert!(crate::config::MachineConfig::default().any_camera().is_none());
    }

    #[test]
    fn a_source_that_cannot_be_is_refused() {
        assert!(check("test_pattern").is_ok());
        assert!(check("nothing:1").is_err());
        assert!(check("syphon:/Server").is_err());
        assert!(check("webcam:no camera has this name").is_err());
    }

    /// A camera that takes a while to close, and counts how many are open.
    struct Slow(Arc<[AtomicUsize; 3]>);
    impl VideoSource for Slow {
        fn standard(&self) -> VideoStandard { VideoStandard::Ntsc }
        fn next_field(&self) -> Field {
            Field { parity: FieldParity::Even, width: 2, height: 1, pixels: Arc::new([1, 2, 3, 4]) }
        }
        fn ready(&self) -> bool { true }
        fn status(&self) -> String { String::new() }
    }
    impl Drop for Slow {
        fn drop(&mut self) {
            std::thread::sleep(Duration::from_millis(30));
            self.0[OPEN].fetch_sub(1, Ordering::SeqCst);
        }
    }
    const OPEN: usize = 0;
    const MOST: usize = 1;
    const TIMES: usize = 2;

    /// However often it is turned, a camera opens when the one before has
    /// closed, and no field waits for that.
    #[test]
    fn one_camera_is_open_at_a_time() {
        let counts = Arc::new([const { AtomicUsize::new(0) }; 3]);
        let switch = Switch::new(camera("webcam:0"));
        let c = counts.clone();
        let open = move |_: &CameraDevice| {
            c[MOST].fetch_max(c[OPEN].fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            c[TIMES].fetch_add(1, Ordering::SeqCst);
            (Arc::new(Slow(c.clone())) as Arc<dyn VideoSource>, true)
        };
        // Black that does not keep a field's time.
        let black = Arc::new(BlackSource::with_field_size(VideoStandard::Ntsc, (2, 1)));
        let s = Switched::with(switch.clone(), black, Box::new(open));
        assert_eq!(s.next_field().pixels[0], 1);
        for _ in 0..40 {
            switch.set("webcam:0");
            s.source();
            std::thread::sleep(Duration::from_millis(2));
        }
        let end = Instant::now() + Duration::from_secs(20);
        while s.source().next_field().pixels[0] != 1 {
            assert!(Instant::now() < end, "it never opened again");
        }
        let [_, most, times] = [OPEN, MOST, TIMES].map(|i| counts[i].load(Ordering::SeqCst));
        assert_eq!(most, 1, "of {times} openings two overlapped");
        assert!((2..=20).contains(&times), "{times} openings for 40 turns");
    }
}
