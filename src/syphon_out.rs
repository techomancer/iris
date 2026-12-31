//! The guest's screen for other macOS applications, through Syphon
//! (`[graphics] syphon`): the whole picture as the server `Screen`, and each
//! window the guest names as one of its own.
//!
//! The guest's end is `syphonwin` (`tools/irix/syphonwin.c`), an X client
//! that follows a window and says where it is in datagrams to the gateway:
//!
//! ```text
//! window ID X Y WIDTH HEIGHT NAME
//! end ID
//! ```
//!
//! It repeats itself every second or so; a window not heard of for
//! [`SILENCE`] is gone, whatever became of its `syphonwin`.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

/// The UDP port at the gateway.
pub const PORT: u16 = 5797;
const SILENCE: Duration = Duration::from_secs(4);
/// More than anybody watches; a guest cannot make servers without end.
const MOST: usize = 16;

#[derive(Clone, Debug, PartialEq)]
struct Window {
    x: i32,
    y: i32,
    width: usize,
    height: usize,
    /// Shared, so that the refresh thread copies no text.
    name: Arc<str>,
}

/// The windows the guest has named, by its number for each.
#[derive(Debug, Default)]
pub struct Windows(Mutex<BTreeMap<u32, (Window, Instant)>>);

impl Windows {
    pub fn new() -> Arc<Self> {
        Arc::default()
    }

    /// A datagram from the guest, and the answer to it.
    pub fn message(&self, data: &[u8]) -> String {
        match self.take(data) {
            Ok(()) => "ok\n".into(),
            Err(e) => format!("error: {e}\n"),
        }
    }

    fn take(&self, data: &[u8]) -> Result<(), String> {
        let text = std::str::from_utf8(data).map_err(|_| "not text")?.trim_end_matches(['\0', '\n']);
        let mut f = text.splitn(7, ' ');
        let what = f.next().unwrap_or("");
        let mut number = |what: &str| f.next().and_then(|s| s.parse::<i64>().ok()).ok_or_else(|| format!("no {what}"));
        let id = number("window number")? as u32;
        let mut all = self.0.lock();
        all.retain(|_, (_, at)| at.elapsed() < SILENCE);
        match what {
            "end" => {
                all.remove(&id);
                Ok(())
            }
            "window" => {
                let (x, y, w, h) = (number("x")?, number("y")?, number("width")?, number("height")?);
                let edge = crate::disp::SCREEN_MAX as i64;
                if !(1..=edge).contains(&w) || !(1..=edge).contains(&h) || !(-2 * edge..=2 * edge).contains(&x) || !(-2 * edge..=2 * edge).contains(&y) {
                    return Err("not a size and place on the screen".into());
                }
                let name: String = f.next().unwrap_or("").chars().filter(|c| !c.is_control()).take(100).collect();
                let name = if name.trim().is_empty() { format!("Window {id:#x}") } else { name };
                if all.len() >= MOST && !all.contains_key(&id) {
                    return Err(format!("{MOST} windows are published already"));
                }
                all.insert(id, (Window { x: x as i32, y: y as i32, width: w as usize, height: h as usize, name: name.into() }, Instant::now()));
                Ok(())
            }
            _ => Err("neither window nor end".into()),
        }
    }

    #[cfg_attr(not(all(feature = "syphon", target_os = "macos")), allow(dead_code))]
    fn any(&self) -> bool {
        self.0.lock().values().any(|(_, at)| at.elapsed() < SILENCE)
    }

    #[cfg_attr(not(all(feature = "syphon", target_os = "macos")), allow(dead_code))]
    fn now(&self, out: &mut Vec<(u32, Window)>) {
        let mut all = self.0.lock();
        all.retain(|_, (_, at)| at.elapsed() < SILENCE);
        out.clear();
        out.extend(all.iter().map(|(id, (w, _))| (*id, w.clone())));
    }
}

/// What the screen shows of `w`, in rows of its width: black where the
/// window is past the screen's edge.
#[cfg_attr(not(all(feature = "syphon", target_os = "macos")), allow(dead_code))]
fn cut(w: &Window, pixels: &[u32], stride: usize, width: usize, height: usize, out: &mut Vec<u32>) {
    out.clear();
    out.resize(w.width * w.height, 0xff00_0000);
    let (left, right) = (w.x.max(0), (w.x + w.width as i32).min(width as i32));
    if left >= right {
        return;
    }
    for (n, row) in out.chunks_exact_mut(w.width).enumerate() {
        let y = w.y + n as i32;
        if (0..height as i32).contains(&y) {
            let from = &pixels[y as usize * stride..];
            row[(left - w.x) as usize..(right - w.x) as usize].copy_from_slice(&from[left as usize..right as usize]);
        }
    }
}

/// A Syphon server for pictures that come from no screen, such as a video
/// board's output.
pub struct Picture {
    #[cfg(all(feature = "syphon", target_os = "macos"))]
    server: iris_syphon::Server,
}

impl Picture {
    /// Whether this build and host have Syphon.
    pub const POSSIBLE: bool = cfg!(all(feature = "syphon", target_os = "macos"));

    pub fn new(name: &str) -> Option<Self> {
        #[cfg(all(feature = "syphon", target_os = "macos"))]
        return Some(Self { server: iris_syphon::Server::new(name)? });
        #[cfg(not(all(feature = "syphon", target_os = "macos")))]
        {
            let _ = name;
            None
        }
    }

    /// 0xAABBGGRR pixels, the top row first.
    pub fn publish(&self, pixels: &[u32], width: usize, height: usize) {
        #[cfg(all(feature = "syphon", target_os = "macos"))]
        self.server.publish(pixels, width, width, height);
        #[cfg(not(all(feature = "syphon", target_os = "macos")))]
        let _ = (pixels, width, height);
    }
}

/// The tap for a head whose picture and `windows` are published. None, with
/// a word on why, where there is no Syphon.
pub fn tap(windows: Arc<Windows>) -> Option<Box<dyn crate::display::FrameTap>> {
    #[cfg(all(feature = "syphon", target_os = "macos"))]
    {
        let screen = Output::new("Screen");
        if screen.is_none() {
            eprintln!("iris: the Syphon server for the screen did not start");
        }
        Some(Box::new(Tap { screen, windows, open: BTreeMap::new(), refused: BTreeMap::new(), now: Vec::new(), cut: Vec::new() }))
    }
    #[cfg(not(all(feature = "syphon", target_os = "macos")))]
    {
        let _ = windows;
        eprintln!("iris: [graphics] syphon: this build has no Syphon");
        None
    }
}

/// Publish what `head` shows, and `windows` of it.
pub fn publish(head: &dyn crate::gfx_display::GfxDisplay, windows: Arc<Windows>) {
    if let Some(tap) = tap(windows) {
        if !head.set_tap(Some(tap)) {
            eprintln!("iris: [graphics] syphon: this board's screen cannot be published");
        }
    }
}

#[cfg(all(feature = "syphon", target_os = "macos"))]
use mac::*;

#[cfg(all(feature = "syphon", target_os = "macos"))]
mod mac {
    use super::*;
    use iris_syphon::Server;

    pub(super) struct Output {
        server: Server,
        watched: bool,
    }

    impl Output {
        pub(super) fn new(name: &str) -> Option<Self> {
            Some(Self { server: Server::new(name)?, watched: false })
        }

        /// Whether a frame has to go out: a new one if somebody takes them,
        /// and the one there is to somebody who has just come.
        fn wants(&mut self, new: bool) -> bool {
            let before = std::mem::replace(&mut self.watched, self.server.has_clients());
            self.watched && (new || !before)
        }
    }

    pub(super) struct Tap {
        pub(super) screen: Option<Output>,
        pub(super) windows: Arc<Windows>,
        pub(super) open: BTreeMap<u32, (Window, Output)>,
        /// Windows whose server did not start, and the name it was asked
        /// for: tried again only under another name, and reported once.
        pub(super) refused: BTreeMap<u32, Arc<str>>,
        /// Kept for their room: this runs at every retrace.
        pub(super) now: Vec<(u32, Window)>,
        pub(super) cut: Vec<u32>,
    }

    impl crate::display::FrameTap for Tap {
        fn wanted(&mut self) -> bool {
            self.screen.as_ref().is_some_and(|s| s.server.has_clients()) || !self.open.is_empty() || self.windows.any()
        }

        fn frame(&mut self, pixels: &[u32], stride: usize, width: usize, height: usize, new: bool) {
            if let Some(s) = &mut self.screen {
                if s.wants(new) {
                    s.server.publish(pixels, stride, width, height);
                }
            }
            let Self { windows, open, refused, now, cut: buffer, .. } = self;
            windows.now(now);
            open.retain(|id, (was, _)| now.iter().any(|(n, w)| n == id && w.name == was.name));
            refused.retain(|id, name| now.iter().any(|(n, w)| n == id && w.name == *name));
            for (id, w) in now.iter() {
                let moved = match open.get_mut(id) {
                    Some((was, _)) => std::mem::replace(was, w.clone()) != *w,
                    None if refused.contains_key(id) => continue,
                    None => {
                        let Some(o) = Output::new(&w.name) else {
                            eprintln!("iris: the Syphon server for window {} did not start", w.name);
                            refused.insert(*id, w.name.clone());
                            continue;
                        };
                        open.insert(*id, (w.clone(), o));
                        true
                    }
                };
                let Some((_, o)) = open.get_mut(id) else { continue };
                if o.wants(new || moved) {
                    cut(w, pixels, stride, width, height, buffer);
                    o.server.publish(buffer, w.width, w.width, w.height);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_guest_names_moves_and_ends_windows() {
        let w = Windows::new();
        let now = || {
            let mut v = Vec::new();
            w.now(&mut v);
            v
        };
        assert_eq!(w.message(b"window 7 10 -20 640 480 My mix, take 2\n"), "ok\n");
        assert_eq!(now(), [(7, Window { x: 10, y: -20, width: 640, height: 480, name: "My mix, take 2".into() })]);
        assert_eq!(w.message(b"window 7 11 0 640 480\0"), "ok\n");
        assert_eq!(&*now()[0].1.name, "Window 0x7");
        assert_eq!(now()[0].1.x, 11);
        assert_eq!(w.message(b"end 7"), "ok\n");
        assert_eq!(now(), []);
    }

    #[test]
    fn what_makes_no_sense_is_refused() {
        let w = Windows::new();
        for m in [&b"window 1 0 0 0 10 a"[..], b"window 1 0 0 9999999999 10 a", b"window 1 0 0 10", b"window 1 -9223372036854775808 0 8 8 a", b"window 1 0 -9223372036854775808 8 8 a", b"window x", b"hello 1", b"", b"\xff\xfe"] {
            assert!(w.message(m).starts_with("error: "), "{m:?}");
        }
        for n in 0..MOST {
            assert_eq!(w.message(format!("window {n} 0 0 8 8 a").as_bytes()), "ok\n");
        }
        assert!(w.message(b"window 99 0 0 8 8 a").contains("already"));
        assert_eq!(w.message(b"window 3 1 1 8 8 a"), "ok\n", "one there is may still move");
    }

    #[test]
    fn a_window_over_the_edge_is_black_there() {
        // A 4 x 3 screen in rows of 5, each pixel its place.
        let p: Vec<u32> = (0..15).collect();
        let at = |x, y, width, height| {
            let mut out = Vec::new();
            cut(&Window { x, y, width, height, name: "".into() }, &p, 5, 4, 3, &mut out);
            out
        };
        const K: u32 = 0xff00_0000;
        assert_eq!(at(1, 1, 2, 2), [6, 7, 11, 12]);
        assert_eq!(at(-1, -1, 3, 2), [K, K, K, K, 0, 1]);
        assert_eq!(at(3, 2, 2, 2), [13, K, K, K]);
        assert_eq!(at(9, 0, 1, 1), [K]);
        assert_eq!(at(-5, 0, 2, 1), [K, K]);
    }
}
