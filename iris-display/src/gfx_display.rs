//! What the UI, CI socket and GUI front-end need from whichever graphics board
//! drives the screen (Newport/REX3 or GR2).
//!
//! Each board owns its display thread and composition (the status bar's
//! inputs come from the machine's shared `MachineStatus`); this trait only
//! exposes the hand-off points: the renderer slot the front-end installs into, the
//! last-presented screen (screenshots, VNC), the hardware cursor, and the CPU
//! cycle counter.

use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::disp::Screen;
use crate::traits::CyclesPtr;
use crate::display::Renderer;

pub trait GfxDisplay: Send + Sync {
    /// The board's [`DisplayStop`], which its stop and its display thread use.
    fn display_stop(&self) -> &DisplayStop;

    /// Slot the front-end installs its renderer into. The board's display
    /// thread presents every frame through whatever is installed here.
    fn renderer_slot(&self) -> &Mutex<Option<Box<dyn Renderer>>>;

    /// Last presented frame state. Screenshots read `rgba` (rows of `Screen::stride`).
    fn screen(&self) -> &Mutex<Screen>;

    /// Ask the display thread to read the next frame back into `screen().rgba`.
    fn request_screenshot(&self);

    /// True while a [`request_screenshot`](Self::request_screenshot) readback is
    /// still pending. Callers wait for this to clear (bounded) so they copy the
    /// requested frame rather than the one that happened to be current. The
    /// default is `false`: a board that does not consume the request has
    /// nothing to wait for.
    fn screenshot_pending(&self) -> bool { false }

    /// CPU cycle counter the board was wired to (GUI's live MIPS estimate).
    fn cycles(&self) -> CyclesPtr;

    /// Ask for the next composed frame in `screen().rgba`, without the
    /// screenshot file [`request_screenshot`](Self::request_screenshot) also
    /// writes. Boards that compose into `rgba` every frame ignore it.
    fn request_frame(&self) {}

    /// True while a [`request_frame`](Self::request_frame) is still pending.
    fn frame_pending(&self) -> bool { false }

    /// Minimum time a frontend should allow for an explicit fresh-frame
    /// request. Slow compatibility paths can raise the caller's timeout.
    fn minimum_frame_request_timeout(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }

    /// Whether a completed composed frame is available to consumers. This
    /// may be called with `screen()` locked and must not lock it again.
    fn frame_available(&self) -> bool { true }

    /// Keep `screen().rgba` current with every composed frame while at least
    /// one consumer (VNC) has turned capture on. Calls nest: each `true` is
    /// matched by a `false`. Newport's GL capture composes in software; its
    /// wgpu window and resident mode read back composed GPU output.
    /// Boards that always compose into `rgba` ignore it.
    fn set_capture(&self, _on: bool) {}

    /// Give every frame to `tap` too, composed on the CPU
    /// (`HeadHandle::set_tap`). False where the board has no such path.
    fn set_tap(&self, _tap: Option<Box<dyn crate::display::FrameTap>>) -> bool { false }

    /// The hardware cursor as the guest has set it, read live from the
    /// board's registers (not the last composed frame).
    fn hw_cursor(&self) -> Option<HwCursor> { None }

    /// The host GPU the board draws or composes on, when it uses one: a wgpu
    /// window renderer presents on the same device, so a frame composed there
    /// need not come back to the CPU.
    #[cfg(feature = "wgpu")]
    fn gpu(&self) -> Option<std::sync::Arc<crate::wgpu::Gpu>> { None }

    /// Whether a visible host window must use a presenter on [`Self::gpu`].
    /// Frontends must fail startup instead of selecting another renderer.
    #[cfg(feature = "wgpu")]
    fn requires_same_device_wgpu_presenter(&self) -> bool { false }
}

/// How a GPU-authoritative wgpu framebuffer reaches the window (`[graphics]
/// gpu_present`, `--gpu-present`).
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq, Eq, Default, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum WgpuPresent {
    #[default]
    Direct,
    Readback,
}

/// Whether `display` must be presented by a wgpu renderer on its board's
/// own device: a GPU raster (Newport, IMPACT, VPro) under
/// `gpu_present = "direct"`. A frontend that cannot do that must refuse to
/// start rather than read every frame back, which only `gpu_present =
/// "readback"` asks for (`clanker/plans/gpu-hardening.md`, phase 1).
pub fn needs_board_presenter(display: &dyn GfxDisplay, present: WgpuPresent) -> bool {
    #[cfg(feature = "wgpu")]
    return display.requires_same_device_wgpu_presenter()
        || (present == WgpuPresent::Direct && display.gpu().is_some());
    #[cfg(not(feature = "wgpu"))]
    {
        let _ = (display, present);
        false
    }
}

/// Whether the display thread tears its renderer down when it ends.
///
/// Releasing a renderer's GL context has to happen on the thread that made
/// it current, so the display thread does it as its last act. On macOS
/// glutin runs that release on the main thread, and the main thread is the
/// one stopping the machine when the window closes, waiting in the join.
/// Neither goes on, and the disks are never flushed. So a board calls
/// [`request`](Self::request) first thing in its stop, and its display
/// thread ends with [`finish`](Self::finish), which leaves the renderer
/// alone when the stop came from the main thread. That stop is final: the
/// process is ending, and the renderer cannot be set up again.
#[derive(Default)]
pub struct DisplayStop(AtomicBool);

impl DisplayStop {
    pub fn request(&self) {
        // std has no is-main-thread test. The platform ones exist where the
        // hang does (pthread_main_np on macOS), but Rust names the main
        // thread, and the name lets a test on Linux stand in for it.
        self.0.store(std::thread::current().name() == Some("main"), Ordering::Release);
    }

    pub fn finish(&self, renderer: &Mutex<Option<Box<dyn Renderer>>>) {
        if !self.0.load(Ordering::Acquire) {
            if let Some(r) = renderer.lock().as_mut() {
                r.stop();
            }
        }
    }
}

/// The hardware cursor: where the board draws its glyph and which of the
/// glyph's pixels are opaque. The glyph's top-left is the pointer position
/// minus the hotspot, which the hardware does not know.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HwCursor {
    /// Glyph top-left in display coordinates; negative near the top/left edge.
    pub x: i32,
    pub y: i32,
    /// Glyph side, 32 or 64.
    pub size: usize,
    /// One word per glyph row, bit `c` set where column `c` is opaque.
    pub mask: Vec<u64>,
}

impl HwCursor {
    /// The hotspot when nothing better is known: the first opaque pixel of
    /// the topmost opaque row, the tip of an arrow. (0, 0) for an empty glyph.
    pub fn tip(&self) -> (i32, i32) {
        self.mask.iter().enumerate()
            .find(|(_, &m)| m != 0)
            .map(|(y, &m)| (m.trailing_zeros() as i32, y as i32))
            .unwrap_or((0, 0))
    }

    /// A key that tells glyphs apart, to remember a learned hotspot per shape.
    pub fn shape_key(&self) -> u64 {
        // FNV-1a over the mask words.
        self.mask.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &m| (h ^ m).wrapping_mul(0x100_0000_01b3))
            ^ self.size as u64
    }
}

/// The visible part of the last composed frame, tight (`width` pixels a row,
/// `0xAABBGGRR`, R in the low byte), with its sequence number. `None` until
/// the display has a video mode. Holds the screen lock only for the copy.
pub fn copy_frame(display: &dyn GfxDisplay, out: &mut Vec<u32>) -> Option<(usize, usize, u64)> {
    if !display.frame_available() {
        return None;
    }
    let screen = display.screen().lock();
    if !display.frame_available() {
        return None;
    }
    let (w, h) = (screen.width, screen.height);
    if w == 0 || h == 0 {
        return None;
    }
    out.clear();
    out.reserve(w * h);
    for y in 0..h {
        let row = y * screen.stride();
        out.extend_from_slice(&screen.rgba[row..row + w]);
    }
    Some((w, h, screen.frame_seq))
}

/// Request a fresh frame and wait (at most `timeout`) for the board to
/// compose it. Returns false when the wait ran out with the request still
/// pending, so the screen still holds an older frame.
pub fn wait_fresh_frame(display: &dyn GfxDisplay, timeout: std::time::Duration) -> bool {
    display.request_frame();
    let deadline = std::time::Instant::now() + timeout.max(display.minimum_frame_request_timeout());
    while display.frame_pending() {
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    true
}

/// [`wait_fresh_frame`], then copy the frame as [`copy_frame`] does, whether
/// or not the wait succeeded. For callers that can use a slightly old frame;
/// a caller that cannot calls the two itself.
pub fn fresh_frame(display: &dyn GfxDisplay, out: &mut Vec<u32>, timeout: std::time::Duration) -> Option<(usize, usize, u64)> {
    wait_fresh_frame(display, timeout);
    copy_frame(display, out)
}

/// A display for tests: a screen of a given size whose requested frames are
/// composed at once, or never.
#[cfg(any(test, feature = "test-support"))]
pub mod testing {
    use super::*;

    pub struct FakeDisplay {
        stop: DisplayStop,
        renderer: Mutex<Option<Box<dyn Renderer>>>,
        screen: Mutex<Screen>,
        stuck: bool,
    }

    impl FakeDisplay {
        /// A `w` by `h` screen; `stuck` never composes a requested frame.
        pub fn new(w: usize, h: usize, stuck: bool) -> Self {
            let mut screen = Screen::new();
            (screen.width, screen.height) = (w, h);
            Self { stop: DisplayStop::default(), renderer: Mutex::new(None), screen: Mutex::new(screen), stuck }
        }
    }

    impl GfxDisplay for FakeDisplay {
        fn display_stop(&self) -> &DisplayStop { &self.stop }
        fn renderer_slot(&self) -> &Mutex<Option<Box<dyn Renderer>>> { &self.renderer }
        fn screen(&self) -> &Mutex<Screen> { &self.screen }
        fn request_screenshot(&self) {}
        fn cycles(&self) -> CyclesPtr { CyclesPtr::dangling() }
        fn frame_pending(&self) -> bool { self.stuck }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::FakeDisplay;
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    struct ChangingDisplay {
        stop: DisplayStop,
        renderer: Mutex<Option<Box<dyn Renderer>>>,
        screen: Mutex<Screen>,
        checks: AtomicUsize,
        available_checks: AtomicUsize,
    }

    impl GfxDisplay for ChangingDisplay {
        fn display_stop(&self) -> &DisplayStop { &self.stop }
        fn renderer_slot(&self) -> &Mutex<Option<Box<dyn Renderer>>> { &self.renderer }
        fn screen(&self) -> &Mutex<Screen> { &self.screen }
        fn request_screenshot(&self) {}
        fn cycles(&self) -> CyclesPtr { CyclesPtr::dangling() }
        fn frame_available(&self) -> bool {
            self.checks.fetch_add(1, Ordering::Relaxed) < self.available_checks.load(Ordering::Relaxed)
        }
    }

    /// A board that never composes the requested frame is reported, so a
    /// caller does not take the old screen for a new one.
    #[test]
    fn waiting_for_a_frame_that_never_comes_says_so() {
        assert!(!wait_fresh_frame(&FakeDisplay::new(0, 0, true), Duration::from_millis(20)));
        assert!(wait_fresh_frame(&FakeDisplay::new(0, 0, false), Duration::from_millis(20)));
    }

    #[test]
    fn copy_frame_rechecks_availability_under_the_screen_lock() {
        std::thread::Builder::new().stack_size(64 * 1024 * 1024).spawn(|| {
            let mut screen = Screen::new();
            screen.width = 1;
            screen.height = 1;
            screen.rgba[0] = 0xff12_3456;
            screen.frame_seq = 7;
            let display = ChangingDisplay {
                stop: DisplayStop::default(), renderer: Mutex::new(None), screen: Mutex::new(screen),
                checks: AtomicUsize::new(0), available_checks: AtomicUsize::new(usize::MAX),
            };
            let mut pixels = Vec::new();
            assert_eq!(copy_frame(&display, &mut pixels), Some((1, 1, 7)));
            assert_eq!(pixels, [0xff12_3456]);
            display.checks.store(0, Ordering::Relaxed);
            display.available_checks.store(1, Ordering::Relaxed);
            pixels[0] = 0xfeed_beef;
            assert_eq!(copy_frame(&display, &mut pixels), None);
            assert_eq!(pixels, [0xfeed_beef]);
            assert_eq!(display.checks.load(Ordering::Relaxed), 2);
        }).unwrap().join().unwrap();
    }
}

/// A graphics board model; its family is the device type that places it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GraphicsBoard {
    #[default]
    Newport,
    /// GR2 XZ (`src/dev/gr2`): 2 GE7 on Indigo2; on Indy the XZ has 4 GE7
    /// (the Elan's), so `xz` there is the 4-GE board. In bring-up.
    Xz,
    /// GR2 Elan (4 GE7): the late Indigo2 XZ, which SGI sold as XZ and hinv names GR3-Elan. An Indy's XZ
    /// is already this board.
    Elan,
    /// GR2 Extreme (8 GE7) (`src/dev/gr2`). In bring-up.
    Extreme,
    /// Solid IMPACT (1 GE11, 1 RE4).
    SolidImpact,
    /// High IMPACT (2 GE11, 1 RE4).
    HighImpact,
    /// Maximum IMPACT (2 GE11, 2 RE4).
    MaxImpact,
    V6,
    V8,
    /// VPro V10 (BUZZ B, 32 MB): on the Octane it gives the machine the Octane2's Crossbow and Bridge.
    V10,
    /// VPro V12 (BUZZ B, 128 MB), as the V10.
    V12,
    Ir2,
    /// InfiniteReality2E: GE16-4, RM9, 64 MB texture.
    Ir2e,
    Ir3,
}

impl GraphicsBoard {
    pub const ALL: [Self; 14] = [
        Self::Newport,
        Self::Xz,
        Self::Elan,
        Self::Extreme,
        Self::SolidImpact,
        Self::HighImpact,
        Self::MaxImpact,
        Self::V6, Self::V8, Self::V10, Self::V12,
        Self::Ir2, Self::Ir2e, Self::Ir3,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Newport => "Newport (XL)",
            Self::Xz => "GR2 XZ",
            Self::Elan => "GR2 Elan",
            Self::Extreme => "GR2 Extreme",
            Self::SolidImpact => "IMPACT Solid",
            Self::HighImpact => "IMPACT High",
            Self::MaxImpact => "IMPACT Maximum",
            Self::V6 => "VPro V6",
            Self::V8 => "VPro V8",
            Self::V10 => "VPro V10",
            Self::V12 => "VPro V12",
            Self::Ir2 => "InfiniteReality2",
            Self::Ir2e => "InfiniteReality2E",
            Self::Ir3 => "InfiniteReality3",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Newport => "newport",
            Self::Xz => "xz",
            Self::Elan => "elan",
            Self::Extreme => "extreme",
            Self::SolidImpact => "solid",
            Self::HighImpact => "high",
            Self::MaxImpact => "max",
            Self::V6 => "v6",
            Self::V8 => "v8",
            Self::V10 => "v10",
            Self::V12 => "v12",
            Self::Ir2 => "ir2",
            Self::Ir2e => "ir2e",
            Self::Ir3 => "ir3",
        }
    }

    pub fn family(self) -> &'static str {
        match self {
            Self::Newport => "newport",
            Self::Xz | Self::Elan | Self::Extreme => "express",
            Self::SolidImpact | Self::HighImpact | Self::MaxImpact => "impact",
            Self::V6 | Self::V8 | Self::V10 | Self::V12 => "vpro",
            Self::Ir2 | Self::Ir2e | Self::Ir3 => "kona",
        }
    }

    pub fn is_impact(self) -> bool {
        matches!(self, Self::SolidImpact | Self::HighImpact | Self::MaxImpact)
    }

    /// The VPro boards (`iris-odyssey/src`).
    pub fn is_vpro(self) -> bool {
        matches!(self, Self::V6 | Self::V8 | Self::V10 | Self::V12)
    }
}

impl std::str::FromStr for GraphicsBoard {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let lower = s.trim().to_ascii_lowercase();
        let key = match lower.as_str() {
            "solidimpact" => "solid",
            "highimpact" => "high",
            "maximpact" => "max",
            k => k,
        };
        Self::ALL.into_iter().find(|b| b.as_str() == key).ok_or_else(|| format!("unknown graphics model \"{s}\""))
    }
}

impl Serialize for GraphicsBoard {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for GraphicsBoard {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        s.parse::<GraphicsBoard>().map_err(serde::de::Error::custom)
    }
}

impl std::fmt::Display for GraphicsBoard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

/// Where a board's raster unit runs (`[graphics] raster`, `--raster`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum RasterUnit {
    #[default]
    Cpu,
    Wgpu,
    /// The front end chooses. The apps that draw the guest's screen with
    /// wgpu themselves take the GPU for IMPACT and VPro and fall back to the
    /// CPU when it cannot run them; everything else, the standalone emulator
    /// included, reads this as `cpu`.
    Auto,
}
