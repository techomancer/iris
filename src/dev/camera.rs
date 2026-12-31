//! Live host camera capture as a VINO video source.
//!
//! Platform backends:
//!   Linux   — `camera_v4l`   (V4L2 via the `v4l` crate; requires libv4l-dev)
//!   macOS   — `camera_nokhwa` (AVFoundation via nokhwa)
//!   Windows — `camera_nokhwa` (MediaFoundation via nokhwa)
//!   iOS     — `camera_avf`    (AVFoundation via the objc2 bindings)
//!   Android — `camera_ndk`    (Camera2 via the NDK)
//!   others  — `camera_none` (no camera: the black field)
//!
//! A worker thread opens the camera in the mode `format::choose_mode` picks
//! from the ones it offers, and on every frame: converts it from the format
//! the host says it has to YUYV (`format::to_yuyv`; NV12, RGB, gray and MJPEG
//! included), area-average downscales to the standard's frame size (640×486
//! NTSC, 768×576 PAL), converts YUYV→UYVY in the same pass, splits the
//! resulting frame into its even/odd fields, and parks them in a shared slot.
//!
//! `next_field()` paces itself to the field rate and returns the latest field
//! of the matching parity.  If the camera hasn't produced a frame yet it
//! returns a solid black field so VINO DMA still gets coherent bytes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Instant;

use parking_lot::Mutex;

use crate::video_source::{Field, FieldParity, VideoSource, VideoStandard};

#[path = "camera_format.rs"]
pub(crate) mod format;

#[path = "camera_whole.rs"]
#[cfg_attr(not(feature = "hostcall"), allow(dead_code))]
mod whole;
#[cfg(feature = "hostcall")]
pub use whole::SIZES;

#[path = "camera_handheld.rs"]
pub mod handheld;

#[cfg(target_os = "linux")]
#[path = "camera_v4l.rs"]
mod backend;
#[cfg(any(target_os = "windows", all(target_os = "macos", not(iris_camera_avf))))]
#[path = "camera_nokhwa.rs"]
mod backend;
#[cfg(any(target_os = "ios", all(target_os = "macos", iris_camera_avf)))]
#[path = "camera_avf.rs"]
mod backend;
/// On a Mac, for the cameras nokhwa cannot read.
#[cfg(all(target_os = "macos", not(iris_camera_avf)))]
#[path = "camera_avf.rs"]
mod avf;
#[cfg(target_os = "android")]
#[path = "camera_ndk.rs"]
mod backend;
#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows", target_os = "ios", target_os = "android")))]
#[path = "camera_none.rs"]
mod backend;

#[cfg(all(feature = "syphon", target_os = "macos"))]
#[path = "camera_syphon.rs"]
mod syphon;

// ─── Shared frame slot ───────────────────────────────────────────────────────

pub(crate) struct Shared {
    pub even:        Option<Arc<[u8]>>,
    pub odd:         Option<Arc<[u8]>>,
    pub next_due:    Instant,
    pub next_parity: FieldParity,
    /// Frames received from the capture backend (incremented by backend).
    pub frame_count: u64,
    /// Capture resolution reported by the backend once streaming starts.
    pub capture_res: Option<(u32, u32)>,
    /// Why the backend gave up, when it says: the source then stays black.
    pub error:       Option<String>,
    pub fit: Fit,
    /// The camera's Y'CbCr is BT.709, as HD video is; the fields we hand out
    /// are BT.601. The backend sets it if the host says so.
    pub bt709: bool,
    /// Whole frames are wanted, not fields.
    pub whole: Option<whole::Frames>,
}

impl Shared {
    fn empty(fit: Fit) -> Self {
        Self {
            even:        None,
            odd:         None,
            next_due:    Instant::now(),
            next_parity: FieldParity::Even,
            frame_count: 0,
            capture_res: None,
            error:       None,
            fit,
            bt709:       false,
            whole:       None,
        }
    }
}

/// How a camera's picture goes into the 4:3 frame of a broadcast standard.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Fit {
    /// Over the whole frame, squeezed if the camera is wider.
    #[default]
    Stretch,
    /// In its own shape, with black bars.
    Letterbox,
}

impl Fit {
    /// The part of a `w`x`h` frame, as (x, y, width, height), that a
    /// `sw`x`sh` picture of square pixels covers. All are even, so chroma
    /// pairs and fields stay whole.
    fn area(self, sw: u32, sh: u32, w: u32, h: u32) -> (u32, u32, u32, u32) {
        let (wide, tall) = (sw as u64 * 3, sh as u64 * 4);
        if self == Fit::Stretch || wide == tall || wide == 0 || tall == 0 {
            (0, 0, w, h)
        } else if wide > tall {
            let used = ((h as u64 * tall / wide) as u32 & !1).max(2);
            (0, (h - used) / 2 & !1, w, used)
        } else {
            let used = ((w as u64 * wide / tall) as u32 & !1).max(2);
            ((w - used) / 2 & !1, 0, used, h)
        }
    }
}

/// The host cameras by name, in the order of their numbers; only macOS tells.
pub fn camera_names() -> Vec<String> {
    #[cfg(target_os = "macos")]
    return backend::names();
    #[cfg(not(target_os = "macos"))]
    Vec::new()
}

/// The number of the host camera called `name`, whatever its case.
pub fn camera_number(name: &str) -> Result<u32, String> {
    #[cfg(target_os = "macos")]
    return number_in(name, &backend::names());
    #[cfg(not(target_os = "macos"))]
    Err(format!("camera {name}: cameras have names only on macOS; give its number"))
}

#[cfg(any(target_os = "macos", test))]
fn number_in(name: &str, all: &[String]) -> Result<u32, String> {
    let same = |n: &String| n.to_lowercase() == name.to_lowercase();
    all.iter().position(same).map(|i| i as u32).ok_or_else(|| {
        let list: Vec<String> = all.iter().enumerate().map(|(i, n)| format!("{i} {n}")).collect();
        format!("no camera {name}; there are: {}", if list.is_empty() { "none".into() } else { list.join(", ") })
    })
}

/// Whether this build takes pictures through Syphon.
pub const SYPHON: bool = cfg!(all(feature = "syphon", target_os = "macos"));

/// The Syphon servers there are now, as `App/Server`.
pub fn syphon_servers() -> Vec<String> {
    #[cfg(all(feature = "syphon", target_os = "macos"))]
    return iris_syphon::servers();
    #[cfg(not(all(feature = "syphon", target_os = "macos")))]
    Vec::new()
}

// ─── CameraSource ────────────────────────────────────────────────────────────

pub struct CameraSource {
    standard: VideoStandard,
    /// The size of a field.
    size:     (u32, u32),
    shared:   Arc<Mutex<Shared>>,
    /// Cleared on drop to stop the capture loop so the host camera is released
    /// (its indicator light turns off) rather than the worker running until the
    /// process exits. The backend polls this between frames.
    running:  Arc<AtomicBool>,
    worker:   Option<thread::JoinHandle<()>>,
    /// The field handed out before the camera's first frame.
    black:    Arc<[u8]>,
}

impl CameraSource {
    pub fn new(standard: VideoStandard) -> Result<Self, String> {
        Self::new_with_index(standard, 0)
    }

    pub fn new_with_index(standard: VideoStandard, camera_index: u32) -> Result<Self, String> {
        Self::with_field_size(standard, camera_index, standard.field_size(), Fit::Stretch)
    }

    pub fn with_field_size(standard: VideoStandard, camera_index: u32, size: (u32, u32), fit: Fit) -> Result<Self, String> {
        Self::capture(standard, size, Shared::empty(fit), move |shared, w, h, running| backend::capture_loop(shared, w, h, camera_index, running))
    }

    /// The picture of the Syphon server `name` (`App/Server`), black while
    /// there is none.
    pub fn syphon(standard: VideoStandard, name: &str, size: (u32, u32), fit: Fit) -> Result<Self, String> {
        #[cfg(all(feature = "syphon", target_os = "macos"))]
        {
            let name = name.to_string();
            let c = Self::capture(standard, size, Shared::empty(fit), move |shared, w, h, running| syphon::capture_loop(shared, w, h, &name, running))?;
            // A server may never come: black is a picture meanwhile.
            c.shared.lock().frame_count = 1;
            Ok(c)
        }
        #[cfg(not(all(feature = "syphon", target_os = "macos")))]
        {
            let _ = (standard, name, size, fit);
            Err("this build has no Syphon".into())
        }
    }

    fn capture(standard: VideoStandard, size: (u32, u32), shared: Shared,
               run: impl FnOnce(Arc<Mutex<Shared>>, u32, u32, Arc<AtomicBool>) + Send + 'static) -> Result<Self, String> {
        let (field_w, field_h) = size;
        let frame_w = field_w;
        let frame_h = field_h * 2;

        let shared = Arc::new(Mutex::new(shared));
        let s2 = shared.clone();
        let running = Arc::new(AtomicBool::new(true));
        let r2 = running.clone();

        let worker = thread::Builder::new()
            .name("iris-camera".into())
            .spawn(move || run(s2, frame_w, frame_h, r2))
            .map_err(|e| format!("camera worker spawn failed: {}", e))?;

        Ok(Self { standard, size, shared, running, worker: Some(worker), black: black_field(field_w, field_h) })
    }
}

impl CameraSource {
    /// Whole frames, for [`frame`](Self::frame), in place of a broadcast
    /// standard's fields. A camera's mode is chosen for `w`x`h`. Never waits: a
    /// camera that is not there is an [`error`](Self::error).
    #[cfg(feature = "hostcall")]
    pub fn progressive(source: &crate::config::VinoSource, index: u32, (w, h): (u32, u32)) -> Result<Self, String> {
        use crate::config::VinoSource;
        match source.clone() {
            VinoSource::Camera => Self::whole_frames((w, h), move |s, w, h, run| backend::capture_loop(s, w, h, index, run)),
            VinoSource::NamedCamera(name) => Self::whole_frames((w, h), move |s, w, h, run| match camera_number(&name) {
                Ok(n) => backend::capture_loop(s, w, h, n, run),
                Err(e) => {
                    eprintln!("camera: {e}");
                    s.lock().error = Some(e);
                }
            }),
            #[cfg(all(feature = "syphon", target_os = "macos"))]
            VinoSource::Syphon(name) => Self::whole_frames((w, h), move |s, w, h, run| syphon::capture_loop(s, w, h, &name, run)),
            other => Err(format!("{other:?} has no whole frames")),
        }
    }

    /// Whole frames of what `run` captures.
    #[cfg(feature = "hostcall")]
    pub(crate) fn whole_frames((w, h): (u32, u32), run: impl FnOnce(Arc<Mutex<Shared>>, u32, u32, Arc<AtomicBool>) + Send + 'static) -> Result<Self, String> {
        let shared = Shared { whole: Some(Default::default()), ..Shared::empty(Fit::Letterbox) };
        Self::capture(VideoStandard::Ntsc, (w, h / 2), shared, run)
    }

    /// The newest whole frame of `size`, in square pixels, and its number; or
    /// how long this size has been asked for in vain. The picture keeps its
    /// shape, with black around it. Any size can be asked for, several at
    /// once too; its frames are made from the first time on.
    #[cfg(feature = "hostcall")]
    pub fn frame(&self, size: (u32, u32)) -> Result<(u64, Arc<Vec<u8>>), std::time::Duration> {
        self.shared.lock().whole.get_or_insert_default().ask(size)
    }

    /// End the capture without waiting for its thread, which closes the camera
    /// and then finishes: within a frame's time, or never if the camera hangs.
    #[cfg(feature = "hostcall")]
    pub fn let_go(mut self) -> Option<thread::JoinHandle<()>> {
        self.running.store(false, Ordering::Relaxed);
        self.worker.take()
    }

    /// Why no picture will come, when the backend has said so (no permission,
    /// no such camera). `None` does not promise one: not every backend reports.
    pub fn error(&self) -> Option<String> {
        self.shared.lock().error.clone()
    }
}

impl Drop for CameraSource {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(w) = self.worker.take() {
            // The backend exits within one frame interval of seeing `running`
            // clear, then closes the camera stream. Join so the device is fully
            // released before we return (e.g. before a re-open).
            let _ = w.join();
        }
    }
}

impl VideoSource for CameraSource {
    fn standard(&self) -> VideoStandard { self.standard }

    fn ready(&self) -> bool { self.shared.lock().frame_count > 0 }

    fn status(&self) -> String {
        let s = self.shared.lock();
        let res = match s.capture_res {
            Some((w, h)) => format!("{}×{}", w, h),
            None         => "pending".to_string(),
        };
        let (fw, fh) = self.size;
        format!("frames={} capture={} output={}×{} standard={:?}",
            s.frame_count, res, fw, fh * 2, self.standard)
    }

    fn next_field(&self) -> Field {
        let period     = self.standard.field_period();
        let (w, h)     = self.size;

        let (parity, pixels, due) = {
            let mut s = self.shared.lock();
            let due  = s.next_due;
            s.next_due = due + period;
            let parity = s.next_parity;
            s.next_parity = match parity {
                FieldParity::Even => FieldParity::Odd,
                FieldParity::Odd  => FieldParity::Even,
            };
            let pix = match parity {
                FieldParity::Even => s.even.clone(),
                FieldParity::Odd  => s.odd.clone(),
            };
            (parity, pix, due)
        };

        let now = Instant::now();
        if now < due {
            std::thread::sleep(due - now);
        } else if now > due + period * 4 {
            self.shared.lock().next_due = now + period;
        }

        let pixels = pixels.unwrap_or_else(|| self.black.clone());
        Field { parity, width: w, height: h, pixels }
    }
}

// ─── Shared helpers (used by both backends) ──────────────────────────────────

pub(crate) fn black_field(w: u32, h: u32) -> Arc<[u8]> {
    let mut buf = vec![0u8; (w * h * 2) as usize];
    fill_black(&mut buf);
    Arc::from(buf)
}

/// Black UYVY: neutral chroma and the lowest video luma, pixel by pixel.
fn fill_black(uyvy: &mut [u8]) {
    for p in uyvy.chunks_exact_mut(2) {
        p.copy_from_slice(&[128, 16]);
    }
}

/// One-pass area-averaging downscale + YUYV→UYVY reorder.
///
/// Input is standard YUYV (Y0 Cb Y1 Cr); output is canonical UYVY (U Y0 V Y1).
/// See the long comment in the original camera.rs for why U/V are read straight
/// without swapping.
#[cfg(test)]
pub(crate) fn downscale_yuyv_to_uyvy(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let mut dst = vec![0u8; (dw * dh * 2) as usize];
    downscale_yuyv_into_uyvy(src, sw, sh, dw, dh, &mut dst);
    dst
}

/// The same into `dst`, `dw`x`dh` UYVY.
fn downscale_yuyv_into_uyvy(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32, dst: &mut [u8]) {
    let dw_pairs = dw / 2;

    for dy in 0..dh {
        let sy0 = (dy * sh) / dh;
        let sy1 = (((dy + 1) * sh) / dh).max(sy0 + 1).min(sh);

        for dx_pair in 0..dw_pairs {
            let dx0 = dx_pair * 2;
            let sx0 = ((dx0 * sw) / dw) & !1;        // align to YUYV pair
            let sx2 = ((((dx0 + 2) * sw) / dw).max(sx0 + 2)).min(sw) & !1;

            let (mut y0_s, mut u_s, mut y1_s, mut v_s, mut n) = (0u32, 0u32, 0u32, 0u32, 0u32);

            for sy in sy0..sy1 {
                let row = (sy * sw * 2) as usize;
                let mut sx = sx0;
                while sx < sx2 {
                    let i = row + (sx as usize) * 2;
                    if i + 3 >= src.len() { break; }
                    y0_s += src[i    ] as u32; // Y0
                    u_s  += src[i + 1] as u32; // Cb (U) — standard YUYV
                    y1_s += src[i + 2] as u32; // Y1
                    v_s  += src[i + 3] as u32; // Cr (V) — standard YUYV
                    n += 1;
                    sx += 2;
                }
            }
            if n == 0 { n = 1; }

            let di = ((dy * dw + dx0) * 2) as usize;
            // To nearest: rounding down pulls neutral chroma below 128, which
            // tints dark areas green.
            let mean = |sum: u32| ((sum + n / 2) / n) as u8;
            dst[di    ] = mean(u_s);
            dst[di + 1] = mean(y0_s);
            dst[di + 2] = mean(v_s);
            dst[di + 3] = mean(y1_s);
        }
    }
}

/// Convert video-range UYVY from the BT.709 matrix to the BT.601 one, in place.
/// Grays stay as they are.
fn bt709_to_bt601(uyvy: &mut [u8]) {
    // 16.16 fixed point; 0 and 255 are sync codes in BT.601 video.
    let code = |v: i32| ((v + (1 << 15)) >> 16).clamp(1, 254) as u8;
    for p in uyvy.chunks_exact_mut(4) {
        let (u, v) = (p[0] as i32 - 128, p[2] as i32 - 128);
        let luma = 6508 * u + 12563 * v;
        p[0] = code((128 << 16) + 64871 * u - 7252 * v);
        p[1] = code(((p[1] as i32) << 16) + luma);
        p[2] = code((128 << 16) - 4748 * u + 64448 * v);
        p[3] = code(((p[3] as i32) << 16) + luma);
    }
}

/// Rate-limited reporting of frames the backend could not use, so a camera
/// that never delivers what it negotiated says so clearly once instead of
/// printing a line per frame or failing silently.
pub(crate) struct FrameReporter {
    negotiated: format::CaptureMode,
    bad_frames: u64,
    noted_size: Option<(u32, u32)>,
    noted_jpeg: bool,
}

impl FrameReporter {
    pub(crate) fn new(negotiated: format::CaptureMode) -> Self {
        Self { negotiated, bad_frames: 0, noted_size: None, noted_jpeg: false }
    }

    /// Report a frame that could not be used: the first, then every 300th
    /// (about ten seconds at 30 fps).
    pub(crate) fn bad_frame(&mut self, err: &format::FrameError) {
        if self.bad_frames % 300 == 0 {
            eprintln!("camera: dropping frame ({} so far): {} [negotiated {}]",
                self.bad_frames + 1, err, self.negotiated);
        }
        self.bad_frames += 1;
    }

    /// Note, once each, a frame size other than the negotiated one and JPEG
    /// data under an uncompressed label. Both frames are still used.
    pub(crate) fn good_frame(&mut self, f: &format::YuyvFrame) {
        let n = self.negotiated;
        if f.was_jpeg && !self.noted_jpeg {
            self.noted_jpeg = true;
            eprintln!("camera: frames labelled {} hold JPEG data; decoding them as MJPEG",
                n.format);
        }
        let size = (f.width, f.height);
        if size != (n.width & !1, n.height) && self.noted_size != Some(size) {
            self.noted_size = Some(size);
            eprintln!("camera: frames are {}×{}, not the negotiated {}×{}; scaling from \
                       the real size", f.width, f.height, n.width, n.height);
        }
    }
}

/// What a capture thread keeps from frame to frame, so that a camera that
/// does not change size allocates nothing after its first frame or two.
#[derive(Default)]
struct Publish {
    /// The downscaled picture, before it goes into the fields.
    picture: Vec<u8>,
    /// The fields published one frame before the current ones, to be written
    /// in place once no consumer holds them.
    spare: [Option<Arc<[u8]>>; 2],
}

thread_local! {
    // Per capture thread, so the backends need not carry it; it goes when
    // the thread does, with the camera.
    static PUBLISH: std::cell::RefCell<Publish> = Default::default();
}

/// A spare field of `len` bytes to write, if nobody else still holds it, or
/// a new one.
fn writable(spare: &mut Option<Arc<[u8]>>, len: usize) -> Arc<[u8]> {
    match spare.take() {
        Some(a) if a.len() == len && Arc::strong_count(&a) == 1 && Arc::weak_count(&a) == 0 => a,
        _ => Arc::from(vec![0u8; len]),
    }
}

/// Downscale a converted frame to VINO's size, split it into fields and
/// publish them.
pub(crate) fn publish_frame(shared: &Mutex<Shared>, f: &format::YuyvFrame,
                            frame_w: u32, frame_h: u32) -> u64 {
    let (fit, bt709, whole) = { let s = shared.lock(); (s.fit, s.bt709, s.whole.is_some()) };
    if whole {
        return whole::publish_yuyv(shared, &f.data, bt709 && !f.was_jpeg, f.width, f.height);
    }
    let (x, y, w, h) = fit.area(f.width, f.height, frame_w, frame_h);
    PUBLISH.with(|p| {
        let Publish { picture, spare } = &mut *p.borrow_mut();
        picture.resize((w * h * 2) as usize, 0);
        downscale_yuyv_into_uyvy(&f.data, f.width, f.height, w, h, picture);
        // JPEG was decoded to RGB and is BT.601 already.
        if bt709 && !f.was_jpeg {
            bt709_to_bt601(picture);
        }
        let len = (frame_w * (frame_h / 2) * 2) as usize;
        let mut fields = [writable(&mut spare[0], len), writable(&mut spare[1], len)];
        let [even, odd] = &mut fields;
        write_fields(picture, (x, y, w, h), frame_w, frame_h,
                     Arc::get_mut(even).unwrap(), Arc::get_mut(odd).unwrap());
        let [even, odd] = fields;
        let mut s = shared.lock();
        *spare = [s.even.replace(even), s.odd.replace(odd)];
        s.frame_count += 1;
        s.frame_count
    })
}

/// [`publish_frame`] for a picture of 0xAARRGGBB pixels.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn publish_argb(shared: &Mutex<Shared>, pixels: &[u32], w: u32, h: u32, frame_w: u32, frame_h: u32) -> u64 {
    if shared.lock().whole.is_some() {
        return whole::publish(shared, pixels, w, h);
    }
    publish_frame(shared, &format::argb_to_yuyv(pixels, w, h), frame_w, frame_h)
}

/// Put `picture`, which covers `area` (x, y, width, height) of a
/// `w`x`h` frame, into that frame's even (rows 0, 2, …) and odd (rows 1,
/// 3, …) fields, black around it.
fn write_fields(picture: &[u8], area: (u32, u32, u32, u32), w: u32, h: u32,
                even: &mut [u8], odd: &mut [u8]) {
    let (x, y, pw, ph) = area;
    let row_bytes = w as usize * 2;
    let (left, line) = (x as usize * 2, pw as usize * 2);
    for r in 0..h {
        let field = if r & 1 == 0 { &mut *even } else { &mut *odd };
        let row = &mut field[(r / 2) as usize * row_bytes..][..row_bytes];
        if (y..y + ph).contains(&r) {
            let from = (r - y) as usize * line;
            fill_black(&mut row[..left]);
            row[left..left + line].copy_from_slice(&picture[from..from + line]);
            fill_black(&mut row[left + line..]);
        } else {
            fill_black(row);
        }
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Opens the host's camera 0 and waits for live frames. Ignored by
    /// default: it needs a camera and, on macOS, camera permission for the
    /// process running the tests. Run it with
    /// `cargo test --lib live_host_camera -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn live_host_camera_delivers_frames() {
        let cam = CameraSource::new(VideoStandard::Ntsc).unwrap();
        let deadline = Instant::now() + std::time::Duration::from_secs(20);
        while cam.shared.lock().frame_count < 10 && cam.error().is_none() && Instant::now() < deadline {
            thread::sleep(std::time::Duration::from_millis(100));
        }
        eprintln!("camera status: {}", cam.status());
        if let Some(why) = cam.error() {
            panic!("the camera backend gave up: {why}");
        }
        if cam.shared.lock().frame_count < 10 {
            // The worker is stuck waiting for a frame and dropping would join
            // it forever (no permission, or the camera is in use).
            let status = cam.status();
            std::mem::forget(cam);
            panic!("no live frames: {status}");
        }
        let f = cam.next_field();
        assert_eq!(f.pixels.len(), (f.width * f.height * 2) as usize);
    }

    #[test]
    fn a_camera_is_found_by_its_name() {
        let all = ["FaceTime HD Camera", "Virtual Camera"].map(String::from);
        assert_eq!(number_in("virtual camera", &all), Ok(1));
        assert_eq!(number_in("OBS", &all).unwrap_err(), "no camera OBS; there are: 0 FaceTime HD Camera, 1 Virtual Camera");
        assert!(number_in("OBS", &[]).unwrap_err().ends_with("none"));
    }

    #[test]
    fn black_field_is_neutral_uyvy() {
        let b = black_field(2, 1);
        assert_eq!(&b[..], &[128, 16, 128, 16]);
    }

    /// 16:9 in a 4:3 frame takes three quarters of its lines, whatever the
    /// frame's own pixels are, and a narrow picture part of its width.
    #[test]
    fn a_letterboxed_picture_keeps_its_shape() {
        assert_eq!(Fit::Letterbox.area(3840, 2160, 720, 486), (0, 60, 720, 364));
        assert_eq!(Fit::Letterbox.area(1920, 1080, 768, 576), (0, 72, 768, 432));
        assert_eq!(Fit::Letterbox.area(1024, 768, 720, 486), (0, 0, 720, 486));
        assert_eq!(Fit::Letterbox.area(720, 1080, 640, 480), (160, 0, 320, 480));
        assert_eq!(Fit::Stretch.area(3840, 2160, 720, 486), (0, 0, 720, 486));
    }

    #[test]
    fn split_fields_partitions_rows_by_parity() {
        // Two-row frame, each row is 4 bytes (2 pixels UYVY).
        let frame = vec![
            0x01, 0x02, 0x03, 0x04,  // row 0 → even
            0x11, 0x12, 0x13, 0x14,  // row 1 → odd
        ];
        let (mut e, mut o) = ([0; 4], [0; 4]);
        write_fields(&frame, (0, 0, 2, 2), 2, 2, &mut e, &mut o);
        assert_eq!(e, [0x01, 0x02, 0x03, 0x04]);
        assert_eq!(o, [0x11, 0x12, 0x13, 0x14]);
    }

    /// A letterboxed picture has black rows above and below it and black
    /// columns beside it, in both fields.
    #[test]
    fn write_fields_frames_a_smaller_picture_in_black() {
        // A 2x2 picture in the middle of a 4x4 frame.
        let picture = [1, 2, 3, 4, 5, 6, 7, 8];
        let (mut e, mut o) = ([0; 16], [0; 16]);
        write_fields(&picture, (2, 2, 2, 2), 4, 4, &mut e, &mut o);
        let black = [128, 16].repeat(4);
        assert_eq!(e[..8], black[..]);
        assert_eq!(o[..8], black[..]);
        assert_eq!(e[8..], [128, 16, 128, 16, 1, 2, 3, 4]);
        assert_eq!(o[8..], [128, 16, 128, 16, 5, 6, 7, 8]);
    }

    /// Frames of an unchanged size are written into the fields of two frames
    /// before, once nobody holds them.
    #[test]
    fn publishing_reuses_fields_nobody_holds() {
        let shared = Mutex::new(Shared::empty(Fit::Stretch));
        let grey = [128, 128, 128, 128].repeat(2);
        let f = format::to_yuyv(format::PixelFormat::Yuyv, 2, 2, None, &grey).unwrap();
        // On a thread of its own, as a backend's, for a fresh scratch.
        thread::scope(|t| { t.spawn(|| {
            publish_frame(&shared, &f, 2, 2);
            let first = shared.lock().even.clone().unwrap();
            publish_frame(&shared, &f, 2, 2);
            publish_frame(&shared, &f, 2, 2);
            // Still held here, so not reused.
            assert!(!Arc::ptr_eq(&first, shared.lock().even.as_ref().unwrap()));
            let second = Arc::as_ptr(shared.lock().even.as_ref().unwrap());
            drop(first);
            publish_frame(&shared, &f, 2, 2);
            publish_frame(&shared, &f, 2, 2);
            assert_eq!(Arc::as_ptr(shared.lock().even.as_ref().unwrap()), second);
        }); });
    }

    #[test]
    fn downscale_byte_swap_is_correct_for_1to1_2x1() {
        // nokhwa delivers standard YUYV: Y0 Cb Y1 Cr (Cb/U at byte 1, Cr/V at
        // byte 3). The downscale function re-orders to canonical UYVY (U Y0 V Y1).
        // Input bytes (standard YUYV): Y0=0xA0 Cb=0x40 Y1=0xA1 Cr=0x80
        let src = vec![0xA0, 0x40, 0xA1, 0x80];
        let dst = downscale_yuyv_to_uyvy(&src, 2, 1, 2, 1);
        // Output UYVY: U(=Cb) Y0 V(=Cr) Y1
        assert_eq!(dst, vec![0x40, 0xA0, 0x80, 0xA1]);
    }

    #[test]
    fn downscale_averages_4x1_to_2x1() {
        // Two standard-YUYV pairs at 4×1 → one canonical-UYVY pair at 2×1,
        // averaged. Input byte order per pair: Y0 Cb Y1 Cr (Cb at 1, Cr at 3).
        let src = vec![
            0x10, 0x40, 0x20, 0x80,   // pair 0: Y0=0x10 Cb=0x40 Y1=0x20 Cr=0x80
            0x30, 0x60, 0x40, 0xA0,   // pair 1: Y0=0x30 Cb=0x60 Y1=0x40 Cr=0xA0
        ];
        let dst = downscale_yuyv_to_uyvy(&src, 4, 1, 2, 1);
        // Expected output pair has averaged channels (canonical UYVY):
        //   U  = (0x40 + 0x60) / 2 = 0x50
        //   Y0 = (0x10 + 0x30) / 2 = 0x20
        //   V  = (0x80 + 0xA0) / 2 = 0x90
        //   Y1 = (0x20 + 0x40) / 2 = 0x30
        assert_eq!(dst, vec![0x50, 0x20, 0x90, 0x30]);
    }

    /// Chroma a hair under neutral stays neutral, so black is not green.
    #[test]
    fn downscale_rounds_to_nearest() {
        let mut src = [18, 128, 19, 128].repeat(4);
        (src[1], src[3]) = (127, 127);
        assert_eq!(downscale_yuyv_to_uyvy(&src, 8, 1, 2, 1), [128, 18, 128, 19]);
    }

    /// The primaries at full level, as each standard codes them.
    #[test]
    fn bt709_colours_become_bt601() {
        for (name, [y, u, v], want) in [
            ("red", [63, 102, 240], [81, 90, 240]),
            ("green", [173, 42, 26], [145, 54, 34]),
            ("blue", [32, 240, 118], [41, 240, 110]),
            ("white", [235, 128, 128], [235, 128, 128]),
            ("black", [16, 128, 128], [16, 128, 128]),
        ] {
            let mut p = [u, y, v, y];
            bt709_to_bt601(&mut p);
            let [y, u, v] = want;
            for (got, want) in p.into_iter().zip([u, y, v, y]) {
                assert!(got.abs_diff(want) <= 1, "{name}: {p:?}, not {want}");
            }
        }
    }

    /// The conversion happens only for a camera that says it is BT.709.
    #[test]
    fn only_a_bt709_camera_is_converted() {
        for (bt709, luma) in [(false, 63), (true, 81)] {
            let shared = Mutex::new(Shared { bt709, ..Shared::empty(Fit::Stretch) });
            let red = [63, 102, 63, 240].repeat(2);
            let f = format::to_yuyv(format::PixelFormat::Yuyv, 2, 2, None, &red).unwrap();
            publish_frame(&shared, &f, 2, 2);
            let got = shared.lock().even.clone().unwrap()[1];
            assert!(got.abs_diff(luma) <= 1, "bt709 {bt709}: luma {got}");
        }
    }
}
