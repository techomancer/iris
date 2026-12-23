//! "Test Camera" support.
//!
//! Opens the host camera through the same [`iris::dev::camera::CameraSource`] the
//! VINO / IndyCam emulation uses, on a background thread, and parks the latest
//! frame (converted to RGBA) plus a status line for the GUI to display. This
//! gives the user — and an App Review tester — a way to confirm the host-camera
//! capability works (it triggers the macOS camera-permission prompt and shows a
//! live preview) without booting IRIX and configuring the VINO video source.
//!
//! Dropping `CameraTest` stops the worker, which drops the `CameraSource` and
//! releases the camera (indicator light off).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use parking_lot::Mutex;

use iris::dev::camera::CameraSource;
use iris::video_source::{Field, FieldParity, VideoSource, VideoStandard};

#[derive(Default)]
struct Shared {
    /// One-line capture status (frame count, capture resolution, …).
    status: String,
    /// Set if the camera could not be opened (permission denied / no device).
    error: Option<String>,
    /// Latest preview frame: (width, height, RGBA bytes).
    frame: Option<(u32, u32, Vec<u8>)>,
    /// Bumped on each new frame so the GUI can skip redundant texture uploads.
    seq: u64,
}

pub struct CameraTest {
    shared: Arc<Mutex<Shared>>,
    running: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl CameraTest {
    /// Start capturing from host camera `index` using `standard`'s field size.
    /// The worker runs `release` first, which lets go of the last test: a
    /// camera must be released before it is opened again, and that can take a
    /// second.
    pub fn start(standard: VideoStandard, index: u32, release: impl FnOnce() + Send + 'static) -> Self {
        let shared = Arc::new(Mutex::new(Shared {
            status: t!("camera-opening"),
            ..Shared::default()
        }));
        let running = Arc::new(AtomicBool::new(true));
        let s2 = shared.clone();
        let r2 = running.clone();

        let worker = std::thread::Builder::new()
            .name("iris-gui-camtest".into())
            .spawn(move || {
                release();
                let cam = match CameraSource::new_with_index(standard, index) {
                    Ok(c) => c,
                    Err(e) => {
                        s2.lock().error = Some(e);
                        return;
                    }
                };
                let mut weave = Weave::default();
                // next_field() paces itself to the field rate, so this loop
                // runs at ~50–60 Hz without a manual sleep.
                while r2.load(Ordering::Relaxed) {
                    let field = cam.next_field();
                    let status = cam.status();
                    let error = cam.error();
                    let mut g = s2.lock();
                    g.status = status;
                    g.frame = Some(weave.add(&field));
                    g.seq = g.seq.wrapping_add(1);
                    g.error = error.map(|e| t!("window-camera-error", error = e));
                }
                // `cam` drops here → camera stream closed, device released.
            })
            .expect("spawn camera-test worker");

        Self { shared, running, worker: Some(worker) }
    }

    /// Let the camera go. That joins its capture thread, which can take a
    /// second, so on a thread of its own: join it before opening one again.
    pub fn close(self) -> Option<JoinHandle<()>> {
        std::thread::Builder::new().name("iris-gui-camclose".into()).spawn(move || drop(self)).ok()
    }

    #[cfg(test)]
    pub(crate) fn nothing() -> Self {
        Self { shared: Default::default(), running: Default::default(), worker: None }
    }

    pub fn status(&self) -> String {
        self.shared.lock().status.clone()
    }

    pub fn error(&self) -> Option<String> {
        self.shared.lock().error.clone()
    }

    /// Return the latest frame if it is newer than `last_seq` (which is then
    /// advanced). `None` when there is nothing new to upload.
    pub fn take_new_frame(&self, last_seq: &mut u64) -> Option<(u32, u32, Vec<u8>)> {
        let g = self.shared.lock();
        if g.seq != *last_seq {
            *last_seq = g.seq;
            g.frame.clone()
        } else {
            None
        }
    }
}

impl Drop for CameraTest {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

/// The picture two fields make. VINO's camera delivers every other line at a
/// time: one field alone is half as high as the 4:3 picture.
#[derive(Default)]
struct Weave {
    size: (u32, u32),
    rgba: Vec<u8>,
}

impl Weave {
    /// Put `field`'s lines (packed UYVY 4:2:2, BT.601 limited range: each
    /// `U Y0 V Y1` is two pixels) among the other field's: the whole picture
    /// as width, height and RGBA8. The first field fills both.
    fn add(&mut self, field: &Field) -> (u32, u32, Vec<u8>) {
        let (w, h) = (field.width as usize, field.height as usize);
        let first = self.size != (field.width, field.height * 2);
        if first {
            self.size = (field.width, field.height * 2);
            self.rgba = vec![0; w * h * 2 * 4];
        }
        let odd = usize::from(field.parity == FieldParity::Odd);
        if w >= 2 {
            for (y, line) in field.pixels.chunks_exact(w * 2).take(h).enumerate() {
                let at = (y * 2 + odd) * w * 4;
                for (uyvy, out) in line.chunks_exact(4).zip(self.rgba[at..at + w * 4].chunks_exact_mut(8)) {
                    let (u, v) = (uyvy[0] as i32, uyvy[2] as i32);
                    let (a, b) = out.split_at_mut(4);
                    yuv_to_rgba(uyvy[1] as i32, u, v, a);
                    yuv_to_rgba(uyvy[3] as i32, u, v, b);
                }
                if first {
                    let other = (y * 2 + 1 - odd) * w * 4;
                    self.rgba.copy_within(at..at + w * 4, other);
                }
            }
        }
        (self.size.0, self.size.1, self.rgba.clone())
    }
}

#[inline]
fn yuv_to_rgba(y: i32, u: i32, v: i32, out: &mut [u8]) {
    let c = y - 16;
    let d = u - 128;
    let e = v - 128;
    let r = (298 * c + 409 * e + 128) >> 8;
    let g = (298 * c - 100 * d - 208 * e + 128) >> 8;
    let b = (298 * c + 516 * d + 128) >> 8;
    out[0] = r.clamp(0, 255) as u8;
    out[1] = g.clamp(0, 255) as u8;
    out[2] = b.clamp(0, 255) as u8;
    out[3] = 255;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_fields_weave_into_one_picture_twice_as_high() {
        // 2 x 2 fields of one grey each: the even one dark, the odd one light.
        let field = |parity, y: u8| Field { parity, width: 2, height: 2, pixels: Arc::from([128, y, 128, y].repeat(2)) };
        let line = |p: &[u8], y: usize| p[y * 8];
        let mut weave = Weave::default();
        let (w, h, p) = weave.add(&field(FieldParity::Even, 16));
        assert_eq!((w, h, p.len()), (2, 4, 2 * 4 * 4));
        assert!((0..4).all(|y| line(&p, y) == 0), "the first field fills both");
        let (_, _, p) = weave.add(&field(FieldParity::Odd, 235));
        assert_eq!([0, 1, 2, 3].map(|y| line(&p, y)), [0, 255, 0, 255]);
        // A standard's field is half its 4:3 picture.
        for s in [VideoStandard::Ntsc, VideoStandard::Pal] {
            let (w, h) = s.field_size();
            assert!((w as f32 / (h * 2) as f32 - 4.0 / 3.0).abs() < 0.03, "{w} x {h}");
        }
    }
}
