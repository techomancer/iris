//! What the camera of a device that is held, and shared with other apps,
//! needs besides its frames: leave to use it, whether the app is on screen,
//! and which way up the device is.
//!
//! On Android only the app itself can ask for the permission or be told how
//! the device is turned, so the app reports them here and the capture loop
//! (`camera_ndk.rs`) reads them. Nothing here is Android's own, so it builds
//! and is tested everywhere.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::Arc;

use parking_lot::Mutex;

/// Whether the app may use the camera, as far as is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Permission {
    /// Nobody has asked since the camera was last wanted.
    Unknown,
    Allowed,
    Refused,
}

static PERMISSION: AtomicU8 = AtomicU8::new(0);
/// A capture loop waits for the permission and the app has not heard yet.
static WANTED: AtomicBool = AtomicBool::new(false);
static OFF_SCREEN: AtomicBool = AtomicBool::new(false);
/// Quarter turns the device is held at, clockwise from its natural position.
static QUARTERS: AtomicU32 = AtomicU32::new(0);

type Waker = Arc<dyn Fn() + Send + Sync>;
static WAKER: Mutex<Option<Waker>> = Mutex::new(None);

/// The sources that want the camera, the latest last. A device has one camera
/// to give at a time: the latest gets it (Camera Test over a running
/// machine), and the one before has it back afterwards.
static CLAIMS: Mutex<Claims> = Mutex::new(Claims { next: 1, waiting: Vec::new(), holder: None });

struct Claims {
    next: u64,
    waiting: Vec<u64>,
    holder: Option<u64>,
}

// ─── What the app reports ────────────────────────────────────────────────────

/// `f` runs, on any thread, when the app should look at
/// [`take_permission_wanted`] and [`in_use`] again.
pub fn set_waker(f: Waker) {
    *WAKER.lock() = Some(f);
}

/// Whether a camera waits for the user's permission. True once per request:
/// the app then asks the system and answers with [`set_permission`].
pub fn take_permission_wanted() -> bool {
    WANTED.swap(false, Ordering::AcqRel)
}

pub fn set_permission(allowed: bool) {
    PERMISSION.store(if allowed { 1 } else { 2 }, Ordering::Release);
}

/// The app left the screen, or came back. A camera is let go of meanwhile.
pub fn set_off_screen(off: bool) {
    OFF_SCREEN.store(off, Ordering::Release);
}

/// The device is held `degrees` clockwise from its natural position.
pub fn set_turn(degrees: i32) {
    QUARTERS.store(settled(QUARTERS.load(Ordering::Relaxed), degrees), Ordering::Relaxed);
}

/// Whether anything wants the camera: only then is the turn worth measuring.
pub fn in_use() -> bool {
    !CLAIMS.lock().waiting.is_empty()
}

// ─── What the capture loop asks ──────────────────────────────────────────────

pub(crate) fn permission() -> Permission {
    match PERMISSION.load(Ordering::Acquire) {
        1 => Permission::Allowed,
        2 => Permission::Refused,
        _ => Permission::Unknown,
    }
}

pub(crate) fn off_screen() -> bool {
    OFF_SCREEN.load(Ordering::Acquire)
}

pub(crate) fn turn() -> u32 {
    QUARTERS.load(Ordering::Relaxed) * 90
}

fn wake() {
    let waker = WAKER.lock().clone();
    if let Some(f) = waker {
        f();
    }
}

/// One source's wish for the camera, from its start to its end.
pub(crate) struct Claim(u64);

impl Claim {
    /// Asks the app for the permission too, unless it is known to be given: a
    /// refusal holds until the camera is wanted again.
    pub(crate) fn new() -> Self {
        let id = {
            let mut c = CLAIMS.lock();
            let id = c.next;
            c.next += 1;
            c.waiting.push(id);
            id
        };
        if permission() != Permission::Allowed {
            PERMISSION.store(0, Ordering::Release);
            WANTED.store(true, Ordering::Release);
        }
        wake();
        Self(id)
    }

    /// Whether no later source wants the camera.
    pub(crate) fn is_latest(&self) -> bool {
        CLAIMS.lock().waiting.last() == Some(&self.0)
    }

    /// Take the camera, once whoever had it has let go.
    pub(crate) fn hold(&self) -> bool {
        let mut c = CLAIMS.lock();
        if c.holder.is_none() {
            c.holder = Some(self.0);
        }
        c.holder == Some(self.0)
    }

    /// The camera is closed.
    pub(crate) fn release(&self) {
        let mut c = CLAIMS.lock();
        if c.holder == Some(self.0) {
            c.holder = None;
        }
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        self.release();
        CLAIMS.lock().waiting.retain(|id| *id != self.0);
        wake();
    }
}

// ─── Which way up ────────────────────────────────────────────────────────────

/// The quarter turn `degrees` stands for, staying with `now` until the device
/// is clearly past halfway to the next, so that the picture does not flip to
/// and fro when it is held at a slant.
fn settled(now: u32, degrees: i32) -> u32 {
    let degrees = degrees.rem_euclid(360);
    let off = (degrees - now as i32 * 90).rem_euclid(360);
    if off.min(360 - off) <= 55 { now } else { ((degrees + 45) / 90 % 4) as u32 }
}

/// How far clockwise a frame must be turned to be upright. `sensor` is the
/// clockwise angle that levels it with the device in its natural position,
/// `device` how far clockwise the device is turned from that. A front camera
/// looks the other way, so it sees the device turn anticlockwise.
pub(crate) fn upright(sensor: i32, device: u32, front: bool) -> u32 {
    let device = if front { -(device as i32) } else { device as i32 };
    (sensor + device).rem_euclid(360) as u32 / 90 * 90
}

/// One plane of a 4:2:0 frame: its bytes, the bytes from one row to the next
/// and from one sample to the next (2 where Cb and Cr are interleaved).
#[derive(Clone, Copy)]
pub(crate) struct Plane<'a> {
    pub data:  &'a [u8],
    pub row:   usize,
    pub pixel: usize,
}

/// A full-range `w`×`h` 4:2:0 frame as tightly packed video-range NV12,
/// turned clockwise by `turn` (0, 90, 180 or 270), and its new size. Android's
/// cameras give full range (JFIF); what goes to VINO is BT.601's video range.
/// `None` for an odd size, or planes shorter than the size says.
#[cfg_attr(not(any(target_os = "android", test)), allow(dead_code))]
pub(crate) fn turned_nv12(y: Plane, u: Plane, v: Plane, w: usize, h: usize, turn: u32)
    -> Option<(Vec<u8>, u32, u32)>
{
    if w == 0 || h == 0 || w % 2 != 0 || h % 2 != 0 {
        return None;
    }
    let (ow, oh) = if turn % 180 == 0 { (w, h) } else { (h, w) };
    let mut out = vec![0u8; ow * oh * 3 / 2];
    let (luma, chroma) = out.split_at_mut(ow * oh);
    turn_plane(y, w, h, turn, luma, 1, |c| (16 + (c as u32 * 219 + 127) / 255) as u8)?;
    let narrow = |c: u8| (128 + ((c as i32 - 128) * 224 + 127).div_euclid(255)).clamp(16, 240) as u8;
    turn_plane(u, w / 2, h / 2, turn, chroma, 2, narrow)?;
    turn_plane(v, w / 2, h / 2, turn, &mut chroma[1..], 2, narrow)?;
    Some((out, ow as u32, oh as u32))
}

/// Turn one `w`×`h` plane into every `step`th byte of `out`, through `level`.
#[cfg_attr(not(any(target_os = "android", test)), allow(dead_code))]
fn turn_plane(p: Plane, w: usize, h: usize, turn: u32, out: &mut [u8], step: usize,
              level: impl Fn(u8) -> u8) -> Option<()> {
    if p.pixel == 0 || p.row < (w - 1) * p.pixel + 1 || p.data.len() < p.row * (h - 1) + (w - 1) * p.pixel + 1 {
        return None;
    }
    let levels: [u8; 256] = std::array::from_fn(|c| level(c as u8));
    let (row, pixel) = (p.row as isize, p.pixel as isize);
    let (right, down) = ((w as isize - 1) * pixel, (h as isize - 1) * row);
    // Where the turned picture's first sample is, and the way to the next one
    // along its row and down its column.
    let (start, along, below, ow, oh) = match turn {
        0 => (0, pixel, row, w, h),
        90 => (down, -row, pixel, h, w),
        180 => (down + right, -pixel, -row, w, h),
        270 => (right, row, -pixel, h, w),
        _ => return None,
    };
    let mut to = out.iter_mut().step_by(step);
    for oy in 0..oh as isize {
        let mut at = start + oy * below;
        for (_, o) in (0..ow).zip(&mut to) {
            *o = levels[p.data[at as usize] as usize];
            at += along;
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Android's own rule (CaptureRequest.JPEG_ORIENTATION), for the usual
    /// sensors: 90 behind the screen, 270 beside it.
    #[test]
    fn a_frame_is_levelled_for_the_way_the_device_is_held() {
        assert_eq!([0, 90, 180, 270].map(|d| upright(90, d, false)), [90, 180, 270, 0]);
        assert_eq!([0, 90, 180, 270].map(|d| upright(270, d, true)), [270, 180, 90, 0]);
        // A tablet whose natural position is landscape.
        assert_eq!(upright(0, 270, false), 270);
        assert_eq!(upright(0, 270, true), 90);
    }

    #[test]
    fn a_slant_does_not_flip_the_picture() {
        assert_eq!(settled(0, 50), 0);
        assert_eq!(settled(0, 60), 1);
        assert_eq!(settled(1, 40), 1);
        assert_eq!(settled(1, 30), 0);
        assert_eq!(settled(0, 310), 0);
        assert_eq!(settled(0, 300), 3);
        assert_eq!(settled(3, 359), 0);
        assert_eq!(settled(0, 180), 2);
    }

    /// A 4×2 frame of full-range black, but for one white corner whose block
    /// is red, with padded rows and interleaved chroma.
    #[test]
    fn a_turned_frame_moves_its_corner_and_its_colour() {
        let mut y = vec![0u8; 6 + 4];
        y[3] = 255; // top right
        let uv = [128, 128, 100, 255];
        let (py, pu, pv) = (
            Plane { data: &y, row: 6, pixel: 1 },
            Plane { data: &uv[..3], row: 4, pixel: 2 },
            Plane { data: &uv[1..], row: 4, pixel: 2 },
        );
        let turned = |t| turned_nv12(py, pu, pv, 4, 2, t).unwrap();
        for (t, size, corner, block) in [(0, (4, 2), 3, 1), (90, (2, 4), 7, 1), (180, (4, 2), 4, 0), (270, (2, 4), 0, 0)] {
            let (d, w, h) = turned(t);
            assert_eq!((w, h, d.len()), (size.0, size.1, 12), "{t}");
            for (i, l) in d[..8].iter().enumerate() {
                assert_eq!(*l, if i == corner { 235 } else { 16 }, "{t}: {d:?}");
            }
            for (i, c) in d[8..].chunks(2).enumerate() {
                assert_eq!(c, if i == block { [103, 240] } else { [128, 128] }, "{t}: {d:?}");
            }
        }
        // Rounded to the nearest: a step either side of neutral stays one, or
        // greys would lean to green.
        let near = [127, 129, 128, 128];
        let (nu, nv) = (Plane { data: &near[..3], ..pu }, Plane { data: &near[1..], ..pv });
        assert_eq!(turned_nv12(py, nu, nv, 4, 2, 0).unwrap().0[8..], [127, 129, 128, 128]);
        // Planes that end early, or a size that is not even, are refused.
        assert!(turned_nv12(Plane { data: &y[..9], ..py }, pu, pv, 4, 2, 0).is_none());
        assert!(turned_nv12(py, pu, pv, 3, 2, 0).is_none());
    }

    /// The one test of the state the whole process shares.
    #[test]
    fn the_latest_source_has_the_camera_and_the_one_before_has_it_back() {
        assert!(!in_use());
        let machine = Claim::new();
        assert!(in_use() && take_permission_wanted() && !take_permission_wanted());
        set_permission(false);
        assert_eq!(permission(), Permission::Refused);
        assert!(machine.is_latest() && machine.hold());
        // A second source asks again, and waits for the first to let go.
        let test = Claim::new();
        assert!(take_permission_wanted());
        assert_eq!(permission(), Permission::Unknown);
        assert!(!machine.is_latest() && !test.hold());
        machine.release();
        assert!(test.hold() && !machine.hold());
        drop(test);
        assert!(machine.is_latest() && machine.hold());
        // Once allowed, nobody is asked again.
        set_permission(true);
        let again = Claim::new();
        assert!(!take_permission_wanted());
        drop((again, machine));
        assert!(!in_use());
        PERMISSION.store(0, Ordering::Release);
    }
}
