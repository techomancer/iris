//! The Android capture loop: Camera2, through the NDK's C interface
//! (`libcamera2ndk`, `libmediandk`).
//!
//! The frames stay on this side: Kotlin only asks for the permission and
//! reports how the device is held and whether IRIS is on screen
//! (`camera_handheld.rs`).
//!
//! Camera 0 is the front camera, as an IndyCam faces its user; 1 is the back
//! one, and any others (external ones on a Chromebook) follow.
//!
//! The worker owns the camera from opening to closing. The system's threads
//! only tell it that a frame waits or that the camera was lost. It lets go of
//! the camera while IRIS is off the screen or a later source in IRIS wants
//! it, and opens it again afterwards; a camera that could not be opened, or
//! was lost, is tried again once a second; one that another app has taken
//! only once it is free, or the two would take it from each other in turn.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use super::format::{self, CaptureMode, PixelFormat};
use super::handheld::{self, Claim, Permission, Plane};
use super::{publish_frame, FrameReporter, Shared};

/// How often the worker looks at whether to stop and at what the app reports.
const POLL: Duration = Duration::from_millis(100);
const RETRY: Duration = Duration::from_secs(1);
/// A camera that has given no frame for this long is opened anew.
const STALLED: Duration = Duration::from_secs(5);

// ─── The NDK, as far as it is used ───────────────────────────────────────────

mod sys {
    use super::*;

    #[repr(C)]
    pub struct IdList {
        pub count: c_int,
        pub ids:   *const *const c_char,
    }

    #[repr(C)]
    pub struct Entry {
        pub tag:   u32,
        pub kind:  u8,
        pub count: u32,
        pub data:  *const c_void,
    }

    /// `ACameraDevice_StateCallbacks`, with the member API 36 added: left null.
    #[repr(C)]
    pub struct DeviceCallbacks {
        pub context:      *mut c_void,
        pub disconnected: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
        pub error:        Option<unsafe extern "C" fn(*mut c_void, *mut c_void, c_int)>,
        pub priority:     *const c_void,
    }

    #[repr(C)]
    pub struct AvailabilityCallbacks {
        pub context:     *mut c_void,
        pub available:   Option<unsafe extern "C" fn(*mut c_void, *const c_char)>,
        pub unavailable: Option<unsafe extern "C" fn(*mut c_void, *const c_char)>,
    }

    #[repr(C)]
    pub struct SessionCallbacks {
        pub context: *mut c_void,
        pub closed:  Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
        pub ready:   Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
        pub active:  Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    }

    #[repr(C)]
    pub struct ImageListener {
        pub context:   *mut c_void,
        pub available: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    }

    pub const SENSOR_ORIENTATION: u32 = 0xe000e;
    pub const LENS_FACING: u32 = 0x80005;
    pub const STREAM_CONFIGURATIONS: u32 = 0xd000a;
    pub const TYPE_BYTE: u8 = 0;
    pub const TYPE_INT32: u8 = 1;
    pub const FACING_FRONT: u8 = 0;
    pub const FACING_BACK: u8 = 1;
    pub const TEMPLATE_PREVIEW: c_int = 1;
    pub const YUV_420_888: i32 = 0x23;

    pub const ERROR_PERMISSION_DENIED: c_int = -10013;
    pub const ERROR_CAMERA_DISABLED: c_int = -10012;
    pub const ERROR_MAX_CAMERA_IN_USE: c_int = -10011;
    pub const ERROR_CAMERA_IN_USE: c_int = -10010;

    #[link(name = "camera2ndk")]
    unsafe extern "C" {
        pub fn ACameraManager_create() -> *mut c_void;
        pub fn ACameraManager_delete(m: *mut c_void);
        pub fn ACameraManager_getCameraIdList(m: *mut c_void, list: *mut *mut IdList) -> c_int;
        pub fn ACameraManager_deleteCameraIdList(list: *mut IdList);
        pub fn ACameraManager_getCameraCharacteristics(m: *mut c_void, id: *const c_char, out: *mut *mut c_void) -> c_int;
        pub fn ACameraManager_registerAvailabilityCallback(m: *mut c_void, cb: *const AvailabilityCallbacks) -> c_int;
        pub fn ACameraManager_unregisterAvailabilityCallback(m: *mut c_void, cb: *const AvailabilityCallbacks) -> c_int;
        pub fn ACameraManager_openCamera(m: *mut c_void, id: *const c_char, cb: *mut DeviceCallbacks, out: *mut *mut c_void) -> c_int;
        pub fn ACameraMetadata_getConstEntry(m: *const c_void, tag: u32, out: *mut Entry) -> c_int;
        pub fn ACameraMetadata_free(m: *mut c_void);
        pub fn ACameraDevice_close(d: *mut c_void) -> c_int;
        pub fn ACameraDevice_createCaptureRequest(d: *const c_void, template: c_int, out: *mut *mut c_void) -> c_int;
        pub fn ACameraDevice_createCaptureSession(d: *mut c_void, outputs: *const c_void, cb: *const SessionCallbacks,
                                                  out: *mut *mut c_void) -> c_int;
        pub fn ACaptureRequest_addTarget(r: *mut c_void, target: *const c_void) -> c_int;
        pub fn ACaptureRequest_free(r: *mut c_void);
        pub fn ACameraOutputTarget_create(window: *mut c_void, out: *mut *mut c_void) -> c_int;
        pub fn ACameraOutputTarget_free(t: *mut c_void);
        pub fn ACaptureSessionOutputContainer_create(out: *mut *mut c_void) -> c_int;
        pub fn ACaptureSessionOutputContainer_free(c: *mut c_void);
        pub fn ACaptureSessionOutputContainer_add(c: *mut c_void, output: *const c_void) -> c_int;
        pub fn ACaptureSessionOutput_create(window: *mut c_void, out: *mut *mut c_void) -> c_int;
        pub fn ACaptureSessionOutput_free(o: *mut c_void);
        pub fn ACameraCaptureSession_setRepeatingRequest(s: *mut c_void, cb: *mut c_void, count: c_int,
                                                         requests: *mut *mut c_void, sequence: *mut c_int) -> c_int;
        pub fn ACameraCaptureSession_stopRepeating(s: *mut c_void) -> c_int;
        pub fn ACameraCaptureSession_close(s: *mut c_void);
    }

    #[link(name = "mediandk")]
    unsafe extern "C" {
        pub fn AImageReader_new(w: i32, h: i32, format: i32, images: i32, out: *mut *mut c_void) -> c_int;
        pub fn AImageReader_delete(r: *mut c_void);
        pub fn AImageReader_getWindow(r: *mut c_void, out: *mut *mut c_void) -> c_int;
        pub fn AImageReader_setImageListener(r: *mut c_void, l: *mut ImageListener) -> c_int;
        pub fn AImageReader_acquireLatestImage(r: *mut c_void, out: *mut *mut c_void) -> c_int;
        pub fn AImage_delete(i: *mut c_void);
        pub fn AImage_getWidth(i: *const c_void, out: *mut i32) -> c_int;
        pub fn AImage_getHeight(i: *const c_void, out: *mut i32) -> c_int;
        pub fn AImage_getPlanePixelStride(i: *const c_void, plane: c_int, out: *mut i32) -> c_int;
        pub fn AImage_getPlaneRowStride(i: *const c_void, plane: c_int, out: *mut i32) -> c_int;
        pub fn AImage_getPlaneData(i: *const c_void, plane: c_int, out: *mut *mut u8, len: *mut c_int) -> c_int;
    }
}

/// An NDK object, given back when dropped.
struct Owned(*mut c_void, unsafe fn(*mut c_void));

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: made by the call that pairs with this one, and not null.
        unsafe { (self.1)(self.0) }
    }
}

/// What the C call `f` puts in its out parameter, or the code it failed with.
fn made(free: unsafe fn(*mut c_void), f: impl FnOnce(*mut *mut c_void) -> c_int) -> Result<Owned, c_int> {
    let mut p = null_mut();
    match f(&mut p) {
        0 if !p.is_null() => Ok(Owned(p, free)),
        code => Err(code),
    }
}

fn done(code: c_int) -> Result<(), c_int> {
    if code == 0 { Ok(()) } else { Err(code) }
}

unsafe fn close_device(d: *mut c_void) {
    unsafe { sys::ACameraDevice_close(d) };
}

unsafe fn close_session(s: *mut c_void) {
    unsafe {
        sys::ACameraCaptureSession_stopRepeating(s);
        sys::ACameraCaptureSession_close(s);
    }
}

unsafe fn close_reader(r: *mut c_void) {
    unsafe {
        sys::AImageReader_setImageListener(r, null_mut());
        sys::AImageReader_delete(r);
    }
}

macro_rules! freed_by {
    ($($name:ident => $call:ident),* $(,)?) => {
        $(unsafe fn $name(p: *mut c_void) { unsafe { sys::$call(p) } })*
    };
}

freed_by! {
    free_manager => ACameraManager_delete,
    free_metadata => ACameraMetadata_free,
    free_request => ACaptureRequest_free,
    free_target => ACameraOutputTarget_free,
    free_outputs => ACaptureSessionOutputContainer_free,
    free_output => ACaptureSessionOutput_free,
    free_image => AImage_delete,
}

// ─── What the system's threads report ────────────────────────────────────────

struct Signal {
    /// The camera it is about.
    id:    CString,
    state: Mutex<News>,
    news:  Condvar,
}

#[derive(Default)]
struct News {
    frame: bool,
    lost:  Option<Lost>,
    /// Whether some app has the camera, once the system has said.
    busy:  Option<bool>,
}

/// Why there is no camera any more, or none yet.
struct Lost {
    why:   String,
    /// Another app has this camera: not to be tried again until it is free.
    taken: Option<CString>,
}

impl Lost {
    fn new(why: impl Into<String>) -> Self {
        Self { why: why.into(), taken: None }
    }
}

/// The cameras that are open, by the number their callbacks are given. The
/// NDK does not promise that none runs any more once a camera is closed, so
/// a callback gets a number to look up and never a pointer.
static OPEN: Mutex<Vec<(usize, Arc<Signal>)>> = Mutex::new(Vec::new());
static NEXT: AtomicUsize = AtomicUsize::new(1);

/// A new number for `camera`'s callbacks, and what they tell.
fn listen(camera: &CStr) -> (Listed, Arc<Signal>) {
    let number = NEXT.fetch_add(1, Ordering::Relaxed);
    let signal = Arc::new(Signal { id: camera.to_owned(), state: Default::default(), news: Condvar::new() });
    OPEN.lock().push((number, signal.clone()));
    (Listed(number), signal)
}

fn tell(context: *mut c_void, f: impl FnOnce(&Signal, &mut News)) {
    let signal = OPEN.lock().iter().find(|(n, _)| *n == context as usize).map(|(_, s)| s.clone());
    if let Some(s) = signal {
        f(&s, &mut s.state.lock());
        s.news.notify_one();
    }
}

unsafe extern "C" fn on_frame(context: *mut c_void, _reader: *mut c_void) {
    tell(context, |_, n| n.frame = true);
}

unsafe extern "C" fn on_disconnected(context: *mut c_void, _device: *mut c_void) {
    tell(context, |s, n| {
        n.lost = Some(Lost { why: "the camera is in use elsewhere, or was unplugged".into(), taken: Some(s.id.clone()) });
    });
}

unsafe extern "C" fn on_error(context: *mut c_void, _device: *mut c_void, code: c_int) {
    let taken = matches!(code, 1 | 2);
    let why = match code {
        1 | 2 => "the camera is in use elsewhere".to_string(),
        3 => "this device's administrator has turned the camera off".to_string(),
        n => format!("the camera stopped (error {n})"),
    };
    tell(context, |s, n| n.lost = Some(Lost { why, taken: taken.then(|| s.id.clone()) }));
}

/// Called for every camera there is, about each of them.
fn on_busy(context: *mut c_void, camera: *const c_char, busy: bool) {
    // SAFETY: the system's NUL-terminated id, for the length of the call.
    let camera = (!camera.is_null()).then(|| unsafe { CStr::from_ptr(camera) });
    tell(context, |s, n| {
        if camera == Some(&*s.id) {
            n.busy = Some(busy);
        }
    });
}

unsafe extern "C" fn on_available(context: *mut c_void, camera: *const c_char) {
    on_busy(context, camera, false);
}

unsafe extern "C" fn on_unavailable(context: *mut c_void, camera: *const c_char) {
    on_busy(context, camera, true);
}

unsafe extern "C" fn on_session(_context: *mut c_void, _session: *mut c_void) {}

struct Listed(usize);

impl Drop for Listed {
    fn drop(&mut self) {
        OPEN.lock().retain(|(n, _)| *n != self.0);
    }
}

/// Waits for a camera another app has taken.
struct Watch {
    manager:   Owned,
    callbacks: Box<sys::AvailabilityCallbacks>,
    _listed:   Listed,
    signal:    Arc<Signal>,
    since:     Instant,
}

impl Watch {
    fn new(camera: &CStr) -> Option<Self> {
        // SAFETY: a manager of its own, which the callbacks are taken from
        // again before it goes.
        let manager = unsafe { sys::ACameraManager_create() };
        if manager.is_null() {
            return None;
        }
        let manager = Owned(manager, free_manager);
        let (listed, signal) = listen(camera);
        let callbacks = Box::new(sys::AvailabilityCallbacks {
            context: listed.0 as *mut c_void,
            available: Some(on_available),
            unavailable: Some(on_unavailable),
        });
        done(unsafe { sys::ACameraManager_registerAvailabilityCallback(manager.0, &*callbacks) }).ok()?;
        Some(Self { manager, callbacks, _listed: listed, signal, since: Instant::now() })
    }

    /// The system says at once how things stand; a camera it says nothing of
    /// (unplugged) is worth another try after a while.
    fn busy(&self) -> bool {
        self.signal.state.lock().busy.unwrap_or(self.since.elapsed() < STALLED)
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        unsafe { sys::ACameraManager_unregisterAvailabilityCallback(self.manager.0, &*self.callbacks) };
    }
}

// ─── The cameras ─────────────────────────────────────────────────────────────

struct Info {
    id:     CString,
    facing: u8,
    sensor: i32,
    modes:  Vec<CaptureMode>,
}

/// One camera's fixed values: how it faces, how it is mounted and the sizes
/// it gives 4:2:0 frames in.
fn describe(manager: &Owned, id: &CStr) -> Option<Info> {
    // SAFETY: a live manager and a NUL-terminated id.
    let meta = made(free_metadata, |out| unsafe {
        sys::ACameraManager_getCameraCharacteristics(manager.0, id.as_ptr(), out)
    }).ok()?;
    let entry = |tag: u32, kind: u8| {
        let mut e = sys::Entry { tag: 0, kind: 0, count: 0, data: null() };
        let ok = unsafe { sys::ACameraMetadata_getConstEntry(meta.0, tag, &mut e) } == 0;
        (ok && e.kind == kind && e.count > 0 && !e.data.is_null()).then_some(e)
    };
    // SAFETY: an entry of int32 values holds `count` of them, and a byte one
    // at least one byte; `meta` keeps them.
    let ints = |tag| entry(tag, sys::TYPE_INT32)
        .map(|e| unsafe { std::slice::from_raw_parts(e.data as *const i32, e.count as usize) }.to_vec());
    let facing = entry(sys::LENS_FACING, sys::TYPE_BYTE).map(|e| unsafe { *(e.data as *const u8) });
    let modes = ints(sys::STREAM_CONFIGURATIONS)?
        .chunks_exact(4)
        // Format, width, height, and whether it is an input.
        .filter(|c| c[0] == sys::YUV_420_888 && c[3] == 0 && c[1] > 0 && c[2] > 0)
        .map(|c| CaptureMode::new(PixelFormat::Nv12, c[1] as u32, c[2] as u32, 0))
        .collect();
    Some(Info {
        id: id.to_owned(),
        facing: facing.unwrap_or(2),
        sensor: ints(sys::SENSOR_ORIENTATION).map_or(0, |v| v[0]),
        modes,
    })
}

/// The cameras in the order the camera index counts them: the first front
/// one, the first back one, then the rest (a phone's extra lenses, external
/// ones).
fn cameras(manager: &Owned) -> Result<Vec<Info>, c_int> {
    let mut list: *mut sys::IdList = null_mut();
    done(unsafe { sys::ACameraManager_getCameraIdList(manager.0, &mut list) })?;
    if list.is_null() {
        return Ok(Vec::new());
    }
    // SAFETY: a list the call above made: `count` NUL-terminated ids.
    let mut found: Vec<Info> = unsafe {
        let l = &*list;
        let ids = if l.count > 0 && !l.ids.is_null() { std::slice::from_raw_parts(l.ids, l.count as usize) } else { &[] };
        ids.iter().filter_map(|id| describe(manager, CStr::from_ptr(*id))).collect()
    };
    unsafe { sys::ACameraManager_deleteCameraIdList(list) };
    let mut ordered = Vec::new();
    for facing in [sys::FACING_FRONT, sys::FACING_BACK] {
        if let Some(i) = found.iter().position(|c| c.facing == facing) {
            ordered.push(found.remove(i));
        }
    }
    ordered.append(&mut found);
    Ok(ordered)
}

fn why(code: c_int) -> String {
    match code {
        sys::ERROR_PERMISSION_DENIED => REFUSED.into(),
        sys::ERROR_CAMERA_IN_USE | sys::ERROR_MAX_CAMERA_IN_USE => "the camera is in use elsewhere".into(),
        sys::ERROR_CAMERA_DISABLED => "this device does not let IRIS use the camera now".into(),
        n => format!("could not open the camera (error {n})"),
    }
}

const REFUSED: &str = "IRIS is not allowed to use the camera (Settings > Apps > IRIS > Permissions)";

/// A camera delivering frames. The members are closed in this order.
struct Camera {
    _session: Owned,
    _request: Owned,
    _target:  Owned,
    _outputs: Owned,
    _output:  Owned,
    _device:  Owned,
    reader:   Owned,
    _manager: Owned,
    _listed:  Listed,
    signal:   Arc<Signal>,
    mode:     CaptureMode,
    sensor:   i32,
    facing:   u8,
    last:     Instant,
}

enum Got {
    Frame,
    Nothing,
    Lost(Lost),
}

impl Camera {
    fn open(index: u32) -> Result<Self, Lost> {
        let failed = |code| Lost::new(why(code));
        // SAFETY, for every call here: each object comes from the call that
        // makes it and is dropped after what was made from it.
        let manager = unsafe { sys::ACameraManager_create() };
        if manager.is_null() {
            return Err(Lost::new("this device has no camera"));
        }
        let manager = Owned(manager, free_manager);
        let mut list = cameras(&manager).map_err(failed)?;
        let count = list.len();
        if count == 0 {
            return Err(Lost::new("this device has no camera"));
        }
        if index as usize >= count {
            return Err(Lost::new(format!("no camera {index}: this device has cameras 0 to {} (0 is the front one)", count - 1)));
        }
        let info = list.swap_remove(index as usize);
        // VGA where there is a choice: 4:3 like VINO's field, and the least to
        // scale down. Another 4:3 size before a wide one.
        let square: Vec<CaptureMode> = info.modes.iter().copied().filter(|m| m.width * 3 == m.height * 4).collect();
        let mode = format::choose_mode(if square.is_empty() { &info.modes } else { &square }, 640, 480)
            .ok_or_else(|| Lost::new("the camera offers no picture IRIS can use"))?;

        let (listed, signal) = listen(&info.id);
        let context = listed.0 as *mut c_void;

        let reader = made(close_reader, |out| unsafe {
            sys::AImageReader_new(mode.width as i32, mode.height as i32, sys::YUV_420_888, 3, out)
        }).map_err(failed)?;
        let mut listener = sys::ImageListener { context, available: Some(on_frame) };
        done(unsafe { sys::AImageReader_setImageListener(reader.0, &mut listener) }).map_err(failed)?;
        // The reader's own: not ours to give back.
        let mut window = null_mut();
        done(unsafe { sys::AImageReader_getWindow(reader.0, &mut window) }).map_err(failed)?;

        let mut told = sys::DeviceCallbacks {
            context,
            disconnected: Some(on_disconnected),
            error: Some(on_error),
            priority: null(),
        };
        let device = made(close_device, |out| unsafe {
            sys::ACameraManager_openCamera(manager.0, info.id.as_ptr(), &mut told, out)
        }).map_err(|code| Lost { why: why(code), taken: (code == sys::ERROR_CAMERA_IN_USE).then(|| info.id.clone()) })?;
        let output = made(free_output, |out| unsafe { sys::ACaptureSessionOutput_create(window, out) }).map_err(failed)?;
        let outputs = made(free_outputs, |out| unsafe { sys::ACaptureSessionOutputContainer_create(out) }).map_err(failed)?;
        done(unsafe { sys::ACaptureSessionOutputContainer_add(outputs.0, output.0) }).map_err(failed)?;
        let target = made(free_target, |out| unsafe { sys::ACameraOutputTarget_create(window, out) }).map_err(failed)?;
        let request = made(free_request, |out| unsafe {
            sys::ACameraDevice_createCaptureRequest(device.0, sys::TEMPLATE_PREVIEW, out)
        }).map_err(failed)?;
        done(unsafe { sys::ACaptureRequest_addTarget(request.0, target.0) }).map_err(failed)?;
        let states = sys::SessionCallbacks {
            context,
            closed: Some(on_session),
            ready: Some(on_session),
            active: Some(on_session),
        };
        let session = made(close_session, |out| unsafe {
            sys::ACameraDevice_createCaptureSession(device.0, outputs.0, &states, out)
        }).map_err(failed)?;
        let mut requests = [request.0];
        done(unsafe {
            sys::ACameraCaptureSession_setRepeatingRequest(session.0, null_mut(), 1, requests.as_mut_ptr(), null_mut())
        }).map_err(failed)?;
        eprintln!("camera: streaming camera {index} ({}, sensor at {}°) at {mode}",
            info.id.to_string_lossy(), info.sensor);
        Ok(Self {
            _session: session, _request: request, _target: target, _outputs: outputs, _output: output, _device: device,
            reader, _manager: manager, _listed: listed, signal, mode, sensor: info.sensor,
            facing: info.facing, last: Instant::now(),
        })
    }

    /// Wait up to [`POLL`] for a frame.
    fn wait(&mut self) -> Got {
        let mut n = self.signal.state.lock();
        if !n.frame && n.lost.is_none() {
            self.signal.news.wait_for(&mut n, POLL);
        }
        if let Some(lost) = n.lost.take() {
            return Got::Lost(lost);
        }
        if std::mem::take(&mut n.frame) {
            self.last = Instant::now();
            return Got::Frame;
        }
        if self.last.elapsed() > STALLED { Got::Lost(Lost::new("the camera gives no picture")) } else { Got::Nothing }
    }

    /// The latest frame, upright and cut to the middle 4:3, for VINO.
    fn take(&self, shared: &Mutex<Shared>, frame_w: u32, frame_h: u32, report: &mut FrameReporter) {
        // SAFETY: the reader is alive; the image is given back on return.
        let Ok(image) = made(free_image, |out| unsafe { sys::AImageReader_acquireLatestImage(self.reader.0, out) }) else {
            return;
        };
        let bad = format::FrameError::BadSize { format: PixelFormat::Nv12, width: self.mode.width, height: self.mode.height };
        let number = |f: unsafe extern "C" fn(*const c_void, *mut i32) -> c_int| {
            let mut n = 0;
            (unsafe { f(image.0, &mut n) } == 0 && n > 0).then_some(n as usize)
        };
        let plane = |i: c_int| {
            let (mut data, mut len, mut row, mut pixel) = (null_mut(), 0, 0, 0);
            // SAFETY: the image is ours until `image` drops, and a plane's data
            // is `len` bytes.
            unsafe {
                let ok = sys::AImage_getPlaneData(image.0, i, &mut data, &mut len) == 0
                    && sys::AImage_getPlaneRowStride(image.0, i, &mut row) == 0
                    && sys::AImage_getPlanePixelStride(image.0, i, &mut pixel) == 0;
                (ok && !data.is_null() && len > 0 && row > 0 && pixel > 0).then(|| Plane {
                    data: std::slice::from_raw_parts(data, len as usize), row: row as usize, pixel: pixel as usize,
                })
            }
        };
        // One that is not part of the device does not turn with it.
        let held = if matches!(self.facing, sys::FACING_FRONT | sys::FACING_BACK) { handheld::turn() } else { 0 };
        let turn = handheld::upright(self.sensor, held, self.facing == sys::FACING_FRONT);
        let cut = (|| {
            let (w, h) = (number(sys::AImage_getWidth)?, number(sys::AImage_getHeight)?);
            let (nv12, w, h) = handheld::turned_nv12(plane(0)?, plane(1)?, plane(2)?, w, h, turn)?;
            let (w, h) = (w as usize, h as usize);
            let (y, uv) = nv12.split_at(w * h);
            format::nv12_middle_4x3(y, w, uv, w, w, h)
        })();
        let Some((data, w, h)) = cut else { return report.bad_frame(&bad) };
        match format::to_yuyv(PixelFormat::Nv12, w, h, None, &data) {
            Ok(f) => {
                if publish_frame(shared, &f, frame_w, frame_h) == 1 {
                    eprintln!("camera: first frame received (turned {turn}°, the middle {w}×{h} kept): capture is live");
                }
            }
            Err(e) => report.bad_frame(&e),
        };
    }
}

// ─── The loop ────────────────────────────────────────────────────────────────

/// Say why there is no picture, or that there is one again.
fn say(shared: &Mutex<Shared>, why: Option<&str>) {
    let mut s = shared.lock();
    if s.error.as_deref() != why {
        match why {
            Some(w) => eprintln!("camera: {w}"),
            None => eprintln!("camera: capturing again"),
        }
        s.error = why.map(str::to_string);
    }
}

pub(super) fn capture_loop(shared: Arc<Mutex<Shared>>, frame_w: u32, frame_h: u32,
                           camera_index: u32, running: Arc<AtomicBool>) {
    let claim = Claim::new();
    let mut camera: Option<Camera> = None;
    let mut report = None;
    let mut retry = Instant::now();
    // While another app has the camera.
    let mut watch: Option<Watch> = None;
    while running.load(Ordering::Relaxed) {
        let obstacle = match handheld::permission() {
            // The user is being asked, for as long as they like.
            Permission::Unknown => Some(None),
            Permission::Refused => Some(Some(REFUSED)),
            Permission::Allowed if handheld::off_screen() => Some(Some("IRIS is not on the screen")),
            Permission::Allowed if !claim.is_latest() => Some(Some("something else in IRIS shows the camera")),
            Permission::Allowed => None,
        };
        if let Some(why) = obstacle {
            camera = None;
            watch = None;
            claim.release();
            if why.is_some() {
                say(&shared, why);
            }
            retry = Instant::now();
            thread::sleep(POLL);
            continue;
        }
        let Some(open) = &mut camera else {
            if Instant::now() < retry || watch.as_ref().is_some_and(Watch::busy) || !claim.hold() {
                thread::sleep(POLL);
                continue;
            }
            watch = None;
            match Camera::open(camera_index) {
                Ok(c) => {
                    shared.lock().capture_res = Some((c.mode.width, c.mode.height));
                    report = Some(FrameReporter::new(c.mode));
                    camera = Some(c);
                }
                Err(lost) => {
                    claim.release();
                    say(&shared, Some(&lost.why));
                    watch = lost.taken.and_then(|id| Watch::new(&id));
                    retry = Instant::now() + RETRY;
                }
            }
            continue;
        };
        match open.wait() {
            Got::Frame => {
                if let Some(r) = &mut report {
                    open.take(&shared, frame_w, frame_h, r);
                }
                say(&shared, None);
            }
            Got::Nothing => {}
            Got::Lost(lost) => {
                camera = None;
                claim.release();
                say(&shared, Some(&lost.why));
                watch = lost.taken.and_then(|id| Watch::new(&id));
                retry = Instant::now() + RETRY;
            }
        }
    }
    // Closed before the claim ends, or the next source would find it in use.
    drop(camera);
}
