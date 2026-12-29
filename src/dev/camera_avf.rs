//! The iPad and iPhone capture loop: AVFoundation through the objc2 bindings.
//!
//! nokhwa's AVFoundation backend is built on the Mac's Cocoa bindings and does
//! not compile for iOS, so this one talks to AVFoundation itself. `--cfg
//! iris_camera_avf` builds it on a Mac in nokhwa's place, to test it against a
//! real camera (the iOS simulator has none).
//!
//! On a Mac it otherwise takes over the cameras nokhwa cannot read, virtual
//! ones that have only BGRA among them. Those are not held in a hand: the
//! whole picture is kept, as `fit` says, in the size the camera gives.
//! nokhwa finds and numbers them; this file is given a camera's unique ID.
//!
//! Camera 0 is the front camera, as an IndyCam faces its user; 1 is the back
//! one, and cameras that are neither (external ones on an iPad) follow.
//!
//! A phone is held any way up and its sensor is a landscape one, so the
//! frames are turned level with the horizon (the system's rotation
//! coordinator says by how much, and turns them itself) and the middle 4:3 of
//! each is kept: a portrait frame would otherwise be squeezed into VINO's
//! landscape field.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Duration;

use block2::RcBlock;
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{define_class, msg_send, AllocAnyThread, DefinedClass};
use objc2_av_foundation::{
    AVAuthorizationStatus, AVCaptureConnection, AVCaptureDevice,
    AVCaptureDeviceInput, AVCaptureDeviceRotationCoordinator, AVCaptureOutput,
    AVCaptureSession, AVCaptureSessionPreset640x480, AVCaptureVideoDataOutput,
    AVCaptureVideoDataOutputSampleBufferDelegate, AVMediaTypeVideo,
};
use objc2_core_media::CMSampleBuffer;
use objc2_core_video::{
    kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_32BGRA, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, CVPixelBufferGetBaseAddress, CVPixelBufferGetBaseAddressOfPlane,
    CVPixelBufferGetBytesPerRow, CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferGetHeight, CVPixelBufferGetHeightOfPlane,
    CVPixelBufferGetPixelFormatType,
    CVPixelBufferGetPlaneCount, CVPixelBufferGetWidth, CVPixelBufferLockBaseAddress,
    CVPixelBuffer, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
};
use objc2_foundation::{NSDictionary, NSNumber, NSString};
use parking_lot::Mutex;

use super::format::{self, CaptureMode, PixelFormat};
use super::{publish_argb, publish_frame, FrameReporter, Shared};

/// How often the worker looks at whether to stop, at the device's rotation
/// and at the session's state.
const POLL: Duration = Duration::from_millis(100);

/// A Mac's own cameras, not a handheld's.
const DESK: bool = cfg!(all(target_os = "macos", not(iris_camera_avf)));

struct Ivars {
    shared: Arc<Mutex<Shared>>,
    frame_w: u32,
    frame_h: u32,
    /// Made at the first frame, which says what the camera really delivers.
    report: Mutex<Option<FrameReporter>>,
    /// The last BGRA picture.
    pixels: Mutex<Vec<u32>>,
}

define_class!(
    // The capture queue calls this, one frame at a time.
    #[unsafe(super(NSObject))]
    #[name = "IrisCameraFrames"]
    #[ivars = Ivars]
    struct Frames;

    unsafe impl NSObjectProtocol for Frames {}

    unsafe impl AVCaptureVideoDataOutputSampleBufferDelegate for Frames {
        #[unsafe(method(captureOutput:didOutputSampleBuffer:fromConnection:))]
        fn frame(&self, _output: &AVCaptureOutput, sample: &CMSampleBuffer, _from: &AVCaptureConnection) {
            self.take(sample);
        }
    }
);

impl Frames {
    fn new(shared: Arc<Mutex<Shared>>, frame_w: u32, frame_h: u32) -> Retained<Self> {
        let this = Self::alloc().set_ivars(Ivars { shared, frame_w, frame_h, report: Mutex::new(None), pixels: Mutex::default() });
        unsafe { msg_send![super(this), init] }
    }

    fn take(&self, sample: &CMSampleBuffer) {
        let Some(image) = (unsafe { sample.image_buffer() }) else { return };
        let kind = CVPixelBufferGetPixelFormatType(&image);
        let planar = kind == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            || kind == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange;
        let (w, h) = (CVPixelBufferGetWidth(&image), CVPixelBufferGetHeight(&image));
        let iv = self.ivars();
        let mut report = iv.report.lock();
        let first = report.is_none();
        let report = report.get_or_insert_with(|| {
            FrameReporter::new(CaptureMode::new(PixelFormat::Nv12, w as u32, h as u32, 0))
        });
        if first {
            iv.shared.lock().capture_res = Some((w as u32, h as u32));
        }
        if DESK && kind == kCVPixelFormatType_32BGRA {
            return self.take_bgra(&image, w, h);
        }
        if !planar || CVPixelBufferGetPlaneCount(&image) < 2 {
            if first {
                fail(&iv.shared, format!("frames are in pixel format {kind:#x}, not the two-plane 4:2:0 asked for"));
            }
            return;
        }

        let lock = CVPixelBufferLockFlags::ReadOnly;
        if unsafe { CVPixelBufferLockBaseAddress(&image, lock) } != 0 {
            return;
        }
        let plane = |i: usize| {
            let (stride, rows) = (CVPixelBufferGetBytesPerRowOfPlane(&image, i), CVPixelBufferGetHeightOfPlane(&image, i));
            let at = CVPixelBufferGetBaseAddressOfPlane(&image, i) as *const u8;
            // SAFETY: the buffer is locked, and a plane is `rows` rows of
            // `stride` bytes.
            (!at.is_null()).then(|| (unsafe { std::slice::from_raw_parts(at, stride * rows) }, stride))
        };
        let packed = match (plane(0), plane(1)) {
            (Some((y, ys)), Some((uv, uvs))) => format::nv12_middle_4x3(y, ys, uv, uvs, w, h),
            _ => None,
        };
        unsafe { CVPixelBufferUnlockBaseAddress(&image, lock) };

        let Some((data, cw, ch)) = packed else {
            report.bad_frame(&format::FrameError::BadSize { format: PixelFormat::Nv12, width: w as u32, height: h as u32 });
            return;
        };
        match format::to_yuyv(PixelFormat::Nv12, cw, ch, None, &data) {
            Ok(f) => {
                if publish_frame(&iv.shared, &f, iv.frame_w, iv.frame_h) == 1 {
                    eprintln!("camera: first frame received ({w}×{h}, the middle {cw}×{ch} kept): capture is live");
                }
            }
            Err(e) => report.bad_frame(&e),
        };
    }

    /// The whole of a BGRA picture.
    fn take_bgra(&self, image: &CVPixelBuffer, w: usize, h: usize) {
        let lock = CVPixelBufferLockFlags::ReadOnly;
        if w < 2 || h == 0 || unsafe { CVPixelBufferLockBaseAddress(image, lock) } != 0 {
            return;
        }
        let (at, stride) = (CVPixelBufferGetBaseAddress(image) as *const u8, CVPixelBufferGetBytesPerRow(image));
        let iv = self.ivars();
        // One frame at a time comes on the queue; the buffer is kept.
        let mut pixels = iv.pixels.lock();
        pixels.clear();
        if !at.is_null() && stride >= w * 4 {
            // SAFETY: the buffer is locked, and is `h` rows of `stride` bytes.
            let bytes = unsafe { std::slice::from_raw_parts(at, stride * h) };
            for row in bytes.chunks_exact(stride) {
                pixels.extend(row[..w * 4].chunks_exact(4).map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]])));
            }
        }
        unsafe { CVPixelBufferUnlockBaseAddress(image, lock) };
        if pixels.len() != w * h {
            return;
        }
        if publish_argb(&iv.shared, &pixels, w as u32, h as u32, iv.frame_w, iv.frame_h) == 1 {
            eprintln!("camera: first frame received ({w}×{h}): capture is live");
        }
    }
}

/// Whether the app may use the camera, asking the user the first time.
/// `None` when the source was dropped before the user answered: the system's
/// alert can stay up for as long as the app is in the background, and the
/// machine must be able to stop meanwhile.
fn allowed(media: &NSString, running: &AtomicBool) -> Option<bool> {
    let status = unsafe { AVCaptureDevice::authorizationStatusForMediaType(media) };
    if status == AVAuthorizationStatus::Authorized {
        return Some(true);
    }
    if status != AVAuthorizationStatus::NotDetermined {
        return Some(false);
    }
    let (tx, rx) = mpsc::channel();
    let answer = RcBlock::new(move |yes: Bool| {
        let _ = tx.send(yes.as_bool());
    });
    unsafe { AVCaptureDevice::requestAccessForMediaType_completionHandler(media, &answer) };
    while running.load(Ordering::Relaxed) {
        match rx.recv_timeout(POLL) {
            Ok(yes) => return Some(yes),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return Some(false),
        }
    }
    None
}

/// The cameras in the order the camera index counts them.
#[cfg(any(target_os = "ios", iris_camera_avf))]
fn cameras(media: &NSString) -> Vec<Retained<AVCaptureDevice>> {
    use objc2_av_foundation::{
        AVCaptureDeviceDiscoverySession, AVCaptureDevicePosition, AVCaptureDeviceTypeBuiltInWideAngleCamera,
        AVCaptureDeviceTypeExternal,
    };
    use objc2_foundation::NSArray;
    let kinds = unsafe { NSArray::from_slice(&[AVCaptureDeviceTypeBuiltInWideAngleCamera, AVCaptureDeviceTypeExternal]) };
    let found = unsafe {
        AVCaptureDeviceDiscoverySession::discoverySessionWithDeviceTypes_mediaType_position(
            &kinds, Some(media), AVCaptureDevicePosition::Unspecified)
    };
    let mut list: Vec<_> = unsafe { found.devices() }.to_vec();
    list.sort_by_key(|d| match unsafe { d.position() } {
        AVCaptureDevicePosition::Front => 0,
        AVCaptureDevicePosition::Back => 1,
        _ => 2,
    });
    list
}

/// The cameras' names, in the same order.
#[cfg(all(target_os = "macos", iris_camera_avf))]
pub(super) fn names() -> Vec<String> {
    let Some(media) = (unsafe { AVMediaTypeVideo }) else { return Vec::new() };
    cameras(media).iter().map(|d| unsafe { d.localizedName() }.to_string()).collect()
}

/// Give up: say why on stderr and to whoever asks the source.
fn fail(shared: &Mutex<Shared>, why: String) {
    eprintln!("camera: {why}: using the black source");
    shared.lock().error = Some(why);
}

#[cfg(any(target_os = "ios", iris_camera_avf))]
pub(super) fn capture_loop(shared: Arc<Mutex<Shared>>, frame_w: u32, frame_h: u32,
                           camera_index: u32, running: Arc<AtomicBool>) {
    capture(shared, frame_w, frame_h, running, |media| {
        let list = cameras(media);
        list.get(camera_index as usize).cloned().ok_or_else(|| match list.len() {
            0 => "this device has no camera".to_string(),
            n => format!("no camera {camera_index}: this device has cameras 0 to {} (0 is the front one)", n - 1),
        })
    })
}

/// The camera with this unique ID, which nokhwa found but cannot read.
#[cfg(all(target_os = "macos", not(iris_camera_avf)))]
pub(super) fn capture_id(shared: Arc<Mutex<Shared>>, frame_w: u32, frame_h: u32, id: &str, running: Arc<AtomicBool>) {
    capture(shared, frame_w, frame_h, running, |_| {
        unsafe { AVCaptureDevice::deviceWithUniqueID(&NSString::from_str(id)) }.ok_or_else(|| "the camera is gone".to_string())
    })
}

fn capture(shared: Arc<Mutex<Shared>>, frame_w: u32, frame_h: u32, running: Arc<AtomicBool>,
           find: impl FnOnce(&NSString) -> Result<Retained<AVCaptureDevice>, String>) {
    let Some(media) = (unsafe { AVMediaTypeVideo }) else { return };
    match allowed(media, &running) {
        Some(true) => {}
        Some(false) => {
            return fail(&shared, "IRIS is not allowed to use the camera (Settings > Privacy & Security > Camera)".into())
        }
        None => return,
    }
    let device = match find(media) {
        Ok(d) => d,
        Err(why) => return fail(&shared, why),
    };
    let name = unsafe { device.localizedName() };

    let session = unsafe { AVCaptureSession::new() };
    let input = match unsafe { AVCaptureDeviceInput::deviceInputWithDevice_error(&device) } {
        Ok(i) => i,
        Err(e) => return fail(&shared, format!("could not open {name}: {}", e.localizedDescription())),
    };
    let output = unsafe { AVCaptureVideoDataOutput::new() };
    let frames = Frames::new(shared.clone(), frame_w, frame_h);
    let queue = DispatchQueue::new("iris.camera", None);
    let key: &NSString = unsafe { &*(kCVPixelBufferPixelFormatTypeKey as *const _ as *const NSString) };
    let kind = NSNumber::new_u32(if DESK { kCVPixelFormatType_32BGRA } else { kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange });
    let kind: &AnyObject = &kind;
    let settings = NSDictionary::from_slices(&[key], &[kind]);
    if unsafe { !session.canAddInput(&input) || !session.canAddOutput(&output) } {
        return fail(&shared, format!("{name} cannot be captured from"));
    }
    unsafe {
        session.beginConfiguration();
        // VGA: 4:3 like VINO's field, and the least to scale down.
        if !DESK && session.canSetSessionPreset(AVCaptureSessionPreset640x480) {
            session.setSessionPreset(AVCaptureSessionPreset640x480);
        }
        session.addInput(&input);
        output.setVideoSettings(Some(&settings));
        output.setAlwaysDiscardsLateVideoFrames(true);
        output.setSampleBufferDelegate_queue(Some(ProtocolObject::from_ref(&*frames)), Some(&queue));
        session.addOutput(&output);
        // An iPad shows two apps at once; without this the camera stops then.
        #[cfg(target_os = "ios")]
        if session.isMultitaskingCameraAccessSupported() {
            session.setMultitaskingCameraAccessEnabled(true);
        }
        session.commitConfiguration();
        session.startRunning();
    }
    eprintln!("camera: streaming {name} → {frame_w}×{frame_h}");

    let connection = unsafe { output.connectionWithMediaType(media) };
    let level = (!DESK).then(|| unsafe {
        AVCaptureDeviceRotationCoordinator::initWithDevice_previewLayer(
            AVCaptureDeviceRotationCoordinator::alloc(), &device, None)
    });
    let mut turned = None;
    // What this loop last said of the session, so that it takes back only
    // its own report and not one a frame made.
    let mut said: Option<&str> = None;
    // An error a frame reported before this loop spoke over it, put back
    // when the loop has nothing more to say.
    let mut kept: Option<String> = None;
    let mut restart = 0u32;
    while running.load(Ordering::Relaxed) {
        if let (Some(c), Some(level)) = (&connection, &level) {
            let angle = unsafe { level.videoRotationAngleForHorizonLevelCapture() };
            if turned != Some(angle) && unsafe { c.isVideoRotationAngleSupported(angle) } {
                unsafe { c.setVideoRotationAngle(angle) };
                turned = Some(angle);
            }
        }
        // No frames come while something else has the camera (another app,
        // a call, the app in the background), nor after a capture error.
        // The system resumes an interrupted session itself; a stopped one
        // is started again, once a second.
        let state = if unsafe { session.isInterrupted() } {
            Some("the camera is in use elsewhere, or the app is in the background")
        } else if unsafe { !session.isRunning() } {
            restart += 1;
            if restart % 10 == 0 {
                unsafe { session.startRunning() };
            }
            Some("the camera stopped")
        } else {
            None
        };
        if state != said {
            match state {
                Some(why) => {
                    eprintln!("camera: {why}: the picture holds its last frame");
                    let mut s = shared.lock();
                    if said.is_none() {
                        kept = s.error.take();
                    }
                    s.error = Some(why.to_string());
                }
                None => {
                    eprintln!("camera: capturing again");
                    shared.lock().error = kept.take();
                }
            }
            said = state;
        }
        thread::sleep(POLL);
    }
    unsafe {
        session.stopRunning();
        output.setSampleBufferDelegate_queue(None, None);
    }
    // A frame may still be in the delegate on the capture queue. Wait for
    // the queue to empty before the delegate and what it holds are dropped.
    queue.exec_sync(|| {});
}
