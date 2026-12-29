# The iOS camera is its own AVFoundation backend

Status: written 2026-12-22 (branch `apple-wgpu-display`). Compiles for iOS,
opens and reports "no camera" in the simulator. Seen live on an iPhone 17 Pro
Max (2026-12-23, build 20261129.13): the front camera in Camera Test, upright,
natural colours. The back camera, turning the phone while it shows, and
capture inside IRIX are untested.

**Why not nokhwa.** Its AVFoundation backend is built on the Mac's `cocoa`
bindings and does not compile for iOS. `src/dev/camera_avf.rs` talks to
AVFoundation through `objc2-av-foundation`, `objc2-core-media` and
`objc2-core-video` (dependencies only under
`cfg(any(target_os = "ios", iris_camera_avf))`).

**How it captures.** `AVCaptureSession`, preset 640x480, an
`AVCaptureVideoDataOutput` asked for `420v` (two-plane 4:2:0, the format iOS
cameras deliver natively), a delegate object on a serial dispatch queue. Each
frame: lock the pixel buffer, `format::nv12_middle_4x3` packs the two planes
(each has its own row stride) and keeps the middle 4:3, then the shared
`to_yuyv` and `publish_frame`. The worker thread starts the session and then,
every 100 ms, looks at `running`, the rotation and the session's state.

**Stopping.** After `stopRunning` and clearing the delegate the worker runs
an empty block synchronously on the capture queue, so no frame is still in
the delegate when it is dropped. Whether AVFoundation would keep the
delegate alive across a call itself was not established; the drain makes it
not matter.

**Interruptions.** Another app, a call or the background interrupts the
session and the system resumes it; a session that is neither running nor
interrupted (a capture error) is started again once a second. Both are
polled (`isInterrupted`, `isRunning`), not observed, and reported through
`Shared::error` until frames can come again. An error a frame reported
first (a wrong pixel format) is kept aside meanwhile and put back after.

**Rotation.** A phone's sensor is landscape and the phone is held any way
up. `AVCaptureDeviceRotationCoordinator` (iOS 17, the app's minimum) gives
the angle that levels the horizon; the worker sets it on the connection when
it changes, and AVFoundation turns the buffers. A portrait buffer is 480x640,
hence the 4:3 cut. Not checked: that the coordinator's angle changes without
a key-value observer on it. If the picture does not follow the device,
observe `videoRotationAngleForHorizonLevelCapture` instead of polling.

**Camera index.** Front 0, back 1, then cameras with no position (external
ones on an iPad). Only the wide-angle and external device types are listed.

**Permission.** The backend asks (`requestAccessForMediaType`) and waits for
the answer on the worker thread, giving up when the source is dropped: the
alert stays up while the app is in the background, and `CameraSource`'s drop
joins the worker, so a wait with no way out would hang the machine's stop. The bundle needs `NSCameraUsageDescription`
(`iris-gui/frontends/uikit/scripts/bundle.sh`), or iOS kills the app at the
request. In a simulator: `xcrun simctl privacy <udid> grant camera <bundle id>`.

**Errors reach the GUI.** `Shared::error`, `CameraSource::error()`; the
camera test shows it. The other backends do not set it yet. The ignored
`live_host_camera_delivers_frames` test fails at once with it.

**On a Mac (2026-12-29)** it also reads the cameras nokhwa cannot: nokhwa's
`raw_fcc_to_frameformat` has no BGRA, so a virtual camera with only that
(mimoLive's) has no formats there. `camera_nokhwa.rs` looks at the camera's
formats before it hands one over, so a refused permission or a wrong number is
still nokhwa's error. The `DESK` paths ask for BGRA output, keep the whole
picture, set no preset and turn nothing. nokhwa lists and numbers the cameras
and this file is given a unique ID, so there is one order. It must not name
`AVCaptureDeviceTypeExternal` on a Mac: linking the constant would stop the app
loading before macOS 14.

**Running it on a Mac.** The same file builds on macOS in nokhwa's place:

    RUSTFLAGS="--cfg iris_camera_avf" CARGO_TARGET_DIR=target/avf \
        cargo test -p iris --lib live_host_camera -- --ignored --nocapture

The process needs camera permission, which macOS gives to the terminal that
started it; a process started by an agent's sandboxed shell got "no
permission" (2026-12-22).

**iPad multitasking.** `multitaskingCameraAccessEnabled` is set where
supported, so the camera keeps running in Split View. In the background the
session is interrupted and the source repeats its last fields.
