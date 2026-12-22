# The iOS camera is its own AVFoundation backend

Status: written 2026-12-22 (branch `apple-wgpu-display`). Compiles for iOS,
opens and reports "no camera" in the simulator. **No frame has been seen from
it yet**: the simulator has no camera, and on the reference Mac the test
process had no camera permission. Not tried on an iPad or iPhone.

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
`to_yuyv` and `publish_frame`. The worker thread only starts the session and
then polls `running` every 100 ms.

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
the answer on the worker thread. The bundle needs `NSCameraUsageDescription`
(`iris-gui/frontends/uikit/scripts/bundle.sh`), or iOS kills the app at the
request. In a simulator: `xcrun simctl privacy <udid> grant camera <bundle id>`.

**Errors reach the GUI.** `Shared::error`, `CameraSource::error()`; the
camera test shows it. The other backends do not set it yet.

**Running it on a Mac.** The same file builds on macOS in nokhwa's place:

    RUSTFLAGS="--cfg iris_camera_avf" CARGO_TARGET_DIR=target/avf \
        cargo test -p iris --lib live_host_camera -- --ignored --nocapture

The process needs camera permission, which macOS gives to the terminal that
started it; a process started by an agent's sandboxed shell got "no
permission" (2026-12-22).

**iPad multitasking.** `multitaskingCameraAccessEnabled` is set where
supported, so the camera keeps running in Split View. In the background the
session is interrupted and the source repeats its last fields.
