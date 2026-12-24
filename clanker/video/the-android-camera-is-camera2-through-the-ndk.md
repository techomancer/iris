# The Android camera is Camera2 through the NDK

Status: written 2026-12-23. Run on an x86-64 API 37 tablet emulator:
both cameras in Camera Test, upright at all four quarter turns with the
display's rotation locked, right colours, permission refused and then given,
the camera handed from a running Indy to Camera Test and back, released off
screen, and left to another app (the system's Camera in a freeform window
over IRIS) until that closed. IRIX 5.3's `hinv` says "IndyCam connected" and
VINO's DMA runs, but **no camera picture has been seen inside IRIX**: that
disk's `capture` took the composite input (`CHA_SELECT_D1` clear), which is
black. **Not run:** external cameras, a foldable's hinge.
Then on a Pixel 3 (Android 12, arm64, front sensor at 270 degrees), 2026-12-23:
both cameras upright, held upright and on one side; handed to Camera Test and
back; released at Home and taken again after a resume.

**Why the NDK and not Kotlin.** `capture_loop` in every other backend is one
thread that owns the camera until `running` clears. Camera2's C interface
(`libcamera2ndk`, `libmediandk`, all of it in API 30) fits that; Kotlin would
have meant a second owner, a frame copy over JNI and a registry between the
two. Kotlin is still needed for what has no C interface: the permission
request, the activity's visibility and the orientation sensor. The functions
used are declared by hand in `camera_ndk.rs`, so the emulator needs no new
dependency, with the tag numbers and struct layouts checked against NDK 30.

**Callbacks get a number, not a pointer.** The NDK does not say that no
callback is running once a camera is closed, so each looks its `Signal` up in
`OPEN`, as iris-audio's CoreAudio listeners do.

**One camera at a time.** Opening a camera twice in one process, or the front
and the back together, fails or throws the first one out. `handheld::Claim`
orders it: the latest source has the camera, the earlier one closes its own,
says so in `Shared::error`, and reopens afterwards.

**Rotation.** Clockwise turn = sensor orientation + device orientation (minus
it for a front camera), the rule of `CaptureRequest.JPEG_ORIENTATION`. The
device orientation is `OrientationEventListener`'s, clockwise from the natural
position; `Display.getRotation` counts the other way. The quarter changes only
past 55 degrees, not 45.

**Levels.** `YUV_420_888` from a camera is full-range BT.601 (JFIF); VINO's
fields are video range. `turned_nv12` narrows it. Without that, blacks and
whites clip in the guest. PR 984's `bt709` flag must stay false here.

**Errors.** A camera that cannot be opened or is lost is tried again once a
second, for as long as its source lives (one another app took: when the
availability callback says it is free, since opening it could throw that app
out again), and `Shared::error` says why
meanwhile. That also covers a USB camera plugged in later. Android's camera
privacy switch gives black frames and no error; the system shows its own
notice.
