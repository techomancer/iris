# The Android app (Compose shell)

The Android app is the front end for Android tablets, foldables, Chromebooks
and Googlebooks. It is a shell in the sense of
[gui-architecture.md](gui-architecture.md): a thin view over the controllers
in `iris-gui-core`. Read that page first; this one only covers what is
particular to Android.

- Crate: `iris-gui-android`, in `iris-gui/frontends/android`. It builds
  `libiris_android.so`.
- App: a Gradle project in the same folder; the Kotlin is in `app/`.
- Toolkit: Kotlin with Jetpack Compose and Material 3, the native toolkit on
  all of these systems.
- Needs Android 11 (API 30) or newer and a 64-bit processor, ARM or x86.

## Building

You need the Android SDK (`ANDROID_HOME`), a JDK of version 17 or newer and
`cargo-ndk`. Then, from the repository root:

```sh
scripts/dist/package-android.sh --setup    # once: NDK, platform, Rust targets
scripts/dist/package-android.sh --debug    # an APK in dist/android
```

Gradle runs Cargo itself, so opening `iris-gui/frontends/android` in Android
Studio and pressing Run works too. While developing, `-Pabis=x86_64` or
`-Pabis=arm64-v8a` builds for one processor only and halves the wait. The
Rust half is always optimised, because a debug build of the emulator is too
slow to use.

`scripts/dist/README.md` describes the bundle for Google Play.

## Two languages, one narrow bridge

The controllers are Rust and Compose is Kotlin, so this shell has two halves
with a small bridge between them (`src/jni.rs` and `Native.kt`):

- **Rust to Kotlin: the state of the screen.** `Native.tick()` returns a JSON
  object with the parts of the window that changed since the last call: the
  toolbar, the library, the page of a stopped machine, an open sheet, the
  questions waiting for an answer. `Iris.kt` keeps them as Compose state, so
  only what changed is drawn again.
- **Kotlin to Rust: what the user did.** Everything is reported by the
  control's or command's id, as every shell does it. Kotlin makes no decision
  about a machine.

Text comes from the shared catalogs. The few words only this app needs are in
`iris-gui/locales/en/android.ftl`; `strings()` in `src/shell.rs` lists every
word Compose asks for by name, and a test compares that list with the Kotlin.

Everything in the bridge runs on Android's main thread except the wake, which
may come from any thread and only posts a `tick`.

| File | What is in it |
|---|---|
| `src/shell.rs` | the controller, the tick, the effects, the JSON sections |
| `src/screen.rs` | the guest's screens: placing, zoom, pointer positions |
| `src/keys.rs` | Android key and scan codes to guest keys |
| `src/json.rs` | forms, menus and icons as JSON |
| `App.kt`, `Sheets.kt`, `Fields.kt`, `Questions.kt` | the window, the sheets, the form fields, the questions |
| `GuestView.kt` | the surface the guest is drawn in, touch, mouse and keyboard |
| `Picking.kt`, `IrisDocuments.kt` | files in, and IRIS's folder in the Files app |
| `Incoming.kt`, `src/incoming.rs` | a disk image shared from or opened in another app |
| `SuspendService.kt` | time to suspend a machine |
| `src/dev/camera_ndk.rs`, `src/dev/camera_handheld.rs` (in the emulator) | the camera; see below |

## The guest's screen stays on the GPU

The other shells receive each frame in memory and upload it to a texture of
their own. Here the frame never becomes a Compose image. `GuestView` is a
`SurfaceView`, and its surface goes to `DirectHead`
(`iris-gui/core/src/model/direct.rs`), which makes a wgpu swapchain on it with
Vulkan. A graphics board that composes on the GPU has its picture drawn into
that swapchain on the same device, with nothing read back. A board that
rasterises on the CPU uploads the lines that changed, once.

Android takes a surface away whenever the app leaves the screen, and the app
must not touch it after that. All drawing goes through the head's lock, so
when `surfaceDestroyed` returns nothing draws there any more.

## Input

- **Touch.** A finger moves the guest's pointer, a tap clicks, a drag holds
  the left button. Two fingers tapped are the right button, three the middle
  one. Two fingers dragged scroll; pinched they enlarge the picture, and then
  a two-finger drag moves it. **Whole Screen** in the keys bar goes back.
- **Mouse and trackpad.** They move the pointer and click with their own
  buttons. Capture (in the keys bar, when one is connected) sends the
  movement itself through Android's pointer capture; Ctrl+Alt gives it back.
- **Keyboard.** Keys go to the guest by position. The keys bar has the ones an
  on-screen keyboard lacks. They scroll where there is no room for all, and the
  buttons for the keyboard and for Capture stay in view beside them.

## The camera

The emulator opens the camera itself, in Rust, with Camera2's C interface
from the NDK (`src/dev/camera_ndk.rs`), as it does on every other system. The
frames never pass through Kotlin, and one thread owns the camera from opening
to closing.

Three things only the app can know, so Kotlin reports them
(`controller::camera::host`):

- **The permission.** A camera that is wanted raises a flag; the next tick
  sends Kotlin a `camera` event, Kotlin asks the user, and the answer goes
  back as `camera-allowed`. A refusal shows a message, and the next time a
  camera is wanted the user is asked again (Android itself stops asking after
  the second refusal).
- **Whether IRIS is on screen** (`visible`). The camera is closed while it is
  not, and opened again afterwards.
- **How the device is held** (`turned`), from its orientation sensor, and only
  while a camera is in use. It works with the screen's rotation locked too.

When another app takes the camera, beside IRIS in split screen for instance,
IRIS waits until Android says that it is free.

A device gives an app one camera at a time, so the source that asked last has
it: Camera Test takes it from the running machine and gives it back when it
closes.

**Camera Test**'s picture is the one thing that does cross the bridge
(`Native.camera()`), some thirty times a second while the sheet is open.

## Files

An app has no file paths outside its own folder, and the emulator needs a
path. So a disk image picked elsewhere is copied into IRIS's folder, with
progress; one that is already in that folder is used where it is. The app
shows such a file by its name, never its path (`summary::picked_name`).
`IrisDocuments` shows the folder in the Files app as **IRIS**, which is the way
to put a large image there without a second copy, and to take exports out.

A disk image can also come from another app, with **Share** or, where that app
says enough about the file, by opening it. Android has a type for ISO images
only; the others are "unknown data", so IRIS is offered for every unknown file
that is shared, and refuses by name what is not an image. For opening it
claims only the image types and names ending in `.chd`. Once the image is
copied IRIS asks which machine should have it, New Machine among them. A CD-ROM
goes in the machine's drive, or a new one; a hard disk takes the place of a
blank disk nothing was written to, or is added. While a machine runs only its
CD-ROM drive can take an image; a hard disk stays in the `images` folder.

Uninstalling the app deletes the folder. Android's cloud backup takes only the
preferences, because its limit is 25 MB; a transfer from one tablet to another
takes everything.

## Leaving the screen

Android may end an app that is not on the screen, which a running guest would
take as a power cut. When the window stops being visible, the shell saves the
machine's state as `suspended` and stops it, and offers to resume it on
return. Not Now keeps it: the machine's button says **Resume** instead of
Power On until it is resumed or the state is discarded, because a cold start
would find the disks as a power cut leaves them (`controller::suspend`, for
every front end). A resumed state is deleted. `SuspendService` is a short foreground service that keeps the app
alive meanwhile. A window that is visible beside another one keeps running.

A state holds the guest's memory, and of its disks only the copy-on-write
overlays of raw images. Put back over a CHD, or an image written in place,
that has been written to since, it ruins the filesystem. So each state has a
note of its disk files (`model::state_disks`), IRIS asks before it uses one
whose disks have changed, and this app offers Save State only for a machine
whose states hold all its disks.

## Window sizes

At 840 dp and more the library is beside the machine; below that it is a
drawer. Folding, unfolding, turning and resizing do not restart the activity,
so a running machine carries on.

## Traps

- `winit` comes with the core and expects an `android_main` symbol. The crate
  defines an empty one; without it the library links and then fails to load.
  `build.rs` now makes the linker refuse undefined symbols.
- `libc++_shared.so` has to be in the APK (`cargo ndk --link-libcxx-shared`).
- Native libraries must be aligned to 16 KB pages for Google Play. The NDK
  does this by itself from version 28 on.
