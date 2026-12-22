# The core on iOS: what is left out, and what differs

Status: the core (`iris`) and `iris-gui-core` compile for `aarch64-apple-ios`
and `aarch64-apple-ios-sim` (2026-12-11). In an iOS 27.1 simulator on an M1, no JIT, `lightning`: the
bench suite matched 40 of 40 at 168 guest MIPS, the ppmem tests pass, an Indy
PROM reaches its graphics console, and the sound backend runs clean. No iPad
shell then.

The iPad shell (`iris-gui/frontends/uikit`, 2026-12-11) runs in that
simulator: the library from Documents, New Indy, Power On, an Indy PROM's
screen drawn by the display view, and a scripted click steered to the right
guest pixel. Not done: IRIX booted, anything on an iPad.

Build (nightly; `rustup target add aarch64-apple-ios aarch64-apple-ios-sim`):

    cargo check -p iris-gui-core --target aarch64-apple-ios
    cargo build --release -p iris --bin iris --features lightning --target aarch64-apple-ios-sim

A Homebrew Rust ahead of rustup's on `PATH` ignores `rust-toolchain.toml` and
has no iOS target. Calling `~/.cargo/bin/cargo` is not enough: cargo runs the
`rustc` that `PATH` finds first. Put `~/.cargo/bin` first (`bundle.sh` does).

| Thing | On iOS |
|---|---|
| `src/ui.rs`, `src/headless_gl.rs` (glutin, rfd) | not compiled. Since 2026-12-22 (branch `apple-wgpu-display`) wgpu draws each head on Metal straight into its `DisplayView`'s layer (`DirectHead`; see [apple-surfaces-are-made-on-the-main-thread.md](../wgpu/apple-surfaces-are-made-on-the-main-thread.md)); before, the shell drew from the `FrameSink` with its own Metal quad. `IRIS_GUI_GL` does nothing |
| `iris` binary | always headless; only for running in a simulator (`xcrun simctl spawn`) |
| Ultra64 board (shared_memory, raw_sync) | `src/dev/ultra64_none.rs`: never made, the machine runs without it |
| Camera | `src/dev/camera_avf.rs` (AVFoundation through objc2) since 2026-12-22; see [the-ios-camera-is-its-own-avfoundation-backend.md](../video/the-ios-camera-is-its-own-avfoundation-backend.md). The simulator has no camera |
| Sound | `iris-audio/src/backend/remoteio.rs`; the shell owns the AVAudioSession |
| JITs | `AppController::launch` sets `IRIS_GFX_JIT=0`; do not build with `jitv2` |
| Single instance | skipped: it runs `ps` and `kill` |

Run in a simulator (booted, `U` its UDID; files by absolute path, since the
program does not get the shell's folder; `--noaudio`, or the PROM chime plays
on the Mac's speakers):

    SIMCTL_CHILD_IRIS_NO_JIT=1 xcrun simctl spawn $U <path>/iris --config <path>/bare.toml \
        --load-elf <path>/irisbench.elf --test-device --noaudio
    CARGO_TARGET_AARCH64_APPLE_IOS_SIM_RUNNER="xcrun simctl spawn $U" \
        cargo test -p iris --lib --target aarch64-apple-ios-sim -- ppmem

Each iOS runtime supports only its own list of devices
(`xcrun simctl list runtimes -j`). The 27.1 runtime on the reference Mac was
an iPhone Duo-only build; `xcodebuild -downloadPlatform iOS` (8.3 GB, and it
installed a second, Duo-only 27.2 runtime beside it) brought the iPads,
`iPad (A16)` included. On that runtime `simctl io screenshot` works from a
plain `simctl boot`. Seen there (2026-12-11): the app at 820x1094 pt, an Indy
PROM's screen, a scripted click on its Continue button and `5`+Enter typed
into the Command Monitor.

**The shell's layout** (2026-12-11): a split view (library | machine), the
Mac's toolbar ids as navigation-bar items plus a More menu built at open time
(`ui::deferred`, like AppKit's menu delegates), and sheets for the Mac's
windows (`sheet.rs`, modal: the controller closes them). Going to the
background sends `SessionAction::Suspend` (save the state and stop with the
guest kept still, `Cmd::Suspend` in `model/handle.rs`) and writes
`Documents/.suspended`; coming back offers to restore that state. The iPad
build turns on iris-gui-core's `appstore` feature: bookmarks for picked files
(`macos_sandbox.rs` has an iOS branch), CHD diffs in the machine's folder.
Every dependency of `iris-gui-uikit` sits under
`[target.'cfg(target_os = "ios")'.dependencies]`: a plain `[dependencies]`
entry with that feature would reach the Mac apps through feature
unification in a workspace build, and without one the Mac build warns that
the stub binary leaves the crates unused.

**iPhone** (2026-12-22, branch `add-iPhone`). The same shell and bundle:
`bundle.sh` now writes both device families (`--ipad-only` for the old one)
and `UISupportedInterfaceOrientations` for the phone. Status: run in
an iPhone 17 simulator (iOS 27.2), upright: the library page, the New Machine
sheet, the machine's page and small bar, an Indy PROM's screen, pinch zoom
and the two-finger pan; then landscape (the whole toolbar fits there) and
the on-screen keyboard in both orientations, typing into the PROM (the
desktop app's simulator tool turns the device and shows the keyboard, which
`simctl` cannot). In landscape with the keyboard up about 60 points of
screen are left: usable only zoomed. Not checked: any real iPhone. The
iPhone Duo simulator's closed screen is no stand-in for a phone. What the
phone needed:

- *One column.* A `DoubleColumn` split view collapses on compact width into
  one stack, and shows the secondary (machine) page first. `SplitController`
  is its own delegate and answers `topColumnForCollapsing` with the library
  the first time (launch) unless a machine runs; later collapses keep
  UIKit's choice, so a narrowed iPad window stays on the machine's page. Collapsed, `hideColumn(Primary)` does nothing (the
  library is the stack's root): `to_machine` calls `showColumn(Secondary)`
  there, which pushes the machine's page. Do not act on `isCollapsed()`
  changing in `refresh`: a first version showed the library whenever it
  changed, and the machine's page was popped right after every push.
- *Small bar.* Under `SMALL_BAR` points of machine-side width the navigation
  bar keeps `SMALL_BAR_KEEPS` and More; `MainWindow::overflow` holds the
  rest, and `more_menu` adds the ones no menu has (Browse Files).
- *Zoom.* On `add-iPhone`, `display.rs` keeps `zoom` and `pan` (a layout
  point `p` is drawn at `zoom * p + pan`); on `apple-wgpu-display` it is the
  core's `Layout` (`zoom_at`, `pan`, `guest_at`), shared with Android. The pinch
  and the two-finger pan recognise together (the view is their delegate).
  Zoomed in, the pan moves the picture and sends no wheel. The script's
  `zoom:FACTOR` step sets it, and `log` prints it.
- *The wheel.* The two-finger pan recognises with the pinch, so it sends no
  wheel while the pinch is active, and fingers on the screen turn nothing
  for their first `WHEEL_SLACK` points, by when a pinch has been recognised.
- *Summary page.* A button with a title squeezed beside a path wraps inside
  a word; at required compression resistance it takes the path's room
  instead. Browse Files is its picture alone on a phone's width.
- *The bar before layout.* The machine's page has no width until its first
  layout, so `refresh` takes a collapsed split view for a small bar then;
  otherwise the full toolbar flashes during the first push.
- *Keys bar.* Its nine keys are wider than a phone: the row sits in a
  horizontal `UIScrollView`, at least as wide as the bar, the buttons at
  required compression resistance (a plain stack squeezed them into each
  other).
- *Debugging without a rebuild* (a rebuild is 3 to 4 minutes): `lldb -p PID
  -b` with `expr -l objc -O -- [...rootViewController _printHierarchy]`
  shows the controllers, and `showColumn:` can be called from it. A tap sent
  while a push is still animating lands on the old page.
- *Keyboard.* The status bar's foot is pinned to `keyboardLayoutGuide`, so
  the bars and the screen sit above the on-screen keyboard.

**iPadOS 26 split views.** The sidebar floats over the secondary column:
the machine side's view keeps the window's width and only its safe area
gives way. Pin content to `safeAreaLayoutGuide` and measure the safe area's
width (`bounds - safeAreaInsets`) to choose a layout; `bounds` alone never
changes when the library comes or goes. `UISplitViewControllerSplitBehavior::
Automatic` still tiled in portrait on an 820-point iPad, so `window.rs`
picks Tile or Overlay itself by width.

**A Metal-backed view draws at 1x unless told.** UIKit sets
`contentScaleFactor` to the screen's scale only for views that draw
themselves; a `CAMetalLayer`-class view stays at 1.0, so its drawable is half
the screen's pixels and the picture is stretched (soft text). `display.rs`
sets it from `traitCollection().displayScale()` in `layoutSubviews`.

**Pointer capture and the hidden pointer** (2026-12-11). UIKit gives no raw
motion for a trackpad or mouse; GameController's `GCMouse` does
(`mouseInput.mouseMovedHandler`, deltas with y up, so negate it). The shell
wires every mouse in `capture.rs` (and `GCMouseDidConnectNotification` for
later ones) and only forwards deltas while captured. The lock itself is
`prefersPointerLocked` on the window's root view controller, which is the
split view controller, so the shell subclasses it (`SplitController`) and
calls `setNeedsUpdateOfPrefersPointerLocked` when the state changes. iPadOS
honours it only for a full-screen app in front (not in Split View or Slide
Over), so a lock can be asked for and never granted.
`GCMouse.mice()` is empty in the simulator, so capture is untested there.
Hiding the iPad pointer over the display is a `UIPointerInteraction` whose
delegate returns `UIPointerStyle.hiddenPointerStyle`; `addInteraction` takes
a `ProtocolObject`, and the delegate must be kept alive (the interaction
holds it weakly).

**Testing layouts.** `simctl` cannot rotate a simulator and
`requestGeometryUpdate` was ignored there; use a larger iPad simulator and
the script's `library:hide` to get a wide machine side. Screenshots must
follow the app's step log, not a clock started at `simctl launch` (the app
takes seconds to start).

**objc2-ui-kit 0.3 traps.** `define_class!` methods cannot return
`Retained<T>`: return `Retained::autorelease_return(x)` as `*mut T`. `#[ivars
= ...]` takes a bare type name (alias generics). A table delegate needs
`UIScrollViewDelegate` implemented too. Many plain setters (`setTintColor`,
`setFont`, `setTextColor`) are `unsafe`. A block's object return is +0
(autoreleased), not +1.

**Driving the iPad shell headless.** `IRIS_UIKIT_SCRIPT` and
`IRIS_UIKIT_ANSWERS` (app.rs, effects.rs) work as the AppKit shell's hooks;
pass them as `SIMCTL_CHILD_...` to `xcrun simctl launch --console-pty`, and
the script's `log` step prints the library and what the display has drawn.
A simulator booted with `simctl boot` has no screen surface, so `simctl io
screenshot` fails ("Invalid argument", or hangs on `--display=external`); the
desktop app's simulator panel or Simulator.app is needed for pictures. The
monitor's `screen shot` returned a black picture inside the app while the
display view had the PROM's screen: not looked into.

**ppmem.** iOS gives no app POSIX shared memory, so `SharedMem::new` goes
straight to the Mach memory entries the Mac sandbox uses
([ppmem-shm-open-is-refused-in-the-app-sandbox.md](ppmem-shm-open-is-refused-in-the-app-sandbox.md)).
The iOS SDK has no `mach_vm_map` (`mach/mach_vm.h` is an `#error`), so the
extern is linked as `vm_map`, which is public and the same call on arm64.

**A simulator does not prove a device works.** It is not sandboxed, lets
`posix_spawn` and JIT pages through, and has the Mac's memory limits. Not
checked anywhere: the 4 GB `PROT_NONE` reservation of each decode table
(`devmap.rs`) against a device's address-space limit, and memory limits.

**For the shell.** iPadOS suspends an app in the background and may kill it.
Between app updates the container's path changes, so an absolute path under it
(a saved bookmark key, a disk outside the machine's folder) goes stale.

**Uploading to App Store Connect** (2026-12-12, not yet run). The iPad app
shares the Mac app's bundle id (`io.github.danifunker.iris`) and App Store
record; `appstore.yml`'s `ipad` job builds, signs and uploads it. What a
non-Xcode iOS upload needs, done in `bundle.sh`: Xcode's `DT*` keys and
`BuildMachineOSBuild` in Info.plist (App Store Connect checks the SDK and
Xcode from them; the Mac bundle has none and Mac uploads pass, iOS is
stricter), the entitlements taken from the profile minus the team-wide
`keychain-access-groups` wildcard, an opaque icon, and
`ITSAppUsesNonExemptEncryption` so TestFlight builds are not held for export
compliance. Signing needs an *Apple Distribution* certificate; Mac App
Distribution and Developer ID cannot sign iOS. The team's Apple Distribution
certificate was issued for the same key as the Developer ID one, so its .p12
was built from `distribution.cer` and the Developer ID key with `openssl
pkcs12 -export -legacy`; without `-legacy`, OpenSSL 3's .p12 does not import
into a macOS keychain. Adding the iOS capabilities to the App ID invalidated
the Mac App Store profile; it was re-saved and re-encoded.

