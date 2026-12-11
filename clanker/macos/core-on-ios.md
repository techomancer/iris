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
| `src/ui.rs`, `src/headless_gl.rs` (glutin, rfd) | not compiled; the shell draws from the `FrameSink` (`CaptureRenderer`). `IRIS_GUI_GL` does nothing |
| `iris` binary | always headless; only for running in a simulator (`xcrun simctl spawn`) |
| Ultra64 board (shared_memory, raw_sync) | `src/dev/ultra64_none.rs`: never made, the machine runs without it |
| Camera | `src/dev/camera_none.rs`: the black field |
| Sound | `iris-audio/src/backend/remoteio.rs`; the shell owns the AVAudioSession |
| JITs | `AppController::launch` sets `IRIS_NO_JIT`; do not build with `jitv2` |
| Single instance | skipped: it runs `ps` and `kill` |

Run in a simulator (booted, `U` its UDID; files by absolute path, since the
program does not get the shell's folder; `--noaudio`, or the PROM chime plays
on the Mac's speakers):

    SIMCTL_CHILD_IRIS_NO_JIT=1 xcrun simctl spawn $U <path>/iris --config <path>/bare.toml \
        --load-elf <path>/irisbench.elf --test-device --noaudio
    CARGO_TARGET_AARCH64_APPLE_IOS_SIM_RUNNER="xcrun simctl spawn $U" \
        cargo test -p iris --lib --target aarch64-apple-ios-sim -- ppmem

Each iOS runtime supports only its own list of devices
(`xcrun simctl list runtimes -j`); 27.1's has no iPad.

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
