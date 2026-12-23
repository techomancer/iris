# Drive the Android shell on an emulator

Status: howto (2026-12-21), `iris-gui/frontends/android`. Design:
[docs/gui-shell-android.md](../../docs/gui-shell-android.md).

Last run 2026-12-23. Run on an x86_64 API 37 tablet image, Windows host. IRIX 5.3 boots to its
login and desktop, suspends and resumes. **Not run: any real device, any
arm64 device (it only builds), audible sound, mouse capture, two heads.**

- Start it silent: `emulator -avd NAME -no-audio -no-window -gpu host`. Vulkan
  needs `-gpu host`.
- Build one ABI: `./gradlew :app:assembleDebug -Pabis=x86_64`. The debug
  package is `io.github.danifunker.iris.debug`, so it sits beside a Play install.
- `adb shell uiautomator dump` sees every Compose control with its text or
  label; tap the centre of its bounds with `input tap`. Wait 0.8 s between menu
  levels. The guest's surface is one opaque node; use `screencap` for it.
- `input` has one finger and the emulator console drops multi-touch. For a
  pinch, write a throwaway `Instrumentation` that sends `MotionEvent`s with two
  pointers. Do not keep it in the tree.
- Foldables: `wm size 1080x2400; wm density 420`, then `wm size reset`. Dark:
  `cmd uimode night yes`.
- The app's files: `run-as PACKAGE ls files/iris`; the log is `cache/iris.log`.
  `run-as` does not work on the release build.
- The camera: `-camera-front imagefile:CHART.png -camera-back environment`. The
  chart shows colours, the back camera's room shows which way is up; `adb emu
  rotate` turns the device a quarter, sensors included, whatever
  `cmd window user-rotation lock 0` holds the display at. `dumpsys
  media.camera` says who has a camera open.
- Typing into the guest: `input text` first brings up the on-screen keyboard,
  and the window's resize holds that key down long enough for IRIX to repeat
  it. Send a space, wait 3 s, then short pieces with 0.6 s between.
- Another app over a visible IRIS: `am start --windowingMode 5 -a ACTION`.
- The debug app's monitor: `adb forward tcp:18888 tcp:8888`, then
  `IRIS_MON_PORT=18888 tools/mon.py "vino status"`.
- A machine with a VPro says Starting for about 50 s the first time here, while
  the GPU's programs are made.
- Do not measure or tap while a Cargo build runs: the emulator starves and
  shows "System UI isn't responding".
- Test the minified release too (sign with `~/.android/debug.keystore`): R8
  removes what only JNI calls unless `proguard-rules.pro` keeps it.
- Audio alone: `cargo ndk -t x86_64 -P 30 build --release --example tone` in
  `iris-audio`, push it to `/data/local/tmp`, run with `--amp 0`.
