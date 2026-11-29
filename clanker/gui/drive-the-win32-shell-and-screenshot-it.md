# Drive the Win32 shell on a scratch library, and let it screenshot itself

Status: howto (2026-11-28), `iris-gui/frontends/win32`.

`iris-win32` has the same test hooks as the other shells
(`drive-the-gtk-shell-and-screenshot-it.md`), under its own names.

- **Use a scratch library.** `dirs::config_dir()` on Windows asks the shell
  for the Roaming AppData folder, so there is no `HOME` to redirect as on
  Linux and macOS. `IRIS_GUI_DATA_DIR=<folder>` (read by
  `GuiSettings::data_dir`, every platform) names another root for `gui.json`
  and `machines/`. Without it a test run edits the user's own library in
  `%APPDATA%\iris`.
- `IRIS_WIN32_SCRIPT="step;step;..."`, one step every
  `IRIS_WIN32_SCRIPT_DELAY` seconds (default 2). Steps: a command id,
  `select:NAME`, `page:SECTION`, `tab:details|states`, `set:ID=VALUE`
  (`i:N`, `b:0/1`, `t:TEXT`, `n:NUM`, `c:` for a click), `shot:PATH`,
  `shotw:PATH` (the foreground window: a panel), `dump:library`,
  `dump:browser`, `open:ROW`, `quit`. Added for driving the rest without
  touching the real mouse or keyboard:
  - `key:1c` posts key messages to the display (set-1 scan codes, `e0`
    before an extended one, `+1d`/`-1d` to hold and let go, for chords).
    Keys reach the guest only while it has captured input, so send
    `menu.capture` first; `key:+1d,+38;key:-38,-1d` is the release chord.
  - `wheel:N`, `hover:X,Y` (DIPs; a fake pointer for the full-screen
    chrome, `hover:off` to stop), `size:W,H` (DIPs), `move:X,Y` (pixels),
    `view:ID` (a main-window widget, e.g. `win.light:<light id>`).
  - `type:TEXT` and `answer:ok|cancel|N` drive the task dialog or text
    prompt on screen. Steps keep running while one is up, because the next
    step is scheduled before the current one runs.
  - `shotarea:PATH` grabs the screen over the main window: a pop-up menu is
    a window of its own, so `shot:` misses it. `endmenu` closes it.
  - `dump:display` (capture, cursor clip, picture rect, pan, and since the
    last dump: frames taken from the guest per second, paints per second,
    ms per paint, `gpu=Some(true)` when Direct2D draws on the GPU),
    `dump:window` (rect, DPI, awareness), `dump:chrome`.
  - `benchpaint:N` paints the display N times back to back, uploading the
    whole guest picture each time, and prints ms per frame. Run it once the
    machine shows a picture (a few steps after `toolbar.power-on`).
  - `IRIS_WIN32_THEME=light|dark` for the other appearance.
  - `IRIS_WIN32_RENDER=software` draws without the GPU, as a VM without 3D
    does. `IRIS_WIN32_PRESENT=vsync` waits for the display's refresh on every
    present, as builds before 2026-11-29 did.
- Release builds have no console: run them with
  `Start-Process -Wait -RedirectStandardOutput out.txt` to keep the dumps.
- Wizard buttons are controls, not commands: `set:wizard.cancel=c:`, not
  `wizard.cancel`.
- The wizard's buttons are `wizard.next`, `wizard.back`, `wizard.cancel`:
  `set:wizard.next=c:x` four times makes a default Indy.
- `IRIS_WIN32_ANSWERS="yes;text:foo;choose:1;pick:C:\path"` answers prompts
  without showing them. Task dialogs and the file dialogs are modal and run
  their own message loop, so a scripted step cannot click one.
- `shot:` is `PrintWindow` with `PW_RENDERFULLCONTENT` (flag 2). Without
  that flag the Direct2D surfaces come out black. It does not catch pop-up
  menus.

Gotchas:

- A debug build parks the guest CPU (`debug-builds-never-start-the-cpu.md`);
  use `--profile developer` or `--release` to see the display.
- A script step that finds the shell busy is queued, not dropped, but a
  step issued while a modal dialog is up runs inside that dialog's loop.
- A second launch against the same `IRIS_GUI_DATA_DIR` raises the first
  and exits 0 (`single_instance::is_iris_front_end` asks `tasklist` on
  Windows). Use a separate data dir to run two at once.
- Window places live in the registry (`HKCU\Software\IRIS\win32\Windows`),
  not in the data dir, so a scratch run moves the user's windows too.
- Exit code 0xC0000139 (entry point not found) at start means the binary
  has no manifest, so the v5 common controls were loaded. build.rs now fails
  the build instead (`manifest_required`). The cause was embed-resource
  not finding rc.exe in some runs (it looks through the registry; seen under
  `cargo test`): build.rs now falls back to the newest Windows SDK's rc.exe. A stale build once produced one
  that also ran without DPI awareness; `app::run` sets per-monitor-v2 in
  code as well.
- Presenting (2026-11-29): with `D2D1_PRESENT_OPTIONS_NONE` every
  `EndDraw` blocks the one UI thread until the next refresh: 16.5 ms per
  display paint on a 60 Hz GPU against 0.46 ms presenting at once, and the
  bars wait as well. Every target now uses
  `D2D1_PRESENT_OPTIONS_IMMEDIATELY`; DWM composes every HWND render target
  (they are blt model), so it cannot tear. This was not why the picture
  crawled in a VMware Windows 11 ARM guest (next item).
- Few host cores (2026-11-29): the VM crawl was the emulator holding cores
  it waited with. Pin the process (`$p.ProcessorAffinity = [IntPtr]3` for
  two cores, `1` for one) and time the PROM's menu by `dump:display` once a
  second (frames/s goes to 0 when drawing ends): about 2 s on all cores, 8 s
  on two, over 30 s on one. Per thread (`GetThreadDescription` names them),
  on two cores hptimer's deadline spin took 37-62% of a core and the guest
  spun on REX3 STATUS without yielding; both now `yield_now`
  (`Rex3::guest_waits`, `hptimer` spin), after which two cores drew as fast
  as all. On one core the rest is jitv2 compiling (about 40%). The tester's
  VM was faster after that but still held an empty textport box for over a
  second at 0-1 MIPS (the shell shows "Halted, safe to stop" for a
  0-MIPS window), which a pinned x64 host does not reproduce.
  `scripts/diag/win32-vm-threads.ps1` measures the VM's clock read, yield,
  thread wake, and samples IRIS's threads once a second while it boots.
  In the VM (2 vCPUs on Apple silicon; clock read 23 ns, yield 1.5 µs, wake
  21 µs) only MIPS-CPU was busy through the stall, about 100%, with REX3,
  jitv2-compile and hptimer idle; with `IRIS_JIT_DISPATCH=off` the guest ran
  normally. So the Windows arm64 package is built without jitv2
  (`scripts/dist/package-windows.sh`) until the cause is found. Not the
  GFIFO wake handshake: Rust's aarch64-pc-windows-msvc has no `rcpc`, so
  acquire loads are LDAR and cannot pass the release store before them.
  Suspects to look at first: what differs in jitv2 on Windows arm64 from
  arm64 macOS and Linux (x18 is the platform register on Windows, the
  calling convention, icache flushing), and whether a compiled block can
  loop without returning to the dispatcher and so without counting
  instructions or taking interrupts.
- Open (2026-11-29): a clean quit exits with 0x87A (2170), not 0, in debug,
  developer and CI release builds alike. Bash shows it as 122 (the low byte).
  The message loop ends with WM_QUIT 0, shutdown runs, `process::exit(0)` is
  called; `ExitProcess(0)` gives 0x87A as well, `TerminateProcess(0)` gives 0.
  So something in DLL_PROCESS_DETACH sets it, after IRIS has saved and
  stopped everything. Not yet traced to a DLL; a second instance that exits
  before `AppController::launch` exits 0. Check the egui app for the same.
