# iris-gui

An optional egui front-end for the IRIS SGI workstation and server emulator. It runs the
emulator in-process, draws the framebuffer in its own window, and adds
named-machine storage with autosave, a configuration editor, disk and CD-ROM
management, networking diagnostics, an in-app serial console, and the benchmark.

iris-gui is a separate workspace crate. A plain `cargo build` of the repo
still builds only the standalone `iris` CLI — the GUI's dependencies
(`eframe` / `egui` / `rfd` plus the iris additive features) only land in the
build when you ask for `-p iris-gui`.

Pre-built installers (Windows, macOS, Linux AppImage/deb/rpm) come out of the
Release workflow. None of them carries the egui app any more: macOS ships the
native Mac app (see [The macOS app](#the-macos-app)), Linux the native GTK
app (see [The Linux app](#the-linux-app)) and Windows the native Windows app
(see [The Windows app](#the-windows-app)). The egui app still builds from a
checkout. The Mac App Store build is the Mac
app, sandboxed.

On Linux the file choosers (every 📁 and "Browse…" button) come from the
desktop: IRIS asks the XDG desktop portal (`xdg-desktop-portal` plus a backend
such as `xdg-desktop-portal-gtk`, `-kde` or `-gnome`) and, when there is no
portal, runs `zenity`. GNOME, KDE and most other full desktops have a portal
already. On a system with neither, IRIS says so in a window instead of opening
a chooser: install one of them, or type the path into the field next to the
📁 button. The GTK app uses GTK's own file chooser, which reaches the portal
through GIO. The AppImage carries `libdbus` as well, so the portal is reachable
on hosts whose own `libdbus` is missing or 32-bit, and it carries the Adwaita
icon theme, so GTK's own controls draw on a host that has no Adwaita.

The platform list includes every core profile: Indy, Indigo2 (IP22 and IP28),
O2, Octane, Origin 200, Origin 2000, Onyx2, Fuel, Tezro, Origin 3200 and
Onyx 3000. Graphics choices follow each machine: Newport, GR2, IMPACT, VPro,
InfiniteReality or a serial console. The O2 has its integrated GBE display.
Every profile runs its built-in PROM unless you pick an image.

---

See [FEATURES.md](FEATURES.md) for the complete GUI/core build-feature list,
shared machine configuration, persisted GUI settings, defaults, and conflicts.

## 1. Build and run

### Default build (recommended)

```
cargo run -p iris-gui --release
```

The first build compiles libchdman-rs, the camera backends (nokhwa / V4L),
and Cranelift. CHD and camera support are unconditional in the core; iris-gui
also enables `gpujit` (the REX3 and IMPACT graphics JITs). Device use is configured at runtime.

A debug build (`cargo run -p iris-gui` without `--release`) is fine for
iterating on the GUI itself but uses an unoptimized iris core, which means
emulation will be noticeably slow.

### Features

| Feature | What it does |
|---|---|
| `pcap` | PCAP bridged networking; the Networking tab lists host interfaces. Needs libpcap / a WinPcap-compatible SDK |
| `hostcall` | Host services for IRIX programs over private syscalls 3000-3009. No per-machine setting — the Debug tab just reports it's built in |
| `hostgl` | Host OpenGL for IRIX programs (implies `hostcall`); IRIX's replacement libGL replays its GL calls on the host GPU. macOS (CGL) and Linux (EGL; needs libGL to build, libEGL and Mesa's EGL/DRI drivers at run time; see CHANGELOG) — builds elsewhere but registers no backend |
| `premiere` | `iris/lightning` + `iris/idle-pause` for maximum in-process speed |
| `perfetto` | Perfetto trace recording; the Debug tab gains Start/Stop for a `.pftrace` (see `docs/perfetto.md`) |
| `wgpu` | Experimental GPU-authoritative raster backends in the embedded core. Newport, IMPACT and VPro with `raster = "wgpu"` require explicit `gpu_present = "readback"` because iris-gui has no same-device direct presenter yet |
| `bundled` | Distributed build: hides source-checkout tools such as premiere preparation. Machine TOML storage is shared by source, Release, and App Store builds. Set by the Release workflow |

DaynaPort, Ultra64, IP28/R10000, and the graphics board models are built in.
The `chd`, `camera`, `daynaport`, `ultra64`, `ip28`, `ppmem`, `mips4`, and
`r5k` features have been removed. Ultra64 needs the external gopher64 emulator
and is not in the Mac App Store build.

Core features that change how the executor is built pass straight through to
iris:

```
cargo build -p iris-gui --release --features iris/lightning
cargo build -p iris-gui --release --features iris/jitv2
```

- `iris/lightning` — strips breakpoint checks and the traceback buffer. The
  Release workflow builds with it. The Debug tab is hidden in lightning builds
  (`iris::build_features::LIGHTNING`), since the paths it drives are compiled
  out.
- `iris/jitv2` — the experimental MIPS JIT; nothing in the GUI needs to change.
- `iris/idle-pause`, `iris/tlbstats`, `iris/ci_clock`, `iris/developer`
  — various core tweaks. `iris/r5ksc` and
  `iris/r5ksc_triton` refuse to build.

**Help → Diagnostics** lists what's compiled in.

Packaging iris-gui for a distribution, without network access: see
[Offline and distribution builds](FEATURES.md#offline-and-distribution-builds).

To exercise a GPU raster (Newport, IMPACT or VPro) through iris-gui, build
with `--features wgpu` and set `[graphics] raster = "wgpu"` plus
`gpu_present = "readback"` in the
machine TOML. The capture renderer accepts the synchronized compatibility
frames. The default resident direct mode
remains available only in the standalone `iris` frontend.

### Verify that the default iris build is unaffected

```
cargo build --release                  # builds only the iris binary
cargo tree -p iris | grep -E 'egui|eframe|rfd'   # should print nothing
```

---

## 2. First run

When no machine TOML files exist, the **New machine** dialog opens
automatically. You'll be asked for:

- **Name** — names the machine folder and its TOML file. Until you type
  one it follows the model (`indy`, `o2`, `octane`, …). Conflicts get a
  numeric suffix (`indy`, `indy-2`, …). Names cannot contain path separators
  or reserved filename characters.
- **Machine model** — any of the twelve profiles listed below. **Processor**
  offers the modules the selected machine takes. **Graphics board** offers
  its compatible boards; IP28 starts with IMPACT Solid.
- **PROM image** — defaults to "Use embedded PROM (bundled with iris)",
  which lets iris fall back to its built-in PROM with no disk file
  needed. Each profile selects its own embedded image (the IRIX 6.5.30
  media's for the O2, Octane, Origin and Fuel/Tezro machines); pick a file to
  override it.
- **NVRAM file** — defaults to `nvram.bin` in the machine folder (see Storage) and is
  seeded with default NVRAM on first use for Indy/Indigo2. Other platforms
  use their own flash or RTC layouts. Indigo2 profiles also have a
  **NVRAM EEPROM file**, which stores their PROM environment and MAC.
- **Total RAM** — presets appropriate to the profile. Tick **Advanced:
  configure individual banks** to edit all its banks: two on Fuel, eight on
  Tezro and IP35 brick machines, four elsewhere. Only sizes that profile
  accepts are enabled. O2 kits must be filled from pair A, largest first.
- **Boot disk** — optional path (SCSI #1, or Fibre Channel loop ID 1 on
  Origin 3200 and Onyx 3000). For a fresh install, create a blank
  image afterwards from the SCSI menu (**Create blank HDD image…**).
- **CD-ROM (SCSI #4)** — optional install media.

Click **Create**. The machine is saved to `machines/<name>/<name>.toml` and becomes active. Start it
from the **Machine** menu.

If the NVRAM or motherboard EEPROM has no Ethernet MAC, iris-gui writes one
before boot and holds a
MAC-less machine at the PROM instead of booting IRIX into a network that can't
work.

---

## 3. UI tour

### Layout

The window is split into a **control column** on the left and the **emulator
screen** on the right. The screen shows the live framebuffer once a machine is
running (with an overlay while it is powered off); while the machine is
stopped it shows a summary of the selected machine: its folder, platform,
processor, PROM, NVRAM, memory, drives and network. Paths in the machine
folder are shown relative to it; a path too long for the panel is cut short,
and its tooltip shows it whole. The drives are the ones that machine starts
with: SCSI targets by controller and ID (`1:3` is ID 3 on the second bus, such
as the O2's external connector), the NVMe card and Fibre Channel disks. The
Origin 3200 and Onyx 3000 show no SCSI targets, as they take none. The **VM screen** scale in
the View menu is the maximum draw scale: a larger window (fullscreen, maximised,
resized) centres the picture at that scale, and only a smaller window shrinks it
to fit.

The control column holds, top to bottom: the drop-down menus, the capture
button and hint, the configuration editor, and a status footer (run state,
machine name, MIPS, kernel tick **Hz**, graphics FIFO depth, and the **NET**
light for the internal network, or "No network" on a machine with
a `none` device at `ethernet`).

### Menus

| Menu | Contents |
| --- | --- |
| **File** | New machine… / Switch to machine / Rename current… / Delete current machine / Prepare for premiere… (source builds) / Quit |
| **Machine** | Start / Stop / Reset / Reset NVRAM (fresh PRAM) / Processor (modules supported by the selected profile, applies at next Start) / Save and Restore state / Screenshot… / Serial console… |
| **Memory** | Total presets, plus per-bank submenus |
| **SCSI** | Per-ID submenus for SCSI IDs 1–7 on the first controller (the drives a disc can be loaded into while the machine runs) with context-appropriate actions; other controllers and wide-bus IDs are in the Disks tab. Not shown on the Origin 3200 and Onyx 3000, whose disks are on Fibre Channel. Also per-disk **Commit changes to disk** / **Discard changes** for COW overlays and CHD diffs while stopped |
| **View** | Fullscreen (F11), UI scale, VM screen scale |
| **Help** | Version, Diagnostics (build features), Serial console…, How camera & networking work, Mount the shared folder in IRIX, N64 development board, Licenses, Privacy policy |

The **SCSI** menu is the recommended way to attach / detach / replace
drives. Each ID shows its current state inline:

- *(empty)*: Attach HDD… / Attach CD-ROM… / Create blank HDD image…
- *HDD attached*: Enable/Disable COW overlay / Replace image… / Detach
- *CD-ROM attached*: Eject / Insert disc… / Detach

CD-ROM changes apply to a running guest: loading or ejecting a disc signals
IRIX with a media-change Unit Attention, no restart needed.

### Configuration tabs

| Tab | What's there |
| --- | --- |
| **General** | Platform, CPU, cache model (auto/full/shadow), CP0 Count clock, RTC offset, graphics board (Newport, GR2, IMPACT, VPro, InfiniteReality or none, according to the profile), Newport heads/resolution, PROM, NVRAM, motherboard EEPROM, console log (added to each run, or started over), monitor and serial ports, Ultra-64 test mode, O2 options (O2 only) |
| **Disks** | SCSI devices on every controller the machine has (two on the Indigo2, O2, Octane, SN0, Fuel and Tezro; ids up to 15 on wide buses): image paths, CD-ROM discs, COW overlay, write cache, scratch volume, DaynaPort; Fibre Channel storage on IP35 brick machines |
| **Networking** | Ethernet address (`eaddr`, written to NVRAM on Indy or the NVRAM EEPROM on Indigo2/IP28 while stopped), NAT subnet (applied live, with conflict checks against host interfaces), port forwards (added/removed live), TFTP boot folder and rsh install folder (NAT mode), NFS share, PCAP interface, **Check networking** diagnostics |
| **Memory** | RAM banks and the resulting total |
| **Display** | Display resolution, **Draw on the GPU** (Newport, IMPACT and VPro, in the apps that draw the guest's screen with wgpu: Mac, iPad/iPhone, Android; sets `[graphics] raster`; a new IMPACT or VPro machine has it on and falls back to the CPU where the GPU cannot run it, a Newport has it off; changed while the machine is stopped; a machine that has it on shows it in every app, to turn it off), window scale, headless, audio on/off, host audio system and buffering, speaker count (Tezro), recording to a WAV file instead of the sound card, keyboard shape (ANSI/ISO/JIS) |
| **Video-In** | VINO source: **off** (default), **test_pattern**, **camera** (with a Test Camera preview), **black**; standard; camera index |
| **Performance** | Thread affinity and per-thread core pinning, processor count, jitv2 compile threads (automatic or fixed) and persistent code cache, VNC server and its password file. See [Performance](#performance) |
| **Debug** | Build features (including the REX3, GR2 and IMPACT graphics JITs and jitv2), GDB stub port, Perfetto trace Start/Stop (`perfetto` builds), capture renderer, idle park, devlog spec. Hidden in lightning builds |
| **CI / Automation** | CI socket, `--ci-display`, serial transcript, SCSI interrupt deferral |
| **Advanced** | Platform flash files and console selection, node/C-brick counts, L1 settings, the Fuel's USB keyboard and mouse, the Tezro's audio card, and the expansion each machine has room for: XIO PCI boards (Octane), NVMe (O2, Octane), Fibre Channel disks (Octane, IP35), virtio serial ports and a virtio-9p host folder share (Indy, Indigo2, Octane, Tezro; the share needs a Unix host); renderer/raster settings, serial sockets/logs, stream Ethernet, JIT compile mode and diagnostics; a complete TOML editor with validation |
| **Benchmark** | The bare-metal benchmark suite, run in-process on a headless machine (see `bench/README.md`) |

### Platforms

All twelve profiles share the configuration editor:

| Platform | CPU | PROM |
| --- | --- | --- |
| **SGI Indy (IP24)** | R4400 / R5000 | built-in, or your own image |
| **SGI Indigo2 (IP22)** | R4400 / R5000 | built-in, or your own image |
| **SGI Indigo2 IMPACT (IP28)** | R10000 | built-in, or your own image |
| **SGI O2 (IP32)** | R5000 / R10000 / R12000 | built-in, or your own image |
| **SGI Octane (IP30)** | R10000 / R12000 / R14000 | built-in, or your own image |
| **Origin 200 (IP29)** | R10000 / R12000 | built-in, or your own image |
| **Origin 2000 (IP27)** | R10000 / R12000 | built-in, or your own image; optional BaseIO PROM |
| **Onyx2 (IP27)** | R10000 / R12000 | built-in, or your own image; BaseIO PROM for graphics console |
| **Fuel (IP34)** | R14000 | built-in, or your own image |
| **Tezro (IP53)** | R16000 | built-in, or your own image |
| **Origin 3200 (IP35)** | R12000 | built-in, or your own image |
| **Onyx 3000 (IP35)** | R12000 | built-in, or your own image |

An O2's memory is DIMM-pair kits (32, 64, 128 or 256 MB, filled from pair
A) rather than free-form banks, and the pickers only offer those sizes.

New Machine and the machine settings also choose how many processors a machine
has and, on the Origin 2000, Onyx2, Origin 3200 and Onyx 3000, how many node
boards or C-bricks. Only counts the machine takes are offered.

Switching profiles selects the new machine's default processor, graphics and
RAM preset. Review attached disks and expansion boards before starting; a board
that does not fit the new machine is reported by configuration validation.

A new Octane has a DIVO, SGI's digital video board, whatever its graphics.
Settings → Cards takes it out, adds others and chooses what its input sees.

Use **Advanced** for platform flash stores and serial-console selection.
Optional or diagnostic keys can also be edited in **Complete configuration
(TOML)**. **Validate and apply** checks the draft before replacing the saved
settings. A draft cannot be applied while the guest runs or after another
control changed the current settings; reload it first. Changes take effect on
the next start. Hardware availability still depends on the core build features
(for example, GPU rasterisation needs `iris/wgpu`).

### Performance

The **Performance** tab collects the knobs that decide how much of the host the
emulator costs — useful on a two-core laptop or a mini PC, where the defaults
are not always the right trade:

| Setting | Effect |
| --- | --- |
| **Pin threads to cores** | Keep the CPU, graphics and refresh threads on separate host cores. Helps when there are cores to spare; on a two-core machine it costs more than it saves, so leave it off |
| **Processors** | Emulated CPUs. Octane supports one or two; Tezro supports one, two or four, subject to the chosen module |
| **JIT compile threads** | How many threads jitv2 builds pages with. **Automatic** (the default) gives one per emulated CPU, at most four, and follows the processor count; untick it to fix a number. The automatic size is capped by the host's usable CPUs, one of which is kept for the emulator's device threads |
| **Keep compiled code between runs** | jitv2's persistent page cache, and its folder |

The frame path is built for the same reason. The renderer publishes only the
band of scanlines that changed since the frame on screen, the GUI uploads just
that band, and it sleeps between frames instead of polling — a settled desktop
costs no texture upload at all, and a blinking cursor costs one row.

### VNC

Set **Serve on** in the Performance tab (a port for `127.0.0.1`, or
`host:port`) and the machine's screen is served over the network with keyboard
and mouse, for as long as the machine runs. Anyone who can reach the port
controls the guest unless **Password file** names a file holding a password
(only its first 8 bytes count; with no file set, the `IRIS_VNC_PASSWORD_FILE`
and `IRIS_VNC_PASSWORD` environment variables are tried). The password does
not encrypt the session, so keep the server on the loopback or tunnel it.
**Frame rate** caps how often a connected viewer is sent a frame; lower costs
less host CPU. The server starts with the machine and stops with it, and a
port that is already in use is reported rather than failing the start.

### Input and shortcuts

Click the screen to capture mouse and keyboard. Keys are sent by **physical
position**, so IRIX's own `keybd` layout applies on top.

| Keys | Action |
| --- | --- |
| **Ctrl+Alt** (macOS: **Option+Command**) | Release capture |
| **Ctrl+Alt+Esc** | Release capture (fallback) |
| **F11** (the Mac app: **Ctrl+Cmd+F**) | Toggle fullscreen |
| **Ctrl+Alt+F11** | Send F11 to IRIX |
| **Ctrl/Cmd+F12** | Pick a disc and load it into the first CD-ROM drive |
| **Ctrl/Cmd + =**, **−**, **0** | Zoom UI in / out / reset |

Ctrl+C / Ctrl+X / Ctrl+V reach the guest while captured (egui would otherwise
turn them into clipboard commands), and switching away from the window releases
capture after a short grace period.

### Serial console and networking help

**Serial console…** (Machine and Help menus) opens an in-app IRIX serial console
connected to the selected platform console: channel B on Indy/Indigo2,
channel A on O2/Octane/SN0, or the selected L1/IOC3/IOC4 connection on IP35.
The default L1 port is `127.0.0.1:8882`; serial A and B default to 8880 and 8881.
Networking has a "check / fix guest networking" flow that compares `ec0`
against the NAT subnet and can issue the IRIX commands to fix it, and a mount
helper that shows the exact `mount` command for the NFS share (including the
PCAP-mode NFS IP).

---

### The Windows app

`iris-win32` is the native Windows front end, written against Win32 with
Direct2D instead of egui. Build and run it from a checkout with
`cargo run -p iris-gui-win32 --release`. It is what the Windows installer
and portable zip carry, on x64 and arm64; installing over an older IRIS
replaces `iris-gui.exe` with `iris-win32.exe`.

It has a menu bar (File, View, Machine, Devices, Tools, Help), a command bar
whose buttons follow what the machine is doing, the library on the left, the
machine's page or its screen on the right, and a status bar with a light for
each device. It follows the system's light or dark setting and accent colour.
A click on the guest's screen captures the mouse and keyboard and Ctrl+Alt
releases them; Settings can switch the pointer to Follow mode instead, and
the status bar says in its quiet colour how to give the mouse back. F11 is
full screen: it gives the whole screen to the guest, the pointer at the left
edge slides the library in over it and at the bottom edge brings the status
bar back, and Show Library (Ctrl+Shift+L, once the guest has let the keyboard
go) puts the library beside the guest for good, as it sits in a window.
[docs/gui-shell-win32.md](docs/gui-shell-win32.md) describes how
it is built and what it does not do yet.

---

### The Linux app

`iris-gtk` is the native Linux front end, written with GTK 4 and libadwaita
instead of egui. It needs GTK 4.12 and libadwaita 1.5 or newer. Build and run
it from a checkout with `cargo run -p iris-gui-gtk --release`.

It is what the Linux downloads carry: the AppImage, the deb, the rpm, the Arch
package and the tarball, on x64, arm64 and riscv64. Their names did not change
(`IRIS-gui-linux-<arch>-<version>`), and neither did the deb's and rpm's
package name, so installing one upgrades an older IRIS in place; what changed
is the program inside, `/usr/bin/iris-gui` becoming `/usr/bin/iris-gtk`.

It has the library as a sidebar, with the machines grouped by family and by
the folders you make, each row showing the machine's picture, its model and
its own Start button; the header bar follows the machine, as the Mac app's
toolbar does, with the machine's name and model in the middle and the list of
machines under it. A stopped machine's page shows its last screen with Power
On over it, then Details (the hardware, with Browse Files beside a disk) or
Saved States. The status bar under it has the run state, the executor, and a
light for every disk, CD-ROM, the network and audio, each opening what it
stands for. Everything else is in the header bar's menu, as GNOME has no menu
bar: the machine's power actions, the view, the library, the tools and the
help pages, with the same shortcuts as elsewhere (Ctrl instead of Command).

The machine settings, the New Machine wizard and Preferences are the same
forms the Mac app draws, in libadwaita's rows. The guest's display is drawn
at Actual Size, Scale to Fit or Stretch, sharp at whole multiples, and a
dual-head Newport draws both heads side by side, head 0 taking the input.
Full screen hands the window to the guest and puts the library away; the
library button brings it back beside the display, and leaving full screen
restores what the window had. While the display holds the mouse, the status
bar says which keys give it back.

The settings also carry what only the egui app used to offer, as the Mac
app's do: **New disk image** beside a
SCSI target makes a blank raw or CHD image in the background, with progress
and cancel, and never replaces a file; a disk can be a **scratch volume**
with a size, or have its **write cache** turned off; a CD-ROM keeps a
**changer** of further discs; a DaynaPort has its own **Ethernet address and
subnet**; **Guest clock starts at**, on the Machine page, sets the moment
the guest's clock begins (in UTC, with the host's own clock a button away);
the Network page serves a folder over **TFTP** or
**rsh** beside the NFS share; and **Tools > Set MAC Address** writes the
address the PROM reports into the machine's NVRAM or EEPROM. The benchmark
window shows DMIPS, guest MIPS and accuracy as figures, each category's rate
against the reference, and the machine the run was made on.

**The mouse** is captured by a click on the display, as on the other apps, and
Ctrl+Alt gives it back; the hint appears the first time. GTK 4 has no pointer
lock of its own, so the capture is made below it: on Wayland through the
`pointer-constraints` and `relative-pointer` protocols, bound on GDK's own
connection, and on X11 through a confining `XGrabPointer` with the pointer
warped back to the middle of the display. A desktop that will not allow either
is not left without a mouse — the pointer mode falls back to Follow, which
steers the guest's pointer to wherever yours is, and a message says so.
Preferences > Mouse chooses between the two deliberately; Follow also suits
remote desktops such as RustDesk, which move the pointer without reporting
motion. The keyboard reaches the guest while the display is focused, and the
keys are sent by position, so the guest's own keyboard layout applies.

### The macOS app

`IRIS.app` in the macOS downloads is the native front end, written with
AppKit instead of egui. It needs macOS 11 or later. It is what the macOS
packages ship (the dmg and zip of each release and nightly). Dragged into
Applications, it replaces an older download's egui IRIS.app and finds the
same machines. The egui app still builds from source on macOS
(`scripts/dist/macos-bundle.sh`) and shares the same machines, settings and
preferences, so use one or the other at a time. The Mac app has the library, the summary
page, the guest display (Metal), the machine settings, the new-machine
window, saved states, the serial console, Check Networking, the benchmark,
the camera test and Preferences, with SF Symbols and the system's light and
dark appearance. The machine settings include Video In (the Indy's camera),
Cards (the option cards a machine has a slot for, such as the O2's Analog A/V,
Octane Personal Video, DIVO and RAD, with a source for each video input),
Machine details, Devices, and Logs and testing (between them every other setting
of the configuration file, and any device it can have, with its options)
and Performance (thread pinning, the JIT, the VNC server), and the rows the
Linux app's section lists: blank disk images, scratch volumes, the write
cache, CD changers, DaynaPort addresses, the guest clock, TFTP and
rsh, and **Tools > Set MAC Address**. A dual-head Newport draws both heads
side by side, head 0 taking the input, and the benchmark shows its figures
rather than a text report.

The library is a sidebar, as in Finder, with its button next to the window
buttons and **New Machine** at its foot. After it, the machine capsule shows
the selected machine's picture, name and model; the library switches
machines. The toolbar follows the machine: a stopped machine offers
Duplicate, Delete, Browse Files, Settings and Start; a running one Save
State, Screenshot, Discs (only with a CD-ROM drive), the serial console, and
the power buttons as VMware has them: **Shut Down** with **Power Off** in its
menu, **Restart** with **Reset** in its menu. Shut Down and Restart type
IRIX's `shutdown` on the serial console, so a shell must be logged in there.
Power Off stops the machine at once and Reset stops it and starts it again;
both ask first while IRIX is busy. Pressing and holding Shut Down, in any of
the native apps, is Power Off too, and always asks. When IRIX powers off, the machine stops by
itself a moment later.

The menu shortcuts follow the Mac's own: **Ctrl+Cmd+S** shows or hides the
library, **Ctrl+Cmd+F** enters full screen (F11 is Show Desktop on a Mac),
and **Option+Cmd+C** opens the serial console. Shut Down and Detach Display
have no shortcut, so neither happens by accident.

A stopped machine's page shows its last screen with a large Start button,
sized so the whole page fits the window, then **Details** (the hardware, with **Edit
Settings…**) or **Saved States**: a timeline of the machine's saved states,
each with the screen it was saved at. Each library row has its own Start
button, and a right-click on a row offers Start, Settings, Browse Files,
Duplicate, Rename, Delete and Show in Finder. The status bar shows the speed
and the disk and network lights; it says when a machine is stopping or
applying disk changes, and how to release the mouse while it is captured.

The **Display Size** button in the toolbar (also the View menu and
Preferences) picks how the guest display is sized. **Windowed Actual Size**,
the default, is one guest pixel to a point, sharp: the window takes the
guest's size, and has scroll bars when the screen has no room for all of it or
you make the window smaller (the scroll wheel scrolls it while the mouse is not
captured); it can't be dragged larger than the guest's screen. **Scale to Fit**
keeps the aspect ratio, and so does the window while you drag its edge, so
there is never black around the picture. **Stretch** fills the window whatever its shape; scaled,
the picture is smoothed only at fractional sizes. The window snaps to the
picture when you pick a size, when the guest changes resolution, and when you
let go of the window's edge. **View > Size Window to Display** does it at any
other time. **Full Screen** (also the window's green button) gives the display
the whole screen, scaled to fit even if its size in a window is Actual Size: it
hides the
toolbar and menu bar until the pointer reaches the top, puts the library away
(the pointer at the left edge slides it in over the display; the library
button brings back the sidebar) and slides the
status bar down to a thin line, bringing it back when the pointer comes near
the bottom edge. In a window, with the library hidden, the pointer at the
window's left edge slides it in as a floating panel. A disk's or CD-ROM's
icon in the status bar opens that device's menu.

Settings pages have no subtitles; a field's help is its tooltip. Memory is
one amount on the Machine page, offering only what the machine can hold (the
banks are under Advanced), and the machine types are grouped as Workstations
and Servers. **New Machine** is a wizard: the machine type, name and
hardware, disks, then a summary before Create. A hard disk named inside the
new machine's folder (`disks/scsi1.raw` unless changed) is made as a blank
4 GB raw image when the machine is created; a `.chd` name, or a disk elsewhere,
must already exist (make a blank CHD from Settings → Disks).

It also has a **disk browser**: the Browse Files button next to a disk on the
summary page, Browse Files in the toolbar, the library row's right-click menu,
or a click on a disk's status light opens the disk. It shows the partitions
and their files, exports files, folders and `.tar`/`.tar.gz` archives,
imports files and folders (unpacking `.tardist` and tar archives unless told
not to; optionally converting DOS line endings to Unix ones), and edits text
files, names, permissions and owners on EFS and XFS. Files dragged from the
Finder onto the list are imported. Moving files between folders is not there
yet.

- **While the machine runs** the disk is read through the machine, as IRIX
  sees it, and opens read-only;
  what it shows can be a few seconds behind what IRIX has written. Stop the
  machine to change files; the browser closes when the machine stops.
- **CD-ROMs** open read-only.
- **XFS** that IRIX did not shut down cleanly opens read-only, with **Replay
  Log** to apply the log as IRIX would at its next mount; after that it can
  be edited.

Over a remote desktop (RustDesk, Screen Sharing) a captured mouse does not
move the guest's pointer, because those tools move the Mac's pointer without
reporting motion. Set **Preferences > Mouse** to *Follow the Mac pointer*:
nothing is captured, the guest's pointer is steered to wherever yours is over
the display (it trails fast moves a little), clicks and the wheel go with
it, and the keyboard reaches the guest while the display is focused (Command
shortcuts stay with the Mac).

Closing the window (File > Close) leaves the app and its machine running;
the Dock icon brings it back. Quit (Command-Q) asks first while a machine
runs. Only one copy of IRIS runs at a time: opening it again brings the
running one forward.

The **Devices** menu lists each disk and CD-ROM with what it can do now:
change or eject a disc, mount it in IRIX, browse it, and commit or discard a
disk's copy-on-write changes. The Help menu has the guide to mounting the
shared folder (with the command for this machine), camera and networking,
the Ultra64 board, the licenses and the privacy policy.

Build and run it from a checkout with `cargo run -p iris-gui-appkit`, or
make the app with `iris-gui/frontends/appkit/scripts/bundle.sh` (see the
script's `--help`).

### The iPad and iPhone app

The iPad and iPhone app (`iris-gui/frontends/uikit`, UIKit over the same
controllers as the Mac app) needs iOS or iPadOS 17 or later, on any iPad or
iPhone: an A-series chip is enough, since the CPU always runs interpreted
(iOS allows no JIT). It has what the Mac app has, laid out for an iPad; what
differs on an iPhone follows the list.

- **The library** is the sidebar: folders and families, a long press for a
  machine's commands, **New Machine** and **New Folder** at its top. In a
  wide window (landscape) it sits beside the machine; in a narrow one
  (portrait, Split View) it slides over on demand and closes once a machine
  is picked. It steps aside when a machine starts, so the guest's screen
  has the whole width, and comes back when the machine stops if the window
  is wide. The sidebar button shows and hides it.
- **The machine side** shows the summary page while the machine is stopped
  (its last screen, Details and Saved States, side by side when there is
  room) and the guest's screen while it runs. The navigation bar has the Mac toolbar's buttons for the machine's
  state, and **More** holds what the Mac's menu bar has: Machine, Devices
  (discs, copy-on-write commit and discard), View (actual size, fit,
  stretch, full screen, the serial console), File, Tools (Check Networking,
  the benchmark, diagnostics, NVRAM, MAC address) and Help.
- **The status bar** has the run state, the speed and the device lights; a
  light opens its device's menu.
- **Sheets** take the place of the Mac's windows: machine settings, the New
  Machine wizard, blank disk images, the disk browser, Preferences, Check
  Networking, the serial console, the benchmark and the help pages.
- **Display size** (More › View, or Preferences): **Fit**, the default
  here, fills the space (sharp only at whole multiples, or always with
  **Whole multiples only**). **Actual Size** is one
  guest pixel to a point when that fits, as on the Mac. An Indy's 1280 x 1024
  never does on an iPad, so it is then one guest pixel to one screen pixel:
  640 x 512 points on a 2x screen, pixel-exact and sharp. **Stretch** fills
  the space whatever the shape.
- **Pointer.** The guest's pointer follows the finger, as Follow mode does on
  the Mac. A tap clicks, a drag holds the left button, a two-finger tap is
  the right button and a three-finger tap the middle one; two fingers
  dragged scroll. A trackpad or mouse moves the pointer, clicks with its
  own buttons and scrolls; the iPad's own pointer hides over the guest's
  screen, so only the guest's is seen.
- **Zoom.** Pinch the guest's screen to zoom in, up to two points for each
  guest pixel. While it is zoomed in, two fingers dragged (or a trackpad's
  scrolling) move the picture about and do not scroll the guest; pinch back
  out to fit it again.
- **Capture.** With a mouse or trackpad connected, the capture button in the
  keys bar (or Capture in the More menu) locks the iPad's pointer and sends
  the mouse's own movement to the guest, as a captured mouse does on the
  Mac: nothing is lost at the screen's edges, and IRIX's acceleration
  applies. Tap the button again, or press Ctrl+Alt, to give it back. iPadOS
  grants the lock only to a full-screen app in front, not in Split View or
  Slide Over; there the pointer keeps following.
- **Keyboard.** A hardware keyboard's keys go to the guest by position. The
  keys bar above the status bar has Esc, and Ctrl, Alt and Shift as latches
  (tap to hold, tap again to let go), Ctrl+Alt+Del and F1 to F12; the
  buttons for capture and the on-screen keyboard, which types US keys, stay
  at its end while the rest scrolls. The screen
  and the bars move up above the on-screen keyboard while it shows.
- **Files.** Machines and disks live in the app's Documents folder, which the
  Files app shows as *On My iPad › IRIS* and Finder shows under the iPad's
  Files tab: copy a machine's folder from a Mac into `machines/`. Disk
  images, discs and ROMs can also be picked anywhere the Files app reaches
  (iCloud Drive, a USB drive); IRIS keeps access to them across launches.
- **Going to the background.** iPadOS stops an app in the background and
  may end it, which a running guest would take as a power cut. So when IRIS
  leaves the screen with a machine running, it saves the machine's state as
  `suspended` and stops it, the guest kept still in between so the state and
  the disks agree. Back in IRIS (or after iPadOS ended it), it offers to
  resume the machine from that state. Until it is resumed, Power On says
  Resume and does the same; to start it cold, delete the suspended state
  under Saved States first. Save State is there only for a machine whose
  disks a state holds (raw images with copy-on-write).

**On an iPhone** (and in an iPad's narrowest Split View) the library and the
machine are two pages: the app opens on the library, picking a machine goes
to its page, and the back button returns. The navigation bar keeps Settings
and Power On for a stopped machine, the disc menu and Shut Down for a running
one (press and hold it to switch the machine off at once, after a question);
the other toolbar buttons are in **More**, and the keys bar scrolls
sideways to reach its last keys. The guest's screen is fitted
to the phone, so pinch to zoom in to read it, and turn the phone sideways for
a larger picture.

On an iPhone Duo the closed screen is that phone layout, beside the strip
the system keeps for the camera and the clock. Opening it gives the wide
layout, the whole toolbar and the guest's screen fitted to the inner screen;
a running machine carries on through opening and closing. Seen in the
simulator only.

The app has been run on an iPhone (a 17 Pro Max); not yet on an iPad.

The guest's screen is drawn by wgpu on Metal straight into the view. A
machine whose `[graphics] raster = "wgpu"` (Newport, IMPACT, VPro) also
rasterises on that GPU, and its frames then never leave it. That is checked
on Apple-silicon Macs only: the iOS simulator's GPU cannot run the rasters
(the machine refuses to start and says so). On an iPhone 17 Pro Max an
IMPACT machine drew its PROM's screens that way; nothing past them was tried.

The IndyCam can show the device's camera: set the machine's Video In source
to **camera**. Camera 0 is the front camera, 1 the back one, and an external
camera on an iPad comes after them. The picture is kept level as the device
turns, and the middle 4:3 of it is used. **Camera Test…** in the More menu's
Tools shows what the running machine's camera setting gives, and is where
iOS asks for permission the first time; **Flip Camera** there shows the other
camera, without changing the setting. The iOS simulator has no camera. On an
iPhone the front camera has been seen in Camera Test, not yet in IRIX.

Not on the iPad or iPhone: the JITs, PCAP networking, host OpenGL, the Ultra64 board, the detached
display window, and Show in Finder.

Build and install with `iris-gui/frontends/uikit/scripts/bundle.sh` (it needs
`rustup target add aarch64-apple-ios aarch64-apple-ios-sim`). `--sim
--install` puts it on the booted simulator. The app runs on both iPads and
iPhones; `--ipad-only` leaves iPhones out. For a device, sign in to Xcode
with your Apple ID, let Xcode make a development provisioning profile for
the bundle id (`io.github.danifunker.iris`, the App Store app's, which only
its team can sign; anyone else passes their own with `--bundle-id`),
turn on Developer Mode on the device, and run

```sh
iris-gui/frontends/uikit/scripts/bundle.sh --sign "Apple Development: ..." \
    --provisioning-profile PROFILE.mobileprovision --install "device name"
```

For App Store Connect, sign with an Apple Distribution identity and an App
Store profile and add `--ipa`; the App ID wants the Increased Memory Limit
and Extended Virtual Addressing capabilities. The App Store workflow
(`.github/workflows/appstore.yml`, platform *iPad* or *both*) does this and
uploads the build to TestFlight; the iPad and the Mac app are one App Store
app with one bundle id, each platform with its own version (the iPad's is in
`scripts/dist/appstore-ipad-version`). An upload is one build for iPads and
iPhones. App Store Connect does not let a later build drop a device family
an approved one had, and asks for iPhone screenshots before a version with
iPhones goes to review; TestFlight builds need neither.

### The Android app

The Android app (`iris-gui/frontends/android`, Kotlin and Jetpack Compose over
the same controllers) is for tablets, foldables, Chromebooks and Googlebooks
with Android 11 or later and a 64-bit ARM or x86 processor. Unlike on the
iPad, the JITs are on. It has what the iPad app has, with these differences:

- **The library** is beside the machine in a wide window and a drawer in a
  narrow one, such as a folded foldable. Folding does not stop a machine.
- **The guest's screen** is drawn by wgpu with Vulkan straight into the
  window.
- **Touch** works as on the iPad. In addition, pinching enlarges the guest's
  screen, two fingers dragged then move it, and **Whole Screen** in the keys
  bar goes back.
- **Files.** Android gives an app paths only in its own folder, so a disk
  image picked elsewhere is copied in, and needs that much free space. The
  Files app shows IRIS's folder as **IRIS**: put a large image into `images/`
  there and pick it from there, and it is used in place. **Uninstalling the
  app deletes this folder and every disk in it**; copy out what you want to
  keep first.
- **Leaving the screen** with a machine running suspends it, and IRIS offers
  to resume it when you return. Until then its button says **Resume**; to
  start it cold, discard the suspended state under Saved States first. Beside
  another app in split screen it runs on.
- **Saved states** can be made only for a machine whose hard disks are all
  copy-on-write `.raw` or `.img` images. A state does not hold any other disk,
  so going back to it would damage the disk.

- **The camera.** Set an Indy's Video In source to **camera**: camera 0 is the
  front camera, 1 the back one, and others come after them. The picture is
  kept upright as the device turns, and the middle 4:3 of it is used. IRIS
  asks for permission when a machine or **Camera Test…** (More > Tools, while
  a machine runs) first wants a camera, and says so if it is refused; allow it
  then in Android's settings for IRIS. The camera is let go of while IRIS is
  off the screen. While Camera Test is open it has the camera, and the
  machine has it back afterwards.

Not on Android: PCAP networking, host OpenGL and the Ultra64
board.

`scripts/dist/package-android.sh --debug` builds an APK to install with
`adb install`. [docs/gui-shell-android.md](docs/gui-shell-android.md) describes
the build and how the app works, and
[scripts/dist/README.md](scripts/dist/README.md#google-play) how it gets to
Google Play.

## 4. Storage model

### Where things live

The storage root is `<config dir>/iris`: `~/Library/Application Support/iris`
on macOS, `$XDG_CONFIG_HOME/iris` (default `~/.config/iris`) on Linux, including
AppImage builds, and `%APPDATA%/iris` on Windows. Mac App Store builds use
Foundation's container home, so the root is inside
`~/Library/Containers/<bundle id>/Data/Library/Application Support/iris`.
The iPad app's root is its Documents folder.

```text
iris/
├── gui.json
└── machines/
    ├── indy/
    │   ├── indy.toml
    │   ├── nvram.bin
    │   ├── nveeprom.bin
    │   └── disks/
    │       └── scsi1.raw
    └── indigo2/
        ├── indigo2.toml
        └── disks/
```

`gui.json` holds GUI preferences and the active machine name. Each machine's
TOML file is its configuration source, using the same `MachineConfig` schema
as the standalone `iris` CLI. At launch, the GUI lists
`machines/<name>/<name>.toml` and selects the last opened machine. If that
machine is unavailable, it selects the first available machine or opens
**New machine** when the list is empty. Invalid TOML files produce visible
errors and remain untouched.

The selected machine folder is the emulator's working directory. Config paths
inside that folder stay relative to it, including files selected with **Browse**:

```toml
prom = "(embedded)"
nvram = "nvram.bin"
nveeprom = "nveeprom.bin"

[[devices]]
type = "hdd"
at   = "scsi0/t1"
path = "disks/scsi1.raw"
```

New disk images default to `disks/scsiN.raw`. External images stay in place;
the TOML keeps them as absolute paths (`/Volumes/Media/root.chd`), exactly as
selected or typed. A hand-written relative path such as `../../media/root.chd`
is also preserved as written.
The same resolution applies to disc changers, NFS shares, TFTP and rsh folders, serial
logs, ELF binaries, test dumps, filesystem CI sockets, and JIT cache folders.
TCP CI addresses and network interface names retain their original spelling.

NVRAM and motherboard EEPROM default to separate files in each machine folder.
App Store CHD diffs use that machine's `chd-diffs/` folder. Security-scoped
bookmarks remain in `gui.json` and use resolved absolute paths, including
external resources reached through `..`.

To run the same machine with the CLI, change to its folder and pass its TOML:

```sh
cd "$HOME/Library/Application Support/iris/machines/indy"
/path/to/iris --config indy.toml
```

### `gui.json` shape

```json
{
  "ui_scale": 1.25,
  "vm_scale": 0.75,
  "language": "",
  "active_machine": "indy",
  "recent_configs": [],
  "last_config": null,
  "bookmarks": {},
  "disk_folders": []
}
```

`language` is a folder name under `iris-gui/locales` (View → Language);
empty follows the system language.

The legacy `recent_configs` and `last_config` keys remain compatible with
older preferences. Machine configurations are never serialized into this JSON.
The File menu has no TOML import or export actions: place a machine TOML in its
matching folder instead. **Prepare for premiere** uses the existing machine
TOML; it no longer creates a separate exported config.

### Autosave and machine management

Config edits save to the active TOML after **~600 ms of inactivity**. Hard
flushes also occur before **Start**, **Quit**, **Switch to machine**, and
**Rename current**. Preference saves do not rewrite machine TOMLs. Selecting
or starting a machine rereads its file, so external edits take effect too.

Switching, creating, renaming, and deleting machines require the emulator to
be stopped and its queued file operations to finish. Renaming moves the
machine folder and renames its TOML together, retaining its disks and
battery-backed state. Deleting removes the TOML registration and retains the
folder's disk and NVRAM files. Retained folders reserve their names to prevent
accidental reuse.

### Migration

On the first launch with machines embedded in `gui.json`, the GUI keeps
`gui.json.pre-toml.bak`, writes each machine to its TOML folder, and removes
only the machine payloads from the preferences. It copies battery-backed
state into each machine's folder, preserving PROM settings and MAC addresses.
Existing disks stay in place and their paths become relative. App Store CHD
diffs are copied from the shared redirect into the machine's redirect, and
the original files remain available for rollback. Names that cannot be used
as folder names receive deterministic safe names.

A legacy `last_config` pointer also migrates once into a machine folder; its
source TOML stays untouched. If migration fails, the original JSON and its
backup remain intact, and preference writes stop until the error is resolved.


---

## 5. Crash and corruption safety

The iris core occasionally calls `std::process::exit` directly. From a
GUI host that's terminal — `catch_unwind` can't intercept it. iris-gui
guards every reachable exit:

| Exit site | When | iris-gui guard |
| --- | --- | --- |
| SCSI attach failure in `Machine::new` | configured image file missing | **Pre-flight**: `summary::missing_disks()` runs before sending `Cmd::Start`, on the selected machine's SCSI targets (none on the IP35 bricks). If any image is missing, a modal lists them by controller and ID with **Cancel / Edit Disks tab / Detach missing & start**. An unreadable NVMe or Fibre Channel image stops the start with a message instead. |
| PowerOff handler (`machine.rs`) | IRIX `halt` finishes | iris-gui sets **`IRIS_EXIT_ON_POWEROFF=0`** in `main()`. iris skips the `exit(0)`; the machine is still stopped cleanly. |
| CI socket `quit` (`ci.rs`) | CI tab enabled | Same env-var guard. |
| Anywhere a `Machine` method panics | such as a bad image or a parse failure | **Worker thread `catch_unwind`** in `handle.rs` around `Machine::new`/`start`/`stop`. The worker stays alive and emits `Evt::Error` instead. |

Behavior of the standalone `iris` binary is unchanged — it doesn't set
the env var, so the soft-power-off `exit(0)` still happens as before.

On Windows, `iris::crash_diag` records otherwise-silent deaths (e.g.
`0xC000041D`) with a symbolised stack in `iris-crash.log`.

### Single instance and TCP ports

iris binds the monitor (`8888`) and the serial listeners (`8880` and `8881`, the
L1 on `8882` where there is one) on loopback, so two emulators can't share a host
unless their configs give them other ports (`monitor_port` and the `serial`
devices' `tcp:` backends, which the Host ports settings edit; the serial console
window follows `machine.console`). On
startup iris-gui terminates a still-running previous instance (Unix; tracked
with a pidfile) to reclaim those ports. A crashed instance needs no cleanup —
the OS frees its ports.

If a port is still taken, the bind fails soft: the serial channel falls back to
a null backend and the machine boots without it.

### Safe-stop dialog

Clicking **Stop** invokes `safe_stop::evaluate`. If the CPU has halted (clean
shutdown or idle at the PROM) stopping is always safe. Otherwise the decision is
made **from config**: an abrupt power-off only risks the on-disk image when
some attached device writes through to its **base image** — i.e. a plain
read-write hard disk. If one is attached, a modal lists the affected `scsi` IDs
with **Cancel / Send IRIX halt / Force stop**.

These cases are treated as safe:

- **CD-ROM** — read-only.
- **COW overlay** (`overlay = true`) — writes go to a `{path}.overlay`
  sidecar; the base image is never modified.
- **Scratch volume** (`scratch = true`) — a transient host-side file.
- **CHD** (`*.chd`) — writes go to a `.diff.chd` sidecar; the base CHD is
  never modified.

"Send IRIX halt" uses the machine's console port and writes `halt\n`. This requires a guest shell ready to accept it.

### NVRAM persistence

Normal **Stop**, **Quit**, and guest power-off save the DS1386 NVRAM and, on
Indigo2, the motherboard EEPROM. Writes use a temporary file and replacement
so a failed save preserves the previous image. Forced process termination
bypasses Stop; use `rtc save` / `nveeprom save` before terminating a process.
See [Battery-backed state on Stop](clanker/devices/nvram-persistence.md).

### Disk synchronization on exit

CHD diffs are folded back into their base images when you quit ("Synchronizing
disks…", with per-disk progress). Under the macOS App Sandbox the fold needs
write access to the *folder* holding the CHD, which is why the App Store build
asks for folder grants (`clanker/macos/chd-fold-needs-folder-grant-not-file-grant.md`).

A compressed CHD is rebuilt in full every time the machine stops, so the wait
depends on the codecs, not on how much the guest wrote. chdman's default for
hard disks (lzma first) is the slowest: about 2.5 minutes for a 4 GB IRIX disk
on an Apple M1. The Mac app points such disks out on the machine page and
offers **Convert…** there and in the Devices menu (**Convert for Quicker
Stops…**), with the machine stopped:

- **zlib** (offered first) keeps the file about the same size. Each stop still
  rebuilds the disk, but faster (about 100 s against 167 s for that disk), and
  every version of chdman and MAME reads it.
- **Uncompressed** never rebuilds: the CHD is written in place. The file grows
  to the space the disk uses (2.9 GB for that 4.3 GB disk), up to its full size.

The Mac app asks when such a disk is attached in Settings or New Machine,
and again before the machine starts (Start Without Converting keeps it as it
is; choosing a format converts it and then starts the machine). The machine
page keeps pointing it out until it is converted or kept with **Keep As Is**. A kept disk is remembered (`convert_declined` in
`gui.json`) and never suggested again; the Devices menu still converts it.

The file keeps its name, so the machine's settings do not change. Pending
changes in a `.diff.chd` are folded in, and a cancelled or failed conversion
leaves the disk as it was.

### Stop timeout for a wedged machine

`Machine::stop()` begins with `cpu.stop()`, which blocks until the CPU thread
acknowledges the halt — a thoroughly wedged guest can make that never return.
To keep the GUI alive, the worker runs the stop on a detached helper thread
(`handle.rs::stop_machine_timed`) and waits at most **5 s**. On timeout it
emits an error toast and reports the machine as stopped so you regain control;
the wedged `Machine` and helper thread are abandoned (they leak, but the OS
reclaims them at exit). The same bound is applied on **Quit**.

---

## 6. Architecture

### Crate layout

```
iris/
├── Cargo.toml         [workspace] iris, iris-gui, iris-hostcall, iris-checks, iris-prom, iris-gui/frontends/{android,appkit,uikit,gtk4,win32}; iris-hostgl and iris-audio excluded
├── src/               iris library + CLI
└── iris-gui/
    ├── Cargo.toml     the egui app; depends on iris with gpujit and on iris-gui-core
    ├── build.rs       APP_VERSION (from RELEASE_VERSION or the crate version)
    ├── assets/        icons, default NVRAM
    ├── locales/       Fluent text catalogs, shared by every front end
    ├── scripts/check-boundaries.sh   layer rules (see below)
    ├── core/          iris-gui-core: the model and controllers, no UI toolkit
    │   └── src/
    │       ├── controller/    Controller trait, Effect, widget ids, shortcuts, icons,
    │       │                  and one controller per task: app, session, display,
    │       │                  settings, preferences, new machine, disk browser,
    │       │                  network, serial, bench, camera, debug
    │       └── model/
    │           ├── handle.rs          EmulatorHandle: worker thread, Cmd/Evt channels
    │           ├── framebuffer.rs     CaptureRenderer + FrameSink (GfxDisplay → shell texture)
    │           ├── job.rs             slow work with progress and cancel
    │           ├── i18n.rs            the catalogs and the t! macro
    │           ├── hardware.rs        profile families, SCSI naming, profile refit
    │           ├── safe_stop.rs       Stop-safety evaluator
    │           ├── settings.rs        GUI preferences, migration, NVRAM seeding and MAC helpers
    │           ├── machines.rs        TOML folders, relative paths, discovery, and rename
    │           ├── summary.rs         stopped-machine summary and missing-disk preflight
    │           ├── ram.rs             RAM presets shared by menus and tabs
    │           ├── netplan.rs         subnet math for the Networking tab
    │           ├── netfix.rs          "check / fix guest networking" logic
    │           ├── capture_access.rs  per-OS packet-capture permission (PCAP)
    │           ├── macos_sandbox.rs   security-scoped bookmarks (App Store)
    │           └── single_instance.rs previous-instance reclaim
    ├── frontends/android/  iris-gui-android: the Android shell, a Rust library
    │                       and a Kotlin and Compose app
    ├── frontends/appkit/   iris-gui-appkit: the native macOS shell (binary iris-appkit)
    │   └── scripts/bundle.sh   builds the AppKit "IRIS.app" and its DMG
    ├── frontends/gtk4/     iris-gui-gtk: the native Linux shell, GTK 4 and
    │                       libadwaita (binary iris-gtk)
    ├── frontends/win32/    iris-gui-win32: the native Windows shell, Win32 and
    │                       Direct2D (binary iris-win32)
    └── src/           the egui shell
        ├── main.rs            App: control column, menus, modals, update loop
        ├── input.rs           capture, egui → PS/2 keyboard+mouse pump
        ├── config_ui.rs       configuration tabs
        ├── extra_ui.rs        less common settings, the complete-config editor
        ├── bench_ui.rs        Benchmark tab
        ├── scsi_menu.rs       SCSI menu (per-ID actions, disc pickers)
        ├── camera_test.rs     Test Camera preview
        ├── serial_console.rs  in-app ttyd1 console
        ├── filedialog.rs      where file dialogs open
        ├── host.rs            host services (reveal in Finder)
        └── dialogs/
            ├── new_machine.rs Startup "New machine" dialog
            └── create_disk.rs Blank-HDD-image creator
```

The front ends are moving onto shared controllers: `iris-gui-core` holds the
model and one controller per task, and a shell (egui, and the native AppKit
and GTK apps) only draws, turns input into controller actions and carries out the
effects a controller asks for (file pickers, confirmations, the clipboard).
Forms such as the machine settings, the new-machine dialog and the
preferences are lists of fields the controller builds; a shell draws each
field kind once and reports a control by its id.
`iris-gui/scripts/check-boundaries.sh` fails when the core names a UI toolkit
or a controller spawns a thread, and counts what the shells still reach past
the controllers for. [docs/gui-architecture.md](docs/gui-architecture.md)
explains the design and links to a page for each shell.

### Thread model

```
                +------------------+        cmd_tx          +------------------+
                |   eframe / egui  | ---------------------> |  worker thread   |
                |   (main thread)  |                        |  (handle.rs)     |
                |                  | <--------------------- |                  |
                +------------------+        evt_rx          +------------------+
                       owns                 (crossbeam)            owns
                  GuiSettings,                                  Option<Machine>
                  MachineConfig,                                + catch_unwind
                  egui::Context                                 around all calls
```

- The eframe app owns the single `winit::EventLoop` for the process.
  iris's own `src/ui.rs` event loop is **not** used — iris-gui never
  calls `Ui::run`, so iris never opens its own window. The selected graphics
  board runs its display loop; iris-gui installs a custom `Renderer`
  (`model/framebuffer.rs::CaptureRenderer`) through `Machine::get_display()`
  and the `GfxDisplay` trait before the CPU starts, then uploads frames to an
  `egui::TextureHandle`.
- Window operations (resize, fullscreen, surface creation) must run on the
  main/event-loop thread; other threads send requests to it. Calling them from
  elsewhere crashed on Windows and macOS
  (`clanker/gui/winit-window-calls-must-be-on-event-thread.md`,
  `clanker/macos/winit-030-window-handle-main-thread-only.md`).
- A dedicated worker thread (64 MB stack — machine construction builds large
  objects on the stack) owns the `Machine` when one exists. Commands go over a
  `crossbeam_channel::Sender<Cmd>`; events come back over a `Receiver<Evt>`
  that the main thread drains each frame.
- Input flows the other way: the GUI thread reads egui events each frame and,
  while captured, drives the guest's `Ps2Controller` directly.
- Frames go from the board's display thread to the GUI thread through
  `framebuffer.rs::FrameSink`: the renderer fills a pooled buffer and publishes
  it, the GUI takes that same buffer (a move, not a copy), uploads it, and hands
  it straight back. Publishing wakes the GUI, so it sleeps until a frame exists
  and only keeps an idle repaint floor (250 ms) in between.

### Command and event vocabulary

```
enum Cmd { Start(Box<MachineConfig>), Stop, HaltIrix,
           SetNatSubnet(String), SetPortForwards(Vec<..>), SetPcapInterface(Option<String>),
           SaveState(name), Suspend(name, cfg), RestoreState(name), Resume(name), Screenshot(path),
           SyncDisks, CowCommit { base, chd }, CowReset { base, chd },
           LoadDisc { id, path, remount }, EjectCdrom { id }, RemountCdrom { id },
           Quit }
enum Evt { Started, Stopped, PowerOff, StateSaved(name), StateRestored(name), ResumeFailed { name, error },
           Screenshot(path), Error(msg), Status(Status),
           SyncProgress { disk, total, fraction }, SyncDone(n), CowDone { committed } }
```

### Build-time feature detection

`src/lib.rs` exposes `iris::build_features` (`PCAP`, `JITV2`, `REX_JIT`,
`HOSTCALL`, `HOSTGL`, `LIGHTNING`, `IDLE_PAUSE`, plus `enabled()` and `banner()`
for the full list). iris-gui reads these to list the build in
Help → Diagnostics, hide the Debug tab in lightning builds, and gate PCAP
and persistent JIT cache controls. The emulated CPU is not
a build feature — read `MachineConfig::machine.cpu`.

### Conventions

- Every user-visible string is a Fluent message in `iris-gui/locales/<lang>/*.ftl`,
  looked up with `t!("id")` (`core/src/model/i18n.rs`). Optional captions and tooltips go
  through `subtitle()` and `.tip()`, which draw nothing when the catalog value
  is empty. `locales/README.md` covers the writing style and adding a language;
  `cargo test -p iris-gui-core i18n` checks ids and arguments against the code of every front end.
- `Result<T, String>` for fallible APIs (matches in-tree iris style; no
  anyhow / thiserror).
- `log` macros for diagnostics; the existing iris `devlog` module
  remains the routing layer.
- `crossbeam-channel` for cross-thread messaging.
- `parking_lot::Mutex` where sharing is needed.

`clanker/gui/` collects the hard-won findings (drop order of `CyclesPtr`, GL
teardown on the refresh thread, keyboard capture, layouts, mouse integration,
Windows silent exits); `clanker/macos/` covers the App Store and sandbox.
