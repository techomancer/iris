# Changelog

All notable user-facing and developer-facing changes to iris.

Binary builds are published as a daily `nightly` pre-release
(`nightly.YYYY.MM.DD`) and as releases for `vX.Y.Z` tags. Builds before
October 2026 were tagged `v<YYYY-MM-DD-HH-MM>`. This file is grouped by month,
newest first, and within a month by area. Dates use the Git committer date
(`git show -s --format=%cs`), which records when a change landed in this
history; author dates can differ after rebases or cherry-picks. Historical
feature names describe the build at the time, not flags to use today. Commit
hashes are given where a change is easiest to understand by reading the commit.

## December 2026

### Front ends

- `iris --tui` builds a configuration in the terminal, then runs it: machine,
  devices, discs, a file browser, and every other key the machine reads
  (`c` opens them; long forms scroll).
- The guest clock is set by picking a start date and time on the Machine page,
  or "Use the host clock". It is still saved as `[rtc_offset]`.
- The Linux app captures the mouse, on Wayland and X11.
- An iPad app (`iris-gui/frontends/uikit`, interpreter only) with the Mac
  app's features, touch and pointer input, and suspend and resume. Tested in
  the iOS simulator, not yet on an iPad. The App Store workflow uploads it to
  TestFlight.
- The New Machine wizard keeps one size and fixed buttons. Full screen shows
  the real library on Windows and starts with it hidden on Linux. The release
  hint is in the status bar on every platform.

### Machines

- IRIX 4.0.5H on the Indigo2: the miniroot boots with
  `[machine] gio_timeout_aborts = false`, and `[rtc_offset] years = -30` gives
  it the right year (and working NFS mounts).

### Graphics

- O2: the rendering engine draws on several threads (`[graphics] threads`,
  default 3, and `tile`, 32 to 128), about twice as fast on the desktop and 2.5
  times for textured GL. `crm-jit` (in `gpujit`) compiles triangles, lines,
  points and X fills; 260 common fragment kernels are built in and run even
  without it (`re jit`, `re jit keys`, `tools/gen_crm_kernels.py`).
- O2: GL stencil, texturing, filtering and mipmaps, fog, antialiased and
  stippled lines, scissor, copies, the 5,5,5 and 3,3,2 visuals and clip IDs now
  match a real O2. `lrectwrite` and `glDrawPixels` draw, and unsubtiled
  textures are no longer scrambled. New `re regs`, `re texbits` and
  `re texenv`.
- GR2 (Indigo2 XZ): IRIX 4.0.5H GL programs render (buttonfly, atlantis, bongo,
  gr_osview, curves), with readbacks. `gr2 status` names the loaded microcode.
- Newport 24-bit: NetBSD Xorg fills and masked copies draw the right colours.

### Devices

- IndyCam: camera detection follows the digital input, and several IRIX
  capture clients can share one field at different sizes.
- Fixes: HAL2 loopback no longer grows host memory with reception stopped; a
  WD33C93 Disconnect after a selection timeout no longer raises a second
  interrupt (IRIX 4.0.5H panicked); network settings survive backend restarts.
- R4400 machines report their real secondary cache size in `hinv`.
- Saved states load again for a machine whose uncompressed CHD the guest wrote
  to, and a saved state of a machine with an unconverted compressed CHD restores
  after the convert question.

### Builds

- The real-time clock calendar code is its own crate, `iris-time`.

## November 2026

### Front ends

- **Native Windows front end, `iris-win32`**, over the same controllers as the
  Mac and Linux apps (library, machine page, display with mouse capture,
  settings, New Machine wizard, disk browser). Build it with
  `cargo run -p iris-gui-win32 --release`. The Windows downloads (installer and
  zip, x64 and arm64) carry it instead of the egui app under the same names; the
  installer upgrades in place and removes `iris-gui.exe`. The arm64 downloads
  are built without `jitv2` for now, because guests stalled in a Windows 11 ARM VM.
- **Native Linux front end, `iris-gtk`** (GTK 4.12, libadwaita 1.5), with the
  same feature set. Build it with `cargo run -p iris-gui-gtk --release`. The
  AppImage, deb, rpm, Arch package and tarball (x64, arm64, riscv64) carry it
  instead of the egui app, keeping their names; the program is `/usr/bin/iris-gtk`.
  The mouse follows the host pointer rather than being captured, as GTK 4 has no
  pointer lock.
- **Native macOS app**: the dmg and zip are now an AppKit **IRIS.app** instead of
  the egui one (macOS 11 or later; see `iris-gui-README.md`), with a library
  sidebar, disk browser (EFS and XFS import, export and edit, read-only view of a
  running machine's disks), New Machine wizard, Shut Down and Restart, and
  **View > Size Window to Display**. It shows Actual Size by default and its
  mouse can follow the Mac pointer, for remote desktops. The Mac App Store build
  is this app, sandboxed: version 2.0, one per release, with the run number as
  the build.
- The Linux and Mac apps gained what only the egui app had (blank disk images,
  Ethernet address, CD changer discs, write cache, DaynaPort, clock shift, TFTP
  and rsh folders); a dual Newport draws both heads again.
- All front ends: duplicate a machine from the library, disk, CD-ROM and audio
  lights in the status bar, a prompt before quitting a running machine, and all
  twelve profiles with a validated full-config editor.

### Machines

Each entry gives the profile, CPUs, I/O, graphics, what boots, and the
machine's own keys, which live in `[machine]`.

- **SGI Origin 200 (IP29)** (`origin200_ip29`, [guide](docs/origin200-ip29.md)):
  one or two R10000 or R12000s. No graphics (serial console). IRIX 6.5.30
  boots to a serial login.
- **SGI Origin 2000 (IP27)** (`origin2000_ip27`, [guide](docs/origin2000-ip27.md)):
  one or two Hub nodes of one or two CPUs each, and BaseIO. No graphics (serial
  console). IRIX 6.5.30 boots to a serial login. `io_prom` names the BaseIO
  PROM image.
- **SGI Onyx2 (IP27)** (`onyx2_ip27`, [guide](docs/onyx2-ip27.md)): one or two
  Hub nodes of one or two CPUs each, and BaseIO-G with the MediaIO card. An
  InfiniteReality2, 2E or 3 pipe (`kona` entry), or none (serial console). IRIX
  6.5.30 boots to a serial login. MediaIO's serial ports are `serial3` and
  `serial4`. `io_prom`; `[origin2000]` is refused.
- **SGI Fuel (IP34)** (`fuel_ip34`, [guide](docs/fuel-ip34.md)): one R14000,
  IOC3 and ISP12160. A VPro V12 or V10, or none (L1 or IOC3 serial console).
  IRIX 6.5.30 boots to X. `emu_id` sets its host id; `usb_input` swaps PS/2 for
  USB.
- **SGI Origin 3200 (IP35)** (`origin3200_ip35`, [guide](docs/origin3200-ip35.md)):
  one or two C-bricks of 1, 2 or 4 CPUs each, and an I-brick with a USB
  keyboard and mouse. No graphics (L1 console). IRIX 6.5.30 boots from a Fibre
  Channel disk. `nodes`.
- **SGI Onyx 3000 (IP35)** (`onyx3000_ip35`, [guide](docs/onyx3000-ip35.md)):
  an Origin 3200 with an InfiniteReality3 G-brick (`ir3`, one C-brick by
  default) or a VPro V12 V-brick (`v12`, approximate, two by default). IRIX
  6.5.30 boots. `nodes`.
- Each SN0 machine reads only its own table (`[origin200]`, `[origin2000]`,
  `[onyx2]`); the older per-machine tables (`[tezro]`, `[fuel]`, ...) still load.

### Config and compatibility

- `cpu` takes the part each machine shipped with (`r12000_360`) or a family
  name; an Indy no longer takes an R10000.
- Every machine starts with no PROM file: iris carries all twelve PROMs. Builds
  without `embedded-proms` need `prom`. `prom` is an override and
  `prom = "(embedded)"` forces the built-in one; on the Indy and Indigo2 a named
  file that does not load is an error. The O2's `prom` also takes
  `ip32prom.image`. New tool `iris-prom` (`show FILE`, `extract`) reads PROM files.
- Snapshots record disks, overlays and cards by slot. Schema 10 and older are
  refused, as is a snapshot of another machine, CPU, disk or memory size; a
  failed load leaves the machine stopped. VPro (Octane) and GR2 (XZ, Extreme)
  state is saved and restored.
- Moved, so older snapshots do not load: an Octane IMPACT is at XIO widget 12
  (was 11); a lone virtio-9p is in Octane slot 7 (was 5) and Tezro device 1 (was
  2); Octane virtio-serial is in Bridge slot 7 (was 4); a CD-ROM with no `at`
  takes t1, not t4; `headless` no longer removes the Newport.
- `[o2] control_port` is gone; use the monitor: `shot` is `screen shot`, `type`
  is `key type`, `key|keydown|keyup` is `key NAME [down|up]`, `mouse` is
  `ptr rel`, `click` is `ptr down|up` or `ptr click X Y`.
- Serial logs append on every machine; `serial_log_overwrite`
  (`--serial-log-overwrite`) starts over. Ultra64 on macOS: rebuild gopher64
  against this IRIS.
- Features `debug_cache`, `developer_ip7`, `developerx` and `IRIS_BREAK_CPU` are
  gone.
- Fibre Channel slots are `loopN` (was `lN`). Configs with an `[impact]`
  section load again. The 114-byte `nvram.bin` format is ignored with a
  warning.

### Devices and slots

- **Every port and slot takes a `[[devices]]` entry** with an optional `at`
  (`scsi1/t4`, `xio13/pci0/2`, `serial2`, `graphics`). Without one a device takes
  the first free slot that suits it; `none` empties a slot.
  `--device TYPE@SLOT,KEY=VALUE` adds one from the command line.
- `devices` (monitor) and `iris --list-slots` print the slot tree, replacing
  `serial map`. `--config-show` and `--config-dump FILE` (monitor: `config show`,
  `config dump PATH`) write only what differs from the machine's defaults; the
  GUI saves with the same writer.
- What goes where:
  - `serialN`: `serial` (`backend` `tcp:PORT`, `unix:PATH`, `log:PATH` or a
    list), `hostserial`, `midi_synth`, `midi_raw`. `machine.console` picks the
    console port.
  - `ethernet`: `net` (`nat`, `pcap:IFACE`, `stream:tcp:IP:PORT`,
    `stream:unix:PATH`) and `mac`.
  - `audio`: `audio` (`default`, `pulse`, `wasapi`, `coreaudio`, `null`,
    `file:PATH`). `video` (Indy): `camera` (`webcam:N`, `test_pattern`, `black`).
    `keyboard`: `headless` unplugs it, so the PROM uses its serial console.
  - `graphics` and the XIO and GIO slots: `newport`, `express`, `impact`, `vpro`,
    `kona`, with `model` (`xz`, `solid`, `v12`, `ir2e`). Second heads fit where
    the machine has room.
  - SCSI targets and card slots: disks, CD-ROMs, DaynaPorts, `nvme`, `qla2200`,
    `ice1724`, `pci_cage`, `pci_shoehorn`, `pci_bridge`, `virtio_serial`,
    `virtio_9p`.
- Board monitor commands take a slot when there are two boards
  (`vpro slot_cd trace FILE`); `rex1`, `vc21` and the like are gone.
  `iris-ci cdrom-load` and `cdrom-eject` take a slot.
- Old keys still load with one warning naming them: `[graphics]`, `--graphics`,
  `[scsi.N]`, `--scsi1` to `--scsi7`, `--cdrom4` to `--cdrom6`, `[virtio_*]`,
  `[ultra64]`, `serial_port_*`, `serial_socket_*`, `serial_log_*`, `[network]`
  `mode`/`pcap_interface`/`stream`/`mac`, `--net-mode`, `--pcap-interface`,
  `[audio]`, `--audio-host`, `[vino]`.
- Refused, naming the entry to write: `[[xio_board]]`, `[nvme]`,
  `[fibre_channel]`, `[machine] audio_card`, the machine sections' `audio` flags,
  `[graphics] node`/`widget`, `bridge_slot`, `[octane] graphics`,
  `serial_port_c`/`_d`.
- Cards: `nvme` (NVM Express in an O2 or Octane PCI slot, [guide](docs/nvme.md));
  `qla2200` (QLogic ISP2200 Fibre Channel, disks by loop ID,
  [guide](docs/fibre-channel.md)); `pci_cage` and `pci_shoehorn` (the PCI module
  or a shoehorn in an Octane XIO slot, [guide](docs/pci.md)); virtio-serial
  ([guide](docs/dev/virtio-serial.md)) and virtio-9p
  ([guide](docs/dev/virtio-9p.md)) on the Indy, Indigo2, Octane and Tezro. The
  Octane gains a `pci` monitor command.
- `hostserial` passes a host serial port through with the guest's rate and modem
  lines (a Spaceball works with IRIX). `midi_synth` plays on a General MIDI
  SoundFont synth; `midi_raw` passes through to a host MIDI port (Linux
  `/dev/snd/midiC*D*`).
- virtio-9p: `owners = "passthrough"` with `uid_map` and `gid_map`; files the
  guest creates get the configured owner. virtio devices keep their state in
  snapshots.
- The Fuel and Tezro serve `serial_socket_*` and `serial_log_*`. The Octane
  warns about internal-bus SCSI IDs the PROM never probes (outside 1 to 3).

### Tracing

- `log PATTERN on` (monitor), `--log PATTERN` and `[debug] log` turn on trace
  points by dotted name, with wildcards, exclusions (`heart,l1d.*,-l1d.hit`) or
  a device slot (`xio15/pci0/2`); a name that matches nothing is an error.
  `log MODULE file PATH` sends modules to a file; `log all file off` closes it.
- `--startup COMMAND` and `[debug] startup` run monitor commands before the CPU
  starts. Per-access traces (bus, cache, timers, packets, TLB) need a
  `developer` build. Console chatter and `RUST_LOG=debug` lines are trace points
  (`log mc`, `log rex3`, `log bridge`, `log ioc`).
- Removed, with replacements:
  - per-device `debug`, `eeprom`, `pit debug`, `net debug`, the CPU `debug`,
    `phys trace|error|hole`, `log MODULE mask`: `log MODULE[.CATEGORY] on`;
  - `scsi wdt`, `block debug`, `pdma polls`, `tlb debug`: `log scsi`, `log rex3`,
    `log pdma.CHANNEL`, `log mips.tlb` (`developer` builds);
  - `mc vdma`: `log mc`. `crime irqlog`, `o2 crimelog`: `crime trace FILE irq`.
    `IRIS_DISPLAY_VERIFY`: `display verify`;
  - `IRIS_DEBUG_LOG`, `[debug] debug_log` (still loads): `--log`, `[debug] log`;
  - `IRIS_IP30_TRACE`, `IRIS_IP32_MEC_TRACE`, `IRIS_O2_AUDIO_TRACE`,
    `IRIS_RSH_TRACE`, `IRIS_TFTP_TRACE`: `log heart`, `log net`, `log o2audio`;
  - `IRIS_REX3_*`, `IRIS_MGRAS_*`, `IRIS_ODSY_*`, `IRIS_O2_TRACE`,
    `IRIS_IP32_RE_TRACE`, `o2 retrace`: `--startup "<board> trace|rec FILE"`;
  - `IRIS_IP28_*`, `IRIS_IP32_HOT` and `log mips` `cp0`: nothing.

### Monitor and status bar

- New monitor commands: `speed` and `ticks` (per-CPU MIPS and clock-tick rates),
  `ports` (every host socket iris listens on), `watch <command>`, `screen hash`,
  `audio status` (replaces `hal2 status` and `ice1724 status`), `idle status`,
  `j2 threads`, `j2 pcp`, `j2 gprcache [N]` and `cow status`.
- The status bar shows the fastest CPU's MIPS and a cell per CPU with its speed
  and clock-tick light, on every machine; storage lights cover SCSI targets 0 to F.
- The terminal console has line editing, history (Ctrl-R) and Tab completion.
- `[vnc] password_file` (`--vnc-password-file`, `IRIS_VNC_PASSWORD_FILE`) or
  `IRIS_VNC_PASSWORD` makes VNC viewers give a password.
- `pci status` and `pci config SLOT` work on every PCI machine, across both
  hosts where there are two. Status-bar storage lights cover Fibre Channel.
- After a monitor `load`, `save` and rollback use that snapshot as the parent.
  `--startup` log output goes to stderr. The monitor survives non-UTF-8 input.

### Graphics

- **Newport on the host GPU (experimental)**: a `wgpu` build runs the REX3 raster
  on the GPU with `[graphics] raster = "wgpu"`, failing closed rather than
  falling back. `newport_mode = "readback"` keeps the old compositor as a slow
  path. `rex-gpu` and `IRIS_REX3_GPU` are gone; `WGPU_BACKEND` overrides
  `gpu_backend`.
- **VPro on the host GPU**: `[graphics] raster = "wgpu"` runs the raster unit on
  the GPU, and `renderer = "wgpu"` (`--renderer wgpu`) draws the window without
  read-back. VPro monitor commands: `vpro status`, `fbdump`, `hash` and more
  (see `debug.md`), `vpro gpu`.
- Dual-head Newport (`graphics.heads = 2`) is found by the PROM and IRIX on the
  Indy and Indigo2, one window per head; the Ultra64 board is off with two heads.
- The window no longer waits for the host's vertical sync (`vsync = true`
  restores it); the retrace follows the guest's video format (76 Hz, 85 Hz).
- GR2: the Indy XZ has 4 geometry engines and reports GR3-Elan; the Indigo2 gains
  `board = "elan"` next to `xz`. `gr2 metrics` reports counters.
- IMPACT: detail textures and `GL_SGI_texture_color_table`; blends, fog,
  antialiased lines and shading checked against a real High IMPACT.
- InfiniteReality: `kona status|counters|hash|pix|shot` monitor commands, plus
  `[graphics] threads` and `tile`.
- Fixes: Newport 8-bit TrueColor fills and colour-index shading; GR2 text and
  faster pixel DMA (no more IRIX DMA timeouts); IMPACT texture clobbering and
  black rows; many VPro drawing bugs; O2 line dithering and display timing.
- IMPACT runs its raster and scan-out on the host GPU with
  `[graphics] raster = "wgpu"`. VPro gains window and stencil reads, edge
  flags and two-sided lighting. InfiniteReality is saved in snapshots and a
  reset revives a panicked pipe.
- `rex-dirty-upload` (opt-in Cargo feature) uploads only the damaged part of
  Newport frames.

### CPU and JIT

- **`jitv2` hardening**: software interrupts are taken as soon as enabled; a full
  code arena or page pool no longer stops the guest (`j2 status` shows the
  arenas); multi-node machines share one compile pool and compiled code; compiled
  loops keep hot registers in host registers (`j2 gprcache [N]` or
  `IRIS_GPRCACHE`). With `[jitv2] threads` unset the pool sizes itself to guest
  and host (`j2 threads`); iris-gui keeps a saved `threads = 1` until
  **Automatic** is ticked. `[jitv2] cache = true` now stores compiled pages.
- R10000 family: CACHE instructions translate addresses, take TLB and address
  errors and write back as the R10000 does; a processor another holds stops at
  once; many TLB, uncached-store and cache-diagnostic fixes.
- FPU: Invalid, Overflow and Inexact results, flags and traps follow the MIPS
  rules, and conversions follow the R4400, R5000 and R10000 rules, in the
  interpreter and `jitv2`. The Octane PROM's `ide fpu` tests pass.
- Idle parking (`idle-pause`) works under `jitv2` and on multiprocessors;
  `IRIS_IDLE_PEER_US` and `IRIS_IDLE_SLICE_US` bound a park.
- Fixes: less host time on IRIX address translation; an R4400 Indigo2 with IMPACT
  no longer panics in `lightning` builds.
- The Origin 3200 takes `r12000_400`. A restored snapshot no longer stalls
  about 12 s before its next timer tick.

### Audio

- **Sound plays through IRIS's own audio library** instead of cpal: WASAPI,
  CoreAudio, or PulseAudio or PipeWire on Linux and the BSDs. It follows the
  default output device and runs with no device.
- `[audio] host` takes `default`, `pulse`, `wasapi`, `coreaudio` or `null`; there
  is no direct ALSA output and `alsa` means `default`. `latency_ms` sets the
  buffer, `prebuf_ms` applies to every sound device, `cpal_buffer_frames` is
  ignored. `[audio] file = "out.wav"` plays into a WAV file; `IRIS_*_CAPTURE`
  writes WAVs; `IRIS_AUDIO_DUMP=FILE` replaces `IRIS_O2_AUDIO_DUMP` and
  `IRIS_OCTANE_AUDIO_WAV`.
- The ICE1724 card (`ice1724`, alias `envy`; IRIX's "MAD") fits the Tezro
  ([guide](docs/tezro-ip53.md)), Fuel, Origin 3200 and Onyx 3000; it replaces
  `[tezro] audio` and `[machine] audio_card`. `[audio] channels` sets Tezro
  speakers.
- Fixes: Indy and Indigo2 volume and mute work; IRIX no longer hangs the Tezro,
  Fuel and IP35 machines on sound; Onyx2 MediaIO sound is stable.

### Storage

- A CD-ROM image (`scsi.<ID>.path`, `discs`, `--cdrom4`, `scsi add`) can be an
  `http://` or `https://` URL on a server with range support (STORAGE.md); the
  default Cargo feature `http-media` provides it.
- Each disk has `write_cache` in `[scsi.N]` (`--no-write-cache` for all); on, the
  default, it can lose 5 s of writes on a host crash. The NVMe card's write
  cache is on by default; `[nvme] write_cache = false` turns it off.
- Disks of 2 TiB and more report their true size. A second iris opening an
  overlay another is using is refused.
- Fixes: faster sync of CHD and overlays; zeroes in a `.diff.chd` read back as
  zeroes; overlays survive a host crash; a failed CHD fold no longer empties
  other drives; NetBSD SCSI on the Indy and Indigo2.
- Ctrl-C, SIGTERM and SIGHUP stop the machine and flush its disks. Linux
  block devices report their real size. Windows overlays no longer fail
  writes.

### Networking

- Fixes: live NAT port forwards survive edited rules and a machine reset on every
  NIC; a guest re-addressed onto another subnet keeps its gateway; NAT on
  Windows refuses connections to unlistened ports; `mode = "stream"` ssh through
  passt no longer stalls and an oversize peer frame is skipped.
- IRIX 6.5.30 guests mount the NFS share with `mount -o proto=udp` (HELP.md).
- IndyCam: the host camera works with MJPEG, NV12, RGB or gray-only cameras, as
  on Windows laptops, and with Linux cameras that lack YUYV.
- Guest pings larger than one frame get replies. NFS honours `chmod +x`.

### Guest milestones and fixes

- NetBSD/sgimips boots on an Indy with `--cpu r5000`. OpenBSD 6.9 boots to its
  login on the O2 (`iris-ci boot-test --steps tests/openbsd/boot-openbsd69-o2.toml`)
  and reaches the Octane's IOC3. Linux's qla2xxx finds the Octane's ISP2200 disks
  (Linux 7.3), and `virtio_console` loads on the Octane.
- O2: OpenBSD finds its SCSI disks again, an R5000 O2 no longer stops on first
  idle, no hang at the PROM's serial loader on a busy host, and
  `iris-ci rollback` works.
- Indy and Indigo2: working keyboard translation (NetBSD cursor keys), a first
  boot chime with a blank `nvram.bin` or `nveeprom.bin`, Indigo2 `hinv` shows an
  EISA bus and no VINO, and no "Old IP28 prom installed" warning.
- Clocks: a date the guest sets survives quitting on the Octane, O2, Indy and
  Indigo2 (`<nvram>.clock`); without one the Octane and O2 start at
  `[rtc_offset]`. A Windows host's 1000 Hz guest clock no longer runs slow.
- Repeated GUI Stop and Start no longer aborts, stopping a machine releases its
  files on Windows, and sandboxed macOS builds can start machines again.
- IRIX on the IP27 machines shows the right year (was two years ahead). The
  Fuel's clock runs after a reset. O2 `hinv` shows the true CPU clock. An
  Indigo2 R10000 with 128 MB banks passes the PROM memory test. Windows no
  longer crashes remapping RAM.

### Tools and builds

- `iris-ci boot-test DISK [--machine PROFILE]` boots any IRIX disk and writes
  `boot-test.xml` (exit 6: a check failed), replacing `scripts/ci-boot-test.sh`;
  new `iris-ci screen-wait GOLDEN` and `iris-ci rtc-save` on the O2.
- `mkvh build` splits large ELF segments so the Octane's PROM can load a Linux
  kernel; `--no-split` keeps files as they are.
- `cargo test --release --test cpu_tests --test bench_accuracy -- --ignored`
  replaces `make -C cpu-tests check-run` and `cpu-tests/run/matrix.sh`.
- Distribution packagers can build offline, CHD included: `cargo vendor`, then
  `LIBCHDMAN_FORCE_SOURCE=1`.
- `iris-ci run` exits 4 when a guest command fails and 5 on a timeout. Serial
  and CI socket files are removed on every exit.

## October 2026

### Machines

- **SGI Octane (IP30)** (`octane_ip30`, [guide](docs/octane-ip30.md)): one or
  two R10000, R12000 or R14000s, up to 8 GB, IOC3, two ISP1040s, RAD audio and
  PCI cards in an XIO PCI module. IMPACT (Solid, High, Max) or VPro V6 to V12,
  a second head in a spare XIO slot, or none (serial console). IRIX 6.5.30
  boots to X. One-CPU Octanes snapshot; `[octane] graphics` is refused.
- **SGI Tezro (IP53)** (`tezro_ip53`, [guide](docs/tezro-ip53.md)): one, two or
  four R16000s at 700 to 1000 MHz, 4 GiB by default, IOC4, ISP12160, BCM5701
  and `ice1724` audio. A VPro V12, a second at `xio13` on the two- and
  four-CPU boards, or none (L1 or IOC4 serial console). IRIX 6.5.30 boots to
  X. `emu_id` sets its host id. No snapshots.
- **SGI O2 (IP32)** (`o2_ip32`, [guide](docs/o2-ip32.md)): R5000, R10000 or
  R12000, up to 1 GB, two AIC-7880 SCSI controllers, Ethernet, audio, PS/2 and
  serial. CRIME graphics. IRIX 6.5.22 boots to the desktop with OpenGL, and
  NetBSD 11 to X; needs an IP32 PROM image. Old `[o2]` keys and `o2.disks`
  still load.
- **SGI Indigo2 R10000 (IP28):** a built-in PROM is used when none is found,
  the boot chime plays, and NVRAM and the EEPROM are saved on Stop.

### Command line and configuration

- `iris --machine NAME` picks the machine and overrides the config; `--machine
  help` lists them. `--ip22` means `--machine indigo2_ip22`.
- `iris --validate --config FILE` checks a config and the files and ports it
  names, exiting 0 or 1 without starting the machine.
- `monitor_port` / `--monitor-port` (default 8888) and `serial_port_a` /
  `--serial-port-a`, `serial_port_b` / `--serial-port-b` (defaults 8880 and
  8881) set the ports. A failed monitor bind no longer attaches the terminal to
  another emulator; an occupied serial port warns and uses a null backend.
- `serial_socket_a` / `_b` (`--serial-socket-a` / `-b`) also serve a serial
  line on a Unix socket (Indy, Indigo2, Octane, O2).
- `banks` has eight entries. Every machine uses the first four and the rest
  must be 0; a config may list fewer.
- `[scsi.N]` is a slot: 1 to 7 on controller 0, 16 plus the id on controller 1,
  so one id can be used on both controllers. `controller = 1` in a low key
  still works, and two tables naming one target are refused. An Indigo2
  snapshot taken with a disk on controller 1 no longer matches its config.
- `[network] mode = "stream"` speaks QEMU's `-netdev stream` framing, and
  `mode = "pcap"` works on the O2 and Octane. `[network] mode = "off"` turns
  networking off.
- `keyboard = "jis"` (`--keyboard jis`; also `iso`) fixes Japanese keyboards
  with the PROM set to the Japanese layout; in iris-gui it is **Keyboard** on
  the Display tab.
- `[audio] host = "pulseaudio"` (`--audio-host pulseaudio`) plays through
  PulseAudio or PipeWire on Linux; the default stays ALSA. `[audio]
  cpal_buffer_frames` now sets the host buffer size, which it parsed but
  ignored before.
- `[jitv2] cache` and `cache_dir` replace a Debug-only toggle for the
  persistent JIT cache; unset values leave `IRIS_JIT_CACHE` and
  `IRIS_JIT_CACHE_DIR` alone.
- `--ci` disk overlays and the default CI socket (`iris.sock`) now live in
  `$TMPDIR` (`/tmp` when unset).
- `serial_log = "-"` writes the console to stdout, and `serial_log_timestamps`
  (`wall` or `ecs` JSON lines) stamps it. A TCP serial console takes several
  clients.

### Display, VNC and scripting

- **Built-in VNC server.** `--vnc [ADDR]` or `[vnc] listen` serves the guest's
  screen, keyboard and mouse to any VNC viewer, on every machine and board,
  with a window or under `--ci`. There is no password, so it listens on
  loopback by default. Standalone `iris` only; iris-gui has **Serve on** in the
  Performance tab. See [HELP.md](HELP.md#vnc).
- **Absolute pointer.** iris steers the relative guest mouse onto a given
  position by reading back the board's hardware cursor. Monitor commands for
  scripts: `screen info|shot|pix|wait|cursor`, `ptr
  move|click|drag|down|up|rel|calibrate`, `key <chord>|type|names`, on every
  machine ([debug.md](debug.md#graphics)). The MCP server wraps them as
  `screenshot`, `click`, `drag`, `move_pointer`, `type_text`, `press_key`,
  `wait_screen`, `screen_info` and `screen_pixel`.
- `iris-ci screenshot` works under `--ci`, where it came out black.
- `machine-status [json]` reports whether the guest is `idle`, `starting`,
  `running` or `halted` and whether the monitor is ready. `machine-start` and
  `machine-stop` print the transition and `machine-start` is idempotent;
  `iris-ci status [--wait-ready SECS]` polls the same state.
- The banner, prompt and window title name the configured machine, and the
  status bar uses SGI's Screen 16 font.
- `--2x` and `scale = 2` survive a guest video mode change; Right Cmd releases
  the grab on macOS; the window releases held keys and buttons when it loses
  focus.
- `IRIS_GUI_GL=1` (or `[debug] gui_gl_capture`) now works in iris-gui. It always
  fell back to the CPU compositor before.

### Graphics

- **IMPACT:** OpenGL selection (`glRenderMode(GL_SELECT)`), `glReadPixels` alpha
  fixes, the GL pixel and state suites passing on the Octane and the
  Indigo2, no more "hq idle wait timeout" killing X, no half-drawn frames in
  double-buffered GL, and the colour pipeline in 12.16 fixed point. Maximum
  Impact draws correctly on its two raster engines, each on its own thread
  (`IRIS_MGRAS_ENGINES=1` keeps one). `mgras status` names the microcode the
  kernel loaded. IMPACT OpenGL and texture pipeline (GE11 commands, TE1
  textures, VC3-timed scanout) landed early in the month.
- **IMPACT raster JIT** (`gr4-jit`) and **GR2 span JIT** (`gr2-jit`), both bit
  exact with the interpreters: `mgras jit` and `gr2 jit` show and switch them,
  `IRIS_GR2_JIT=off|on|sync` sets the GR2 one, and `IRIS_NO_JIT` now turns the
  IMPACT JIT off too.
- **`gpujit` turns on every graphics JIT** (`rex-jit`, `gr4-jit`, `gr2-jit`) and
  is the recommended build (`--features lightning,gpujit`); release binaries and
  the GUI carry it.
- **GR2:** glCopyPixels with zoom, colour-index drawing and depth reads fixed;
  the GL test suites run clean on XZ.
- **Host GL on Linux:** `--features hostgl` has an EGL backend that needs no X
  or Wayland session, only libEGL and Mesa's DRI drivers. Host GL no longer
  stops the machine while it draws (no more crackling sound);
  `IRIS_HOSTGL_INLINE=1` keeps the old behaviour. `glAccum` works.
- **Newport:** blending under IRIX OpenGL, STEPZ, double-buffered
  `glReadPixels` with the REX JIT, and `rex jit disable` work again. The O2's
  hardware cursor no longer vanishes at the top and left edges.
- Empty GIO slots on the Indy and Indigo2 answer reads with a bus error as the
  MC does, so a headless Indy or Indigo2 boots to the serial login without a
  flood of probe messages.
- `gr2 trace` and `mgras trace` (and `IRIS_MGRAS_TRACE`) need `--features
  gputrace`, like `rex trace`; plain and `lightning` builds are compiled
  without them.

### CPU and JIT

- **IRIX 6.5 idle parking** (`--features idle-pause`): a settled 6.5 IP22 login
  drops to 1 to 2 percent of a host CPU. `idle on|off|status` and `idleprof
  stats` are new monitor commands; `IRIS_IDLE_WARMUP_SECS` changes the 60 s
  start-up delay. An idle-park build no longer hangs IRIX at a raised spl.
- jitv2 compiles FPU integer conversions and ordinary-operand FP arithmetic
  inline, and keeps translations for pages above 4 GB. It skips Cranelift's IR
  verifier outside tests and `developer` builds; `IRIS_JIT_VERIFY=1` turns it
  back on.
- The O2 runs on the shadow cache from reset, runs SCSI on its own thread and
  is much faster in the interpreter. Older O2 snapshots are refused (schema 5,
  from the shared 16550A UART, and the cache change) unless
  `IRIS_SNAPSHOT_SKIP_CHECK=1` is set, which is safe for one taken while an OS
  ran, not during POST.
- Each machine describes its RAM, aliases and ROM; `j2 clear`, `j2 deny`,
  `j2 analyze`, `j2 html`, `undo` and `l1d`/`l1i`/`l2 check` accept any address
  in the machine's memory, including an Octane's above 4 GB. The physical
  address decode table now spans 40 bits and is shared by the Indy, Indigo2, O2
  and Octane; `phys map` shows it. Code above the end of a machine's memory
  runs in the interpreter.
- Masked stores (`SWL`, `SWR`, `SDL`, `SDR`) no longer lose a concurrent DMA or
  second-CPU store, and store-conditional is atomic on memory past 4 GB.
  HEART's software reset resets the Octane.

### Storage

- O2 and Octane disks report `IRIS EMUL DISK` and `IRIS EMUL CDROM` in INQUIRY,
  and a disc change takes a CHD as well as an ISO.
- One `scsi` and `cow` monitor command set, with run-time disc changes, now
  serves every controller, including the O2's Adaptec chips (`scsi1` and
  `cow1` for the external bus). `scsi status` lists disks.
- `mkvh build` splits large ELF segments so the Octane PROM can load a Linux
  kernel from the volume header.
- Disks flush on power-off (`halt -p`) and exit, so overlay writes are no
  longer lost.

### Networking

- The NAT stack was rebuilt in modules: bulk TCP through a port forward runs
  about 6 to 7 MB/s, a connect to an unreachable host no longer freezes guest
  networking, idle connections are no longer dropped after five minutes, and UDP
  replies keep their real source port. Gateway replies no longer wait for a
  poll tick, which speeds up TFTP, NFS and DNS.
- `[network] rx_hold` (on by default) holds frames while the guest's receive
  ring is full, so bulk receive on the Indy no longer resets it.
- **Built-in rsh server** at the gateway: `[network] rsh_dir = "DIR"` (or
  `--rsh-dir DIR`) answers TCP 514 with read-only `cat`, `dd`, `ls`, `echo` and
  `pwd` on DIR, enough for `inst` to pull files. It runs nothing on the host;
  `IRIS_RSH_TRACE` logs each line.
- PROM network boot (`boot -f bootp()/unix`) works: BOOTP names the file and
  replies to the client, and TFTP takes absolute names and netascii. The
  monitor's `ps2 esc` presses Esc to stop the PROM's autoboot.

### iris-gui

- **Performance tab** gathers thread affinity and core pinning, processor
  count, the jitv2 compile pool and persistent code cache, and the VNC server,
  and warns when a setting is the wrong trade for a two-core host
  ([README](iris-gui-README.md#performance)). The General tab sets the monitor
  and serial ports, `[machine] cache` and the JIT cache, the Networking tab
  `tftp_dir` and the Ethernet address, and a `perfetto` feature adds a trace
  Start/Stop.
- Machines are `machines/<name>/<name>.toml` in the standalone emulator's
  schema, each in its own folder with relative paths, default disks under
  `disks/`, and its own `nvram.bin` and `nveeprom.bin`. Existing JSON machines
  migrate with a backup of the preferences, and Import and Export are gone.
  Renaming moves the folder and TOML together.
- Reset NVRAM and the no-MAC pre-flight now also write the motherboard EEPROM,
  so an Indigo2 or IP28 gets the chosen Ethernet address; the EEPROM has a
  stable default path and a General-tab row.
- Pickers offer only CPUs and bank sizes the machine accepts. Frames upload only
  the changed band, so a settled desktop costs no texture upload. Save state
  keeps the machine running ([#307](https://github.com/techomancer/iris/issues/307)).
- Text was rewritten and moved into Fluent catalogs under `iris-gui/locales/`;
  View, Language switches between installed languages (English only so far,
  see `iris-gui/locales/README.md`).

### Monitor and tracing

- **Perfetto tracing** (`--features perfetto`): `--perfetto FILE` or `perfetto
  start FILE` records a trace for ui.perfetto.dev, on the host or guest clock.
  It covers interrupts, HPC3 DMA, SCSI, Ethernet, HAL2, REX3, GR2, IMPACT,
  jitv2 compiles and, on the Octane and O2, their own devices. See
  [docs/perfetto.md](docs/perfetto.md).
- `ioc ticks` shows how well the guest keeps up with the 8254 timers;
  `crime irqlog on` turns on CRIME's interrupt-register log; `phys` commands
  work on the O2 and Octane.
- Octane CPU commands (`cpus`, `cpu <n>`, `cpu <n> <command>`, `r<n>`, `s<n>`)
  and per-CPU MIPS and Hz in the status bar are covered in
  [debug.md](debug.md#several-cpus). Stepping one CPU of two is unsupported.
- Breakpoints gain `bp ignore`, `clear`, `save`, `load` and `wait`, and the
  monitor reports why a CPU stopped. `mgras probe` answers GL state queries.

### Build and releases

- **Retired Cargo features:** `chd`, `camera`, `ultra64`, `daynaport`, `ip28`,
  `ppmem`, `mips4` and `r5k`. Those devices are always built in and enabled per
  machine in the config; physical RAM is always ppmem. `jitv2` implies `tcache`.
  Old snapshots that list `chd` or `camera` still restore.
- **Nightly and tagged releases.** A nightly build of `main` replaces the
  `nightly` pre-release daily as `nightly.YYYY.MM.DD`; a `vX.Y.Z` tag publishes
  `X.Y.Z`. The version shows in About, `iris-ci --version`, the macOS app and
  file names. Builds are scripted in `scripts/dist/`.
- macOS ships one universal app and CLI tarball, signed and notarized when
  credentials are present. The app's bundle ID is now `io.techomancer.iris`.

### Fixes

- Guest: O2 memory through CRIME's no-ECC alias (fixes `netstat -ni` hangs,
  `/dev/mem` and the R5000 O2's "init died"); O2 `glReadPixels` reads the frame
  buffer.
- The status bar's Hz is the fast clock again on Indigo2 and IP28 rather than
  the sum of two timers.
- Idle SEEQ, GR2, IMPACT and O2 threads wake far less often on small hosts,
  and the WD33C93A no longer spin-yields while waiting for its DMA channel.
- Stipple gaps on IMPACT lines draw in the background colour.
- Octane: user programs run cached, two to four times faster.
- Octane and O2 status bars show the front LEDs and a network light; Octane
  audio honours its mute and relay. IRIX 5.3 no longer panics on files in the
  NFS share root. macOS NAT relays UDP over 9 KB. The PS/2 mouse sends
  packets IRIX keeps up with, and OpenBSD's mouse probe completes.

## September 2026

### Configuration and desktop usability

- **2026-09-29 — Debug environment precedence** (`e6bde88`): externally
  supplied debug environment variables survive default false/blank GUI/TOML
  settings. Explicit enabled/nonempty settings still replace those variables.
- **2026-09-30 — Desktop and GUI refinements** (`e38f38a`, `05242a6`,
  `6aa3a21`): UI updates, resize locking, and gr_osview startup fixes.
- **2026-09-30 — Example configuration defaults** (`08be293`): restore
  standard settings in `iris.toml` after diagnostic runs.

### Graphics (GR2 and IMPACT)

- **2026-09-28 — GR2 XZ/Extreme** (`5d07b4d`): replaces the XZ preview stub
  with an HQ2 command interpreter, RE3 software rasterizer, GE7 diagnostic
  storage, VC1/XMAP5/Bt457 display path, and framebuffer presentation.
  XZ is selectable on Indy/IP22; Extreme is restricted to IP22. Later
  September fixes add irisGL tokens, glyphs, polygons, window-ID clipping,
  context state, and homogeneous clipping (`2383f26`, `30fb4ff`, `a528f18`,
  `e806066`, `95b7ad0`, landed 2026-09-29). The GUI gains the corresponding
  GR2 board picker on the same date (`bb286ea`).
- **2026-09-30 — IMPACT/MGRAS board model** (`0b1ea38`): replaces the ID stub
  with HQ3 command processing, GE11 diagnostic storage, RSS 2D rasterization,
  VC3/XMAP/colormap/DAC scanout, interrupts, tracing, and replayable recordings.
  The OpenGL, TE1, and tiled pixel-memory work lands on October 6 (above).
  Solid, High, and Maximum configurations share the generic `GfxDisplay`
  output used by the CLI and GUI. See [MGRAS design](clanker/mgras/DESIGN.md).
- **2026-09-30 — Graphics DMA and FIFO fixes** (`5787d02`, `b5cc363`): improved
  DMA reads, FIFO handling, and fillrate benchmark crash fixes.

### Host services

- **2026-09-30 — Host calls and HostGL** (`c8dc330`, `1a93808`, `0be4d1c`):
  optional `hostcall` traps private user-mode syscalls 3000–3009; `hostgl`
  registers service 3000 to replay the guest replacement libGL's commands on
  the host GPU. The backend is macOS CGL; other platforms register no GL
  service. Guest libraries live in `atomchild411/iris-guest-tools`.
  `iris-hostcall` is a workspace member; `iris-hostgl` is excluded and builds
  only when requested through the feature.

### Graphics (REX3)

- **Drawing engine refactor** (`35a3b18`). One generic draw routine
  (`src/dev/ng1/rex3_generic.rs`, mode decoding in `src/dev/ng1/rex3_shape.rs`) is specialised
  ahead of time into 462 native draw functions (`src/dev/ng1/rex3_shaders.rs`, generated
  by `tools/gen_rex3_shaders.py` from a corpus of the draw modes the IRIX desktop
  uses). Most desktop drawing now runs through LLVM-optimised specialised code in
  every build, not only with `rex-jit`. The REX3 JIT and the precompiled set share
  one dispatch table. `src/rex3_simd.rs` is gone; the JIT profile moved to
  `src/dev/ng1/rex3_profile.rs`.
- VDMA copes with REX3 reporting busy; `advlast` fixed in the JIT; the REX3
  diagnostic counters were moved off the hot path behind the new default-on
  `rexdiag` feature, so a last-drops build can drop them with
  `--no-default-features` (`f1d0fcb`).
- **Crash fix: `rex-jit` CIDMATCH probe on aux-plane draws.** A draw into an
  overlay plane (OLAY/PUP/CID) with CID checking live re-derived the CID probe's
  offset against `fb_rgb` while the pixel pointer was already `fb_aux`-based,
  reading `fb_aux + (fb_aux - fb_rgb) + off` — a wild pointer that segfaulted the
  REX3 thread under X11. `Dm1::use_aux()` now picks the base in both shader
  emitters (`clanker/rex3/cidmatch-aux-plane-base.md`).
  Landed 2026-09-18 (`44f4b24`).
- The GFIFO push is retryable, and a shader rejected by a full compile queue can
  be requested again (`clanker/rex3/rex-jit-queue-retry.md`).
- `CIDMATCH` is a mask of permitted CIDs, not an equality value
  (`clanker/rex3/cidmatch-is-a-mask.md`).
- Blend-alpha handling fixed (`clanker/rex3/blendalpha-and-alpha-blending.md`).
- REX3 benchmarking tests; a triangle benchmark in `gltest`.

### CPU, timing, and audio

- **2026-09-30 — Indigo2 IMPACT IP28 / R10000** (`8579614`): fullhouse machine
  variant with 16 MB MEMCFG granules, RAM at `0x20000000`, board revisions,
  R10000 cache-operation semantics, 64 TLB entries, and 44-bit virtual
  addresses. Loads/stores/fetches use memory directly; shadow tag/data arrays
  answer CACHE operations and PROM diagnostics. Default Count is 97.5 MHz.
  Requires IMPACT graphics for the IP28 kernel.
- **2026-09-29 — CPU/cache correctness** (`a09186a`, `b7d2a18`, `70a5e39`):
  MTC0 retains full values for 64-bit CP0 registers, XContext fields follow
  the CPU's VA width, and Index_Store_Tag discards old line data without
  writing it back. MEMCFG changes update only affected device-map slots
  (`772e01c`).
- **2026-09-29 — Compare deadline handling** (`da4223a`): a far-future Compare
  value is not treated as a missed deadline; writing Compare acknowledges
  its pending match without delivering it again (`18109d8`, 2026-09-19).
- **2026-09-18 — Idle-pause interrupt handling** (`f1a561d`, `1390bf6`): wake
  a parked CPU as soon as a device raises an interrupt, and do not park when
  all interrupt sources are masked.
- **2026-09-29 — HAL2 pacing and output** (`38e510c`): wall-clock frame pacing
  on 250 µs timer wakes, bounded catch-up, DMA read-ahead tied to guest polls,
  a persistent host output stream, and resampling to its rate. Fixes stretched
  audio, repeated stale chunks, and lock-related hangs. Codec CLKID uses BRES
  generator numbers 1–3 (`39d304f`, 2026-09-19).
- **2026-09-18 — VDMA implementation split** (`e603daf`): specialised transfer
  paths in `src/dev/mc_vdma.rs` preserve translation and GIO packing rules.

- **CP0 Count runs at a fixed 33 MHz** (`066935b`). The slow/fast tick detection
  and Count/IP7 frequency inference are gone; a constant rate proved more stable.
  IRIX reports it as a 66 MHz CPU. `[clock] fixed_mhz` / `--clock-fixed-mhz`
  override it.
- **2026-09-19 — Guest clock offset** (`eab2df2`, `[rtc_offset]`, iris-gui General → Real-time clock).
  Start the DS1386 RTC shifted from host time by signed years, months, days,
  hours, minutes and seconds, e.g. `years = -18`. Applied only when the RTC is
  seeded from the host at startup; clamped to the chip's 1970–2039 range.
- IP7 delivery improved for Linux guests' timer checks and calibration.
- Misaligned-fetch exception, and Config.K0 cache modes including the reserved
  ones (`clanker/cpu/cache-attributes-and-fetch-alignment.md`).
- FR=1 FPU mode handled better, with a guard for `MOVCI`
  (`clanker/jitv2/fr1-pin-must-be-re-derived.md`,
  `clanker/cpu/movci-is-cp1-by-behaviour-not-encoding.md`).

### JIT v2

- **2026-09-21 — Whole-page compilation becomes the only implementation**
  (`8dfc365`): remove per-entry compilation; `j2wp` remains a compatibility
  alias for `jitv2`. Flushes no longer requeue preserved entry sets, and
  dispatch uses fast page lookup (`44e9b9e`, 2026-09-20; `da2bb7d`,
  2026-09-21). Shared absolute-PC exit blocks reduce code size (`e03b9b8`).
- **2026-09-29 — Broader compiled regions and persistent cache** (`36ec12b`):
  safe CP0 operations and LL/SC stay in regions through their interpreter
  handlers; add MIPS IV/FPU coverage and fix flush/reclamation failures.
  An optional disk cache reuses verified compiled pages between runs, keyed
  by build identity, page bytes, FR mode, and codegen settings. See
  [Persistent JIT cache](docs/jitv2-persistent-cache.md).
- **2026-09-30 — R10000 inline memory** (`839155a`, `afb8d1b`): direct loads
  and stores use the transparent memory window without cache-tag probes;
  the transparent-region gate tests the bitmap in one load.
- **2026-09-21 — FPU codegen** (`bea0af6`): CP1 usability checks in delay
  slots, conditional FPU moves, additional FP loads/stores, and literal zero
  IR operands.
- **2026-09-20 — Interrupt-check coalescing** (`3f51ff0`): `j2 intrun` can
  combine checks across eligible short instruction runs; default remains 1,
  and lockstep forces per-instruction checks.
- **2026-09-18 — Verifier and diagnostics** (`66d5151`, `156936a`): poison
  the verifier with its region-boundary sentinel and report JIT verification
  and policy flags in the build feature list.

- **2026-09-20 — Corpus capture moved to the pcp cache; `jitv2_corpus_dump` removed** (`e76520e`). The
  old Cargo feature dumped a raw 4KB page per compile request from inside the
  compile worker, with one entry offset encoded per filename and a
  `PhysicalCodePage::saved_bits` bitmap to dedup them. It had to be compiled in
  *before* the run that would produce the interesting pages, so a corpus could
  only be captured by deciding in advance you wanted one — and the corpus every
  `clanker/jitv2/` measurement cites was a local artifact that got lost, with no
  way to reproduce it.

  `j2 corpus [dir]` now walks the live JIT page cache on demand and writes one
  `.pcp` per page — the format `j2 dumppcp` already used, bumped to `IRISPCP2`
  with a `call_count`, for weighting a measurement by how hot a page actually
  was. The format stays entirely physical: no virtual address is recorded,
  because jitv2 compiles PIC precisely because one physical page is shared
  across processes, so no single VA is meaningful. `IRISPCP1` files still
  read. At introduction both compiler implementations could capture pages;
  the per-entry implementation was removed the following day. `zz_corpus_sizes` consumes a directory
  of `.pcp` files via `IRIS_CORPUS_DIR` instead of a file of filenames.

  Also fixed along the way: `Codegen::last_code_size` was `developer`-gated,
  which made the one number a codegen-size measurement needs available only in
  the build that invalidates such a measurement (`developer` forces
  `opt_level=none` and injects a per-instruction trace callout) — so
  `zz_corpus_sizes` reported `total_bytes=0` in exactly the build it was meant
  to measure. See `clanker/jitv2/corpus-capture-from-the-pcp-cache.md`, including
  the `requested`-vs-`compiled` trap that silently discards 99.5% of a corpus.

- **2026-09-19 — Compile churn avoidance** (`d1bf817`). Each page now remembers the bytes its
  last compile decoded, the entry points it published and the FR mode it was
  built for. A later compile request whose generation moved but whose *decoded*
  words are all unchanged re-validates the installed function instead of
  recompiling it — the common case where code and data share a 4KB page, so a
  write to the data bumps the generation and used to force a full
  analyze+codegen+finalize that emitted byte-identical code. On an IRIX 6.5
  boot this skips ~286k compiles, 98% of everything checked. Costs ~20MB
  (`PhysicalCodePage` 720 → 4976 bytes across the 4096-slot pool). `j2 status`
  and `j2 pcp` report the skipped/recompiled split (since last flush, and
  available in `lightning` builds, not just `developer`). See
  `clanker/jitv2/compile-churn-avoidance-snapshot.md`.
- Inline load/store for the R5000 cache model, not only the R4400.
- Physical code pages are found through a flat pfn array instead of a hash map;
  PC/BD stores are emitted only when needed; the last instruction on a page and
  excluded instructions share one path (early September).

### Networking and SCSI

- **2026-09-29 — NAT TCP backpressure** (`3e38408`): retain guest TCP data
  when a host reader is slow, instead of acknowledging bytes before the host
  has accepted them.
- **2026-09-19 — DNS response source** (`2b55ed6`): replies use the resolver
  address the guest queried, even when the host's upstream resolver differs.
- **2026-09-19 — Ethernet RX descriptors** (`b7bca7c`): stop the receive
  channel when its descriptor chain is exhausted so the guest can restart it.
- **2026-09-19 — SCSI write data phases** (`8434446`, `a68e7a3`): outbound
  PIO does not inherit DMA direction; data after a WRITE CDB is retained as
  data rather than decoded as a second command. Fixes Linux/NetBSD paths.

- **Guest DNS goes to the host's DNS server** (`src/net/host_dns.rs`): the first IPv4
  `nameserver` in `/etc/resolv.conf`, or the active adapter's server on Windows,
  re-read every few seconds so a VPN coming or going needs no restart. `8.8.8.8`
  is only the fallback.

### Testing and builds

- **2026-09-30 — Bare-metal suite coverage** (`2a796e2`, `5038af9`,
  `98a523e`): consecutive load/store and TLB-load cases, plus User-mode tests
  with UX enabled under KX/SX disabled, matching IRIX 6 n32 execution.
  Prebuilt benchmark provenance refreshed (`0f5c65c`; earlier `b6440aa`,
  2026-09-19).
- **2026-09-27 — Linux packaging** (`c5e3ad4`): riscv64 deb/rpm packages and
  pinned Ubuntu 24.04 runners; Anylinux/AppImage build fixes landed
  2026-09-25 (`b0e6f7b`).
- **2026-09-18 — CLI logging backend** (`edccb81`): install `env_logger` so
  warnings are visible; developer-mode CPU startup crash workaround
  (`45f26b8`).

- **cpu-tests validated on real SGI hardware** (`5150db0`). An Indy R4400 rev 6.0
  and an Indy R5000 rev 1.0 both pass every check; the logs are in
  `cpu-tests/oracle/`. All 15 original FP failures are confirmed IRIS bugs.
  `run/diff-hw.py` classifies a hardware log against an emulator one.
- CI now gates cpu-tests on the real failing count per CPU instead of on zero.
- New tests: CP0 instructions from User/Supervisor mode must raise Coprocessor
  Unusable; `identity/config_k0` is back; `mem/load_then_use`,
  `load_then_trap`, `load_then_more` and `fpu/trap_behind_a_load` cover the
  instructions right behind a load; an R4600 case with every expectation's
  source written down (`cpu-tests/docs/r4600.md`).
- `cp0/count_writable` no longer varies between runs.
- The prebuilt bench guest image was refreshed.

### iris-gui

- **2026-09-30 — UI consistency** (`e38f38a`): shared graphics board picker,
  memory controls, and processor clock controls across machine setup paths.
  Kernel tick rate appears next to MIPS; mouse injection is available from
  the monitor (`837b048`). The status bar also visualizes graphics FIFO depth
  (`a6f773e`, 2026-09-20).
- **2026-09-30 — First-frame resize locking** (`05242a6`): release the window
  size lock before calling `inner_size()` to avoid a recursive lock.
- **2026-09-19 — Machine lifetime cleanup** (`6ab3f11`): monitor/CI handles
  share the machine drop slot rather than retaining a dead `Machine` pointer.

- **2026-09-29 — Graphics board picker** in Configuration → General: Newport, GR2 XZ or GR2
  Extreme (Indigo2 only). Picking a GR2 board resets heads, resolution and
  `[impact]` to values `validate()` accepts; the Newport heads control is
  hidden for GR2.
- **2026-09-30 — IP28 / R10000 and IMPACT in the GUI.** The machine and CPU
  dropdowns include IP28 and R10000. New Machine selects R10000 and presets
  IMPACT graphics for IP28. Initially gated
  by `ip28`; all profiles are built in after the October 1 feature cleanup.
- **2026-09-30 — Unified graphics selection.** The picker writes
  `[graphics] board` for Newport, GR2 XZ/Extreme, or IMPACT Solid/High/Maximum;
  there is no separate `[impact]` section. Non-Newport boards reset heads and
  resolution to supported values. Extreme is restricted to IP22; changing to
  an unsupported profile falls back to XZ.
- **2026-09-30 — CP0 Count clock (Processor section, General tab):** a `[clock] fixed_mhz`
  control (was CLI/TOML only) with an "Auto" reset to the profile's default
  (33 MHz, or 97.5 MHz on IP28).
- **2026-09-30 — Kernel Hz next to MIPS in the status footer** (`Machine::fasttick_count`,
  new in core): the guest's own clock-tick rate — CP0 Compare matches, or the
  IOC's 8254 timer interrupts when IRIX uses those instead — distinct from
  the MIPS readout's host emulation throughput. The CLI's baked status bar
  has shown this since `837b048`; iris-gui had no equivalent readout at all.
- **2026-09-30 — Host services / host OpenGL build status on the Debug tab.** New passthrough
  `hostcall`/`hostgl` crate features (`iris/hostcall`, `iris/hostgl` — see
  `c8dc330`, `1a93808`): private syscalls 3000-3009 let an IRIX program built
  against the replacement libGL (iris-guest-tools) ask the host for something
  the emulated machine doesn't have, with host OpenGL the first service. There
  is no per-machine config for either — a guest either gets the trap or
  doesn't — so the GUI's only job is reporting what's built in (and, for
  `hostgl`, that only macOS/CGL has a backend so far).
- Scaling and resize fixes (`e93c5bb`): the VM screen scale is now the maximum
  draw scale, so a larger window centres the picture instead of stretching it;
  a snap-to-size request made while fullscreen is applied when fullscreen ends.
- **Windows crash fixes** (#94): window resizes are sent to the main event-loop
  thread instead of being called from other threads, the GL surface and the first
  `make_current` happen on the main thread, and further cross-thread UI fixes.
- `crash_diag`: silent Windows deaths (`0xC000041D`) are logged with a symbolised
  stack to `iris-crash.log` (`clanker/gui/windows-silent-exit-0xc000041d.md`).

## August 2026

### CPU

- **The CPU model is a runtime setting** (`e677edf`, `29158fc`). R4400 vs R5000
  used to be 99 `#[cfg(feature = "r5k")]` sites and a rebuild per CPU. Both
  models are now types monomorphised into every binary; `[machine] cpu`,
  `--cpu`, the GUI and `iris-bench` pick one. Snapshots record the CPU and refuse
  a crossed restore. The `r5k` feature is vestigial; `r5ksc`/`r5ksc_triton`
  refuse to build until the R5000 L1I bugs are fixed.
- R5000 IRIX boot hang fixed: the PROM is told there is no L2 (`98332ed`).
- Six `CpuDevice` methods that recursed instead of forwarding were fixed.
- `WAIT` in the disassembler; debugger fixes (breakpoints no longer alias
  adjacent instructions, `EXEC_RETRY` is retried in both debugger paths, a PC
  breakpoint waits until its instruction is fetchable, the step-off-breakpoint
  skip also applies to `step_one`); the GDB stub returns an error for unreadable
  memory instead of zeros.
- FPU flag synchronisation and rounding-mode fixes found by cpu-tests; R5000 L1
  cache test fixes.
- `MipsCore` reorganised: the interrupt word, `in_delay_slot` and its target live
  in the core; fields reordered for cache locality; the cycles counter is a plain
  variable. Cranelift upgraded 0.116 → 0.134, and every dependency except the
  egui stack updated (`clanker/build/dependency-upgrade-gotchas.md`).
- IP7 is driven by a host timer instead of instruction counting (`1e05210`), and a
  fixed CP0 Count clock option was added (superseded in September).

### Memory, caches and translation

- **ppmem**: host-MMU-backed physical memory (`--features ppmem`,
  `docs/ppmem-design.md`).
- **tcache**: transparent cache on top of ppmem (`--features tcache`,
  `docs/tcache-design.md`), with `tcache_verify`.
- **nutlb**: a direct-mapped data-side translation cache, later reworked around a
  validity bitmask and made permanent (`docs/nutlb-design.md`). nanotlb is
  invalidated on ASID changes. `tlbcheck` walks the JTLB after every write;
  `jitstats` instruments the inline-memory path.

### JIT v2 (new) and the old JIT (removed)

- **jitv2** (`c340118`): a physical-page Cranelift compiler with memory-resident
  registers and no speculation (`clanker/jitv2/jit-v2-design.md`). Over the month:
  a multi-threaded compile pool with a lock-free queue (`[jitv2] threads`,
  `--jitv2-threads`), compiles triggered on page transitions, FMOVCF and DADDIU
  emitters, interpreter fallbacks that don't break streaks, NOP elimination,
  lazily materialised cycle counts, inline L1D loads/stores for lines already in
  cache, a dirty-cache-page probe, self-modifying-code detection, and a Windows
  x64 callout ABI that returns status in registers.
- `jitv2_opcodefusion` (LUI+ORI/ADDIU, branch+NOP) exists but is **off by
  default** after it broke Linux (`clanker/jitv2/jitv2_lui_fusion_foreign_delay_slot_hazard.md`).
- `j2wp` whole-page compile, `jitv2_lockstep`, `jitv2_smc_check`,
  the `j2` monitor command (`clear`, `deny`, `pagewb`,
  `html` physical code page visualiser, …) and the `jitv2-analyze`,
  `jitv2-verify`, `jitv2-pcp-dump` tools.
- Status-bar feedback for JIT activity.
- **The original tiered MIPS JIT was removed** (`33c4e68`), along with its
  `jit` feature, `IRIS_JIT*` environment variables and `clanker/jit/`.

### Bare-metal testing and benchmarking

- **cpu-tests** (`866925c` onwards): a self-checking MIPS III/IV suite that runs on
  the emulated CPU with no OS — ALU, mul/div, memory, branches, exceptions, CP0,
  TLB, FPU (88 tests), caches and MIPS IV — plus `run/matrix.sh` for R4400/R5000 ×
  interpreter/jitv2 and a CI workflow.
- Emulator support for it: `--load-elf` and the `loadelf`/`loadbin` monitor
  commands (`src/elf.rs`); a default-off **test device** in GIO slot 0 with guest
  console, machine-state JSON dump and exit code (`--test-device`,
  `src/dev/testdev.rs`), later with a host clock and a retired-instruction counter.
- **bench/** (`07d8a3b`): 46 kernels in six groups, each checksummed against a
  golden value, reporting throughput, guest MIPS and an accuracy score.
  **iris-bench** runs, compares and sweeps builds (`matrix`, `host`).
  `bench/irix/` covers workloads under a booted IRIX.

#### Benchmark, for everyone

- **The benchmark runs in-process, on every platform.** `iris-bench run` and
  the GUI's Benchmark tab no longer spawn anything: the guest binary is linked
  into `iris` (`bench/prebuilt/`, `src/benchsuite.rs`) and runs on a headless
  machine the emulator builds for itself (`iris::bench_runner`). No MIPS cross
  toolchain, no ELF on disk, no subprocess, and nothing written outside the
  application container — so the Benchmark tab ships in App Store builds.
  `iris-bench run --iris PATH` still measures a separate binary in a subprocess,
  which is what `matrix` needs.
- **The bare-metal suite got 2.5x faster** (117 s → 46 s for a full r4400
  lightning run). `--load-elf` skips the PROM, so the SCC's transmitter was never
  enabled and every character the guest printed burned a 100,000-iteration spin
  waiting for a TX-empty bit that would never come. `cpu-tests` gets the same
  speedup. See `clanker/testing/scc-serial-output-from-bare-metal-code.md`.
- **Quick mode** (`iris-bench run --quick`, and the GUI's default): about half
  the wall clock for the same numbers to within a couple of percent. It never
  runs fewer kernels, it only shortens the timed passes. Requested through a
  test-device register (`TESTDEV_RUN_CONFIG`); every field means "unrestricted"
  when zero, so older emulators are unaffected. Refused by `iris-bench reference`.
- **Every result records the machine it measured**: CPU identity and revision
  and the L1/L2 geometry from CP0 Config, and the RAM banks from MEMCFG, printed
  as a header and as `#cache` / `#memory` lines.
- **Any MIPS CPU is identified and runs.** The suite names R4000, R4400, R4600,
  R4700, R5000, R8000, R10000, R12000, R14000, RM5200 and RM7000 from PRId and
  runs on anything else too; `golden.h` was always CPU-independent.
- **Platform limits documented** in
  `clanker/testing/bare-metal-harness-platform-assumptions.md`.
- `iris::bench_report` holds the report parser, data model and reference table,
  shared by the CLI, the runner and the GUI.

### Platforms and devices

- **Indigo2 (IP22)**: its own PROM with an embedded fallback (`src/prombini2.rs`),
  INT2 and the fullhouse interrupt layout, a second SCSI controller, NVRAM in the
  93CS56 serial EEPROM (`nveeprom`), MC revision bump for the PROM, and vertical
  retrace delivery for Indigo2 graphics.
- **DaynaPort SCSI/Link** (`--features daynaport`, `734660b`): Ethernet over the
  SCSI bus as a per-ID target with its own NAT or PCAP backend
  (`docs/dev/daynaport.md`, `clanker/plans/iris-daynaport-target.md`).
- **TFTP server** in the NAT gateway for PROM network boot (`--tftp-dir`,
  `src/net/tftp.rs`).
- **SGI volume headers**: volume-directory support and the `mkvh` tool.
- SCSI fixes for Linux (phantom LUNs, mode pages, MODE SENSE(10)) and the Indigo2.
- PS/2: report that the aux mux is unsupported (fixes the mouse in Debian 7);
  keyboard and mouse enable/disable toggles.
- REX3 framebuffer dump (`rex fbdump`); 8-bit DCB writes packed into the top of
  the word; alpha compare fixed.

### iris-gui

- **Benchmark tab** (in-process, ships everywhere) and a **CPU picker** shown
  wherever the machine is described.
- JIT and Ultra64 are opt-in build features rather than always on.
- Sends physical key positions instead of layout-translated keys (#72); captures
  the macOS window handle on the main thread (abort on first frame); file dialogs
  open where the file is; never pairs a file name with a directory on macOS.
- Installer: the R5000 build got its own AppId, then was dropped when the CPU
  became a setting.

### Tooling, CI and diagnostics

- **Release and App Store pipelines** moved into this repo (`f40a1c1`):
  manual dispatch, dry run by default, publish on request. One variant per
  platform: lightning + rex-jit + camera + chd.
- One `suites.yml` workflow for both bare-metal suites.
- `iris-ci`: the socket read timeout follows the caller's deadline instead of a
  fixed 300 s.
- Stack sizes raised for machine construction and tests.
- Build warnings cleaned up; the `r5ksc_triton` and non-JIT builds fixed.
- `scripts/build-manifest.sh` emits a per-build crate manifest.
- Snapshot fixes: the MC timebase is re-anchored at start, HPC3 PDMA latched
  flags are serialized, SCC RR0 is normalised against emptied FIFOs, and the L1D
  dirty bit is encoded where the hardware keeps it (late July).

## July 2026

### Graphics

- Removed dirty-rectangle tracking; fixed line (`fline`) drawing, line stipple
  (`lspattern`/`zpattern`) and accelerated quads/spans; fixed a packed HOSTRW read
  that drew black bars; fixed SoftWindows corruption (#46).
- GL compositor falls back from GL 3.2 / GLSL 1.50 to GL 2.1 / GLSL 1.20; the 2px
  framebuffer offset is gone, and the 1024x768 mode displays correctly.
- Screenshots after the first work with the GL compositor.
- The status bar shows the IP7 rate instead of the (constant) refresh rate.

### CPU

- **Interpreter opcode fusion** (`252efb5`, part of `lightning`): branch+NOP,
  LUI+ADDIU/ORI and add/sub+load/store pairs dispatch as one.
- Inlined completion tails.
- Per-instruction statistics (`instr_stats`); FPU rounding modes and control-bit
  reads/writes fixed; targeted FPU-instruction logging.
- Delay-slot fix for a branch that is not taken.

### Platforms and devices

- **Indigo2 IP22 platform** (`f2d0bff`): `[machine] profile`, fullhouse MC/IOC,
  a Newport XL on the GIO graphics slot, plus the then-existing Indy XZ/Elan
  and Indigo2 IMPACT preview stubs (removed/replaced in September), dual-head Newport and
  forced Newport resolutions.
- IndyCam CDMC register map and power-on defaults corrected
  (`clanker/video/indycam-cdmc-register-map.md`).
- NFS resolves `.` and `..` server-side.
- NAT: port forwards to rsh/rlogin use a reserved source port, probing for a free
  one (`clanker/net/rsh-forward-needs-reserved-source-port.md`).
- Recent HAL2 changes reverted after they broke audio.
- `libchdman-rs` 0.288.8 (BSD-3-Clause; drops GPL-3.0), then 0.288.9 (bin/cue fix).
- Machine and other large objects are constructed with bigger stacks (#60).

## June 2026

### iris-gui (new)

- The optional egui front-end introduced on May 31 continued to gain
  machine management, display, input, and distribution improvements.
- Live MIPS readout; fewer framebuffer copies; X11 mouse capture fix;
  IntelliMouse wheel support in the core.
- **Mac App Store support**: security-scoped bookmarks, interpreter-only under the
  App Sandbox, notarised-distribution entitlements, winit's private blur API
  stubbed out (guideline 2.5.1, `clanker/macos/appstore-private-api.md`), camera
  and network entitlements made testable, keyboard capture, CHD folder grants,
  licenses window, and `PRIVACY.md`.
- Adaptive framebuffer filtering and the left control column; windowed-first
  sizing with a VM-screen scale; NVRAM at a stable per-user path, seeded on
  first run, with automatic MAC detection and writing; managed location for new
  disk images; NET status light; redesigned Networking tab with live subnet
  changes and a "Check networking" dialog; CHD copy-on-write UI; powered-off
  overlay; `bundled` build feature and "Use embedded PROM".
- GL teardown runs on the refresh thread that owns the context (fixes a segfault
  on power-off and window close).

### Networking

- **In-process NFS server** (`src/net/nfsudp.rs`, eight increments ending `685f534`):
  NFSv2 for IRIX 5.3 and NFSv3 for 6.x, MOUNT v1/v3, a duplicate-request cache,
  IP-fragment reassembly, and READDIR that respects `count`. The external
  `unfsd` and its `--unfsd`, `--nfs-port` and `--mountd-port` options are gone.
- **PCAP bridged networking** (`--features pcap`, `2c83ac8`), with capture-
  permission elevation and installer plumbing, an NFS responder on a virtual LAN
  IP (`nfs_pcap_ip`), live NIC changes, and a fix for RX starvation on busy LANs.
- **XDMCP** reverse-proxy helper (`src/net/xdmcp.rs`, `docs/xdmcp.md`).
- FTP passive-mode helper for inbound port forwards; port forwards can be
  rebound live; NAT adoption and "networking off" diagnostics.

### Storage

- **Hot-swappable CD-ROM** (#47): load a disc at runtime with RCtrl+F12 (CLI) or
  Ctrl/Cmd+F12 (GUI), empty trays, and three changer bugs fixed.
- **CHD copy-on-write** (`fe8d449`): writes go to a `.diff.chd` sidecar and are
  folded back into the base on exit ("Synchronizing disks…").
- **WD33C93A rewrite** for OpenBSD (`1cdf836`), plus SCSI fixes for Linux, NetBSD
  and OpenBSD and a `scsi_deferred_int` setting for the BSDs.

### Other emulation

- **Ultra64 N64 development board** (`--features ultra64`) in GIO slot 0, bridged
  over shared memory to a modified gopher64.
- GL-based display compositor, window resizing and fullscreen.
- vmap TLB indexing fixed for NetBSD's large pages; serial TX-empty interrupt no
  longer fires constantly (Gentoo).
- Mouse clicks on the IndyCam image fixed by clip-mode and CID checks in the REX3
  JIT; compositor modularised.
- Indycam capture works on Linux hosts (V4L).

## May 2026 — snapshots, CHD and CI

### Late May: GUI and devices

- **2026-05-31 — Optional egui front-end** (`a8b8262`, contributed by Dani
  Sarfati): named machines with autosave in `gui.json`, iris.toml import/export,
  embedded framebuffer, input capture, safe-stop dialog, and icons.

- **VINO / IndyCam** end to end: pixel pipeline, CDMC and SAA7191, host camera
  capture on macOS, SYSID bit 4 so IRIX attaches the driver, I2C fixes, capture
  on IRIX 6.5, colour and interlace fixes (`clanker/irix/vino-*`,
  `clanker/video/indycam-end-to-end-capture.md`).
- **Idle park** (`--features idle-pause`, off by default): the CPU thread sleeps
  while IRIX idles. The REX3 GFIFO consumer parks instead of spinning, the refresh
  thread skips unchanged frames, and the winit loop waits when idle.
- IRIX install guide for 5.3 and 6.5.22 (`clanker/irix/irix-install.md`) with
  `tools/inst-*.py` helpers; config templates `iris-irix53.toml` and
  `iris-irix65.toml`; per-config `nvram = "..."`.
- SCSI: IRIX miniroot install hang fixed
  (`clanker/scsi/miniroot-install-hang-scsi0-dma-irq-storm.md`).
- `--serial-log` mirrors ttyd1 output; the monitor port stays bound under `--ci`;
  telnet option negotiation on the serial and monitor listeners.
- `iris-ci rtc-save`, `cdrom-eject`, `cdrom-load`; `get`/`put` work under a
  `/bin/sh` guest shell.
- Monitor: `ps2 type`/`enter`/`status`, `proc info`.
- `chd-extract` tool.
- First R5000 support (slower than R4400 under the interpreter because every
  cache access probes two ways).
- Enabled build features are printed at startup.
- A configured SCSI device that can't attach is a fatal error.

### Storage and automation

- **CHD images** (`--features chd`, May 18–20) for SCSI disks and CD-ROMs, via the
  `libchdman-rs` crate.
- Configurable NAT subnet; unprivileged ICMP on macOS.
- Time and NTP answered by the gateway (late May).
- `tlbvmap` on by default, TLB translation statistics, a shadow TLB with cooked
  values.
- `gr_osview` and `jot` fixed on IRIX 5.3; 12bpp colour-index decoding fixed.
- CD-ROM enabled by default; TCP forwarding regression from the CI work fixed.
- NetBSD no longer hangs on DCB access.

The snapshot and CI work below landed on 2026-05-03.

The headline is a complete snapshot/rollback stack: capture
the full machine state to disk, restore it, roll back inside a session, ship
snapshots between machines over HTTP, and validate that any of the above
produces deterministic results.

### Added

#### Snapshot system

- **Save/restore/rollback** (`save_snapshot` / `load_snapshot` /
  `ci_restore` / `ci_rollback` on `Machine`). Captures CPU, MC, IOC, HPC3,
  REX3, RTC, EEPROM, SCSI, Seeq, and all RAM banks plus the COW disk
  overlay. Snapshots live under `saves/<name>/`.
- **In-memory rollback checkpoint** (Phase 2.1): `ci_rollback` skips disk
  by replaying a cached `RollbackCheckpoint` taken at the last `ci_restore`.
  Measured ~42 ms per rollback on M2 vs 145–213 ms for the disk path.
- **Reflink overlay capture** (Phase 1.3): on APFS / btrfs / xfs, snapshot
  copies of multi-GB COW overlays use `clonefile(2)` / `FICLONE` and consume
  ~18 MB actual disk for a 4 GB apparent overlay.
- **Auto-fork-on-restore** (Phase 2.3): `ci_restore` captures the overlay's
  dirty-sector set so the running session can mutate the disk without
  poisoning the parent snapshot.
- **Scratch SCSI volume** (Phase 2.4): a host-controlled raw block device
  for file injection/extraction without networking. Configure with
  `scratch = true` in `iris.toml`; iris pre-formats it with a minimal SGI
  Volume Header so IRIX surfaces it as `/dev/rdsk/dks0dNs0`. CI commands
  `scratch-write` / `scratch-read` / `scratch-clear` / `scratch-info`. New
  module `src/sgi_vh.rs`.
- **Content-addressable chunked RAM** (Phase 3.1): each RAM bank and
  framebuffer is split into 64 KB chunks, BLAKE3-hashed, stored once under
  `saves/.cas/`. Snapshots reference chunks by hash; identical chunks
  across snapshots share storage. A second snapshot of an unchanged
  machine adds **zero bytes** to disk. New module `src/chunk_store.rs`.
- **Snapshot determinism validator** (Phase 3.3): `validate <name>
  [<n_instructions>]` loads the snapshot twice with peripheral threads
  stopped, steps each pass `n_instructions` times in-line, and diffs the
  resulting CPU register digests. 1M instructions in 265 ms. Surfaces
  `load_state` field omissions, host-wallclock leakage at load time, and
  unrestored TLB/cache structures. New module `src/validate.rs`.
- **Snapshot library commands** (Phase 3.2):
  - `tree` — render snapshot parent-chain hierarchy
  - `diff <a> <b>` — per-device, per-RAM-chunk, per-COW-sector delta
  - `gc` — sweep CAS chunks not referenced by any kept snapshot
- **HTTP snapshot registry** (Phase 3.4): `pull <url> <name>` and `push
  <url> <name>` ship snapshots between machines. URL layout mirrors disk
  layout, so any static HTTP server (`python3 -m http.server` against
  `saves/`) works as a read-only pull source. Pull validates each chunk's
  BLAKE3 hash; push uploads chunks first and the manifest last so an
  interrupted push never publishes an incomplete snapshot. Hand-rolled
  HTTP/1.1 client over `std::net` — no new dependency. New module
  `src/registry.rs`. Demonstrated 138× speedup on warm pulls (21 ms vs
  2.9 s) thanks to local-CAS dedup.

#### CI control socket

`--ci` enables a Unix-domain control plane at `/tmp/iris.sock`. New
newline-delimited JSON commands beyond the existing `start` / `quit` /
`serial-{send,read}` / `wait-serial` / `screenshot`:

- `save` / `restore` / `rollback` / `list` / `info` / `delete`
- `validate`
- `tree` / `diff` / `gc`
- `scratch-write` / `scratch-read` / `scratch-clear` / `scratch-info`
- `pull` / `push`

#### Snapshot manifest

A `snapshot.toml` at the top of every snapshot directory records:
- `schema_version` (currently 3)
- `host_arch` (cross-arch loads are refused — FPU bit-layout differs)
- `iris_git_rev` (warns on mismatch)
- `created_at_unix`
- `parent` (snapshot name this was restored from, if any)
- `description`
- `installed_bundles`

`tree` walks `parent` to render snapshot lineage; `diff` uses it to
report what changed between two related snapshots; `gc` uses it to
compute the live chunk set.

#### Tests and validation

- **Per-device round-trip property tests** (Phase 1.7): every `Saveable`
  device has a `save_load_round_trip` test that mutates state, captures
  v1 = `save_state()`, loads v1 into a fresh device, captures v2 =
  `save_state()`, asserts v1 == v2. Catches `load_state` field omissions
  before they corrupt snapshots silently. Covers 10 devices:
  `eeprom_93c56`, `ds1x86`, `ioc`, `pit8254`, `mc`, `mips_tlb`, `ps2`,
  `z85c30`, `wd33c93a`, `seeq8003`.
- **CiSerialBackend regression test**: round-trips a 53-char single-line
  `dd` command through the loopback to prevent regression of the chunked-
  input drop bug (see Fixed below).
- 28+ new unit tests across the new modules; all 198+ lib tests pass.

### Changed

- **Snapshot schema version bumped twice this release**:
  - **v0 → v1** (Phase 1.2): added `snapshot.toml` manifest with
    `schema_version`, `host_arch`, `parent`, etc.
  - **v1 → v2** (Phase 2.2): per-device state moved from `*.toml` (hex
    strings) to `*.bin` (postcard-encoded `BinValue`). cpu state file
    shrunk 24% (3.65 MB → 2.79 MB) and parses 3.4× faster (19.7 ms → 5.8 ms).
  - **v2 → v3** (Phase 3.1): RAM banks and framebuffers moved from raw
    `bank{N}.bin`/`rex3_*.bin` files to the content-addressable chunk
    store at `saves/.cas/`. Each snapshot writes a tiny `chunks.bin`
    manifest of per-bank/per-framebuffer chunk hashes.
  - **Backward compatibility**: load reads any of v0/v1/v2/v3; the
    appropriate code path is dispatched off `manifest.schema_version`.
    New saves write the highest version.
- **`load_snapshot` refactored** into `load_snapshot_inner` (private) +
  `load_snapshot` (public, auto-starts CPU + peripherals on return) +
  `load_snapshot_paused` (used by the determinism validator; leaves all
  threads stopped).
- **`Machine::with_paused`** helper: briefly stops all device threads to
  perform a host-side mutation (used by scratch-write etc.), then
  resumes — but only restarts the CPU if it was running before, so
  pre-`start` operations don't auto-launch the CPU.
- **iris.toml**: documented `[scsi.2]` scratch-volume block (commented
  out by default). New optional fields `scratch: bool` and `size_mb:
  Option<u32>` on `ScsiDeviceConfig`.

### Fixed

- **`cp0_compare` write recalibration: synthetic clock available behind
  `--features ci_clock`.** The previous implementation in
  `src/cpu/mips_core.rs` measured `Instant::now()` between successive
  Compare writes to compute a wallclock-stretched `count_step`. Two
  passes from the same starting state would see different host
  scheduling → different `dt_ns` → different `count_step` → different
  timer-interrupt timing → divergent guest execution. With
  `--features ci_clock` we swap in `dt_ns = (cycles since last Compare
  write) * 10ns` (R4400 ~100 MIPS), giving the Phase 3.3 validator
  `deterministic: true` at any N. Default builds keep the wallclock
  path so interactive desktop sessions retain real-time IRIX timing.
  Tradeoff under `ci_clock`: guest wall-clock no longer tracks host
  wall-clock — exactly what reproducible CI wants.
- **CiSerialBackend chunked-input loss** (Phase 3.5). The SCC channel-A
  RX worker silently dropped bytes when its 8-byte `rx_queue` was full,
  producing the symptom `dd if=/dev/rdsk/dks0d2s0 bs=512` arriving at
  the IRIX shell as `dd if=/d=512`. Fixed by holding the byte in a
  local `pending: Option<u8>` slot and retrying instead of dropping —
  proper flow control: bytes only leave `host_to_guest` when there's
  downstream space. Regression test `long_input_round_trips_without_loss`
  in `src/dev/z85c30.rs`.
- **EEPROM round-trip**: discovered during 1.7 testing that the EEPROM
  has 128 words (not 256). Test corrected.
- **IOC round-trip**: `load_state` re-runs `update_interrupts()` which
  re-derives the MAP_INT0/MAP_INT1 cascade bits in `l0_stat`/`l1_stat`.
  Test now calls `update_interrupts` before the first save so the saved
  state already reflects the cascade — matches what a real running
  machine always shows.
- **Z85c30 default constructor binds TCP** 8880/8881 on `new()`; tests
  use `new_null()` instead so two test instances don't race on the same
  ports. Also the right choice for CI mode (which already used it).

### Deprecated / Descoped

- **Persistent JIT cache** (was Phase 2.5): descoped at the time; a different
  compiled-page cache for JIT v2 landed on 2026-09-29 (see September). Interp on M2 hits
  Indy parity (60–100 MIPS for integer code). The plan-cited 1.5–2× JIT
  win wasn't worth the maintenance burden of an unstable JIT (still-open
  POST hang on M2, prior Loads-tier and store-correctness issues). At the
  time the JIT stayed mothballed behind `--features jit`; that JIT was
  removed entirely in August 2026 and replaced by jitv2.

### Module map

New modules under `src/`:

| Module | Purpose |
|---|---|
| `sgi_vh.rs` | Minimal SGI Volume Header writer for the scratch volume |
| `chunk_store.rs` | Content-addressable chunk store (BLAKE3, 64 KB) |
| `validate.rs` | Snapshot determinism check (interp two-pass diff) |
| `registry.rs` | Hand-rolled HTTP/1.1 client for snapshot pull/push |

Existing modules with significant changes:

| Module | Changes |
|---|---|
| `snapshot.rs` | Manifest, BinValue (postcard), ChunksManifest, write_state/read_state, write_chunks_manifest |
| `machine.rs` | save/load/restore/rollback orchestration, with_paused, scratch_path, schema-version-aware dispatch |
| `ci.rs` | 15+ new commands |
| `mips_exec.rs` | step_n_inline, state_digest, CpuStateDigest |
| `mips_core.rs` | Deterministic `cp0_compare` recalibration |
| `cow_disk.rs` | Reflink-based overlay capture |
| `z85c30.rs` | RX worker pending-byte hold, save_load_round_trip + long_input_round_trips_without_loss tests |
| `config.rs` | scratch + size_mb on ScsiDeviceConfig |

### Performance numbers (M2 interp)

| Metric | Value |
|---|---|
| Cold restore (disk) | 145–213 ms |
| In-memory rollback | 42 ms |
| Save (warm CAS, no guest changes) | 232 ms |
| Save (cold CAS, first save) | 851 ms |
| 1 MB scratch-write while CPU running | 31 ms |
| 1M-instruction determinism check | 265 ms |
| Snapshot pull (cold local CAS) | 2.9 s / 268 MB |
| Snapshot pull (warm local CAS) | 21 ms / 3.5 MB metadata |
| 100 snapshots from same parent (estimated) | ~1.5 GB total vs ~27 GB without dedup |

### Dependencies added

- `postcard = "1"` — non-self-describing binary serde format for v2 device state and v3 chunks manifest.
- `blake3 = "1"` — content hashing for the CAS chunk store.

No HTTP client dependency added — `registry.rs` uses `std::net::TcpStream`
directly.

---

#### `iris-ci` wrapper binary

Driving the CI socket via raw `printf … | nc -U /tmp/iris.sock` proved tedious
and error-prone in real use (long lines, brittle JSON quoting, hand-managed
timeouts, bs=512 foot-guns). New `iris-ci` companion binary replaces all of
that.

#### Subcommands

**Direct passthroughs to socket commands:**
`ping`, `start`, `quit`, `save`, `restore`, `rollback`, `list`, `info`,
`delete`, `tree`, `diff`, `gc`, `validate`, `screenshot`, `pull`, `push`,
`serial-send`, `serial-read`, `serial-wait`, `scratch read`, `scratch write`,
`scratch clear`, `scratch info`.

**High-level macros** for the multi-step rituals that dominate a real CI loop:

- `iris-ci boot` — the full PROM-menu-to-login dance (start CPU + wait
  `Option?` + send `1` + wait `IRIS console login`) in one command.
- `iris-ci login [USER]` — sends username + handles vt100 prompt + waits for
  `#`. Defaults to `root`.
- `iris-ci run "<cmd>"` — sends a shell command, waits for the prompt,
  prints just the captured stdout, returns non-zero on guest failure. Uses
  csh `$status` by default; `--shell sh` switches to `$?`. Solves the SCC
  echo-of-input ambiguity by waiting for `\nIRIS-CI-RC=` (only matches at
  the start of the output line, never inside the typed-input echo line).
- `iris-ci put HOST_FILE [--to GUEST_PATH]` — copies a host file into the
  guest. Stages bytes in the scratch volume, drives the guest with
  `dd if=/dev/rdsk/dks0d2s0 of=… bs=512 count=N` where N is computed
  automatically, then truncates the destination to the original byte length
  with `dd if=/dev/null of=… bs=1 seek=N count=0`. **The user never types
  bs=512 or sector counts.**
- `iris-ci get GUEST_PATH [--to HOST_FILE]` — pulls a guest file out.
  Zeros scratch, drives the guest `dd … bs=512 conv=sync,notrunc` to write
  with sector padding, looks up the byte count via `wc -c`, reads back
  exactly that many bytes from scratch.
- `iris-ci script FILE` — runs a sequence of iris-ci commands from a file
  (one per line, `#` comments, double-quoted args). Each step prints
  `[ok Nms] <line>` or `[FAIL Nms] <line>: <error>`. Aborts on first
  failure with non-zero overall exit.

#### Connection options

- Default socket `/tmp/iris.sock`; override with `--socket PATH` or
  `IRIS_SOCKET` environment variable.
- `--json` for raw JSON responses (scriptable). `--quiet` for silent-on-success.
- Exit codes: 0 success, 1 socket/connection error, 2 iris error response,
  3 local error (file not found, etc.).

#### Implementation

- New binary `iris-ci` at `src/iris_ci_main.rs` (~700 lines), declared as
  `[[bin]]` in `Cargo.toml`. No new dependencies — reuses the existing
  `clap`, `serde_json`, and `std::os::unix::net`.
- Single-request, single-response per invocation. Connects, sends one
  newline-delimited JSON request, reads one line of response, shuts down
  the write side so the server's read loop exits cleanly.

#### What this replaced in the manual test runbook (since deleted)

| Before | After |
|---|---|
| 6-step PROM-to-shell ritual via `printf` + `nc` | `iris-ci boot && iris-ci login` |
| `printf '%s\n' '{"cmd":"serial-send",...}' \| nc …` | `iris-ci serial send "..."` |
| Hand-built `dd if=… bs=512 count=K` recipes for file injection | `iris-ci put localfile.tar` |
| Hand-built `dd … conv=sync,notrunc` + `wc -c` for extraction | `iris-ci get /tmp/foo --to ./foo.tar` |
| Multi-line shell sequences with manual error handling | `iris-ci script tests/scenario.iris` |
| JSON output piped through `head -c` and visually parsed | Pretty-printed tables + `--json` opt-in |

## April 2026 — initial release

- First public code (2026-04-01): an SGI Indy (R4400) emulator booting IRIX 6.5
  and 5.3 with Newport graphics, HAL2 audio, SCSI, the SEEQ Ethernet with a NAT
  gateway, PS/2 input, a monitor console and serial ports.
- Early additions: 2x window scale, ICMP on Windows, unfs3-based file sharing
  (replaced in June), port forwarding, headless mode, copy-on-write disk
  overlays, the first MIPS JIT (removed in August), the REX3 draw-shader JIT
  (`rex-jit`), a custom GFIFO, TLB vmap and nanotlb fast paths, many interpreter
  micro-optimisations, the GDB stub, screenshots, CD-ROM block size fixes and
  monitor commands for the CD changer.
