Me and my homies Claude and Gemini present:


# IRIS — Irresponsible Rust IRIX Simulator

An SGI Indy / Indigo2 / O2 / Octane / Origin / Onyx / Fuel / Tezro emulator, vibed into existence with Rust and AI assistance.
Boots IRIX 6.5 and 5.3 to a usable system. Has networking, X11, and a framebuffer.
Every machine carries its own SGI PROM, so a disk image is all you need to bring.

![IRIS running IRIX 6.5](screen.png)

**Status snapshot:**

- **Indy IP24** — primary daily-driver; IRIX desktop, X11, networking all work.
  R4400 (default) or R5000, picked at runtime. Newport (REX3) graphics with
  mouse/keyboard, HAL2 audio, IndyCam/VINO.
- **Indigo2 IP22** — two SCSI controllers and the fullhouse interrupt layout.
  Choose Newport XL, GR2 XZ/Extreme, or IMPACT graphics; GR2 and IMPACT use command interpreters and software rasterizers
  (see [Indigo2 IP22](docs/indigo2-ip22.md)).
- **Indigo2 IMPACT IP28** — R10000 CPU and IMPACT graphics, with IRIX 6.5
  booting to the desktop. Two 512 MB banks provide 1 GB of RAM
  (see [Indigo2 IP28](docs/indigo2-ip28.md)).
- **SGI O2 IP32** — CRIME/MACE system with GBE display; runs IRIX 6.5.22 to the
  desktop and OpenGL. R5000, R10000 or R12000, configurable RAM, networking, SCSI.
  (see [SGI O2 (IP32)](docs/o2-ip32.md)).
- **SGI Octane IP30** — R10000/R12000/R14000 with IOC3, RAD audio, ISP1040 SCSI,
  and IMPACT or VPro (Odyssey) graphics. Up to 2 processors, up to 8 GB RAM,
  optional PCI cards (NVMe, Fibre Channel) in an XIO PCI module or shoehorn.
  Boots IRIX 6.5.30 to desktop/serial. (see [SGI Octane (IP30)](docs/octane-ip30.md)).
- **Origin 200 IP29, Origin 2000 IP27, Onyx2 IP27** — SN0 (NUMA) machines with
  R10000 or R12000 node boards, running the stock IP27 PROM. Onyx2 supports
  InfiniteReality (KONA) graphics.
  (see [Origin 200](docs/origin200-ip29.md), [Origin 2000](docs/origin2000-ip27.md), [Onyx2](docs/onyx2-ip27.md)).
- **SGI Fuel IP34** — IP35 platform with R14000, IOC3, ISP12160, L1 console;
  supports VPro V10/V12 graphics and a PS/2 or USB keyboard and mouse. IRIX
  6.5.30 boots to login. (see [Fuel (IP34)](docs/fuel-ip34.md)).
- **SGI Tezro IP53** — IP35 platform with up to 4 R16000 processors, PIC/PXBOW,
  IOC4, ISP12160; supports VPro V12 graphics, an optional ICE1724 audio card,
  and virtio-serial and virtio-9p devices. (see [Tezro (IP53)](docs/tezro-ip53.md)).
- **Origin 3200 and Onyx 3000 IP35** — C-bricks with R12000 processors and
  an I-brick with Fibre Channel storage; Onyx 3000 adds an InfiniteReality3
  G-brick or a VPro V12 V-brick. (see [Origin 3200](docs/origin3200-ip35.md),
  [Onyx 3000](docs/onyx3000-ip35.md)).

Prebuilt releases are available in [GitHub Releases](https://github.com/techomancer/iris/releases).

## Q&A

**Q: What is it?**

**A:** An SGI Indy / Indigo2 / Indigo2 IMPACT / O2 / OCTANE / Origin / Onyx / Fuel / Tezro emulator with runtime-selectable R4400, R5000,
R10000, R12000, R14000 or R16000 CPUs. Emulates enough hardware that IRIX
boots to a usable system: shell, networking, X11, the works.

**Q: But why?**

**A:** Wanted to see how far vibe coding could go, and to learn some Rust along the way.

**Q: You could have improved MAME.**

**A:** Didn't seem like fun.

**Q: So did you learn Rust?**

**A:** LOL, my brain hurts. Let's not get ahead of ourselves.

**Q: What LLMs did you use?**

**A:** Mostly Claude, some Gemini. They wrote a lot of the hard parts. (This was written by Claude, the humble AI assistant).

**Q: Can I contribute?**

**A:** Yes, bug reports and merge requests are welcome.

**Q: Regrets?**

**A:** Yes.


## Current status

- IRIX 6.5 boots to multiuser, networking works (ping, telnet, ftp, rsh, NFS, XDMCP)
- IRIX 5.3 works too
- **Indy IP24:** X11 / Newport (REX3) graphics works, with mouse and keyboard input
  (IntelliMouse wheel included), HAL2 audio, and IndyCam video-in through VINO.
  Experimental live rendering on the host GPU (`graphics.raster = "wgpu"`).
- **Indigo2 IP22:** Newport, GR2 XZ/Extreme, and IMPACT graphics; two SCSI controllers
- **Indigo2 IP28:** R10000, IMPACT graphics, and up to 1 GB with two 512 MB banks
- **O2 IP32:** CRIME/MACE, GBE display, R5000/R10000/R12000, up to 1 GB, two SCSI buses, networking
- **Octane IP30:** R10000/R12000/R14000, up to 2 CPUs, up to 8 GB RAM, IMPACT/VPro graphics,
  ISP1040 SCSI, RAD audio
- **Origin 200/2000, Onyx2 IP27:** SN0 NUMA machines; Onyx2 supports InfiniteReality graphics
- **Fuel IP34:** IP35 platform, R14000, IOC3, ISP12160, L1 console, VPro optional,
  PS/2 or USB (`[machine] usb_input`) keyboard and mouse, optional ICE1724 audio
  (an `ice1724` device)
- **Tezro IP53:** IP35 platform, up to 4 R16000 CPUs, PIC/PXBOW, IOC4, ISP12160, VPro optional,
  ICE1724 audio (an `ice1724` device)
- **Origin 3200 / Onyx 3000 IP35:** R12000 C-bricks and Fibre Channel storage;
  Onyx 3000 adds InfiniteReality3 or VPro V12 graphics; optional ICE1724 audio
  (an `ice1724` device)
- R4400, R5000, R10000, R12000, R14000, R16000 CPUs, selected per machine at runtime
- A built-in PROM for every machine (the stock SGI images, packed into the
  binary); `prom` names a file to run instead
- Sound on every machine that has it (HAL2, the O2's MACE audio, RAD, ICE1724)
  through the `iris-audio` crate: PulseAudio or PipeWire on Linux, WASAPI on
  Windows, CoreAudio on macOS, or into a WAV file (an `audio` entry's `file:PATH`)
- Cranelift JIT compiler for MIPS to host code (`jitv2`, optional, experimental) with
  persistent compiled-page cache, GPR register caching in loops, and faster FPU/inline paths;
  plus a REX3 draw pipeline of 400+ precompiled specialised draw functions and an
  optional REX3 shader JIT (`rex-jit`), an IMPACT raster pipeline JIT
  (`gr4-jit`), a GR2 (XZ / Extreme) span JIT (`gr2-jit`), and host-GPU rasterization
  for VPro and IMPACT via wgpu (the separate `wgpu` feature; `gpujit` turns on the
  three graphics JITs)
- Copy-on-write overlays protect base disk images. Compressed CHDs use
  MAME-style `.diff.chd` sidecars; uncompressed CHDs write in place unless
  an overlay is requested.
- Hot-swappable CD-ROM with runtime disc switching; CD-ROM images can be read
  straight from an `http://` or `https://` URL; NVM Express (NVMe) storage on
  O2/Octane; Fibre Channel disks on the Octane and the IP35 I-brick
- Snapshots on the Indy, Indigo2, O2 and Octane: save, restore, in-memory rollback,
  content-addressed deduplication and HTTP push/pull (see [STORAGE.md](STORAGE.md)).
- Built-in NAT gateway with DHCP, host-DNS forwarding, port forwarding, an
  in-process NFSv2/v3 server, TFTP for PROM network boot, a read-only rsh
  server for `inst` from a host directory, and FTP/XDMCP helpers;
  PCAP bridging onto a real LAN, or a private stream Ethernet segment
- Built-in VNC server (RFB 3.8) with keyboard/mouse and an optional password,
  served by CLI or iris-gui
- Virtio-serial (multi-port, TCP/Unix sockets) and virtio-9p (a host directory
  the guest mounts) on the Indy, Indigo2, Octane and Tezro, for guests with drivers
- Headless mode and a CI control socket (`iris-ci`) for automation
- Optional desktop front-end with machine management, a Performance tab for
  tuning the host cost on small machines, a built-in VNC server, and a
  benchmark tab; machines use the CLI TOML schema in isolated folders with
  relative paths. Each platform's download carries its own native shell over one
  shared core: `iris-gtk` (GTK 4) on Linux, `iris-appkit` on macOS and
  `iris-win32` on Windows. There are apps for the iPad and for Android tablets,
  foldables and Chromebooks too. The older egui `iris-gui` still builds from a
  checkout and runs anywhere
- DaynaPort SCSI/Link Ethernet (Indy, Indigo2, Octane) and the N64 development
  board (Ultra64, in a GIO slot), both enabled per machine in the config
- Other guests: Linux (Debian 7, Gentoo), NetBSD and OpenBSD have had SCSI,
  interrupt and timer fixes land for them. They are not regularly tested, so
  expect rough edges


## Getting started

Download Windows, macOS, and Linux builds from
[techomancer/iris releases](https://github.com/techomancer/iris/releases).
The CLI and iris-gui are developed in this repository. Dani Sarfati contributed
the GUI and its Mac App Store distribution support.

You need:

- A hard-disk image with IRIX 6.5.22 (or 5.3) for Indy. To produce one, follow
  [clanker/irix/irix-install.md](clanker/irix/irix-install.md) (install from the
  original media CDs into an empty CHD/raw disk).
- A PROM image (optional): every machine has its own PROM built in, and `prom`
  names a file to use instead, such as `070-9101-011.bin` for Indy,
  `070-1367-012.bin` for Indigo2 IP22 or `ip32prom.rev4.18.bin` for the O2.
  `cargo run -p iris-prom -- show FILE` says what is in a PROM file.

Now, if you feel like typing some commands in console. Sync the project and:

```
cargo run --release
```

The project pins a nightly toolchain (`rust-toolchain.toml`); rustup picks it up
automatically.

For the complete core/GUI build-feature lists, configuration keys, CLI
options, defaults, conflicts, and environment controls, see
[FEATURES.md](FEATURES.md). It also contains build examples, CPU details,
and JIT implementation notes. The GUI tour is in
[iris-gui-README.md](iris-gui-README.md); Windows/WSL launch guidance is in
[wsl/README.md](wsl/README.md).

See [CHANGELOG.md](CHANGELOG.md) for dated changes and
[clanker/TODO.md](clanker/TODO.md) for the feature-completion backlog.


## Documentation

Start with **[FEATURES.md](FEATURES.md)** for the complete build-feature and
configuration inventory for both `iris` and `iris-gui`.

| Guide | Contents |
|---|---|
| [HELP.md](HELP.md) | CLI usage, TOML examples, serial access, and guest setup. |
| [debug.md](debug.md) | The monitor console's full command reference, the GDB stub, the MCP server, traces and other introspection. |
| [HACKING.md](HACKING.md) | How the emulator is built: bus and device traits, threads and locks, the GFIFO, jitv2. |
| [iris-gui-README.md](iris-gui-README.md) | GUI build, machine management, input, disks, networking, benchmarks, and distribution. |
| [FEATURES.md](FEATURES.md) | All build features, profiles, configuration keys, CLI switches, GUI settings, diagnostic environment controls, CPU specifications, and JIT behavior. |
| [NETWORKING.md](NETWORKING.md) | PCAP bridging, the stream segment and DaynaPort setup; [DaynaPort protocol](docs/dev/daynaport.md) and [XDMCP](docs/xdmcp.md) provide implementation and remote-display detail. |
| [STORAGE.md](STORAGE.md) | CHD, overlays, snapshots, CI automation, and scratch-volume file transfer. |
| [TESTING.md](TESTING.md) | Rust and guest tests, benchmark commands, CPU matrices, and performance methodology. |
| [CHANGELOG.md](CHANGELOG.md) | Dated repository changes. |
| [clanker/TODO.md](clanker/TODO.md) | Current feature-completion backlog. |
| [wsl/README.md](wsl/README.md) | Windows/WSL build, launch, and troubleshooting. |
| [PRIVACY.md](PRIVACY.md) | Privacy policy; [App Store review notes](docs/appstore-review-response.md) describe distribution constraints. |

Hardware, testing, and development references:

| Area | Documentation |
|---|---|
| Machine profiles | [Indigo2 IP22](docs/indigo2-ip22.md), [Indigo2 IMPACT IP28](docs/indigo2-ip28.md), and [GR2 XZ/Extreme](docs/graphics/gr2-xz-extreme.md), the [SGI O2 (IP32)](docs/o2-ip32.md), the [SGI Octane (IP30)](docs/octane-ip30.md) with its [address map](docs/octane-ip30-address-map.md) and [multiprocessor notes](docs/octane-ip30-multiprocessor.md), the SN0 machines: [Origin 200](docs/origin200-ip29.md), [Origin 2000](docs/origin2000-ip27.md) and [Onyx2](docs/onyx2-ip27.md), and the IP35 machines: [Fuel](docs/fuel-ip34.md), [Tezro](docs/tezro-ip53.md), [Origin 3200](docs/origin3200-ip35.md) and [Onyx 3000](docs/onyx3000-ip35.md). |
| Graphics boards | [Overview](docs/graphics/README.md): [Newport](docs/graphics/newport.md), [GR2](docs/graphics/gr2.md), [IMPACT](docs/graphics/mgras.md), [VPro](docs/graphics/vpro.md), [InfiniteReality](docs/graphics/kona.md) and the [O2's display](docs/graphics/o2.md). |
| PCI and storage cards | [PCI on the Octane](docs/pci.md), [NVMe](docs/nvme.md), [Fibre Channel](docs/fibre-channel.md), [Adaptec AIC-7880 SCSI (O2)](docs/dev/aic7880.md). |
| Peripherals | [MIDI in IRIX](docs/midi.md) (a host MIDI device on a serial port), [virtio-serial](docs/dev/virtio-serial.md) (guest byte channels, Indy/Indigo2/Octane/Tezro), [virtio-9p](docs/dev/virtio-9p.md) (a host directory the guest mounts), [REX3](docs/dev/rex3.md), [HAL2 audio](docs/dev/hal2.md), [WD33C93A SCSI](docs/dev/wd33c93a.md), [QLogic ISP1040 SCSI (Octane)](docs/dev/isp1040.md), [IOC3 Ethernet (Octane)](docs/dev/ioc3-ethernet.md), [IOC3 PS/2 keyboard and mouse (Octane)](docs/dev/ioc3-ps2.md), [IOC3](docs/dev/ioc3.md), [CS4216 codec (Indy, Indigo2)](docs/dev/cs4216.md), [interrupt map](docs/interrupt_map.md), and [Ultra64](docs/dev/ultra64.md) / [N64 GIO specifications](docs/dev/ultra64-gio.md). |
| CPU test suite | [Suite README](cpu-tests/README.md), [current status](cpu-tests/docs/status.md), [findings](cpu-tests/docs/findings.md), [gotchas](cpu-tests/docs/gotchas.md), and [emulator support](docs/cpu-test-support.md). |
| CPU test infrastructure | [Toolchain](cpu-tests/docs/toolchain.md), [memory map](cpu-tests/docs/memory-map.md), [oracle overview](cpu-tests/docs/oracle.md), [hardware oracle](cpu-tests/oracle/README.md), [R4600 notes](cpu-tests/docs/r4600.md), and [original test plan](cpu-tests/PLAN.md). |
| Benchmarks and memory tests | [Benchmark suite](bench/README.md), [prebuilt assets](bench/prebuilt/README.md), [reference results](data/bench_reference.README.md), [GUI benchmark design](clanker/plans/gui-benchmark-plan.md), and [memory stress utility](test/memstress/README.md). |
| Architecture and debugging | [HACKING.md](HACKING.md), [runtime debugging](debug.md), [agent instructions](clanker/CLANKER.md), and the [clanker/](clanker/INDEX.md) notes. |
| Memory and JIT design | [Persistent JIT cache](docs/jitv2-persistent-cache.md), [inline memory](docs/jit-inline-memory.md), [JIT performance analysis](clanker/plans/jitv2_performance_analysis.md), [physical RAM](docs/ppmem-design.md), [address decode table](docs/devmap-design.md), [transparent cache](docs/tcache-design.md), and [historical TLB design](docs/nutlb-design.md). |
| Plans and task briefs | [clanker/plans/](clanker/plans/): CHD sync, the NFS server, the networking GUI, the DaynaPort target, PCAP distribution, the NAT stack redesign, jitv2 performance analysis. Written as working documents; read their status notes first. |
| HostGL tooling | [Khronos ABI registry tooling](iris-hostgl/tools/khronos/README.md). |

### CHD image support

CHD hard disks and CD-ROMs mount directly. Compressed parents stay untouched;
writes use MAME-style diff sidecars. See [STORAGE.md](STORAGE.md#chd-image-support)
for the backend/licensing details and [HELP.md](HELP.md) for disk preparation.

### PCAP bridged networking (`--features pcap`)

PCAP places the guest on a physical LAN through a host capture interface.
Library/driver requirements, permissions, licensing, setup, and caveats are in
[NETWORKING.md](NETWORKING.md#pcap-bridged-networking---features-pcap).

### DaynaPort SCSI/Link

The SCSI Ethernet adapter is built in and attached per machine. See
[NETWORKING.md](NETWORKING.md#daynaport-scsilink) for its configuration,
driver links, and network isolation requirements.

### Emulated CPU

R4400, R5000, and R10000/R12000/R14000/R16000 are selected at runtime. The specifications,
configuration examples, performance context, and snapshot compatibility rules
are in [FEATURES.md](FEATURES.md#emulated-cpu).

### JIT compilers

Optional `jitv2` compiles MIPS code; `rex-jit` compiles Newport draw shaders
alongside the precompiled drawing routines; `gr4-jit` compiles IMPACT raster
pipelines; `gr2-jit` compiles GR2 RE3 span pipelines. `gpujit` turns on all
the graphics JITs and is the recommended
build (`--features lightning,gpujit`). See
[FEATURES.md](FEATURES.md#jit-compilers) for their behavior, defaults,
limitations, persistent caches, and corpus-measurement tools.

### Copy-on-write disk overlay

Overlay modes keep base images clean while the guest writes. Configuration,
commit/discard behavior, and CHD sidecar rules are in
[STORAGE.md](STORAGE.md#copy-on-write-disk-overlay).

### Snapshots and rollback

Save/restore, rollback, deduplication, and HTTP snapshot transfer are documented
in [STORAGE.md](STORAGE.md#snapshots-and-rollback). GR2/IMPACT snapshot coverage
is incomplete; that guide states the limits.

### CI control socket and `iris-ci`

Use [STORAGE.md](STORAGE.md#ci-control-socket-and-iris-ci) for Unix/TCP setup,
commands, serial capture, and scripts. `--ci` keeps offscreen graphics alive.

### Scratch volume — file injection without networking

Host-to-guest file transfer through a raw scratch disk is described in
[STORAGE.md](STORAGE.md#scratch-volume--file-injection-without-networking).

### Input

Click the window to grab mouse and keyboard. In the `iris` window Right Ctrl
releases the grab (on macOS Right Cmd does too, since Mac keyboards have no
Right Ctrl); in `iris-gui` it is Ctrl+Alt (Option+Command on macOS), with
Ctrl+Alt+Esc as a fallback. When the window loses focus, keys and mouse
buttons still held in the guest are released. Mouse and keyboard use standard PS/2 emulation,
including an IntelliMouse scroll wheel (the Fuel can take a USB keyboard and
mouse instead, with `[machine] usb_input`). Keys are sent by
physical position, so set IRIX's `keybd` to your layout.

**Note:** Alt-tabbing away from the window can garble keyboard input in IRIX
terminal apps. Use `telnet 127.0.0.1 2323` (with port forwarding configured)
for a clean terminal instead.


### Testing and benchmarking

See [TESTING.md](TESTING.md) for Rust tests, bare-metal CPU/benchmark suites,
matrix runs, reference hardware, and performance methodology.

### Agent notes (`clanker/`)

The [clanker/](clanker/INDEX.md) folder holds working notes written mainly
for AI coding agents: debugging lessons, subsystem gotchas, investigation
logs, plans, the backlog, agent skills and the MCP server. They are terse and
dated, but often the fastest way to learn why something is the way it is.
[clanker/INDEX.md](clanker/INDEX.md) lists them by subsystem.
[CLAUDE.md](CLAUDE.md) and [AGENTS.md](AGENTS.md) link to the agent
instructions, `clanker/CLANKER.md`; `rules/` links to `clanker/` for old
references.

## License

BSD 3-Clause (`LICENSE`).

IRIS links `libchdman-rs` (>= 0.288.8), which — along with the MAME CHD core
it vendors — is also BSD 3-Clause, so the whole binary stays BSD 3-Clause. See `LICENSE-libchdman-rs.txt` for that third-party
notice.

The status bar and debug overlays use SGI's Screen 16 bitmap font, copyright
Silicon Graphics, Inc., under the MIT license. `iris-display/src/vga_font.rs` is generated
from it by `tools/gen-screen-font.py`.

The Octane's device models are ported from [Origami](https://github.com/jamesbraid/origami)'s
[QEMU models](https://github.com/jamesbraid/qemu-sgi-origami), by the same
author, also BSD 3-Clause.

The Octane's boot flash (`src/dev/sflash.rs`) derives from MAME's
[`intelfsh.cpp`](https://github.com/mamedev/mame/blob/master/src/devices/machine/intelfsh.cpp),
BSD 3-Clause, by Aaron Giles.

## Whodunnit?

Dominik Behr and contributors


## Contribution policy

We have no problems with LLM generated code. In fact most of IRIS is made with LLMs.
But that doesn't mean we don't do proper software engineering. So lets keep PRs small and reasonable to review. One issue/fix per PR, preferably in one commit, since LLM code churn doesn't help with clarity. Lets keep this bisectable too.
