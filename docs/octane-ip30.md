# SGI Octane (IP30)

The Octane is SGI's 1997 workstation: one or two R10000s on HEART (the memory
controller and interrupt hub), a Crossbow switch joining the widgets, the
onboard Bridge (XIO to PCI) carrying two QLogic ISP1040 SCSI controllers, the
IOC3 I/O chip (serial ports, keyboard and mouse, the clock, Ethernet) and RAD
audio, and a graphics board on one of the XIO ports. IRIS emulates an
Octane with one or two processors ([two processors](octane-ip30-multiprocessor.md)):
a 195 MHz R10000 by default, or a 360 MHz R12000 or a 600 MHz R14000. The
Bridge's PCI bus, its wiring and reset are described in [pci.md](pci.md).

With the built-in IP30 PROM (version 4.17, the 879,312-byte image, SHA-256
`ee4722ca6f9b821f…`) and an installed IRIX 6.5.30 disk, the machine boots to a
serial login.
`hinv` reports the processor, HEART revision D, 128 MB, Crossbow 1.3, both
QL1040B controllers with the disk at unit 1 on controller 0, both IOC3 serial
ports, the parallel port, `ef0` and the RAD audio processor. With the Solid
IMPACT board fitted (the default) and a blank NVRAM, the PROM comes up on
the graphics console and IRIX starts X to the login screen and a desktop.
The guest pings the NAT gateway, fetches files from its TFTP server and
accepts telnet logins through a port forward. Sound played in IRIX (for
example `playaiff`) comes out of the host's audio device; `no_audio` turns it
off. `reboot` comes back to the login prompt. jitv2 builds run it too.

iris-gui runs the Octane as well: choose "SGI Octane (IP30)" as the platform.
The editor offers the Octane's three processors, its IMPACT and VPro boards or
no graphics board, and the bank sizes HEART takes. The PROM is the built-in one
unless you pick an image, and the flash file is optional. The Indy and Indigo2
NVRAM seeding and Ethernet-address row do not apply and are skipped.

## Configure the machine

An Octane is set up with the shared keys; `[machine] flash` is the one key
only it has. (`[machine] flash` is the older spelling, still read.)

```toml
# prom = "IP30prom.bin"      # optional: overrides the built-in 4.17 PROM
nvram = "nvram.bin"           # the DS1685 clock's NVRAM: the PROM's settings
banks = [128]                 # MB in each HEART bank
headless = true               # no window, no keyboard
serial_log = "serial.log"
nat_subnet = "192.0.2.0/24"

[machine]
profile = "octane_ip30"
cpu = "r10000"
flash = "flash-ip30.bin"      # keep the PROM's flash records between runs

# The graphics board is a device entry: type = "impact" (default model "solid"; "high", "max"),
# type = "vpro" (model "v6", "v8", "v10" or "v12"), or type = "none" at = "graphics".
[[devices]]                   # headless: no board
type = "none"
at   = "graphics"

[[port_forward]]
proto = "tcp"
host_port = 2323
guest_port = 23

[[devices]]
type = "hdd"
at   = "scsi0/t1"
path = "irix6530.raw"
overlay = true
```

Paths are relative to the directory iris runs in. Every key is listed in
[FEATURES.md](../FEATURES.md). `machine.cpu` is `r10000` (revision 2.7),
`r12000` (revision 3.5, 2 MB secondary cache) or `r14000` (revision 2.4, 2 MB).
`[clock] fixed_mhz` sets CP0 Count, half the pipeline clock. Unset it is
97.5 MHz for the 195 MHz R10000, 180 MHz for a 360 MHz R12000 and 300 MHz for a
600 MHz R14000.

## PROM and flash

iris carries the IP30 PROM 4.17 from the IRIX 6.5.30 media and runs it
when `prom` is left at its default, unless `prom.bin` or `IP30prom.bin` (the
name IRIX ships it under in `/usr/cpu/firmware`) is in the directory iris runs
in. `prom = "(embedded)"` selects the built-in PROM whatever files are there,
and a file `prom` names must load (at most 1 MiB) or iris stops with an error.

The PROM is loaded into the boot flash, a 1 MiB part with the Intel/Sharp
command set on the Bridge's first chip select, where the PROM also keeps its
persistent records. `[machine] flash` names a file holding the whole flash, so
those records survive from run to run; it is created from the PROM when missing
or empty, and an existing file of exactly 1 MiB is used as it stands (delete it
after changing `prom`). A file of any other size is refused with an error and
left untouched. Without it the flash starts from the PROM every run.

## Memory

`banks` lists the megabytes in each of HEART's four banks (each a matched
pair of DIMMs). Valid sizes are 64, 128, 256, 512, 1024 and 2048; fill the
banks from the first with no gap, 8 GB at most. The shared default `[128, 128]` is 256 MB.
The PROM sizes the banks itself; IRIX has been booted with 128 MB.

## NVRAM

The PROM keeps its environment (`console`, `AutoLoad`, boot paths) in the
NVRAM of IOC3's DS1685 clock, including its extended RAM. `nvram` names the
file it is kept in (512 bytes). A blank NVRAM makes the PROM pick the graphics
console; set `console=d` (or start from an image that has it) for the serial
console.

## Disks

The `[[devices]]` entries list the devices on the two ISP1040s: `scsi0/t1` to `scsi0/t15` are the
ids on the internal bus (controller 0), `scsi1/t1` to `scsi1/t15` those on the external
bus (controller 1). IRIX expects its system disk at
`scsi0/t1`. Raw images and `overlay = true` work as on the other
machines ([STORAGE.md](../STORAGE.md)). The controller's own firmware is
stored and never run; SCSI commands go to iris's shared target model. The
monitor's `scsi` and `cow` commands reach controller 0 (`scsi1`, `cow1` the
external bus).

The PROM loads a file from a disk's volume header
(`boot -f dksc(0,1,8)vmlinux`) one ELF segment per SCSI read, and its
ISP1040 driver cannot issue a read of more than about 720 KB: a larger one
times out, and one over about 1.1 MB also corrupts the PROM's adapter state
and panics it. This is the PROM's own limit, not the emulator's. IRIX's
volume-header files are small enough; an 11 MB Linux `vmlinux` is not.
`mkvh build` splits each larger segment of an ELF executable into 512 KB
segments, which the PROM loads one after another, so a Linux kernel put in
the volume header with `mkvh` boots from disk (`--no-split` copies a file
unchanged). Loading over the network (`bootp()vmlinux`) has no such limit.

More storage goes on an option board in a spare XIO slot (a `pci_shoehorn` or
`pci_cage` device, the PCI module; see [pci.md](pci.md#option-boards-in-xio-slots)):
an [NVMe controller](nvme.md) (`type = "nvme"`), or a
[Fibre Channel adapter](fibre-channel.md) with a loop of disks (`type = "qla2200"`).

## Digital sound

The Octane's own RAD has stereo AES3 and eight channels of ADAT, in and out,
beside its analog sound. An `audio` entry connects a port to a device of the
host (macOS):

```toml
[[devices]]
type = "audio"
at = "adat"
input = "BlackHole 16ch"
input_first = 1          # records channels 1 to 8
output = "BlackHole 16ch"
output_first = 9         # plays to channels 9 to 16

[[devices]]
type = "audio"
at = "aes"
output = "default"       # the default device
```

A port without an `input` records silence, and one without an `output` is not
heard. In the Mac app the toolbar's Audio menu has a line for each, and keeps what
is chosen. In the monitor `audio-source adat ...` and `audio-output adat ...` change
them while IRIX runs. `backend = "file:PATH"` plays into a WAV file instead.

In IRIX, choose the ADAT or AES output in the Audio Panel to make it the one
programs use. The digital inputs run at 48 kHz.

## Personal Video

The OCTANE Personal Video option board ("EVO") goes in a spare XIO slot. One
video board is enough for most uses, and the [DIVO](#divo-the-digital-video-board)
is the better one: digital, and in and out at once.

```toml
[[devices]]
type = "personal_video"
at = "slot_b"
```

Beside a VPro use `slot_c`: the VPro takes `slot_b`. The camera entry below then
goes at `slot_c/video`.

IRIX needs its software (the `evo` product and, on 6.5.30, its `evo_6530m`
update; both are in `dist/unbundled` on the second 6.5.30 overlay disc)
and a kernel rebuilt with it. If `hinv` does not list the board, the driver is
not in the kernel; if `videod` says `no devices found`, it does not find the
board's module. As root, then reboot:

```
echo "USE: evo" > /var/sysgen/system/evo.sm
ln -s mips4/evo.so /usr/lib32/dmedia/video/evo.so
autoconfig -f
```

With both, `hinv` lists `Personal Video: unit 1,
revision 2.0`, and with `/usr/etc/videod` running, `vlinfo` lists the board's
video sources, drains and controls.

A `camera` entry at the board's `video` slot is what its inputs see:

```toml
[[devices]]
type = "camera"
at = "slot_b/video"
backend = "webcam:0"     # host camera 0; or "syphon:App/Server" (macOS), "test_pattern", "black"
standard = "ntsc"        # or "pal"
fit = "letterbox"        # keep a 16:9 picture's shape; the default stretches it
```

The host camera is on only while something in IRIX captures, and for five
seconds after. Then, in IRIX, as root:

```
/usr/etc/videod &               # or once: chkconfig videod on, and reboot
vidtomem -v 2 -f picture        # one frame, to picture-00000.rgb
videoin                         # live, in a window
```

Node 2 is the analog input. Nodes 0 and 1, the digital ones, show the same
picture. Every packing SGI documents for the board works, as do zoom and
clipping. With a PAL source, set the board's timing to 625 lines in IRIX too.

On macOS, `[graphics] syphon = true` publishes the Octane's screen to other
applications; see [o2-ip32.md](o2-ip32.md#syphon-video-to-and-from-other-mac-applications).

What IRIX sends to the board's video output, with `memtovid` for example, is the
Syphon server `Personal Video` on macOS (in builds with the `syphon` feature). It
needs no setting, and appears with the first field. Pictures go out whole, both
fields together.

Not modelled: capturing the screen (its node shows the camera), and
the input's brightness, contrast and colour controls.

`--log evo` traces the board's registers. What is modelled, and what the model is
based on, is described at the top of `src/dev/evo.rs` and `src/dev/evo_vgi1.rs`.

## DIVO, the digital video board

SGI's Digital Video Option takes and gives standard-definition serial digital
video (720 by 486 or 576), without the scaling and filtering of an analog
input, and does both at the same time. A new Octane made in an iris app has one.
It fits beside a Personal Video board and a VPro:

```toml
[[devices]]
type = "divo"
at = "slot_a"
flash = "divo.flash.bin"   # keeps what IRIX writes into the board

[[devices]]
type = "camera"
at = "slot_a/video"
backend = "webcam:0"       # as for Personal Video
```

Give it the `flash` file: IRIX updates the board's flash in the first two starts,
and `videod` does without the board in both. With the file kept, the board is
there from the third start on.

IRIX 6.5.30 has only an update of the board's software, `divo_6530m` in
`dist/unbundled` on the second overlay disc. Install it (in `inst`, type
`set rulesoverride on` before `from`: the update wants a base product the
discs do not have), then run `tools/irix/divo/setup.sh` once as root and
restart twice; it makes up the files that SGI's first DIVO CD would have
brought, and the first restart builds a kernel with the driver. Then `hinv` lists
`DIVO Video: controller 0 unit 0: Input, Output`, and `vlinfo` has `DIVO_0`.

SGI's test programs are in `/usr/dmedia/bin/DIVO`:

```
divo_vidtomem -c 2 -F 3 -f picture     # two frames, to picture_00000.rgba and on
divo_memtovid -c 1 -F 1 -f picture -l  # picture_00000.rgb to the output, until stopped
```

The board also fits the [Onyx2](onyx2-ip27.md#digital-video), the
[Onyx 3000](onyx3000-ip35.md#digital-video) and Origin 3200, the
[Tezro](tezro-ip53.md#digital-video) and the [Fuel](fuel-ip34.md#digital-video).

What goes to the output is the Syphon server `DIVO` on macOS. Not modelled: the
board's sound, compressed video (DV, DVCPRO, SDTI, Rice), 10- and 12-bit pixels,
and high definition, which was another SGI board. `--log divo` traces the board.

## Shared directory and virtio-serial

The onboard Bridge has four free PCI devices (4 to 7). iris uses 5 to 7 for virtio devices
that need a guest driver (IRIX has none of its own); device 4's INTA is the IOC3's SuperIO
interrupt pin, so nothing takes it. A virtio entry with no `at` takes them in the order
7, 5, 6; `at = "xio15/pci0/N"` picks one:

- A `virtio_9p` device puts a host directory on the Bridge, which a
  guest with a 9P2000.L driver mounts by its `tag`. `owners = "passthrough"`
  with `uid_map` and `gid_map` shows the host's owners instead of one
  configured `uid` and `gid`. It needs a Unix host. See
  [virtio-9p.md](dev/virtio-9p.md). A snapshot is refused while one is present.
- A `virtio_serial` device puts a multiport console on the Bridge,
  its ports served on host TCP ports or Unix sockets. See
  [virtio-serial.md](dev/virtio-serial.md). A snapshot keeps it. Bytes the
  host had not yet delivered are not saved.

## Console, keyboard and mouse

The console is IOC3's first serial port, `serial1`, on TCP 127.0.0.1 (8880
unless a `serial` device says otherwise), and `serial_log` copies what it sends to a file, adding to
an existing log unless `serial_log_overwrite` is set; the second port is
`serial2`. The PROM's `console` variable picks between the
serial and graphics consoles; `headless` removes the window and unplugs the
keyboard. With no keyboard the Octane PROM sends its console to serial itself.
A power-on with blank NVRAM stops at "Diagnostics failed. [Press any key to
continue.]" until one key arrives on `serial1`. Whether real hardware stops there
too is unknown.

A PS/2 keyboard and mouse are plugged into IOC3's two PS/2 ports (the keyboard
is left out under `headless`);
the iris window (or iris-gui) and the monitor's `ps2` commands type and
move them. The PROM and IRIX run the keyboard in scan code set 3. How the
controller works and what each driver does with it is in
[ioc3-ps2.md](dev/ioc3-ps2.md).

The front lightbar is two IOC3 general-purpose pins: pin 0 the white power
LED, pin 1 the red fault LED. The GUI's front LED shows them, green for white
and red for red.

## Graphics

An IMPACT board sits on widget 12, slot A, where real Octanes report it
(OCTANE Dual Head Installation Guide, 007-3531-002); a VPro sits on widget 11,
`slot_ab`. The IMPACT is the same raster chips as the Indigo2 IP28's IMPACT
boards behind the Octane's XIO host interface (the HQ4), with interrupts and
DMA through HEART. A device entry (`--device impact,model=max`) picks
the board, as on the other machines:

| Value | The PROM's name | GEs / REs | Texture |
|---|---|---|---|
| `type`, `model` | The PROM's name | GEs / REs | Texture |
|---|---|---|---|
| `impact`, `solid` (default) | SI | 1 / 1 | none |
| `impact`, `high` | SI with texture option | 1 / 1 | 4 TRAMs |
| `impact`, `max` | MXI | 2 / 2 | 4 TRAMs per RE |
| `vpro`, `v6` | V6 | (VPro, BUZZ A) | in its 32 MB board memory |
| `vpro`, `v8` | V8 | (VPro, BUZZ A) | in its 128 MB board memory |
| `vpro`, `v10` | V10 | (VPro, BUZZ B) | in its 32 MB board memory |
| `vpro`, `v12` | V12 | (VPro, BUZZ B) | in its 128 MB board memory |

The two textured boards are new and less tested than the SI. Its screen is the iris window
and what iris-ci screenshots show; the keyboard and mouse are IOC3's PS/2
ports. `type = "none"` at `graphics` leaves the port empty, and the machine
then runs on its serial console with no window.

An Octane takes graphics boards in any XIO slot, one device to a slot. SGI's
Dual Head module (Octane2 Dual Head Installation Guide, 007-4493-001) is the
real case: the first board sits in `slot_ab` (`xio11`) and a
`vpro` entry at `slot_cd` (`xio10`) adds the second. The guide gives no port numbers: 11 for
`slot_ab` is from a measured Octane2, and 10 for `slot_cd` is inferred from it. iris does not enforce what
SGI limits for power, cooling or fit (the module's lack of room for another XIO
board, two processors, an IRIX release, no VPro beside an IMPACT), so the pair
takes one processor or two and any board may sit beside any other. The board in
`slot_ab` is head 0 and the one in `slot_cd` head 1 (the higher port first is a guess; iris-ci `screenshot head=1`,
a second window, the GUI's side-by-side view). With two boards the monitor takes
a slot first, `vpro slot_cd status`, and a bare `vpro` means the first.

A second IMPACT goes the same way: an `impact` entry at `slot_b`, `slot_c` or
`slot_d` adds a board to the default one, or to the one another entry names, and
is head 1. SGI's guides allow only a Solid IMPACT as the secondary, in slot B,
or in slot C when B holds a flex-cabled option board, and never in slot D, which
an SSI or MXI primary covers (007-3531-002, 007-3613-001); iris does not enforce
this, so any IMPACT may go in any slot. The monitor addresses the boards by
slot, `mgras slot_b status`, a bare `mgras` meaning the first.

```toml
[[devices]]
type  = "impact"
model = "solid"
at    = "slot_b"
```

`v6`, `v8`, `v10` and `v12` are the four Octane VPro boards on the same
port: a port of the VPro (Odyssey) model in jamesbraid/qemu-sgi-origami
(`iris-odyssey/src`), with the X server and OpenGL drawn by the model's
scalar rasteriser on the board's own thread. Each answers its board's
widget revision, memory size and banks and the identity record on its
NIC (`ODY32`, `ODY128`, `ODY32VERSIONB`, `ODY128VERSIONB`). The PROM draws
its startup screen on any of them, but IRIX needs an install with the
VPro kernel driver and X server module: a disk installed with an IMPACT
board finds no screen on a VPro. SGI's upgrade kit (007-4210-003) asks
for PROM 4.0 and IRIX 6.5.10 for the V6 and V8, and PROM 4.5, IRIX 6.5.10
and Crossbow 1.4 for the V10 and V12. The V10 and V12 shipped only in the
Octane2, so choosing one makes the machine an Octane2: it presents the
Octane2's Crossbow (revision code 5, 1.4 in hinv) and Bridge (revision 4).
iris warns at start-up when the PROM image is older than the board needs;
the built-in 4.17 is new enough for all four.

### Display modes past 1920 x 1200

A VPro presents any display mode up to 2560 x 2048, and the window, VNC
and screenshots follow it. IRIX's own video formats for the board stop at
1920 x 1200, so a larger desktop, such as 2560 x 1440 for a 1440p monitor,
needs a format of your own, built in the guest with IRIX's video format
compiler (`vfc`, the Video Format Compiler product, subsystem
`vfc.sw.base`; check with `versions vfc`). The VPro's rules files, in
`/usr/gfx/ucode/vfc/rules`, come with the VPro graphics software.

`data/vfs/` holds ready sources, each at the fastest refresh the board's
202.6 MHz pixel clock allows:

| Format | Refresh | Pixel clock |
|---|---|---|
| `2560x1440_50rb` | 49.95 Hz | 200.25 MHz |
| `2560x1600_45rb` | 45 Hz | 200 MHz |
| `2560x2048_35rb` | 34.96 Hz | 198 MHz |
| `1920x1200_60rb` | 59.95 Hz | 154 MHz |

`tools/vfs-cvt.py WIDTH HEIGHT` writes a source for any other size, with
VESA CVT reduced-blanking timing (`--hz` asks for a refresh, `-o` names
the file). The `rb` formats suit flat panels; IRIX's own formats are CRT
timings.

To install one, put the source where the guest can read it (the `[nfs]`
share is easiest) and, as root in the guest:

```sh
vfc -c chip=/usr/gfx/ucode/vfc/rules/VPro_Chip.def,board=/usr/gfx/ucode/vfc/rules/VPro_Board.def \
    -o 2560x1440_50rb.vfo 2560x1440_50rb.vfs
cp 2560x1440_50rb.vfo /usr/gfx/ucode/ODSY/vof/
/usr/gfx/setmon -x 2560x1440_50rb
/usr/gfx/stopgfx; /usr/gfx/startgfx
```

`setmon -x` makes the format the X server's default; a format larger than
the one running cannot be loaded on the fly, so X has to restart.
`gfxinfo` then shows the new video output, and `setmon -x 1280x1024_60`
goes back. The same `.vfo` works on any VPro: Octane, Fuel and Tezro.

2560 x 1440 and 2560 x 1600 desktops run. With 2560 x 2048 the X server
keeps the format it had: `setmon` records it, but X comes back at the old
size and logs nothing.

## Networking

The IOC3 Ethernet (an ICS1890 PHY at MII address 1) is on iris's NAT
gateway, with the usual settings: `nat_subnet`, `[nfs]`, `[[port_forward]]`,
`tftp_dir`, and the `mac` of the `net` device at `ethernet`. The gateway answers on host .1 of
`nat_subnet`, or, until the first packet routes, on whatever address in its
/24 the guest asks for: an IRIX disk configured as 192.0.2.2 with a default
route of 192.0.2.3 works with `nat_subnet = "192.0.2.0/24"` unchanged. When
the `mac` is unset the station address is 08:00:69:12:34:56; set your
own if more than one Octane shares a network. A `none` device at `ethernet`
unplugs the Ethernet; `backend = "pcap"` bridges it onto a host interface instead, with
no NAT services. `backend = "stream:tcp:IP:PORT"` or
`"stream:unix:PATH"` puts it on a private segment served by another program. Both
are described in [NETWORKING.md](../NETWORKING.md).

## Inspecting the machine

The monitor (`monitor_port`) has, besides the usual CPU and device commands:

- `ip30 memcfg | bridge | gfx | xbow | unmapped`: the memory banks as HEART
  places them, the Bridge's interrupt routing and device registers, the
  graphics widget's link and identification, the Crossbow accesses it
  refused, and physical accesses that failed (the first 64, with the PC).
- `heart status`: HEART's interrupt bits, mask, counter and bank descriptors;
  `heart unsupported`: HEART registers a guest touched that are not modelled.
- `scsi notes`: what the ISP1040 driver did that the model noted.

`log heart on` logs failed accesses and unsupported HEART registers as
they happen.

## Threads

Serial input is the one thing that polls. IOC3 runs one receive thread per
fitted serial port, which looks for host input every 2 ms, and an NVRAM
writer. It arms its deadlines (serial receive and transmit delays, the timer
interrupt, the NVRAM flush) as `hptimer` one-shots, so they fire without the
guest touching the chip. RAD audio is paced by `hptimer` too and
has no thread of its own. Each ISP1040 runs a request-ring thread, started
with the machine and joined when it stops. The Ethernet has a receive pump
and the network backend (`ioc3-eth-rx`, `ioc3-eth-net`). A power-off from the
guest (the DS1685 clock powering the machine down) reaches the machine
through its event channel. `HACKING.md` lists the thread names.

## What is approximated or not modelled

- Two processors at most, with the limits in
  [octane-ip30-multiprocessor.md](octane-ip30-multiprocessor.md).
- HEART: the answer to the PROM's bank-size probe is an approximation; ECC
  error injection is not modelled (a mode write that asks for it is
  recorded); the 16 KiB at physical 0 are the first 16 KiB of SDRAM,
  which the processor reaches only there (an uncached access to
  0x2000_0000..+16 KiB is a bus error, as the stock IDE memory diagnostics
  expect; cached accesses are the next item). Whether bus masters reach
  that range is not known; the DMA view does.
- HEART's timer: the compare register is stored but not compared, so ISR
  bit 50 is never raised. IRIX takes its clock from the processor's own
  Count and Compare.
- HEART's error interrupts, ISR bits 51 to 63 (widget errors, the Crossbow,
  processor bus errors and HEART's own), are never raised, and the bus and
  memory error address registers read zero. Which event sets which bit of
  HEART's cause register (0x10040), and what the error registers capture, is
  not documented, so nothing here raises them. A DMA write that
  reaches no memory is the case that would: the Bridge posts it and records
  nothing, and HEART does not record it either; `ip30 bridge` counts it.
- PCI Interrupt Disable (command register bit 10, from PCI 2.3) is not
  modelled. The onboard functions (the ISP1040Bs, the IOC3, RAD1) predate it.
  The NVMe card is a later function that has it: iris stores the bit and
  keeps driving the pin, so a guest that masks INTx this way still sees the
  interrupt. The Bridge itself has no such bit; its interrupt enable
  register masks its pins.
- A cached access to 0x2000_0000..+16 KiB reaches the bytes. On an Octane2
  (HEART rev F) cached and uncached reads there both take a data bus
  error; here only uncached accesses do, because the processor's cache
  reads memory straight from the ppmem window, which maps the whole 32 MiB
  unit at 0x2000_0000. Leaving the 16 KiB out of the window would put every
  cached access in the first 64 MiB of SDRAM on the slower bus path (the
  window's fast-path flag covers 64 MiB at a time). No supported guest
  touches the range.
- The PROM's cached stores to its own data in the flash are kept in a
  per-line copy, as a write-back cache would hold them; they are never
  written back.
- Crossbow link training is not modelled: a fitted link that is reset comes
  back alive at once.
- The Bridge's processor access to its long translated window and peer DMA
  between widgets other than HEART are not modelled.
- ISP1040: the firmware never runs; some mailbox commands are accepted
  without effect and noted.
- RAD audio's analog input records the host device chosen with the `audio`
  entry's `input` (macOS only); the digital inputs and outputs do not work.
- Board identity records carry made-up barcodes and serial numbers.
- Snapshots (the monitor's `save` and `load`, iris-ci's `save`, `restore` and
  `rollback`) cover the Octane with one or two processors, including IMPACT
  or VPro V6/V8/V10/V12 graphics. A snapshot loads only with the processor
  count it was taken with. virtio-serial is refused with the reason.
  Restoring also rewrites the configured flash and NVRAM files, and the
  guest's clocks resume from the time they showed at the save.

## Chips

- [The IOC3 and its children](dev/ioc3.md)
- [IOC3 Ethernet](dev/ioc3-ethernet.md)
- [IOC3 PS/2 keyboard and mouse](dev/ioc3-ps2.md)
- [QLogic ISP1040 SCSI controllers](dev/isp1040.md)

## Sources

The device models are ported from the author's QEMU models in
[Origami](https://github.com/jamesbraid/origami) (the
[sgi-origami branch](https://github.com/jamesbraid/qemu-sgi-origami)). The boot flash (`src/dev/sflash.rs`)
derives from MAME's
[intelfsh](https://github.com/mamedev/mame/blob/master/src/devices/machine/intelfsh.cpp).
The physical map is in [octane-ip30-address-map.md](octane-ip30-address-map.md);
the Bridge, Xbridge and Crossbow specifications are in [datasheets/octane](datasheets/octane/).
