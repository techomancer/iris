# SGI Tezro (IP53 board, IP35 software platform)

The Tezro is the IP53 board running the IP35 software platform, the same
Bedrock node as the [Fuel](fuel-ip34.md) with a different interface board.
The emulated configuration has R16000 processors (700, 800, 900 or 1000 MHz) with
secondary caches of 4, 4, 8 or 16 MiB, a Bedrock node with 4 GiB of RAM by default, and an IO9
board behind a PIC PCI host bridge: an IOC4 with four serial ports, a
DS1744-compatible clock and a PS/2 keyboard and mouse, an ISP12160 with two
SCSI channels, and a BCM5701 gigabit Ethernet controller. The machine runs on an optional VPro V12 display, or headless on its L1
or IOC4 serial console.

## Configuration

Copy [`tezro.toml.example`](../tezro.toml.example) to `tezro.toml`, provide
the disk named there, then run `iris --config tezro.toml` from the repository
root. The IP35 PROM 6.210 is built in; `prom` overrides it as on the
[Fuel](fuel-ip34.md). The sample selects `machine.profile = "tezro_ip53"` and
`machine.cpu = "r16000_700"`, the 700 MHz R16000 (revision 2.1, the part
table's `R16000_700_EARLY`), which is
also what the machine runs with no `cpu` line or with the family name
`cpu = "r16000"`. The model takes four chips: `r16000_700`, `r16000_800`
(revision 2.2), `r16000_900` (revision 3.0, 8 MiB secondary cache) and
`r16000_1000` (revision 3.0, 16 MiB). Each revision is the one inventories
print. The 1 GHz part's PRId 0x0f50 is established (a PROM banner prints
`f50` beside hinv's 3.0 on one machine); 0x0f41, 0x0f42 and the 900 MHz
part's 0x0f50 are inferred: the register's major is the printed one plus 2
for an R16000, the rule the Linux and OpenBSD CPU probes and PROM 6.210's
printers apply, and no raw read of a 2.x part is on record. No IP53 board at
900 MHz is captured (the 900 MHz parts on record are on Fuel boards), so the
900 MHz chip rests on the PROM's speed table alone. A chip the Tezro lacks
gets one error that names the machine and these four. The processor counts
follow the boards captured with each chip. The 700 MHz chip is fitted as
one, two or four. The 800 MHz chip is fitted as four only: every captured
board with it is an `IP53_4CPU`, and the two-processor 800 MHz board
(030-2029-001) carries revision 3.0 processors, another PRId. The 900 MHz
chip is fitted as four only, a model choice, since no board at that clock
is captured. The 1 GHz chip is fitted as two or four, as the captured
`IP59_4CPU` and `IP59_2CPU` boards are. Every chip boots the PROM and IRIX
to login with four processors. The 1 GHz chip's mode word is derived, not
read from hardware, so its clean boot shows the model is self-consistent, not
that hardware uses that word. An 800 MHz part with an 8 MB cache (PROM row 0x549caf85) is on
Onyx 350 inventories but on no Tezro capture found, and is not modelled. The
Tezro tower guide gives every processor 4 MB of cache; the captures, not the
manual, back the 8 and 16 MB caches. The processor clock in the flash record and the count rate (half
the clock) follow the chip; `[clock] fixed_mhz` still sets the count rate and
does not select a chip. The secondary cache clock and the cache tap (0xc, 0xa,
0xb and 0x15 from the 700 MHz chip up) are not modelled; the tap appears only
as part of the flash record's mode word. The board's table of chips, with how
well each value is established, is in `src/ip53_machine.rs`; the parts
themselves, with the PRId rule, are in `iris-cpu/src/parts.rs`.

The L1 names the node board for the chip and the processor count, as
inventories print it:

| Chip | Processors | Board | Grade |
|---|---|---|---|
| 700 MHz | 4 | `IP53_4CPU` 030-1868-001 -C | established (Tezro and Origin 350 inventories) |
| 700 MHz | 2 | `IP53_2CPU` 030-1869-001 -C | inferred (inventories outside the captures kept here) |
| 700 MHz | 1 | `IP53_1CPU`, no part or revision | inferred for the name (the PROM's table); no board captured |
| 800 MHz | 4 | `IP53_4CPU` 030-1956-002 -C | established for the part (both 800 MHz Tezro captures; they print -B and -C) |
| 900 MHz | 4 | `IP53_4CPU`, no part or revision | approximated: no 900 MHz IP53 or IP59 board captured |
| 1 GHz | 4 | `IP59_4CPU` 030-1989-003 -C | inferred: the part is captured with this chip on Onyx 350s, no 1 GHz Tezro capture names its board; revisions -A to -D are seen |
| 1 GHz | 2 | `IP59_2CPU` 030-2059-002 -A | inferred (one rack Tezro record) |

The PROM's socket masks for the IP59 names equal the IP53 ones, and nothing
in the PROM or the L1 reads the part or revision, so the names change what
inventories print and not how the machine boots.

`[machine] cpus` is the number of processors fitted: 1, 2 or 4, with 4 the
default, as in the Tezros whose inventories have been seen. The count selects
the interface board. The one-processor board has one PIC at XIO widget 15
carrying the IO9. The two- and four-processor board adds a second PIC at
widget 11, with nothing on its buses. It sits on link 11 of the IO9 PIC's
PXBOW, beside the hub's link 10 and the IO9's link 15, so the PROM and IRIX
find it through that crossbar's link status. Whether it has a crossbar of
its own in front of it is not known. Either board takes a V12 at widget 12
with a `vpro` entry whose `model` is `v12`; the larger one takes a second at widget 13.

The IO9's PCI bus, head 0 of the PIC at widget 15, holds the IOC4 at device
1, a TI PCI2050 PCI-to-PCI bridge (`104c:ac28`, revision 1) at device 2, the
ISP12160 at device 3 and the BCM5701 at device 4. Every Tezro capture that
prints widget 15 shows the TI bridge there, and no Origin 350 or Onyx 350 IO9
capture does; why is not known. Its secondary bus is empty unless
An `ice1724` device at `xio15/pci0/2/pci0/2` adds the audio controller, and only its type 1 header
is modelled, with the PCI2050's wide windows: 32-bit I/O addressing and
stored upper 32 bits of the prefetchable base and limit (the window itself is
32-bit; one above 4 GiB is stored and never forwarded). IRIX lists it as an
unknown adapter, as on a real Tezro.

The audio controller is an IC Ensemble ICE1724 (`1412:1724`, revision 1), the
chip of the DMediaPro DM8 option card (`src/dev/ice1724.rs`). Tezro hardware
listings print it at device 2 beside the bridge; that it is device 2 of the
bridge's secondary bus is inferred by exclusion, and what the Tezro's board
carries for converters, subsystem IDs and configuration EEPROM is unknown, so the
model takes the DM8's (subsystem 3630, so a driver takes the AK4381 front,
AK4355 surround and AK5380 input recipe), the one design with a documented
recipe. That is a stated model choice, not Tezro evidence. Its two I/O
BARs need the bridge's I/O window, which firmware opens. The controller's
interrupt is masked at reset; its INTA is rotated by the bridge to INTC of the
bridge's slot, which the PIC wires to input 1 (a model choice; the board's
wiring is unknown). It plays to the host stream as the `audio` entry at `CARD/audio` sets, or silently
with `no_audio`; its `channels` (2, 4, 6 or 8, default 2) is the number of
host speakers it folds its channels down to.

Memory comes from `banks`: one 512 or 1024 MiB bank per locational bank, from
bank 0 with no gaps, up to eight. The IP53 board takes 512 MB and 1 GB DIMMs
only (Origin 350 guide 007-4566-001, Table 3-3: established for the board;
inferred for the Tezro, whose guide names no size), and each DIMM pair
provides two banks of the DIMM's size. Bedrock's memory controller holds one
size code for each pair of banks (0 and 1, 2 and 3, and so on), so a
population whose pair differs in size is refused. The model still accepts
an odd last bank, which the controller can enable but the board, fitted in
DIMM pairs, cannot hold. Left unset, the machine fits
the 4 GiB layout of 1024, 1024 and four 512 MiB banks, which follows QEMU and
matches a captured Tezro. One processor needs at least 512 MiB, two or four at least
1 GiB.

`[machine]` also selects the flash backing file, the console and the L1 port
and log. The console options are `l1` (the default), `serial1` and `serial2`,
the IOC4's ports 0 and 1, the two DB9s the case labels 1 and 2. Their host ends are `serial`
devices (TCP 8880 and 8881 by default). The setting only picks the host
connection: the PROM writes to the L1 until `console ioc4` is run in its
Command Monitor and the machine is reset, after which the menu appears on UART
A (`serial1`) only.
The PROM keeps that choice in the flash, so set `flash` or it is lost on the
next start. `nvram` names the 32 KiB DS1744 store; its clock
reference is kept beside it with a `.clock` suffix.

## Digital video

A `divo` entry fits SGI's Digital Video Option: serial digital video in and out,
720 by 486 or 576. It goes in the interface board's optional XIO slot, where a second V12 otherwise goes. SGI did not sell the board for the Tezro; IRIX's driver for the IP35 machines runs it all the same.

```toml
[[devices]]
type = "divo"
at = "xio13"
flash = "divo.flash.bin"   # keeps what IRIX writes into the board

[[devices]]
type = "camera"
at = "xio13/video"
backend = "webcam:0"       # or test_pattern, syphon:App/Server, black
```

IRIX needs the board's software, which is not part of a standard install: see
[the Octane's guide](octane-ip30.md#divo-the-digital-video-board) for the
package, the set-up script and the test programs. They are the same here.

## Firmware inputs

The PROM is the IP35 PROM 6.210 payload: the copy built into iris, or a file
`prom` names, given raw or in a supported version-six, single-segment
container, as for the Fuel. A fresh flash is
formatted with the payload in the first 8 MiB position and its configuration
block replaced by the chip's: the PROM's own 0x50-byte layout with the chip's
mode word and clock, machine type 0 (the class PROM 6.210 derives from the
modelled board word 0x2001; approximated), an edit counter of one, and the
compensation byte the PROM's editor would choose, so the block sums to what the
block it replaced did and the whole image still sums to zero. The volume label
goes in the second position. A flash store that already exists keeps the
configuration block it holds, so a block the PROM rewrote survives the next
start. The processor resets with the matching Config, `0x6c9bad85` for the 700
MHz chip. Its bits 28:25 read 0x6: the primary data cache size code in 28:26,
hardwired on the R10000 family, and a reserved zero at 25. The cache tap is
not a Config field, so the PROM's report of the live Config, which prints no
tap, shows no gap against the flash record's `0xc`. The model resets bit 25
to zero on an R14000 or R16000 too; no software reads it.

The PROM brings up only the processor positions the node board's product
name allows (IP53_1CPU position A, IP53_2CPU A and C, IP53_4CPU all four),
and all four when the name matches none of its rows. The L1 names the board
for the processor count, so the PROM tries no empty position and a fresh
flash boots straight through. With a name that matches no row, such as the
Fuel's placeholder, a one- or two-processor board power-cycles the module
three times for each empty position it tries before it writes a
`Disable<slot>` record and carries on.

The mode word is a different field from the processor's Config: its low 25
bits are the Config reset bits, and the bits above carry, among others, the
cache tap. The mode words of the 700, 800 and 900 MHz chips (`0x589bad85`,
`0x549baf85`, `0x569cb185`) are rows of the stock PROM's CPU speed table. The
table stops at 900 MHz, so the 1 GHz word `0x4aedb385` is derived from the
processor's clock rule and the bit pattern of the 700 to 900 MHz rows, with
the cache clock and tap its inventories print. A read from a 1 GHz board is
the only thing that would confirm it. A flash store keeps the block it was
formatted with, and the PROM checks its mode word against the processor's, so
give a different chip a fresh `[machine] flash` file.

## Limits

Every fitted processor runs, each on its own host thread. The IP35 PROM
assumes its processors left reset together and run at hardware speed. Its
reset barrier on LB scratch 1 depends on that: every processor clears the
word before the boot master stores its release there. In hardware the
word is a plain node-wide register: nothing orders or drops a store. The
model's rule, which keeps a late clear from landing on the release
(`src/dev/bedrock/lb.rs`), has no hardware counterpart. It stands in for a
margin the hardware has: between a processor's clear and the master's release
the PROM runs at least 124 instructions, each an uncached fetch from the boot
flash, so a clear is late only if a processor lags the master by more than
that. Real boots pass, so the skew on hardware stays under it, but its size is
not known. The host threads can drift further apart than that, which is why
the model needs the rule. Two later handshakes need more. In the first, each
processor of an interface with both slots fitted posts a status value in
its own PI real-time compare register and reads its partner's, at most
200,000 times, before it declares the partner dead (`peer_pled failed: Other
CPU on this node died.`). In the second, the lowest processor of each
interface publishes its interface's processors in II scratch 0, waits a
fixed 2,000 units of the PI's real-time counter and then looks for the other
interface's; if they are not there yet it carries on without them. The host threads drift apart by more than either
wait allows, so the first of a pair to post is held at its batch boundary
until its partner posts, and a publisher that has published while the other
interface has not is held until that interface publishes; each hold also
ends once the processors it waits for have retired 2,000,000,000 cycles
(`src/ip35/presence.rs`). The holds change when a processor runs, never a
value it reads, and have no hardware counterpart. The PROM's counter waits
are in units of the PI real-time counter, which ticks every 800 ns (1.25 MHz)
with the clock divider the PROM programs from the flash record's shipped
values, so the 2,000-unit wait is 1.6 ms. The 200,000-read bound on the partner
marker counts loop passes, and how long a pass takes depends on the cost of an
uncached fetch and of an uncached register read, which is not documented. The
holds end on a retired-cycle count that is not derived from either. An NMI, and a write that clears a running processor's
enable bit, are logged by the Bedrock PI and not carried out: the CPU has no
NMI entry.

The R16000 model leaves out three R16000-specific choices that QEMU's model
makes: the CP0 diagnostic register's mask and reset value, a trap on a
subnormal operand while FCSR.FS is clear, and the limit on CVT.L results.
Those cases follow the behaviour the rest of the R10000 family has in Iris.
No R16000 FIR was found in the retained evidence for any chip; the model
reports `0x0900`, the one R14000 value on record, as a model choice.

Bedrock board word `0x2001` has class 2: a real IP53 or IP59 board's class
is not 4, 8 or 0xc, because Tezro and Origin 350 PROM banners lack the lines
the PROM prints for those classes (established), and OpenBSD names class 2
for this board family (inferred; no raw read). Its low nibble is a software
choice that only the PROM's last-resort table fallback reads. The L1 brick
type `0x39` (what the L1 firmware gives a tower interface board; inferred
that a real Tezro answers it) with revision 1.48.1 and the router `brick`
reply, the PIC's revision 3 profile and REQ64# on the BCM5701's slot are
software choices of the QEMU Tezro profiles. The PCI devices and their
revisions (IOC4 0x53, TI bridge 1, ISP12160 6, BCM5701 0x15) are as Tezro
consoles print them. Device d's INTA and INTC reaching PIC input d - 1 is
what IRIX's pin rule assigns, and INTA is what an Origin 350 reports under
OpenBSD; the board wiring, and INTB and INTD, are unknown. No EEPROM image is given for
the IO9 board, the node board or the BCM5701, because no published source
gives their contents. The BCM5701 still answers vital product data reads
through its capability list, all ones without an EEPROM, so IRIX's driver
does not wait out its poll at every attach. The L1 gives the node board's
record the flash block's CPU configuration, which the PROM checks the flash
against, and the board identity in the table above; no real board's record
has been read. The brick serial is `EMUN00`, a stand-in: a real tower
answers with its interface board's six-character serial, three letters and
three digits, but the PROM converts the reply into the node's identity, so
its shape is left to the machine-identity settings and a measurement. The
L1 serves no records for the tower's other boards (interface, IO9,
graphics, DIMMs): which component number each takes is not known, and the
bytes cannot be authored from the captures.
PIC DMA to any widget other than Bedrock IO is refused. Where two PCI
functions decode the same range, as a probing PROM leaves them, the lower
device answers; what silicon does there is not defined. A configuration read
of an empty PCI slot fails as a master timeout; the error enable gating and
the treatment of device 0 there are inferred.

The BCM5701 holds a received frame's completion until 200 us have passed and
until every processor that rang the send doorbell before the frame arrived has
run 20,000 cycles past it, so a reply never lands before the send that
provoked it has finished. The 20,000 cycles are 20 to 29 us at the chips' core
clocks. That is inside the range the wire time, the DMA and the chip's receive
coalescing allow, and below the 350 us the Linux driver allows a loopback
frame, but it is a modelling choice: the chip's doorbell-to-completion latency
is not published, and one constant cannot follow frame size, link rate or the
coalescing state.

A guest `ping` at normal priority loses a few replies in a few hundred, with
the interpreter and with jitv2. The cause is IRIX's scheduling, not the
BCM5701 model. The guest's ICMP input counts every reply, the loss is the same
to the guest's own address, where no NIC is involved, and it is as large on a
Fuel with its IOC3 Ethernet. It goes away when `ping` runs at non-degrading
priority 30 (`npri -h 30`), which points at IRIX dropping a reply when `ping`
is switched out in the middle of `sendto`. The model does not drop replies.

The L1 answers the system serial request with `LEMU`, iris's kind digit 2,
`[machine] emu_id` as four digits and `0` (`LEMU200420` for emu_id 42,
`LEMU200000` by default), and IRIX folds the low nibble of each of its first
ten characters into the host id `sysinfo -s` and `lmhostid` print
(`d5200420`). At start-up iris prints that id and the serial. A nonzero
emu_id also gives the station address `08:00:69:e2:` and the emu_id, unless
The `mac` of the `net` device at `ethernet` names one; the address is never the id. The board serial in
the node board's L1 record stays `EMUN00`, so the PROM keeps its NVRAM when
the emu_id changes. The serial is a synthetic value, not a factory identity;
a real unit's is a letter and seven digits, and whether real L1 or L2
firmware takes other text is untested.

The IRIX 6.5.30 disks tested so far were installed on an Origin 300, not a
Tezro. On them the IOC4 serial ports appear as `tty3` and `tty4`, as on
real single-node IP59 inventories.

Boot from any IRIX 6.5.x disk installed on an IP35 machine (an Origin 300
class install): attach it as an `hdd` at `scsi0/t1`. A second data disk goes on another
target with `overlay = true` when its filesystem needs recovery.

A disk installed for another machine family, for example an Octane install,
does not boot a Tezro: the PROM loads that disk's `/unix` and stops with
`Cannot load dksc(0,1,0)unix`.

With that `vpro` entry the PROM autoboots (a fresh NVRAM has
`AutoLoad=Yes` and `OSLoadFilename=unix`). Without graphics it stops at the
PROM menu.

`stopgfx` turns the `windowsystem` setting off, so a later reboot has no X
until `chkconfig windowsystem on`.

A `vpro` entry with `model = "v12"` puts a VPro V12 at widget 12 behind the PXBOW,
on either board, using the VPro model the Octane and the Fuel use. On the
two- and four-processor board this is QEMU's graphics slot. On the
one-processor board the tower guide gives one XIO connector for a VPro board
but names neither its widget nor its route, so widget 12 there is inferred.
Each PI keeps its graphics flow-control registers as written, as on the Fuel;
nothing counts a processor's stores into the graphics page or returns credits
for them. IRIX 6.5.30 with the VPro driver reaches the X desktop on the V12
that way.
Desktops larger than IRIX's own formats (up to 2560 x 2048) need a format
built in the guest: see "Display modes past 1920 x 1200" in `octane-ip30.md`.
Without the V12 the machine has no graphics.

The interface board of the two- and four-processor Tezro has a second XIO slot, for an optional
board such as the DM3 (tower guide 007-4564-001, p. 38). A second `vpro` entry at `xio13` puts a
V12 there: widget 13 is where the DM3 reports in two captured inventories, and the V12 on that
slot is inferred. It has its own crossbar link, interrupts and window, so a GUI shows two heads,
`screenshot head=1` captures the second, and the monitor takes `vpro xio13 status` for it. A
one-processor Tezro has one XIO slot and refuses it, and the Tezro has no XIO port at 8, 9 or 14.
Which board IRIX calls board 0 is not known; iris puts the one at widget 12 first.

A guest `reboot` restarts the whole node. Bedrock's network-port reset ends in
a machine hard reset, which powers the V12 on again with everything else, so
the board starts from its reset state each time, and X and GL clients come
back as from a cold start. Real hardware has not been read, so whether a
network-port reset reaches the V12 there is not known, nor is what the
driver's write of 0x200 to the board's `+0x100c` does; iris accepts and logs
that write and nothing depends on it.

Snapshots (monitor `save` and `load`, iris-ci `save`, `restore` and
`rollback`) cover the whole machine, the V12 and any PCI cards with saved
state included, and load only with the processor count they were taken with;
see [snapshots](../STORAGE.md#snapshots-and-rollback). Loading one rewrites
the `flash` and NVRAM files.

## What persists, and what the guest sees of the IO9

The PROM's environment (`nvram` in IRIX, `printenv` in the PROM monitor) lives
in the `nvram` file, the DS1744 window in the IOC4's BAR, not in the flash. A
byte the processor stores there is written to the file at once, so values set
with `nvram` in IRIX (`srvaddr`, `gateaddr`) change `nvram.bin`, leave
`flash.bin` alone, and survive `halt -p` (which ends the iris process) and a
new start over the same files. `netaddr` only looks like a lost write: during
the next boot the guest sets it to the address of `tg0`, over the value set by
hand. `reboot` returns to the PROM with all four processors found and the
diagnostics passing.

The case's two serial DB9s, labelled 1 and 2, are IOC4 ports 0 and 1: `serial1`
and `serial2`. IRIX lists them as `ttyd3` and `ttyd4` on the observed install, but IRIX
numbers ports per install, so iris does not use its names. IRIX shows no device
for ports 2 and 3, and iris gives them no host end.

The IOC4's ATA channel is not modelled beyond the readback word the PROM
probes. IRIX's `hinv` lists "Integral SCSI controller 2: Version IDE
(ATA/ATAPI) IOC4" with no drive behind it, and a CD or DVD reaches the guest
only as a `cdrom = true` SCSI device. The model fits no USB controller on the
IO9.

## Shared directory and virtio-serial

The IO9 PIC's second PCI bus is empty on the board, and iris puts the virtio
devices there, as it uses the Octane's free Bridge devices: a `virtio_serial` device
takes device 1 of that bus (`xio15/pci1/1`) and a `virtio_9p` device device 2, each with
INTA on PIC input `device - 1`, unless `at` names another. Both need a guest driver; see
[virtio-serial.md](dev/virtio-serial.md) and [virtio-9p.md](dev/virtio-9p.md).

## Where a boot's time goes

A four-processor boot on jitv2 takes minutes from process start to the login
prompt, in three stretches:

- From start to the kernel, mostly the PROM: the 4 GiB memory test and a walk
  of the SCSI buses, in which the PROM waits out a 250 ms selection timeout
  for each absent target. The guest sets that timeout itself, as on hardware.
- From the kernel to the start of the rc scripts, of which a good part is the
  kernel's own SCSI scan of absent targets, again the timeout the guest set.
- From rc to login, the longest. This phase is guest work and waits on
  jitv2's compile threads, which run flat out for the whole phase. With
  `[jitv2] threads` unset there is one compile thread per processor, up to
  four, capped by the host's usable CPUs; set it lower to spend less host
  CPU on compiling at the cost of a slower login.

The Tezro is no slower than the Fuel per guest instruction; its PROM takes a
few seconds longer because it tests 4 GiB. In a build without `idle-pause`
every processor thread uses a whole host core after login, idle or not, so a
four-processor Tezro keeps four or more host cores busy at an idle shell. With
`idle-pause` the idle processors park and poll their run queues in short
slices (`idle status` in the monitor shows the counts), under the interpreter
and jitv2 alike. The V12's display thread composes a frame only when the board
memory or a display register it reads has changed.

## Source basis

The board composition follows the project's BSD-licensed QEMU SGI models in
`hw/mips/sgi/sn-machine.c` and `hw/mips/sgi/sn1-node.c` and their Tezro
profile layers. That source is an implementation reference, not proof of
hardware behavior.
