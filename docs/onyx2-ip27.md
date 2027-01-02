# SGI Onyx2 deskside (IP27 node boards)

The Onyx2 deskside is one or two IP27 node boards on the 4P1G5 midplane. Both
Hubs are hosts of the one Crossbow, which carries the BaseIO-G at widget 15 and
the graphics slot at widget 8. Two nodes are joined by the direct cable. The
machine runs on the IOC3's first serial port. With no graphics entry
the graphics slot holds a test widget that answers its
identification word and nothing else; a `kona` entry with `model = "ir2"`, `"ir2e"` or `"ir3"` puts an
InfiniteReality2, 2E or 3 pipe there (the 3 is inferred), with `raster_managers` one or two (`iris-kona/src`), whose
window is the machine's display. Its `flash` names a file that keeps the
pipe's flash EEPROM between runs.

## Configuration

Copy [`onyx2.toml.example`](../onyx2.toml.example) to `onyx2.toml`, provide the
disk named there, and run `iris --config onyx2.toml`. The node PROM and the
BaseIO PROM are built in, and `prom` overrides the first as on the
[Origin 200](origin200-ip29.md). The sample
selects `machine.profile = "onyx2_ip27"`; `[machine]` also holds its own keys (`nodes`, `flash`,
`controller_store`, `io_prom`); the `[onyx2]` table of older configs is still read. The BaseIO's boot flash
holds the I/O PROM built into iris (6.156, the image the IRIX 6.5.30 media ship
beside the node PROM), or the image `io_prom` names. The graphics console needs
that PROM, since the node PROM's own internal copy has none; the
[Origin 2000 guide](origin2000-ip27.md#the-baseio-prom) explains the two. A file that still names `[origin2000]`
for an Onyx2 is refused, with the table to rename it to. Node slot 1 drives raw slot
identity 3 into its Hub and takes widget 10; slot 2 drives 2 and takes widget 9.
With one node, the board is in slot 1.

A disk installed on an Onyx2 boots; the machine cannot install without a pipe.

## The graphics console

The PROM draws its menu on the pipe when its `console` variable is `g` and a
keyboard answers. The PROM itself sets `console=d` when it finds the NVRAM
empty, and would show a new machine's menu on the first serial port and leave
the screen black. So a new NVRAM file of a machine with a pipe and a keyboard
starts with `console=g`, as a machine came from the factory: iris keeps `g`
where the PROM writes its `d`, and restarts the machine once, two seconds
after the PROM has written the rest of its defaults. The first start therefore
runs the PROM twice before it ends at the menu on the pipe.
An NVRAM file that already holds anything is left as it is.

To move the console by hand, choose 5 (Enter Command Monitor) at the menu and
type `setenv console g` or `setenv console d`, then `init`. With `headless`, or
`none` at `keyboard`, the keyboard is unplugged: a new NVRAM file starts on the
serial port (as it does under `--ci` without `--ci-display`), and with `console=g` the PROM prints `Cannot connect to keyboard`
and keeps its menu there.

## Digital video

A `divo` entry fits SGI's Digital Video Option: serial digital video in and out,
720 by 486 or 576. It goes in any of the deskside's four free XIO slots (`xio11` to `xio14`), as on the machine itself.

```toml
[[devices]]
type = "divo"
at = "xio12"
flash = "divo.flash.bin"   # keeps what IRIX writes into the board

[[devices]]
type = "camera"
at = "xio12/video"
backend = "webcam:0"       # or test_pattern, syphon:App/Server, black
```

IRIX needs the board's software, which is not part of a standard install: see
[the Octane's guide](octane-ip30.md#divo-the-digital-video-board) for the
package, the set-up script and the test programs. They are the same here.

## Limits

- One node boots the stock PROM to the System Maintenance Menu and an
  installed IRIX 6.5.30 to a serial login.
- Two nodes: the PROM finds both Hubs, numbers them, makes the second slot's
  board the global master, passes its diagnostics with both processors and
  256 MB, and IRIX boots to a root login with both processors.
- One or two processors on each node board (`[machine] cpus`): two boards of
  two boot IRIX 6.5.30 with four. The [Origin 2000 limits](origin2000-ip27.md#limits)
  on two processors per node board apply.
- Either Hub's processor reaches the BaseIO-G through the Crossbow. The Bridge
  delivers DMA and interrupts to the Hub at the widget the guest programs into
  it, and both Hubs are hosts, each behind its Crossbow port's link. With two
  nodes the PROM and IRIX program widget 9, the master's Hub; with one, widget
  10.
- The BaseIO-G carries the MediaIO daughtercard: a second IOC3 at PCI device 6
  and the RAD1 audio chip at device 7, with the daughtercard's own board
  record. The MediaIO's serial ports are `serial3` and `serial4` (the case prints `tty_3` and `tty_4`), with no listener unless a `serial` device names them, and the host's keys
  and pointer go to the board IOC3's controller only.
- The module controller, the cable and the node windows are the
  [Origin 2000 deskside's](origin2000-ip27.md), with its limits.
- The pipe's interrupt packets and DMA reach the Hub at the widget the guest
  programs into it (widget 9 with two nodes, 10 with one), behind that
  widget's Crossbow link.
- Snapshots cover an Onyx2 of one or two nodes without a pipe, as on the
  [Origin 2000](origin2000-ip27.md). With a pipe a save or load is refused: the pipe can save its own state, but it is not yet part of the
  machine's snapshot.
