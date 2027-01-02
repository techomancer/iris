# SGI Origin 2000 deskside (IP27 node boards)

The Origin 2000 deskside is one or two IP27 node boards on the module
midplane. Each node is a Hub with its memory, boot flash and one R10000 or
R12000, and the host of its own Crossbow. The first Crossbow carries the BaseIO
card (a Bridge with two ISP1040s and an IOC3). With two nodes the Hubs are
joined by a direct cable, the Null Router. The machine runs headless on the
IOC3's first serial port.

## Configuration

Copy [`origin2000.toml.example`](../origin2000.toml.example) to
`origin2000.toml`, provide the disk named there, and run
`iris --config origin2000.toml`. The node PROM and the BaseIO PROM are both
built in. The sample selects
`machine.profile = "origin2000_ip27"`.

- `[machine] nodes` is 1 or 2. The memory in `banks` is fitted to every
  node.
- `[machine] io_prom` names the I/O PROM image (`io6prom.img`, beside the
  node PROM on the IRIX 6.5.30 media) to load in the BaseIO's boot flash;
  without it the PROM built into iris is loaded.
- `machine.cpu` is `r10000` or `r12000`. `[machine] cpus` gives each node one or two.
- `[machine] flash` and `controller_store` keep the boot flash (the second
  node's at the same name with `.1` added) and the module controller's store
  between runs.
- `prom` overrides the built-in IP27 PROM, as for the
  [Origin 200](origin200-ip29.md).

Node slot 1 drives raw slot identity 7 into its Hub and slot 2 drives 6. The
first node's Crossbow has the BaseIO at widget 8 and the Hub at widget 9; the
second's has the Hub at widget 10. The module has one controller, reached
through an I2C adapter per node.

## The BaseIO PROM

The machine runs two PROMs. The node PROM runs first; at "Loading BASEIO prom" it reads
the BaseIO PROM out of the BaseIO card's boot flash and runs that. Without it, with the
flash empty or holding something the node PROM rejects, the node PROM prints why and
retries "using the IP27 PROM internal copy of BASEIO PROM": a reduced build of the same
version that has no graphics console.

The flash holds `io6prom.img` as published, and the node PROM unpacks it itself. That is
why the IO6 row of `data/proms/proms.toml` has `unwrap = false`: iris unwraps the other
PROMs when it packs them, and this one must stay packed. Two PROM-only boots with
`io_prom` naming each form (PROM 6.156):

| Flash holds | At "Loading BASEIO prom" | Then |
|---|---|---|
| the published container | `DONE` | `BASEIO PROM Monitor SGI Version 6.156 built 11:26:28 AM Nov 18, 2003`, then the System Maintenance Menu |
| the unwrapped 773,406-byte payload | `PROM magic incorrect: 0x7000000200000004` | `Retrying using the IP27 PROM internal copy of BASEIO PROM`, built 11:05:48 AM Nov 18, 2003 |

With `[machine] io_prom` unset iris loads the built-in BaseIO PROM, so the graphics
console works without setup. `io_prom` names an image to use instead.

## Limits

- One node boots the stock PROM to the System Maintenance Menu and IRIX
  6.5.30 to a serial login.
- Two nodes: the PROM finds both Hubs, numbers them, chooses the first as the
  global master, passes its diagnostics with both processors and 256 MB, and
  IRIX 6.5.30 boots to a root login with both processors.
- One or two processors on each node board (`[machine] cpus`), so two node
  boards give up to four; IRIX 6.5.22 and 6.5.30 boot with all four. The
  PROM's checks that the two slices of a node are alive assume they run at one
  rate, which host threads do not, so the Hub holds a slice at them until its
  partner has done its part, or has run 2 billion cycles without. A partner
  stalled by the host for longer than that still gets the PROM's own verdict.
  Under heavy host load the PROM can also give up waiting for the second node
  board and go on with one (3 of 30 boots at two processors, 1 per node board;
  the same kind of PROM timeout on host time); that is not specific to pairs.
- The BaseIO is the only board; the second Crossbow has no widgets but its
  node.
- Each node's one-wire line reaches the module's identity part, where the PROM
  and IRIX read the module's serial: `K` and nine digits from the station
  address (K001193046 for the default one; `sysinfo -s` prints 18427974). It is
  not a real unit's serial. The midplane's own board record is not fitted.
- A node that holds a nonzero number sends cached references to node zero's
  window beyond its cached alias to the Hub that holds zero, and its own RAM
  is then reached through its own number. Each processor's ppmem window shows
  both nodes' memory at the same addresses, whatever their bank sizes and
  numbers, so both nodes run at the same speed.
- Snapshots (monitor `save` and `load`, iris-ci `save`, `restore` and
  `rollback`) cover one or two nodes with one or two processors each. A save is refused while the PROM runs from processor cache,
  early in power-on. Loading a snapshot rewrites the `flash`,
  `controller_store` and NVRAM files with what it holds.
