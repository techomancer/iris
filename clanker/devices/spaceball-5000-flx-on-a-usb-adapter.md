# The Spaceball 5000 FLX under IRIX: real device on a USB adapter, and the emulated one

Status: rule, 2026-12-15. Observed with a 5000 FLX (firmware 8.20) on an FTDI
FT232 (FTBSHQL0) through `hostserial`, on ip30-ody and the Tezro, and with a
host-only script (no emulator).

## Line and handshake

- IRIX opens it at 9600 8N2 and sends `\r z m0 nH q00 p00 z vQ m3 bK`, each
  ended by CR, resending each until it reads the same bytes back. `m3` turns on
  `d` (axes) packets; without it only `k` (keys) come. "Buttons work, motion
  does not" in the confidence test = the handshake stopped before `m3`; a
  logout/login (X reopens the port) fixed it.
- The X server makes two attempts at start-up; the first stops after `m0`.
- After the first `z` the device sends a short non-printable burst (`00 80 ..`).
- The cable returns RTS on CTS and DTR on RI. DSR toggles with each packet.
  The emulated `spaceball` mirrors CTS = RTS and RI = DTR the same way.
- The device is powered from DTR and RTS. Any close/reopen of the port in the
  guest is a power cycle, and it beeps on power-up (with `bK`).

## FTDI modem-line lag

The FTDI reports a modem-input change 6 to 15 ms after the DTR/RTS change that
caused it (latency timer default 16 ms; changing it needs root). The guest
reads CTS right after raising RTS, so `hostserial` now waits up to 10 ms after
each DTR/RTS change for the inputs to settle (`settle_modem` in
`src/dev/serial_dev/host_tty.rs`). With it the Tezro's handshake completes;
whether it was what made the difference is not proven.

## Dropouts (OPEN: device resets, cause not settled)

Symptom: motion stops for seconds while the cap is moving, then the confidence
test or X closes and reopens the port (no data for a while), and the device
beeps. Worse on the Tezro over a long session than on the Octane.

What is ruled out: lost interrupts. With IOC4 line and PIC pin logging, every
packet's interrupt reached the CPU within 22 ms; the guest gets every byte the
device sends. During a stall the device itself is silent while CTS and RI
flicker.

Host-only test (`flxtest.py`-style: open 9600 8N2 CLOCAL, raise DTR/RTS, send
the IRIX sequence, log packets and line changes): one run had RI never rising,
no beep, no `d` data; after reseating the connectors (and so a full power-off)
548 clean `d` packets. Two readings fit and neither is settled:

1. A contact/power problem in the adapter or hub chain (the user saw an
   improvement with another USB hub and contact cleaner).
2. The device wedges and only a real power-off clears it; a candidate trigger
   is IRIX's probe storm at X start (about 15 DTR/RTS cycles of ~30 ms in
   2.5 s), each a brownout for a device fed by those lines.

Not yet run: a wiggle test, and a storm test (the probe pattern from the host
script, then the handshake).

### The device resets itself, with no IRIX involved (2026-12-15)

`tools/spaceball-check.py` (host only: power, the IRIX sequence once, then
`mQ` twice a second) on the same FLX and FTDI:

- The device **resets**: a `d` packet is cut short, often with a junk byte
  (`0xF0`, `0xF8`, `0xFC`: the TX line falling mid-byte), about 1 s of
  silence, then `mQ` answers `m0`. Re-sending the start-up brings it back
  every time. A reset device is back in `m0` and silent, and IRIX only sends
  `m3` when it opens the port: that is the guest-side "dropout".
- Before the user took the ball apart and reassembled it: 15 resets in
  125 s, during motion and also hands off (one bad stretch every ~3 s with no
  motion; another 37 s idle stretch had none). After reassembly, same port and
  adapter: 0 in 85 s, then 1 in 187 s.
- So the IRIX probe storm is not needed to trigger it. Reassembly helping
  points at a marginal internal connection or joint in the (new-old-stock,
  barely used) device, or a marginal supply from DTR/RTS; not settled.
  The user's history: fine on an O2; worked on an Octane until its
  motherboard was replaced. The board has three SMD tantalum capacitors, so
  dried electrolytics are unlikely.
- DSR on this cable is not tied to anything useful: stuck at 0 in some runs,
  toggling every second or so in others, unrelated to resets.
- Axes, from prompted moves with the wrist rest towards the user: slide right
  +Tx, lift +Ty, push away -Tz, tilt the top away -Rx, twist clockwise from
  above -Ry, roll the top right -Rz (right-handed, Y up, Z towards the user);
  buttons 1-12 are key bits 0-11.
- A reset can run the cut packet straight into the `m0` answer with no CR in
  between; parse the mode answer off the end of the line.

- The detachable wrist rest presses a hidden switch when fitted to one side
  (user, 2026-12-15); probably it tells the firmware which way round the
  device sits (left/right-handed). Untested: whether it changes the axis
  frame above, and whether a bouncing switch makes the firmware restart. The
  reassembly that cut the resets also re-fitted the wrist rest.

Next, if wanted: DTR voltage on each host's port with the device attached
(O2 vs FTDI vs Octane); the axis test with the wrist rest on each side; and
working the wrist-rest switch, then the internal connectors, under
`--watch`.

## The emulated `spaceball` in IRIX, with no hardware (2026-12-15, Tezro)

`tools/fake-spacenavd.py` plays scripted motion through `path =
"spacenavd:SOCKET"`; the whole chain (host state, Magellan packets, IOC4, the
X server's Magellan driver, the confidence test) runs with no 6DOF device.

- Start-up: X's first open stops after `m0` (as with the real FLX); the
  confidence test's probe is a storm of ~19 DTR/RTS power cycles; opening
  the `magellan` test does the full handshake (`vQ` gives "Firmware version
  8.20" on screen, then `m3`, `bK`).
- The test window only takes Spaceball events while it has input focus:
  click inside it first.
- **An event that leaves Tx unchanged does not show** in the confidence test:
  a pure y (or z, rx, ry, rz) push reads all zeros although the guest gets
  every packet. A real cap always jitters, so Tx always changes. Synthetic
  input must add jitter (`--noise 30`); this is IRIX-side, not a device bug.
- **The test's RX column shows the Rz value** (RX and RZ always equal, rx
  motion never shows). The device puts each axis in its own slot
  (`every_axis_has_its_own_slot`), so this too is IRIX-side.
- Scale: the real FLX reaches about ±400 to ±440 at its stops under IRIX's
  settings (`spaceball-check.py --live`), a SpaceNavigator ±400 to ±460 of
  its ±500 (`hid6dof-probe.py`). Full scale was 7200 (from vrpn), 15x too hot
  (Ty swung ±5000, rotations raced); it is now 500, about one to one.
- Line rate: a moving cap gives ~33 `d` packets/s, the 9600 8N2 limit. A
  3-minute continuous spin: no stall, no reopen, no reset.
- `log serdev on` with no file sends the 60 Hz `serdev.6dof` lines to stdout
  and can stall the monitor; log to a file or turn `6dof` off.

## The emulated `spaceball` from USB devices (2026-12-16, Tezro)

Tested on the Tezro with a SpaceNavigator and a SpacePilot read from hidraw,
and with the SpaceNavigator through spacenavd 1.3. All three work in the
Confidence Tests magellan window; gain 0.5 and 1.0 both feel right (1.0 is
the default; the user keeps it configurable).

- **IRIX drops a `d` packet whose Tx equals the previous one's.** Symptom:
  the cube froze while the cap was held hard at a stop. Packets were still
  flowing (~30/s, monitor counters + serdev log). The SpaceNavigator reported
  X exactly 0 under a hard push (844 readings, runs of 56). Fix: while off
  centre, a repeated Tx goes out ±1, alternating (`Magellan::dither`); rest
  stays exact.
- **Held motion repeats every 42 ms** (~24/s), like the real FLX; silent at
  rest. Before this a held cap sent nothing, so IRIX had no packet to act on.
- **spacenavd forwards only one device.** A client that never picks a device
  gets `get_devices()`, the head of a list new devices are prepended to, so
  the last device found; `set_client_device` is never called (1.3 and
  upstream HEAD). With the SpacePilot and SpaceNavigator both plugged in,
  only the SpaceNavigator reached the socket, though hidraw9 showed all 21
  SpacePilot buttons and 3400 axis reports. Use the hidraw path for others;
  spacenavd's EVIOCGRAB is on evdev only, so hidraw stays readable.
- **spacenavd never sends the return to centre.** The input core drops
  EV_REL events of value 0, and these devices report axes as REL, so the
  last motion event keeps a leftover like (4, 2, 0, 0, 3, -3); with our
  repeat the object crept. Fix: `spnav::SETTLE`, 100 ms with no motion
  event zeroes the axes (devices report every ~8 ms while deflected). An
  axis that returns to 0 while others still move keeps its stale value
  until release; that is spacenavd's behaviour for every client.
- **SpacePilot HID button order** (from 1): soft keys 1-6, T L R F (7-10),
  Esc Alt Shift Ctrl (11-14), Fit 15, Panel 16, then +, −, Dom, 3D, Config
  (17-21; the order within these five is inferred from xev and spacenavd's
  sample config, not checked on hidraw). xev numbers differ: X skips 4-7.
- SpaceNavigator button presses showed Tx=144 in the confidence test while
  the device sends no motion on a press (0 axis reports with a button
  down). OPEN, probably IRIX-side; compare with the real FLX's keys 1 and 2.

## Debugging tips

- `log serdev.tty file PATH` + `log serdev.tty on` traces both directions with
  modem lines. The devlog file is buffered in 1 MiB chunks: `log all file off`
  before reading it.
- Breakpoints in the Tezro's kernel need a non-`lightning` build.
- A Tezro `shutdown -i0` ends in "SIN hard reset" back in the PROM; that is the
  point to stop iris.
