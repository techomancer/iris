# Spaceball and Magellan serial protocols

This is a reference for the serial protocols spoken by six-degree-of-freedom
(6-DOF) input devices of the kind SGI workstations supported: the Spaceball
2003, 3003, 4000 FLX and 5000 FLX (Spatial Systems, later Spacetec IMC, Labtec
and 3Dconnexion), and the Magellan / SpaceMouse (LogiCad3D, later
3Dconnexion). It is written for implementing these devices in IRIS, where the
IRIX guest reaches them through an emulated serial port (Z85C30 SCC on most
machines, a 16550-style UART on others). IRIS can do this in two ways:

- **Pass-through:** a real serial Spaceball on a host serial port, with bytes
  and modem lines forwarded both ways.
- **Synthesis:** IRIS reads a host USB device (for example a 3Dconnexion
  SpaceNavigator, USB ID `046d:c626`) and speaks the Spaceball 5000 FLX's
  serial protocol (Magellan, section 3) to the guest as if a real one were
  attached. This is the `spaceball` device; section 4 describes it.

No vendor protocol manual was available while writing this. Everything below
comes from two open-source host-side implementations, and they do not always
agree:

- the **Linux kernel drivers** `drivers/input/joystick/spaceball.c`,
  `magellan.c` and `spaceorb.c` (decoders only; the line setup and init
  strings live in the separate `inputattach` utility, not reviewed here);
- **spacenavd**, the free 6-DOF daemon, whose `dev_serial.c` opens, probes,
  initialises and decodes both serial protocols, and whose USB code handles
  the HID devices.

Where something is inferred rather than shown by either source, it is marked
*uncertain*. Facts about the USB SpaceNavigator were also checked on a live
device (see [the USB section](#4-synthesizing-a-spaceball-5000-flx-from-a-usb-device)).

## 1. Line settings and start-up

| | Spaceball (2003/3003/4000 FLX/5000 FLX-A) | Magellan / SpaceMouse |
|---|---|---|
| Speed | 9600 baud | 9600 baud |
| Framing | 8 data bits, no parity, **1** stop bit | 8 data bits, no parity, **2** stop bits |
| Flow control | software, XON (0x11) / XOFF (0x13), both directions | hardware, RTS/CTS |
| Packet end | carriage return (0x0D) | carriage return (0x0D) |
| Payload | binary, with an escape scheme (below) | printable characters only |

Both settings are spacenavd's. spacenavd turns on both `IXON` and `IXOFF` for
the Spaceball, so the host obeys XOFF from the device and may itself send XOFF
to the device. Because the Spaceball's data packets are binary, any data byte
that happens to equal CR, XON or XOFF has to be escaped; that is why the escape
scheme exists.

**Modem lines.** spacenavd's code clearly intends to raise DTR and RTS when it
opens either device, but it reads the modem status (`TIOCMGET`) where it
should set it (`TIOCMSET`), so in practice it relies on the operating system:
Linux raises DTR and RTS when a serial port is opened at a non-zero speed, and
`HUPCL` drops them again on close. So the only safe statement is that both
devices work with DTR and RTS asserted. Whether a Spaceball stays silent with
DTR low, or draws power from the modem lines, is not shown by either source
(*uncertain*). For the Magellan, RTS/CTS flow control means the device must see
RTS asserted before it sends, and the host will only send while CTS is
asserted.

On IRIX the usual convention applies: a device using XON/XOFF goes on a
`/dev/ttyd*` port, one needing RTS/CTS on a `/dev/ttyf*` port. An emulated
device should therefore drive CTS (and, harmlessly, DCD/DSR) asserted towards
the guest whenever it is "powered".

**Power-up and reset.** spacenavd waits one second after configuring the port
before talking to the device, because some Spaceballs need time to initialise.
It then sends a CR, the command `@RESET` and another CR, and waits up to two
seconds for a reply. If the reply contains `@1`, the device is a Spaceball.
It then looks for the text `Firmware version` followed by a space and a
`major.minor` number to tell the models apart (see the table in
[section 2.6](#26-model-identification)). The leading CR flushes any
half-typed command in the device's input buffer.

The reset reply is therefore a sequence of `@`-packets: an `@1` line and a line
that carries the firmware version. Neither source prints a full banner. A
banner commonly quoted for a 4000 FLX looks like the following; it is shown
only to illustrate the shape and is **not** taken from the sources
(*uncertain*, verify against real hardware before relying on the wording):

```
@1 Spaceball alive and well after a poweron reset.<CR>
@2 Firmware version 2.43 created on 24-Oct-1997.<CR>
```

The emulator must produce a line containing `@1` and a `Firmware version 2.xx`
token, separated from other text by spaces as shown, because spacenavd parses
the number starting exactly 17 characters after the `F` of `Firmware`.

If there is no `@1` reply, spacenavd switches the port to Magellan settings and
sends `vQ` CR (see [section 3](#3-magellan--spacemouse-protocol)).

## 2. Spaceball protocol

### 2.1 Packet framing

Every packet in both directions is a single type character, a body, and a CR.
The body is escaped before sending and unescaped by the receiver before the
fields are interpreted. Lengths in this document are of the **unescaped**
body, not counting the type character or the CR.

**Escape rule.** The device replaces four byte values inside a body with a
two-byte sequence beginning with `^` (0x5E):

| Raw byte | Sent as | Why |
|---|---|---|
| 0x0D (CR) | `^M` (0x5E 0x4D) | would end the packet |
| 0x11 (XON) | `^Q` (0x5E 0x51) | would be swallowed by flow control |
| 0x13 (XOFF) | `^S` (0x5E 0x53) | would be swallowed by flow control |
| 0x5E (`^`) | `^^` (0x5E 0x5E) | the escape itself |

The substitute letter is the raw value plus 0x40, so the Linux driver
unescapes by masking the letter with 0x1F. Both decoders apply the rule to
every packet type, not only data packets, so an emulator must escape every
body it sends (key packets can contain 0x11 and 0x13 too). On an invalid escape
(`^` followed by anything else) the Linux driver keeps the following byte
and drops the `^`; spacenavd drops both. A sender should never produce one.

A raw CR never appears inside a body, so a receiver may either split on CR
first and then unescape (spacenavd) or unescape byte by byte as it goes
(Linux). Both are correct.

### 2.2 Packets from the device

| Type | Name | Body length | Contents |
|---|---|---|---|
| `@` | reset / version | text | banner lines after reset or power-on; `@1`, `@2`, ... |
| `D` | ball data | 14 | period (2 bytes) + six 16-bit axis values |
| `K` | keys (2003/3003 style) | 2 | button bit map, see 2.4 |
| `.` | advanced keys (4000 FLX) | 2 | 12-button bit map plus handedness, see 2.4 |
| `E` | device error | variable | error text/bytes; both decoders just log it |
| `?` | bad command | variable | the device rejected a command; text follows (Linux logs it as "bad command") |
| `M` | mode reply | variable | reply to the `MS...` command; spacenavd ignores it, contents unknown |

No other packet types appear in either source. Any other letter should be
treated as unknown and ignored.

### 2.3 The data packet (`D`)

Unescaped body, 14 bytes:

| Offset | Size | Field |
|---|---|---|
| 0 | 2 | period (see below) |
| 2 | 2 | translation X |
| 4 | 2 | translation Y |
| 6 | 2 | translation Z |
| 8 | 2 | rotation X |
| 10 | 2 | rotation Y |
| 12 | 2 | rotation Z |

All six axis values are signed 16-bit two's-complement numbers.

**Byte order: big-endian.** The two decoders look as if they disagree, but
they take the high byte from the same place:

- spacenavd reads axis *n* as high byte at body offset 2+2*n*, low byte at
  3+2*n*: big-endian, aligned with the table above.
- The Linux driver indexes from the packet's type letter, so its "high" byte
  is also body offset 2+2*n*, but it pairs it with the byte *before* it
  (1+2*n*, the previous field's low byte) as the low half.

The high bytes agree, so the table above (big-endian, two-byte period first)
is the layout; the Linux driver's low byte is off by one. Its error is hard to
notice because a low byte only adds up to ±255 counts of jitter. An emulator
should send big-endian values. Verifying on a real device is still welcome:
with the wrong order a gentle push makes the value jump wildly.

**Period.** Both decoders skip the first two bytes. They are generally taken to
be the time since the previous data packet, but neither source interprets
them, so their units are unknown (*uncertain*). An emulator should fill them
with a plausible elapsed time and not expect any host to depend on them.

**Axis order and sense.** The six values arrive in the order Tx, Ty, Tz, Rx,
Ry, Rz. spacenavd passes them on in that order unchanged and uses the serial
Spaceball's axes as its reference frame: it remaps other devices to match it.
Its notes say the older serial devices use the second axis (Y) for up/down and
the third (Z) for forward/back, whereas newer USB devices use them the other
way round. The Linux driver agrees on the permutation: it reports serial
axis 1 as `ABS_Z` and axis 2 as `ABS_Y` (and likewise for the rotations), to
fit the joystick convention where Y is forward/back. The sign of each axis on
real hardware (whether lifting the ball gives +Y, whether pulling it towards
you gives +Z) is not stated by either source (*uncertain*, though the USB
remapping in section 4 implies a frame).

**Range.** The serial values are raw device counts. The Linux driver declares
a range of ±8000 for the three translations and ±1600 for the three rotations;
spacenavd does not scale serial data at all. Whether the Linux limits were
measured or chosen is not known (*uncertain*).

### 2.4 Key packets (`K` and `.`)

In both key packets the body is two bytes, called **b0** and **b1** here (b0
is the first byte after the type character). Bits not listed are not used by
either decoder. Whether real devices set bit 6 to keep the bytes printable is
not shown; decoders mask with the bits below, so either works with them
(*uncertain* for IRIX).

**`K` packet, Spaceball 1003/2003/2003C/3003.** The decoders differ on the
3003's buttons:

| Byte | Bit | spacenavd | Linux driver |
|---|---|---|---|
| b1 | 0 | button 1 | button 1 |
| b1 | 1 | button 2 | button 2 |
| b1 | 2 | button 3 | button 3 |
| b1 | 3 | button 4 | button 4 |
| b1 | 4 | button 1 (3003 left button) | not used |
| b1 | 5 | button 2 (3003 right button) | button 1 |
| b0 | 0 | button 5 | button 5 |
| b0 | 1 | button 6 | button 6 |
| b0 | 2 | button 7 | button 7 |
| b0 | 4 | button 8 (2003 "pick" button) | button 8 |

For the 3003C the Linux driver declares only buttons 1 and 8.

**`.` packet, Spaceball 4000 FLX / 5000 FLX-A.** Both decoders agree:

| Byte | Bit | Meaning |
|---|---|---|
| b1 | 0-5 | buttons 1-6 |
| b1 | 6 | not used |
| b1 | 7 | button 7 |
| b0 | 0-4 | buttons 8-12 |
| b0 | 5 | left-handed mode (see below) |

Bit 5 of b0 reports that the 4000 FLX is set up for left-handed use (its
button bar flipped). spacenavd calls it the orientation flag and deliberately
ignores it; the Linux driver reports it as a separate "mode" button, and also
has a distinct device identity for a 4000 FLX configured left-handed, chosen
when the port is attached rather than from this bit.

spacenavd ignores `K` packets once it has seen a `.` packet, which suggests a
4000 FLX may send both kinds (*uncertain*: when it sends `K`, and with which
bits, is not shown).

### 2.5 Commands from the host

Commands are text, terminated by CR. Only these appear in the sources:

| Command | Effect (as the sources describe it) | Reply |
|---|---|---|
| `@RESET` | reset the device | `@` banner lines, see section 1 |
| `CB` | select binary data reporting (as opposed to a printable form) | none shown |
| `MSSV` | turn on automatic sending of data packets | an `M` packet (ignored by spacenavd) |
| `k` | ask for the current key state | a key packet (`.` on a 4000 FLX) |

spacenavd sends `CB`, `MSSV` and `k` in one write, each preceded by a CR, right
after detecting the device; it asks for keys so that a `.` reply reveals a
4000 FLX early. The Linux driver sends nothing itself.

Spaceballs are known to accept further commands (beep, rezero, null region,
sensitivity, data rate and so on), but neither source shows their spelling or
replies, so they are not documented here. A device that does not understand a
command answers with a `?` packet.

### 2.6 Model identification

spacenavd identifies models from the firmware version in the reset banner:

| Firmware | Model guessed by spacenavd | Buttons |
|---|---|---|
| 2.02, 2.13, 2.15 | 1003 / 2003 / 2003C | 8 |
| 2.42 | 2003C, or a 4000 FLX (changed when a `.` packet arrives) | 8 or 12 |
| 2.35, 2.62, 2.63 | 3003 / 3003C | 2 |
| 2.43, 2.45 | 4000 FLX / 5000 FLX-A | 12 |

The Linux driver cannot detect the model; the user names it when attaching
the port. Its model list is 1003, 2003, 2003B, 2003C, 3003, SpaceController,
3003C, 4000 FLX and 4000 FLX left-handed.

Note on the "5000": spacenavd recognises two different things. The **5000
FLX-A** (firmware 2.43/2.45) speaks this Spaceball protocol. A device whose
reply contains `SPACEBALL` is called "Spaceball 5000" and speaks the
Magellan protocol. A serial Spaceball 5000 FLX (3Dconnexion, 2002) confirms
it: at 9600 8N1 it answers the Magellan version query `vQ` with
`v  SPACEBALL Version 8.20  3Dconnexion GmbH 05/11/02`, echoes `m3`, and
draws its power from DTR and RTS. With them low it is silent; raised, it
answers within half a second and shows CTS high.

## 3. Magellan / SpaceMouse protocol

The Magellan sends only printable characters, so it needs no escapes and runs
with hardware flow control. Packets are a lower-case type letter, a body and a
CR.

### 3.1 Nibble encoding

Numbers are sent four bits at a time, one character per nibble. The low four
bits of the character are the nibble value; the high bits are chosen so that
every character has even parity:

| Value | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | A | B | C | D | E | F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Char | `0` | `A` | `B` | `3` | `D` | `5` | `6` | `G` | `H` | `9` | `:` | `K` | `<` | `M` | `N` | `?` |
| Byte | 30 | 41 | 42 | 33 | 44 | 35 | 36 | 47 | 48 | 39 | 3A | 4B | 3C | 4D | 4E | 3F |

The Linux driver checks every character against this table and drops the
whole packet on a mismatch. spacenavd simply takes the low four bits.

### 3.2 Packets from the device

| Type | Body | Contents |
|---|---|---|
| `d` | 24 chars | six axes, four nibbles each, most significant nibble first |
| `k` | 3 chars (spacenavd accepts 4) | button nibbles |
| `v` | text | version string, reply to `vQ` |
| `e` | variable | error |

**`d`.** Each 16-bit axis value is offset binary: subtract 32768 to get the
signed value. Order is Tx, Ty, Tz, Rx, Ry, Rz. The Linux driver declares a
range of ±360. spacenavd negates Tz and Rz to bring the Magellan into the
Spaceball's frame; the Linux driver passes all six through unchanged.

**`k`.** The decoders differ:

| Nibble | spacenavd | Linux driver |
|---|---|---|
| 1st | buttons 1-4 | buttons 2-5 |
| 2nd | buttons 5-8 | buttons 6-9 |
| 3rd | buttons 9-12 | bit 0 = button 1 (other bits overlap buttons 2-4) |
| 4th (optional) | buttons 13-16 | not read |

The Linux layout suggests that the third nibble's bit 0 is a separate button
(the Magellan's `*` key, *uncertain*), and that the plain models have nine
buttons. spacenavd assumes up to 11 for a Magellan Plus XT.

**`e`.** spacenavd reads the first body byte as 1 = illegal command (the next
two characters are the rejected command) or 2 = framing error. Whether that
byte is a raw value or a nibble character is unclear (*uncertain*).

**`v`.** Free text. spacenavd searches it for `MAGELLAN` (Magellan
SpaceMouse), `SPACEBALL` (Spaceball 5000), `SpaceExpl` (serial SpaceExplorer)
and `CadMan`.

### 3.3 Commands from the host

| Command | Meaning per spacenavd |
|---|---|
| `vQ` | query version; the reply starts with `v` |
| `m3` | mode 3: 3D mode, no dominant-axis filtering, send both motion and button packets |
| `c3B` | the "compress" mode-set command, enabling the extended keys; sent as well, in case the device supports it |

There is no escape scheme and no binary data. Other Magellan commands (such
as zeroing or sensitivity settings) are not shown in the sources.

### 3.4 SpaceOrb, for completeness

The Linux tree also has a driver for the Spacetec SpaceOrb 360 and Avenger, a
PC game controller with an unrelated protocol: a byte with bit 7 clear starts
a packet, all bytes carry seven data bits, the XOR of a whole packet must be
zero, and data packets hide six 10-bit axes under an XOR with the string
`SpaceWare`. Its packet letters (`R` reset, `D` data, `K` keys, `E` errors)
only look like the Spaceball's. It was never an SGI peripheral and IRIS has no
reason to implement it.

## 4. Synthesizing a Spaceball 5000 FLX from a USB device

### 4.1 The SpaceNavigator on USB

The SpaceNavigator (`046d:c626`, "3Dconnexion SpaceNavigator", firmware
`bcdDevice` 3.18 on the test unit) is a low-speed USB HID device with one
interrupt IN endpoint (8-byte packets, polled every 10 ms). Its HID report
descriptor (202 bytes, read from sysfs on the test host) declares a
"multi-axis controller" with these reports:

| Report ID | Direction | Size after the ID | Contents |
|---|---|---|---|
| 1 | in | 6 bytes | X, Y, Z: three signed 16-bit little-endian values |
| 2 | in | 6 bytes | Rx, Ry, Rz: three signed 16-bit little-endian values |
| 3 | in | 1 byte | bit 0 = button 1, bit 1 = button 2, bits 2-7 padding |
| 4 | out | 1 byte | bit 0 = LED (do not write it from IRIS) |
| 5-11 | feature | | vendor-specific, unused here |

The logical range of all six axes is declared as **-500 to +500**. Values a
little outside that range are reported by users of these devices; clamp
rather than trust the declaration (*uncertain* for this unit). Translation and
rotation arrive in **separate reports**, so an emulator has to remember the
latest of each and combine them.

The descriptor marks the axes as *relative*, although they are really the
cap's current deflection. Linux's Logitech HID driver (`hid-logitech`) patches
them to absolute. On the test host that driver is not built, so the generic
HID driver binds and the event device shows the axes as relative:

| What | Observed on the test host |
|---|---|
| Event types | `EV_SYN`, `EV_KEY`, `EV_REL`, `EV_MSC`, `EV_LED` |
| Axes | `REL_X`, `REL_Y`, `REL_Z`, `REL_RX`, `REL_RY`, `REL_RZ` (codes 0-5) |
| Absolute axes | none |
| Buttons | `BTN_0`, `BTN_1` (codes 0x100, 0x101) |
| LED | `LED_MISC` |

This matters: Linux drops relative events whose value is zero, so through the
event device an axis that springs back to exactly 0 may never report the 0.
An emulator reading the event device must therefore treat an axis as zero
when no update has arrived for a short time, or (simpler and exact) read the
raw reports from the device's `hidraw` node, which carries every report
unfiltered. With `hid-logitech` loaded the axes become `ABS_X`..`ABS_RZ` and
this problem goes away. spacenavd accepts either form.

IRIS emulates the Spaceball 5000 FLX rather than an older Spaceball,
because IRIX supports it directly (its `magellan` driver, the X input
extension and the confidence test all know it) and its protocol is the
simpler one: printable packets, no escapes.

### 4.2 Power and start-up

The emulated device takes its power from DTR and RTS, as the real one does.
With either low it is off: it sends nothing and drops what the guest sends.
When both rise it waits 0.3 s, then starts in its power-on state with motion
off, and answers what IRIX sends at start-up:

| Guest sends | Device answers |
|---|---|
| `z`, `m0`, `nH`, `q00`, `p00`, `m3` and the other set commands | the command itself, byte for byte |
| `vQ` | `v  SPACEBALL Version 8.20  3Dconnexion GmbH 05/11/02`: 53 bytes with the CR. IRIX checks the length and reads the version and date at fixed columns |
| `bK`, `b9` (beep) | a bare `b` |
| `c3A` | `c33` |

Both IRIX drivers resend a command until its answer matches, so a wrong
answer stalls them rather than failing. The cable returns RTS on CTS and DTR
on RI, as a real 5000 FLX on a USB serial adapter shows; DCD and DSR stay low.

### 4.3 Axis mapping and scale

The Spaceball's Tx, Ty, Tz, Rx, Ry and Rz come from the USB axes as
spacenavd brings a USB device into the serial frame (X, −Z, −Y, Rx, −Rz, −Ry),
followed by the flip of Tz and Rz that both IRIX
drivers apply to a Magellan. The result is X, −Z, Y, Rx, −Rz, Ry from the USB
report. Through spacenavd, which reports the serial frame already, only the Tz
and Rz flip remains. The `axes` option replaces the mapping.

A host device at full deflection gives ±500 Magellan counts at `gain = 1`.
A real Spaceball 5000 FLX reports about ±400 to ±440 at its stops under
IRIX's settings, and a SpaceNavigator reaches about ±400 to ±460 of its ±500,
so the two feel alike. The null radius the guest
sets (`n`) is applied in host counts, and `z` makes the present deflection
the new rest.

### 4.4 Buttons

Key N comes from host button N by default, for the 12 keys a `k` packet
carries (three nibbles, key 1 in the lowest bit). The `buttons` option lists
another host button for each key. A key packet goes out whenever the keys
change, ahead of any motion waiting.

A SpacePilot's HID buttons are, from 1: the six soft keys, T, L, R, F, Esc,
Alt, Shift, Ctrl, Fit, Panel, then +, −, Dom, 3D and Config. A
SpaceNavigator has two. Through spacenavd the buttons keep the device's own
order, counted from spacenavd's 0, so the same `buttons` list applies.

### 4.5 Pacing

Packets go out at the line's own pace, one at a time: answers first, then
keys, then motion. A `d` packet is built from the latest host state when the
line is free, so the guest gets the newest motion rather than a backlog. A
packet goes out when the values change, and again every 42 ms (about 24 a
second) while the cap is off centre, as a real Spaceball 5000 FLX repeats
its last packet while held. Nothing is sent at rest.

IRIX's Spaceball input drops a packet whose Tx equals the previous packet's.
A real device's noise makes that rare, but a USB device held hard against a
stop can report a translation axis as exactly 0 for many reports in a row,
and the guest would then freeze while the cap is held. So while the cap is off
centre, a Tx that would repeat the last one sent goes out one count up or
down, alternately; at rest it stays exactly 0.

spacenavd never reports a USB device's return to centre: the kernel drops
relative-axis events of value 0, and 3Dconnexion devices report their axes
as relative, so spacenavd's last motion event keeps a small deflection. A
device held off centre reports every 8 ms or so, so through spacenavd the
axes are taken as back at rest after 100 ms with no motion event.

### 4.6 Pass-through of a real device

For a real serial Spaceball, open the host port raw at 9600 8N1 with **no**
host-side flow control, and forward every byte, including XON and XOFF, in
both directions, so flow control stays end to end between the guest's driver
and the device. Forward the guest's DTR and RTS to the host port, and the host
port's CTS, DSR and DCD to the guest. For a real Magellan, use 9600 8N2 and
either forward RTS and CTS the same way or let the host port do RTS/CTS and
present CTS asserted to the guest. Do not apply any translation: the guest's
driver expects the device's own byte stream.

A Spaceball 5000 FLX on an FTDI USB serial adapter, as `hostserial` passes it
through, behaves like this:

- It runs at 9600 8N2 under IRIX, which sends `z`, `m0`, `nH`, `q00`,
  `p00`, `z`, `vQ`, `m3` and `bK` at start-up. It sends a short burst of
  non-printable bytes (`00 80 ...`) after the first `z`, which the drivers
  ignore.
- Its cable returns RTS on CTS and DTR on RI. DSR toggles with every packet.
- The adapter reports a modem-line change 6 to 15 ms after the DTR or RTS
  change that caused it. `hostserial` waits briefly for the inputs to settle
  after each DTR or RTS change, so the guest reads the new state.
- The X server opens the port twice at start-up, and the confidence test and
  X close and reopen it when no data has come for a while. Each reopen powers
  the device down and up again, which makes it beep.

`tools/spaceball-check.py` checks such a device on the host, with no
emulator: it powers it, sends the IRIX start-up sequence, and asks it for its
motion mode twice a second, so a device that resets (it falls back to `m0`)
or stops talking is reported and logged. Its default mode prompts for six
moves and reports which axis and sign each one lands in; `--watch` runs only
the health check and `--live` shows the axes.

## 5. Open questions

1. **Byte order on a real device.** The sources, read closely, agree on
   big-endian (section 2.3); a capture from a real Spaceball would confirm it.
2. **The exact reset banner text**, and whether the IRIX driver checks more of
   it than `@1` and the firmware version.
3. **Which commands IRIX sends at start-up** and which replies it waits for
   (`M` packet format, replies to sensitivity or beep commands, whether it
   needs the `?` reply). Capture this from the guest with the emulated port.
4. **Does the IRIX driver understand `.` packets**, or only `K`? If only `K`,
   the emulation must also send `K` packets (a 4000 FLX apparently can).
5. **Units of the period field** in `D` packets, and whether a real device
   repeats data packets while the ball is held still.
6. **Axis signs** of the serial frame, and whether spacenavd's
   swap-and-negate mapping from USB is exactly right.
7. **Value scale** of serial axis counts compared with the USB device's ±500.
8. **Modem-line behaviour** of the older devices: whether the 2003/3003/4000
   FLX need DTR or RTS high to transmit or reset when DTR drops. (The 5000
   FLX is powered from DTR and RTS, see section 2.6.)
9. **The 3003's button bits** (`K` b1 bits 4/5 per spacenavd, bit 5 and b0
   bit 4 per Linux).
