# A disk that ran in another machine numbers the keyboard second, and X opens a null keyboard

Status: rule, 2027-01-02 (Fuel, V12, IRIX 6.5.30; a disk that had also run as an Onyx 3000 with
`usb_input`).

**Symptom.** The IRIX desktop comes up, the pointer moves and clicks, and no key does anything,
in any window. The PROM's menus take the same keyboard. `ps2` logging shows the scancodes
leaving the keyboard (`Pushed KB byte 1c`), so the emulator is delivering them.

**Cause.** `ioconfig` keeps each device's number by its hardware-graph path in
`/etc/ioconfig.conf`, and never gives a number away. A keyboard the disk saw in another machine
(here `.../001c04/Ibrick/xtalk/15/pci/5/usb/1/keyboard`, the Onyx 3000's USB keyboard) keeps
number 0, so this machine's keyboard becomes 1:

```
0 /hw/module/001c04/Ibrick/xtalk/15/pci/5/usb/1/keyboard
1 /hw/module/001c01/Ibrick/xtalk/15/pci/4/keyboard
```

Keyboard 1 is `/hw/input1/keyboard`. `/hw/input/keyboard`, which `/dev/input/keyboard` and the
X server use, is then the kernel's null keyboard: `ls -l /hw/input` shows it with the same
device number as `.nullkeyboard` (0,22). The mouse kept number 0 here, which is why only the
keys were dead.

**Fix, in the guest.** Remove the other machine's lines from `/etc/ioconfig.conf`, give this
machine's keyboard 0, and restart:

```sh
cp /etc/ioconfig.conf /etc/ioconfig.conf.was
grep -v 001c04 /etc/ioconfig.conf.was | sed 's|^1 \(.*pci/4/keyboard\)$|0 \1|' > /etc/ioconfig.conf
```

After it `/hw/input/keyboard` is the real one (0,102), there is no `/hw/input1`, and a line typed
into a winterm runs.

**Rule.** When a desktop ignores the keys, look at `ls -l /hw/input /hw/input1` before the
emulator. Do not pass one installed disk between machines with different input devices (PS/2
and USB, or different module numbers) and then hand it to someone as a working system.

Also seen: a disk installed headless (no X server or kernel driver for the board) and then
started with a V12 leaves the PROM's "Starting up the system..." on the screen for good, with
IRIX up on the serial port. That is the install, not the keyboard: see
[the reinstall note](a-headless-install-needs-its-graphics-files-reinstalled.md).
