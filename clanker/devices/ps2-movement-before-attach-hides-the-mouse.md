# A command to the mouse must drop the movement queued before it

**Symptom.** The pointer stays at 639,511. `/hw/input` holds only `keyboard`, and
`/var/X11/xdm/xdm-errors` has `Couldn't find core pointer device "mouse"`.
Restarting the desktop does not help; the next start of IRIX does.

**Cause.** The PROM switches the mouse's reports on (F4) for its menus. IRIX's
`pckm` looks for a mouse once, at start: it reads one register away, sends F2
and reads the answer, three times. That passes at most 18 bytes, six reports.
iris queued the answer behind all the movement since the menu, so moving the
mouse while IRIX loaded hid it.

**Fix.** `Ps2Controller::write_data` drops the mouse's queued bytes when a command
goes to the mouse, as a real one does. The keyboard's stay.

**Testing.**

- Use the graphics console (`console=g`). On a serial console the PROM never
  switches the mouse on, so nothing can go wrong there.
- Move the mouse from the click on Start System until the desktop is up.
- `log ps2 file` is written only at `log ps2 off`: do not poll it.
