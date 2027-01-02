# The node machines' PROMs choose their console by the keyboard they find

Status: rule, measured 2027-01-01 (M2 Pro, `lightning,jitv2,idle-pause`,
built-in PROMs: IP27 BaseIO 6.156, IP35 6.210). Each cause has its own change.

**Symptom.** In the app a new Onyx2, Onyx 3000, Fuel or Tezro showed a black
screen and no PROM. Four causes, one per machine or shared:

| Machine | What was wrong | State |
|---|---|---|
| Onyx2 | No `keyboard` slot since 63f37f77 (2026-11-30), so `workstation::build` unplugged the board IOC3's keyboard on every start. With `console=g` the PROM sends F2, gets no answer, prints `Cannot connect to keyboard`, `Cannot open /dev/input/ioc3pckm0` and keeps the menu on serial | the Onyx2 gets the slot (`topology.rs`) |
| Onyx2, Fuel, Tezro | New Machine in the apps left the graphics slot empty (`default_board()` is None for them) | New Machine's defaults (`new_machine.rs`): IR3, V12, V12 |
| Onyx2, Onyx 3000 | The PROM writes `console=d` when it finds the NVRAM empty | `Timekeeper::restart_on_console` |
| Onyx 3000 | nothing else: with `console=g` the menu is lit 30 s after power-on | - |

**What each PROM does with an empty NVRAM** (`NVRAM checksum is incorrect:
reinitializing.`), pipe or V12 fitted, keyboard plugged in:

- Fuel, Tezro: `PS/2 Keyboard & Mouse diagnostics ... Found keyboard on port 0`,
  then `console=g` and `Installing Graphics Console...`. Nothing to set.
- Onyx2, Onyx 3000: `console=d`, menu on `serial1` (Onyx2) or the L1
  (Onyx 3000). `setenv console g`, `init` in the Command Monitor moves it; the
  NVRAM file keeps it.

**The NVRAM file** (`nvram.bin`, 32 KiB, the Timekeeper's): byte `0xF` is the
console letter (`d` 0x64, `g` 0x67), under a checksum at `0x4BC`. The same file
with only that byte changed is reinitialized at the next start.

- The PROM works the checksum out from the store, not from its own copy: every
  variable it writes is followed by 32,705 byte reads (the whole part but the
  clock) and one write of `0x4BC`. So a byte the store keeps differently from
  what was written is in the sum, and the file stays valid.
- It writes `0xF` once while it reinitializes, and has chosen its console by
  then: with `g` kept in place of its `d`, that start still ends on the serial
  port, and the next one on the pipe.
- So `restart_on_console`: a store that was missing or all zeros when it was
  bound keeps `g` at the PROM's first `d` there, and once the store has gone
  two seconds without a write the machine gets a hard reset
  (`BoardIo::restart`, wired in `sn::Machine::new`). Onyx2 and Onyx 3000 with
  a board and a keyboard, not headless (`new_nvram_on_graphics_console`).
  Checked: both at the menu on the pipe within 100 s of the first power-on,
  nothing typed.
- The checksum itself is an exclusive-or and a rotate left by one over the
  store with the checksum byte taken as zero (changing `d` to `g` changes it by
  `0x0c`, and the `0xff` to `0x00` the PROM writes at `0x36f9` with a `setenv`
  by `0xff`). Nine images fit that with many pairs of range and seed, so the
  range is not pinned down, and nothing computes it: the PROM does.

**Seeing a display without a screen.** With the Mac's screen locked nothing
drawn through Metal can be captured: `screencapture -l` of the app's or the CLI's
window is black or grey for every machine, working or not, and the app writes no
`last-screen.png`. `screen shot` on the CLI's monitor composes on request and
shows the picture. To see what a renderer is handed, install one in
`display.renderer_slot()` that counts `present` calls with a lit `fb_rgb` (a
40-line example program did; Onyx 3000: 9 lit frames by 30 s, Fuel 15, Tezro 14
by 110 s from a new NVRAM).

**RAD card.** `type = "rad"` with no `at` lands at `xio14/pci0/1` on the Fuel and
the Onyx 3000 (I-brick `bus2-slot1`) and `xio15/pci0/2/pci0/2` on the Tezro;
`audio status` says `RAD digital` on each.
Not checked under IRIX: there was no installed IP35 disk.
