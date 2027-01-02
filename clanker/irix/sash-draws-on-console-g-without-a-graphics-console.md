# sash64 crashes when `console=g` and the PROM has no graphics console

Status: rule, measured 2027-01-01 (Fuel, built-in IP35 PROM 6.210, IRIX 6.5.30
Overlays 1-of-3 CD, M2 Pro).

**Symptom.** On a headless Fuel, *Install System Software* from the CD ends on
the L1 console with

```
*** TLB Refill Exception on node 0
*** EPC: 0xa80000000129c874
```

and a `POD` prompt. `boot -f dksc(0,4,8)sash64 --m` by hand asks for a tape
server instead.

**Cause.** The Fuel's PROM writes `console=g` into an empty NVRAM whether or
not there is a V12 or a keyboard (seen with a V12 and with no graphics at
all). Without a keyboard it fails to open the graphics console, prints
`Cannot connect to keyboard`, sets `NoAutoLoad=CONSOLE OPEN FAILED.` and keeps
its own menu on serial. sash64 from the CD reads `console=g` and draws its
loading window anyway: the fault is a load through a null pointer in a table
of 24-byte records (BadVAddr `0x38`, third record, in a loop that looks
characters up from `'B'` on), which reads as a string's width in a font that
was never set up. Nothing in it points at the emulator: with a V12, a
keyboard and a window the same menu entry loads the miniroot and reaches
`Inst>` on the screen. Whether a real Fuel without a keyboard does the same
has not been checked.

**Rule.** Before installing on a headless Fuel (and, unchecked, a Tezro):

```
>> setenv console d
>> init
```

Then menu entry 2 loads the miniroot on the serial console. With several
`cdrom` entries the PROM lists each as "drive 4"; one drive with `discs` and
`scsi eject 4` at each `Please insert` is simpler.

The Onyx2 and Onyx 3000 PROMs write `d` instead.
