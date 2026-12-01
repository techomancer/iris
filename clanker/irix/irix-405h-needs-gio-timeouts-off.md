# IRIX 4.0.5H on the Indigo2 needs GIO timeout aborts off

Status: 2026-12-01, miniroot boots to the installer (unix.IP22 from the swap
partition via `boot -f dksc(0,4,8)sashARCS`, `boot -f dksc(0,1,1)unix.IP22`).

## Symptom

The kernel loads (`entry: 0x88002000`) and prints nothing. Stopped later, the
CPU spins at 0x80000180 on data words: the vectors and early kernel text are
covered by a stack that recursed through low memory.

## Cause

- Early console setup walks a static two-entry GR2 board table (kernel data
  at 0x8810e884: 0xbf000000, then 0xbf400000) and reads `hq.mystery`
  (+0x6a07c) of each with a plain `lw`, with no bus-error protection
  (observed in the shipped kernel's disassembly).
- The second slot is empty. Both the 5.1 Rev B and 5.3 Rev E PROMs leave
  CPUCTRL1.ABORT_EN set (0x16 at kernel entry); the kernel keeps bit 4 in its
  own read-modify-write (`& ~0xf | 0xd`). The MC aborts the read: DBE.
- The bus-error path saves the MC error registers, decodes GIO_ERROR_STAT and
  panics; nothing in it recovers a probe.
  The panic message goes to the textport console whose board init was cut
  short: null pointer, TLB miss, recursion.
- Why a real Indigo2 does not fault here is not known.

## Fix

`[machine] gio_timeout_aborts = false` (MC records the timeout, never aborts;
CPUCTRL1 reads back as written). See docs/indigo2-ip22.md.

## Next problem it uncovered (fixed 0c71383ae)

After a selection timeout on an absent target, the PROM and 4.0.5 both issue
WD33C93 Disconnect (04). The model ran every non-select command through the
absent-target check and answered with a second 0x42 interrupt; 4.0.5 printed
"Spurious scsi interrupt, no connected channel", reset the bus and faulted.
Disconnect while disconnected must give no interrupt and must not set LCI:
the PROM's command routine retries forever while LCI is set, even though the
datasheet says Level I commands in an invalid state are ignored.

## Gotchas

- coffdump (src/coffdump.rs, builds alone with `rustc`) writes `<file>.map`
  for ECOFF kernels; llvm-nm cannot read them. The map has globals only, so
  static functions show as `nearby_global+0x...`.
- The installed R4400 patch (ignore/ip22_405/patch) only replaces scsi.o
  (a timing race that ends in bus resets); the miniroot kernel is unpatched.
- 4.0.5H is not Y2K safe: the date shows 1920.
- gxemul forks (tenox7, rpajarola) only run 4.0.5 on the IP6 (4D/20); their
  WD33C93 Disconnect also raises no interrupt.
