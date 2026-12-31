# A restart needs the warm reset: HEART's mode bit 26 must reach every card

**Symptom.** Octane, `shutdown -i6`: some restarts end in "ISP Firmware Checksum
mismatch" and "Unable to boot". A cold start never does.

**Cause.** The PROM's first writes on every start are HEART mode
`0xc00000000603fdff`, then `0xc00000000203fdff`: a pulse of bit 26. The
Crossbow passes a warm reset out of every link and each board takes it as a
power-on (Crossbow specification rev 12.0, pp. 132-133). iris kept the bit and
did nothing, so a card IRIX had left running went on writing: a video board's
status page landed in the copy of the disk controller's firmware the PROM had
just made.

**Fix.** `Heart::on_warm_reset` calls `Xbow::warm_reset` for port 8, which
goes through the fences to `Bridge::warm_reset` (the core, and RST# to its PCI
functions) and to the `Xbow::on_warm_reset` callbacks.

**Measured** 2026-12-31 with two video boards fitted, the Personal Video and a
DIVO (not upstream yet; it was the one that wrote): 21 of 21 `shutdown -i6` came
back with the fix; without it 1 of 4 stopped at "Unable to boot" in the same run.

**Rules.**

- A board that does DMA outside a Bridge's PCI bus needs an `on_warm_reset`
  callback, as the EVO has. VPro and IMPACT have none: their `power_on` is not
  safe with their threads running. IRIX has stopped them by then.
- A link reset is not a warm reset. IRIX resets links itself and expects the
  cards behind them as they were.
- It comes and goes, so restart several times. To find the writer, compare the
  bytes that replaced the firmware with what each card writes.
