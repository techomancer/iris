# The RAD digital card is revision 0xd0, and on MACE its words are the CPU's

Status: **rule**, written 2026-12-30. Read out of IRIX 6.5.30's `rad_dd.o` (IP32
and IP30 builds) and used on an O2 with it. Code: `Rad1::digital` in
`src/dev/rad1.rs`.

- The driver takes the board type from the high digit of the PCI revision:
  7 is the MediaIO card, 12 the Octane's onboard part, 13 the digital-only
  card. For 13 it makes no analog devices or clock generators 0 and 1.
- The free-running counter is never started by the driver for 13, as for 7, so
  it runs from reset.
- Descriptor index: ATOD 0, DTOA 1, AES in 2, AES out 3, ADAT in 4, ADAT out
  5, AES subcode 6, ADAT subcode 7. ADAT rings are 0x1000 words (512 frames of
  8), the others 0x400.
- Start waits for position word B to change, about 500 us at a time, six
  tries. An input must count even with no signal.
- Status slot: word 0x78 bit 6 set = ADAT receiver not locked. Word 0x7c bit
  19 set = no AES input; bits 26:24 its rate (1 or 4: 48 kHz, 2 or 5: 44.1,
  3 or 7: 32). The driver wants either to hold for 500 looks.
- **Word order.** The driver reads rings and slots with plain loads. Bridge
  swaps words on the way, so there the card writes little-endian. MACE hands
  bytes over in address order (`mace_pci::HostMemory`), so there it writes the
  CPU's order: `Rad1::digital(.., cpu_words)`.
- The ADAT subcode record is taken as 256 bytes, like the AES one: the ring is
  the same size, the record is inferred.
- The output of a card the host plays unasked (`Inner::heard`) is the digital
  card's AES one, the analog one of the others.
- `AttachedCards` keeps the card in a list of its own: a new card kind has to
  join `is_empty`, `power_on`, `manifest`, `save_state` and `load_state` too.
- The driver's status ring is one kernel page: 128 slots (limit 0xffffc078) with
  16 KB pages, 32 (0xfffff078) on the O2 with 4 KB. With only the first taken,
  the O2's channels started, but IRIX saw no position move.
- **AES3 and ADAT output clock.** Bits 31:29 of 0x54 and 0x50 name it: generator
  0 to 3, 4 and 5 the receivers'. The driver takes whichever generator is free,
  so it is not always 2 and 3. Fixed there, the output ran at 44.1 kHz with IRIX
  at 48, and crackled.
- **Outputs on the host.** `Rad1::outs` holds the AES3 and ADAT outputs, each a
  stream of its own (`DigitalOut`); the card's `heard` output (analog on board,
  AES3 on the digital card) keeps its old path. A new output only reaches the
  host through `connect_digital_outputs`, and is off unless its port names one.
- Do not read guest RAM with `mem` in a loop while sound plays: each one stops the
  CPU (`pause`). `phys mem`, a word at a time, and `audio status` do not.
- "RAD UST not incrementing" at boot is harmless (`irix/delay-loop-calibrated-cold.md`).
