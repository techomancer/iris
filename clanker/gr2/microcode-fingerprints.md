# GR2 microcode fingerprints name the IRIX release

Status: rule / measure (2026-12-01). `src/dev/gr2/microcode.rs`.

The HQ2 microcode RAM and the GE7 program are hashed (FNV-1a, words as four
big-endian bytes) as the CPU writes them; a write to word 0 / GE pc 0 starts
the hash again. The unstall write latches both, logs
`gr2: microcode HQ2 … GE7 … (release)` on change, and `gr2 status` shows it.
Token numbering and GE state layout follow the microcode, so this says what
to expect before any GL token arrives.

| Microcode | HQ2 | GE7 |
|---|---|---|
| IRIX 4.0.5H (Indigo2 XZ, 2 GE7) | 4a52c35c71629420 | 33dcb595b1e8c21a |
| IRIX 5.3 (Indy XZ; Indigo2 Elan: same) | c284461a3f71e5de | 75192aab05e1d1ed |
| IRIX 6.5, kernel 10070055 (Indy XZ) | d95f6f15576206de | 9235ea923b03b29b |
| PROM textport, Indy XZ / Indigo2 Elan | 209f012803bcbff6 | e44db23970c54f5f |
| PROM textport, Indigo2 XZ (2 GE7) | cf16c2ac832084ce | af73c06f31d7291f |

5.3 and 6.5 load different microcode even though the HLE treats their
tokens the same so far: sweep both when mapping state.
