# IRIX 4.0.5's GR2 GL tokens from 0x0A0 up are one higher than 5.3/6.5

Status: rule (2026-12-01). Implemented as `hq2::remap_405`.

Symptom (IRIX 4.0.5H, Indigo2 XZ): buttonfly's buttons drawn the same unlit
grey as the background; ideas drew one frame and then nothing. Traces showed
unknown tokens 0x0A0 (once a frame, with the far-z value) and 0x0DC (with the
lighting on/off word), and an "unknown" 0x0A4 that Xsgi spins on with FIN3.

Cause: the 4.0.5 microcode numbers its GL tokens one higher than later
releases from 0x0A0 to at least 0x0DC. Found from the protocol around each:

| 4.0.5 | 5.3/6.5 | what |
|---|---|---|
| 0x0A0 | 0x09F | zclear (far-z value, once a frame) |
| 0x0A4 | 0x0A3 | finish (FIN3 spin) |
| 0x0B6 | 0x0B5 | pixel DMA (VDMA rows follow) |
| 0x0BE | 0x0BD | read done (mailbox ack) |
| 0x0D5 | 0x0D4 | two-sided lighting |
| 0x0DC | 0x0DB | IRIS GL lighting on/off |

Up to 0x09E (matrices, lighting loads 0x074-0x085, normal 0x035, clear 0x09E)
the numbers agree. What 4.0.5's 0x09F is is unknown; above 0x0DC nothing has
been seen yet. Modifier bits above 0x1FF are kept.

Detection: the kernel's microcode start writes the start argument to FIFO
word 0 on 4.0.5 and to PUC_DATA (0x1DF) on 5.3 and later; the HQ2 sets
`ucode_405` there. The microcode fingerprint also names the release
(`microcode-fingerprints.md`). The FIN3 pending counter in front of the FIFO
sees raw indices, so `is_fin3_token` keeps 0x0A4 as well.

Mapping more tokens: the dev-environment plan is GL state-test programs built
with IDO 4.1 in the guest, each call traced, diffed against 5.3/6.5.

Related gotchas met on the way:
- `--headless` unplugs the keyboard (commit 63f37f775): typed text reaches
  nothing. Put one back with `[[devices]] type = "keyboard" at = "keyboard"`;
  the PROM then uses the graphics console but still autoboots.
- 4Dwm places new windows interactively: press, drag, release
  (`ptr move`, then `ps2 mouse dx dy 1` steps, then button up).
- Keep GR2 traces of running demos to a few seconds (ideas: 4.4 GB in 90 s).
