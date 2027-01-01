# midisynth plays a note 29 ms late while others sound; a shorter queue costs gaps on a busy host

Status: measured 2026-12-31 on an emulated Octane (two R12000, IRIX 6.5.30, RAD AES output).

From a note's arrival at the emulated serial port to the first change in the sound that leaves the
card, over a quiet held chord, and the gaps in a held chord beside 8 to 32 host programs that only
compute (M2 Pro, 12 cores):

| `processLength` / `stereoQueueSize` | delay | gaps, and for how long it was listened to |
|---|---|---|
| 256 / 1024 (default) | 28 to 29 ms | 4 in 540 s |
| 128 / 768 | 21 to 22 ms | none in 163 s |
| 256 / 768 | 22 ms | none in 56 s |
| 128 / 640 | 19 ms | none in 28 s |
| 128 / 512 | 15 to 16 ms | 79 in 299 s, the longest 11 ms |
| 128 / 448, 384, 256, 128 | 27 to 28 ms | |

- The gaps come in phases, whatever the number of programs: 78 of the 79 fell into seven minutes, in
  which the default, in turn with 512, had none. Half an hour later 512 had none either, beside 32
  programs. What the Mac did in those minutes is not known. Compare settings in turn, in one session.
- After silence every setting plays a note in 2.6 to 3.0 ms: the queue is empty then. Measure over a
  held, quiet chord, or all look equally good.
- **A queue below 512 is ignored without a word**, and the default stays. It is not "as small as
  possible", it is as slow as before.
- The settings are X resources, one per line, in `$HOME/midisynth.startup`:
  `midisynth*processLength: 128`.
- After a program change the instrument takes 150 to 300 ms to load. Notes in that time are lost,
  which looks like a broken connection in a test that sends both together.
- What follows the card is IRIS's own: the host stream's reserve (`prebuf_ms`) and the device.
