# The resampler FIR runs four partial sums; exact phases skip the interpolation

Status: current (2027-01-01), branch `perf/audio-pass-clanker-opts`, in
`iris-audio/src/resample.rs` (the crate keeps its own tree; this note is the
IRIS-side pointer).

The rate converter's inner loop was one dependent FMA chain per channel —
48 sequential `acc += x[k] * coef[k]` at FMA latency each — plus a
48-tap coefficient interpolation (sub+mul+add per tap) on every output
frame, and a `% TAPS` division-equivalent in `push` per input frame.
Measured stereo 44.1k→48k at ~70 ns/output frame on an i3-4130 (scalar
chains, no autovectorisation of the reduction).

Now:

- The FIR accumulates into four partial sums (taps 0-3, 4-7, ...), which
  overlap and let the compiler widen the work. Reassociation changes
  rounding at ~1e-7 relative — orders below the test tolerances
  (amplitude/RMS/steady-level checks) and below the filter's own ripple.
- When the phase lands exactly on a kernel row (`t == 0`, every frame at
  an integer ratio such as 96k→48k), the interpolated coefficients are
  the row itself (`a + (b-a)*0 == a` for finite coefficients), so copy
  instead of interpolating. Bit-exact.
- `push` wraps with a branch instead of `% TAPS` (48 is not a power of
  two; the modulo is a division).

Measured (release, same harness, stereo 44.1k→48k, 480k frames):
~70 → ~61 ns/output frame. The remaining cost is the FIR itself plus the
per-frame coefficient interpolation at non-exact phases, which is the
filter's design.

Audited and left alone: HAL2's pace tick (250 µs, bulk-reading its PBUS
channel would need width-16 support in HPC3's bulk path for ~0.2% of a
core, against the packed-sample layout's correctness risk), MACE/ICE1724
drains (already bulk/paced), and the stream renderer's equal-rate
`copy_frames` path (only reached with clock-following off).
