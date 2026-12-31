# Do not start test machines with `taskpolicy -c utility`

Status: measured 2026-12-31, macOS 27, M2 Pro.

**Symptom.** Test Octanes under `taskpolicy -c utility` now and then took 30 to
40 s from the start of `xdm` to a running X server, instead of 2 to 9 s. Two
separate machines did it in the same second. Nothing was logged in the guest.

**Cause** (inferred from the timing, not traced). The utility class also lowers the disk tier. While another program
reads or writes, macOS spaces out a utility process's disk accesses
(`sysctl debug.lowpri_throttle_tier2_io_period_ssd_msecs`: 15 ms each), and
starting X reads its program from disk in many small pieces.

**Rule.** Use `nice` alone to keep test machines out of the way: 10 of 10 restarts
had X up in time. `taskpolicy` is fine for builds. The app itself is not affected:
it holds an activity while a machine runs (`keep_awake`), so no App Nap.
