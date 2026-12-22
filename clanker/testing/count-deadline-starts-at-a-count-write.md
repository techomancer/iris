# A test's Count deadline starts at a Count write, not at `count_now`

Status: rule, 2026-12-22.

## Symptom

`an_interpreted_count_read_past_compare_takes_the_timer` failed once on the
ARM CI runner with "taken before Count reached Compare", and passed on the
other hosts. The emulator was right; the test was not.

## Cause

`count_now` is memoized on `hot.cycles`: until the next instruction it repeats
the last Count, however much host time has passed. The test had executed
nothing yet, so its `count_now() + 90_000` was 1 ms after the earlier Count
write, not after the call. It spawned a thread in between and read
`Instant::now()` last, so a spawn slower than its 100 us of slack made a
correct interrupt look early. A 500 us sleep before the `count_now` call
reproduced it every time.

## Rule

To time a deadline against the host clock, read `Instant::now()` first, then
write Count (which re-anchors it), then Compare. A host stall anywhere after
that can only make the interrupt later. Do thread spawns and other slow setup
before it.
