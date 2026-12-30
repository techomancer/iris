# The RAD status ring must never be found full

**Symptom:** `ALERT: RAD thread held off for more than 32 mS`, in bursts, on an
O2 with a RAD card while its inputs are in use and the guest is busy.

**Cause:** the driver takes the done slots after the one it holds. When it
finds every other slot done it prints the alert, stops the status feed and
starts it again. The O2's ring is a 4 KB page: 32 slots, one a millisecond
(128 slots on machines with 16 KB pages). Measured worst lateness was 13 to
17 ms with a light load and 24 ms with a heavy one, so a longer stall gets there.

**Fix:** `Rad1::status_full`: when the slot two ahead is still done, the
completion is let go and the cursor stays. The driver then sees a gap, not a
full ring, and goes on in order. The card counts only done words it writes
itself, as a ring that was not cleared can hold anything.

**Limits:** real hardware does not do this. The guest is as late as it was, and
the positions it reads after a stall are up to that much older until the next
slot. `status_unread` in a perfetto trace still shows how late it is.

**Watching it:** with nothing using the card the feed is stopped (0x5c reads
0x1fffc) and two slots stay done: that is idle, not healthy.
