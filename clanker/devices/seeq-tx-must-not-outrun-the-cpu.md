# The SEEQ must not finish a frame the CPU queued a few instructions earlier

Status: rule (2026-12-13). Fix: `TX_GAP_CYCLES` in `src/dev/seeq8003.rs`.

**Symptom.** IRIX 5.3 on the Indy freezes during NFS v3 writes (a 1 MB
`cp` to an NFS mount stops after a few hundred KB). The clock stops, telnet
and rsh connect but get nothing, the mouse is dead. The CPU loops in the
Ethernet start routine (5.3 kernel: about `0x880ca3fc..0x880ca408`):

    or   s0, t4, s4       ; s0 = desc->next | K1BASE
    lh   t6, 6(s0)
    bltzl t6, -3          ; while word 1 bit 15 (TXD) is set

Every transmit descriptor in the ring has TXD set, so the walk never ends.
IRIX 6.5 is not affected.

**Cause.** The 5.3 start routine queues a packet, sets EOX on its last
descriptor, clears EOX on the old last one, and then reads the TX channel's
ACTIVE bit. If the channel has stopped, it reads NBDP, walks forward over
descriptors with TXD, and restarts the channel at the first without. That
assumes the packet just queued is still unsent. The channel's NBDP is then
the first descriptor of that packet. On the wire that is always true: a
frame takes 51 us to 1.2 ms at 10 Mbit/s.

The emulated channel has no wire time. The enet thread reads frames as fast
as the host runs. If the CPU thread is held up between "clear the old EOX"
and "read ACTIVE" (host preemption, a lock), the channel can run past the
old end, send the new packet and stop at the new EOX. NBDP is then the
descriptor after it. Reclaimed descriptors keep a stale TXD (IRIX clears
only XIU and XIE, and sets EOX), so no descriptor in the ring is without TXD.

How it was confirmed, on a hung guest: `pdma status` showed ENET TX
inactive, with CRBDP equal to the EOX descriptor the hung call had just
queued (its `s1`) and NBDP = that descriptor's next. Clearing bit 15 at
`s1+6` with `write_memory` unsticks it until the next time.

**Rule / fix.** A transmit frame does not start until the CPU's cycle
counter (`CyclesPtr::get`, wired with `Seeq8003::set_cpu_cycles`) has moved
`TX_GAP_CYCLES` (5,000) since the previous frame ended. With `idle-pause`,
a parked CPU opens the gap. The counter stops while the CPU thread is not
running, so the packet queued before the ACTIVE read cannot finish before
that read. After the fix, 100 MB of NFS v3 writes from 5.3 went through
with no hang (before: a hang in the first 500 KB).

Do not swap the counter for host time (the machine clock or `Instant`): host
time keeps moving while the CPU thread is preempted, which is the case the
gap is for.
