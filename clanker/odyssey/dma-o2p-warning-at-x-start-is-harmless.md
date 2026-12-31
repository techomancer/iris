# "odsy board 0: dma: o2p:2 csv:0x2" when X starts is harmless

Status: observed on IRIX 6.5.30, 2026-12-31.

**Symptom.** A second or two after `odsyKernInit: attaching`, the kernel logs
`WARNING: odsy board 0: dma: o2p:2 csv:0x2`. Seen in about 1 of 15 X starts that
followed an earlier X server (a restart, or X started again), never on a cold
start. The numbers are always these.

**Cause.** The driver's softsync interrupt serves buffer swaps and DMA fences
alike, and each one runs the driver's DMA wakeup path. That compares the fence mark in host
memory with its count of transfers. At X start the mark is still `0xffff`; the
driver then assumes "the last one plus one", which gives 2 of 2 with one
transfer under way. It logs this and returns; the transfer's own interrupt
follows and is handled as usual.

**Rule.** Nothing to fix. The fence writes its mark before it raises the
interrupt (`Board::fence`); keep that order, or a waiting program sleeps until
the driver's 15 s limit ("DMAWAIT timeout", which would be a real fault).
