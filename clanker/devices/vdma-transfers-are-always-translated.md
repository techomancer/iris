# VDMA image transfers are always address-translated

**Do not gate a VDMA fast path on `!xlate`.** It would be dead code.

`MCdma()` in `irix/kern/io/vdma.c` — the only entry point IRIX uses for REX3
image up/download — sets `VDMA_C_XLATE` unconditionally. Both arms of its only
branch OR it in; just the interrupt-enable bit differs:

```c
if ((ena_int) && (ena_int != REX_BUG))
        VDMAREG (DMA_CTL) = VDMAREG(DMA_CTL) | VDMA_C_XLATE | VDMA_C_IE;
else
        VDMAREG (DMA_CTL) = (VDMAREG(DMA_CTL)|VDMA_C_XLATE )&~VDMA_C_IE;
```

`vdma_set_tlb()` exists precisely to populate the 4-entry µTLB before each
transfer — the whole apparatus only makes sense because translation is on.

## Who runs untranslated

Only two callers clear the bit:

| caller | why |
|---|---|
| `MCdma_desc()` (`vdma.c`, the `~VDMA_C_XLATE` write) | descriptor lists already carry physical addresses |
| PROM memory fill | runs before the MMU is up |

So untranslated VDMA is the *exception*: PROM-era memory clearing and the
descriptor path. Everything X11 does — every image upload, every readback — is
translated.

## Why this is easy to get wrong

The pre-split `dma_worker()` in `mc.rs` handled both with an inline
`if xlate { translate_addr(..) } else { mem_vaddr }` at each of its three access
sites, so nothing in the emulator source *says* which case dominates. Reading
only the emulator, "untranslated qword transfer" looks like the obvious fast
path to build. It never executes.

The answer is in `ignore/irix/irix/kern/io/vdma.c`, which is in the tree. Check
it before assuming what the guest does.

## Cost note

The generic byte engine used to call `translate_addr()` **per byte** — a µTLB
walk, a `giodma.state` lock acquisition and a PTE bus read for each of the 8
bytes in a qword. It now caches the translation per page for the transfer (the
`dma_gio32` pattern: the µTLB is loaded for the transfer and does not change
under it; a fault still faults on the first byte of its page). The other
engines translate once per page: `dma_page_runs` hands out pieces that never
cross a 4 KB boundary, and each is copied in one go (`read_bytes`,
`read_block`). Per byte, a line engine cost 15 ns/byte, so a 632x480 part of a
picture took 18 ms of DMA; per page it takes 0.8 ms (IRIX 6.5.22m, Indy, R4400,
2026-12-31, `log mc on`). The generic engine measured the same shape in a
unit harness (descending translated 256 KiB mem→gio, i3-4130): 7.69 ms before
the cache, 1.23 ms after (29.3 → 4.7 ns/byte; the remainder is the per-byte
bus transfers, which are the engine's definition).

## Test

`mc_vdma::tests::translated_qword_path_reads_through_the_page_table` builds a
real µTLB entry + page table and asserts the fast path resolves through it.
Verified non-vacuous: stubbing `dma_xlate()` to the identity fails it.
