# VDMA with 8-byte PTEs: the first word is the PTE, and a µTLB entry maps 2 MB

Status: rule (2026-12-01). `mc_vdma.rs` `dma_xlate_walk`.

Symptom: IRIX 4.0.5H GR2 pixel DMA translated to the wrong pages or missed
the µTLB with the 4-byte layout. 4.0.5 is
the only IRIX seen setting DMA_CTL bit 0 (8-byte PTEs).

Rule: each µTLB entry points at one 4 KB page of PTEs. With 4-byte PTEs that
maps 4 MB (tag vaddr[31:22]); with 8-byte PTEs 2 MB (tag vaddr[31:21]), and
4.0.5 fills the four entries 2 MB apart. The hardware PTE is the first word of
the 8-byte entry (the kernel's own lookup reads that word; the second word is
software state, e.g. 0x1be0), so both sizes read 32 bits at
`pte_base + vpn_lo * size`.
