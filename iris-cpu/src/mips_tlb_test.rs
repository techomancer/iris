#[cfg(test)]
mod tests {
    use super::*;
    use crate::mips_tlb::*;
    use crate::mips_exec::CacheAttr;

    /// Region 3 base for the overlap tests below.
    const BASE: u64 = 0xc000_0000_0000_0000;

    fn entry(mask: u64, hi: u64, lo: [u64; 2]) -> TlbEntry {
        let mut e = TlbEntry::new();
        (e.page_mask, e.entry_hi, e.entry_lo) = (mask, hi, lo);
        e
    }

    /// CPU 1 of a two-processor Tezro: the firmware flushes the TLB with 64
    /// invalid entries on the kernel's page number, then the kernel writes the
    /// valid global 16 MiB entry over them. With the rule the valid entry
    /// answers; without it an invalid duplicate does. A removed entry reads back
    /// as unwritten with its PageMask.
    /// Fix: overlapping writes.
    #[test]
    fn a_write_invalidates_the_entries_it_overlaps() {
        std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let va = BASE + 0x1234;
            let build = |on: bool| {
                let mut tlb = MipsTlb::new(64);
                tlb.set_conflict_invalidation(on);
                for index in (2..64).rev() {
                    tlb.write(index, entry(0x1fe000, BASE, [0; 2]));
                }
                tlb.write(1, entry(0x1ffe000, BASE | 0x1000, [(0x40 << 6) | (5 << 3) | 0x7; 2]));
                // A later write elsewhere; unfixed, it left an invalid duplicate answering.
                tlb.write(0, entry(0x6000, 0xc000_0fff_ffff_9000, [1, 0x2e42f]));
                tlb
            };
            assert!(matches!(build(false).translate::<1>(va, 0, AccessType::Fetch), TlbResult::Invalid { .. }));
            let mut tlb = build(true);
            assert!(tlb.take_write_conflict());
            match tlb.translate::<1>(va, 0, AccessType::Fetch) {
                TlbResult::Hit { phys_addr, .. } => assert_eq!(phys_addr, 0x1234),
                other => panic!("expected the valid entry to answer, got {other:?}"),
            }
            let gone = tlb.read(2);
            assert_eq!((gone.entry_hi, gone.entry_lo, gone.page_mask), (0, [0; 2], 0x1fe000));
        }).unwrap().join().unwrap();
    }

    /// The probe's way through the map answers as comparing every entry does,
    /// with duplicates, large and odd pages, global entries and both address
    /// sizes, from a fresh TLB on.
    #[test]
    fn a_probe_by_the_map_matches_a_walk_of_every_entry() {
        std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let mut seed = 0x0dd_ba11_cafe_f00du64;
            let mut rnd = |n: u64| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 16) % n
            };
            for (n, clears, odd) in [(48, false, false), (64, true, false), (64, false, false), (48, false, true)] {
                let mut tlb = MipsTlb::new(n);
                tlb.set_conflict_invalidation(clears);
                let mut hits = 0;
                for _ in 0..20_000 {
                    let top = [0, 0, 0xffff_ffff_c000_0000, BASE, 0x0000_00ff_0000_0000][rnd(5) as usize];
                    let page = top | rnd(24) << 13;
                    if rnd(3) == 0 {
                        let mask = if odd && rnd(9) == 0 { 0xa000 } else { [0, 0, 0, 0x6000, 0x1e000][rnd(5) as usize] };
                        let g = (rnd(4) == 0) as u64;
                        let lo = (rnd(4096) << 6) | 0x1e | g;
                        tlb.write(rnd(n as u64) as usize, entry(mask, page | rnd(3), [lo; 2]));
                    }
                    let (asid, wide) = (rnd(3) as u8, rnd(2) == 0);
                    let found = tlb.probe(page, asid, wide);
                    assert_eq!(found, tlb.probe_all(page, asid, wide), "{page:#x} asid {asid} wide {wide}");
                    hits += (found & 0x8000_0000 == 0) as u32;
                }
                assert!((1000..19_000).contains(&hits), "{hits} hits");
            }
        }).unwrap().join().unwrap();
    }

    /// The rule reaches the wired entries (the low indexes the kernel
    /// reserves): a new entry over a wired one removes the wired one.
    #[test]
    fn a_write_invalidates_wired_entries_too() {
        std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let va = BASE + 0x2345;
            let lo = |pfn: u64| [(pfn << 6) | (5 << 3) | 0x7; 2];
            let run = |on: bool| {
                let mut tlb = MipsTlb::new(64);
                tlb.set_conflict_invalidation(on);
                tlb.write(0, entry(0, BASE | 0x2000, lo(0x10)));
                tlb.write(40, entry(0, BASE | 0x2000, lo(0x20)));
                tlb
            };
            let on = run(true);
            assert!(on.read(0).entry_hi == 0 && on.read(0).entry_lo == [0; 2], "wired entry 0 is gone");
            assert_eq!(on.read(40).entry_hi, BASE | 0x2000);
            let mut on = on;
            assert!(on.take_write_conflict());
            match on.translate::<1>(va, 0, AccessType::Read) {
                TlbResult::Hit { phys_addr, .. } => assert_eq!(phys_addr, (0x20 << 12) | 0x345),
                other => panic!("expected the new entry to answer, got {other:?}"),
            }
            let off = run(false);
            assert_eq!(off.read(0).entry_hi, BASE | 0x2000, "without the rule the wired entry stays");
        }).unwrap().join().unwrap();
    }

    /// TLBR of an invalidated entry still loads its PageMask. The kernel
    /// reads a wired sentinel back and reuses PageMask for its next write; a
    /// zeroed mask makes that write 4 KiB.
    #[test]
    fn an_invalidated_entry_keeps_its_page_mask() {
        std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let mut tlb = MipsTlb::new(64);
            tlb.set_conflict_invalidation(true);
            tlb.write(3, entry(0x1fe000, BASE, [0x7; 2]));
            tlb.write(9, entry(0x1ffe000, BASE, [0x7; 2]));
            let gone = tlb.read(3);
            assert_eq!(gone.page_mask, 0x1fe000);
            assert_eq!(gone.entry_hi, 0);
            assert_eq!(gone.entry_lo, [0; 2]);
            assert_eq!(tlb.read(9).page_mask, 0x1ffe000);
        }).unwrap().join().unwrap();
    }

    /// Entries that cannot match together are left alone: a different ASID
    /// when neither is global, and a page number that differs above the
    /// wider mask.
    #[test]
    fn entries_that_cannot_match_together_are_kept() {
        std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let mut tlb = MipsTlb::new(64);
            tlb.set_conflict_invalidation(true);
            tlb.write(3, entry(0, BASE | 0x4000 | 1, [0x6; 2])); // ASID 1, not global
            tlb.write(4, entry(0, BASE | 0x4000 | 2, [0x6; 2])); // ASID 2
            tlb.write(5, entry(0, BASE | 0x8000 | 1, [0x6; 2])); // other page
            assert!(!tlb.take_write_conflict());
            for i in [3, 4, 5] {
                assert_ne!(tlb.read(i).entry_hi, 0, "entry {i} stays");
            }
            // A global entry over that page does match both ASIDs.
            tlb.write(6, entry(0, BASE | 0x4000 | 0x1000, [0x7; 2])); // global
            assert!(tlb.take_write_conflict());
            assert_eq!(tlb.read(3).entry_hi, 0);
            assert_eq!(tlb.read(4).entry_hi, 0);
            assert_ne!(tlb.read(5).entry_hi, 0);
        }).unwrap().join().unwrap();
    }

    /// The overlap rule written out directly: what a write must remove.
    fn overlaps(new: &TlbEntry, other: &TlbEntry) -> bool {
        if !(new.is_global() || other.is_global() || new.asid() == other.asid()) {
            return false;
        }
        let both = new.page_mask | other.page_mask | 0x1FFF;
        (new.entry_hi ^ other.entry_hi) & !both & 0xC000_00FF_FFFF_E000 == 0
    }

    /// Random writes against a plain list that applies the rule by comparing
    /// every pair. The lookup map is how a write finds out it overlaps
    /// nothing, so the TLB must agree with the list after every write, with
    /// regular page masks and with masks that are not a run of ones.
    #[test]
    fn writes_remove_exactly_the_overlapped_entries() {
        std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            for masks in [&[0u64, 0x6000, 0x1e000, 0x7e000, 0x1fe000, 0x7fe000, 0x1ffe000][..],
                          &[0u64, 0x6000, 0x2000, 0xa000, 0x1fe000, 0x1ffe000][..]] {
                let mut rng = 0x9e37_79b9_7f4a_7c15u64;
                let mut next = move || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
                let mut tlb = MipsTlb::new(64);
                tlb.set_conflict_invalidation(true);
                let mut model: Vec<Option<TlbEntry>> = vec![None; 64];
                for _ in 0..4000 {
                    let index = (next() % 64) as usize;
                    let mask = masks[(next() % masks.len() as u64) as usize];
                    let region = if next() % 4 == 0 { 0x8000_0000_0000_0000 } else { BASE };
                    // Few page numbers, so that writes collide often.
                    let page = (next() % 24) << 13;
                    let asid = next() % 3;
                    let global = if next() % 3 == 0 { 0x1000 } else { 0 };
                    let new = entry(mask, region | page | global | asid, [(next() % 8) << 1; 2]);
                    let mut expect_conflict = false;
                    for (i, slot) in model.iter_mut().enumerate() {
                        if i != index && slot.as_ref().is_some_and(|o| overlaps(&new, o)) {
                            let mut gone = TlbEntry::new();
                            gone.page_mask = slot.as_ref().unwrap().page_mask;
                            *slot = Some(gone);
                            expect_conflict = true;
                        }
                    }
                    model[index] = Some(new);
                    tlb.write(index, new);
                    assert_eq!(tlb.take_write_conflict(), expect_conflict);
                    for (i, slot) in model.iter().enumerate() {
                        let got = tlb.read(i);
                        let want = slot.unwrap_or_else(TlbEntry::new);
                        assert_eq!((got.entry_hi, got.entry_lo, got.page_mask),
                                   (want.entry_hi, want.entry_lo, want.page_mask), "entry {i}");
                    }
                }
            }
        }).unwrap().join().unwrap();
    }

    #[test]
    fn test_tlb_entry_flags() {
        let mut entry = TlbEntry::new();

        // Test invalid entry
        assert!(!entry.is_valid_even());
        assert!(!entry.is_valid_odd());
        assert!(!entry.is_global());

        // Set valid bit on even page
        entry.entry_lo[0] = 0x2; // V bit
        assert!(entry.is_valid_even());
        assert!(!entry.is_valid_odd());

        // Set valid bit on odd page
        entry.entry_lo[1] = 0x2; // V bit
        assert!(entry.is_valid_odd());

        // Set global bit (stored in EntryHi bit 12 per MIPS R4000 spec)
        entry.entry_hi = 0x1000; // G bit in bit 12
        assert!(entry.is_global());
    }

    #[test]
    fn test_tlb_entry_asid_vpn() {
        let mut entry = TlbEntry::new();

        // Set ASID to 42
        entry.entry_hi = 42;
        assert_eq!(entry.asid(), 42);

        // Set VPN2 to 0x1234
        entry.entry_hi = (0x1234 << 13) | 42;
        assert_eq!(entry.vpn2(), 0x1234);
        assert_eq!(entry.asid(), 42);
    }

    #[test]
    fn test_passthrough_tlb() {
        let mut tlb = PassthroughTlb::new(0x20000000); // 512MB

        // Test identity mapping for low addresses
        match tlb.translate::<0>(0x1000, 0, AccessType::Read) {
            TlbResult::Hit { phys_addr, cache_attr, dirty, .. } => {
                assert_eq!(phys_addr, 0x1000);
                assert_eq!(cache_attr, CacheAttr::Uncached);
                assert!(dirty);
            }
            _ => panic!("Expected TLB hit for low address"),
        }

        // Test identity mapping at upper boundary
        match tlb.translate::<0>(0x1FFFFFFF, 0, AccessType::Read) {
            TlbResult::Hit { phys_addr, cache_attr, dirty, .. } => {
                assert_eq!(phys_addr, 0x1FFFFFFF);
                assert_eq!(cache_attr, CacheAttr::Uncached);
                assert!(dirty);
            }
            _ => panic!("Expected TLB hit for address at 512MB boundary"),
        }

        // Test TLB miss for addresses beyond 512MB
        match tlb.translate::<0>(0x20000000, 0, AccessType::Read) {
            TlbResult::Miss { vpn2 } => {
                assert_eq!(vpn2, 0x20000000 >> 13); // VPN2 should be address >> 13
            }
            _ => panic!("Expected TLB miss for address beyond 512MB"),
        }

        // Test probe always returns not found
        assert_eq!(tlb.probe(0x1000, 0, false), 0x80000000);
    }

    #[test]
    fn test_real_tlb_translation() {
        let mut tlb = MipsTlb::new(TLB_NUM_ENTRIES);
        let asid = 10;

        // Setup a TLB entry
        // VPN2: 0x100 (Virtual Address 0x00200000)
        // PageMask: 0 (4KB)
        // ASID: 10
        let mut entry = TlbEntry::new();
        entry.page_mask = 0;
        entry.entry_hi = (0x100 << 13) | (asid as u64);

        // Even Page (Lo0): PFN 0x50, Cacheable, Dirty, Valid
        // Maps 0x00200000 -> 0x00050000
        entry.entry_lo[0] = (0x50 << 6) | (3 << 3) | (1 << 2) | (1 << 1);

        // Odd Page (Lo1): PFN 0x51, Uncached, Not Dirty, Valid
        // Maps 0x00201000 -> 0x00051000
        entry.entry_lo[1] = (0x51 << 6) | (2 << 3) | (0 << 2) | (1 << 1);

        // Write to index 5
        tlb.write(5, entry);

        // Test 1: Even page translation
        let va_even = 0x00200000;
        match tlb.translate::<0>(va_even, asid, AccessType::Read) {
            TlbResult::Hit { phys_addr, cache_attr, dirty, .. } => {
                assert_eq!(phys_addr, 0x50000);
                assert_eq!(cache_attr, CacheAttr::Cacheable);
                assert!(dirty);
            }
            res => panic!("Expected Hit for even page, got {:?}", res),
        }

        // Test 2: Odd page translation
        let va_odd = 0x00201000;
        match tlb.translate::<0>(va_odd, asid, AccessType::Read) {
            TlbResult::Hit { phys_addr, cache_attr, dirty, .. } => {
                assert_eq!(phys_addr, 0x51000);
                assert_eq!(cache_attr, CacheAttr::Uncached);
                assert!(!dirty);
            }
            res => panic!("Expected Hit for odd page, got {:?}", res),
        }

        // Test 3: TLB Miss (Unmapped address)
        let va_miss = 0x00300000;
        match tlb.translate::<0>(va_miss, asid, AccessType::Read) {
            TlbResult::Miss { vpn2 } => {
                assert_eq!(vpn2, va_miss >> 13);
            }
            res => panic!("Expected Miss for unmapped address, got {:?}", res),
        }

        // Test 4: TLB Miss (Wrong ASID)
        match tlb.translate::<0>(va_even, asid + 1, AccessType::Read) {
            TlbResult::Miss { vpn2 } => {
                assert_eq!(vpn2, va_even >> 13);
            }
            res => panic!("Expected Miss for wrong ASID, got {:?}", res),
        }
    }

    #[test]
    fn test_real_tlb_global_page() {
        let mut tlb = MipsTlb::new(TLB_NUM_ENTRIES);
        let entry_asid = 10;
        let request_asid = 20; // Different ASID

        // Setup a Global TLB entry
        // VPN2: 0x200 (Virtual Address 0x00400000)
        // Per MIPS R4000 spec: G bit is stored in EntryHi bit 12 in TLB entries
        let mut entry = TlbEntry::new();
        entry.page_mask = 0;
        entry.entry_hi = (0x200 << 13) | (entry_asid as u64) | 0x1000; // G bit in bit 12

        // Even Page (Lo0): PFN 0x60, Cacheable, Dirty, Valid
        // Maps 0x00400000 -> 0x00060000
        entry.entry_lo[0] = (0x60 << 6) | (3 << 3) | (1 << 2) | (1 << 1);

        // Odd Page (Lo1): PFN 0x61, Cacheable, Dirty, Valid
        // Maps 0x00401000 -> 0x00061000
        entry.entry_lo[1] = (0x61 << 6) | (3 << 3) | (1 << 2) | (1 << 1);

        // Write to index 10
        tlb.write(10, entry);

        // Test: Translation should succeed despite ASID mismatch because it is Global
        let va = 0x00400000;
        match tlb.translate::<0>(va, request_asid, AccessType::Read) {
            TlbResult::Hit { phys_addr, .. } => {
                assert_eq!(phys_addr, 0x60000);
            }
            res => panic!("Expected Hit for global page with different ASID, got {:?}", res),
        }
    }

    #[test]
    fn test_tlb_entry_region_field() {
        let mut entry = TlbEntry::new();

        // Test region field extraction (64-bit mode)
        // Set R=2 (bits 63:62), VPN2=0x1234 (bits 39:13), ASID=42 (bits 7:0)
        entry.entry_hi = (2u64 << 62) | (0x1234 << 13) | 42;
        assert_eq!(entry.region(), 2);
        assert_eq!(entry.vpn2(), 0x1234);
        assert_eq!(entry.asid(), 42);

        // Test R=3
        entry.entry_hi = (3u64 << 62) | (0x5678 << 13) | 10;
        assert_eq!(entry.region(), 3);
        assert_eq!(entry.vpn2(), 0x5678);
        assert_eq!(entry.asid(), 10);
    }

    #[test]
    fn test_tlb_entry_field_masking() {
        let mut entry = TlbEntry::new();

        // Test EntryLo PFN is 24 bits (bits 29:6)
        // Set PFN to max value (0xFFFFFF), C=3, D=1, V=1, G=1
        entry.entry_lo[0] = (0xFFFFFF << 6) | (3 << 3) | 0x7;
        assert_eq!(entry.entry_lo[0] & 0x3FFFFFFF, entry.entry_lo[0]);

        // Verify PFN extraction
        let pfn = (entry.entry_lo[0] >> 6) & 0xFFFFFF;
        assert_eq!(pfn, 0xFFFFFF);

        // Test PageMask is only bits 24:13
        entry.page_mask = 0xFFFFFFFF_FFFFFFFF;
        assert_eq!(entry.page_mask & 0x01FFE000, 0x01FFE000);
    }

    #[test]
    fn test_tlb_32bit_vs_64bit_mode() {
        let mut tlb = MipsTlb::new(TLB_NUM_ENTRIES);
        let asid = 10;

        // Setup a TLB entry with 64-bit EntryHi
        // R=2 (bits 63:62), VPN2=0x100 (bits 39:13), ASID=10
        let mut entry = TlbEntry::new();
        entry.page_mask = 0;
        entry.entry_hi = (2u64 << 62) | (0x100 << 13) | (asid as u64);
        entry.entry_lo[0] = (0x50 << 6) | (3 << 3) | 0x6; // PFN 0x50, Cacheable, Dirty, Valid
        entry.entry_lo[1] = (0x51 << 6) | (2 << 3) | 0x2; // PFN 0x51, Uncached, Valid

        tlb.write(5, entry);

        // Test 32-bit mode translation - should match on bits 31:13 only
        let va_32bit = 0x00200000; // VPN2=0x100 in bits 31:13
        match tlb.translate::<0>(va_32bit, asid, AccessType::Read) {
            TlbResult::Hit { phys_addr, .. } => {
                assert_eq!(phys_addr, 0x50000);
            }
            res => panic!("Expected Hit in 32-bit mode, got {:?}", res),
        }

        // Test 64-bit mode translation - should match R field and extended VPN2
        let va_64bit = (2u64 << 62) | 0x00200000; // R=2, VPN2=0x100
        match tlb.translate::<1>(va_64bit, asid, AccessType::Read) {
            TlbResult::Hit { phys_addr, .. } => {
                assert_eq!(phys_addr, 0x50000);
            }
            res => panic!("Expected Hit in 64-bit mode, got {:?}", res),
        }

        // Test 64-bit mode with wrong R field - should miss
        let va_wrong_r = (1u64 << 62) | 0x00200000; // R=1 instead of R=2
        match tlb.translate::<1>(va_wrong_r, asid, AccessType::Read) {
            TlbResult::Miss { .. } => {
                // Expected - R field doesn't match
            }
            res => panic!("Expected Miss for wrong R field, got {:?}", res),
        }
    }

    /// An R10000 entry's uncached attribute reaches the bus with an uncached
    /// reference, in XKPHYS's bits 58:57: the Onyx2's IRIX maps the
    /// InfiniteReality command page uncached accelerated with attribute 1 (I/O),
    /// and without it the pipe's commands went to node memory. A cached page
    /// leaves the attribute behind.
    #[test]
    fn an_uncached_entry_carries_its_uncached_attribute() {
        let mut tlb = MipsTlb::new(TLB_NUM_ENTRIES);
        let page = 0x0000_0000_08c1_0000u64;
        let mut entry = TlbEntry::new();
        entry.entry_hi = (3u64 << 62) | 0x0202_0000 | (1 << 12);
        entry.entry_lo[0] = (1u64 << 62) | (page >> 6) | (7 << 3) | 0x7;
        entry.entry_lo[1] = (1u64 << 62) | ((page + 0x1000) >> 6) | (3 << 3) | 0x7;
        tlb.write(3, entry);

        let pa = |va: u64, tlb: &mut MipsTlb| match tlb.translate::<1>(va, 0, AccessType::Write) {
            TlbResult::Hit { phys_addr, .. } => phys_addr,
            res => panic!("expected a hit at {va:#x}, got {res:?}"),
        };
        let va = 0xc000_0000_0202_0000;
        assert_eq!(pa(va + 8, &mut tlb), (1 << 57) | page | 8, "uncached accelerated");
        assert_eq!(pa(va + 0x1008, &mut tlb), page + 0x1008, "cached");

        // Plain uncached carries the attribute too, all of its values.
        entry.entry_lo[0] = (3u64 << 62) | (page >> 6) | (2 << 3) | 0x7;
        entry.entry_lo[1] = (2u64 << 62) | ((page + 0x1000) >> 6) | (2 << 3) | 0x7;
        tlb.write(3, entry);
        assert_eq!(pa(va + 8, &mut tlb), (3 << 57) | page | 8, "uncached, attribute 3");
        assert_eq!(pa(va + 0x1008, &mut tlb), (2 << 57) | (page + 0x1008), "uncached, attribute 2");
    }

    #[test]
    fn test_tlb_probe_32bit_vs_64bit() {
        let mut tlb = MipsTlb::new(TLB_NUM_ENTRIES);
        let asid = 10;

        // Setup a TLB entry with 64-bit EntryHi
        // R=2 (bits 63:62), VPN2=0x100 (bits 39:13), ASID=10
        let mut entry = TlbEntry::new();
        entry.page_mask = 0;
        entry.entry_hi = (2u64 << 62) | (0x100 << 13) | (asid as u64);
        entry.entry_lo[0] = (0x50 << 6) | (3 << 3) | 0x6;

        tlb.write(5, entry);

        // Test 32-bit mode probe - should match on bits 31:13 only
        let va_32bit = 0x00200000; // VPN2=0x100 in bits 31:13
        let result = tlb.probe(va_32bit, asid, false);
        assert_eq!(result, 5, "Expected probe to find entry at index 5 in 32-bit mode");

        // Test 64-bit mode probe - should match R field and extended VPN2
        let va_64bit = (2u64 << 62) | 0x00200000; // R=2, VPN2=0x100
        let result = tlb.probe(va_64bit, asid, true);
        assert_eq!(result, 5, "Expected probe to find entry at index 5 in 64-bit mode");

        // Test 64-bit mode probe with wrong R field - should miss
        let va_wrong_r = (1u64 << 62) | 0x00200000; // R=1 instead of R=2
        let result = tlb.probe(va_wrong_r, asid, true);
        assert_eq!(result & 0x80000000, 0x80000000, "Expected probe to miss with wrong R field");
    }

    /// Phase 1.7 round-trip: a fresh TLB loaded from a captured save_state must
    /// re-serialize byte-identically. Catches load_state forgetting a field
    /// that save_state writes.
    #[test]
    fn save_load_round_trip() {
        // MipsTlb contains a 512KB vmap array; two instances exceed the default
        // test thread stack (8KB on Linux), so run the body in a larger thread.
        std::thread::Builder::new()
            .stack_size(4 * 1024 * 1024)
            .spawn(|| {
                let mut src = MipsTlb::new(TLB_NUM_ENTRIES);
                for (slot, vpn2) in [(0usize, 0x100u64), (5, 0x800), (17, 0x4000), (47, 0xffff)].iter().copied() {
                    let mut e = TlbEntry::new();
                    e.page_mask = (slot as u64) << 13;
                    e.entry_hi  = (2u64 << 62) | (vpn2 << 13) | (slot as u64 & 0xff);
                    e.entry_lo[0] = ((slot as u64) << 6) | (3 << 3) | 0x6;
                    e.entry_lo[1] = ((slot as u64 + 1) << 6) | (3 << 3) | 0x6;
                    src.write(slot, e);
                }
                let v1 = src.save_state();

                let mut dst = MipsTlb::new(TLB_NUM_ENTRIES);
                dst.load_state(&v1).expect("load_state");
                let v2 = dst.save_state();

                assert_eq!(v1, v2, "MipsTlb save_state mismatch after load_state round-trip");
            })
            .expect("spawn")
            .join()
            .expect("thread panicked");
    }

    #[cfg(feature = "tlbcheck")]
    #[test]
    fn tlbcheck_clean_tlb_passes() {
        std::thread::Builder::new()
            .stack_size(4 * 1024 * 1024)
            .spawn(|| {
                let mut tlb = MipsTlb::new(TLB_NUM_ENTRIES);
                for slot in 0..TLB_NUM_ENTRIES {
                    let mut e = TlbEntry::new();
                    e.entry_hi = ((slot as u64) << 13) | 3; // distinct VPN2 per slot, ASID=3
                    e.entry_lo[0] = (0x100 << 6) | (3 << 3) | 0x6; // V|D
                    e.entry_lo[1] = (0x101 << 6) | (3 << 3) | 0x6;
                    tlb.write(slot, e);
                }
                let violations = tlb.find_consistency_violations();
                assert!(violations.is_empty(), "expected no violations on a clean TLB, got: {:?}", violations);
            })
            .expect("spawn")
            .join()
            .expect("thread panicked");
    }

    #[cfg(feature = "tlbcheck")]
    #[test]
    fn tlbcheck_detects_duplicate_entries() {
        std::thread::Builder::new()
            .stack_size(4 * 1024 * 1024)
            .spawn(|| {
                let mut tlb = MipsTlb::new(TLB_NUM_ENTRIES);
                let mut e = TlbEntry::new();
                e.entry_hi = (0x100u64 << 13) | 3; // ASID=3
                e.entry_lo[0] = (0x50 << 6) | (3 << 3) | 0x6;
                e.entry_lo[1] = (0x51 << 6) | (3 << 3) | 0x6;
                tlb.write(1, e);
                tlb.write(2, e); // same VPN2+ASID written to a second slot
                let violations = tlb.find_consistency_violations();
                assert!(
                    violations.iter().any(|v| v.contains("duplicate/overlapping entries 1 and 2")),
                    "expected a duplicate-entry violation, got: {:?}", violations
                );
            })
            .expect("spawn")
            .join()
            .expect("thread panicked");
    }

    #[cfg(feature = "tlbcheck")]
    #[test]
    fn tlbcheck_detects_corrupted_mru() {
        std::thread::Builder::new()
            .stack_size(4 * 1024 * 1024)
            .spawn(|| {
                let mut tlb = MipsTlb::new(TLB_NUM_ENTRIES);
                // Break list 0 (Fetch): point slot 0's successor at itself,
                // forming a cycle that drops the rest of the list.
                tlb.mru_next[0][0] = 0;
                let violations = tlb.find_consistency_violations();
                assert!(
                    violations.iter().any(|v| v.contains("MRU list 0") && v.contains("cycle")),
                    "expected an MRU cycle violation, got: {:?}", violations
                );
            })
            .expect("spawn")
            .join()
            .expect("thread panicked");
    }

    #[cfg(all(feature = "tlbcheck", feature = "tlbvmap"))]
    #[test]
    fn tlbcheck_detects_corrupted_vmap() {
        std::thread::Builder::new()
            .stack_size(4 * 1024 * 1024)
            .spawn(|| {
                let mut tlb = MipsTlb::new(TLB_NUM_ENTRIES);
                let mut e = TlbEntry::new();
                e.entry_hi = (0x200u64 << 13) | 3;
                e.entry_lo[0] = (0x50 << 6) | (3 << 3) | 0x6;
                tlb.write(4, e);
                // Corrupt the vmap slot for this VPN2 to point at the wrong entry.
                tlb.vmap[0x200] = 9;
                let violations = tlb.find_consistency_violations();
                assert!(
                    violations.iter().any(|v| v.contains("vmap[00200]")),
                    "expected a vmap-mismatch violation, got: {:?}", violations
                );
            })
            .expect("spawn")
            .join()
            .expect("thread panicked");
    }

    // Regression test for a false positive found live during early PROM boot:
    // a "clear all TLB entries" loop that writes indices 0..N-1 (V=0, whatever
    // stale EntryHi happens to be sitting around) but never touches the last
    // index leaves that slot holding TlbEntry::new()'s all-zero default,
    // which "covers" VPN2=0 by coincidence — but was never vmap_fill()'d, so
    // it has no real vmap claim. Before `written` tracking was added, check 4
    // treated it as owning vmap[0] anyway and flagged a phantom mismatch.
    #[cfg(all(feature = "tlbcheck", feature = "tlbvmap"))]
    #[test]
    fn tlbcheck_untouched_entry_is_not_a_vmap_owner() {
        std::thread::Builder::new()
            .stack_size(4 * 1024 * 1024)
            .spawn(|| {
                let mut tlb = MipsTlb::new(TLB_NUM_ENTRIES);
                // Simulate PROM's clear loop: write indices 0..TLB_NUM_ENTRIES-1
                // with a fixed, unrelated VPN2 and V=0, but leave the very last
                // entry (index 47) untouched at its all-zero power-on default.
                for slot in 0..TLB_NUM_ENTRIES - 1 {
                    let mut e = TlbEntry::new();
                    e.entry_hi = 0x7fc0000u64 << 13; // stale reset-garbage VPN2, V=0 throughout
                    tlb.write(slot, e);
                }
                let violations = tlb.find_consistency_violations();
                assert!(
                    violations.is_empty(),
                    "untouched entry 47 (all-zero default) must not be treated as owning vmap[0]: {:?}",
                    violations
                );
            })
            .expect("spawn")
            .join()
            .expect("thread panicked");
    }

/// The JTLB is as big as the CPU model says, and no bigger.
///
/// The R10000 has 64 entries where the R4400 has 48. The count used to be a
/// compile-time 48 for every model while `core.tlb_entries` was taken from the
/// model, so on an R10000 the two disagreed: Random cycled over a range the
/// array did not have, and a TLBWI to index 48..63 went nowhere. SGI's IP28
/// diagnostic writes index 48 on its first cache-alias test, and every failure
/// it reported was that write being dropped.
#[test]
fn tlb_size_follows_the_cpu_model() {
    use crate::mips_cache_shadow::R10000ShadowCache;
    use crate::mips_cache_v2::{R4400Cache, R5000Cache};
    use crate::mips_exec::MipsCpuConfig;

    let memory = MipsCpuConfig::indy().memory;
    assert_eq!(MipsCpuConfig::for_model::<R4400Cache>(memory.clone()).tlb_entries, 48);
    assert_eq!(MipsCpuConfig::for_model::<R5000Cache>(memory.clone()).tlb_entries, 48);
    assert_eq!(MipsCpuConfig::for_model::<R10000ShadowCache>(memory).tlb_entries, 64);
}

/// An index past the live count is dropped; one inside it is kept.
#[test]
fn tlb_write_past_the_live_entry_count_is_dropped() {
    let mut entry = TlbEntry::new();
    entry.entry_hi = 0xC000_0000_0004_0000;

    let mut r4400 = MipsTlb::new(48);
    r4400.write(48, entry);
    assert_eq!(r4400.read(48).entry_hi, 0, "48-entry TLB must drop index 48");
}

/// The other half of the pair, deliberately in its own `#[test]`.
///
/// `MipsTlb` carries its arrays inline and is large enough that **two** of
/// them alive at once overflows a test thread's stack in a debug build — the
/// single test these two replace aborted the whole binary with SIGABRT. It
/// went unnoticed because every test run in this project passes `--release`,
/// where the temporaries collapse; `cargo test` on its own is what an
/// upstream reviewer would run. One TLB per test, as every neighbouring test
/// already does.
#[test]
fn tlb_write_inside_a_larger_entry_count_is_kept() {
    let mut entry = TlbEntry::new();
    entry.entry_hi = 0xC000_0000_0004_0000;

    let mut r10000 = MipsTlb::new(64);
    r10000.write(48, entry);
    assert_eq!(r10000.read(48).entry_hi, entry.entry_hi, "64-entry TLB must keep it");
    r10000.write(63, entry);
    assert_eq!(r10000.read(63).entry_hi, entry.entry_hi, "...and its last slot");
}
}

/// A mapped uncached page carries EntryLo's uncached attribute (bits 63:62)
/// to the bus as physical bits 58:57; a cached page never does, whatever those bits
/// hold, and no attribute leaves the PFN alone. "Uncached" is the model's C
/// table, so a model that decodes a C value differently, or a table installed
/// after the entry was written, changes the answer.
#[test]
fn only_uncached_pages_carry_the_uncached_attribute() {
    use super::{MipsTlb, Tlb, TlbEntry};
    use crate::mips_exec::CacheAttr;
    // MipsTlb is large; give the one instance room, as its neighbours do.
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let pfn = 0x0d100u64 << 6;
            let base = |tlb: &MipsTlb| tlb.read(0).pfn_base;
            let write = |tlb: &mut MipsTlb, lo0: u64, lo1: u64| {
                let mut entry = TlbEntry::new();
                entry.entry_hi = 0xC000_0000_0004_0000;
                entry.entry_lo = [lo0, lo1];
                tlb.write(0, entry);
            };
            let mut tlb = Box::new(MipsTlb::new(64));
            // The default table: C=2 and the reserved values are uncached.
            for (cca, expect) in [(2u64, 1u64 << 57), (6, 1 << 57), (3, 0), (5, 0)] {
                let lo = (1 << 62) | pfn | (cca << 3) | 0x6;
                write(&mut tlb, lo, lo);
                assert_eq!(base(&tlb), [0x0d10_0000 | expect; 2], "cca {cca}");
            }
            write(&mut tlb, pfn | (2 << 3), 0);
            assert_eq!(base(&tlb)[0], 0x0d10_0000, "no attribute leaves the PFN alone");

            // The R10000 table reads C=7 (uncached accelerated) as uncached and
            // 5 as cacheable; a model that read 7 as cacheable carries nothing.
            let mut table = [CacheAttr::Uncached; 8];
            table[3] = CacheAttr::Cacheable;
            table[5] = CacheAttr::CacheableCoherent;
            tlb.set_cache_attrs(table);
            let lo = (1 << 62) | pfn | (7 << 3) | 0x6;
            write(&mut tlb, lo, lo);
            assert_eq!(base(&tlb), [0x0d10_0000 | 1 << 57; 2], "C=7 uncached under this table");
            table[7] = CacheAttr::Cacheable;
            tlb.set_cache_attrs(table);
            assert_eq!(base(&tlb), [0x0d10_0000; 2], "the table, installed later, decides");
        })
        .unwrap()
        .join()
        .unwrap();
}
