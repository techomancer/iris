//! Where a machine has memory. The map itself is `iris_mem::memory_map`; each
//! machine builds its own (`ip22_bus::memory_map`, `ip30::memory_map`, ...).

pub use iris_mem::memory_map::*;

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    #[test]
    fn indy_has_two_windows_a_low_alias_and_a_prom() {
        let m = crate::ip22_bus::memory_map(false);
        assert!(m.is_ram(0x1000), "the low alias is RAM");
        assert!(!m.contains(0x0008_0000), "the alias stops at 512 KB");
        assert!(m.is_ram(0x0800_0000));
        assert!(m.is_ram(0x17ff_ffff));
        assert!(!m.contains(0x1800_0000));
        assert_eq!(m.find(0x1fc0_0000).unwrap().kind, MemKind::Rom);
        assert!(!m.is_ram(0x1fc0_0000), "the PROM is memory but not RAM");
        assert!(m.is_ram(0x2fff_ffff));
        assert_eq!(m.end(), 0x3000_0000);
    }

    #[test]
    fn ip28_has_no_lomem() {
        let m = crate::ip22_bus::memory_map(true);
        assert!(!m.contains(0x0800_0000));
        assert!(m.is_ram(0x2000_0000));
        assert!(m.is_ram(0x9fff_ffff), "four 512 MB banks fit");
    }

    #[test]
    fn o2_memory_is_a_gigabyte_at_its_non_zero_base() {
        let m = crate::ip32::memory_map();
        assert!(m.is_ram(0x0fff_ffff), "the low alias");
        assert!(!m.contains(0x1000_0000));
        assert!(m.is_ram(0x4000_0000));
        assert!(m.is_ram(0x7fff_ffff));
        assert!(!m.contains(0x8000_0000), "the CPU folds the no-ECC alias before the bus");
    }

    #[test]
    fn octane_ram_follows_the_configured_banks() {
        let full = crate::ip30::memory_map(&[2048, 2048, 2048, 2048]);
        assert!(full.is_ram(0x2000_0000));
        assert!(full.is_ram(0x2_1fff_ffff), "the last byte of 8 GB");
        assert!(!full.contains(0x2_2000_0000));
        assert_eq!(full.end(), 0x2_2000_0000);

        let small = crate::ip30::memory_map(&[64, 0, 0, 0]);
        assert_eq!(small.end(), 0x2000_0000 + 64 * MB);
        assert!(small.is_ram(0x100), "low memory");
        assert!(!small.contains(0x4000), "low memory is 16 KB");
    }

    #[test]
    fn octane_range_holds_mixed_banks_however_the_prom_aligns_them() {
        let m = crate::ip30::memory_map(&[64, 2048, 0, 0]);
        assert_eq!(m.end(), 0x2000_0000 + 4096 * MB, "64 MB, a hole to 2 GB, then 2 GB");
    }

    #[test]
    #[should_panic(expected = "overlaps")]
    fn overlapping_ranges_are_refused() {
        MemoryMap::new(vec![
            MemRange::new("a", MemKind::Ram, 0, 2 * MB),
            MemRange::new("b", MemKind::Ram, MB, 3 * MB),
        ]);
    }
}
