//! The two index operations a kernel walks a primary cache with may stay
//! inside a compiled region: Index Invalidate (I) and Index Writeback
//! Invalidate (D).
//!
//! `cache` classifies as `Excluded`, so each one ended its region, and IRIX
//! empties the primaries of an R4x00/R5000 a line at a time, two to a loop.
//! On an O2 that draws with several contexts those loops were a fifth of all
//! guest time.
//!
//! They stay as **interpreter-fallback heads**, like `ll`/`sc` (see
//! `jitv2::atomics`). Where the cache model says the operation does nothing
//! (`JitDcGeometry::cache_noops`: the shadow R4400 and R5000, whose only store
//! is memory), the head has a path of its own in kernel mode and calls nothing.
//! On every other model the region still ends behind it, as it always did, so
//! code that was just written is looked up again. The shortcut keeps that for
//! Index Invalidate (I): it is taken only while the page has not changed since
//! the region was entered.

use crate::mips_isa::*;

/// Whether this word is one of the two. Honours the per-instruction enable
/// table, so `j2 loadstore off` puts them back to ending the region.
pub fn stays_in_region(raw: u32) -> bool {
    if (raw >> 26) & 0x3F != OP_CACHE || cache_op(raw) > 1 {
        return false;
    }
    let kind = crate::mips_instr_stats::classify_instr(
        OP_CACHE as u8,
        ((raw >> 21) & 0x1F) as u8,
        cache_op(raw) as u8,
        (raw & 0x3F) as u8,
    );
    crate::jitv2::opcode_support::instr_enabled(kind)
}

/// The operation field: the operation in bits 4:2, the cache in 1:0.
pub fn cache_op(raw: u32) -> u32 {
    (raw >> 16) & 0x1F
}

/// Whether the operation is on the instruction cache, where a guest expects to
/// run what it has just written.
pub fn rereads_code(raw: u32) -> bool {
    cache_op(raw) & 3 == crate::mips_cache_v2::CACH_PI
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_two_primary_index_operations() {
        let _table = crate::jitv2::opcode_support::table_stable();
        for op in 0..32 {
            assert_eq!(stays_in_region((OP_CACHE << 26) | (5 << 21) | (op << 16)), op < 2, "op {op:#x}");
        }
        assert!(!stays_in_region((OP_LW << 26) | (5 << 21)));
    }
}
