//! Render-state versions (`clanker/plans/crime-tiled-raster.md`, M6).
//!
//! A queued primitive's workers read the render state it was set up with,
//! while the guest goes on writing registers for the next. Each version of
//! that state is a page of the pixel pipe's registers in a ring made at
//! start-up: a primitive takes the current version, and a write that
//! changes a render-state word (`tiles::GEOMETRY_WORD` says which are not)
//! makes the next primitive start a new one. Runs of primitives that only
//! change their geometry share one version, so the page is copied when the
//! state changes, not for every primitive.
//!
//! A version is written again only once the last primitive that took it
//! has retired: primitives retire in order, so the sequence number of the
//! last one is all the counting it needs.

use super::tiles::{PAGE, PAGE_WORDS};

/// Versions in the ring: as many as the pool has slots, so a primitive per
/// version (a state change between every two) never waits for one.
pub(super) const STATE_RING: usize = 1024;

/// The ring, kept by the raster thread (`RasterCell`: no lock).
pub(super) struct StateRing {
    pages: Box<[[u32; PAGE_WORDS]]>,
    /// Each version's kernel context, filled the first time a kernel is
    /// set up under it.
    sctx: Box<[super::jit::SCtx]>,
    /// The sequence number of the last primitive queued with each version
    /// (`u64::MAX` for none).
    last: Box<[u64]>,
    /// The current version, if there is one.
    cur: Option<usize>,
}

impl StateRing {
    pub(super) fn new() -> StateRing {
        StateRing {
            pages: vec![[0; PAGE_WORDS]; STATE_RING].into_boxed_slice(),
            sctx: vec![super::jit::SCtx::default(); STATE_RING].into_boxed_slice(),
            last: vec![u64::MAX; STATE_RING].into_boxed_slice(),
            cur: None,
        }
    }

    /// The version for the primitive being set up, from registers `regs`,
    /// which will be primitive `seq` if it is queued: the current one
    /// unless `changed`, else a new one, once `wait_retired(last)` has seen
    /// the last primitive that took the slot it reuses retire (a number
    /// that was never queued counts as retired: `Pool::wait_retired`).
    /// Also whether the version is new.
    pub(super) fn version(&mut self, regs: &[u32], changed: bool, seq: u64, wait_retired: impl FnOnce(u64)) -> (usize, bool) {
        let (v, new) = match self.cur {
            Some(v) if !changed => (v, false),
            _ => {
                let v = self.cur.map_or(0, |c| (c + 1) % STATE_RING);
                if self.last[v] != u64::MAX {
                    wait_retired(self.last[v]);
                }
                self.pages[v].copy_from_slice(&regs[PAGE..PAGE + PAGE_WORDS]);
                {
                    self.sctx[v].built = false;
                }
                self.cur = Some(v);
                (v, true)
            }
        };
        self.last[v] = seq;
        (v, new)
    }

    /// Version `v`'s kernel context, which stays as it is while a
    /// primitive that took the version is queued.
    pub(super) fn sctx(&mut self, v: usize) -> *mut super::jit::SCtx {
        &mut self.sctx[v]
    }

    /// Version `v`'s page, which stays as it is while a primitive that
    /// took it is queued.
    pub(super) fn page(&self, v: usize) -> *const u32 {
        self.pages[v].as_ptr()
    }
}
