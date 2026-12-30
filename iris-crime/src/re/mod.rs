//! CRIME's rendering engine (RE): the interface buffer, the pixel pipeline
//! (points, lines, rectangles, triangles, pixel transfers) and the memory
//! transfer engine (MTE).
//!
//! The RE draws into RAM through its own tile tables; like GBE it is a DMA
//! master on the memory controller and does not see the CPU's caches. It
//! runs on its own host thread (`CRIME-RE`): the CPU's register writes are
//! queued for it in order, and each primitive or MTE transfer runs to
//! completion there, writing RAM through [`RamWindow::write`] so jitv2's page
//! generations see it. With more than one thread (`[graphics] threads`) the
//! engine's thread sets primitives up and walks them, and a pool of workers
//! draws their blocks (`bins`). A status read waits a bounded time for
//! queued primitives and answers busy until every queued MTE transfer is
//! done. RAM is the only store. The fragment JIT is planned in
//! `clanker/plans/crime-tiled-raster.md`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::mem::{Draw, O2Memory, RamWindow};
use crate::trace::{self as trc, Block, O2Trace};
use crate::state_toml::{get_field, load_u32_slice, u32_slice_to_toml};
use crate::traits::{BusDevice, BusRead32, BusRead64, Saveable, BUS_BUSY, BUS_OK};

mod bins;
mod block;
mod state;
mod jit;
mod line;
mod mte;
mod pipe;
mod regs;
mod tiles;
mod tri;
mod texture;
mod xfer;
#[cfg(test)]
mod tests;

pub use regs::re_reg;
use re_reg::*;
use texture::*;
use pipe::*;
use tiles::*;
use bins::*;
use block::*;
use line::*;
use tri::{cmp_fn, div_floor, gl_fixed, Edges, Plane, TriFrag, ZBUF};
use texture::tex_coord;

/// A GL vertex coordinate: 13.6 fixed point in the low 23 bits (CRIME 1.5
/// spec). IRIX's GL writes floats biased by 2^17, whose mantissa holds
/// exactly that; perfly's panel text writes the fixed-point value itself
/// (0x00844140 for 4357.0), which read as a float is a denormal. For the
/// trace's display only: the pipe works in 1/64 pixel (`tri::gl_fixed`).
pub fn gl_coord(w: u32) -> f64 {
    (w & 0x7f_ffff) as f64 / 64.0
}

/// How Gouraud gradients are read: their fraction bits and which vertex the
/// start colour belongs to (3: the traversal's start point, the default).
/// The replay test can try others (IRIS_CRIME_GOURAUD).
static GOURAUD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(12 << 8 | 3);

/// `re dither off` turns dithering off for comparing renderings; on by default.
static DITHER_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn gouraud_model() -> (u32, usize) {
    let v = GOURAUD.load(std::sync::atomic::Ordering::Relaxed);
    (v >> 8, (v & 0xff) as usize)
}


const RE_WORDS: usize = 0x6000 / 4;
/// Threads the engine draws on unless told otherwise (`set_threads`): its
/// own and two workers.
const DEFAULT_THREADS: u32 = 3;
/// Bin size in pixels unless told otherwise.
const DEFAULT_BIN: u32 = 32;

/// State only the engine's thread touches (the raster thread; with no
/// thread started, whoever drives the engine, one caller at a time): the
/// render-state ring, the block accumulator, the copy scratch. Workers see
/// what it holds only through pointers a primitive carries, published by
/// the release store that queues the primitive, and nothing is written
/// again until that primitive has retired: no lock.
pub(super) struct RasterCell<T>(std::cell::UnsafeCell<T>);

// SAFETY: see above.
unsafe impl<T> Sync for RasterCell<T> {}

impl<T> RasterCell<T> {
    pub(super) fn new(v: T) -> Self {
        RasterCell(std::cell::UnsafeCell::new(v))
    }

    /// The value, on the engine's thread, for one short use that takes no
    /// other borrow of it.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    pub(super) fn raster(&self) -> &mut T {
        // SAFETY: only the engine's thread calls this, and no use of the
        // result outlives the statement or block that took it while
        // another is taken.
        unsafe { &mut *self.0.get() }
    }
}

/// Pixels a copy reads before it writes, a band at a time (`banded_copy`):
/// 8 MB, more than any screen.
const SCRATCH_PX: usize = 2 << 20;

/// Different things not modelled that `re notes` lists (counted past that,
/// but not listed).
const NOTES: usize = 64;

/// One thing not modelled: its text's hash, count and text (cut at 96
/// bytes).
#[derive(Clone, Copy)]
struct Note {
    hash: u64,
    count: u64,
    text: [u8; 96],
    text_len: usize,
}

struct Notes {
    list: [Note; NOTES],
    len: usize,
}

impl Default for Notes {
    fn default() -> Self {
        Notes { list: [Note { hash: 0, count: 0, text: [0; 96], text_len: 0 }; NOTES], len: 0 }
    }
}

/// FNV-1a over formatted text.
struct NoteHash(u64);

impl std::fmt::Write for NoteHash {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        for b in s.bytes() {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
        Ok(())
    }
}

/// Formatted text into a fixed buffer, cut where it is full.
struct NoteText<'a> {
    buf: &'a mut [u8; 96],
    len: usize,
}

impl std::fmt::Write for NoteText<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let n = s.len().min(self.buf.len() - self.len);
        self.buf[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}
/// Idle everywhere, interface buffer empty.
const RE_STATUS_IDLE: u32 = 0x1e00_0000;
/// Entries the interface buffer holds here: far more than CRIME's, so the
/// CPU seldom waits on the engine (as the other boards' GFIFOs do).
const IB_DEPTH: usize = 65536;
/// CRIME's own interface buffer depth, the most software is shown.
const IB_HW_DEPTH: usize = 64;
/// The interface buffer level field of the status word (24:18).
const RE_STATUS_IB_LEVEL_SHIFT: u32 = 18;
/// How long a status read waits for a busy engine before it answers.
///
/// A guest polls the status word in a loop timed in its own microseconds
/// (`us_delay`), and the engine runs on its own host thread. Without a pause
/// the guest's clock races ahead of the engine: IRIX's early console setup
/// waits for the interface buffer to empty for about 4096 polls, which a CPU
/// that is not drawing anything gets through long before the engine drains a
/// startup queue, and the kernel then panics (a read TLB miss at
/// 0xff800000). A poll is the guest waiting for the engine anyway, so
/// spending that wait on the engine costs no overlap.
///
/// The first read after a write waits this long: software that only checks
/// for room in the buffer goes on drawing while the engine works.
const RE_STATUS_POLL_WAIT: std::time::Duration = std::time::Duration::from_micros(100);
/// How long a status read waits when the read before it also found the
/// engine busy and nothing was written since: the guest is in a loop waiting
/// for the engine.
///
/// The first wait alone gave a waiting loop 4096 x 100 us, about 0.4 s of
/// host time. That covered the engine on an idle host, but not one whose
/// thread was kept off a processor: on a loaded host IRIX panicked in early
/// console setup on a 400 MHz R12000 O2 in five boots of eleven, and holding
/// the engine for 2 to 3 s while the kernel waited brought the same panic
/// with either R12000 revision. A wait that ends when the engine goes idle
/// costs nothing on an idle host; the bound only keeps a wedged engine from
/// holding the CPU for good.
///
/// The CPU spends it in slices of [`RE_STATUS_SLICE`], retrying the read.
const RE_STATUS_LOOP_WAIT: std::time::Duration = std::time::Duration::from_millis(20);
/// The longest one read holds the CPU, which takes no interrupt meanwhile.
/// Holding it for the whole wait kept IRIX's clock tick, and every thread
/// that waits for it, off for 20 ms at a time in `glFinish`.
const RE_STATUS_SLICE: std::time::Duration = std::time::Duration::from_millis(1);

mod draw {
    pub const GL: u32 = 1 << 22;
    pub const PIXEL_XFER: u32 = 1 << 21;
    pub const SCISSOR: u32 = 1 << 20;
    pub const LINE_STIPPLE: u32 = 1 << 19;
    pub const POLY_STIPPLE: u32 = 1 << 18;
    pub const OPAQUE_STIPPLE: u32 = 1 << 17;
    pub const SHADE: u32 = 1 << 16;
    pub const TEXTURE: u32 = 1 << 15;
    pub const FOG: u32 = 1 << 14;
    pub const ANTIALIAS_LINE: u32 = 1 << 12;
    pub const ALPHA_TEST: u32 = 1 << 11;
    pub const BLEND: u32 = 1 << 10;
    pub const DEPTH_TEST: u32 = 1 << 2;
    pub const STENCIL_TEST: u32 = 1 << 0;
    pub const DEPTH_MASK: u32 = 1 << 1;
    pub const LOGIC_OP: u32 = 1 << 9;
    /// Dithering, set by GL (on by default in OpenGL). The spec's table
    /// swaps this with LOGIC_OP: see clanker/devices/ip32-o2-bringup-log.md.
    pub const DITHER: u32 = 1 << 8;
    pub const PLANE_MASK: u32 = 1 << 7;
}

/// CRIME's host interface buffer: register writes in order from the CPU to
/// the engine's thread, `(offset | WIDE for a 64-bit write, value)`. Far
/// deeper than CRIME's 64 entries, with the status word showing software no
/// more than those (see `read_reg`). Software that reuses memory the engine
/// reads waits for the idle bits, which stay clear until everything queued
/// is done. (An early asynchronous engine with a 64K queue but no busy
/// status drew icons from a staging buffer the X server had reused.)
type IntfBuf = crate::gfifo::GFifo<IB_DEPTH>;

/// Marks a 64-bit write in the interface buffer (offsets are below 0x8000).
const WIDE: u32 = 1 << 31;

pub struct CrimeRe {
    /// On a cache line of its own: the engine locks it for every entry,
    /// and the CPU's side writes the fields around it on every store.
    regs: crossbeam_utils::CachePadded<Mutex<Vec<u32>>>,
    /// The tile TLBs decoded, one copy (`TileTable`).
    tiles: TileTable,
    /// Render-state versions (`state.rs`), and whether a write has changed
    /// the render state since the current one was taken.
    states: RasterCell<state::StateRing>,
    /// Versions started, for `re status`.
    state_versions: std::sync::atomic::AtomicU64,
    state_dirty: std::sync::atomic::AtomicBool,
    /// Memory, through the ppmem window: the engine draws without the
    /// memory's lock, as the CPU reads and writes it. Only the engine's
    /// thread takes this.
    win: RasterCell<RamWindow>,
    /// Memory, for the workers' own windows.
    ram: Arc<O2Memory>,
    /// Threads the engine draws on in all, and the bin size (`[graphics]
    /// threads` and `tile`), taken when it starts.
    threads: std::sync::atomic::AtomicU32,
    bin: std::sync::atomic::AtomicU32,
    /// The workers, with more than one thread.
    pool: std::sync::OnceLock<Arc<Pool>>,
    /// What the guest asked for that is not modelled, with counts, so a
    /// missing primitive shows up instead of drawing nothing silently.
    unhandled: Mutex<Notes>,
    /// The block accumulator lent to each line or point (`take_acc`).
    acc: RasterCell<BlockAcc>,
    /// Where a copy holds what it read before it writes (`banded_copy`).
    /// A copy drains the pipe first, so there is only ever one.
    scratch: RasterCell<Box<[u32]>>,
    /// The kernel context of a primitive drawn on this thread alone, and
    /// where the current primitive's goes (this, or its pool slot's).
    solo_ctx: Box<jit::SoloCtx>,
    next_ctx: std::sync::atomic::AtomicPtr<jit::Ctx>,
    next_sctx: std::sync::atomic::AtomicPtr<jit::SCtx>,
    /// Primitives run, for the end-of-run report.
    pub drawn: std::sync::atomic::AtomicU64,
    /// Test aid (IRIS_CRIME_RE_LAG_US): the engine's thread waits this long
    /// before each MTE transfer, as if the host had kept it off a processor.
    /// It opens the window of the race a status read guards against (see
    /// `read_reg_now`) on any host; zero, the default, waits not at all.
    transfer_lag: std::time::Duration,
    /// The engine runs on its own thread ([`Self::start`]), working
    /// through the writes the CPU leaves in `ib`, as the real one works
    /// through its interface buffer while the CPU runs on. A write that
    /// finds the buffer full, and a register read while the engine is busy,
    /// report `BUS_BUSY`: the CPU retries them, taking interrupts meanwhile.
    ib: Box<IntfBuf>,
    /// The engine is carrying out a write it has taken from `ib`.
    busy: std::sync::atomic::AtomicBool,
    /// The last status read found the engine busy, and the CPU has written
    /// nothing since: a further status read is a guest waiting in a loop.
    /// Host pacing only, not CRIME state, so a snapshot does not keep it.
    polled_busy: std::sync::atomic::AtomicBool,
    /// When the wait of a status read that is being retried began.
    waiting_since: std::sync::Mutex<Option<std::time::Instant>>,
    /// MTE transfers the CPU has queued, and those the engine has carried
    /// out: a status read answers only once the second has caught up (see
    /// `read_reg_now`). Host pacing too. `done` can lead for a moment, as the
    /// count is raised after the push, and the `>=` test absorbs that.
    transfers_queued: std::sync::atomic::AtomicU64,
    transfers_done: std::sync::atomic::AtomicU64,
    asleep: std::sync::atomic::AtomicBool,
    started: std::sync::atomic::AtomicBool,
    /// Set by [`Self::stop`]: the engine's thread ends once the buffer is
    /// empty.
    quit: std::sync::atomic::AtomicBool,
    engine: std::sync::OnceLock<std::thread::Thread>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// The annotated trace, shared with CRIME and GBE.
    pub tr: Arc<O2Trace>,
    /// `re rec`: interface buffer entries as text the replay test reads.
    rec: Mutex<Option<crate::trace_writer::TraceWriter>>,
    rec_on: std::sync::atomic::AtomicBool,
    pf_busy: crate::PfLevel,
    pf_full: crate::PfLevel,
    pf_level: crate::PfValue,
}

impl CrimeRe {
    pub fn new(ram: Arc<O2Memory>) -> Self {
        // byteMask resets to all ones: NetBSD's MTE clears never write it.
        let mut regs = vec![0; RE_WORDS];
        regs[(MTE_BYTEMASK / 4) as usize] = 0xffff_ffff;
        Self {
            regs: crossbeam_utils::CachePadded::new(Mutex::new(regs)),
            tiles: TileTable::new(),
            states: RasterCell::new(state::StateRing::new()),
            state_versions: std::sync::atomic::AtomicU64::new(0),
            state_dirty: std::sync::atomic::AtomicBool::new(true),
            // Built in place: by way of the stack, a debug build's 1 MB
            // ring overflows a 2 MB test thread.
            // SAFETY: a zeroed GFifo is what `GFifo::new` returns.
            ib: unsafe { Box::<IntfBuf>::new_zeroed().assume_init() },
            busy: std::sync::atomic::AtomicBool::new(false),
            polled_busy: std::sync::atomic::AtomicBool::new(false),
            waiting_since: std::sync::Mutex::new(None),
            transfers_queued: std::sync::atomic::AtomicU64::new(0),
            transfers_done: std::sync::atomic::AtomicU64::new(0),
            asleep: std::sync::atomic::AtomicBool::new(false),
            started: std::sync::atomic::AtomicBool::new(false),
            quit: std::sync::atomic::AtomicBool::new(false),
            engine: std::sync::OnceLock::new(),
            worker: Mutex::new(None),
            tr: Arc::new(O2Trace::default()),
            rec: Mutex::new(None),
            rec_on: std::sync::atomic::AtomicBool::new(false),
            pf_busy: crate::PfLevel::new(),
            pf_full: crate::PfLevel::new(),
            pf_level: crate::PfValue::new(),
            win: RasterCell::new(ram.window()),
            ram,
            threads: std::sync::atomic::AtomicU32::new(DEFAULT_THREADS),
            bin: std::sync::atomic::AtomicU32::new(DEFAULT_BIN),
            pool: std::sync::OnceLock::new(),
            unhandled: Mutex::new(Notes::default()),
            acc: RasterCell::new(BlockAcc::reserve()),
            scratch: RasterCell::new(vec![0; SCRATCH_PX].into_boxed_slice()),
            solo_ctx: Box::new(jit::SoloCtx(std::cell::UnsafeCell::new(jit::Ctx::default()))),
            next_ctx: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
            next_sctx: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
            drawn: std::sync::atomic::AtomicU64::new(0),
            transfer_lag: std::time::Duration::from_micros(
                iris_env::CRIME_RE_LAG_US.or(0),

            ),
        }
    }

    /// Draw on `threads` threads in all (at least 1: the engine's own
    /// thread does everything), the workers owning bins `bin` pixels square
    /// (32 to 128). Before [`Self::start`].
    pub fn set_threads(&self, threads: usize, bin: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        self.threads.store(threads.clamp(1, 256) as u32, Relaxed);
        self.bin.store(bin, Relaxed);
    }

    /// Start the engine's thread. `owner` keeps this engine alive for the
    /// thread, which reaches it through `get`. Nothing is drawn before.
    pub fn start<O: Send + Sync + 'static>(&self, owner: Arc<O>, get: fn(&O) -> &CrimeRe) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.started.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        let threads = self.threads.load(Relaxed) as usize;
        if threads > 1 {
            let _ = self.pool.set(Pool::start(&self.ram, threads - 1, self.bin.load(Relaxed)));
        }
        let worker = std::thread::Builder::new()
            .name("CRIME-RE".into())
            .spawn(move || {
                let re = get(&owner);
                let _ = re.engine.set(std::thread::current());
                re.run();
            })
            .expect("CRIME-RE thread");
        *self.worker.lock().unwrap() = Some(worker);
    }

    /// End the engine's thread once it has carried out what is queued, and
    /// let go of the owner [`Self::start`] gave it: the thread holds the
    /// machine's bus, which is not freed while it runs.
    pub fn stop(&self) {
        let Some(worker) = self.worker.lock().unwrap().take() else { return };
        self.quit.store(true, std::sync::atomic::Ordering::SeqCst);
        worker.thread().unpark();
        let _ = worker.join();
        if let Some(pool) = self.pool.get() {
            pool.stop(&mut Draw::new(self.win.raster()));
        }
    }

    /// Wait until the workers have drawn every primitive queued: before
    /// anything else on the engine's thread reads or writes memory.
    pub(super) fn fence(&self) {
        if let Some(pool) = self.pool.get() {
            pool.drain(&mut Draw::new(self.win.raster()));
        }
    }

    /// With the interface buffer empty: whether the workers are done, after
    /// drawing a bin of theirs if there is one ready.
    fn pool_done(&self) -> bool {
        let Some(pool) = self.pool.get() else { return true };
        if pool.idle() {
            return true;
        }
        pool.help(&mut Draw::new(self.win.raster()));
        pool.idle()
    }

    /// The engine's thread: carry out each write in order. With none left
    /// it spins for `IDLE_SPIN` before it sleeps: drivers draw a little and
    /// wait for idle, over and over, and waking a parked thread (tens of
    /// microseconds on macOS) cost a GL clear a fifth of its speed. The spin
    /// backs off between looks: looking without pause took the buffer's
    /// tail away from the CPU on every write and lost a fifth of small
    /// triangles.
    fn run(&self) {
        use std::sync::atomic::Ordering::*;
        const IDLE_SPIN: std::time::Duration = std::time::Duration::from_micros(250);
        let backoff = crossbeam_utils::Backoff::new();
        let mut busy = false;
        let mut idle_since = None;
        loop {
            let Some((a, val)) = self.ib.peek() else {
                self.ib.flush_head();
                // Busy until the workers have drawn everything, helping
                // them meanwhile, unless more comes in.
                if busy && !self.pool_done() {
                    backoff.spin();
                    continue;
                }
                if busy {
                    busy = false;
                    self.busy.store(false, Release);
                    crate::pf_level!(self.pf_busy, crate::perfetto::events::RE_BUSY, false);
                }
                // Stays set across sleeps, so an idle engine wakes only for
                // the park backstop and goes straight back to sleep.
                if self.quit.load(Relaxed) {
                    return;
                }
                let since = *idle_since.get_or_insert_with(std::time::Instant::now);
                if since.elapsed() < IDLE_SPIN {
                    backoff.spin();
                } else {
                    self.sleep();
                }
                continue;
            };
            idle_since = None;
            backoff.reset();
            if !busy {
                busy = true;
                self.busy.store(true, Release);
                crate::pf_level!(self.pf_busy, crate::perfetto::events::RE_BUSY, true);
            }
            self.tap(a, val);
            if a & WIDE != 0 {
                self.apply64(a & !WIDE, val);
            } else {
                self.write_reg(a, val as u32);
            }
            self.ib.consume();
        }
    }

    /// Park the engine's thread for up to 50 ms, unless a write came in
    /// before `asleep` was raised. The fence pairs with [`Self::wake`]'s.
    /// The timeout is only a backstop for a wake the fence protocol should
    /// never lose: long enough that an idle engine costs ~20 wakeups/s
    /// rather than 500.
    fn sleep(&self) {
        use std::sync::atomic::Ordering::*;
        self.asleep.store(true, Relaxed);
        std::sync::atomic::fence(SeqCst);
        if self.ib.is_empty() {
            std::thread::park_timeout(std::time::Duration::from_millis(50));
        }
        self.asleep.store(false, Relaxed);
    }

    /// How long a status read may wait for a busy engine: see
    /// [`RE_STATUS_POLL_WAIT`] and [`RE_STATUS_LOOP_WAIT`].
    fn status_wait(&self) -> std::time::Duration {
        if self.polled_busy.load(std::sync::atomic::Ordering::Relaxed) {
            RE_STATUS_LOOP_WAIT
        } else {
            RE_STATUS_POLL_WAIT
        }
    }

    /// A status read's wait for the engine: whether it is idle, or `None`
    /// while the wait goes on, for the CPU to take interrupts and retry.
    fn status_idle(&self) -> Option<bool> {
        let whole = self.status_wait();
        let mut since = self.waiting_since.lock().unwrap();
        let began = *since.get_or_insert_with(std::time::Instant::now);
        let idle = self.idle() || self.drain(whole.saturating_sub(began.elapsed()).min(RE_STATUS_SLICE));
        if !idle && began.elapsed() < whole {
            return None;
        }
        *since = None;
        Some(idle)
    }

    /// After a write: unpark the engine's thread if it is asleep.
    fn wake(&self) {
        use std::sync::atomic::Ordering::*;
        std::sync::atomic::fence(SeqCst);
        if self.asleep.load(Relaxed) {
            if let Some(t) = self.engine.get() {
                t.unpark();
            }
        }
    }

    /// The engine has carried out every write it was given. Whatever it
    /// was working on is in `ib` until it is done (the head moves after
    /// `busy` is raised), so an empty buffer with `busy` clear is idle.
    fn idle(&self) -> bool {
        self.ib.is_empty() && !self.busy.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Wait up to `limit` for the engine to finish what is queued: a
    /// snapshot of its registers means nothing with writes still in the
    /// interface buffer.
    pub fn drain(&self, limit: std::time::Duration) -> bool {
        let until = std::time::Instant::now() + limit;
        let backoff = crossbeam_utils::Backoff::new();
        while !self.idle() {
            if std::time::Instant::now() >= until {
                return false;
            }
            backoff.snooze();
        }
        true
    }

    /// Wait up to `limit` for the engine to carry out every MTE transfer
    /// queued so far.
    fn transfers_caught_up(&self, limit: std::time::Duration) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        let caught_up = || self.transfers_done.load(Acquire) >= self.transfers_queued.load(Acquire);
        if caught_up() {
            return true;
        }
        let until = std::time::Instant::now() + limit;
        let backoff = crossbeam_utils::Backoff::new();
        while !caught_up() {
            if std::time::Instant::now() >= until {
                return false;
            }
            backoff.snooze();
        }
        true
    }

    /// Wait until the engine is idle (tests and replays; the CPU retries).
    #[cfg(any(test, feature = "test-support"))]
    fn wait_idle(&self) {
        let backoff = crossbeam_utils::Backoff::new();
        while !self.idle() {
            backoff.snooze();
        }
    }

    /// The trace and the recording see each entry as the engine takes it,
    /// with the registers it runs with: the entry's own value included,
    /// which a primitive's start needs decoded with it.
    #[inline(always)]
    fn tap(&self, a: u32, val: u64) {
        if !cfg!(feature = "gputrace") {
            return;
        }
        if self.rec_on.load(std::sync::atomic::Ordering::Relaxed) {
            self.rec_entry(a, val);
        }
        if self.tr.on(trc::TRACE_RE) {
            let (off, wide) = (a & !WIDE, a & WIDE != 0);
            let start = (off & 0xf000 == 0x2000 || off & 0xf000 == 0x3000) && off & 0x800 != 0;
            let base = if start { off & !0x800 } else { off };
            let mut r = self.regs.lock().unwrap().clone();
            let i = (base / 4) as usize;
            if i + 1 < r.len() {
                if wide {
                    r[i] = (val >> 32) as u32;
                    r[i + 1] = val as u32;
                } else {
                    r[i] = val as u32;
                }
            }
            self.tr.re_entry(off, val, wide, &r);
        }
    }

    fn rec_entry(&self, a: u32, val: u64) {
        if let Some(f) = self.rec.lock().unwrap().as_mut() {
            if a & WIDE != 0 {
                f.line(format_args!("w64 {:05x} {val:016x}", a & !WIDE));
            } else {
                f.line(format_args!("w32 {a:05x} {:08x}", val as u32));
            }
        }
    }

    /// `re rec FILE`: stream the engine's writes in the form IRIS_CRIME_REPLAY reads,
    /// starting with every register as it stands so a replay begins from the
    /// same state. What the CPU keeps in memory (textures, pixmaps) is not in
    /// it: IRIS_CRIME_REPLAY_PRELOAD and `o2 peek` are for that.
    fn start_rec(&self, path: &str) -> Result<(), String> {
        if !cfg!(feature = "gputrace") {
            return Err("re rec needs a build with the gputrace feature (on with developer)".into());
        }
        let mut f = crate::trace_writer::TraceWriter::create(path).map_err(|e| format!("re rec {path}: {e}"))?;
        self.drain(std::time::Duration::from_secs(1));
        {
            let r = self.regs.lock().unwrap();
            for (i, &v) in r.iter().enumerate() {
                if v != 0 {
                    f.line(format_args!("w32 {:05x} {v:08x}", i * 4));
                }
            }
        }
        *self.rec.lock().unwrap() = Some(f);
        self.rec_on.store(true, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    fn stop_rec(&self) -> Option<String> {
        self.rec_on.store(false, std::sync::atomic::Ordering::SeqCst);
        let f = self.rec.lock().unwrap().take()?;
        let path = f.path.clone();
        Some(match f.finish() {
            Ok(bytes) => format!("{path} ({bytes} bytes)"),
            Err(e) => format!("{path}: write failed: {e}"),
        })
    }

    /// A CPU write, into the interface buffer: `BUS_BUSY` while it is full.
    fn cpu_write(&self, off: u32, val: u64, width: u8) -> u32 {
        let pushed = self.ib.try_push(if width == 64 { off | WIDE } else { off }, val);
        crate::pf_level!(self.pf_full, crate::perfetto::events::RE_IB_FULL, !pushed);
        if !pushed {
            return BUS_BUSY;
        }
        crate::pf_value!(self.pf_level, crate::perfetto::events::RE_IB_LEVEL, self.ib.len());
        if off & 0xf800 == 0x3800 {
            self.transfers_queued.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        // Stored only when it changes: a store every write keeps the line
        // away from the engine's thread.
        if self.polled_busy.load(std::sync::atomic::Ordering::Relaxed) {
            self.polled_busy.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        self.wake();
        BUS_OK
    }

    /// Render-state versions started (`state.rs`).
    pub fn state_versions(&self) -> u64 {
        self.state_versions.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// What the guest asked for that is not modelled, with counts (`re
    /// notes`).
    pub fn unhandled(&self) -> BTreeMap<String, u64> {
        let u = self.unhandled.lock().unwrap();
        u.list[..u.len].iter().map(|n| (String::from_utf8_lossy(&n.text[..n.text_len]).into_owned(), n.count)).collect()
    }

    /// Count something not modelled, printing it the first time. Nothing is
    /// allocated: the text is hashed as it is formatted and looked up in a
    /// fixed table, and kept only when it is new.
    fn note(&self, what: std::fmt::Arguments) {
        use std::fmt::Write;
        let mut h = NoteHash(0xcbf2_9ce4_8422_2325);
        let _ = h.write_fmt(what);
        let mut u = self.unhandled.lock().unwrap();
        let len = u.len;
        if let Some(n) = u.list[..len].iter_mut().find(|n| n.hash == h.0) {
            n.count += 1;
            return;
        }
        eprintln!("crime-re: not modelled: {what}");
        if u.len < NOTES {
            let i = u.len;
            u.len += 1;
            let n = &mut u.list[i];
            n.hash = h.0;
            n.count = 1;
            let mut t = NoteText { buf: &mut n.text, len: 0 };
            let _ = t.write_fmt(what);
            n.text_len = t.len;
        }
    }

    /// A CPU read: `None` (the CPU retries) for a register while the
    /// engine is busy.
    fn read_reg(&self, off: u32) -> Option<u32> {
        let v = self.read_reg_now(off);
        if self.tr.on(trc::TRACE_CPU) {
            if let Some(v) = v {
                self.tr.access(Block::Cpu, false, 32, off & !3, v as u64, off & !7 == STATUS, false);
            }
        }
        v
    }

    fn read_reg_now(&self, off: u32) -> Option<u32> {
        match off & !3 {
            // Busy: the four idle bits clear, and the interface buffer's
            // level as CRIME's own 64 entries would show it: what is
            // queued while that fits, one entry past it, so software that
            // waits for room (the kernel's MTE copies wait for 64 - level)
            // always finds some and the CPU runs ahead of the engine.
            //
            // That holds for primitives only: while an MTE transfer is
            // outstanding the read answers busy (the CPU retries) until it is
            // done. The O2's PROM clears memory with the MTE, reads this word
            // once and reuses that memory, which a late engine thread wiped. MTE
            // copies longer than 100 us lose their overlap with the CPU.
            // Primitives draw into main memory too, so software that reads
            // pixels back without an idle wait could race the same way. No
            // known guest does, and holding there would cost drawing overlap.
            STATUS | 0x4004 if !self.transfers_caught_up(RE_STATUS_POLL_WAIT) => None,
            STATUS | 0x4004 => Some(if self.status_idle()? {
                self.polled_busy.store(false, std::sync::atomic::Ordering::Relaxed);
                RE_STATUS_IDLE
            } else {
                self.polled_busy.store(true, std::sync::atomic::Ordering::Relaxed);
                let n = self.ib.len();
                let shown = if n < IB_HW_DEPTH { n } else { 1 };
                (shown as u32) << RE_STATUS_IB_LEVEL_SHIFT
            }),
            // The spec has IntfBuf.ctl write-only, but IRIX reads it: bit 0
            // set raises the revision the kernel reports to the X server
            // (board info byte 0x29: CRIME ID's 1 plus this bit), which the
            // real O2 gives as 2. With 1 the X server takes an early chip's
            // path and cuts a window's clip list to the five screen masks
            // instead of using the clip-ID plane.
            IB_CONTROL => Some(1),
            0x0404 => Some(0),
            // Any other read waits for the engine to catch up, as a read
            // through CRIME's interface buffer would: drivers can use one as
            // a barrier before touching what the engine draws.
            _ if !self.idle() => None,
            o => Some(self.regs.lock().unwrap().get((o / 4) as usize).copied().unwrap_or(0)),
        }
    }

    /// A store to a tile TLB register drops the decoded tables
    /// (`pipe::tiles`). The spec applies TLB writes once the pipe has
    /// drained, and the engine's thread runs everything in order, so no
    /// primitive is drawing with the old ones.
    #[inline]
    fn tlb_written(&self, reg: u32) {
        if (0x1000..0x1700).contains(&reg) {
            self.tiles.invalidate();
        }
    }

    /// Word `reg` changed: a render-state word starts a new version
    /// (`state.rs`).
    #[inline]
    fn state_written(&self, reg: u32) {
        if (0x2000..0x2200).contains(&reg) && !tiles::GEOMETRY_WORD[((reg - 0x2000) / 4) as usize] {
            self.state_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn write_reg(&self, off: u32, val: u32) {
        let page = off & 0xf000;
        let start = (page == 0x2000 || page == 0x3000) && off & 0x800 != 0;
        let reg = if start { off & !0x800 } else { off };
        {
            let mut r = self.regs.lock().unwrap();
            if let Some(slot) = r.get_mut((reg / 4) as usize) {
                if *slot != val {
                    *slot = val;
                    self.state_written(reg);
                }
            }
        }
        self.tlb_written(reg);
        if start {
            if page == 0x2000 {
                self.pixel_pipe();
            } else {
                self.transfer();
            }
        }
    }

}

impl BusDevice for CrimeRe {
    fn read32(&self, addr: u64) -> BusRead32 {
        self.read_reg((addr as u32) & 0x7ffc).map_or(BusRead32::busy(), BusRead32::ok)
    }
    fn read64(&self, addr: u64) -> BusRead64 {
        let a = (addr as u32) & 0x7ff8;
        if a == STATUS {
            return self.read_reg(STATUS).map_or(BusRead64::busy(), |v| BusRead64::ok(v as u64));
        }
        match (self.read_reg(a), self.read_reg(a + 4)) {
            (Some(hi), Some(lo)) => BusRead64::ok((hi as u64) << 32 | lo as u64),
            _ => BusRead64::busy(),
        }
    }
    fn write32(&self, addr: u64, val: u32) -> u32 {
        self.cpu_write((addr as u32) & 0x7ffc, val as u64, 32)
    }
    fn write64(&self, addr: u64, val: u64) -> u32 {
        self.cpu_write((addr as u32) & 0x7ff8, val, 64)
    }
}

impl CrimeRe {
    /// Both halves land before a start acts, so a 64-bit write to a start
    /// address (vertices 0 and 1 at once) draws with both.
    fn apply64(&self, a: u32, val: u64) {
        let page = a & 0xf000;
        let start = (page == 0x2000 || page == 0x3000) && a & 0x800 != 0;
        let base = if start { a & !0x800 } else { a };
        {
            let mut r = self.regs.lock().unwrap();
            for (k, v) in [(0, (val >> 32) as u32), (1, val as u32)] {
                if let Some(s) = r.get_mut((base / 4 + k) as usize) {
                    if *s != v {
                        *s = v;
                        self.state_written(base + 4 * k);
                    }
                }
            }
        }
        self.tlb_written(base);
        if start {
            if page == 0x2000 {
                self.pixel_pipe();
            } else {
                self.transfer();
            }
        }
    }
}

/// The engine's registers, once what is queued has been drawn: the interface
/// buffer is empty in every snapshot, so a load only sets registers.
impl Saveable for CrimeRe {
    fn save_state(&self) -> toml::Value {
        if !self.drain(std::time::Duration::from_secs(2)) {
            eprintln!("crime-re: saving with {} writes still queued; they are lost", self.ib.len());
        }
        let mut t = toml::map::Map::new();
        t.insert("regs".into(), u32_slice_to_toml(&self.regs.lock().unwrap()));
        toml::Value::Table(t)
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        if !self.drain(std::time::Duration::from_secs(2)) {
            return Err("crime-re: the engine is still busy".into());
        }
        if let Some(r) = get_field(v, "regs") {
            load_u32_slice(r, &mut self.regs.lock().unwrap());
        }
        self.tiles.invalidate();
        self.state_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}

impl crate::traits::Device for CrimeRe {
    fn step(&self, _cycles: u64) {}
    fn stop(&self) {}
    fn start(&self) {}
    fn is_running(&self) -> bool { true }

    fn register_commands(&self) -> Vec<(String, String)> {
        vec![("re".to_string(), "CRIME rendering engine: re status | re notes | re regs <offset> [count] | re dither [on|off] | re texbits [1-16] [frac|trunc|level] | re texenv [round|trunc] | re jit [on|off|sync] | re trace <file> [re,cpu,gbe,crime,irq|all] | re trace off|flush | re rec <file>|off".to_string())]
    }

    fn execute_command(&self, cmd: &str, args: &[&str], mut w: Box<dyn std::io::Write + Send>) -> Result<(), String> {
        use std::io::Write;
        use std::sync::atomic::Ordering::Relaxed;
        if cmd != "re" {
            return Err("Command not found".to_string());
        }
        match args.first().copied().unwrap_or("status") {
            "status" => {
                writeln!(w, "CRIME RE: {} primitives drawn, {}, {} of {} interface buffer entries",
                    self.drawn.load(Relaxed),
                    if self.idle() { "idle" } else { "busy" },
                    self.ib.len(), IB_DEPTH - 1).ok();
                writeln!(w, "render-state versions: {} started", self.state_versions()).ok();
                match self.pool.get() {
                    Some(p) => writeln!(w, "drawing on {} threads: this one and {} workers on {}-pixel bins", p.workers + 1, p.workers, p.bin).ok(),
                    None => writeln!(w, "drawing on this thread alone").ok(),
                };
            }
            "notes" => {
                for (what, n) in self.unhandled() {
                    writeln!(w, "  {n:8}  {what}").ok();
                }
            }
            "regs" => {
                let num = |a: Option<&&str>, d: u32| a.map_or(Ok(d), |t| {
                    let t = t.trim_start_matches("0x");
                    u32::from_str_radix(t, 16).map_err(|_| "Usage: re regs <offset> [count] (hex)".to_string())
                });
                let off = num(args.get(1), 0)? & 0x7ff8;
                let n = num(args.get(2), 1)?.min(0x800);
                let r = self.regs.lock().unwrap();
                for i in 0..n {
                    let o = off + 8 * i;
                    if o as usize + 8 > RE_WORDS * 4 {
                        break;
                    }
                    writeln!(w, "{o:04x}  {:08x} {:08x}", r[(o / 4) as usize], r[(o / 4 + 1) as usize]).ok();
                }
            }
            "trace" => return self.tr.command(&args[1..], &mut w),
            "dither" => {
                match args.get(1).copied() {
                    Some("on") => DITHER_ENABLED.store(true, Relaxed),
                    Some("off") => DITHER_ENABLED.store(false, Relaxed),
                    None => {}
                    _ => return Err("Usage: re dither [on|off]".to_string()),
                }
                writeln!(w, "dithering {}", if DITHER_ENABLED.load(Relaxed) { "on" } else { "off" }).ok();
            }
            "texbits" => {
                match args.get(1).map(|a| a.parse::<u32>()) {
                    Some(Ok(n)) if (1..=16).contains(&n) => TEX_WEIGHT_BITS.store(n, Relaxed),
                    None => {}
                    _ => return Err("Usage: re texbits [1-16] [frac|trunc]".to_string()),
                }
                match args.get(2).copied() {
                    Some("frac") => TEX_TRUNC.store(0, Relaxed),
                    Some("trunc") => TEX_TRUNC.store(1, Relaxed),
                    Some("level") => TEX_TRUNC.store(2, Relaxed),
                    None => {}
                    _ => return Err("Usage: re texbits [1-16] [frac|trunc|level]".to_string()),
                }
                let cut = ["with their fraction", "cut to 8 bits", "cut to 8 bits at each level"][TEX_TRUNC.load(Relaxed).min(2) as usize];
                writeln!(w, "bilinear weights {} bits, filtered texels {cut}", TEX_WEIGHT_BITS.load(Relaxed)).ok();
            }
            "jit" => {
                {
                    match args.get(1).copied() {
                        Some("keys") => {
                            let path = args.get(2).ok_or("Usage: re jit keys <file>")?;
                            // Merged with the keys already there.
                            let mut keys: std::collections::BTreeSet<String> = std::fs::read_to_string(path).unwrap_or_default().lines().map(str::to_string).collect();
                            let before = keys.len();
                            keys.extend(jit::store().keys());
                            let body: String = keys.iter().map(|k| format!("{k}\n")).collect();
                            std::fs::write(path, body).map_err(|e| format!("{path}: {e}"))?;
                            writeln!(w, "{} keys in {path} ({} new)", keys.len(), keys.len() - before).ok();
                            return Ok(());
                        }
                        Some("on") | Some("async") => jit::set_mode(jit::MODE_ASYNC),
                        Some("off") => jit::set_mode(jit::MODE_OFF),
                        Some("sync") => jit::set_mode(jit::MODE_SYNC),
                        None => {}
                        _ => return Err("Usage: re jit [on|off|sync] | re jit keys <file>".to_string()),
                    }
                    writeln!(w, "{}", jit::report()).ok();
                }
            }
            "texenv" => {
                match args.get(1).copied() {
                    Some("round") => TEX_ENV_TRUNC.store(false, Relaxed),
                    Some("trunc") => TEX_ENV_TRUNC.store(true, Relaxed),
                    None => {}
                    _ => return Err("Usage: re texenv [round|trunc]".to_string()),
                }
                writeln!(w, "texture env divides {}", if TEX_ENV_TRUNC.load(Relaxed) { "truncated" } else { "to nearest" }).ok();
            }
            "rec" => match args.get(1).copied() {
                Some("off") | None => {
                    match self.stop_rec() {
                        Some(s) => writeln!(w, "recording stopped: {s}").ok(),
                        None => writeln!(w, "no recording running").ok(),
                    };
                }
                Some(path) => {
                    self.start_rec(path)?;
                    writeln!(w, "recording to {path}").ok();
                }
            },
            _ => return Err("Usage: re status | notes | regs <offset> [count] | dither [on|off] | trace <file> [re,cpu,gbe,crime,irq|all] | trace off|flush | rec <file>|off | jit [on|off|sync] | jit keys <file>".to_string()),
        }
        Ok(())
    }
}
