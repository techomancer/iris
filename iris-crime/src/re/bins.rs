//! The bins and their worker pool (`clanker/plans/crime-tiled-raster.md`,
//! M3).
//!
//! The engine's thread (the raster thread) sets each primitive up, walks it
//! in 8x8 blocks with every clip test folded into the masks, and writes it
//! into the next slot of a ring: the registers it draws with and its
//! fragment kernel (`Job`), and its blocks grouped by bin. A bin is a square
//! of buffer pixels, `[graphics] tile` on a side (32 to 128). Each run of a
//! slot's blocks in one bin goes on that bin's queue; a bin with entries
//! goes on the ready queue, and a worker that takes it owns it until its
//! queue is empty, running each entry's blocks through the kernel. One
//! owner per bin is the only ordering, as in the VPro's screen tiles
//! (`clanker/odyssey/screen-tiles.md`): every pixel sees its primitives in
//! order, and a large primitive is drawn by as many workers as it covers
//! bins.
//!
//! A slot counts the bins still to run it; the raster thread retires slots
//! in order once their count is zero, and the pool is idle when every slot
//! written is retired. Anything else that touches memory on the raster
//! thread (the MTE, pixel transfers, copies) and the idle status wait for
//! that first (`drain`).
//!
//! Each worker draws through its own [`RamWindow`], so it keeps its own list
//! of the pages it wrote and bumps their jitv2 generations before it counts
//! an entry done: by the time the engine answers idle, compiled code over
//! those pages is stale.

use super::*;
use crossbeam_utils::CachePadded;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release, SeqCst}};
use std::thread::JoinHandle;

/// A primitive's fragment kernel, decoded from its registers.
pub(super) enum Kernel {
    Tri(TriFrag),
    Line(LineFrag),
    Paint(PaintFrag),
}

impl Kernel {
    #[inline]
    fn block(&self, r: &PipeRegs, mem: &mut RamWindow, b: &Block8, cov: &[u8; 64]) {
        match self {
            Kernel::Tri(f) => f.block(r, mem, b),
            Kernel::Line(f) => f.block(r, mem, b, cov),
            Kernel::Paint(f) => f.block(r, mem, b),
        }
    }

    /// Whether the kernel reads a coverage byte per pixel.
    fn takes_cov(&self) -> bool {
        matches!(self, Kernel::Line(f) if f.aa)
    }
}

/// How a primitive's blocks are made: by the triangle walker, from blocks
/// a line or point walker built pixel by pixel, or over a rectangle.
pub(super) enum Walk {
    Tri(Edges),
    Acc(BlockAcc),
    Rect { rect: (u32, u32, u32, u32), stipple: Option<(u32, u32, u32)>, opaque: bool },
}

/// The coverage of a block without any.
const NO_COV: [u8; 64] = [0; 64];

impl Walk {
    /// Hand every block, its mask cut by `clip`, to `out`.
    #[inline(always)]
    /// A line or point's accumulator comes back, empty, for the engine to
    /// lend again.
    pub(super) fn run(self, mem: &mut RamWindow, clip: &Clip, mut out: impl FnMut(&mut RamWindow, &Block8, &[u8; 64])) -> Option<BlockAcc> {
        match self {
            Walk::Tri(e) => e.walk(mem, clip, |mem, b| out(mem, b, &NO_COV)),
            Walk::Acc(mut acc) => {
                acc.flush(mem, clip, out);
                return Some(acc);
            }
            Walk::Rect { rect, stipple, opaque } => CrimeRe::rect_blocks(mem, clip, rect, stipple, opaque, |mem, b| out(mem, b, &NO_COV)),
        }
        None
    }
}

/// What a worker needs of a primitive: its registers and its kernel.
pub(super) struct Job {
    pub(super) regs: PipeRegs,
    pub(super) kernel: Kernel,
}

/// A block of a primitive: its place, masks, bin, coverage (an index into
/// the pool's coverage ring, or `u32::MAX`) and its order in the
/// primitive (blocks are grouped by bin, keeping that order within one).
#[derive(Clone, Copy, Default)]
struct Rec {
    x: u16,
    y: u16,
    bin: u32,
    cov: u32,
    seq: u32,
    mask: u64,
    fg: u64,
}

/// A slot of the ring: one primitive, and where its blocks and coverage
/// start in the pool's rings (positions counted from the start, not
/// wrapped).
#[derive(Default)]
struct Slot {
    job: Option<Job>,
    rec_start: u64,
    cov_start: u64,
    /// The primitive's compiled kernel's context (`Pool::reserve_ctx`).
    ctx: super::jit::Ctx,
}

/// A bin queue entry: blocks `start..start + len` of the block ring, all of
/// slot `slot`.
#[derive(Clone, Copy, Default)]
struct Ent {
    slot: u32,
    start: u32,
    len: u32,
}

/// One bin's queue of entries: appended by the raster thread, run by the
/// worker that owns the bin.
#[repr(C, align(64))]
struct Bin {
    head: AtomicU64,
    tail: AtomicU64,
    /// On the ready queue or owned by a worker.
    scheduled: AtomicBool,
}

/// Slots in the ring.
const RING: usize = 1024;
/// Entries the bin queues hold in all.
const QUEUE_BUDGET: usize = 1 << 20;
/// The grid the bins cover, in pixels; coordinates wrap onto it (pixels
/// that far apart then share a bin, which only orders them). A tile TLB
/// reaches 2048 rows and 2048 to 8192 columns.
const GRID_W: u32 = 4096;
const GRID_H: u32 = 2048;
/// The block ring, and the most blocks one primitive makes: a triangle's
/// box is at most 4096 pixels square, 512 x 512 blocks, a rectangle 4097
/// (513 x 513); lines and points make at most `ACC_BLOCKS`. A primitive's
/// blocks lie contiguous in the ring: one that would run past its end
/// starts again at the beginning.
const REC_RING: usize = 1 << 19;
const MAX_RECS: usize = 513 * 513;
/// The coverage ring: one entry per block of an antialiased line.
const COV_RING: usize = 1 << 16;
const MAX_COVS: usize = block::ACC_BLOCKS;
/// How long a waiting thread spins before it yields.
const SPINS: u32 = 2000;
/// How long an idle worker looks for a bin before it sleeps. Waking a
/// sleeper costs the raster thread a system call; the guest draws a little
/// and comes back, over and over, so a worker waits for it a while.
const IDLE_SPIN: std::time::Duration = std::time::Duration::from_micros(100);

/// The pool's sleep.
#[derive(Default)]
struct Waiter {
    sleepers: AtomicU32,
    m: std::sync::Mutex<()>,
    cv: std::sync::Condvar,
}

impl Waiter {
    /// Sleep unless `more` (read after the count is up) or exit.
    fn sleep(&self, more: impl Fn() -> bool, exit: &AtomicBool) {
        let g = self.m.lock().unwrap();
        self.sleepers.fetch_add(1, SeqCst);
        let g = if !more() && !exit.load(SeqCst) { self.cv.wait(g).unwrap() } else { g };
        self.sleepers.fetch_sub(1, SeqCst);
        drop(g);
    }

    /// Wake a sleeper, if any; the caller has just published work with
    /// SeqCst.
    fn wake(&self, all: bool) {
        if self.sleepers.load(SeqCst) != 0 {
            let _g = self.m.lock().unwrap();
            if all {
                self.cv.notify_all();
            } else {
                self.cv.notify_one();
            }
        }
    }
}

pub(super) struct Pool {
    ring: Box<[UnsafeCell<Slot>]>,
    /// Each slot's bins still to run it.
    refs: Box<[AtomicU32]>,
    /// Slots written, and slots retired.
    staged: CachePadded<AtomicU64>,
    tail: CachePadded<AtomicU64>,
    bins: Box<[Bin]>,
    queues: Box<[UnsafeCell<Ent>]>,
    /// Every queued primitive's blocks and coverage, and where the next
    /// primitive's go (raster thread only).
    recs: Box<[UnsafeCell<Rec>]>,
    covs: Box<[UnsafeCell<[u8; 64]>]>,
    rec_head: AtomicU64,
    cov_head: AtomicU64,
    /// Bins a grid row, log2 of the bin size, entries a bin queue.
    grid_w: usize,
    grid_h: usize,
    log2: u32,
    queue: u64,
    ready: crossbeam_queue::ArrayQueue<u32>,
    waiter: Waiter,
    /// Workers looking for a bin, not asleep.
    spinning: AtomicU32,
    exit: AtomicBool,
    threads: std::sync::Mutex<Vec<JoinHandle<()>>>,
    /// The worker count and bin size, for `re status`.
    pub(super) workers: usize,
    pub(super) bin: u32,
}

// SAFETY: a slot is written by the raster thread before any of its entries
// goes on a bin queue and only read after, until every bin has run it and
// the raster thread retires it. A queue entry is written by the raster
// thread before it moves the bin's head past it and read by the bin's one
// owner after.
unsafe impl Sync for Pool {}
unsafe impl Send for Pool {}

impl Pool {
    /// Start `workers` threads, each drawing through its own window from
    /// `ram`, on bins `bin` pixels square (a power of two, 32 to 128).
    pub(super) fn start(ram: &O2Memory, workers: usize, bin: u32) -> Arc<Pool> {
        let bin = bin.clamp(32, 128).next_power_of_two();
        let (grid_w, grid_h) = ((GRID_W / bin) as usize, (GRID_H / bin) as usize);
        let nbins = grid_w * grid_h;
        let queue = (QUEUE_BUDGET / nbins).clamp(16, 4096).next_power_of_two() as u64;
        let p = Arc::new(Pool {
            ring: (0..RING).map(|_| UnsafeCell::new(Slot::default())).collect(),
            refs: (0..RING).map(|_| AtomicU32::new(0)).collect(),
            staged: Default::default(),
            tail: Default::default(),
            bins: (0..nbins).map(|_| Bin { head: AtomicU64::new(0), tail: AtomicU64::new(0), scheduled: AtomicBool::new(false) }).collect(),
            queues: (0..nbins * queue as usize).map(|_| UnsafeCell::new(Ent::default())).collect(),
            recs: (0..REC_RING).map(|_| UnsafeCell::new(Rec::default())).collect(),
            covs: (0..COV_RING).map(|_| UnsafeCell::new([0; 64])).collect(),
            rec_head: AtomicU64::new(0),
            cov_head: AtomicU64::new(0),
            grid_w,
            grid_h,
            log2: bin.trailing_zeros(),
            queue,
            ready: crossbeam_queue::ArrayQueue::new(nbins),
            waiter: Waiter::default(),
            spinning: AtomicU32::new(workers as u32),
            exit: AtomicBool::new(false),
            threads: std::sync::Mutex::new(Vec::new()),
            workers,
            bin,
        });
        let mut threads = p.threads.lock().unwrap();
        for i in 0..workers {
            let (c, mut mem) = (p.clone(), ram.window());
            threads.push(std::thread::Builder::new().name(format!("CRIME-RE-{i}")).spawn(move || c.run_worker(&mut mem)).expect("CRIME-RE worker"));
        }
        drop(threads);
        p
    }

    /// The bin holding pixel (x, y).
    #[inline(always)]
    fn bin_of(&self, x: u32, y: u32) -> u32 {
        ((((y >> self.log2) as usize & (self.grid_h - 1)) * self.grid_w) + ((x >> self.log2) as usize & (self.grid_w - 1))) as u32
    }

    // The raster thread's side.

    /// Queue a primitive: `job`, and the blocks `walk` makes, cut by
    /// `clip`. `mem` is the raster thread's, for the walk and for running
    /// bins while it waits for room.
    /// Queue a primitive; a line or point's accumulator comes back (`Walk::run`).
    pub(super) fn submit(&self, mem: &mut RamWindow, job: Job, walk: Walk, clip: &Clip) -> Option<BlockAcc> {
        let staged = self.staged.load(Relaxed);
        if staged - self.tail.load(Relaxed) >= RING as u64 {
            self.wait(mem, |p| staged - p.tail.load(Relaxed) >= RING as u64);
        }
        let idx = staged as usize & (RING - 1);
        // Room in the rings for any primitive, contiguous.
        let wrap = |pos: u64, ring: usize, max: usize| if (pos as usize & (ring - 1)) + max > ring { (pos | (ring as u64 - 1)) + 1 } else { pos };
        let rpos = wrap(self.rec_head.load(Relaxed), REC_RING, MAX_RECS);
        let cpos = wrap(self.cov_head.load(Relaxed), COV_RING, MAX_COVS);
        if !self.has_room(rpos, cpos) {
            self.wait(mem, |p| !p.has_room(rpos, cpos));
        }
        // SAFETY: the slot is retired and on no bin's queue: only the
        // raster thread reaches it.
        let s = unsafe { &mut *self.ring[idx].get() };
        let takes_cov = job.kernel.takes_cov();
        s.job = Some(job);
        s.rec_start = rpos;
        s.cov_start = cpos;
        let (rbase, cbase) = (rpos as usize & (REC_RING - 1), cpos as usize & (COV_RING - 1));
        let (mut n, mut nc) = (0usize, 0usize);
        let acc = walk.run(mem, clip, |_, b, c| {
            // SAFETY: `has_room` left MAX_RECS / MAX_COVS entries from the
            // bases free of every queued primitive's, and no primitive
            // makes more.
            let cov = if takes_cov {
                unsafe { *self.covs[cbase + nc].get() = *c };
                nc += 1;
                (cbase + nc - 1) as u32
            } else {
                u32::MAX
            };
            unsafe { *self.recs[rbase + n].get() = Rec { x: b.x as u16, y: b.y as u16, bin: self.bin_of(b.x, b.y), cov, seq: n as u32, mask: b.mask, fg: b.fg } };
            n += 1;
        });
        self.rec_head.store(rpos + n as u64, Relaxed);
        self.cov_head.store(cpos + nc as u64, Relaxed);
        // SAFETY: as above; the workers read these blocks only once their
        // entries are queued, below.
        let recs = unsafe { std::slice::from_raw_parts_mut(self.recs[rbase].get(), n) };
        // Group the blocks by bin, keeping their order within one (a line
        // can make a block twice), in place.
        let first = recs.first().map(|r| r.bin);
        if recs.iter().any(|r| Some(r.bin) != first) {
            recs.sort_unstable_by_key(|r| (r.bin, r.seq));
        }
        let recs: &[Rec] = recs;
        let mut runs = 0u32;
        let mut prev = None;
        for r in recs {
            if prev != Some(r.bin) {
                runs += 1;
                prev = Some(r.bin);
            }
        }
        self.refs[idx].store(runs, Relaxed);
        self.staged.store(staged + 1, Release);
        let mut start = 0;
        while start < recs.len() {
            let bin = recs[start].bin;
            let mut end = start + 1;
            while end < recs.len() && recs[end].bin == bin {
                end += 1;
            }
            self.enqueue(mem, bin as usize, Ent { slot: idx as u32, start: (rbase + start) as u32, len: (end - start) as u32 });
            start = end;
        }
        acc
    }

    /// The context of the next primitive's kernel, in the slot it will
    /// take: once that slot's last primitive has retired, only the raster
    /// thread reaches it until the primitive is queued.
    pub(super) fn reserve_ctx(&self, mem: &mut RamWindow) -> *mut super::jit::Ctx {
        let staged = self.staged.load(Relaxed);
        if staged - self.tail.load(Relaxed) >= RING as u64 {
            self.wait(mem, |p| staged - p.tail.load(Relaxed) >= RING as u64);
        }
        // SAFETY: retired, as above; the pointer stays valid as long as the
        // pool, and is read by workers only while the slot is queued.
        unsafe { std::ptr::addr_of_mut!((*self.ring[staged as usize & (RING - 1)].get()).ctx) }
    }

    /// Whether the rings have room for a primitive's blocks from `rpos`
    /// and coverage from `cpos`: the oldest queued primitive's start, or
    /// the rings' heads when none is queued, at least a whole ring behind
    /// the most it can make.
    fn has_room(&self, rpos: u64, cpos: u64) -> bool {
        let (t, staged) = (self.tail.load(Acquire), self.staged.load(Relaxed));
        let (rl, cl) = if t == staged {
            (rpos, cpos)
        } else {
            // SAFETY: the raster thread wrote the slot's starts; workers
            // only read it.
            let s = unsafe { &*self.ring[t as usize & (RING - 1)].get() };
            (s.rec_start, s.cov_start)
        };
        rpos + (MAX_RECS as u64) - rl <= REC_RING as u64 && cpos + (MAX_COVS as u64) - cl <= COV_RING as u64
    }

    /// Append `e` to bin t's queue, and put the bin on the ready queue
    /// unless it is there or owned.
    #[inline]
    fn enqueue(&self, mem: &mut RamWindow, t: usize, e: Ent) {
        let bin = &self.bins[t];
        let head = bin.head.load(Relaxed);
        if head - bin.tail.load(Acquire) >= self.queue {
            self.wait(mem, |p| head - p.bins[t].tail.load(Acquire) >= p.queue);
        }
        // SAFETY: the entry is past the bin's tail: only the raster thread
        // reaches it until the head moves past it.
        unsafe { *self.queues[t * self.queue as usize + (head & (self.queue - 1)) as usize].get() = e };
        bin.head.store(head + 1, SeqCst);
        if !bin.scheduled.swap(true, SeqCst) {
            self.ready.push(t as u32).expect("a bin on the ready queue once");
            // A sleeper only when the spinning workers cannot take it all.
            // A worker going to sleep lowers `spinning` before it looks at
            // the ready queue a last time, so one of the two sees the other.
            std::sync::atomic::fence(SeqCst);
            if self.ready.len() > self.spinning.load(SeqCst) as usize {
                self.waiter.wake(false);
            }
        }
    }

    /// Retire the slots every bin has run, in order.
    fn retire(&self) {
        let mut t = self.tail.load(Relaxed);
        let staged = self.staged.load(Relaxed);
        while t < staged && self.refs[t as usize & (RING - 1)].load(Acquire) == 0 {
            t += 1;
        }
        self.tail.store(t, Release);
    }

    /// The sequence number the next primitive queued takes.
    pub(super) fn staged(&self) -> u64 {
        self.staged.load(Relaxed)
    }

    /// Wait until primitive `seq` has retired, running ready bins meanwhile.
    /// A number not queued yet has nothing to wait for (`StateRing` gives
    /// the number a primitive would take, and a copy never takes it).
    pub(super) fn wait_retired(&self, mem: &mut RamWindow, seq: u64) {
        if seq >= self.staged.load(Relaxed) {
            return;
        }
        self.retire();
        if self.tail.load(Acquire) <= seq {
            self.wait(mem, |p| p.tail.load(Acquire) <= seq);
        }
    }

    /// Whether every primitive queued has been drawn. Raster thread only.
    pub(super) fn idle(&self) -> bool {
        self.retire();
        self.tail.load(Acquire) == self.staged.load(Relaxed)
    }

    /// Run one ready bin, if there is one, through `mem`.
    pub(super) fn help(&self, mem: &mut RamWindow) -> bool {
        match self.ready.pop() {
            Some(t) => {
                self.run_bin(t, mem);
                true
            }
            None => false,
        }
    }

    /// Wait while `busy`, running ready bins meanwhile.
    #[cold]
    fn wait(&self, mem: &mut RamWindow, busy: impl Fn(&Self) -> bool) {
        let mut spins = 0u32;
        loop {
            self.retire();
            if !busy(self) {
                return;
            }
            if self.help(mem) {
                spins = 0;
                continue;
            }
            spins += 1;
            if spins < SPINS {
                std::hint::spin_loop();
            } else if spins < SPINS + 200 {
                std::thread::yield_now();
            } else {
                // The room frees when a worker retires a bin, and on a
                // small host a yield-spinning raster thread takes cores
                // from those workers. Park in short slices instead; the
                // loop rechecks (and runs any bin that lands) each slice.
                std::thread::park_timeout(std::time::Duration::from_micros(50));
            }
        }
    }

    /// Wait until every primitive queued has been drawn, so memory is the
    /// raster thread's again.
    pub(super) fn drain(&self, mem: &mut RamWindow) {
        let target = self.staged.load(Relaxed);
        self.wait(mem, |p| p.tail.load(Acquire) != target);
    }

    /// Stop the workers once everything has run.
    pub(super) fn stop(&self, mem: &mut RamWindow) {
        self.drain(mem);
        self.exit.store(true, SeqCst);
        self.waiter.wake(true);
        for t in self.threads.lock().unwrap().drain(..) {
            let _ = t.join();
        }
    }

    // The workers.

    /// An idle worker looks at the ready queue less and less often (up to
    /// about a microsecond apart, then yielding between looks): every look
    /// pulls the queue's lines away from the raster thread, and three
    /// workers looking without pause made the desktop replay three times
    /// slower than two.
    fn run_worker(&self, mem: &mut RamWindow) {
        let mut idle_since = None;
        let backoff = crossbeam_utils::Backoff::new();
        loop {
            if self.help(mem) {
                idle_since = None;
                backoff.reset();
                continue;
            }
            if self.exit.load(SeqCst) {
                return;
            }
            if !backoff.is_completed() {
                backoff.snooze();
                continue;
            }
            let since = *idle_since.get_or_insert_with(std::time::Instant::now);
            if since.elapsed() < IDLE_SPIN {
                backoff.snooze();
                continue;
            }
            self.spinning.fetch_sub(1, SeqCst);
            std::sync::atomic::fence(SeqCst);
            self.waiter.sleep(|| !self.ready.is_empty(), &self.exit);
            self.spinning.fetch_add(1, SeqCst);
            idle_since = None;
            backoff.reset();
        }
    }

    /// Own bin t: run its entries in order until its queue is empty.
    fn run_bin(&self, t: u32, mem: &mut RamWindow) {
        let bin = &self.bins[t as usize];
        mem.begin();
        loop {
            let head = bin.head.load(Acquire);
            let mut c = bin.tail.load(Relaxed);
            while c < head {
                // SAFETY: the raster thread wrote the entry before moving
                // the head past it.
                let e = unsafe { *self.queues[t as usize * self.queue as usize + (c & (self.queue - 1)) as usize].get() };
                // SAFETY: on this bin's queue, so written and not retired.
                let s = unsafe { &*self.ring[e.slot as usize].get() };
                let job = s.job.as_ref().expect("a queued slot has its job");
                for k in e.start as usize..(e.start + e.len) as usize {
                    // SAFETY: the slot's blocks, written before its entries
                    // were queued and kept until it retires.
                    let r = unsafe { &*self.recs[k].get() };
                    let b = Block8 { x: r.x as u32, y: r.y as u32, mask: r.mask, fg: r.fg };
                    let cov = if r.cov == u32::MAX { &NO_COV } else { unsafe { &*self.covs[r.cov as usize].get() } };
                    job.kernel.block(&job.regs, mem, &b, cov);
                }
                // The pages written get new generations before the entry
                // counts as done.
                mem.end();
                self.refs[e.slot as usize].fetch_sub(1, Release);
                c += 1;
                bin.tail.store(c, Release);
            }
            bin.scheduled.store(false, SeqCst);
            if bin.head.load(SeqCst) == c || bin.scheduled.swap(true, SeqCst) {
                return;
            }
        }
    }
}
