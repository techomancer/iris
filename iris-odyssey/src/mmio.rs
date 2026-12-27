//! The MMIO aperture: write dispatch, which accesses wait for drawing, and the
//! locks the board is reached through.
//!
//! Ported from hw/misc/sgi-odyssey.c and the shared SGI graphics code in jamesbraid/qemu-sgi-origami.


use crate::devlog::LogModule;
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use super::board::Board;
use super::consts::{
    backend, cmd, ctx, flctl, host, i2c, intr, mem, nic, route, stats, swap, ODSY_BOARD_EXTRA,
    ODSY_BUZZ_1, ODSY_BUZZ_2, ODSY_BUZZ_3, ODSY_BUZZ_4, ODSY_BUZZ_5, ODSY_BUZZ_6, ODSY_CONTROL,
    ODSY_DISPLAYED_BUFFER, ODSY_ERROR_ADDR_LOWER, ODSY_ERROR_ADDR_UPPER, ODSY_ERROR_COMMAND,
    ODSY_IDENTITY, ODSY_INT_DEST_LOWER, ODSY_INT_DEST_UPPER, ODSY_PATCH_CMD_FIFO,
    ODSY_PATCH_CMD_READ, ODSY_RESET_CONTROL, ODSY_STATUS, ODSY_STATUS0, ODSY_SW_TOKEN,
    ODSY_USER_CMD_FIFO, ODSY_XT_REQ_TIMEOUT, ODSY_BLOCK_END,
};
use super::display_fifo::{display_fifo_access, DisplayFifo};
use super::fifo::CommandFifo;
use super::interface::{front_mmio_read, front_mmio_write, front_register, HostInterface};
use super::raster_unit::RasterQueue;
use super::reader::DisplayShared;
use super::record::{RecHandle, RecSlot, Recorder};
use super::registers::reg;
use super::trace::{Trace, TRACE_CPU};
impl Board {
    pub fn write_dispatch(&mut self, addr: u64, value: u64, size: u32) {
        let sequence = self.trace_sequence;
        self.trace_sequence = sequence.wrapping_add(1);
        crate::dlog_dev!(LogModule::Odyssey, "sgi-odyssey: MMIO write seq {} offset {:#x} size {} value {:#x}", sequence, addr, size, value);

        if display_fifo_access(addr, size, true) {
            self.display_fifo.lock().write(value, size);
            return;
        }
        if addr == ctx::SWITCH_PORT && size == 8 {
            self.ctx_switch(value);
            return;
        }
        if addr == cmd::FIFO {
            self.selftest_track(cmd::FIFO, size, value);
            self.cmd.from_kernel = true;
            self.cmd_fifo_write(value, size);
            return;
        }
        if addr == ODSY_USER_CMD_FIFO || addr == ODSY_PATCH_CMD_FIFO {
            // The user-mapped command FIFOs (+0x100000 and patch 4103/4104
            // +0x120000) have the kernel port's grammar without the self-test.
            self.cmd.from_kernel = false;
            self.cmd_fifo_write(value, size);
            return;
        }

        // Registers that do not wait for the board's work live in the front
        // (interface.rs).
        if front_register(addr, size, true) {
            let mut f = self.front.lock();
            // Where in the command stream this store falls, for a swap arm.
            f.stream_pos = self.fifo.pushed();
            f.write(addr, value, size);
            return;
        }

        match reg(addr, size) {
            Some(ODSY_RESET_CONTROL) => {
                crate::dlog!(
                    LogModule::Odyssey,
                    "sgi-odyssey: write of {:#x} to the reset control register accepted; its effect is unknown",
                    value
                );
            }
            Some(mem::CONTROL) => self.memory_control(value as u32),
            Some(flctl::CONFIG) => self.widget.flctl_config = value as u32,
            Some(ODSY_BUZZ_1) => self.widget.buzz[0] = value as u32,
            Some(ODSY_BUZZ_2) => self.widget.buzz[1] = value as u32,
            Some(ODSY_BUZZ_3) => self.widget.buzz[2] = value as u32,
            Some(ODSY_BUZZ_4) => self.widget.buzz[3] = value as u32,
            Some(ODSY_BUZZ_5) => self.widget.buzz[4] = value as u32,
            Some(ODSY_BUZZ_6) => self.widget.buzz[5] = value as u32,
            Some(r) if ODSY_BOARD_EXTRA.contains(&r) => {
                if let Some(idx) = ODSY_BOARD_EXTRA.iter().position(|&x| x == r) {
                    self.widget.board_extra[idx] = value as u32;
                }
            }
            Some(nic::PROM | nic::KERNEL) => self.nic_slot(value as u32),
            Some(host::WRITE_ADDR_UPPER) => {
                self.query_cancel();
                self.widget.host_write_addr_upper = value as u32;
            }
            Some(host::WRITE_ADDR_LOWER) => {
                self.query_cancel();
                self.widget.host_write_addr_lower = value as u32;
            }
            Some(stats::ADDR_UPPER | stats::ADDR_LOWER | stats::CONTROL) => {
                if addr == stats::ADDR_UPPER {
                    self.widget.stats_addr_upper = value as u32;
                } else if addr == stats::ADDR_LOWER {
                    self.widget.stats_addr_lower = value as u32;
                } else {
                    self.widget.stats_control = value as u32;
                }
                if value != 0 && !self.diag.stats_reported {
                    self.diag.stats_reported = true;
                    crate::dlog!(
                        LogModule::Odyssey,
                        "sgi-odyssey: statistics region word {:#x} at {:#x} stored; the board's writes into the region are not modeled",
                        value as u32,
                        addr
                    );
                }
            }
            Some(ctx::SHADOW_ADDR_UPPER) => {
                self.query_cancel();
                self.widget.ctx_shadow_addr_upper = value as u32;
            }
            Some(ctx::SHADOW_ADDR_LOWER) => {
                self.query_cancel();
                self.widget.ctx_shadow_addr_lower = value as u32;
            }
            Some(mem::CONFIG
            | i2c::MAIN_CMD_READ
            | i2c::MAIN_STATUS_READ
            | i2c::OPT_CMD_READ
            | i2c::OPT_STATUS_READ
            | backend::VERSION) => {
                crate::dlog!(LogModule::Odyssey, "sgi-odyssey: write of {:#x} to the read-only register at {:#x}", value, addr);
            }
            _ => self.unimplemented(addr, size, true),
        }
    }

    // Command work after the store.
    //
    // The board draws a primitive after the store that completes it has
    // finished: the processor goes on, and the driver learns of completion from
    // a host-write fence, the context-switch word in guest memory, or an
    // interrupt. A model that draws inside the store keeps the processor from
    // its scheduler tick for as long as the draw takes, and the guest does not
    // make up lost ticks.
    //
    // So every store that joins the command stream waits in a queue, in
    // order, and the board's thread (worker.rs) runs it. Accesses that must
    // see the drawing are answered busy until the queue is empty
    // (BoardLocks::bus_read) or, with no thread running (unit tests), run what
    // is queued first (Board::work_drain).

}

pub(super) fn fifo_port(addr: u64) -> bool {
    addr == ODSY_USER_CMD_FIFO || addr == cmd::FIFO || addr == ODSY_PATCH_CMD_FIFO
}

/// The stores that join the command stream: the two command-FIFO ports, and
/// the kernel's context switch, the shadow address it names and the switch
/// store itself.
pub(super) fn command_store(addr: u64, size: u32) -> bool {
    fifo_port(addr)
        || (addr == ctx::SWITCH_PORT && size == 8)
        || matches!(reg(addr, size), Some(ctx::SHADOW_ADDR_UPPER | ctx::SHADOW_ADDR_LOWER))
}

/// A read of the level word `0x106c`, which never waits: it is a plain load
/// of live levels. The make-current and detach readers discard it, and the
/// drain waits poll bits 15:7 until they read 0, which the live level
/// does once the board has run the queue.
pub(super) fn level_word(addr: u64, size: u32) -> bool {
    reg(addr, size) == Some(mem::CONFIG)
}

/// Accesses that need not wait for the queued stores, and act on the board
/// as it stands. Inferred from what a driver does while the board works,
/// not measured on a board; every other access waits.
pub(super) fn access_waits(addr: u64, size: u32, write: bool) -> bool {
    if fifo_port(addr) {
        return !write;
    }
    // The display FIFO is its own path to the back end, with no wait for
    // the command FIFO (display_fifo.rs).
    if display_fifo_access(addr, size, write) {
        return false;
    }
    // The crosstalk widget's configuration block (identity, status, errors,
    // control, link, interrupt routing) is the bus interface's, not the
    // drawing's. The driver and the crosstalk code read and write it with
    // their interrupts masked, so it must never wait (an access refused
    // there keeps the guest's clock tick off for the drain).
    if addr < ODSY_BLOCK_END {
        return false;
    }
    let Some(r) = reg(addr, size) else {
        // Outside the modeled registers only the context-switch port does
        // anything; the rest is logged and answers zero, so it need not
        // wait.
        return write && addr == ctx::SWITCH_PORT;
    };
    !matches!(
        r,
        ODSY_IDENTITY
            | ODSY_STATUS
            | ODSY_ERROR_ADDR_UPPER
            | ODSY_ERROR_ADDR_LOWER
            | ODSY_CONTROL
            | ODSY_XT_REQ_TIMEOUT
            | ODSY_INT_DEST_UPPER
            | ODSY_INT_DEST_LOWER
            | ODSY_ERROR_COMMAND
            | ODSY_STATUS0
            | intr::FLAGS
            | intr::CLEAR
            | intr::ENABLE_SET
            | intr::ENABLE_CLEAR
            | route::DEST_UPPER
            | route::DEST_LOWER
            | route::VECTORS
            | ODSY_SW_TOKEN
            // The word is stored, not routed, with no wait; making the processor wait on it modelled nothing.
            | flctl::TARGET
            | swap::ARM
            | swap::PENDING
            | swap::CONTROL
            | swap::CONTROL_COMPANION
            | ODSY_DISPLAYED_BUFFER
            // Read-and-discard bus flush issued after FIFO tag writes; never stalls the pipeline.
            | ODSY_PATCH_CMD_READ
    )
}

impl Board {
    /// A read of the board's state.
    pub fn mmio_read(&mut self, addr: u64, size: u32) -> u64 {
        if access_waits(addr, size, false) && !level_word(addr, size) {
            // The stores before it and the raster work they handed on.
            if self.work_pending() {
                self.work_drain(addr);
            }
            self.raster_wait();
        }
        self.read(addr, size)
    }
}

impl Board {
    /// A store to the board's state.
    pub fn mmio_write(&mut self, addr: u64, value: u64, size: u32) {
        let queued = command_store(addr, size) && self.fifo.queues() && self.fifo.push(&self.front, addr, value, size);
        if queued {
            // With no board thread running the storing caller runs it.
            if !self.fifo.running.load(std::sync::atomic::Ordering::SeqCst) && !self.fifo.held() {
                self.work_drain(addr);
            }
        } else if command_store(addr, size) {
            // The queue is full and nobody waits for room (a caller other
            // than the bus): run what waits and then this store, in order.
            self.work_drain(addr);
            self.write_dispatch(addr, value, size);
        } else {
            if access_waits(addr, size, true) && self.work_pending() {
                self.work_drain(addr);
            }
            self.write_dispatch(addr, value, size);
        }
    }
}

/// The board's state, which the front end's thread owns. There is no lock
/// between the processor and the front end: the board's units reach their
/// memory and registers at the same time, and software orders them. Here
/// that order is the command FIFO (stores run in arrival order on the
/// board's thread), the waiting accesses (a processor's read or store that
/// must see the drawing is answered busy until the FIFO and the raster queue
/// are empty, so the board's thread is idle when the processor touches the
/// state), and the host interface's registers, which the processor reaches
/// without waiting (`HostInterface`).
///
/// Processors are serialised against each other by `BoardLocks::submit`, as
/// MGRAS's producers are by its `submit` lock: a processor holds it across
/// its busy check and its access, and across a command push, so a second
/// processor's push cannot wake the board's thread under a first
/// processor's access. The board's thread and the raster thread never take
/// it, so it adds no wait for drawing.
///
/// A processor access that does not wait and reaches the board (the level
/// word, the back-end read window, an unmodelled offset) still borrows the
/// whole board while the board's thread may run: it reads words the thread
/// writes only in whole stores, or atomics, and shows the old or the new
/// value. That is the other boards' tolerated racy read, not a lock.
pub(super) struct BoardCell(std::cell::UnsafeCell<Box<Board>>);

// SAFETY: see the type's comment: the board's thread owns the state while it
// runs stores; a processor touches it holding `submit` after the waiting
// accesses have drained the FIFO and the raster queue, with the machine
// stopped, or for the whole-word reads above. This is the other boards'
// contract between a CPU thread and an engine's FIFO.
unsafe impl Sync for BoardCell {}
unsafe impl Send for BoardCell {}

impl BoardCell {
    pub fn new(b: Box<Board>) -> Self {
        BoardCell(std::cell::UnsafeCell::new(b))
    }

    /// The board, for the thread that may touch it now: the board's thread
    /// running stores, a processor through `BoardLocks::board()`, or the
    /// only thread using the board (machine stopped, tests). Dereferencing
    /// it is the caller's claim to be that thread.
    pub(super) fn get(&self) -> *mut Board {
        // The box never moves, so the pointer is the board's for its life.
        // SAFETY: a place, not a reference: nothing is borrowed here.
        unsafe { std::ptr::addr_of_mut!(**self.0.get()) }
    }
}

/// The board for a processor, with the other processors held off
/// (`BoardLocks::submit`), as MGRAS's `FrontGuard` holds its front lock.
pub(super) struct BoardGuard<'a> {
    _cpu: crate::locks::SpinGuard<'a, ()>,
    board: &'a mut Board,
}

impl std::ops::Deref for BoardGuard<'_> {
    type Target = Board;
    fn deref(&self) -> &Board { self.board }
}

impl std::ops::DerefMut for BoardGuard<'_> {
    fn deref_mut(&mut self) -> &mut Board { self.board }
}

/// What a processor's access goes through: the host interface's lock, the
/// board's state, and the queues behind them.
#[derive(Clone)]
pub(super) struct BoardLocks {
    pub(super) board: Arc<BoardCell>,
    /// Serialises the processors' accesses to the board against each other
    /// (see `BoardCell`). Never held by the board's thread or the raster
    /// thread.
    submit: Arc<crate::locks::SpinLock<()>>,
    pub front: Arc<Mutex<HostInterface>>,
    pub fifo: Arc<CommandFifo>,
    pub raster: Arc<RasterQueue>,
    pub refusals: Arc<RefusalStats>,
    /// What the display thread reads of the board.
    pub shared: Arc<DisplayShared>,
    /// The display FIFO, which a processor reaches without the board.
    pub display_fifo: Arc<Mutex<DisplayFifo>>,
    /// The recording of the bus accesses (record.rs): taken after `submit`.
    pub rec: RecHandle,
    /// The annotated trace (trace.rs).
    pub trace: Arc<Trace>,
}

/// Why the bus answered busy.
#[derive(Clone, Copy)]
pub(super) enum Refusal {
    /// A read behind command stores still in the FIFO.
    ReadFifo,
    /// A read behind raster work still queued.
    ReadRaster,
    /// A command store with the host ring full.
    StoreFull,
    /// A store that waits for the FIFO to drain.
    StoreWaits,
}

impl Refusal {
    const NAMES: [&'static str; 4] = ["read-fifo-pending", "read-raster-pending", "store-ring-full", "store-waits-fifo"];
}

const REFUSAL_SLOTS: usize = 512;

/// Standing counters of the accesses the bus answered busy, by reason and
/// by the aperture offset and width: lock-free, so the processor's threads
/// count without waiting. Read by the monitor's `vpro refusals`. The table
/// is open addressed; a key that finds it full is counted in `lost`.
///
/// Each row also keeps its longest streak: the host time from an access's
/// first refusal until the processor completes that same access, whatever it
/// ran in between. The processor takes its enabled interrupts between
/// retries, so a long streak is harmless where the guest retries with them
/// enabled, and holds off its clock tick, and so its scheduler, for that
/// long where it retries with them masked.
pub(super) struct RefusalStats {
    keys: [AtomicU64; REFUSAL_SLOTS],
    counts: [AtomicU64; REFUSAL_SLOTS],
    longest_ns: [AtomicU64; REFUSAL_SLOTS],
    lost: AtomicU64,
    /// The access refused and not yet completed, if any.
    streak: Mutex<Option<Streak>>,
    streak_open: std::sync::atomic::AtomicBool,
}

/// An access the bus refused, from its first refusal: the row it counts in.
struct Streak {
    addr: u64,
    size: u32,
    write: bool,
    slot: usize,
    start: std::time::Instant,
}

impl RefusalStats {
    pub fn new() -> Self {
        Self {
            keys: std::array::from_fn(|_| AtomicU64::new(0)),
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            longest_ns: std::array::from_fn(|_| AtomicU64::new(0)),
            lost: AtomicU64::new(0),
            streak: Mutex::new(None),
            streak_open: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Count one refusal. The key is the reason, width and offset, plus one
    /// so that zero means an empty slot.
    pub fn note(&self, why: Refusal, addr: u64, size: u32) {
        let key = (((why as u64) << 56) | ((size as u64) << 48) | addr) + 1;
        let mut i = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize % REFUSAL_SLOTS;
        for _ in 0..REFUSAL_SLOTS {
            let k = self.keys[i].load(Ordering::Relaxed);
            if k == key || (k == 0 && self.keys[i].compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed).map_or_else(|c| c == key, |_| true)) {
                self.counts[i].fetch_add(1, Ordering::Relaxed);
                self.open_streak(i, addr, size, matches!(why, Refusal::StoreFull | Refusal::StoreWaits));
                return;
            }
            i = (i + 1) % REFUSAL_SLOTS;
        }
        self.lost.fetch_add(1, Ordering::Relaxed);
    }

    /// Start timing a refused access, unless it is the one already timed.
    fn open_streak(&self, slot: usize, addr: u64, size: u32, write: bool) {
        let mut s = self.streak.lock();
        if s.as_ref().is_some_and(|s| s.addr == addr && s.size == size && s.write == write) {
            return;
        }
        *s = Some(Streak { addr, size, write, slot, start: std::time::Instant::now() });
        self.streak_open.store(true, Ordering::Relaxed);
        crate::pf_level!(crate::perfetto::events::ODSY_BUSY_LEVEL, crate::perfetto::events::ODSY_BUSY, true, addr);
    }

    /// The processor completed an access: when it is the one refused, its
    /// streak ends. Another access completing (an interrupt handler's, say)
    /// leaves the streak running.
    #[inline]
    pub fn served(&self, addr: u64, size: u32, write: bool) {
        if !self.streak_open.load(Ordering::Relaxed) {
            return;
        }
        let mut s = self.streak.lock();
        if let Some(st) = s.as_ref().filter(|st| st.addr == addr && st.size == size && st.write == write) {
            self.longest_ns[st.slot].fetch_max(st.start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            *s = None;
            self.streak_open.store(false, Ordering::Relaxed);
            crate::pf_level!(crate::perfetto::events::ODSY_BUSY_LEVEL, crate::perfetto::events::ODSY_BUSY, false);
        }
    }

    pub fn reset(&self) {
        for c in self.counts.iter().chain(&self.longest_ns) {
            c.store(0, Ordering::Relaxed);
        }
        self.lost.store(0, Ordering::Relaxed);
    }

    /// Totals by reason, then each offset by count, largest first.
    pub fn report(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        let mut rows: Vec<(u64, u64, u64)> = (0..REFUSAL_SLOTS)
            .filter_map(|i| {
                let (k, c) = (self.keys[i].load(Ordering::Relaxed), self.counts[i].load(Ordering::Relaxed));
                (k != 0 && c != 0).then(|| (k - 1, c, self.longest_ns[i].load(Ordering::Relaxed)))
            })
            .collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1));
        let mut totals = [0u64; Refusal::NAMES.len()];
        for (k, c, _) in &rows {
            totals[(k >> 56) as usize] += c;
        }
        for (name, t) in Refusal::NAMES.iter().zip(totals) {
            writeln!(w, "reason {name} {t}")?;
        }
        writeln!(w, "lost {}", self.lost.load(Ordering::Relaxed))?;
        for (k, c, ns) in rows {
            writeln!(w, "{} offset {:#x} size {} count {} longest {:.3} ms", Refusal::NAMES[(k >> 56) as usize], k & 0xffff_ffff_ffff, (k >> 48) & 0xff, c, ns as f64 / 1e6)?;
        }
        Ok(())
    }
}

impl Default for RefusalStats {
    fn default() -> Self {
        Self::new()
    }
}

impl BoardLocks {
    #[cfg(test)]
    pub fn gpu_fault(&self) -> Option<String> {
        self.shared.gpu_fault.message()
    }

    /// Whether the GPU fault is latched, without its message (every bus
    /// access asks).
    pub fn gpu_failed(&self) -> bool {
        self.shared.gpu_fault.is_set()
    }

    /// The board for a processor holding `submit`, which `cpu` proves.
    ///
    /// # Safety
    /// The FIFO and the raster queue are empty (the waiting accesses), or
    /// the board's thread is stopped, or the access is a whole-word read
    /// `BoardCell` describes.
    unsafe fn board<'a>(&'a self, cpu: crate::locks::SpinGuard<'a, ()>) -> BoardGuard<'a> {
        // SAFETY: the caller's contract; `cpu` keeps the other processors out.
        BoardGuard { _cpu: cpu, board: unsafe { &mut *self.board.get() } }
    }

    pub fn new(s: Box<Board>) -> Self {
        let (front, fifo, raster, shared, trace) = (s.front.clone(), s.fifo.clone(), s.raster.clone(), s.display.clone(), s.trace.clone());
        let display_fifo = s.display_fifo.clone();
        BoardLocks {
            board: Arc::new(BoardCell::new(s)),
            submit: Arc::new(crate::locks::SpinLock::new(())),
            front,
            fifo,
            raster,
            refusals: Arc::new(RefusalStats::new()),
            shared,
            display_fifo,
            rec: RecSlot::new(None),
            trace,
        }
    }

    pub(super) fn with_stopped_board<R>(&self, f: impl FnOnce(&mut Board) -> R) -> R {
        let cpu = self.submit.lock();
        // SAFETY: snapshot callers require the board and raster workers to
        // be stopped; the submit lock also excludes processor accesses.
        let mut board = unsafe { self.board(cpu) };
        f(&mut board)
    }

    /// Record a bus access, if a recording runs. Called with `submit` held
    /// for the accesses that take it, so the records come out in the order
    /// the stores were taken (lock order: `submit`, then the recorder).
    #[inline]
    fn record(&self, f: impl FnOnce(&mut Recorder)) {
        if self.rec.active() {
            if let Some(r) = self.rec.lock().as_mut() {
                f(r);
            }
        }
    }

    /// A bus access the board took, other than a command store: recorded,
    /// and traced as a CPU access.
    fn taken(&self, write: bool, addr: u64, size: u32, val: u64) {
        self.refusals.served(addr, size, write);
        self.record(|r| if write { r.write(size as u8, addr as u32, val) } else { r.read(size as u8, addr as u32, val) });
        if self.trace.on(TRACE_CPU) {
            self.trace.cpu(write, addr, size, val);
        }
    }

    /// The board for the monitor: the processors held off and the board's
    /// threads idle, the FIFO drained and the raster queue empty, which is
    /// the state a waiting read sees. Looks for up to `timeout`, releasing
    /// the processors' lock between looks so their stores go on landing;
    /// None when the board stays busy that long. With no board thread the
    /// waiting stores run here, as they do for a waiting access.
    ///
    /// The guard holds the processors' lock, so hold it briefly: format
    /// under it, write to the monitor's socket after it.
    pub fn quiesce(&self, timeout: std::time::Duration) -> Option<BoardGuard<'_>> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let cpu = self.submit.lock();
            if !self.fifo.running.load(Ordering::SeqCst) {
                // SAFETY: no board thread runs; the stores waiting run here,
                // as `write_command` runs them without the thread.
                let mut g = unsafe { self.board(cpu) };
                g.work_drain(0);
                g.raster_wait();
                return Some(g);
            }
            self.raster.request_flush();
            // The board's thread ends a slice after its last store
            // (`work_step`'s GPU tick): idle means the slice is over too.
            if !self.fifo.pending() && self.raster.pending() == 0 && !self.fifo.slice.load(Ordering::SeqCst) {
                // SAFETY: as `bus_read`: the FIFO and the raster queue are
                // empty, so the board's thread is idle, and no processor
                // can push a store while `submit` is held.
                return Some(unsafe { self.board(cpu) });
            }
            drop(cpu);
            if std::time::Instant::now() >= deadline {
                return None;
            }
            self.fifo.hurry();
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }

#[cfg(test)]
    /// A read for a caller other than the bus (tests, the monitor): through the
    /// front alone when it can, else it runs what waits and reads the state.
    /// With the board's thread running, call `bus_read` and retry instead.
    pub fn read(&self, addr: u64, size: u32) -> u64 {
        match front_mmio_read(&self.front, addr, size) {
            Some(v) => v,
            None => {
                // SAFETY: the caller owns the board with its thread stopped,
                // or accepts the race of a whole-word read.
                unsafe { self.board(self.submit.lock()) }.mmio_read(addr, size)
            }
        }
    }

    /// A processor's read as the bus takes it. None, for the bus to answer
    /// busy, while the work the read must see is still queued on the
    /// board's threads: the command stores before it and the raster work
    /// they handed on. The level word never waits. The processor retries
    /// the load, taking its interrupts meanwhile, while the board's threads
    /// run that work, as IMPACT's waiting reads do; the read then finds
    /// nothing to drain. Without the board's thread the read drains the
    /// queue itself.
    pub fn bus_read(&self, addr: u64, size: u32) -> Option<u64> {
        if let Some(v) = front_mmio_read(&self.front, addr, size) {
            self.taken(false, addr, size, v);
            return Some(v);
        }
        // From the busy check to the end of the access no other processor
        // pushes a store that would wake the board's thread under it.
        let cpu = self.submit.lock();
        if display_fifo_access(addr, size, false) {
            let v = self.display_fifo.lock().read(addr, size);
            self.taken(false, addr, size, v);
            drop(cpu);
            return Some(v);
        }
        if access_waits(addr, size, false) && !level_word(addr, size) && self.fifo.running.load(std::sync::atomic::Ordering::SeqCst) {
            // Check `pending` before `slice`: the board's thread sets `slice`
            // before retiring stores and clears it only after `work_step` (including
            // `gpu_upload_tick`) releases the board, so checking in this order
            // keeps the processor out while the board's thread still holds it.
            if self.fifo.pending() || self.fifo.slice.load(std::sync::atomic::Ordering::SeqCst) {
                self.fifo.hurry();
                self.refusals.note(Refusal::ReadFifo, addr, size);
                return None;
            }
            if self.raster.pending() != 0 {
                self.raster.request_flush();
                self.refusals.note(Refusal::ReadRaster, addr, size);
                return None;
            }
        }
        // SAFETY: the FIFO and the raster queue are empty, or the access is
        // a whole-word read.
        let mut g = unsafe { self.board(cpu) };
        let v = g.mmio_read(addr, size);
        self.taken(false, addr, size, v);
        Some(v)
    }

    /// A processor's store as the bus takes it. False, for the bus to
    /// answer busy, when it waits for queued stores the board's thread will
    /// run, or when it is a command store and the host ring is full while
    /// the board's thread runs: the processor retries the store, taking its
    /// interrupts meanwhile, while the board's thread makes room.
    ///
    /// A store that waits is held back for the command FIFO only, not the
    /// raster queue: the raster unit never shared a lock with the board's
    /// state, and a store that touches the planes waits for the raster queue
    /// itself (`Board::raster_wait`). A read, which reads the planes' results,
    /// checks both.
    pub fn bus_write(&self, addr: u64, value: u64, size: u32) -> bool {
        if front_register(addr, size, true) {
            // The host interface's registers: no board state, no wait.
            self.write(addr, value, size);
            self.taken(true, addr, size, value);
            return true;
        }
        let cpu = self.submit.lock();
        // The display FIFO takes the store at once, whatever the board is
        // doing: the driver makes some of these stores with its interrupts
        // masked, and paces them by the display FIFO's own level.
        if display_fifo_access(addr, size, true) {
            self.taken(true, addr, size, value);
            self.display_fifo.lock().write(value, size);
            drop(cpu);
            return true;
        }
        // Classified once: a command store goes straight to the FIFO.
        if command_store(addr, size) {
            // SAFETY: `cpu` holds `self.submit`, serialising all producers.
            if unsafe { self.fifo.full_for_exclusive(size) } {
                self.fifo.hurry();
                self.refusals.note(Refusal::StoreFull, addr, size);
                return false;
            }
            self.refusals.served(addr, size, true);
            // Recorded before the board's thread can see it, ahead of any
            // DMA it starts.
            self.record(|r| r.write(size as u8, addr as u32, value));
            // The room check read the ring's own view and `submit`
            // serialises the producers, so with the board's thread running
            // the push goes in; `write_command` waits only if it did not.
            let running = self.fifo.running.load(std::sync::atomic::Ordering::Acquire);
            if !running || !unsafe { self.fifo.push_exclusive(&self.front, addr, value, size) } {
                debug_assert!(!running, "the ring refused a store its room check allowed");
                self.write_command(cpu, addr, value, size);
            }
            return true;
        }
        // A store that waits for the work, as a waiting read does.
        if access_waits(addr, size, true)
            && self.fifo.running.load(std::sync::atomic::Ordering::SeqCst)
            && (self.fifo.pending() || self.fifo.slice.load(std::sync::atomic::Ordering::SeqCst))
        {
            self.fifo.hurry();
            self.refusals.note(Refusal::StoreWaits, addr, size);
            return false;
        }
        self.taken(true, addr, size, value);
        self.write_board(cpu, addr, value, size);
        true
    }

    /// A command store the caller has classified, holding `submit`: it joins
    /// the FIFO for the board's thread, else, with no thread, runs here.
    fn write_command(&self, cpu: crate::locks::SpinGuard<'_, ()>, addr: u64, value: u64, size: u32) {
        while self.fifo.running.load(std::sync::atomic::Ordering::Acquire) {
            // Not for the processor's bus path (`bus_write` answers a
            // refused push busy): this spin takes no interrupts. A caller
            // off the bus waits for room, behind the board's thread.
            // SAFETY: `cpu` holds `self.submit`, serialising all producers.
            if unsafe { self.fifo.push_exclusive(&self.front, addr, value, size) } {
                return;
            }
            std::thread::yield_now();
        }
        // SAFETY: no board thread is running.
        unsafe { self.board(cpu) }.mmio_write(addr, value, size);
    }

    /// A store to the board's state that is not a command store, holding
    /// `submit`.
    fn write_board(&self, cpu: crate::locks::SpinGuard<'_, ()>, addr: u64, value: u64, size: u32) {
        // SAFETY: the waiting accesses have drained the FIFO, or the board's
        // thread is stopped.
        unsafe { self.board(cpu) }.mmio_write(addr, value, size);
    }

    /// A store for a caller other than the bus: through the front alone when it
    /// can, a command store into the FIFO, else it runs what waits and then
    /// the store. With the board's thread running, call `bus_write` and retry
    /// for a store that waits.
    pub fn write(&self, addr: u64, value: u64, size: u32) {
        if front_register(addr, size, true) {
            front_mmio_write(&self.front, &self.fifo, addr, value, size);
            return;
        }
        let cpu = self.submit.lock();
        if command_store(addr, size) {
            return self.write_command(cpu, addr, value, size);
        }
        self.write_board(cpu, addr, value, size);
    }
}

#[cfg(test)]
impl BoardLocks {
    /// The board, for a test that is the only thread using it, or whose
    /// board thread is idle.
    #[allow(clippy::mut_from_ref)]
    pub(super) fn test_board(&self) -> &mut Board {
        // SAFETY: the test's contract.
        unsafe { &mut *self.board.get() }
    }
}

#[cfg(test)]
impl BoardLocks {
    /// Hold the processors' lock, as a processor in the middle of an access
    /// does.
    pub(super) fn test_submit(&self) -> crate::locks::SpinGuard<'_, ()> {
        self.submit.lock()
    }
}
