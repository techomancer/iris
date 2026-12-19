//! What the GDB stub (`iris::gdb_stub`) needs of a CPU, with the executor's
//! generics erased. The adapter is `mips_exec::gdb`.

use gdbstub::target::ext::breakpoints::WatchKind;
use gdbstub_arch::mips::reg::id::MipsRegId;
use gdbstub_arch::mips::reg::MipsCoreRegs;

use crate::mips_exec::BpType;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    SwBreakpoint,
    HwBreakpoint,
    Watchpoint { addr: u64, kind: WatchKind },
    DoneStep,
    Interrupted,
}

/// Type-erased interface to MipsCpu for the GDB stub.
pub trait CpuDebug: Send + Sync {
    /// Stop the CPU execution thread and wait for it to exit.
    fn stop(&self);
    /// Start the normal (fast) CPU execution thread.
    fn start(&self);
    /// True if a CPU thread (debug or normal) is running.
    fn is_running(&self) -> bool;

    /// Execute exactly one logical MIPS instruction (branch + delay slot as a unit),
    /// blocking until done. Used for GDB single-step (si).
    fn step_one(&self) -> StopReason;

    /// Execute up to `count` instructions (None = forever), blocking until stopped.
    /// This uses run_debug_loop internally so breakpoints work correctly.
    fn run_blocking(&self, count: Option<usize>) -> StopReason;

    /// Read all core registers.
    fn read_regs(&self) -> MipsCoreRegs<u64>;
    /// Write all core registers.
    fn write_regs(&self, regs: &MipsCoreRegs<u64>);
    /// Read one register by GDB register ID. Returns None if unknown.
    fn read_reg(&self, id: MipsRegId<u64>) -> Option<u64>;
    /// Write one register by GDB register ID.
    fn write_reg(&self, id: MipsRegId<u64>, val: u64);

    /// Read `buf.len()` bytes starting at virtual address `addr`.
    /// Handles unaligned accesses by reading aligned words and extracting bytes.
    fn read_mem(&self, addr: u64, buf: &mut [u8]) -> Result<(), ()>;
    /// Write `data.len()` bytes to virtual address `addr`.
    fn write_mem(&self, addr: u64, data: &[u8]) -> Result<(), ()>;

    /// Add a breakpoint of `kind` at `addr`. Returns the internal BP id.
    fn add_bp(&self, addr: u64, kind: BpType) -> usize;
    /// Remove a breakpoint by internal id.
    fn remove_bp(&self, id: usize);

    /// Return the stop reason from the last `run_blocking` call.
    fn last_stop_reason(&self) -> StopReason;
}

