use std::sync::{Arc, Weak, OnceLock};
use parking_lot::{Mutex, Condvar};
use std::sync::atomic::{AtomicBool, Ordering};
use crate::devlog::LogModule;
use crate::traits::MachineEvents;
use std::thread;
use crate::traits::{BusRead8, BusRead16, BusRead32, BusRead64, BUS_OK, BUS_ERR, BusDevice, Device, Signal, Resettable, Saveable, MachineEvent};
use crate::snapshot::{get_field, u32_slice_to_toml, load_u32_slice, toml_u32, toml_bool, hex_u32};
use crate::dev::eeprom_93c56::Eeprom93c56;
use crate::irq::IrqLine;
use std::io::Write as IoWrite;

// The GIO virtual DMA engine — registers, µTLB translation and the transfer
// bodies — lives in `mc_vdma.rs`; its half of `impl MemoryController` is there.
// Re-exported here so `mc::REG_DMA_*` etc. keep working for existing callers.
pub use crate::dev::mc_vdma::*;

// MC Register Offsets (Base 0x1FA00000)
pub const MC_BASE: u32 = 0x1FA00000;
pub const MC_SIZE: u32 = 0x20000; // 128KB window

pub const REG_CPUCTRL0: u32 = 0x0000;
pub const REG_CPUCTRL1: u32 = 0x0008;
pub const REG_DOGC: u32 = 0x0010;
pub const REG_DOGR: u32 = 0x0010; // Write-only alias
pub const REG_SYSID: u32 = 0x0018;
pub const REG_RPSS_DIVIDER: u32 = 0x0028;
pub const REG_EEROM: u32 = 0x0030;
pub const REG_CTRLD: u32 = 0x0040;
pub const REG_REF_CTR: u32 = 0x0048;
pub const REG_GIO64_ARB: u32 = 0x0080;
pub const REG_CPU_TIME: u32 = 0x0088;
pub const REG_LB_TIME: u32 = 0x0098;
pub const REG_MEMCFG0: u32 = 0x00C0;
pub const REG_MEMCFG1: u32 = 0x00C8;
pub const REG_CPU_MEMACC: u32 = 0x00D0;
pub const REG_GIO_MEMACC: u32 = 0x00D8;
pub const REG_CPU_ERROR_ADDR: u32 = 0x00E0;
pub const REG_CPU_ERROR_STAT: u32 = 0x00E8;
pub const REG_GIO_ERROR_ADDR: u32 = 0x00F0;
pub const REG_GIO_ERROR_STAT: u32 = 0x00F8;
pub const REG_SYS_SEMAPHORE: u32 = 0x0100;
pub const REG_LOCK_MEMORY: u32 = 0x0108;
pub const REG_EISA_LOCK: u32 = 0x0110;
pub const REG_RPSS_CTR: u32 = 0x1000;

/// CPUCTRL0 bits: warm restart of the R4000 (re-reads the EEROM), the MC's own
/// little-endian bit, and the R4000 reset pin (does not).
pub const CPUCTRL0_WR_ST: u32 = 1 << 16;
pub const CPUCTRL0_LITTLE: u32 = 1 << 18;
pub const CPUCTRL0_WRST: u32 = 1 << 19;

/// CPU-config EEROM word 0: the first bit is the MC's byte order (MC specification 5.6, 1 = little), bit 10
/// the R4000's EndBit, mode bit 2 after the MC's three (R4000 User's Manual table 9-1, 1 = big).
pub const EEROM_W0_MC_LITTLE: u16 = 0x8000;
pub const EEROM_W0_CPU_BE: u16 = 0x0400;

/// Bring the CPU-config EEROM in line with the CPU the machine has: the file may be new,
/// unreadable, or left by a machine that had another CPU.
///
/// CACHSZ (word 0x11) is the secondary cache size in 4KB pages. The PROM reads
/// it when Config.SC reports no probed L2, which is exactly the case for a
/// model that has no secondary cache. The EEPROM powers up erased (0xFFFF),
/// so such a model MUST write 0 here — otherwise the PROM believes in a
/// 256 MB L2 and IRIX spends the boot flushing a cache that does not exist.
/// That 0 is not a size a model with a cache can have, so it goes back to erased.
///
/// An erased word 0 is a little-endian MC with a big-endian R4000, which cannot
/// work: it becomes big-endian in both bits, as the stock PROM and IRIX expect.
pub fn fit_cpu_eerom(eerom: &mut Eeprom93c56, has_l2: bool) {
    if !has_l2 {
        eerom.set_cachsz(0);
    } else if eerom.cachsz() == 0 {
        eerom.set_cachsz(0xFFFF);
    }
    if eerom.get_data()[0] == 0xFFFF {
        eerom.set_word(0, !EEROM_W0_MC_LITTLE);
    }
}

/// The MC clock of the IP22/IP24 models (see `MemoryController::set_clock_hz`).
pub const DEFAULT_CLOCK_HZ: u64 = 50_000_000;
pub const REG_SEMAPHORE_0: u32 = 0x10000;

// ... Semaphores 1-15 follow pattern +0x1000

struct MemoryControllerState {
    regs: Vec<u32>,
    eeprom: Arc<Mutex<Eeprom93c56>>, // CPU daughtercard EEPROM (REG_EEROM @ 0x1fa00030) — a separate chip from HPC3's motherboard EEPROM
    sys_semaphore: bool,
    user_semaphores: [bool; 16],
    
    // Timer state
    clock: crate::clock::Clock,
    last_ns: u64,
    /// The clock the refresh, watchdog and RPSS counters count (see
    /// `set_clock_hz`).
    clock_hz: u64,
    cpu_cycle_acc: u64,
    rpss_cycle_acc: u64,
    cpu: Option<Weak<dyn Device>>,
    /// The CPU is an R4000 or R4400, whose boot-mode stream has EndBit in word 0.
    r4000_boot_mode: bool,
    /// The GIO DMA engine's interrupt (the IOC's MC DMA line).
    dma_irq: Option<IrqLine>,
    /// Every value written to CTRLD, oldest first, capped at
    /// `CTRLD_LOG_LEN`, and the total number of writes (`mc regs` shows
    /// both). Firmware and IRIX each reprogram the refresh preload.
    ctrld_writes: Vec<u32>,
    ctrld_write_count: u64,
}

/// How many CTRLD writes `mc regs` keeps.
const CTRLD_LOG_LEN: usize = 16;

/// Where one RAM bank answers after a MEMCFG write:
/// `(base, addr_mask, limit, subbank_span)`. See
/// [`MemoryController::memcfg_bank_info`].
pub type BankPlacement = (u32, u32, u32, u32);

#[derive(Clone)]
pub struct MemoryController {
    state: Arc<Mutex<MemoryControllerState>>,
    giodma: Arc<GioDma>,
    phys: Arc<OnceLock<Arc<dyn BusDevice>>>,
    threads: Arc<Mutex<Vec<thread::JoinHandle<()>>>>,
    running: Arc<AtomicBool>,
    guinness: bool,
    /// How far MEMCFG's base field is shifted to give a physical address:
    /// 22 on IP22/IP24, 24 on IP28. The size field counts per-subbank units of
    /// `1 << base_shift` bytes, so the granule follows it too — 4 MB against
    /// 16 MB. Set from the machine profile, never from the environment.
    base_shift: u32,
    /// Actual SIMM sizes in MB for each bank (index 0..3). Used by parse_memcfg to
    /// derive addr_mask (for aliasing) and limit (for device_map range).
    ram_sizes: Arc<[u32; 4]>,
    /// Invoked when CPUCTRL0 LITTLE changes, and at power-on, with its value.
    gio_order_callback: Arc<OnceLock<Box<dyn Fn(bool) + Send + Sync>>>,
    /// CPUCTRL0 LITTLE for the DMA engine, which reads it without the state lock.
    little: Arc<AtomicBool>,
    /// Invoked on every MEMCFG write with each bank's placement.
    /// None = bank invalid/empty.
    memcfg_callback: Arc<OnceLock<Box<dyn Fn([Option<BankPlacement>; 4]) + Send + Sync>>>,
    /// Channel to send async machine events (HardReset, PowerOff) to the machine thread.
    event_tx: Arc<OnceLock<MachineEvents>>,
    /// Staging buffer for the batched VDMA paths (see `VDMA_CHUNK_QWORDS`).
    ///
    /// Allocated once and reused: the transfer path gathers into it and hands
    /// the slice to the device, so an allocation per transfer would be pure
    /// overhead. Behind a Mutex because `dma_worker` is a thread and the buffer
    /// is per-controller, not per-transfer — uncontended in practice, since
    /// only that one thread runs transfers.
    vdma_stage: Arc<Mutex<Box<[u64]>>>,
    /// One VDMA line as bytes for the per-line engine, allocated once.
    /// Taken only after `vdma_stage`.
    vdma_line: Arc<Mutex<Box<[u8]>>>,
    /// Cleared by the `gio_timeout_aborts = false` quirk: a GIO timeout is then
    /// recorded but never aborts, whatever CPUCTRL1.ABORT_EN says.
    gio_aborts: Arc<AtomicBool>,
}

impl MemoryController {
    /// An IP22/IP24 memory controller.
    pub fn new(eeprom: Arc<Mutex<Eeprom93c56>>, guinness: bool, ram_sizes: [u32; 4]) -> Self {
        Self::new_for_profile(eeprom, guinness, ram_sizes, false, crate::clock::Clock::new())
    }

    /// `ip28` selects the IP28 decodes: a 24-bit MEMCFG base shift and an MC
    /// chip revision the IP28 PROM accepts.
    pub fn new_for_profile(
        eeprom: Arc<Mutex<Eeprom93c56>>,
        guinness: bool,
        ram_sizes: [u32; 4],
        ip28: bool,
        clock: crate::clock::Clock,
    ) -> Self {
        let base_shift = if ip28 { 24 } else { 22 };
        let regs = Self::init_registers_for(guinness, base_shift);
        let last_ns = clock.now();

        Self {
            state: Arc::new(Mutex::new(MemoryControllerState {
                regs,
                eeprom,
                sys_semaphore: false,
                user_semaphores: [false; 16],
                clock,
                last_ns,
                clock_hz: DEFAULT_CLOCK_HZ,
                cpu_cycle_acc: 0,
                rpss_cycle_acc: 0,
                cpu: None,
                r4000_boot_mode: false,
                dma_irq: None,
                ctrld_writes: Vec::new(),
                ctrld_write_count: 0,
            })),
            giodma: Arc::new(GioDma::new()),
            phys: Arc::new(OnceLock::new()),
            threads: Arc::new(Mutex::new(Vec::new())),
            running: Arc::new(AtomicBool::new(false)),
            guinness,
            base_shift,
            ram_sizes: Arc::new(ram_sizes),
            memcfg_callback: Arc::new(OnceLock::new()),
            gio_order_callback: Arc::new(OnceLock::new()),
            little: Arc::new(AtomicBool::new(false)),
            event_tx: Arc::new(OnceLock::new()),
            vdma_stage: Arc::new(Mutex::new(
                vec![0u64; crate::dev::mc_vdma::VDMA_CHUNK_QWORDS].into_boxed_slice())),
            vdma_line: Arc::new(Mutex::new(
                vec![0u8; crate::dev::mc_vdma::VDMA_CHUNK_QWORDS * 8].into_boxed_slice())),
            gio_aborts: Arc::new(AtomicBool::new(true)),
        }
    }

    fn init_registers(guinness: bool) -> Vec<u32> {
        Self::init_registers_for(guinness, 22)
    }

    fn init_registers_for(guinness: bool, base_shift: u32) -> Vec<u32> {
        let mut regs = vec![0; (MC_SIZE / 4) as usize];

        // Initialize CPUCTRL0: REFS=2, RFE=1, MUX_HWM=1
        regs[(REG_CPUCTRL0 / 4) as usize] = if guinness { 0x00100012 } else { 0x00100012 };

        // Initialize CPUCTRL1: MC_HWM=0xC
        regs[(REG_CPUCTRL1 / 4) as usize] = 0x0000000C;

        // Initialize SYSID. Rev C (3) in the low nibble on both profiles —
        // MAME's mc.cpp hardcodes sys_id=0x03 ("rev. C MC") unconditionally,
        // no guinness/fullhouse split. Indigo2 fullhouse PROM's SCSI
        // diagnostic reads this and demands "rev B or greater" (fails hard
        // with "Check or replace: CPU base board" otherwise) — we previously
        // reported Rev A (0) here for fullhouse, which fails that check.
        // Bit 4 is documented as "EISA bus present" in docs/datasheets/indy/mc.pdf — on Indy
        // that's clear per the spec — but the IRIX 5.3 vino driver's
        // vino_init() checks bit 4 of SYSID at 0xBFA0001C as a gate before
        // any further probing, and silently bails if it's clear (see
        // clanker/video/vino-attach-via-sysid-bit4.md). Setting bit 4
        // unconditionally lets vino_init proceed; with it set, `vlinfo`
        // reports `vino 0` with 5 nodes (digital input = IndyCam, analog
        // input, two memory drains, controls).
        // IP28 raises the bar: its power-on diagnostic reads the chip
        // revision out of SYSID and rejects anything below 5 with "FATAL
        // ERROR: Rev A/BC MC detected--Need rev D or greater." It needs a
        // rev D part because that is what supports the high memory mapping
        // IP28 uses. Report 5 there; every other machine keeps the rev C (3)
        // it has always seen. Bit 4 stays set in both — that is the EISA /
        // vino gate, not part of the revision.
        regs[(REG_SYSID / 4) as usize] = if base_shift == 22 {
            0x00000013
        } else {
            // IP28's chip revision lives in the low nibble; 5 is the lowest
            // the PROM accepts.
            0x00000015
        };

        // Initialize RPSS_DIVIDER: DIV=9, INC=3 (for 33MHz)
        // 33MHz: Divide by 10 (9+1), Increment by 3 -> 300ns per tick
        let rpss_div = 9;
        let rpss_inc = 3;
        regs[(REG_RPSS_DIVIDER / 4) as usize] = (rpss_inc << 8) | rpss_div;

        // Initialize CTRLD: Refresh Load Value = 0x0C30 (for 50MHz, 62.5us)
        regs[(REG_CTRLD / 4) as usize] = 0x00000C30;
        // Initialize REF_CTR: Current Refresh Count
        regs[(REG_REF_CTR / 4) as usize] = 0x00000C30;

        // Initialize GIO64_ARB: ONE_GIO=1 (0x400) on Indy (single GIO64 bus).
        // Indigo2 fullhouse clears ONE_GIO for dual GIO64 buses.
        // Bit 0 (HPC_SIZE) is typically loaded from EEROM. Defaulting to 0 (32-bit) for now.
        regs[(REG_GIO64_ARB / 4) as usize] = if guinness { 0x00000400 } else { 0x00000000 };

        // Initialize CPU_TIME: 0x100
        regs[(REG_CPU_TIME / 4) as usize] = 0x00000100;

        // Initialize LB_TIME: 0x200
        regs[(REG_LB_TIME / 4) as usize] = 0x00000200;

        // Initialize MEMCFG0/1: all banks invalid at reset (VLD=0 per spec).
        // The PROM configures actual bank mappings during POST.
        regs[(REG_MEMCFG0 / 4) as usize] = 0x00000000;
        regs[(REG_MEMCFG1 / 4) as usize] = 0x00000000;

        // Initialize CPU_MEMACC: 0x01454333
        regs[(REG_CPU_MEMACC / 4) as usize] = 0x01454333;

        // Initialize GIO_MEMACC: 0x00004333
        regs[(REG_GIO_MEMACC / 4) as usize] = 0x00004333;
        regs
    }

    /// Set the clock the MC's counters count. IRIX derives the RPSS cycle
    /// counter's period from its idea of this clock (on IP28: the CPU clock
    /// times the R10000 Config.EC system-clock ratio, over the RPSS divider it
    /// programs), and hands that period to programs that time with the
    /// counter; the model has to count at the same rate or every such timing
    /// is off by the difference. Call before the machine runs.
    pub fn set_clock_hz(&self, hz: u64) {
        self.state.lock().clock_hz = hz;
    }

    /// Connect the CPU. Which model it is decides whether the EEROM's byte order
    /// counts, so the MC reads its own bit here, as it does at power-on.
    pub fn set_cpu(&self, cpu: Weak<dyn Device>, r4000_boot_mode: bool) {
        let mut state = self.state.lock();
        state.cpu = Some(cpu);
        state.r4000_boot_mode = r4000_boot_mode;
        Self::latch_little(&mut state);
        self.apply_gio_order(&state);
    }

    /// The byte order the CPU leaves reset in: an R4000's EndBit, big-endian for other CPUs.
    pub fn eerom_big_endian(&self) -> bool {
        Self::cpu_big_endian(&self.state.lock())
    }

    fn cpu_big_endian(state: &MemoryControllerState) -> bool {
        !state.r4000_boot_mode || state.eeprom.lock().get_data()[0] & EEROM_W0_CPU_BE != 0
    }

    /// The MC's own byte-order bit, the first one it reads from the EEROM. A CPU that
    /// does not take its order from word 0 runs big-endian, and an MC of the other
    /// order cannot work with it, so the bit counts only for an R4000 or R4400.
    fn latch_little(state: &mut MemoryControllerState) {
        let little = state.r4000_boot_mode && state.eeprom.lock().get_data()[0] & EEROM_W0_MC_LITTLE != 0;
        let reg = &mut state.regs[(REG_CPUCTRL0 / 4) as usize];
        *reg = *reg & !CPUCTRL0_LITTLE | if little { CPUCTRL0_LITTLE } else { 0 };
    }

    /// Wire the GIO DMA engine's interrupt.
    pub fn set_dma_irq(&self, irq: IrqLine) {
        self.state.lock().dma_irq = Some(irq);
    }

    pub fn set_phys(&self, phys: Arc<dyn BusDevice>) {
        let _ = self.phys.set(phys);
    }

    pub fn set_memcfg_callback(&self, cb: Box<dyn Fn([Option<BankPlacement>; 4]) + Send + Sync>) {
        let _ = self.memcfg_callback.set(cb);
    }

    /// Wire the GIO steering and bring it in line with CPUCTRL0 LITTLE now.
    pub fn set_gio_order_callback(&self, cb: Box<dyn Fn(bool) + Send + Sync>) {
        let _ = self.gio_order_callback.set(cb);
        self.apply_gio_order(&self.state.lock());
    }

    fn apply_gio_order(&self, state: &MemoryControllerState) {
        let little = state.regs[(REG_CPUCTRL0 / 4) as usize] & CPUCTRL0_LITTLE != 0;
        self.little.store(little, Ordering::Relaxed);
        if let Some(cb) = self.gio_order_callback.get() {
            cb(little);
        }
    }

    /// The MC runs little-endian (CPUCTRL0 LITTLE).
    pub(crate) fn little_endian(&self) -> bool {
        self.little.load(Ordering::Relaxed)
    }

    pub fn set_event_sender(&self, tx: MachineEvents) {
        let _ = self.event_tx.set(tx);
    }

    /// Read current MEMCFG0 and MEMCFG1 register values.
    pub fn get_memcfg(&self) -> (u32, u32) {
        let state = self.state.lock();
        let m0 = state.regs[(REG_MEMCFG0 / 4) as usize];
        let m1 = state.regs[(REG_MEMCFG1 / 4) as usize];
        (m0, m1)
    }

    /// Decode one MEMCFG 16-bit half-word plus the known physical SIMM size for that bank.
    ///
    /// Returns `(base, addr_mask, limit)`:
    /// - `base`      — physical base address of the bank (MEMCFG_ADDR_MASK << 22)
    /// - `addr_mask` — byte mask applied inside Memory::read/write for aliasing.
    ///                 Always `size_mb * 1MB - 1`. `size_mb` is the per-rank physical size.
    /// Decode one MEMCFG 16-bit half-word plus total installed MB for that bank.
    ///
    /// Returns `(base, addr_mask, limit)` per rank, for up to 2 ranks:
    /// - `base`      — physical base of rank 0 (rank 1 starts at base + conf_size_per_rank)
    /// - `addr_mask` — wraps (addr - rank_base) within inst_size_per_rank, i.e.
    ///                 `(conf_size_per_rank - 1) ^ (inst_size_per_rank - 1)` applied as mirror
    /// - `limit`     — conf_size_per_rank (size of one rank's configured slot)
    ///
    /// Rank inference from size_mb (matching the PROM's set_bank_size 0x2a check):
    ///   inst_units = size_mb / 4MB.  inst_rank=1 (dual) if inst_units & 0x2a != 0.
    ///   inst_size_per_rank = size_mb_bytes >> inst_rank.
    /// Encode a MEMCFG half-word for a bank at `base` with `size_mb` installed.
    /// Inverse of [`memcfg_bank_info`] for the sizes IRIS supports.
    /// How far the MEMCFG base field is shifted to give a physical address.
    ///
    /// IP22/IP24 use 22 (a 4 MB granule). IP28 appears to use 24: its PROM
    /// writes base byte 0x60 and then probes 0x60000000, and base byte 0x20
    /// gives 0x20000000, which is where NetBSD loads IP28 kernels. Both fall
    /// out of a 24-bit shift and neither does out of 22.
    ///
    /// Env-gated while IP28 has no machine profile of its own. It must not
    /// change IP22/IP24, which this default preserves.
    /// This controller's MEMCFG base shift. See the `base_shift` field.
    fn memcfg_base_shift(&self) -> u32 {
        self.base_shift
    }

    /// A bank's installed size in MB → `(size_field, rank)` in register format.
    ///
    /// The size field counts per-subbank units of `1 << memcfg_base_shift()`
    /// bytes, minus one, and the rank bit doubles the bank. The granule
    /// therefore follows the base shift: 4 MB where the shift is 22, 16 MB
    /// where it is 24. The same 64 MB bank is size field 15 on IP22 and size
    /// field **3** on IP28 — which is what the IP28 PROM is observed to write
    /// for its own banks (MEMCFG0 = 0x2320_2324, two 64 MB banks at
    /// 0x20000000 and 0x24000000).
    ///
    /// The shift-22 rows are left exactly as they were, rank bits included:
    /// they describe real IP22 SIMM topology, and more than one of them has
    /// more than one arithmetically-equivalent encoding.
    fn memcfg_size_rank(size_mb: u32) -> Option<(u32, u32)> {
        Self::memcfg_size_rank_at(22, size_mb)
    }

    /// `memcfg_size_rank` with the granule passed in, so both can be tested in
    /// one process — the live shift is read from the environment once and
    /// cached for the life of the program.
    fn memcfg_size_rank_at(shift: u32, size_mb: u32) -> Option<(u32, u32)> {
        if shift == 24 {
            // 16 MB granule. All five size bits are usable: field 31
            // describes a 512 MB bank. The MC specification's size table
            // makes every other size two subbanks (fields 1, 7 and 31), and
            // the IP28 PROM sizes 32, 128 and 512 MB banks that way: it finds
            // the subbank with BNK clear and the second one with BNK set.
            return match size_mb {
                16  => Some((0,  0)),
                32  => Some((1,  1)),
                64  => Some((3,  0)),
                128 => Some((7,  1)),
                256 => Some((15, 0)),
                512 => Some((31, 1)),
                _   => None,
            };
        }
        // 4 MB granule.
        match size_mb {
            8   => Some((0,  1)),
            16  => Some((3,  0)),
            32  => Some((3,  1)),
            64  => Some((15, 0)),
            128 => Some((15, 1)),
            _   => None,
        }
    }

    pub fn encode_memcfg_half(base: u32, size_mb: u32) -> Option<u16> {
        Self::encode_memcfg_half_at(22, base, size_mb)
    }

    /// `encode_memcfg_half` with the granule passed in. See
    /// [`memcfg_size_rank_at`](Self::memcfg_size_rank_at).
    fn encode_memcfg_half_at(shift: u32, base: u32, size_mb: u32) -> Option<u16> {
        if size_mb == 0 {
            return None;
        }
        let (simm_size_field, simm_rank) = Self::memcfg_size_rank_at(shift, size_mb)?;
        let base_byte = (base >> shift) & 0xFF;
        Some(
            (base_byte as u16)
                | (1 << 13) // VLD
                | ((simm_rank as u16) << 14)
                | ((simm_size_field as u16) << 8),
        )
    }

    pub fn memcfg_bank_info(half: u16, size_mb: u32) -> Option<BankPlacement> {
        Self::memcfg_bank_info_at(22, half, size_mb)
    }

    /// `memcfg_bank_info` with the granule passed in. See
    /// [`memcfg_size_rank_at`](Self::memcfg_size_rank_at).
    ///
    /// The fourth value, `subbank_span`, is nonzero when BNK places a
    /// two-subbank bank's subbanks `subbank_span` bytes apart and that is not
    /// the length of one installed subbank. Each subbank then answers in its
    /// own span, mirrored at its own size, which `addr_mask` cannot say. The
    /// IP28 PROM's POST writes such a value (BNK with the largest size field,
    /// 0x7f20) while it sizes a bank. Only the 16 MB-granule rows describe
    /// real subbank sizes, so IP22/IP24 always get 0.
    fn memcfg_bank_info_at(shift: u32, half: u16, size_mb: u32) -> Option<BankPlacement> {
        if size_mb == 0 { return None; }
        if (half >> 13) & 1 == 0 { return None; }

        let base = ((half as u32) & 0xFF) << shift;
        let conf_rank = ((half >> 14) & 1) as u32;
        let conf_size_field = ((half >> 8) & 0x1F) as u32;
        let conf_total = (conf_size_field + 1) << shift;

        // SIMM size → (size_field, rank) in register format; the unit follows
        // the base shift — see `memcfg_size_rank_at`.
        let (simm_size_field, simm_rank) = Self::memcfg_size_rank_at(shift, size_mb)?;

        let conf_size = conf_total >> conf_rank;
        let minus_size = (simm_size_field + 1) << (shift - simm_rank);
        let plus_size = size_mb << 20;
        // BNK=0 (aliasing phase): wrap at inst_size so alias is detected at base+inst_size
        // BNK=1 (subbank/walkingbit): wrap at full bank size so both ranks are independent
        let addr_mask = if conf_rank == 0 { minus_size - 1 } else { plus_size - 1 };
        let limit = conf_size << (conf_rank & simm_rank);
        let subbank_span =
            if shift == 24 && conf_rank & simm_rank == 1 && conf_size != minus_size { conf_size } else { 0 };
        Some((base, addr_mask, limit, subbank_span))
    }

    /// Map the RAM banks at their conventional bases exactly as the PROM's POST
    /// does, for running code with no PROM involved (`--load-elf`). Banks 2/3
    /// are synthesized at HIMEM by the MEMCFG0 write itself. No-op once any
    /// bank is valid, so this never overrides what POST decided.
    pub fn post_map_banks(&self) -> bool {
        use crate::ip22_bus::{BANK_SIZE, LOMEM_BASE};
        let (m0, m1) = self.get_memcfg();
        if m0 != 0 || m1 != 0 {
            return false;
        }
        let half = |i: usize, base: u32| {
            Self::encode_memcfg_half_at(self.base_shift, base, self.ram_sizes[i]).unwrap_or(0) as u32
        };
        let memcfg0 = (half(0, LOMEM_BASE) << 16) | half(1, LOMEM_BASE + BANK_SIZE);
        if memcfg0 == 0 {
            return false;
        }
        self.write32((MC_BASE + REG_MEMCFG0) as u64, memcfg0) == BUS_OK
    }

    /// Parse MEMCFG0/1 registers into 4 bank placements using the
    /// configured ram_sizes. Returns None for invalid/empty banks.
    pub fn parse_memcfg(&self, memcfg0: u32, memcfg1: u32) -> [Option<BankPlacement>; 4] {
        let halves = [
            (memcfg0 >> 16) as u16,    // bank 0: high half of MEMCFG0
            (memcfg0 & 0xFFFF) as u16, // bank 1: low  half of MEMCFG0
            (memcfg1 >> 16) as u16,    // bank 2: high half of MEMCFG1
            (memcfg1 & 0xFFFF) as u16, // bank 3: low  half of MEMCFG1
        ];
        std::array::from_fn(|i| Self::memcfg_bank_info_at(self.base_shift, halves[i], self.ram_sizes[i]))
    }

    /// If the embedded PROM POSTed lomem (banks 0–1) but skipped himem, synthesize
    /// MEMCFG1 entries for configured banks 2–3 so IRIX sees extended RAM.
    fn synthesize_himem_banks(&self, state: &mut MemoryControllerState) -> bool {
        use crate::ip22_bus::{BANK_SIZE, HIMEM_BASE};

        // Only for a PROM that POSTs lomem and stops. The IP28 PROM sizes all
        // four banks itself, walking them one at a time through a probe window
        // at base byte 0x60; it finishes MEMCFG0 before it has finished with
        // MEMCFG1. Synthesizing here fired on that intermediate state and
        // overwrote the walk in progress, leaving banks 2 and 3 describing
        // 256 MB apiece — bank 2 on top of bank 0 — and the PROM then never
        // converged. HIMEM_BASE and BANK_SIZE are lomem/himem constants that
        // mean nothing on a machine whose RAM starts at 0x20000000 anyway.
        if self.base_shift != 22 {
            return false;
        }

        let memcfg0 = state.regs[(REG_MEMCFG0 / 4) as usize];
        let memcfg1 = state.regs[(REG_MEMCFG1 / 4) as usize];
        let h0 = (memcfg0 >> 16) as u16;
        let h1 = (memcfg0 & 0xFFFF) as u16;
        // Wait until PROM has mapped lomem before touching himem.
        if (h0 >> 13) & 1 == 0 || (h1 >> 13) & 1 == 0 {
            return false;
        }

        let mut h2 = (memcfg1 >> 16) as u16;
        let mut h3 = (memcfg1 & 0xFFFF) as u16;
        let mut changed = false;

        if self.ram_sizes[2] > 0 && (h2 >> 13) & 1 == 0 {
            if let Some(enc) = Self::encode_memcfg_half_at(self.base_shift, HIMEM_BASE, self.ram_sizes[2]) {
                h2 = enc;
                changed = true;
            }
        }
        if self.ram_sizes[3] > 0 && (h3 >> 13) & 1 == 0 {
            if let Some(enc) =
                Self::encode_memcfg_half_at(self.base_shift, HIMEM_BASE + BANK_SIZE, self.ram_sizes[3])
            {
                h3 = enc;
                changed = true;
            }
        }

        if changed {
            let new_memcfg1 = ((h2 as u32) << 16) | (h3 as u32);
            state.regs[(REG_MEMCFG1 / 4) as usize] = new_memcfg1;
            dlog_dev!(
                LogModule::Mc,
                "MC: synthesized MEMCFG1 for extended RAM = {:08x} (banks {:?})",
                new_memcfg1,
                self.ram_sizes
            );
        }
        changed
    }

    fn on_memcfg_updated(&self, state: &mut MemoryControllerState) {
        self.synthesize_himem_banks(state);
        if let Some(cb) = self.memcfg_callback.get() {
            let memcfg0 = state.regs[(REG_MEMCFG0 / 4) as usize];
            let memcfg1 = state.regs[(REG_MEMCFG1 / 4) as usize];
            cb(self.parse_memcfg(memcfg0, memcfg1));
        }
    }

    pub fn report_cpu_error(&self, addr: u64) {
        let mut state = self.state.lock();
        state.regs[(REG_CPU_ERROR_ADDR / 4) as usize] = addr as u32;
        state.regs[(REG_CPU_ERROR_STAT / 4) as usize] = 1u32 << 10; // cpu address error
        dlog_dev!(LogModule::Mc, "MC: CPU Error at {:08x}", addr);
        eprintln!("MC: CPU Error at {:08x}", addr);
    }

    /// A GIO access nobody answered. Returns whether the MC aborts it with a
    /// bus error (`CPUCTRL1.ABORT_EN`, which the PROM sets at power-on).
    /// The `gio_timeout_aborts` quirk: `false` stops GIO timeouts aborting reads.
    /// CPUCTRL1 still reads back as written.
    pub fn set_gio_timeout_aborts(&self, on: bool) {
        self.gio_aborts.store(on, Ordering::Relaxed);
    }

    pub fn report_gio_timeout(&self, addr: u64) -> bool {
        let mut state = self.state.lock();
        state.regs[(REG_GIO_ERROR_ADDR / 4) as usize] = addr as u32;
        // TIME bit (10) only set when ABORT_EN (CPUCTRL1 bit 4) is enabled
        let abort_en = (state.regs[(REG_CPUCTRL1 / 4) as usize] & (1 << 4)) != 0
            && self.gio_aborts.load(Ordering::Relaxed);
        if abort_en {
            state.regs[(REG_GIO_ERROR_STAT / 4) as usize] = 1u32 << 10; // TIME: GIO bus timeout
        }
        dlog!(LogModule::Mc, "MC: GIO Timeout at {:08x} (abort_en={})", addr, abort_en);
        abort_en
    }

    // ── Accessors for the DMA engine in mc_vdma.rs ──────────────────────────
    // The fields stay private to mc.rs; mc_vdma reaches them through these.

    pub(crate) fn giodma(&self) -> &Arc<GioDma> { &self.giodma }

    pub(crate) fn phys(&self) -> Option<&Arc<dyn BusDevice>> { self.phys.get() }

    /// The IOC handle, cloned out so the caller does not hold the MC state lock
    /// while raising an interrupt.
    pub(crate) fn dma_irq(&self) -> Option<IrqLine> { self.state.lock().dma_irq.clone() }

    /// Current GIO64_ARB value (bus widths / arbitration per GIO slot).
    pub(crate) fn gio64_arb(&self) -> u32 { self.state.lock().regs[(REG_GIO64_ARB / 4) as usize] }

    pub(crate) fn dma_running(&self) -> bool { self.running.load(Ordering::Relaxed) }

    pub(crate) fn vdma_stage(&self) -> &Mutex<Box<[u64]>> { &self.vdma_stage }
    pub(crate) fn vdma_line(&self) -> &Mutex<Box<[u8]>> { &self.vdma_line }

    pub fn register_locks(&self) {
        use crate::locks::{register_mutex, register_mutex_fn};
        register_mutex_fn("mc::giodma_state", &self.giodma, |g| g.state.is_locked());
        register_mutex("mc::state", &self.state);
        register_mutex("mc::threads", &self.threads);
        // Held across REX3 bus calls (which take REX3's own locks and can
        // wait_idle), so it must be visible to the deadlock detector even
        // though only the MC-DMA thread ever acquires it.
        register_mutex("mc::vdma_stage", &self.vdma_stage);
        register_mutex("mc::vdma_line", &self.vdma_line);
    }
}

impl MemoryControllerState {
    fn update_timers(&mut self) {
        let now = self.clock.now();
        // A reading a few hundred ns behind the last (another socket's TSC) is no time passing.
        let diff = match now.wrapping_sub(self.last_ns) {
            d if d > u64::MAX / 2 => 0,
            d => d,
        };
        if diff > 0 {
            self.last_ns = now;
        }

        // Scale to cycles of the MC clock (`clock_hz`).
        // cycles = (diff * clock_hz) / 1e9
        // Use accumulator to maintain precision over many small updates
        // Use u128 to prevent overflow during multiplication
        let total_ticks = (diff as u128) * (self.clock_hz as u128) + (self.cpu_cycle_acc as u128);
        let cpu_cycles = (total_ticks / 1_000_000_000) as u64;
        self.cpu_cycle_acc = (total_ticks % 1_000_000_000) as u64;

        if cpu_cycles == 0 { return; }

        // Update Refresh Counter (REG_REF_CTR)
        // Counts down at CPU freq. Reloads from REG_CTRLD when it hits 0.
        let ref_ctr_idx = (REG_REF_CTR / 4) as usize;
        let ctrld_idx = (REG_CTRLD / 4) as usize;
        let dogc_idx = (REG_DOGC / 4) as usize;
        
        let mut ref_ctr = self.regs[ref_ctr_idx] as u64;
        let load_val = (self.regs[ctrld_idx] & 0xFFFF) as u64; // 16-bit reload value
        let mut bursts = 0u64;

        if cpu_cycles < ref_ctr {
            ref_ctr -= cpu_cycles;
        } else {
            let remaining = cpu_cycles - ref_ctr;
            // First wrap
            bursts = 1;
            // Subsequent wraps
            if load_val > 0 {
                bursts += remaining / load_val;
                ref_ctr = load_val - (remaining % load_val);
            } else {
                ref_ctr = 0;
            }
        }
        self.regs[ref_ctr_idx] = ref_ctr as u32;

        // Update Watchdog (REG_DOGC)
        // Counts refresh bursts (wraps of REF_CTR)
        if bursts > 0 {
            let dogc = (self.regs[dogc_idx] as u64) + bursts;
            // Watchdog is 20-bit
            if dogc > 0xFFFFF {
                 // In a real system this resets the machine. For now we just wrap/clamp or log.
                 self.regs[dogc_idx] = 0; 
            } else {
                self.regs[dogc_idx] = dogc as u32;
            }
        }

        // Update RPSS Counter (REG_RPSS_CTR)
        // Increments by INC every (DIV+1) CPU cycles
        let rpss_div_reg = self.regs[(REG_RPSS_DIVIDER / 4) as usize];
        let div = ((rpss_div_reg & 0xFF) + 1) as u64;
        let inc = ((rpss_div_reg >> 8) & 0xFF) as u64;
        
        self.rpss_cycle_acc += cpu_cycles;
        let rpss_steps = self.rpss_cycle_acc / div;
        self.rpss_cycle_acc %= div;
        
        let rpss_ctr_idx = (REG_RPSS_CTR / 4) as usize;
        let increment = (rpss_steps.wrapping_mul(inc)) as u32;
        self.regs[rpss_ctr_idx] = self.regs[rpss_ctr_idx].wrapping_add(increment);
    }
}

impl BusDevice for MemoryController {
    fn read32(&self, addr: u64) -> BusRead32 {
        let offset = (addr - MC_BASE as u64) as usize;

        if offset >= MC_SIZE as usize {
            return BusRead32::err();
        }
        
        let offset = offset & !4;
        
        // Update timers before read
        let mut state = self.state.lock();
        state.update_timers();

        let val = match offset as u32 {
            REG_EEROM => {
                let mut val = state.regs[(REG_EEROM / 4) as usize];
                // Bit 4 is SI (Data from EEPROM)
                if state.eeprom.lock().get_do() {
                    val |= 1 << 4;
                } else {
                    val &= !(1 << 4);
                }
                BusRead32::ok(val)
            }
            REG_MEMCFG0 => {
                let val = state.regs[(REG_MEMCFG0 / 4) as usize];
                dlog_dev!(LogModule::Mc, "MC: Read MEMCFG0 = {:08x}", val);
                BusRead32::ok(val)
            }
            REG_MEMCFG1 => {
                let val = state.regs[(REG_MEMCFG1 / 4) as usize];
                dlog_dev!(LogModule::Mc, "MC: Read MEMCFG1 = {:08x}", val);
                BusRead32::ok(val)
            }
            REG_SYS_SEMAPHORE => {
                let val = if state.sys_semaphore { 1 } else { 0 };
                state.sys_semaphore = true;
                BusRead32::ok(val)
            }
            off if off >= REG_SEMAPHORE_0 && off <= 0x1F000 => {
                // User Semaphores 0-15 at 0x10000, 0x11000, ..., 0x1F000
                if (off & 0xFFF) == 0 {
                    let idx = ((off - REG_SEMAPHORE_0) >> 12) as usize;
                    let val = if state.user_semaphores[idx] { 1 } else { 0 };
                    state.user_semaphores[idx] = true;
                    BusRead32::ok(val)
                } else {
                    BusRead32::ok(0)
                }
            }
            REG_DMA_GIO_MASK => BusRead32::ok(self.giodma.state.lock().gio_mask),
            REG_DMA_GIO_SUB => BusRead32::ok(self.giodma.state.lock().gio_sub),
            REG_DMA_CAUSE => BusRead32::ok(self.giodma.state.lock().cause),
            REG_DMA_CTL => BusRead32::ok(self.giodma.state.lock().ctl),
            off if (0x180..0x1C0).contains(&off) => {
                let idx = ((off - 0x180) / 0x10) as usize;
                let is_lo = (off & 0x8) != 0;
                let state = self.giodma.state.lock();
                if idx < 4 {
                    if is_lo {
                        BusRead32::ok(state.tlb_lo[idx])
                    } else {
                        BusRead32::ok(state.tlb_hi[idx])
                    }
                } else {
                    BusRead32::ok(0)
                }
            }
            REG_RPSS_CTR => {
                let val = state.regs[(REG_RPSS_CTR / 4) as usize];
                dlog_dev!(LogModule::Mc, "MC: Read RPSS_CTR = {:08x}", val);
                BusRead32::ok(val)
            }
            REG_DMA_MEMADR => BusRead32::ok(self.giodma.state.lock().memadr),
            REG_DMA_SIZE => BusRead32::ok(self.giodma.state.lock().size),
            REG_DMA_STRIDE => BusRead32::ok(self.giodma.state.lock().stride),
            REG_DMA_GIO_ADR => BusRead32::ok(self.giodma.state.lock().gio_adr),
            REG_DMA_MODE => BusRead32::ok(self.giodma.state.lock().mode),
            REG_DMA_COUNT => BusRead32::ok(self.giodma.state.lock().count),
            REG_DMA_RUN => {
                let mut state = self.giodma.state.lock();
                // Bit 6 is DMA Busy
                let val = state.run;
                if !state.run_real {
                    state.run &= !DMA_RUN_RUN; // we stopped already
                }
                BusRead32::ok(val) // return latched value
            }
            _ => {
                let index = offset / 4;
                BusRead32::ok(state.regs[index])
            }
        };

        if val.is_ok() {
            dlog_dev!(LogModule::Mc, "MC: Read addr {:08x} = {:08x}", addr, val.data);
        }
        val
    }

    fn write32(&self, addr: u64, val: u32) -> u32 {
        let offset = (addr - MC_BASE as u64) as usize;
        dlog_dev!(LogModule::Mc, "MC: Write addr {:04x} = {:08x}", addr, val);

        if offset >= MC_SIZE as usize {
            return BUS_ERR;
        }

        let offset = offset & !4;

        // Update timers before write
        let mut state = self.state.lock();
        state.update_timers();

        match offset as u32 {
            REG_CPUCTRL0 => {
                if (val & (1 << 9)) != 0 {
                    // SIN: System INitialization — full power-cycle reset
                    dlog_dev!(LogModule::Mc, "MC: CPUCTRL0 SIN (System Init / hard reset) requested");
                    if let Some(tx) = self.event_tx.get() {
                        let _ = tx.try_send(MachineEvent::HardReset);
                    }
                }
                if (val & CPUCTRL0_WR_ST) != 0 {
                    dlog_dev!(LogModule::Mc, "MC: CPUCTRL0 WR_ST (Warm Restart) requested");
                    if let Some(cpu) = &state.cpu {
                        if let Some(cpu) = cpu.upgrade() {
                            cpu.signal(Signal::ColdReset(Self::cpu_big_endian(&state)));
                        }
                    }
                }
                if (val & CPUCTRL0_WRST) != 0 {
                    dlog_dev!(LogModule::Mc, "MC: CPUCTRL0 WRST (Warm Reset) requested");
                    if let Some(cpu) = &state.cpu {
                        if let Some(cpu) = cpu.upgrade() {
                            cpu.signal(Signal::Reset(true));
                        }
                    }
                }
                // GRR (bit 10, active low) holds the graphics boards in reset; no board is reset by it.
                if val & (1 << 10) == 0 && state.regs[(REG_CPUCTRL0 / 4) as usize] & (1 << 10) != 0 {
                    dlog_dev!(LogModule::Mc, "MC: CPUCTRL0 graphics reset asserted; not modelled, no board is reset");
                }
                let was = std::mem::replace(&mut state.regs[(REG_CPUCTRL0 / 4) as usize], val);
                // The R4000's mode bits follow the MC's in the EEROM stream, so the restart clocks LITTLE in too.
                if val & CPUCTRL0_WR_ST != 0 {
                    Self::latch_little(&mut state);
                }
                if (was ^ state.regs[(REG_CPUCTRL0 / 4) as usize]) & CPUCTRL0_LITTLE != 0 {
                    self.apply_gio_order(&state);
                }
                BUS_OK
            }
            REG_CPUCTRL1 => {
                // EXP0_FX and EXP0_LITTLE (bits 14, 15): slot 0 DMA byte order is not modelled.
                if val & 0xC000 != 0 {
                    dlog_dev!(LogModule::Mc, "MC: CPUCTRL1 EXP0 endian bits {:#x} set; slot 0 DMA byte order is not modelled", val & 0xC000);
                }
                state.regs[(REG_CPUCTRL1 / 4) as usize] = val;
                BUS_OK
            }
            REG_DOGC => {
                state.regs[(REG_DOGC / 4) as usize] = 0;
                BUS_OK
            }
            REG_SYSID => {
                // Read-only register, ignore writes
                BUS_OK
            }
            REG_RPSS_DIVIDER => {
                state.regs[(REG_RPSS_DIVIDER / 4) as usize] = val;
                BUS_OK
            }
            REG_CTRLD => {
                state.regs[(REG_CTRLD / 4) as usize] = val;
                state.ctrld_write_count += 1;
                if state.ctrld_writes.len() == CTRLD_LOG_LEN {
                    state.ctrld_writes.remove(0);
                }
                state.ctrld_writes.push(val);
                BUS_OK
            }
            REG_REF_CTR => {
                state.regs[(REG_REF_CTR / 4) as usize] = val;
                BUS_OK
            }
            REG_GIO64_ARB => {
                state.regs[(REG_GIO64_ARB / 4) as usize] = val;
                BUS_OK
            }
            REG_CPU_TIME => {
                state.regs[(REG_CPU_TIME / 4) as usize] = val;
                BUS_OK
            }
            REG_LB_TIME => {
                state.regs[(REG_LB_TIME / 4) as usize] = val;
                BUS_OK
            }
            REG_MEMCFG0 => {
                dlog_dev!(LogModule::Mc, "MC: Write MEMCFG0 = {:08x}", val);
                state.regs[(REG_MEMCFG0 / 4) as usize] = val;
                self.on_memcfg_updated(&mut state);
                BUS_OK
            }
            REG_MEMCFG1 => {
                dlog_dev!(LogModule::Mc, "MC: Write MEMCFG1 = {:08x}", val);
                state.regs[(REG_MEMCFG1 / 4) as usize] = val;
                self.on_memcfg_updated(&mut state);
                BUS_OK
            }
            REG_CPU_MEMACC => {
                state.regs[(REG_CPU_MEMACC / 4) as usize] = val;
                BUS_OK
            }
            REG_GIO_MEMACC => {
                state.regs[(REG_GIO_MEMACC / 4) as usize] = val;
                BUS_OK
            }
            REG_CPU_ERROR_ADDR => {
                state.regs[(REG_CPU_ERROR_ADDR / 4) as usize] = val;
                BUS_OK
            }
            REG_CPU_ERROR_STAT => {
                // Write clears both status and address registers (write-to-clear per MC spec)
                state.regs[(REG_CPU_ERROR_STAT / 4) as usize] = 0;
                state.regs[(REG_CPU_ERROR_ADDR / 4) as usize] = 0;
                BUS_OK
            }
            REG_GIO_ERROR_ADDR => {
                state.regs[(REG_GIO_ERROR_ADDR / 4) as usize] = val;
                BUS_OK
            }
            REG_GIO_ERROR_STAT => {
                // Write clears both status and address registers (write-to-clear per MC spec)
                state.regs[(REG_GIO_ERROR_STAT / 4) as usize] = 0;
                state.regs[(REG_GIO_ERROR_ADDR / 4) as usize] = 0;
                BUS_OK
            }
            REG_SYS_SEMAPHORE => {
                state.sys_semaphore = (val & 1) != 0;
                BUS_OK
            }
            off if off >= REG_SEMAPHORE_0 && off <= 0x1F000 => {
                // User Semaphores 0-15 at 0x10000, 0x11000, ..., 0x1F000
                if (off & 0xFFF) == 0 {
                    let idx = ((off - REG_SEMAPHORE_0) >> 12) as usize;
                    state.user_semaphores[idx] = (val & 1) != 0;
                    BUS_OK
                } else {
                    // Ignore writes to gaps between semaphores
                    BUS_OK
                }
            }
            REG_DMA_GIO_MASK => { self.giodma.state.lock().gio_mask = val; BUS_OK }
            REG_DMA_GIO_SUB => { self.giodma.state.lock().gio_sub = val; BUS_OK }
            REG_DMA_CAUSE => {
                let mut dma = self.giodma.state.lock();
                dma.cause = val;
                dma.run = (dma.run & !0xF) | (val & 0xF);
                drop(dma);
                if val == 0 {
                    if let Some(irq) = &state.dma_irq {
                        irq.set(false);
                    }
                }
                BUS_OK
            }
            REG_DMA_CTL => { self.giodma.state.lock().ctl = val; BUS_OK }
            off if (0x180..0x1C0).contains(&off) => {
                let idx = ((off - 0x180) / 0x10) as usize;
                let is_lo = (off & 0x8) != 0;
                let mut state = self.giodma.state.lock();
                if idx < 4 {
                    if is_lo {
                        state.tlb_lo[idx] = val;
                    } else {
                        state.tlb_hi[idx] = val;
                    }
                }
                BUS_OK
            }
            REG_RPSS_CTR => {
                // Read-only register
                BUS_OK
            }
            REG_DMA_MEMADR => { self.giodma.state.lock().memadr = val; BUS_OK }
            REG_DMA_MEMADRD => {
                let mut state = self.giodma.state.lock();
                state.memadr = val;
                // Set defaults as requested
                // GIO SIZE: Line Count (31:16) = 1, Line Width (15:0) = 0xC
                state.size = (0x0001 << 16) | 0x000C;
                // GIO STRIDE: Line Zoom (25:16) = 1, Stride (15:0) = 0
                state.stride = (0x01 << 16) | 0x0000;
                // GIO COUNT: Zoom Count (25:16) = 1, Byte Count (15:0) = 0xC
                state.count = (0x01 << 16) | 0x000C;
                // GIO MODE: Fill=1 (bit 2) -> 0x04
                state.mode = DMA_MODE_FILL;
                BUS_OK
            }
            REG_DMA_SIZE => {
                let mut s = self.giodma.state.lock();
                s.size = val;
                s.count = (s.count & 0xffff0000) | (val & 0x0000ffff); // byte_count = line_width
                BUS_OK
            }
            REG_DMA_STRIDE => {
                let mut s = self.giodma.state.lock();
                s.stride = val;
                s.count = (s.count & 0x0000ffff) | (val & 0x03ff0000); // zoom_count = line_zoom
                BUS_OK
            }
            REG_DMA_GIO_ADR => { self.giodma.state.lock().gio_adr = val; BUS_OK }
            REG_DMA_GIO_ADRS => {
                dlog_dev!(LogModule::Mc, "MC: DMA Start via GIO_ADRS write: {:08x}", val);
                let mut state = self.giodma.state.lock();
                state.gio_adr = val;
                state.run |= DMA_RUN_RUN;
                state.run_real = true; // set before releasing lock so CPU sees it immediately
                drop(state);
                self.giodma.cond.notify_all();
                BUS_OK
            }
            REG_DMA_MODE => { self.giodma.state.lock().mode = val; BUS_OK }
            REG_DMA_COUNT => { self.giodma.state.lock().count = val; BUS_OK }
            REG_DMA_STDMA => {
                let mut state = self.giodma.state.lock();
                state.stdma = val;
                if (val & 1) != 0 {
                    dlog_dev!(LogModule::Mc, "MC: DMA Start via STDMA write: {:08x}", val);
                    state.run |= DMA_RUN_RUN;
                    state.run_real = true;
                    drop(state);
                    self.giodma.cond.notify_all();
                }
                BUS_OK
            }
            REG_DMA_RUN => {
                // Read-only register
                BUS_OK
            }
            REG_DMA_MEMADRDS => {
                dlog_dev!(LogModule::Mc, "MC: DMA Start via MEMADRDS write: {:08x}", val);
                let mut state = self.giodma.state.lock();
                state.memadr = val;
                state.run |= DMA_RUN_RUN;
                state.run_real = true;
                drop(state);
                self.giodma.cond.notify_all();
                BUS_OK
            }
            REG_EEROM => {
                {
                    let mut eeprom = state.eeprom.lock();
                    // Bit 1: CS
                    eeprom.set_cs((val & (1 << 1)) != 0);
                    // Bit 3: SO (Data to EEPROM)
                    eeprom.set_di((val & (1 << 3)) != 0);
                    // Bit 2: SCK
                    eeprom.set_sk((val & (1 << 2)) != 0);
                }
                
                state.regs[(REG_EEROM / 4) as usize] = val;
                BUS_OK
            }
            _ => {
                let index = offset / 4;

                // Handle specific register write logic here if needed
                // For now, just store
                state.regs[index] = val;

                BUS_OK
            }
        }
    }

    // MC is a 32-bit device - 8/16-bit accesses not supported
    fn read8(&self, _addr: u64) -> BusRead8 {
        unimplemented!("MC does not support 8-bit reads");
    }

    fn write8(&self, _addr: u64, _val: u8) -> u32 {
        unimplemented!("MC does not support 8-bit writes");
    }

    fn read16(&self, _addr: u64) -> BusRead16 {
        unimplemented!("MC does not support 16-bit reads");
    }

    fn write16(&self, _addr: u64, _val: u16) -> u32 {
        unimplemented!("MC does not support 16-bit writes");
    }

    // 64-bit access: implement by calling 32-bit ops twice
    fn read64(&self, addr: u64) -> BusRead64 {
        let r_hi = self.read32(addr);
        if !r_hi.is_ok() { return BusRead64 { status: r_hi.status, data: 0 }; }
        let r_lo = self.read32(addr + 4);
        if !r_lo.is_ok() { return BusRead64 { status: r_lo.status, data: 0 }; }
        BusRead64::ok(((r_hi.data as u64) << 32) | (r_lo.data as u64))
    }

    fn write64(&self, addr: u64, val: u64) -> u32 {
        let hi = (val >> 32) as u32;
        let lo = val as u32;
        let ws = self.write32(addr, hi);
        if ws != BUS_OK { return ws; }
        self.write32(addr + 4, lo)
    }
}

impl Device for MemoryController {
    fn step(&self, _cycles: u64) {
        // Timers updated on access
    }

    fn stop(&self) {
        // Store under the state lock: the worker tests `dma_running` and
        // then waits while holding it, so a store between the two with no
        // lock would notify before the wait and `join` below would hang.
        {
            let _state = self.giodma.state.lock();
            self.running.store(false, Ordering::SeqCst);
        }
        self.giodma.cond.notify_all();
        self.state.lock().eeprom.lock().stop();
        let mut threads = self.threads.lock();
        for t in threads.drain(..) {
            let _ = t.join();
        }
    }

    fn start(&self) {
        if self.running.swap(true, Ordering::SeqCst) { return; }
        // Don't bill the guest for the time since construction.
        { let mut st = self.state.lock(); st.last_ns = st.clock.now(); }
        let mc = self.clone();
        self.threads.lock().push(thread::Builder::new().name("MC-DMA".to_string()).spawn(move || {
            mc.dma_worker();
        }).unwrap());
    }
    fn is_running(&self) -> bool { true }

    fn register_commands(&self) -> Vec<(String, String)> {
        vec![
            ("mc".to_string(), "Memory Controller commands: mc dma, mc dma xlate [vaddr] [w], mc regs".to_string()),
            ("eeprom".to_string(), "CPU/MC EEPROM commands (93C56 @ 0x1fa00030, CPU boot config incl. CACHSZ_REG @ word 0x11 — NOT the NVRAM/MAC chip, see `nveeprom`): eeprom dump | eeprom r <word> | eeprom w <word> <val>".to_string()),
        ]
    }

    fn execute_command(&self, cmd: &str, args: &[&str], mut writer: Box<dyn IoWrite + Send>) -> Result<(), String> {
        match cmd {
            "mc" => {
                if args.len() >= 2 && args[0] == "dma" && args[1] == "xlate" {
                    // mc dma xlate [vaddr] [w]: walk the DMA translation the
                    // way the engine would, without side effects. Default
                    // address: the current MEMADR.
                    let Some((ctl, tlb_hi, tlb_lo, memadr)) = self.giodma.state.try_lock()
                        .map(|s| (s.ctl, s.tlb_hi, s.tlb_lo, s.memadr))
                    else {
                        writeln!(writer, "DMA state busy, try again").unwrap();
                        return Ok(());
                    };
                    let vaddr = match args.get(2) {
                        Some(a) => u32::from_str_radix(a.trim_start_matches("0x"), 16)
                            .map_err(|e| format!("bad address {a}: {e}"))?,
                        None => memadr,
                    };
                    let writing = args.get(3).is_some_and(|a| *a == "w");
                    let w = self.dma_xlate_walk(ctl, tlb_hi, tlb_lo, vaddr, writing);
                    writeln!(writer, "DMA xlate {:08x} ({})  ctl={:08x} xlate={} page={} pte={}B",
                        vaddr, if writing { "write to memory" } else { "read from memory" }, ctl,
                        (ctl & DMA_CTL_XLATE) != 0, if w.page_16k { "16K" } else { "4K" },
                        if w.pte_8byte { 8 } else { 4 }).unwrap();
                    if (ctl & DMA_CTL_XLATE) != 0 {
                        match w.entry {
                            Some(i) => writeln!(writer, "  µTLB[{i}] hi={:08x} lo={:08x} valid={}  pte_base={:08x}",
                                tlb_hi[i], tlb_lo[i], tlb_lo[i] & 2 != 0, w.pte_base).unwrap(),
                            None => writeln!(writer, "  no µTLB entry for VPNhi {:08x} (entries {:08x?})",
                                vaddr & if w.pte_8byte { 0xffe0_0000 } else { 0xffc0_0000 }, tlb_hi).unwrap(),
                        }
                        if w.entry.is_some() && w.pte_addr != 0 {
                            writeln!(writer, "  vpn_lo={:#x}  pte_addr={:08x}  pte={}", w.vpn_lo, w.pte_addr,
                                match w.pte {
                                    Some(p) => format!("{:08x} (valid={} dirty={} pfn={:#x})", p, p & 2 != 0, p & 4 != 0, (p & 0x03ff_ffc0) >> 6),
                                    None => "unreadable".to_string(),
                                }).unwrap();
                        }
                    }
                    match w.result {
                        Ok(p) => writeln!(writer, "  -> phys {:08x}", p).unwrap(),
                        Err(f) => writeln!(writer, "  -> FAULT {:?}", f).unwrap(),
                    }
                    return Ok(());
                }
                if !args.is_empty() && args[0] == "dma" {
                    // Try to get DMA state without blocking — use try_lock so the monitor
                    // remains usable even if the DMA thread currently holds the lock.
                    match self.giodma.state.try_lock() {
                        Some(s) => {
                            writeln!(writer, "=== MC GIO DMA Status ===").unwrap();
                            writeln!(writer, "  run        : {:02x}  (running={})", s.run, s.run_real).unwrap();
                            writeln!(writer, "  cause      : {:08x}", s.cause).unwrap();
                            writeln!(writer, "  ctl        : {:08x}  (xlate={} ie={} page={} pte={}B)",
                                s.ctl,
                                (s.ctl & DMA_CTL_XLATE) != 0,
                                (s.ctl & DMA_CTL_INT_ENABLE) != 0,
                                if (s.ctl & 2) != 0 { "16K" } else { "4K" },
                                if (s.ctl & 1) != 0 { 8 } else { 4 }).unwrap();
                            writeln!(writer, "  memadr     : {:08x}", s.memadr).unwrap();
                            writeln!(writer, "  size       : {:08x}  (lines={} width={})",
                                s.size, (s.size >> 16) & 0xFFFF, s.size & 0xFFFF).unwrap();
                            writeln!(writer, "  stride     : {:08x}  (zoom={} stride={})",
                                s.stride, (s.stride >> 16) & 0x3FF, s.stride as i16).unwrap();
                            writeln!(writer, "  count      : {:08x}  (zoom_cnt={} byte_cnt={})",
                                s.count, (s.count >> 16) & 0x3FF, s.count & 0xFFFF).unwrap();
                            writeln!(writer, "  gio_adr    : {:08x}", s.gio_adr).unwrap();
                            writeln!(writer, "  mode       : {:08x}  (to_host={} fill={} dir_up={} sync={} long={})",
                                s.mode,
                                (s.mode & DMA_MODE_TO_HOST) != 0,
                                (s.mode & DMA_MODE_FILL) != 0,
                                (s.mode & DMA_MODE_DIR) != 0,
                                (s.mode & DMA_MODE_SYNC) != 0,
                                (s.mode & DMA_MODE_LONG) != 0).unwrap();
                            writeln!(writer, "  stdma      : {:08x}", s.stdma).unwrap();
                            writeln!(writer, "  gio_mask   : {:08x}  gio_sub: {:08x}", s.gio_mask, s.gio_sub).unwrap();
                            writeln!(writer, "  µTLB:").unwrap();
                            for i in 0..4 {
                                let hi = s.tlb_hi[i];
                                let lo = s.tlb_lo[i];
                                let valid = (lo & 2) != 0;
                                let pte_base = (lo & 0x03ffffc0) << 6;
                                writeln!(writer, "    [{i}] hi={hi:08x} lo={lo:08x}  vpnhi={:08x} valid={valid} pte_base={pte_base:08x}",
                                    hi & 0xffc00000).unwrap();
                            }
                        }
                        None => {
                            writeln!(writer, "MC DMA: state lock is currently held by DMA thread").unwrap();
                        }
                    }
                } else if !args.is_empty() && args[0] == "regs" {
                    let s = self.state.lock();
                    let r = &s.regs;
                    let reg = |off: u32| r[(off / 4) as usize];
                    writeln!(writer, "=== MC Registers ===").unwrap();
                    writeln!(writer, "  CPUCTRL0     : {:08x}", reg(REG_CPUCTRL0)).unwrap();
                    writeln!(writer, "  CPUCTRL1     : {:08x}", reg(REG_CPUCTRL1)).unwrap();
                    writeln!(writer, "  SYSID        : {:08x}", reg(REG_SYSID)).unwrap();
                    writeln!(writer, "  RPSS_DIVIDER : {:08x}", reg(REG_RPSS_DIVIDER)).unwrap();
                    writeln!(writer, "  CTRLD        : {:08x}  ({} writes, last {}: {})", reg(REG_CTRLD),
                        s.ctrld_write_count, s.ctrld_writes.len(),
                        s.ctrld_writes.iter().map(|v| format!("{v:x}")).collect::<Vec<_>>().join(" ")).unwrap();
                    writeln!(writer, "  REF_CTR      : {:08x}", reg(REG_REF_CTR)).unwrap();
                    writeln!(writer, "  GIO64_ARB    : {:08x}", reg(REG_GIO64_ARB)).unwrap();
                    writeln!(writer, "  CPU_TIME     : {:08x}", reg(REG_CPU_TIME)).unwrap();
                    writeln!(writer, "  LB_TIME      : {:08x}", reg(REG_LB_TIME)).unwrap();
                    writeln!(writer, "  MEMCFG0      : {:08x}", reg(REG_MEMCFG0)).unwrap();
                    writeln!(writer, "  MEMCFG1      : {:08x}", reg(REG_MEMCFG1)).unwrap();
                    writeln!(writer, "  CPU_MEMACC   : {:08x}", reg(REG_CPU_MEMACC)).unwrap();
                    writeln!(writer, "  GIO_MEMACC   : {:08x}", reg(REG_GIO_MEMACC)).unwrap();
                    writeln!(writer, "  CPU_ERR_ADDR : {:08x}", reg(REG_CPU_ERROR_ADDR)).unwrap();
                    writeln!(writer, "  CPU_ERR_STAT : {:08x}", reg(REG_CPU_ERROR_STAT)).unwrap();
                    writeln!(writer, "  GIO_ERR_ADDR : {:08x}", reg(REG_GIO_ERROR_ADDR)).unwrap();
                    writeln!(writer, "  GIO_ERR_STAT : {:08x}", reg(REG_GIO_ERROR_STAT)).unwrap();
                    writeln!(writer, "  SYS_SEMA     : {}", s.sys_semaphore as u8).unwrap();
                    writeln!(writer, "  LOCK_MEM     : {:08x}", reg(REG_LOCK_MEMORY)).unwrap();
                    writeln!(writer, "  EISA_LOCK    : {:08x}", reg(REG_EISA_LOCK)).unwrap();
                } else {
                    writeln!(writer, "MC Status: OK").unwrap();
                    writeln!(writer, "  Usage: mc dma                    — show GIO DMA + µTLB status").unwrap();
                    writeln!(writer, "         mc regs                   — show MC control registers").unwrap();
                }
            }
            "eeprom" => {
                if args.is_empty() {
                    return Err("Usage: eeprom <dump|r|w> ...".to_string());
                }
                match args[0] {
                    "dump" => {
                        let state = self.state.lock();
                        let eeprom = state.eeprom.lock();
                        for (i, chunk) in eeprom.get_data().chunks(8).enumerate() {
                            let mut line = format!("  {:02X}:", i * 8);
                            for word in chunk { line.push_str(&format!(" {:04X}", word)); }
                            writeln!(writer, "{}", line).unwrap();
                        }
                    }
                    "r" => {
                        let addr_str = args.get(1).ok_or_else(|| "Usage: eeprom r <word 0-127>".to_string())?;
                        let addr: usize = usize::from_str_radix(addr_str.trim_start_matches("0x"), 16)
                            .or_else(|_| addr_str.parse())
                            .map_err(|_| format!("eeprom r: \"{}\" is not a number", addr_str))?;
                        let state = self.state.lock();
                        let eeprom = state.eeprom.lock();
                        let data = eeprom.get_data();
                        if addr >= data.len() {
                            return Err(format!("eeprom r: word {} out of range (0-{})", addr, data.len() - 1));
                        }
                        writeln!(writer, "{:02X}: {:04X}", addr, data[addr]).unwrap();
                    }
                    "w" => {
                        let addr_str = args.get(1).ok_or_else(|| "Usage: eeprom w <word 0-127> <val>".to_string())?;
                        let val_str = args.get(2).ok_or_else(|| "Usage: eeprom w <word 0-127> <val>".to_string())?;
                        let addr: usize = usize::from_str_radix(addr_str.trim_start_matches("0x"), 16)
                            .or_else(|_| addr_str.parse())
                            .map_err(|_| format!("eeprom w: \"{}\" is not a number", addr_str))?;
                        let val: u16 = u16::from_str_radix(val_str.trim_start_matches("0x"), 16)
                            .or_else(|_| val_str.parse())
                            .map_err(|_| format!("eeprom w: \"{}\" is not a number", val_str))?;
                        if addr >= 128 {
                            return Err(format!("eeprom w: word {} out of range (0-127)", addr));
                        }
                        let state = self.state.lock();
                        state.eeprom.lock().set_word(addr, val);
                        writeln!(writer, "{:02X}: {:04X}", addr, val).unwrap();
                    }
                    _ => return Err("Usage: eeprom <dump|r|w> ...".to_string()),
                }
            }
            _ => return Err(format!("Unknown MC command: {}", cmd)),
        }
        Ok(())
    }
}

// ============================================================================
// Resettable + Saveable for MemoryController
// ============================================================================

impl Resettable for MemoryController {
    fn power_on(&self) {
        let mut state = self.state.lock();
        state.regs = Self::init_registers(self.guinness);
        Self::latch_little(&mut state);
        self.apply_gio_order(&state);
        state.sys_semaphore = false;
        state.user_semaphores = [false; 16];
        state.cpu_cycle_acc = 0;
        state.rpss_cycle_acc = 0;

        let mut dma = self.giodma.state.lock();
        *dma = GioDmaState {
            gio_mask: 0, gio_sub: 0, cause: 0, ctl: 0,
            tlb_hi: [0; 4], tlb_lo: [0; 4],
            memadr: 0, size: 0, stride: 0, gio_adr: 0,
            mode: 0, count: 0, run: 0, stdma: 0, run_real: false,
        };
    }
}

impl Saveable for MemoryController {
    fn save_state(&self) -> toml::Value {
        let state = self.state.lock();
        let dma = self.giodma.state.lock();
        let mut tbl = toml::map::Map::new();

        tbl.insert("regs".into(), u32_slice_to_toml(&state.regs));
        tbl.insert("sys_semaphore".into(),  toml::Value::Boolean(state.sys_semaphore));
        tbl.insert("user_semaphores".into(), toml::Value::Array(
            state.user_semaphores.iter().map(|&b| toml::Value::Boolean(b)).collect()
        ));

        let mut d = toml::map::Map::new();
        d.insert("gio_mask".into(), hex_u32(dma.gio_mask));
        d.insert("gio_sub".into(),  hex_u32(dma.gio_sub));
        d.insert("cause".into(),    hex_u32(dma.cause));
        d.insert("ctl".into(),      hex_u32(dma.ctl));
        d.insert("tlb_hi".into(), u32_slice_to_toml(&dma.tlb_hi));
        d.insert("tlb_lo".into(), u32_slice_to_toml(&dma.tlb_lo));
        d.insert("memadr".into(),   hex_u32(dma.memadr));
        d.insert("size".into(),     hex_u32(dma.size));
        d.insert("stride".into(),   hex_u32(dma.stride));
        d.insert("gio_adr".into(),  hex_u32(dma.gio_adr));
        d.insert("mode".into(),     hex_u32(dma.mode));
        d.insert("count".into(),    hex_u32(dma.count));
        d.insert("run".into(),      hex_u32(dma.run));
        d.insert("stdma".into(),    hex_u32(dma.stdma));
        d.insert("run_real".into(), toml::Value::Boolean(dma.run_real));
        tbl.insert("giodma".into(), toml::Value::Table(d));
        tbl.insert("eeprom".into(), state.eeprom.lock().save_state_owned());

        toml::Value::Table(tbl)
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let mut state = self.state.lock();
        let mut dma = self.giodma.state.lock();

        if let Some(r) = get_field(v, "regs") { load_u32_slice(r, &mut state.regs); }
        if let Some(x) = get_field(v, "sys_semaphore") { state.sys_semaphore = toml_bool(x).unwrap_or(false); }
        if let Some(toml::Value::Array(arr)) = get_field(v, "user_semaphores") {
            for (i, item) in arr.iter().enumerate() {
                if i >= 16 { break; }
                state.user_semaphores[i] = toml_bool(item).unwrap_or(false);
            }
        }

        if let Some(d) = get_field(v, "giodma") {
            macro_rules! ldu32 { ($f:ident) => {
                if let Some(x) = get_field(d, stringify!($f)) { dma.$f = toml_u32(x).unwrap_or(0); }
            }}
            ldu32!(gio_mask); ldu32!(gio_sub); ldu32!(cause); ldu32!(ctl);
            ldu32!(memadr); ldu32!(size); ldu32!(stride); ldu32!(gio_adr);
            ldu32!(mode); ldu32!(count); ldu32!(run); ldu32!(stdma);
            if let Some(r) = get_field(d, "tlb_hi") { load_u32_slice(r, &mut dma.tlb_hi); }
            if let Some(r) = get_field(d, "tlb_lo") { load_u32_slice(r, &mut dma.tlb_lo); }
            if let Some(x) = get_field(d, "run_real") { dma.run_real = toml_bool(x).unwrap_or(false); }
        }

        if let Some(e) = get_field(v, "eeprom") {
            state.eeprom.lock().load_state_mut(e)?;
        }

        self.apply_gio_order(&state);
        // Place the banks as a MEMCFG write does: a machine restored before
        // its PROM ran still has the reset decode.
        drop(dma);
        if let Some(cb) = self.memcfg_callback.get() {
            let (m0, m1) = (state.regs[(REG_MEMCFG0 / 4) as usize], state.regs[(REG_MEMCFG1 / 4) as usize]);
            cb(self.parse_memcfg(m0, m1));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::Clock;

    #[test]
    fn sysid_matches_guinness_profile() {
        let eeprom = Arc::new(Mutex::new(Eeprom93c56::new()));
        let indy = MemoryController::new(eeprom.clone(), true, [0u32; 4]);
        let sysid = indy.read32((MC_BASE + REG_SYSID) as u64).data;
        assert_eq!(sysid, 0x0000_0013, "Indy IP24 (guinness) SYSID");
        let gio_arb = indy.read32((MC_BASE + REG_GIO64_ARB) as u64).data;
        assert_eq!(gio_arb & 0x400, 0x400, "Indy ONE_GIO set");

        let fullhouse = MemoryController::new(eeprom, false, [0u32; 4]);
        let sysid = fullhouse.read32((MC_BASE + REG_SYSID) as u64).data;
        assert_eq!(sysid, 0x0000_0013, "Indigo2-class (fullhouse) SYSID — Rev C on both profiles, see MAME mc.cpp");
        let gio_arb = fullhouse.read32((MC_BASE + REG_GIO64_ARB) as u64).data;
        assert_eq!(gio_arb & 0x400, 0, "fullhouse dual GIO — ONE_GIO clear");
    }

    /// Records the signals the MC sends the CPU.
    #[derive(Default)]
    struct SpyCpu(Mutex<Vec<Signal>>);
    impl Device for SpyCpu {
        fn step(&self, _: u64) {}
        fn stop(&self) {}
        fn start(&self) {}
        fn is_running(&self) -> bool { true }
        fn signal(&self, signal: Signal) { self.0.lock().push(signal); }
    }

    fn mc_with_word0(w0: u16) -> MemoryController {
        let eeprom = Arc::new(Mutex::new(Eeprom93c56::new()));
        eeprom.lock().set_word(0, w0);
        MemoryController::new(eeprom, true, [0; 4])
    }

    fn ctrl0(mc: &MemoryController) -> u32 { mc.read32((MC_BASE + 4 + REG_CPUCTRL0) as u64).data }

    #[test]
    fn eerom_word0_sets_the_mc_and_r4000_byte_orders() {
        let spy: Arc<dyn Device> = Arc::new(SpyCpu::default());
        let mc = mc_with_word0(0xFBFF);
        mc.set_cpu(Arc::downgrade(&spy), true);
        assert!(!mc.eerom_big_endian());
        assert_ne!(ctrl0(&mc) & CPUCTRL0_LITTLE, 0);

        // Power-on latches LITTLE afresh.
        mc.state.lock().eeprom.lock().set_word(0, 0x7FFF);
        mc.power_on();
        assert_eq!(ctrl0(&mc) & CPUCTRL0_LITTLE, 0);
    }

    /// An R5000 does not read the R4000's EndBit and starts big-endian. The file can
    /// still say little-endian, from an R4400 the machine had before: the MC then
    /// stays big-endian with the CPU, from power-on and across a restart.
    #[test]
    fn a_cpu_that_ignores_the_eerom_keeps_the_mc_big_endian() {
        let spy = Arc::new(SpyCpu::default());
        let dev: Arc<dyn Device> = spy.clone();
        let mc = mc_with_word0(0xFBFF);
        let steered = Arc::new(Mutex::new(Vec::new()));
        let log = steered.clone();
        mc.set_gio_order_callback(Box::new(move |little| log.lock().push(little)));
        mc.set_cpu(Arc::downgrade(&dev), false);
        let little = |mc: &MemoryController| ctrl0(mc) & CPUCTRL0_LITTLE != 0;
        assert!(mc.eerom_big_endian() && !little(&mc) && !mc.little_endian());
        mc.power_on();
        assert!(!little(&mc) && !mc.little_endian());
        mc.write32((MC_BASE + 4 + REG_CPUCTRL0) as u64, CPUCTRL0_WR_ST);
        assert_eq!(*spy.0.lock(), [Signal::ColdReset(true)]);
        assert!(!little(&mc) && !mc.little_endian());
        assert!(steered.lock().iter().all(|&l| !l), "GIO is never steered little-endian");

        // The same file under an R4400: the order is read once the CPU is known.
        mc.set_cpu(Arc::downgrade(&dev), true);
        assert!(!mc.eerom_big_endian() && little(&mc) && mc.little_endian());
        assert_eq!(steered.lock().last(), Some(&true));
    }

    #[test]
    fn wr_st_cold_restarts_the_cpu_in_the_eerom_order_and_wrst_only_pulses_reset() {
        let spy = Arc::new(SpyCpu::default());
        let dev: Arc<dyn Device> = spy.clone();
        let mc = mc_with_word0(0x7FFF);
        mc.set_cpu(Arc::downgrade(&dev), true);
        let ctrl0_addr = (MC_BASE + 4 + REG_CPUCTRL0) as u64;

        // The flip's store: WR_ST alone, after the EEROM was rewritten little-endian.
        mc.state.lock().eeprom.lock().set_word(0, 0xFBFF);
        mc.write32(ctrl0_addr, CPUCTRL0_WR_ST);
        assert_eq!(*spy.0.lock(), [Signal::ColdReset(false)]);
        assert_ne!(ctrl0(&mc) & CPUCTRL0_LITTLE, 0, "WR_ST clocks LITTLE in from the EEROM");
        // Without WR_ST, LITTLE is what software writes.
        mc.write32(ctrl0_addr, 0);
        assert_eq!(ctrl0(&mc) & CPUCTRL0_LITTLE, 0);

        spy.0.lock().clear();
        mc.write32(ctrl0_addr, CPUCTRL0_WRST);
        assert_eq!(*spy.0.lock(), [Signal::Reset(true)]);
    }

    /// The file outlives the CPU it was written with, so what follows from the CPU is
    /// set again at each start, and what a guest wrote is kept.
    #[test]
    fn the_eerom_is_fitted_to_the_cpu_at_each_start() {
        let mut e = Eeprom93c56::new();
        fit_cpu_eerom(&mut e, true);
        assert_eq!((e.get_data()[0], e.cachsz()), (0x7FFF, 0xFFFF), "new, with an L2");
        e.set_word(0, 0xFBFF);
        fit_cpu_eerom(&mut e, false);
        assert_eq!((e.get_data()[0], e.cachsz()), (0xFBFF, 0), "a CPU without one says so");
        fit_cpu_eerom(&mut e, true);
        assert_eq!((e.get_data()[0], e.cachsz()), (0xFBFF, 0xFFFF), "and its 0 does not outlive it");
        e.set_cachsz(256);
        fit_cpu_eerom(&mut e, true);
        assert_eq!(e.cachsz(), 256, "a size the guest wrote stays");
    }

    #[test]
    fn a_stopped_mc_keeps_the_eerom_in_its_file() {
        use crate::devlog::LogModule;
        let path = crate::test_temp::TempPath::new("mc-eerom");
        let file = path.to_str().unwrap().to_owned();
        let eeprom = Arc::new(Mutex::new(Eeprom93c56::with_path(LogModule::Eeprom, file.clone())));
        eeprom.lock().set_word(0, 0xFBFF);
        MemoryController::new(eeprom, true, [0; 4]).stop();

        let reloaded = Eeprom93c56::with_path(LogModule::Eeprom, file);
        assert_eq!(reloaded.get_data()[0], 0xFBFF);
    }

    #[test]
    fn the_gio_steering_follows_cpuctrl0_little() {
        let mc = mc_with_word0(0x7FFF);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        mc.set_gio_order_callback(Box::new(move |little| log.lock().push(little)));
        let ctrl0_addr = (MC_BASE + 4 + REG_CPUCTRL0) as u64;
        mc.write32(ctrl0_addr, CPUCTRL0_LITTLE);
        mc.write32(ctrl0_addr, CPUCTRL0_LITTLE | 1);
        mc.write32(ctrl0_addr, 0);
        assert_eq!(*seen.lock(), [false, true, false], "wired to the current state, then each change");

        // A restore steers by the restored register.
        let little = mc_with_word0(0xFBFF);
        let spy: Arc<dyn Device> = Arc::new(SpyCpu::default());
        little.set_cpu(Arc::downgrade(&spy), true);
        mc.load_state(&little.save_state()).unwrap();
        assert_eq!(seen.lock().last(), Some(&true));
    }

    #[test]
    fn the_quirk_keeps_gio_timeouts_from_aborting() {
        let mc = MemoryController::new(Arc::new(Mutex::new(Eeprom93c56::new())), false, [0u32; 4]);
        mc.write32((MC_BASE + REG_CPUCTRL1) as u64, 0x16);
        assert!(mc.report_gio_timeout(0x1f46_a07c), "ABORT_EN aborts a timed-out read");
        mc.set_gio_timeout_aborts(false);
        assert!(!mc.report_gio_timeout(0x1f46_a07c), "the quirk keeps the read from aborting");
        assert_eq!(mc.read32((MC_BASE + REG_CPUCTRL1) as u64).data, 0x16, "CPUCTRL1 reads back as written");
    }

    #[test]
    fn test_mc_internal_access() {
        let eeprom = Arc::new(Mutex::new(Eeprom93c56::new()));
        let mc = MemoryController::new(eeprom, true, [0u32; 4]);

        // Write to CPUCTRL0 (offset 0) via BusDevice
        let val = 0x12345678;
        assert_eq!(mc.write32((MC_BASE + REG_CPUCTRL0) as u64, val), BUS_OK); // BusDevice implemented on MemoryController

        // Read back via BusDevice
        { let _r = mc.read32((MC_BASE + REG_CPUCTRL0) as u64); assert!(_r.is_ok(), "Failed to read CPUCTRL0"); assert_eq!(_r.data, val); }
    }

    /// Phase 1.7 round-trip: a fresh MC loaded from a captured save_state must
    /// re-serialize byte-identically. Catches load_state forgetting a field
    /// (regs, semaphores, GIO DMA registers) that save_state writes.
    #[test]
    fn save_load_round_trip() {
        let eeprom = Arc::new(Mutex::new(Eeprom93c56::new()));
        let src = MemoryController::new(eeprom.clone(), true, [128, 128, 0, 0]);

        // Mutate registers and DMA state so we're not testing all-default state.
        let _ = src.write32((MC_BASE + REG_CPUCTRL0) as u64, 0xdead_beef);
        {
            let mut s = src.state.lock();
            s.sys_semaphore = true;
            s.user_semaphores[0] = true;
            s.user_semaphores[7] = true;
            s.user_semaphores[15] = true;
        }
        {
            let mut d = src.giodma.state.lock();
            d.gio_mask = 0x0000_00ff;
            d.gio_sub  = 0x0000_0001;
            d.cause    = 0x0000_0010;
            d.ctl      = 0x4000_0000;
            d.memadr   = 0x0800_0000;
            d.size     = 0x0000_1000;
            d.stride   = 0x0000_0040;
            d.gio_adr  = 0x1f00_0000;
            d.mode     = 0x0000_0007;
            d.count    = 0x0000_0040;
            d.run      = 0x0000_0001;
            d.stdma    = 0x0000_0002;
            d.tlb_hi[0] = 0xa5a5_a5a5;
            d.tlb_lo[1] = 0x5a5a_5a5a;
            d.run_real = true;
        }
        let v1 = src.save_state();

        let dst = MemoryController::new(eeprom, true, [128, 128, 0, 0]);
        dst.load_state(&v1).expect("load_state");
        let v2 = dst.save_state();

        assert_eq!(v1, v2, "MemoryController save_state mismatch after load_state round-trip");
    }

    #[test]
    fn a_reading_behind_the_last_is_no_time_passing() {
        let eeprom = Arc::new(Mutex::new(Eeprom93c56::new()));
        let clock = Clock::stepped();
        clock.step(2_000_000);
        let mc = MemoryController::new_for_profile(eeprom, true, [0u32; 4], false, clock);
        let mut st = mc.state.lock();
        st.last_ns = 3_000_000;
        st.update_timers();
        assert_eq!(st.last_ns, 3_000_000);
    }

    /// A stopped machine clock holds the counters.
    #[test]
    fn counters_hold_while_the_machine_clock_is_stopped() {
        let eeprom = Arc::new(Mutex::new(Eeprom93c56::new()));
        let clock = Clock::new();
        let mc = MemoryController::new_for_profile(eeprom, true, [0u32; 4], false, clock.clone());
        let ref_ctr = || {
            mc.state.lock().update_timers();
            mc.state.lock().regs[(REG_REF_CTR / 4) as usize]
        };
        clock.stop();
        let held = ref_ctr();
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert_eq!(ref_ctr(), held);
    }

    /// A restore into a machine whose PROM never ran must place the saved
    /// banks, or RAM reads as unmapped after the guest resumes.
    #[test]
    fn load_state_places_the_saved_banks() {
        use crate::ip22_bus::{BANK_SIZE, LOMEM_BASE};
        let eeprom = Arc::new(Mutex::new(Eeprom93c56::new()));
        let src = MemoryController::new(eeprom.clone(), true, [128, 128, 0, 0]);
        let h0 = MemoryController::encode_memcfg_half(LOMEM_BASE, 128).unwrap();
        let h1 = MemoryController::encode_memcfg_half(LOMEM_BASE + BANK_SIZE, 128).unwrap();
        let _ = src.write32((MC_BASE + REG_MEMCFG0) as u64, ((h0 as u32) << 16) | h1 as u32);
        let saved = src.save_state();

        let dst = MemoryController::new(eeprom, true, [128, 128, 0, 0]);
        let placed = Arc::new(Mutex::new(None));
        let sink = placed.clone();
        dst.set_memcfg_callback(Box::new(move |banks| *sink.lock() = Some(banks)));
        dst.load_state(&saved).expect("load_state");
        let banks = placed.lock().expect("load_state did not place the banks");
        assert_eq!(banks[0].map(|b| b.0), Some(LOMEM_BASE));
        assert_eq!(banks[1].map(|b| b.0), Some(LOMEM_BASE + BANK_SIZE));
    }

    /// Fails at 1.5e9 counts without the re-anchor in `start()`.
    #[test]
    fn start_reanchors_timebase() {
        let eeprom = Arc::new(Mutex::new(Eeprom93c56::new()));
        let clock = Clock::stepped();
        clock.step(100_000_000_000);
        let mc = MemoryController::new_for_profile(eeprom, true, [0u32; 4], false, clock);
        mc.state.lock().last_ns = 0;

        mc.start();
        let rpss = mc.read32((MC_BASE + REG_RPSS_CTR) as u64).data;
        mc.stop();

        // The 100 s stale interval is 1.5e9 counts at 50 MHz through DIV=10
        // INC=3. 15e6 is one second at that same rate.
        assert!(rpss < 15_000_000,
            "RPSS_CTR advanced {rpss} counts across a stopped interval");
    }

    #[test]
    fn memcfg_encode_decode_roundtrip() {
        use crate::ip22_bus::{BANK_SIZE, HIMEM_BASE, LOMEM_BASE};
        for (base, size) in [
            (LOMEM_BASE, 128u32),
            (LOMEM_BASE + BANK_SIZE, 128),
            (HIMEM_BASE, 64),
            (HIMEM_BASE + BANK_SIZE, 64),
        ] {
            let half = MemoryController::encode_memcfg_half(base, size).unwrap();
            let info = MemoryController::memcfg_bank_info(half, size);
            assert!(info.is_some(), "base={base:#x} size={size}");
            assert_eq!(info.unwrap().0, base);
        }
    }

    #[test]
    fn himem_synthesis_after_lomem_post() {
        use crate::ip22_bus::{BANK_SIZE, LOMEM_BASE};

        let eeprom = Arc::new(Mutex::new(Eeprom93c56::new()));
        let mc = MemoryController::new(eeprom, true, [128, 128, 64, 64]);
        let h0 = MemoryController::encode_memcfg_half(LOMEM_BASE, 128).unwrap();
        let h1 = MemoryController::encode_memcfg_half(LOMEM_BASE + BANK_SIZE, 128).unwrap();
        let memcfg0 = ((h0 as u32) << 16) | (h1 as u32);
        assert_eq!(mc.write32((MC_BASE + REG_MEMCFG0) as u64, memcfg0), BUS_OK);

        let (m0, m1) = mc.get_memcfg();
        let addrs = mc.parse_memcfg(m0, m1);
        assert!(addrs[0].is_some() && addrs[1].is_some());
        assert!(addrs[2].is_some(), "bank 2 should be synthesized");
        assert!(addrs[3].is_some(), "bank 3 should be synthesized");
        assert_eq!(addrs[2].unwrap().0, crate::ip22_bus::HIMEM_BASE);
    }

    /// The IP28 PROM's own MEMCFG0 write, copied from a POST trace:
    /// `0x2320_2324` — two 64 MB banks at 0x20000000 and 0x24000000.
    ///
    /// Size field 3 means four units of 16 MB, because the IP28 granule is the
    /// base shift (24), not IP22's 22. Decoding it with IP22's table called the
    /// same bank 256 MB, which is how banks 2 and 3 came to claim memory that
    /// was not there.
    #[test]
    fn ip28_memcfg_matches_what_the_prom_writes() {
        const OBSERVED: u32 = 0x2320_2324;
        let h0 = (OBSERVED >> 16) as u16;
        let h1 = (OBSERVED & 0xFFFF) as u16;

        assert_eq!(MemoryController::encode_memcfg_half_at(24, 0x2000_0000, 64), Some(h0));
        assert_eq!(MemoryController::encode_memcfg_half_at(24, 0x2400_0000, 64), Some(h1));

        let (base0, mask0, limit0, _) = MemoryController::memcfg_bank_info_at(24, h0, 64).unwrap();
        assert_eq!(base0, 0x2000_0000);
        assert_eq!(limit0, 64 << 20, "a 64 MB bank must not claim more");
        assert_eq!(mask0, (64 << 20) - 1, "and must alias within its own 64 MB");

        let (base1, _, limit1, _) = MemoryController::memcfg_bank_info_at(24, h1, 64).unwrap();
        assert_eq!(base1, 0x2400_0000);
        assert_eq!(base1, base0 + limit0, "banks 0 and 1 are contiguous, not overlapping");
        assert_eq!(limit1, 64 << 20);
    }

    /// Four 64 MB banks must tile 0x20000000..0x30000000 with no overlap and no
    /// gap. The failure this pins is the one that stalled the IRIX install:
    /// bank 2 landed on top of bank 0 and bank 3 claimed 256 MB, so the top of
    /// "memory" was 0x38000000 and the miniroot was loaded into nothing.
    #[test]
    fn ip28_four_banks_tile_without_overlap() {
        let mut next = 0x2000_0000u32;
        for bank in 0..4 {
            let half = MemoryController::encode_memcfg_half_at(24, next, 64)
                .unwrap_or_else(|| panic!("bank {bank} did not encode"));
            let (base, _, limit, _) = MemoryController::memcfg_bank_info_at(24, half, 64).unwrap();
            assert_eq!(base, next, "bank {bank} base");
            assert_eq!(limit, 64 << 20, "bank {bank} limit");
            next = base + limit;
        }
        assert_eq!(next, 0x3000_0000, "256 MB total, ending where RAM ends");
    }

    #[test]
    fn ip28_512_mb_banks_probe_and_decode() {
        use crate::ppmem::PpMemory;
        let mc = MemoryController::new_for_profile(
            Arc::new(Mutex::new(Eeprom93c56::new())), false, [512, 512, 0, 0], true, Clock::new(),
        );
        // Real POST probes 0x3f20, then 0x7f20. With BNK clear,
        // the second subbank aliases the first; setting BNK exposes both.
        let (base, mask, limit, span) = mc.parse_memcfg(0x3f20_0000, 0)[0].unwrap();
        assert_eq!((base, mask, limit, span), (0x2000_0000, 0x0fff_ffff, 0x2000_0000, 0));
        let bank = PpMemory::new(512);
        bank.set_addr_mask(mask);
        bank.write32(base as u64, 0x1234_5678);
        assert_eq!(bank.read32(base as u64 + (256 << 20)).data, 0x1234_5678);
        let (_, mask, limit, span) = mc.parse_memcfg(0x7f20_0000, 0)[0].unwrap();
        assert_eq!((mask, limit, span), (0x1fff_ffff, 0x2000_0000, 0), "256 MB subbanks 256 MB apart are contiguous");
        bank.set_addr_mask(mask);
        bank.write32(base as u64 + (256 << 20), 0x8765_4321);
        assert_eq!(bank.read32(base as u64).data, 0x1234_5678);
        assert_eq!(bank.read32(base as u64 + (256 << 20)).data, 0x8765_4321);
        assert_eq!(bank.read32(base as u64 + (512 << 20)).data, 0x1234_5678);

        assert_eq!(MemoryController::encode_memcfg_half_at(24, 0x2000_0000, 512), Some(0x7f20));
        assert_eq!(MemoryController::encode_memcfg_half_at(24, 0x4000_0000, 512), Some(0x7f40));
        mc.write32((MC_BASE + REG_MEMCFG0) as u64, 0x7f20_7f40);
        let (m0, m1) = mc.get_memcfg();
        assert_eq!(m1, 0, "IP28 must leave the other banks to the PROM");
        assert_eq!(mc.parse_memcfg(m0, m1), [
            Some((0x2000_0000, 0x1fff_ffff, 0x2000_0000, 0)),
            Some((0x4000_0000, 0x1fff_ffff, 0x2000_0000, 0)),
            None, None,
        ]);
        assert_eq!(MemoryController::memcfg_bank_info_at(22, 0x3f20, 512), None);
    }

    /// A 128 MB IP28 bank is two 64 MB subbanks. The PROM sizes a subbank
    /// with BNK clear (0x3f20) and looks for the second one with BNK set
    /// (0x7f20), then writes 0x6720: size field 7 with BNK, as the MC
    /// specification lists the two-subbank sizes. Decoded as one 128 MB
    /// subbank, the PROM sized the bank as 256 MB and its data test failed.
    #[test]
    fn ip28_128_mb_banks_are_two_subbanks() {
        assert_eq!(MemoryController::encode_memcfg_half_at(24, 0x2000_0000, 128), Some(0x6720));
        assert_eq!(MemoryController::encode_memcfg_half_at(24, 0x2800_0000, 128), Some(0x6728));
        assert_eq!(MemoryController::encode_memcfg_half_at(24, 0x2000_0000, 32), Some(0x6120));
        let mc = MemoryController::new_for_profile(
            Arc::new(Mutex::new(Eeprom93c56::new())), false, [128, 128, 0, 0], true, Clock::new(),
        );
        // BNK clear: only the first subbank answers, every 64 MB.
        let (base, mask, limit, span) = mc.parse_memcfg(0x3f20_0000, 0)[0].unwrap();
        assert_eq!((base, mask, limit, span), (0x2000_0000, 0x03ff_ffff, 0x2000_0000, 0));
        // BNK set with the largest size: the subbanks answer 256 MB apart,
        // each mirrored at 64 MB. One mask cannot say that; the span does.
        let (_, mask, limit, span) = mc.parse_memcfg(0x7f20_0000, 0)[0].unwrap();
        assert_eq!((mask, limit, span), (0x07ff_ffff, 0x2000_0000, 0x1000_0000));
        // What the PROM settles on: 128 MB, contiguous, bank 1 straight after.
        assert_eq!(mc.parse_memcfg(0x6720_6728, 0), [
            Some((0x2000_0000, 0x07ff_ffff, 0x0800_0000, 0)),
            Some((0x2800_0000, 0x07ff_ffff, 0x0800_0000, 0)),
            None, None,
        ]);
    }

    /// The IP22 encodings are unchanged by the granule work.
    #[test]
    fn ip22_memcfg_encodings_are_unchanged() {
        for (size_mb, want) in [(8, (0, 1)), (16, (3, 0)), (32, (3, 1)), (64, (15, 0)), (128, (15, 1))] {
            assert_eq!(MemoryController::memcfg_size_rank_at(22, size_mb), Some(want), "{size_mb} MB");
        }
        let half = MemoryController::encode_memcfg_half_at(22, crate::ip22_bus::LOMEM_BASE, 64).unwrap();
        let (base, _, limit, _) = MemoryController::memcfg_bank_info_at(22, half, 64).unwrap();
        assert_eq!(base, crate::ip22_bus::LOMEM_BASE);
        assert_eq!(limit, 64 << 20);
    }
}
