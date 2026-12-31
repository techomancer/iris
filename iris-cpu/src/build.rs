//! Building the configured processor: the one place a [`Part`] becomes a
//! cache and executor type.
//!
//! Machines describe their processor with a [`CpuSpec`] and call [`build`],
//! which is not generic: the interpreter for every cache type is compiled
//! here, in this crate, and the machines only see `dyn CpuDevice`. A machine
//! that named `MipsExecutor<MipsTlb, C>` itself would compile its own copy of
//! the interpreter, so a change to machine code would recompile it.

use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use crate::mips_cache_v2::{CpuModel, MipsCache};
use crate::mips_core::MipsCore;
use crate::mips_exec::{CpuDevice, MipsCpu, MipsCpuConfig, MipsExecutor};
use crate::mips_tlb::{MipsTlb, Tlb};
use crate::parts::{CpuModule, Part};
use crate::memory_map::MemoryMap;
use crate::traits::BusDevice;

/// What an SN processor (IP27, IP35) passes to its bus: the 40-bit physical
/// address, with XKPHYS bits 58:57 riding along.
pub const CPU_PHYS_MASK: u64 = ((1u64 << 40) - 1) | (3u64 << 57);

/// What a machine's batch hook sees of its processor (see
/// [`MipsExecutor::batch_hook`]).
pub trait BatchCtx {
    fn core(&mut self) -> &mut MipsCore;
    /// After a change to CP0 Status (see `MipsExecutor::resync_privilege_state`).
    fn resync_privilege_state(&mut self);
}

impl<T: Tlb, C: CpuModel> BatchCtx for MipsExecutor<T, C> {
    fn core(&mut self) -> &mut MipsCore {
        &mut self.core
    }
    fn resync_privilege_state(&mut self) {
        MipsExecutor::resync_privilege_state(self)
    }
}

/// Called by the CPU thread between batches of instructions; see
/// [`MipsExecutor::batch_hook`].
pub type BatchHook = Box<dyn FnMut(&mut dyn BatchCtx) + Send>;

/// The Indy and Indigo2's shared statistics counters, which the status bar and
/// the monitor read.
pub struct CpuCounters {
    pub decoded: Arc<AtomicU64>,
    pub uncached_fetch: Arc<AtomicU64>,
    pub l1i_hit: Arc<AtomicU64>,
    pub l1i_fetch: Arc<AtomicU64>,
}

/// A processor as a machine wants it: [`build`] picks the cache type from
/// `part` (with `shadow` and `o2`, as [`with_cpu!`](crate::with_cpu) does) and
/// applies the rest in field order.
pub struct CpuSpec {
    pub part: &'static Part,
    /// The R4400 and R5000's shadow caches rather than the functional ones.
    pub shadow: bool,
    /// The O2's R10000 and R12000 cache types.
    pub o2: bool,
    /// The uncached connection.
    pub sysad: Arc<dyn BusDevice>,
    pub memory: Arc<MemoryMap>,
    /// See [`MipsExecutor::phys_mask`]; `None` keeps the default (no fold).
    pub phys_mask: Option<u64>,
    pub phys_alias: Option<(u64, u64, u64)>,
    pub phys_alias_bypass: Option<(u64, u64)>,
    /// `[machine] prid` and `fpu_prid` (see `MipsExecutor::set_ids`).
    pub ids: (Option<u32>, Option<u32>),
    /// See `MipsExecutor::set_clock_ec`.
    pub clock_ec: Option<u32>,
    /// Anything else the machine sets on the core: Count's rate, the timer
    /// manager, CPU number, Config.
    pub core: Option<Box<dyn FnOnce(&mut MipsCore)>>,
    /// The view of memory the JIT reads code through, if not `sysad` (see
    /// `MipsExecutor::set_cached_bus`).
    pub jit_bus: Option<Arc<dyn BusDevice>>,
    /// The bus the cache fills from, if not `sysad`.
    pub cache_bus: Option<Arc<dyn BusDevice>>,
    pub counters: Option<CpuCounters>,
    /// Symbol maps to load if the files exist (`prom.map`, `unix.map`).
    pub symbol_maps: &'static [&'static str],
    pub batch_hook: Option<BatchHook>,
    /// The machine's parking (`World::parking`): every CPU of a machine
    /// shares one, or a device's wake misses the CPU.
    pub parking: Arc<crate::smp::Parking>,
    /// See [`MipsCpuConfig::pool`]; [`PoolGroup`] fills it in.
    #[cfg(feature = "jitv2")]
    pub pool: Option<crate::mips_exec::PoolSeat>,
}

/// The CPUs of a machine that will share one pool of compiled code, built one
/// after the other: the first makes the pool and the rest are built on it.
/// The machine then calls `CpuDevice::share_jitv2` on each, before any runs.
#[derive(Default)]
pub struct PoolGroup {
    #[cfg(feature = "jitv2")]
    next: Option<crate::mips_exec::PoolSeat>,
}

impl PoolGroup {
    /// [`build`] the group's next CPU. `#[inline]` for the reason `build` is.
    #[inline]
    pub fn build(&mut self, spec: CpuSpec) -> Arc<dyn CpuDevice> {
        #[cfg(feature = "jitv2")]
        let spec = CpuSpec { pool: self.next.clone(), ..spec };
        let cpu = build(spec);
        #[cfg(feature = "jitv2")]
        {
            let next = self.next.as_ref().map_or(1, |seat| seat.cpu + 1);
            self.next = Some(crate::mips_exec::PoolSeat { pool: cpu.jitv2(), cpu: next });
        }
        cpu
    }
}

impl CpuSpec {
    /// `part` with the shadow cache, on `sysad` alone, everything else as built.
    pub fn new(part: &'static Part, sysad: Arc<dyn BusDevice>, memory: Arc<MemoryMap>, parking: Arc<crate::smp::Parking>) -> Self {
        CpuSpec {
            part,
            shadow: true,
            o2: false,
            sysad,
            memory,
            phys_mask: None,
            phys_alias: None,
            phys_alias_bypass: None,
            ids: (None, None),
            clock_ec: None,
            core: None,
            jit_bus: None,
            cache_bus: None,
            counters: None,
            symbol_maps: &[],
            batch_hook: None,
            parking,
            #[cfg(feature = "jitv2")]
            pool: None,
        }
    }

    /// A processor on an IP27 or IP35 node, populated as `module` says: `bus` is
    /// its uncached connection and `cached` the node's memory, which its cache
    /// fills from and its JIT reads through. `count_hz` is CP0 Count's rate, which
    /// the configuration may override. With `smp` a store-conditional is a
    /// host compare-exchange.
    #[allow(clippy::too_many_arguments)]
    pub fn sn(
        bus: Arc<dyn BusDevice>,
        cached: Arc<dyn BusDevice>,
        memory: Arc<MemoryMap>,
        module: &CpuModule,
        timers: &Arc<crate::hptimer::TimerManager>,
        count_hz: u64,
        cpu_id: usize,
        smp: bool,
        parking: Arc<crate::smp::Parking>,
    ) -> Self {
        let (config, timers) = (module.config(), timers.clone());
        CpuSpec {
            phys_mask: Some(CPU_PHYS_MASK),
            core: Some(Box::new(move |core: &mut MipsCore| {
                core.cp0_config = config;
                core.set_timer_manager(timers);
                core.set_count_hz(count_hz);
                core.count_write_samples = true;
                core.cpu_id = cpu_id as u8;
                core.smp = smp;
            })),
            jit_bus: Some(cached.clone()),
            cache_bus: Some(cached),
            ..CpuSpec::new(module.part, bus, memory, parking)
        }
    }
}

/// The executor `spec` describes, with cache type `C`. Generic, so only for
/// [`build`] and tests that need the executor itself.
pub fn build_exec<C>(spec: CpuSpec) -> Box<MipsExecutor<MipsTlb, C>>
where
    C: CpuModel + From<Arc<dyn BusDevice>>,
{
    let cfg = MipsCpuConfig {
        #[cfg(feature = "jitv2")]
        pool: spec.pool,
        ..MipsCpuConfig::for_model::<C>(spec.memory).with_prid(spec.part.prid())
    };
    let mut exec = Box::new(MipsExecutor::new(spec.sysad, MipsTlb::new(cfg.tlb_entries), &cfg));
    if let Some(mask) = spec.phys_mask {
        exec.phys_mask = mask;
    }
    exec.phys_alias = spec.phys_alias;
    exec.phys_alias_bypass = spec.phys_alias_bypass;
    exec.set_ids(spec.ids.0, spec.ids.1);
    exec.set_clock_ec(spec.clock_ec);
    exec.core.parking = spec.parking;
    if let Some(core) = spec.core {
        core(&mut exec.core);
    }
    if let Some(bus) = spec.jit_bus {
        exec.set_cached_bus(bus);
    }
    if let Some(bus) = spec.cache_bus {
        exec.cache = C::from(bus);
    }
    if let Some(c) = spec.counters {
        exec.decoded_count = c.decoded;
        exec.uncached_fetch_count = c.uncached_fetch;
        exec.cache.set_l1i_counters(c.l1i_hit, c.l1i_fetch);
        // The executor keeps raw pointers to some of what was just replaced.
        exec.rebind_atomic_ptrs();
    }
    if !spec.symbol_maps.is_empty() {
        let mut symbols = exec.symbols.lock();
        for path in spec.symbol_maps {
            if let Ok(count) = symbols.load(path) {
                println!("Loaded {} symbols from {}", count, path);
            }
        }
    }
    exec.batch_hook = spec.batch_hook;
    exec
}

/// The processor `spec` describes.
///
/// `#[inline]` on purpose: it makes the caller's crate (`iris`) compile this
/// function and with it the interpreter for every cache type. Compiled in
/// this crate instead, the bench suite ran 10% slower at one codegen unit and
/// 4% slower at 16 (2026-12-19); see clanker/plans/crate-split.md.
#[inline]
pub fn build(spec: CpuSpec) -> Arc<dyn CpuDevice> {
    let part = spec.part;
    crate::with_cpu!(part, spec.shadow, spec.o2, C => {
        Arc::new(MipsCpu::new(*build_exec::<C>(spec))) as Arc<dyn CpuDevice>
    })
}

/// A processor of type `C` on an IP27 or IP35 node; see [`CpuSpec::sn`]. For tests
/// that need the executor, each with parking of its own; machines use [`build`].
#[allow(clippy::too_many_arguments)]
pub fn build_cpu<C>(
    bus: Arc<dyn BusDevice>,
    cached: Arc<dyn BusDevice>,
    memory: Arc<MemoryMap>,
    module: &CpuModule,
    timers: &Arc<crate::hptimer::TimerManager>,
    count_hz: u64,
    cpu_id: usize,
    smp: bool,
) -> Box<MipsExecutor<MipsTlb, C>>
where
    C: CpuModel + From<Arc<dyn BusDevice>>,
{
    build_exec::<C>(CpuSpec::sn(bus, cached, memory, module, timers, count_hz, cpu_id, smp, Arc::new(crate::smp::Parking::new())))
}

/// Run `$body` with `$C` the cache type of `$part`, chosen once at machine
/// construction so the hot path carries no per-model branch. `$shadow` picks
/// the shadow caches for the R4400 and R5000, which also have the functional
/// ones (`CacheModel`). `$o2` selects the O2's R10000 and R12000 types, whose
/// secondary caches have 64-byte lines where the others have 128. The R16000's
/// secondary cache size is a type parameter, so `l2_kb` picks the type here, once;
/// an R12000 with 8 MB has its own.
#[macro_export]
macro_rules! with_cpu {
    ($part:expr, $shadow:expr, $o2:expr, $C:ident => $body:expr) => {{
        use $crate::mips_cache_shadow as sh;
        use $crate::mips_cache_v2 as full;
        use $crate::parts::Family as F;
        match ($part.family, $shadow, $o2) {
            (F::R4400, true, _) => { type $C = sh::R4400ShadowCache; $body }
            (F::R4400, false, _) => { type $C = full::R4400Cache; $body }
            (F::R5000, true, _) => { type $C = sh::R5000ShadowCache; $body }
            (F::R5000, false, _) => { type $C = full::R5000Cache; $body }
            (F::R10000, _, true) => { type $C = sh::R10000O2ShadowCache; $body }
            (F::R10000, _, false) => { type $C = sh::R10000ShadowCache; $body }
            (F::R12000, _, false) if $part.l2_kb == 4096 => { type $C = sh::R12000Module4MShadowCache; $body }
            (F::R12000, _, false) if $part.l2_kb == 8192 => { type $C = sh::R12000Scache8ShadowCache; $body }
            (F::R12000 | F::R14000, _, true) => { type $C = sh::R12000O2ShadowCache; $body }
            (F::R12000 | F::R14000, _, false) => { type $C = sh::R12000ShadowCache; $body }
            (F::R16000, _, _) if $part.l2_kb == 8192 => { type $C = sh::R16000Scache8ShadowCache; $body }
            (F::R16000, _, _) if $part.l2_kb == 16384 => { type $C = sh::R16000Scache16ShadowCache; $body }
            (F::R16000, _, _) => { type $C = sh::R16000ShadowCache; $body }
        }
    }};
}

#[cfg(test)]
mod tests {
    use crate::mips_cache_v2::{CpuModel, MipsCache};
    use crate::parts::{R12000_360, R12000_400_8M, R16000_1000, R16000_700_EARLY, R16000_800, R16000_900};

    /// `l2_kb` picks the R16000 type: 4, 8 or 16 MiB of secondary cache.
    #[test]
    fn an_r16000_part_gets_the_cache_type_of_its_secondary_size() {
        for (part, mib) in [(&R16000_700_EARLY, 4), (&R16000_800, 4), (&R16000_900, 8), (&R16000_1000, 16)] {
            let (name, bytes) = crate::with_cpu!(part, true, false, C => (<C as CpuModel>::NAME, <C as MipsCache>::L2_SIZE));
            assert_eq!((name, bytes >> 20), ("R16000", mib), "{}", part.name());
        }
    }

    /// An R12000 with 8 MB gets the 8 MB type and the Octane's 2 MB part keeps
    /// the 2 MB one; both keep the R12000's name and PRId.
    #[test]
    fn an_r12000_with_8_mb_gets_its_own_cache_type() {
        for (part, mib) in [(&R12000_400_8M, 8), (&R12000_360, 2)] {
            let (name, bytes) = crate::with_cpu!(part, true, false, C => (<C as CpuModel>::NAME, <C as MipsCache>::L2_SIZE));
            assert_eq!((name, bytes >> 20), ("R12000", mib), "{}", part.name());
        }
        assert_eq!(R12000_400_8M.prid(), R12000_360.prid());
    }

    /// The first CPU of a group makes the pool and the others are built on it,
    /// each in a place of its own: the first keeps its bus and its world.
    #[cfg(feature = "jitv2")]
    #[test]
    fn a_pool_group_makes_one_pool_and_gives_each_cpu_a_place_in_it() {
        use super::*;
        struct NoBus;
        impl BusDevice for NoBus {}
        let body = || {
            let memory = MipsCpuConfig::indy().memory;
            let parking = Arc::new(crate::smp::Parking::new());
            let mut group = PoolGroup::default();
            let mut build = |bus: &Arc<dyn BusDevice>| group.build(CpuSpec::new(&R12000_360, bus.clone(), memory.clone(), parking.clone()));
            let buses: [Arc<dyn BusDevice>; 3] = std::array::from_fn(|_| Arc::new(NoBus) as _);
            let first = build(&buses[0]);
            let jit = first.jitv2();
            let world = jit.lock().compile_queue.world().unwrap();
            let rest = [build(&buses[1]), build(&buses[2])];
            assert_eq!(crate::jitv2::jitv2::POOLS_MADE.with(|n| n.get()), 1);
            assert!(rest.iter().all(|cpu| Arc::ptr_eq(&cpu.jitv2(), &jit)));
            let pool = jit.lock();
            for (cpu, bus) in buses.iter().enumerate() {
                assert!(Arc::ptr_eq(&pool.buses().uncached(cpu).unwrap(), bus), "CPU {cpu}");
            }
            assert!(Arc::ptr_eq(&pool.compile_queue.world().unwrap(), &world));
        };
        std::thread::Builder::new().stack_size(64 << 20).spawn(body).unwrap().join().unwrap();
    }
}
