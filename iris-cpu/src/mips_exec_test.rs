#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::collections::HashMap;
    use crate::mips_core::{STATUS_KX, STATUS_CU1, STATUS_FR};
    use crate::mips_exec::{MipsExecutor, MipsCpuConfig, DecodedInstr, EXEC_COMPLETE, EXEC_BREAKPOINT, EXEC_IS_EXCEPTION, EXEC_IS_TLB_REFILL, exec_exception, EXC_SYS, EXC_BP, EXC_TR, EXC_OV, EXC_RI, EXC_ADEL};
    use crate::mips_isa::*;
    use crate::mips_tlb::PassthroughTlb;
    use crate::mips_cache_v2::{PassthroughCache, PassthroughCacheM4, MipsCache, R4400Cache, CpuModel};
    use crate::traits::{BusRead8, BusRead16, BusRead32, BusRead64, BUS_OK, BusDevice};
    use std::sync::Arc;

    // Mock Memory Interface
    pub struct MockMemory {
        pub data: Mutex<HashMap<u64, u8>>,
        /// `write8`/`write16` calls as (width, address, value).
        pub narrow_writes: Mutex<Vec<(usize, u64, u64)>>,
        /// `write_narrow_from` calls as (width, address, source register).
        pub narrow_from_writes: Mutex<Vec<(usize, u64, u64)>>,
        /// A read of the 8-byte block holding this address answers BUS_BUSY
        /// once (a device asking the CPU to retry), then reads normally.
        pub busy_once: Mutex<Option<u64>>,
    }

    impl MockMemory {
        pub fn new() -> Self {
            Self {
                data: Mutex::new(HashMap::new()),
                narrow_writes: Mutex::new(Vec::new()),
                narrow_from_writes: Mutex::new(Vec::new()),
                busy_once: Mutex::new(None),
            }
        }

        fn take_busy(&self, addr: u64) -> bool {
            let mut busy = self.busy_once.lock().unwrap();
            if busy.is_some_and(|a| a & !7 == addr & !7) {
                *busy = None;
                return true;
            }
            false
        }

        pub fn set_byte(&self, addr: u64, val: u8) {
            self.data.lock().unwrap().insert(addr, val);
        }

        pub fn get_byte(&self, addr: u64) -> u8 {
            *self.data.lock().unwrap().get(&addr).unwrap_or(&0)
        }

        pub fn set_word(&self, addr: u64, val: u32) {
            let bytes = val.to_be_bytes();
            for i in 0..4 {
                self.data.lock().unwrap().insert(addr + i as u64, bytes[i]);
            }
        }
        
        pub fn get_word(&self, addr: u64) -> u32 {
            let mut bytes = [0u8; 4];
            for i in 0..4 {
                bytes[i] = *self.data.lock().unwrap().get(&(addr + i as u64)).unwrap_or(&0);
            }
            u32::from_be_bytes(bytes)
        }

        pub fn set_double(&self, addr: u64, val: u64) {
            let bytes = val.to_be_bytes();
            for i in 0..8 {
                self.data.lock().unwrap().insert(addr + i as u64, bytes[i]);
            }
        }

        pub fn get_double(&self, addr: u64) -> u64 {
            let mut bytes = [0u8; 8];
            for i in 0..8 {
                bytes[i] = *self.data.lock().unwrap().get(&(addr + i as u64)).unwrap_or(&0);
            }
            u64::from_be_bytes(bytes)
        }
    }

    impl BusDevice for MockMemory {
        fn read8(&self, addr: u64) -> BusRead8 {
            if self.take_busy(addr) {
                return BusRead8::busy();
            }
            BusRead8::ok(self.get_byte(addr as u64))
        }

        fn write8(&self, addr: u64, val: u8) -> u32 {
            self.narrow_writes.lock().unwrap().push((1, addr, val as u64));
            self.set_byte(addr as u64, val);
            BUS_OK
        }

        fn read16(&self, addr: u64) -> BusRead16 {
            if self.take_busy(addr) {
                return BusRead16::busy();
            }
            let aligned_addr = (addr & !1) as u64;
            let mut bytes = [0u8; 2];
            for i in 0..2 {
                bytes[i] = self.get_byte(aligned_addr + i as u64);
            }
            BusRead16::ok(u16::from_be_bytes(bytes))
        }

        fn write16(&self, addr: u64, val: u16) -> u32 {
            let aligned_addr = (addr & !1) as u64;
            self.narrow_writes.lock().unwrap().push((2, aligned_addr, val as u64));
            let bytes = val.to_be_bytes();
            for i in 0..2 {
                self.set_byte(aligned_addr + i as u64, bytes[i]);
            }
            BUS_OK
        }

        fn read32(&self, addr: u64) -> BusRead32 {
            if self.take_busy(addr) {
                return BusRead32::busy();
            }
            let aligned_addr = (addr & !3) as u64;
            BusRead32::ok(self.get_word(aligned_addr))
        }

        fn write32(&self, addr: u64, val: u32) -> u32 {
            let aligned_addr = (addr & !3) as u64;
            self.set_word(aligned_addr, val);
            BUS_OK
        }

        fn read64(&self, addr: u64) -> BusRead64 {
            if self.take_busy(addr) {
                return BusRead64::busy();
            }
            let aligned_addr = (addr & !7) as u64;
            BusRead64::ok(self.get_double(aligned_addr))
        }

        fn write64(&self, addr: u64, val: u64) -> u32 {
            let aligned_addr = (addr & !7) as u64;
            self.set_double(aligned_addr, val);
            BUS_OK
        }

        fn write_narrow_from(&self, addr: u64, size: usize, gpr: u64) -> u32 {
            self.narrow_from_writes.lock().unwrap().push((size, addr, gpr));
            // Same architectural bytes as the default.
            if size == 1 { self.write8(addr, gpr as u8) } else { self.write16(addr, gpr as u16) }
        }

        // This whole file predates jitv2 and no test here calls
        // `install_jit_hooks` — every `create_executor*` helper below
        // explicitly disables both the real dispatch gate
        // (`jitv2_dispatch_enabled = false`) and every `jitv2_lockstep`
        // class (`lockstep_enabled.{alu,branch,load_store,fpu} = false`),
        // so no jitv2 gate variant ever touches these executors,
        // unconditionally, regardless of which jitv2 feature happens to be
        // compiled in. Only `test_r4000cache_step_sequence` wants real jitv2
        // dispatch — it builds its own executor with a real gen-tracking
        // memory and calls `install_jit_hooks` explicitly instead of using
        // this helper's `MockMemory`/`create_executor_with_r4000cache`.
        // Without disabling both gates, a jitv2 gate variant that runs
        // unconditionally (jitv2_lockstep's lockstep_check, in particular —
        // see clanker/jitv2/codegen-gotchas.md) can compile and run a function
        // against an executor whose `core.handle_exception_fn` was never
        // installed, aborting the whole process the moment that function
        // raises an exception (`jit_hooks_not_installed_exception`,
        // `panic = "abort"`). This used to be enforced by returning a null
        // gen_ptr here (a page with no real gen tracking used to be flatly
        // "not compilable") — that inference no longer holds (a null
        // gen_ptr now just means "use the shared, never-bumped fallback
        // counter", not "never dispatchable" — see
        // `crate::jitv2::jitv2::NEVER_COMPILABLE_GEN`'s doc comment), so the
        // real enforcement moved to the executor-level switches below;
        // staying null here is still fine (and simplest — no per-page
        // counter storage needed in this basic MockMemory at all).
        #[cfg(feature = "jitv2")]
        fn gen_ptr(&self, _addr: u64) -> *const std::sync::atomic::AtomicU64 {
            std::ptr::null()
        }
        #[cfg(feature = "jitv2")]
        fn code_page(&self, addr: u64) -> Option<crate::traits::CodePage> {
            Some(crate::traits::CodeKey::flat_page(addr, std::ptr::null()))
        }
    }

    /// Disable every jitv2 dispatch path on a freshly-constructed executor —
    /// see `MockMemory::gen_ptr`'s doc comment for why this, not a null
    /// `gen_ptr`, is what actually keeps jitv2 out of this file's tests now.
    #[cfg(feature = "jitv2")]
    fn disable_jitv2<T: crate::mips_tlb::Tlb, C: CpuModel>(exec: &mut MipsExecutor<T, C>) {
        // jitv2_dispatch_enabled=false turns the whole JIT dispatch gate off,
        // which is what drives lockstep now — so this alone keeps jitv2 (and its
        // lockstep instrumentation) out of these interpreter-only tests.
        exec.jitv2_dispatch_enabled = false;
    }
    #[cfg(not(feature = "jitv2"))]
    fn disable_jitv2<T: crate::mips_tlb::Tlb, C: CpuModel>(_exec: &mut MipsExecutor<T, C>) {}

    // Helper to create executor with mock memory
    fn create_executor() -> (MipsExecutor<PassthroughTlb, PassthroughCache>, Arc<MockMemory>) {
        let mem = Arc::new(MockMemory::new());
        let mem_bus: Arc<dyn BusDevice> = mem.clone();
        let cfg = MipsCpuConfig::indy();
        let mut exec = MipsExecutor::new(mem_bus, PassthroughTlb::default(), &cfg);
        disable_jitv2(&mut exec);
        (exec, mem)
    }

    fn create_executor_m4() -> (MipsExecutor<PassthroughTlb, PassthroughCacheM4>, Arc<MockMemory>) {
        let mem = Arc::new(MockMemory::new());
        let mem_bus: Arc<dyn BusDevice> = mem.clone();
        let cfg = MipsCpuConfig::indy();
        let mut exec = MipsExecutor::new(mem_bus, PassthroughTlb::default(), &cfg);
        disable_jitv2(&mut exec);
        (exec, mem)
    }

    // Helper to create executor with specific TLB
    fn create_executor_with_tlb<T: crate::mips_tlb::Tlb>(tlb: T) -> (MipsExecutor<T, PassthroughCache>, Arc<MockMemory>) {
        let mem = Arc::new(MockMemory::new());
        let mem_bus: Arc<dyn BusDevice> = mem.clone();
        let cfg = MipsCpuConfig::indy();
        let mut exec = MipsExecutor::new(mem_bus, tlb, &cfg);
        disable_jitv2(&mut exec);
        (exec, mem)
    }

    // Helper to create executor with R4400Cache for VCE testing
    fn create_executor_with_r4000cache() -> (MipsExecutor<PassthroughTlb, R4400Cache>, Arc<MockMemory>) {
        let mem = Arc::new(MockMemory::new());
        let mem_bus: Arc<dyn BusDevice> = mem.clone();
        let cfg = MipsCpuConfig::indy();
        let mut exec = MipsExecutor::new(mem_bus, PassthroughTlb::default(), &cfg);
        disable_jitv2(&mut exec);
        (exec, mem)
    }

    /// A model's identity must be live the moment the executor exists — MipsCore::new
    /// runs reset_registers before the model is known, so the constructor has to set
    /// both the reset value and the live register. Caught a real bug: the guest read
    /// R4400 out of an R5000 machine because only the reset value had been updated.
    #[test]
    fn cpu_model_identity_is_live_at_construction() {
        fn build<C: crate::mips_cache_v2::CpuModel + From<Arc<dyn BusDevice>>>()
            -> MipsExecutor<PassthroughTlb, C> {
            let mem: Arc<dyn BusDevice> = Arc::new(MockMemory::new());
            MipsExecutor::new(mem, PassthroughTlb::default(), &MipsCpuConfig::indy())
        }
        let e4 = build::<R4400Cache>();
        assert_eq!(e4.core.cp0_prid, 0x0000_0440, "R4400 PRId at construction");
        assert_eq!(e4.core.fpu_fir,  0x0000_0500, "R4400 FIR at construction");
        assert!(!R4400Cache::MIPS4, "R4400 is MIPS III");

        let e5 = build::<crate::mips_cache_v2::R5000Cache>();
        assert_eq!(e5.core.cp0_prid, 0x0000_2321, "R5000 PRId at construction");
        assert_eq!(e5.core.fpu_fir,  0x0000_2300, "R5000 FIR at construction");
        assert!(crate::mips_cache_v2::R5000Cache::MIPS4, "R5000 is MIPS IV");

        // and they must survive a power_on, which re-derives from the reset values
        let e5b = build::<crate::mips_cache_v2::R5000Cache>();
        let mut core = e5b.core;
        core.reset(false);
        assert_eq!(core.cp0_prid, 0x0000_2321, "R5000 PRId after reset");
        assert_eq!(core.fpu_fir,  0x0000_2300, "R5000 FIR after reset");
    }

    /// IP28's play_hello_tune returns before touching HAL2 on pre-2.0 CPUs.
    /// Check both cache models and the live CP0 value after construction/reset.
    #[test]
    fn r10000_revision_allows_ip28_boot_tune() {
        fn check<C: crate::mips_cache_v2::CpuModel + From<Arc<dyn BusDevice>>>() {
            let mem: Arc<dyn BusDevice> = Arc::new(MockMemory::new());
            let mut exec = MipsExecutor::<PassthroughTlb, C>::new(
                mem, PassthroughTlb::default(), &MipsCpuConfig::indy());
            for reset in [false, true] {
                if reset { exec.core.reset(false); }
                // The PROM uses (r4k_getprid() & 0x00f0) < 0x0020.
                let prid = exec.core.read_cp0(15);
                assert_eq!(prid, 0x0925);
                assert!((prid & 0x00f0) >= 0x0020);
                assert_eq!(exec.core.fpu_fir, 0x0900);
            }
        }
        check::<crate::mips_cache_v2::R10000Cache>();
        check::<crate::mips_cache_shadow::R10000ShadowCache>();
    }

    // Instruction builders
    fn make_r(op: u32, rs: u32, rt: u32, rd: u32, sa: u32, funct: u32) -> u32 {
        (op << 26) | ((rs & 0x1F) << 21) | ((rt & 0x1F) << 16) | ((rd & 0x1F) << 11) | ((sa & 0x1F) << 6) | (funct & 0x3F)
    }

    fn make_i(op: u32, rs: u32, rt: u32, imm: u16) -> u32 {
        (op << 26) | ((rs & 0x1F) << 21) | ((rt & 0x1F) << 16) | (imm as u32)
    }

    fn make_j(op: u32, target: u32) -> u32 {
        (op << 26) | (target & 0x3FFFFFF)
    }

    #[test]
    fn test_add_addu() {
        let (mut exec, _) = create_executor();

        // ADD r3, r1, r2
        // r1 = 10, r2 = 20 -> r3 = 30
        exec.core.write_gpr(1, 10);
        exec.core.write_gpr(2, 20);
        let instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_ADD);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 30);

        // ADDU r3, r1, r2 (wrapping)
        // r1 = 0xFFFFFFFF, r2 = 1 -> r3 = 0 (32-bit wrap)
        exec.core.write_gpr(1, 0xFFFFFFFF);
        exec.core.write_gpr(2, 1);
        let instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_ADDU);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0); // 32-bit wrapping add, result sign extended (0 -> 0)
    }

    /// IRIX 6.5.22's IP32 `mte_set_tlb` (n32, 32-bit kernel, Status 0)
    /// builds a CRIME linear-TLB pair `(1<<31|page) << 32 | (1<<31|page+1)`
    /// with these exact words; the O2 recorded 0xffffffff80042041 instead.
    #[test]
    fn irix_crime_tlb_pair_builds_in_32bit_kernel_mode() {
        let (mut exec, _) = create_executor();
        exec.core.cp0_status = 0;
        exec.core.write_gpr(16, 0x42040);
        exec.core.write_gpr(4, 0x42041);
        for w in [0x3c09_8000u32, 0x0130_7025, 0x000e_703c, 0x0124_6025, 0x000c_603c, 0x000c_603e, 0x018e_6025] {
            assert_eq!(exec.exec(w), EXEC_COMPLETE, "{w:08x}");
        }
        assert_eq!(exec.core.read_gpr(14), 0x8004_2040_0000_0000);
        assert_eq!(exec.core.read_gpr(12), 0x8004_2040_8004_2041);
    }

    #[test]
    fn test_add_overflow() {
        let (mut exec, _) = create_executor();

        // ADD r3, r1, r2
        // r1 = 0x7FFFFFFF (MAX_I32), r2 = 1 -> Overflow
        exec.core.write_gpr(1, 0x7FFFFFFF);
        exec.core.write_gpr(2, 1);
        let instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_ADD);
        { let _s = exec.exec(instr); assert!(_s & EXEC_IS_EXCEPTION != 0, "Expected overflow exception"); assert_eq!((_s >> 2) & 0x1F, EXC_OV); }
    }

    #[test]
    fn test_sub_subu() {
        let (mut exec, _) = create_executor();

        // SUB r3, r1, r2
        // r1 = 30, r2 = 20 -> r3 = 10
        exec.core.write_gpr(1, 30);
        exec.core.write_gpr(2, 20);
        let instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_SUB);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 10);

        // SUBU r3, r1, r2
        // r1 = 10, r2 = 20 -> r3 = -10 (0xFFFFFFF6)
        exec.core.write_gpr(1, 10);
        exec.core.write_gpr(2, 20);
        let instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_SUBU);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        // Result is 32-bit wrapping sub: 10 - 20 = -10. Sign extended to 64-bit: -10 (0xFFFFFFFFFFFFFFF6)
        assert_eq!(exec.core.read_gpr(3) as i64, -10);
    }

    #[test]
    fn test_addi_addiu() {
        let (mut exec, _) = create_executor();

        // ADDI r2, r1, -5
        // r1 = 10 -> r2 = 5
        exec.core.write_gpr(1, 10);
        let instr = make_i(OP_ADDI, 1, 2, (-5i16) as u16);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 5);

        // ADDIU r2, r1, 0xFFFF (-1 signed)
        // r1 = 10 -> r2 = 9
        exec.core.write_gpr(1, 10);
        let instr = make_i(OP_ADDIU, 1, 2, 0xFFFF);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 9);
        
        // ADDIU sign extension check
        // r1 = 0, imm = -1 -> r2 = -1 (0xFFFFFFFFFFFFFFFF)
        exec.core.write_gpr(1, 0);
        let instr = make_i(OP_ADDIU, 1, 2, 0xFFFF);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0xFFFFFFFFFFFFFFFF);
    }

    #[test]
    fn test_logical() {
        let (mut exec, _) = create_executor();

        // AND r3, r1, r2
        exec.core.write_gpr(1, 0xF0F0F0F0);
        exec.core.write_gpr(2, 0x0F0F0F0F);
        let instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_AND);
        exec.exec(instr);
        assert_eq!(exec.core.read_gpr(3), 0);

        // OR r3, r1, r2
        let instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_OR);
        exec.exec(instr);
        assert_eq!(exec.core.read_gpr(3), 0xFFFFFFFF);

        // ANDI r2, r1, 0xFFFF
        exec.core.write_gpr(1, 0x12345678);
        let instr = make_i(OP_ANDI, 1, 2, 0xFFFF);
        exec.exec(instr);
        assert_eq!(exec.core.read_gpr(2), 0x5678);

        // LUI r1, 0x1234
        let instr = make_i(OP_LUI, 0, 1, 0x1234);
        exec.exec(instr);
        assert_eq!(exec.core.read_gpr(1), 0x12340000);
    }

    #[test]
    fn test_shifts() {
        let (mut exec, _) = create_executor();

        // SLL r2, r1, 4
        exec.core.write_gpr(1, 0x1);
        let instr = make_r(OP_SPECIAL, 0, 1, 2, 4, FUNCT_SLL);
        exec.exec(instr);
        assert_eq!(exec.core.read_gpr(2), 0x10);

        // SRA r2, r1, 4 (Arithmetic shift right, sign extend)
        exec.core.write_gpr(1, 0xFFFFFFF0); // -16 in 32-bit
        let instr = make_r(OP_SPECIAL, 0, 1, 2, 4, FUNCT_SRA);
        exec.exec(instr);
        // 0xFFFFFFF0 >> 4 = 0xFFFFFFFF (-1)
        assert_eq!(exec.core.read_gpr(2) as i32, -1);
    }

    #[test]
    fn test_branches() {
        let (mut exec, _) = create_executor();

        // BEQ r1, r2, offset
        // r1 == r2, taken
        exec.core.write_gpr(1, 10);
        exec.core.write_gpr(2, 10);
        exec.core.pc = 0x1000;
        let offset = 4; // Target = PC + 4 + 4*4 = 0x1000 + 4 + 16 = 0x1014
        let instr = make_i(OP_BEQ, 1, 2, offset as u16);
        
        { let _s = exec.exec(instr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x1014); }

        // Reset executor for independent test
        let (mut exec, _) = create_executor();
        exec.core.write_gpr(1, 10);
        exec.core.write_gpr(2, 10);
        exec.core.pc = 0x1000;

        // BNE r1, r2, offset
        // r1 == r2, not taken — the delay slot still always executes per
        // spec (see test_branch_not_taken_delay_slot_sets_cause_bd for why
        // this matters beyond just where PC ends up): in_delay_slot must be
        // set with delay_slot_target = pc+8, exactly like the taken case
        // above but with the fixed not-taken target instead of a computed one.
        let instr = make_i(OP_BNE, 1, 2, offset as u16);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert!(exec.core.in_delay_slot, "not-taken branch must still arm the delay slot (spec: BD always executes)");
        assert_eq!(exec.core.delay_slot_target, 0x1008, "not-taken target is pc+8, not a computed branch target");
        assert_eq!(exec.core.pc, 0x1004); // PC advanced by 4 to the delay slot itself, same as the taken case
    }

    /// MIPS spec: the instruction after a branch always executes, taken or
    /// not — and if that delay-slot instruction itself faults, the exception
    /// must report Cause.BD=1 and EPC pointing at the *branch*, not the
    /// delay-slot instruction (so the OS handler can back up and re-execute
    /// the branch+slot pair together, per the ISA's exception-delivery rules
    /// for branch delay slots). Before this was fixed, a not-taken branch's
    /// delay slot ran with `in_delay_slot == false` (indistinguishable from
    /// an ordinary sequential instruction), so a fault there got Cause.BD=0
    /// and EPC pointing straight at the delay-slot instruction — wrong per
    /// spec even though the common case (no fault in the slot) executed with
    /// the correct final PC either way.
    #[test]
    fn test_branch_not_taken_delay_slot_sets_cause_bd() {
        let (mut exec, mem) = create_executor();
        // kseg0: PassthroughTlb masks to a physical addr (virt & 0x1FFFFFFF)
        // before MockMemory ever sees it, so the mock's writes below must
        // target that physical address, not pc_base directly (MockMemory's
        // flat map has no translation of its own — see
        // test_addr_calc_load_store_fusion_fault's identical pc_base/`0`
        // split for the same reason).
        let pc_base: u64 = 0xFFFFFFFF80001000;
        let phys_base: u64 = pc_base & 0x1FFFFFFF;

        // BEQ r1, r2 (unequal -> not taken), delay slot LW v0, 1(t0) (misaligned -> faults)
        exec.core.write_gpr(1, 1);
        exec.core.write_gpr(2, 2);
        exec.core.write_gpr(8, 0x3000); // t0, base for the misaligned load
        exec.core.pc = pc_base;
        let beq = make_i(OP_BEQ, 1, 2, 4);
        let lw = make_i(OP_LW as u32, 8, 2, 1); // odd offset misaligns any word base
        mem.set_word(phys_base, beq);
        mem.set_word(phys_base + 4, lw);

        let s1 = exec.step_int();
        assert_eq!(s1, EXEC_COMPLETE, "not-taken BEQ itself must not fault");
        assert!(exec.core.in_delay_slot, "not-taken branch must still arm the delay slot");
        assert_eq!(exec.core.pc, pc_base + 4, "pc must sit at the delay-slot instruction");

        let s2 = exec.step_int();
        assert!(s2 & EXEC_IS_EXCEPTION != 0, "misaligned load in the delay slot must fault");
        assert_eq!((s2 >> 2) & 0x1F, EXC_ADEL);
        assert_ne!(exec.core.cp0_cause & crate::mips_core::CAUSE_BD, 0,
            "Cause.BD must be set: the fault happened in a delay slot, taken or not");
        assert_eq!(exec.core.cp0_epc, pc_base,
            "EPC must point at the branch itself (pc_base), not the delay-slot instruction (pc_base+4)");
    }

    #[test]
    fn test_jumps() {
        let (mut exec, _) = create_executor();

        exec.core.pc = 0x1000;
        // J target
        let target = 0x100;
        let instr = make_j(OP_J, target);
        // Target address = (PC+4) & 0xF0000000 | (target << 2)
        // 0x1004 & ... | 0x400 = 0x400
        { let _s = exec.exec(instr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x400); }

        // Reset executor for independent test
        let (mut exec, _) = create_executor();
        exec.core.pc = 0x1000;

        // JAL target
        let instr = make_j(OP_JAL, target);
        { let _s = exec.exec(instr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x400); assert_eq!(exec.core.read_gpr(31), 0x1008); }
    }

    #[test]
    fn test_load_store() {
        let (mut exec, mem) = create_executor();
        
        // Initialize memory
        // 0x1000: 0x11223344
        mem.set_word(0x1000, 0x11223344);
        // 0x1004: 0x8899AABB (Negative signed values)
        mem.set_word(0x1004, 0x8899AABB);

        exec.core.write_gpr(2, 0x1000); // Base address

        // LB r1, 0(r2) -> 0x11
        let instr = make_i(OP_LB, 2, 1, 0);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0x11);

        // LB r1, 1(r2) -> 0x22
        let instr = make_i(OP_LB, 2, 1, 1);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0x22);

        // LB r1, 4(r2) -> 0x88 (signed -120 -> 0xFFFFFFFFFFFFFF88)
        let instr = make_i(OP_LB, 2, 1, 4);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1) as i64, -120);

        // LBU r1, 4(r2) -> 0x88 (unsigned 136 -> 0x0000000000000088)
        let instr = make_i(OP_LBU, 2, 1, 4);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0x88);

        // LH r1, 0(r2) -> 0x1122
        let instr = make_i(OP_LH, 2, 1, 0);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0x1122);

        // LH r1, 4(r2) -> 0x8899 (signed -> sign extended)
        let instr = make_i(OP_LH, 2, 1, 4);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        // 0x8899 = -30567. Sign extended: 0xFFFFFFFFFFFF8899
        assert_eq!(exec.core.read_gpr(1) as i64, -30567);

        // LHU r1, 4(r2) -> 0x8899 (unsigned)
        let instr = make_i(OP_LHU, 2, 1, 4);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0x8899);

        // LW r1, 0(r2) -> 0x11223344
        let instr = make_i(OP_LW, 2, 1, 0);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0x11223344);

        // SW r1, 4(r2)
        exec.core.write_gpr(1, 0xDEADBEEF);
        let instr = make_i(OP_SW, 2, 1, 4);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        
        // Check memory
        assert_eq!(mem.get_word(0x1004), 0xDEADBEEF);

        // SB r1, 8(r2) -> Store 0xEF (LSB of 0xDEADBEEF) to 0x1008
        let instr = make_i(OP_SB, 2, 1, 8);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(mem.get_byte(0x1008), 0xEF);

        // SH r1, 10(r2) -> Store 0xBEEF to 0x100A
        let instr = make_i(OP_SH, 2, 1, 10);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(mem.get_byte(0x100A), 0xBE);
        assert_eq!(mem.get_byte(0x100B), 0xEF);
    }

    /// Fuel PROM memory diagnostics need the whole source register on the ECC
    /// view, so every CPU hands an uncached SB or SH to
    /// `BusDevice::write_narrow_from` with it. The default of that call stores
    /// the architectural byte or halfword, which is all an ordinary device
    /// sees, and the addressed lanes hold it either way.
    #[test]
    fn uncached_sb_sh_carry_the_whole_source_register() {
        fn check<C: CpuModel + From<Arc<dyn BusDevice>>>() {
            let mem = Arc::new(MockMemory::new());
            let bus: Arc<dyn BusDevice> = mem.clone();
            let cfg = MipsCpuConfig::for_model::<C>(Arc::new(crate::memory_map::ip22::memory_map(false)));
            let mut exec = MipsExecutor::<PassthroughTlb, C>::new(
                bus,
                PassthroughTlb::default(),
                &cfg,
            );
            disable_jitv2(&mut exec);

            let base = 0x2000u64;
            let source = 0xFEDC_BA98_7654_3210u64;
            let original = 0xAABB_CCDD_EEFF_0011u64;
            exec.core.write_gpr(2, base);
            exec.core.write_gpr(1, source);

            for (size, op, offsets) in [(1usize, OP_SB, vec![0u64, 1, 2, 3, 4, 5, 6, 7]),
                                        (2usize, OP_SH, vec![0u64, 2, 4, 6])] {
                for offset in offsets {
                    mem.set_double(base, original);
                    mem.narrow_writes.lock().unwrap().clear();
                    mem.narrow_from_writes.lock().unwrap().clear();
                    let instr = make_i(op, 2, 1, offset as u16);
                    assert_eq!(exec.exec(instr), EXEC_COMPLETE);

                    let addr = base + offset;
                    assert_eq!(
                        *mem.narrow_from_writes.lock().unwrap(),
                        vec![(size, addr, source)],
                        "SB/SH source register at byte offset {offset}",
                    );

                    let first = if size == 1 { source as u8 } else { (source as u16 >> 8) as u8 };
                    let last = if size == 1 { first } else { source as u8 };
                    assert_eq!(mem.get_byte(addr), first, "stored leading byte at offset {offset}");
                    if size == 2 {
                        assert_eq!(mem.get_byte(addr + 1), last, "stored trailing byte at offset {offset}");
                    }
                    let original_bytes = original.to_be_bytes();
                    for lane in 0..8u64 {
                        if lane < offset || lane >= offset + size as u64 {
                            assert_eq!(mem.get_byte(base + lane), original_bytes[lane as usize],
                                "inactive byte lane {lane} at subword offset {offset}");
                        }
                    }
                }
            }

            // A zero source register still takes the same path and clears
            // only the addressed lanes.
            exec.core.write_gpr(0, u64::MAX);
            mem.set_double(base, original);
            mem.narrow_from_writes.lock().unwrap().clear();
            exec.core.write_gpr(2, base + 7);
            assert_eq!(exec.exec(make_i(OP_SB, 2, 0, 0)), EXEC_COMPLETE);
            assert_eq!(mem.get_byte(base + 7), 0);
            assert_eq!(mem.narrow_from_writes.lock().unwrap().len(), 1);

            mem.set_double(base, original);
            exec.core.write_gpr(2, base + 6);
            assert_eq!(exec.exec(make_i(OP_SH, 2, 0, 0)), EXEC_COMPLETE);
            assert_eq!(mem.get_byte(base + 6), 0);
            assert_eq!(mem.get_byte(base + 7), 0);
            assert_eq!(mem.narrow_from_writes.lock().unwrap().len(), 2);

            mem.narrow_writes.lock().unwrap().clear();
            mem.narrow_from_writes.lock().unwrap().clear();
            assert_eq!(exec.debug_write(base + 1, source, 1, u64::MAX), EXEC_COMPLETE);
            assert_eq!(*mem.narrow_writes.lock().unwrap(), vec![(1, base + 1, source as u8 as u64)]);
            assert!(mem.narrow_from_writes.lock().unwrap().is_empty(), "debug writes keep the ordinary-width path");
        }

        check::<crate::mips_cache_shadow::R4400ShadowCache>();
        check::<crate::mips_cache_shadow::R5000ShadowCache>();
        check::<crate::mips_cache_shadow::R10000ShadowCache>();
        check::<crate::mips_cache_shadow::R12000ShadowCache>();
        check::<crate::mips_cache_shadow::R16000ShadowCache>();
        check::<crate::mips_cache_shadow::R16000Scache8ShadowCache>();
        check::<crate::mips_cache_shadow::R16000Scache16ShadowCache>();
    }

    /// JIT store callouts carry the same source register as the interpreter.
    #[test]
    #[cfg(feature = "jitv2")]
    fn jit_subword_hooks_carry_the_source_register() {
        fn check<C: CpuModel + From<Arc<dyn BusDevice>>>() {
            let mem = Arc::new(MockMemory::new());
            let bus: Arc<dyn BusDevice> = mem.clone();
            let cfg = MipsCpuConfig::for_model::<C>(Arc::new(crate::memory_map::ip22::memory_map(false)));
            let mut exec = MipsExecutor::<PassthroughTlb, C>::new(
                bus,
                PassthroughTlb::default(),
                &cfg,
            );
            disable_jitv2(&mut exec);
            exec.install_jit_hooks();

            let base = 0x2000u64;
            let source = 0xFEDC_BA98_7654_3210u64;
            let write8 = exec.core.write8_fn;
            let write16 = exec.core.write16_fn;
            let core = &mut exec.core as *mut crate::mips_core::MipsCore;
            // JIT callouts receive the core pointer biased by the shared
            // ABI constant; core_from_arg removes this before recovery.
            let ctx = core.cast::<u8>()
                .wrapping_add(crate::jitv2::codegen::CALLOUT_CORE_BIAS as usize)
                .cast();
            unsafe {
                write8(ctx, base, source);
                write16(ctx, base + 2, source);
            }
            assert_eq!(
                *mem.narrow_from_writes.lock().unwrap(),
                vec![(1, base, source), (2, base + 2, source)],
            );
        }

        check::<crate::mips_cache_shadow::R5000ShadowCache>();
        check::<crate::mips_cache_shadow::R10000ShadowCache>();
    }

    #[test]
    fn test_load_store_pc_advances() {
        // Regression test: every load/store dispatch-target handler must
        // advance PC by 4 on a normal (non-faulting) completion. Handlers
        // that route their status through a shared finish/complete helper
        // (e.g. store instructions returning write_data's raw status) can
        // silently skip the PC-advancing step if that helper only special-
        // cases the exception path and forgets the plain-EXEC_COMPLETE path
        // — that exact bug (finish_status not calling handle_exec_complete)
        // let every SB/SH/SW/SD/SWL/SWR/SDL/SDR/SWC1/SDC1 instruction execute
        // successfully while leaving PC frozen, an infinite loop on real
        // firmware. Covers stores, loads, and the unaligned-access family,
        // since each uses a different internal plumbing path.
        let (mut exec, _mem) = create_executor();
        exec.core.cp0_status |= STATUS_KX; // enable 64-bit ops (SD/LD/SDL/SDR)
        exec.core.write_gpr(2, 0x2000); // base register for all accesses below
        exec.core.write_gpr(1, 0x1122334455667788); // value register

        let ops: &[(&str, u32)] = &[
            ("SB", OP_SB), ("SH", OP_SH), ("SW", OP_SW), ("SD", OP_SD),
            ("SWL", OP_SWL), ("SWR", OP_SWR), ("SDL", OP_SDL), ("SDR", OP_SDR),
            ("LB", OP_LB), ("LBU", OP_LBU), ("LH", OP_LH), ("LHU", OP_LHU),
            ("LW", OP_LW), ("LWU", OP_LWU), ("LD", OP_LD),
            ("LWL", OP_LWL), ("LWR", OP_LWR), ("LDL", OP_LDL), ("LDR", OP_LDR),
        ];
        for (name, op) in ops {
            let pc_before = exec.core.pc;
            let instr = make_i(*op, 2, 1, 0);
            let status = exec.exec(instr);
            assert_eq!(status, EXEC_COMPLETE, "{name} should report EXEC_COMPLETE");
            assert_eq!(exec.core.pc, pc_before.wrapping_add(4), "{name} must advance PC by 4");
        }
    }

    #[test]
    fn test_load_store_64bit() {
        let (mut exec, mem) = create_executor();

        // Enable 64-bit Kernel Mode
        exec.core.cp0_status |= STATUS_KX;

        // SD r1, 0(r2)
        exec.core.write_gpr(1, 0x1122334455667788);
        exec.core.write_gpr(2, 0x2000);
        let instr = make_i(OP_SD, 2, 1, 0);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(mem.get_double(0x2000), 0x1122334455667788);

        // LD r3, 0(r2)
        let instr = make_i(OP_LD, 2, 3, 0);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0x1122334455667788);

        // LWU r4, 0(r2) -> 0x11223344 (upper 32 bits zeroed)
        // Note: MIPS is Big Endian. 0x2000 contains 0x11, 0x2001 contains 0x22...
        // LWU loads word at 0x2000: 0x11223344.
        let instr = make_i(OP_LWU, 2, 4, 0);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(4), 0x11223344);
    }

    #[test]
    fn test_load_store_32bit_allowed() {
        let (mut exec, mem) = create_executor();

        // Default is 32-bit mode (KX=0)

        // LD r1, 0(r2) -> Should work
        mem.set_double(0x1000, 0x1122334455667788);
        exec.core.write_gpr(2, 0x1000);
        let instr = make_i(OP_LD, 2, 1, 0);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0x1122334455667788);

        // SD r1, 0(r2) -> Should work
        exec.core.write_gpr(1, 0xAABBCCDDEEFF0011);
        exec.core.write_gpr(2, 0x2000);
        let instr = make_i(OP_SD, 2, 1, 0);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(mem.get_double(0x2000), 0xAABBCCDDEEFF0011);

        // LWU r1, 0(r2) -> Should work
        mem.set_word(0x3000, 0x87654321);
        exec.core.write_gpr(2, 0x3000);
        let instr = make_i(OP_LWU, 2, 1, 0);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0x0000000087654321);
    }

    #[test]
    fn test_cache_attributes() {
        let (mut exec, mem) = create_executor();

        // Set PC to KSEG0 (cached kernel segment)
        // In 32-bit mode, addresses must be sign-extended to 64 bits
        exec.core.pc = 0x80000000u32 as i32 as i64 as u64; // Sign-extend from 32 bits
        mem.set_word(0x00000000, 0); // NOP at physical address 0

        exec.step_int();
        // KSEG0 is cacheable. NoOpCache returns 0.
        // If it went to memory (uncached), we would get NOP (0).
        // This test is hard to verify without inspecting internal routing or using a cache that returns different data.
        // But we can verify KSEG1 (uncached)

        // Set PC to KSEG1 (uncached kernel segment)
        exec.core.pc = 0xA0000000u32 as i32 as i64 as u64; // Sign-extend from 32 bits
        // Use COP2 instruction (0x12 << 26) which is Reserved
        mem.set_word(0x00000000, 0x48000000);

        // Fetch from KSEG1 should hit memory
        let status = exec.step_int();
        assert_eq!(status, exec_exception(EXC_RI)); // 0x12345678 is likely RI
    }

    #[test]
    fn test_xkphys_access_mode_switch() {
        let (mut exec, mem) = create_executor();

        // Physical address 0x10000000: NOP (0)
        mem.set_word(0x10000000, 0);

        // XKPHYS address: 0x90000000_10000000
        // - Top bits (63:62) = 10 (binary) = 2 -> XKPHYS
        // - Cache bits (61:59) = 010 (binary) = 2 -> Uncached
        // - Phys addr = 0x10000000
        let xkphys_addr = 0x90000000_10000000u64;
        exec.core.pc = xkphys_addr;

        // 1. Test in 32-bit mode (default, STATUS_KX=0)
        // Upper 32 bits of PC are ignored for translation; low 32 bits = 0x10000000.
        // NOP executes successfully, PC advances by 4 (full 64-bit PC increments).
        assert_eq!(exec.step_int(), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, xkphys_addr + 4);

        // 2. Switch to 64-bit kernel mode and restore PC.
        exec.core.pc = xkphys_addr;
        exec.core.cp0_status = STATUS_KX; // 64-bit kernel mode, no EXL/ERL/BEV

        // 3. Test in 64-bit mode: XKPHYS translates to phys 0x10000000, NOP executes.
        assert_eq!(exec.step_int(), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, xkphys_addr + 4);
    }

    /// MTC0 moves the whole register into a 64-bit CP0 register.
    ///
    /// IRIX's 64-bit standalone code returns from an exception with
    /// `mtc0 ra, EPC` / `mtc0 ra, ErrorEPC` / `eret`, so if MTC0 keeps only
    /// the low word the ERET goes to a truncated address. Sign-extending
    /// instead was invisible on a 32-bit guest, whose registers are
    /// sign-extended already, and fatal on a 64-bit one.
    #[test]
    fn mtc0_moves_the_whole_register_into_a_64bit_cp0_register() {
        let (mut exec, mem) = create_executor();
        let ra = 0xa800_0000_208b_9998u64;

        // MTC0 ra($31), EPC($14)  ->  0x409f7000
        mem.set_word(0x00000000, 0x409f_7000);
        exec.core.pc = 0xFFFFFFFF_80000000u64;
        exec.core.write_gpr(31, ra);
        exec.core.cp0_epc = 0xa800_0000_208b_9924;

        assert_eq!(exec.step_int(), EXEC_COMPLETE);
        assert_eq!(
            exec.core.cp0_epc, ra,
            "EPC must hold the whole register, not its low word"
        );
    }

    /// EntryHi is the register the whole argument turned on.
    ///
    /// Its bits 63:62 are the TLB Region. The rejected reading — preserve
    /// bits 63:32 of the *old* value, which is how MIPS64 Vol II words it —
    /// leaves a stale Region behind, so entries get filed under the wrong
    /// one and IRIX 6.5.22 dies in sash on a kseg3 address. Sign-extending
    /// loses the Region outright. Only moving the whole register keeps it.
    ///
    /// Without this, a later "fix" back toward the manual's wording would
    /// pass the other two tests and break real guests.
    #[test]
    fn mtc0_into_entryhi_keeps_the_tlb_region() {
        let (mut exec, mem) = create_executor();

        // MTC0 t0($8), EntryHi($10)  ->  0x40885000
        mem.set_word(0x00000000, 0x4088_5000);
        exec.core.pc = 0xFFFFFFFF_80000000u64;
        // Region 3 (xkseg), and a VPN2 the register's own mask keeps.
        exec.core.write_gpr(8, 0xC000_0000_1234_5000);

        assert_eq!(exec.step_int(), EXEC_COMPLETE);
        assert_eq!(
            exec.core.cp0_entryhi, 0xC000_0000_1234_4000,
            "EntryHi must keep the TLB Region the guest wrote; sign-extending \
             the low word drops it to region 0"
        );
    }

    /// ...and only the low word, sign-extended, into a 32-bit one.
    #[test]
    fn mtc0_truncates_into_a_32bit_cp0_register() {
        let (mut exec, mem) = create_executor();

        // MTC0 t0($8), Compare($11)  ->  0x40885800
        mem.set_word(0x00000000, 0x4088_5800);
        exec.core.pc = 0xFFFFFFFF_80000000u64;
        exec.core.write_gpr(8, 0x1234_5678_9abc_def0);

        assert_eq!(exec.step_int(), EXEC_COMPLETE);
        assert_eq!(
            exec.core.read_cp0_debug(11) as u32,
            0x9abc_def0,
            "a 32-bit CP0 register takes the low word"
        );
    }

    #[test]
    fn test_lui_ori_sequence() {
        let (mut exec, _) = create_executor();

        // Load 0x12345678 into r1
        // LUI r1, 0x1234
        // ORI r1, r1, 0x5678

        let instr1 = make_i(OP_LUI, 0, 1, 0x1234);
        assert_eq!(exec.exec(instr1), EXEC_COMPLETE);
        // LUI sign-extends the 32-bit result. 0x12340000 is positive, so high bits are 0.
        assert_eq!(exec.core.read_gpr(1), 0x12340000);

        let instr2 = make_i(OP_ORI, 1, 1, 0x5678);
        assert_eq!(exec.exec(instr2), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0x12345678);
    }

    #[test]
    fn test_tlb_instructions() {
        // MipsExecutor<MipsTlb> is ~512KB due to the inline vmap, and debug
        // builds don't elide the by-value moves through default()/new()/Self{},
        // so several copies can be live on the stack at once. 4MB proved
        // insufficient (overflowed in CI); use 16MB for headroom.
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_tlb_instructions_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_tlb_instructions_inner() {
        use crate::mips_tlb::MipsTlb;

        let (mut exec, _) = create_executor_with_tlb(MipsTlb::default());

        // Test TLBWI - Write Indexed TLB Entry
        // Setup CP0 registers for a TLB entry
        exec.core.cp0_index = 5;  // Write to index 5
        exec.core.cp0_pagemask = 0;  // 4KB pages
        exec.core.cp0_entryhi = (0x100 << 13) | 10;  // VPN2=0x100, ASID=10
        exec.core.cp0_entrylo0 = (0x50 << 6) | (3 << 3) | (1 << 2) | (1 << 1);  // PFN=0x50, Cacheable, Dirty, Valid
        exec.core.cp0_entrylo1 = (0x51 << 6) | (2 << 3) | (0 << 2) | (1 << 1);  // PFN=0x51, Uncached, Not Dirty, Valid

        // Execute TLBWI instruction
        // COP0 with RS=TLB (0x10) and FUNCT=TLBWI (0x02)
        let tlbwi_instr = (OP_COP0 << 26) | (0x10 << 21) | 0x02;
        assert_eq!(exec.exec(tlbwi_instr), EXEC_COMPLETE);

        // Test TLBR - Read Indexed TLB Entry
        // Clear the CP0 registers first
        exec.core.cp0_entryhi = 0;
        exec.core.cp0_entrylo0 = 0;
        exec.core.cp0_entrylo1 = 0;
        exec.core.cp0_pagemask = 0;

        // Execute TLBR instruction to read back entry at index 5
        // COP0 with RS=TLB (0x10) and FUNCT=TLBR (0x01)
        let tlbr_instr = (OP_COP0 << 26) | (0x10 << 21) | 0x01;
        assert_eq!(exec.exec(tlbr_instr), EXEC_COMPLETE);

        // Verify the values were read back correctly
        assert_eq!(exec.core.cp0_pagemask, 0);
        assert_eq!(exec.core.cp0_entryhi, (0x100 << 13) | 10);
        assert_eq!(exec.core.cp0_entrylo0, (0x50 << 6) | (3 << 3) | (1 << 2) | (1 << 1));
        assert_eq!(exec.core.cp0_entrylo1, (0x51 << 6) | (2 << 3) | (0 << 2) | (1 << 1));

        // Test TLBP - Probe TLB for Matching Entry
        // Set EntryHi to search for the entry we just wrote
        exec.core.cp0_entryhi = (0x100 << 13) | 10;  // VPN2=0x100, ASID=10
        exec.core.cp0_index = 0xFFFFFFFF;  // Clear index

        // Execute TLBP instruction
        // COP0 with RS=TLB (0x10) and FUNCT=TLBP (0x08)
        let tlbp_instr = (OP_COP0 << 26) | (0x10 << 21) | 0x08;
        assert_eq!(exec.exec(tlbp_instr), EXEC_COMPLETE);

        // Verify index was set to 5 (the matching entry)
        assert_eq!(exec.core.cp0_index, 5);

        // Test TLBP with no match
        exec.core.cp0_entryhi = (0x200 << 13) | 10;  // Different VPN2, same ASID
        exec.core.cp0_index = 0;

        assert_eq!(exec.exec(tlbp_instr), EXEC_COMPLETE);

        // Verify P bit is set (bit 31)
        assert_eq!(exec.core.cp0_index & 0x80000000, 0x80000000);
    }

    // ---- ASID-mutation nanotlb coherency (docs/nutlb-design.md §1a) ----
    //
    // The nanotlb tags a translation by VA only, so its entries are valid only
    // for the ASID that was live when they were filled. Most ASID switches are
    // contained by a privilege transition (exception / ERET / Status write),
    // all of which already flush. These two tests cover the sites where an
    // ASID changes with *no* transition around it: `MTC0 EntryHi` and `TLBR`.
    //
    // Both map the same VA to a different PFN under two ASIDs and check the
    // second read sees the second page. Without the flush they return the
    // first page's data.

    /// Set up two TLB entries covering VA 0x1000 — ASID 10 → PFN 0x50,
    /// ASID 11 → PFN 0x60 — and seed distinct data in each physical page.
    /// Leaves the executor with ASID 10 live and 0x1000 already resident in
    /// the nanotlb read slot.
    fn setup_asid_aliased_page(
        exec: &mut MipsExecutor<crate::mips_tlb::MipsTlb, PassthroughCache>,
        mem: &Arc<MockMemory>,
    ) {
        // Reset leaves Status.ERL=1, under which KUSEG is unmapped/uncached
        // identity and the TLB is bypassed entirely (translate_32bit_impl,
        // segment 0..=3). Clear it so VA 0x1000 actually goes through the TLB.
        exec.core.cp0_status &= !crate::mips_core::STATUS_ERL;
        exec.update_translate_fn();

        let tlbwi_instr = (OP_COP0 << 26) | (0x10 << 21) | 0x02;

        // VA 0x1000 is the odd page of VPN2=0 (VA bit 12 selects EntryLo1).
        // EntryLo0 stays invalid; only the odd half is mapped.
        for (index, asid, pfn) in [(5u32, 10u64, 0x50u64), (6, 11, 0x60)] {
            exec.core.cp0_index = index;
            exec.core.cp0_pagemask = 0;
            exec.core.cp0_entryhi = asid; // VPN2=0
            exec.core.cp0_entrylo0 = 0;
            // PFN, Cacheable(3), Dirty, Valid — global bit clear so ASID matters.
            exec.core.cp0_entrylo1 = (pfn << 6) | (3 << 3) | (1 << 2) | (1 << 1);
            assert_eq!(exec.exec(tlbwi_instr), EXEC_COMPLETE);
        }

        // Distinct payload in each physical page.
        mem.set_word(0x50000, 0xAAAA_AAAA);
        mem.set_word(0x60000, 0xBBBB_BBBB);

        // Run under ASID 10 and prime the nanotlb read slot for VA 0x1000.
        // The TLBWIs above already flushed the nanotlb, so this read both
        // verifies the mapping and (re)fills the read slot for VA 0x1000.
        exec.core.cp0_entryhi = 10;
        assert_eq!(exec.read_data::<4>(0x1000).unwrap(), 0xAAAA_AAAA,
                   "setup: ASID 10 should see PFN 0x50");
    }

    /// A machine's physical alias (the O2's no-ECC view of memory at
    /// 0x8000_0000) reaches memory at its target through both a TLB mapping
    /// and XKPHYS; without one the address goes to the bus unchanged.
    #[test]
    fn a_physical_alias_reaches_its_target() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(a_physical_alias_reaches_its_target_inner)
            .unwrap().join().unwrap();
    }
    fn a_physical_alias_reaches_its_target_inner() {
        use crate::mips_tlb::MipsTlb;
        let read = |alias: Option<(u64, u64, u64)>| {
            let (mut exec, mem) = create_executor_with_tlb(MipsTlb::default());
            exec.phys_alias = alias;
            exec.core.cp0_status &= !crate::mips_core::STATUS_ERL;
            exec.update_translate_fn();
            // VA 0x1000, the odd page of VPN2 0, uncached at PFN 0x80001.
            exec.core.cp0_index = 3;
            exec.core.cp0_pagemask = 0;
            exec.core.cp0_entryhi = 0;
            exec.core.cp0_entrylo0 = 0;
            exec.core.cp0_entrylo1 = (0x80001 << 6) | (2 << 3) | (1 << 2) | (1 << 1) | 1;
            let tlbwi = (OP_COP0 << 26) | (0x10 << 21) | 0x02;
            assert_eq!(exec.exec(tlbwi), EXEC_COMPLETE);
            mem.set_word(0x4000_1000, 0x1234_5678);
            mem.set_word(0x8000_1000, 0xdead_beef);
            let mapped = exec.read_data::<4>(0x1000).unwrap();
            exec.core.cp0_status |= crate::mips_core::STATUS_KX;
            exec.update_translate_fn();
            let xkphys = exec.read_data::<4>(0x9000_0000_8000_1000).unwrap();
            (mapped, xkphys)
        };
        assert_eq!(read(Some((0x8000_0000, 0x4000_0000, 0x4000_0000))), (0x1234_5678, 0x1234_5678), "the alias reaches memory");
        assert_eq!(read(None), (0xdead_beef, 0xdead_beef), "no alias: the address as it is");
    }

    #[test]
    fn test_mtc0_entryhi_asid_change_invalidates_nanotlb() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_mtc0_entryhi_asid_change_invalidates_nanotlb_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_mtc0_entryhi_asid_change_invalidates_nanotlb_inner() {
        use crate::mips_tlb::MipsTlb;

        let (mut exec, mem) = create_executor_with_tlb(MipsTlb::default());
        setup_asid_aliased_page(&mut exec, &mem);

        // Switch to ASID 11 via MTC0 EntryHi — no privilege transition, so
        // this instruction's own side-effect handler is the only thing that
        // can flush the stale slot.
        exec.core.write_gpr(8, 11); // VPN2=0, ASID=11
        let mtc0_entryhi = (OP_COP0 << 26) | (0x04 << 21) | (8 << 16) | (10 << 11);
        assert_eq!(exec.exec(mtc0_entryhi), EXEC_COMPLETE);
        assert_eq!(exec.core.cp0_entryhi & 0xFF, 11, "ASID should now be 11");

        assert_eq!(exec.read_data::<4>(0x1000).unwrap(), 0xBBBB_BBBB,
                   "after MTC0 EntryHi changed ASID 10 -> 11, VA 0x1000 must \
                    translate through ASID 11's entry (PFN 0x60); reading \
                    0xAAAAAAAA means a stale nanotlb slot survived the switch");
    }

    /// A `MTC0 EntryHi` that keeps the ASID is not a barrier: only the ASID
    /// bits [7:0] feed a cached translation, so a refill write that changes
    /// VPN2/region must leave the nutlb working set intact.
    #[cfg(feature = "tlbstats")]
    #[test]
    fn test_mtc0_entryhi_with_same_asid_keeps_the_nutlb() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_mtc0_entryhi_with_same_asid_keeps_the_nutlb_inner(); })
            .unwrap().join().unwrap();
    }
    #[cfg(feature = "tlbstats")]
    fn test_mtc0_entryhi_with_same_asid_keeps_the_nutlb_inner() {
        use crate::mips_tlb::MipsTlb;

        let (mut exec, mem) = create_executor_with_tlb(MipsTlb::default());
        setup_asid_aliased_page(&mut exec, &mem);

        // A different VPN2 with the same ASID 10: a real register write, no
        // ASID change, therefore no flush.
        exec.core.write_gpr(8, (2 << 13) | 10);
        let mtc0_entryhi = (OP_COP0 << 26) | (0x04 << 21) | (8 << 16) | (10 << 11);
        assert_eq!(exec.exec(mtc0_entryhi), EXEC_COMPLETE);
        assert_eq!(exec.core.cp0_entryhi & 0xFF, 10);

        let at = crate::mips_tlb::AccessType::Read as usize;
        let before = exec.tlb.stats.by_type[at].nutlb_hit;
        assert_eq!(exec.read_data::<4>(0x1000).unwrap(), 0xAAAA_AAAA);
        assert_eq!(exec.tlb.stats.by_type[at].nutlb_hit - before, 1,
                   "same-ASID MTC0 EntryHi must not evict the cached translation");
    }

    /// The nutlb must actually serve repeat accesses, not silently fall
    /// through to `translate_fn` every time. A structure that is never hit is
    /// indistinguishable from one that is absent — except in benchmark noise
    /// — so assert the hit directly via tlbstats counters.
    #[cfg(feature = "tlbstats")]
    #[test]
    fn test_nutlb_actually_serves_repeat_reads() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_nutlb_actually_serves_repeat_reads_inner(); })
            .unwrap().join().unwrap();
    }
    #[cfg(feature = "tlbstats")]
    fn test_nutlb_actually_serves_repeat_reads_inner() {
        use crate::mips_tlb::MipsTlb;

        let (mut exec, mem) = create_executor_with_tlb(MipsTlb::default());
        setup_asid_aliased_page(&mut exec, &mem);

        let at = crate::mips_tlb::AccessType::Read as usize;
        let before = exec.tlb.stats.by_type[at].nutlb_hit;

        // Same page, repeatedly: the first was already primed by setup, so
        // every one of these must be a hit.
        for _ in 0..16 {
            assert_eq!(exec.read_data::<4>(0x1000).unwrap(), 0xAAAA_AAAA);
        }

        let hits = exec.tlb.stats.by_type[at].nutlb_hit - before;
        assert_eq!(hits, 16, "all 16 repeat reads of the same page should hit \
                              the nutlb; got {hits}");
    }

    /// Two pages 1 MiB apart collide in the same direct-mapped set
    /// (NUTLB_BITS=8 → index is VA\[19:12\]). Alternating between them must
    /// still be *correct*, just slower — this is the conflict-miss case the
    /// `nutlb_conflict` counter exists to measure.
    #[cfg(feature = "tlbstats")]
    #[test]
    fn test_nutlb_conflict_set_stays_correct() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_nutlb_conflict_set_stays_correct_inner(); })
            .unwrap().join().unwrap();
    }
    #[cfg(feature = "tlbstats")]
    fn test_nutlb_conflict_set_stays_correct_inner() {
        use crate::mips_tlb::MipsTlb;
        use crate::mips_core::{NUTLB_BITS, nutlb_index};

        let (mut exec, mem) = create_executor_with_tlb(MipsTlb::default());
        exec.core.cp0_status &= !crate::mips_core::STATUS_ERL;
        exec.update_translate_fn();

        // Stride that maps to the same set: 1 << (12 + NUTLB_BITS).
        let stride: u64 = 1 << (12 + NUTLB_BITS);
        let (va_a, va_b) = (0x1000u64, 0x1000u64 + stride);
        assert_eq!(nutlb_index(va_a), nutlb_index(va_b), "test needs a real collision");

        let tlbwi = (OP_COP0 << 26) | (0x10 << 21) | 0x02;
        // Both global (G=1 in both EntryLo halves) so ASID is irrelevant here.
        for (index, va, pfn) in [(5u32, va_a, 0x50u64), (6, va_b, 0x60)] {
            exec.core.cp0_index = index;
            exec.core.cp0_pagemask = 0;
            exec.core.cp0_entryhi = va & !0x1FFF; // VPN2
            exec.core.cp0_entrylo0 = 1; // G, invalid
            exec.core.cp0_entrylo1 = (pfn << 6) | (3 << 3) | (1 << 2) | (1 << 1) | 1;
            assert_eq!(exec.exec(tlbwi), EXEC_COMPLETE);
        }
        mem.set_word(0x50000, 0x1111_1111);
        mem.set_word(0x60000, 0x2222_2222);

        // Alternate: every access evicts the other. Correctness must hold.
        for _ in 0..8 {
            assert_eq!(exec.read_data::<4>(va_a).unwrap(), 0x1111_1111);
            assert_eq!(exec.read_data::<4>(va_b).unwrap(), 0x2222_2222);
        }

        let at = crate::mips_tlb::AccessType::Read as usize;
        assert!(exec.tlb.stats.by_type[at].nutlb_conflict > 0,
                "alternating two pages in one set should register conflict misses");
    }

    /// A kernel-filled nutlb entry must never be reachable from user mode.
    ///
    /// nutlb tags carry no permission bits, so the *only* thing standing
    /// between user mode and a kernel translation is the flush that
    /// `resync_privilege_state` issues via `nanotlb_invalidate()`. Verified to
    /// fail — returning the kernel page's data instead of the expected
    /// address error — with that flush removed, so this pins real behaviour
    /// rather than being a tautology.
    ///
    /// Historical note: the superseded self-describing-tag design *failed*
    /// this test, because its permission AND shared a set-in-every-tag guard
    /// bit with the mode mask and so never rejected anything. See
    /// clanker/cpu/nutlb-erl-guard-defeats-permission-test.md.
    #[test]
    fn test_nutlb_kernel_entry_unreachable_from_user() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_nutlb_kernel_entry_unreachable_from_user_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_nutlb_kernel_entry_unreachable_from_user_inner() {
        use crate::mips_tlb::MipsTlb;
        use crate::mips_core::{STATUS_ERL, STATUS_EXL, STATUS_KSU_MASK,
                               STATUS_KSU_SHIFT, KSU_USER};

        let (mut exec, mem) = create_executor_with_tlb(MipsTlb::default());
        // Without this, `MTC0 Status` updates the register but never fires
        // `resync_privilege_state`, so `translate_fn` keeps its kernel
        // specialization and the privilege check below is not the one the
        // running emulator performs. The test helper does not install it.
        exec.install_status_cb();
        exec.core.cp0_status &= !STATUS_ERL;
        exec.update_translate_fn();

        // KSEG0 is kernel-only and unmapped, so this needs no TLB entry —
        // and being unmapped it is cached by the nutlb like any other
        // finished translation (see test_nutlb_caches_segment_translations).
        let kva: u64 = 0xFFFF_FFFF_8000_4000;
        mem.set_word(0x4000, 0xDEAD_BEEF);

        // Kernel mode: fill the entry.
        assert_eq!(exec.read_data::<4>(kva).unwrap(), 0xDEAD_BEEF,
                   "setup: kernel must be able to read KSEG0");

        // Drop to user mode through a real `MTC0 Status`, which is the
        // transition both builds hang their correctness on — and going
        // through the instruction rather than poking the field means the
        // side-effect handler (`resync_privilege_state`) is genuinely
        // exercised, which is the thing under test.
        let user_status = (exec.core.cp0_status & !STATUS_KSU_MASK & !STATUS_EXL & !STATUS_ERL)
            | ((KSU_USER as u32) << STATUS_KSU_SHIFT);
        exec.core.write_gpr(8, user_status as u64);
        let mtc0_status = (OP_COP0 << 26) | (0x04 << 21) | (8 << 16) | (12 << 11);
        assert_eq!(exec.exec(mtc0_status), EXEC_COMPLETE);
        assert!(matches!(exec.core.get_privilege_mode(),
                         crate::mips_core::PrivilegeMode::User),
                "setup: should be in user mode after MTC0 Status");
        // `translate_fn` is specialized on privilege at Status-write time, so
        // if the callback did not fire the emulator is still running the
        // kernel translator and the check under test is not the real one.
        // Assert on the translator's behaviour rather than its identity
        // (the specializations are private): a *fresh* kernel-only VA that
        // was never cached must now be refused.
        let probe = (exec.translate_fn)(&mut exec, 0xFFFF_FFFF_8000_9000,
                                        crate::mips_tlb::AccessType::Read);
        assert!(probe.is_exception(),
                "setup: after MTC0 Status the user-mode translator must refuse \
                 an uncached KSEG0 VA; it did not, so resync_privilege_state \
                 never fired and this test would pass vacuously");

        // User touching KSEG0 is an address error, never a hit. `read_data`
        // reports the exception as Err; what must not happen is Ok(0xDEADBEEF).
        let r = exec.read_data::<4>(kva);
        assert!(r.is_err(),
                "user mode read of KSEG0 {kva:#x} must raise an address error, \
                 got {r:?} — a kernel-filled nutlb entry leaked into user mode");
    }

    /// An `MTC0 Status` that changes no translation bit keeps the nutlb; one
    /// that changes a translation bit still flushes it.
    ///
    /// IRIX writes Status mostly to raise and lower the interrupt mask, and
    /// those writes leave privilege (EXL/ERL/KSU) and addressing mode
    /// (KX/SX/UX) alone, so the cached translations stay right and are kept
    /// (`TRANSLATION_STATUS_MASK`). A write that stores the same value keeps
    /// them too. A write that moves any bit of the mask must flush: the
    /// nutlb's tags carry no mode, so a stale entry would otherwise answer
    /// for the new mode (see `test_nutlb_kernel_entry_unreachable_from_user`
    /// for the privilege case).
    #[test]
    fn test_mtc0_status_flushes_nutlb_only_on_translation_bits() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_mtc0_status_flushes_nutlb_only_on_translation_bits_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_mtc0_status_flushes_nutlb_only_on_translation_bits_inner() {
        use crate::mips_tlb::MipsTlb;
        use crate::mips_core::{STATUS_ERL, STATUS_FR, STATUS_IE, STATUS_IM_SHIFT, STATUS_KX};

        let (mut exec, mem) = create_executor_with_tlb(MipsTlb::default());
        exec.install_status_cb();
        exec.core.cp0_status &= !STATUS_ERL;
        exec.update_translate_fn();

        let kva: u64 = 0xFFFF_FFFF_8000_4000;
        mem.set_word(0x4000, 0xDEAD_BEEF);
        let nutlb_live = |e: &MipsExecutor<MipsTlb, PassthroughCache>| e.core.nutlb_valid.iter().flatten().any(|w| *w != 0);
        let mtc0_status = |e: &mut MipsExecutor<MipsTlb, PassthroughCache>, v: u32| {
            e.core.write_gpr(8, v as u64);
            let op = (OP_COP0 << 26) | (0x04 << 21) | (8 << 16) | (12 << 11);
            assert_eq!(e.exec(op), EXEC_COMPLETE);
        };
        let fill = |e: &mut MipsExecutor<MipsTlb, PassthroughCache>| {
            assert_eq!(e.read_data::<4>(kva).unwrap(), 0xDEAD_BEEF);
            assert!(nutlb_live(e), "setup: a kernel read must fill the nutlb");
        };

        fill(&mut exec);
        // Interrupt enable and mask, and FR: no translation bit moves.
        let base = exec.core.cp0_status;
        mtc0_status(&mut exec, base ^ STATUS_IE ^ (0xFF << STATUS_IM_SHIFT) ^ STATUS_FR);
        assert!(nutlb_live(&exec), "an interrupt-mask/FR write must keep the nutlb");
        // The same value again: nothing changes at all.
        let cur = exec.core.cp0_status;
        mtc0_status(&mut exec, cur);
        assert!(nutlb_live(&exec), "a write of the current value must keep the nutlb");
        assert_eq!(exec.read_data::<4>(kva).unwrap(), 0xDEAD_BEEF, "the kept entry still translates");

        // KX (kernel 64-bit addressing) is a translation bit: flush, while
        // staying in kernel mode so the entry would otherwise still be used.
        let kx_flipped = exec.core.cp0_status ^ STATUS_KX;
        mtc0_status(&mut exec, kx_flipped);
        assert!(!nutlb_live(&exec), "a KX change must flush the nutlb");
        assert_eq!(exec.read_data::<4>(kva).unwrap(), 0xDEAD_BEEF, "and refill on the next access");
    }

    /// Segment (unmapped-window) translations must be cached just like TLB
    /// ones — the nutlb stores a finished VA->PA mapping, so where it came
    /// from is irrelevant. kseg0 and kseg1 differ only in cache attribute,
    /// which is per-entry, so both must round-trip with the right C-field.
    #[cfg(feature = "tlbstats")]
    #[test]
    fn test_nutlb_caches_segment_translations() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_nutlb_caches_segment_translations_inner(); })
            .unwrap().join().unwrap();
    }
    #[cfg(feature = "tlbstats")]
    fn test_nutlb_caches_segment_translations_inner() {
        use crate::mips_tlb::MipsTlb;

        let (mut exec, mem) = create_executor_with_tlb(MipsTlb::default());
        exec.core.cp0_status &= !crate::mips_core::STATUS_ERL;
        exec.update_translate_fn();

        // kseg0 (cached) and kseg1 (uncached) both alias physical 0x2000.
        mem.set_word(0x2000, 0xCAFE_F00D);
        let kseg0 = 0xFFFF_FFFF_8000_2000u64;
        let kseg1 = 0xFFFF_FFFF_A000_2000u64;

        let at = crate::mips_tlb::AccessType::Read as usize;

        for va in [kseg0, kseg1] {
            // Prime, then confirm subsequent accesses are served from nutlb.
            assert_eq!(exec.read_data::<4>(va).unwrap(), 0xCAFE_F00D);
            let before = exec.tlb.stats.by_type[at].nutlb_hit;
            for _ in 0..4 {
                assert_eq!(exec.read_data::<4>(va).unwrap(), 0xCAFE_F00D);
            }
            let hits = exec.tlb.stats.by_type[at].nutlb_hit - before;
            assert_eq!(hits, 4,
                "unmapped-segment VA {va:#x} should be cached in the nutlb \
                 exactly like a TLB-mapped one; got {hits} hits");
        }

        // The two windows must keep their distinct cache attributes: kseg0
        // cacheable (C=3), kseg1 uncached (C=2). A shared/overwritten entry
        // would show up as the wrong attribute here.
        assert!(exec.debug_translate(kseg0).is_cached(), "kseg0 must be cacheable");
        assert!(!exec.debug_translate(kseg1).is_cached(), "kseg1 must be uncached");
    }

    #[test]
    fn test_tlbr_asid_change_invalidates_nanotlb() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_tlbr_asid_change_invalidates_nanotlb_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_tlbr_asid_change_invalidates_nanotlb_inner() {
        use crate::mips_tlb::MipsTlb;

        let (mut exec, mem) = create_executor_with_tlb(MipsTlb::default());
        setup_asid_aliased_page(&mut exec, &mem);

        // TLBR of index 6 overwrites EntryHi from the entry — pulling ASID 11
        // in — without touching the TLB and without any privilege transition.
        exec.core.cp0_index = 6;
        let tlbr_instr = (OP_COP0 << 26) | (0x10 << 21) | 0x01;
        assert_eq!(exec.exec(tlbr_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.cp0_entryhi & 0xFF, 11, "TLBR should load ASID 11");

        assert_eq!(exec.read_data::<4>(0x1000).unwrap(), 0xBBBB_BBBB,
                   "after TLBR loaded ASID 11 into EntryHi, VA 0x1000 must \
                    translate through ASID 11's entry (PFN 0x60); reading \
                    0xAAAAAAAA means a stale nanotlb slot survived the switch");
    }

    /// A second write that would match the first removes it and sets Status.TS on
    /// the R10000, for TLBWI and TLBWR; the R4400 keeps both. Fix: overlapping
    /// writes (jitv2 never compiles them, so the interpreter is the only path).
    #[test]
    fn overlapping_tlb_writes_follow_the_cpu_family() {
        use crate::mips_core::STATUS_TS;
        use crate::mips_tlb::Tlb;
        fn run<C: CpuModel + From<Arc<dyn BusDevice>>>(r10k: bool, funct: u32) {
            let mut exec = tlb_exec::<C>(Arc::new(MockMemory::new()));
            let lo0 = (0x50 << 6) | (3 << 3) | (1 << 2) | (1 << 1);
            tlb_op(&mut exec, &[(0, 5), (6, 7), (10, (0x100 << 13) | 10), (2, lo0)], FUNCT_TLBWI);
            tlb_op(&mut exec, &[(0, 6)], funct);
            assert_eq!(exec.core.cp0_status & STATUS_TS != 0, r10k, "funct {funct:#x}");
            assert_eq!(exec.tlb.read(5).entry_hi == 0, r10k, "funct {funct:#x}");
        }
        on_big_stack(|| {
            for funct in [FUNCT_TLBWI, FUNCT_TLBWR] {
                run::<crate::mips_cache_shadow::R10000ShadowCache>(true, funct);
                run::<R4400Cache>(false, funct);
                // The full R10000 model, the later family parts and the R5000.
                run::<crate::mips_cache_v2::R10000Cache>(true, funct);
                run::<crate::mips_cache_shadow::R12000ShadowCache>(true, funct);
                run::<crate::mips_cache_shadow::R16000ShadowCache>(true, funct);
                run::<crate::mips_cache_v2::R5000Cache>(false, funct);
            }
        });
    }

    /// With FR set, a single or word result zeroes the destination's upper
    /// word on the R10000 family (R10000 UM v2.0 p. 306) and leaves it alone
    /// on the R4400. IRIX's olperi compares every FPR after a random
    /// instruction run against this. Fix: single results clear the upper word.
    #[test]
    fn single_results_clear_the_upper_word_on_the_r10000_family() {
        use crate::mips_core::{STATUS_CU1, STATUS_FR};
        const OLD: u64 = 0xdead_beef_0000_0000;
        const GARBAGE: u64 = 0x2989_815b_0000_0000;
        fn run<C: CpuModel + From<Arc<dyn BusDevice>>>(clears: bool) {
            let mut exec = tlb_exec::<C>(Arc::new(MockMemory::new()));
            exec.set_cp0_status(exec.core.cp0_status | STATUS_CU1 | STATUS_FR);
            let cases = [
                ("add.s", make_cop1_compute(RS_S, 2, 1, 3, FUNCT_FADD), 0x4060_0000u32),
                ("mov.s", make_cop1_compute(RS_S, 0, 1, 3, FUNCT_FMOV), 0x3fc0_0000),
                ("cvt.s.d", make_cop1_compute(RS_D, 0, 4, 3, FUNCT_FCVT_S), 0x4020_0000),
                ("cvt.w.s", make_cop1_compute(RS_S, 0, 2, 3, FUNCT_FCVT_W), 2),
                ("cvt.s.w", make_cop1_compute(RS_W, 0, 5, 3, FUNCT_FCVT_S), 0x40e0_0000),
            ];
            for (name, instr, low) in cases {
                exec.core.fpr[1] = GARBAGE | 0x3fc0_0000; // 1.5
                exec.core.fpr[2] = GARBAGE | 0x4000_0000; // 2.0
                exec.core.fpr[4] = 2.5f64.to_bits();
                exec.core.fpr[5] = GARBAGE | 7;
                exec.core.fpr[3] = OLD | 0x5a5a_5a5a;
                assert_eq!(exec.exec(instr), EXEC_COMPLETE, "{name}");
                assert_eq!(exec.core.fpr[3] as u32, low, "{name} result");
                if clears {
                    assert_eq!(exec.core.fpr[3] >> 32, 0, "{name} upper word");
                } else if name != "mov.s" {
                    assert_eq!(exec.core.fpr[3] & !0xffff_ffff, OLD, "{name} upper word");
                }
            }
        }
        on_big_stack(|| {
            run::<crate::mips_cache_shadow::R10000ShadowCache>(true);
            run::<R4400Cache>(false);
        });
    }

    /// 2^31 is a single but not a word, so CVT.W.S of it is unrepresentable
    /// (Unimplemented Operation on every modelled part). It was taken for in
    /// range because `i32::MAX as f32` rounds up to it. -2^31 still converts
    /// exactly.
    #[test]
    fn cvt_w_s_of_2_to_the_31_is_unrepresentable() {
        const FCSR_CE: u32 = 0x0002_0000;
        on_big_stack(|| {
            let mut exec = tlb_exec::<R4400Cache>(Arc::new(MockMemory::new()));
            exec.set_cp0_status(exec.core.cp0_status | STATUS_CU1 | STATUS_FR);
            let cvt = make_cop1_compute(RS_S, 0, 1, 2, FUNCT_FCVT_W);
            for (input, want, traps) in [(2147483648.0f32, 0x5a5a_5a5a, true), (-2147483648.0f32, i32::MIN, false)] {
                exec.core.fpu_fcsr = 0;
                exec.core.fpr[1] = input.to_bits() as u64;
                exec.core.fpr[2] = 0x5a5a_5a5a;
                let s = exec.exec(cvt);
                assert_eq!(s & EXEC_IS_EXCEPTION != 0, traps, "{input}");
                assert_eq!(exec.core.fpr[2] as u32, want as u32, "{input} result");
                assert_eq!(exec.core.fpu_fcsr & FCSR_CE != 0, traps, "{input} Cause.E");
            }
        });
    }

    /// A conversion whose result a word cannot hold takes Unimplemented
    /// Operation, leaving fd alone, on every modelled part: measured on an
    /// Indy R4400 (cpu-tests oracle), VR5000 UM 9.4.6, NEC U10278EJ4V0UM
    /// Appendix B.4, p. 350.
    #[test]
    fn unrepresentable_conversions_are_unimplemented() {
        const FCSR_CE: u32 = 0x0002_0000;
        const FCSR_CV: u32 = 0x0001_0000;
        const OLD: u64 = 0x5a5a_5a5a;
        fn run<C: CpuModel + From<Arc<dyn BusDevice>>>() {
            let mut exec = tlb_exec::<C>(Arc::new(MockMemory::new()));
            exec.set_cp0_status(exec.core.cp0_status | STATUS_CU1 | STATUS_FR);
            let cvt = make_cop1_compute(RS_S, 0, 1, 2, FUNCT_FCVT_W);
            let trunc_d = make_cop1_compute(RS_D, 0, 1, 2, FUNCT_FTRUNC_W);
            for (instr, input) in [
                (cvt, 2147483648.0f32.to_bits() as u64),
                (cvt, f32::INFINITY.to_bits() as u64),
                (cvt, (-1.0e20f32).to_bits() as u64),
                (cvt, 0x7FBF_FFFF), // MIPS quiet NaN
                (cvt, 0x7FC0_0000), // MIPS signalling NaN
                (trunc_d, (-2147483649.0f64).to_bits()),
                (trunc_d, f64::NEG_INFINITY.to_bits()),
            ] {
                exec.core.fpu_fcsr = 0;
                exec.core.fpr[1] = input;
                exec.core.fpr[2] = OLD;
                let s = exec.exec(instr);
                assert!(s & EXEC_IS_EXCEPTION != 0, "{input:#x} traps");
                assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE, "{input:#x} FPE");
                assert_eq!(exec.core.fpu_fcsr & (FCSR_CE | FCSR_CV), FCSR_CE, "{input:#x} Cause.E alone");
                assert_eq!(exec.core.fpr[2], OLD, "{input:#x} fd untouched");
            }
            // A representable value still converts.
            exec.core.fpu_fcsr = 0;
            exec.core.fpr[1] = 7.0f32.to_bits() as u64;
            assert_eq!(exec.exec(cvt), EXEC_COMPLETE);
            assert_eq!(exec.core.fpr[2] as u32, 7);
        }
        on_big_stack(|| {
            run::<crate::mips_cache_shadow::R10000ShadowCache>();
            run::<crate::mips_cache_shadow::R12000ShadowCache>();
            run::<crate::mips_cache_v2::R5000Cache>();
            run::<R4400Cache>();
        });
    }

    /// One FP conversion on model `C`, FR=1, with FCSR written through CTC1's
    /// own path (so the host rounding mode follows RM) and a sentinel in fd
    /// ($f2). The source is $f1. Returns the status, fd and FCSR, and puts
    /// the host back in round-to-nearest.
    fn conv_case<C: CpuModel + From<Arc<dyn BusDevice>>>(fmt: u32, funct: u32, src: u64, fcsr: u32) -> (crate::mips_exec::ExecStatus, u64, u32) {
        struct RestoreRounding;
        impl Drop for RestoreRounding {
            fn drop(&mut self) { crate::platform::set_fpu_mode(0); }
        }
        let _restore = RestoreRounding;
        let mut exec = tlb_exec::<C>(Arc::new(MockMemory::new()));
        exec.set_cp0_status(exec.core.cp0_status | STATUS_CU1 | STATUS_FR);
        exec.core.write_fpu_control(31, fcsr);
        exec.core.fpr[1] = src;
        exec.core.fpr[2] = CONV_OLD;
        let s = exec.exec(make_cop1_compute(fmt, 0, 1, 2, funct));
        (s, exec.core.fpr[2], exec.core.fpu_fcsr)
    }
    const CONV_OLD: u64 = 0x5a5a_5a5a_5a5a_5a5a;
    const FCSR_C_E: u32 = 0x0002_0000;
    const FCSR_C_V: u32 = 0x0001_0000;
    const FCSR_C_O: u32 = 0x0000_4000;
    const FCSR_C_U: u32 = 0x0000_2000;
    const FCSR_C_I: u32 = 0x0000_1000;
    const FCSR_C_ALL: u32 = 0x0003_f000;

    fn assert_unimplemented(r: (crate::mips_exec::ExecStatus, u64, u32), what: &str) {
        let (s, fd, fcsr) = r;
        assert!(s & EXEC_IS_EXCEPTION != 0, "{what}: traps");
        assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE, "{what}: FPE");
        assert_eq!(fcsr & FCSR_C_ALL, FCSR_C_E, "{what}: Cause.E alone");
        assert_eq!(fcsr & 0x7c, 0, "{what}: no Flag");
        assert_eq!(fd, CONV_OLD, "{what}: fd untouched");
    }

    /// CVT.S.L and CVT.D.L on the R4400 and R5000 hand a long outside
    /// [-2^52, 2^52) to software (VR5000 UM 9.4.6; an Indy R4400 and R5000
    /// both convert 2^40+1 and trap 2^53+1 and 2^62). The R10000 family
    /// converts every long. That fixes `fpu/vec_cvt_from_l` on both parts.
    #[test]
    fn cvt_from_long_is_unimplemented_past_52_bits_on_the_r4000_class() {
        fn run<C: CpuModel + From<Arc<dyn BusDevice>>>(limited: bool) {
            let cases: [(i64, bool); 8] = [
                ((1 << 52) - 1, false), (-(1 << 52), false), ((1 << 40) + 1, false), (0, false),
                (1 << 52, true), (-(1 << 52) - 1, true), ((1 << 53) + 1, true), (i64::MIN, true),
            ];
            for (v, out) in cases {
                for funct in [FUNCT_FCVT_S, FUNCT_FCVT_D] {
                    let r = conv_case::<C>(RS_L, funct, v as u64, 0);
                    let what = format!("{} cvt.{}.l {v}", C::NAME, if funct == FUNCT_FCVT_S { 's' } else { 'd' });
                    if out && limited {
                        assert_unimplemented(r, &what);
                    } else {
                        assert_eq!(r.0, EXEC_COMPLETE, "{what}");
                        let got = if funct == FUNCT_FCVT_S { f32::from_bits(r.1 as u32) as f64 } else { f64::from_bits(r.1) };
                        let want = if funct == FUNCT_FCVT_S { v as f32 as f64 } else { v as f64 };
                        assert_eq!(got, want, "{what}");
                    }
                }
            }
        }
        on_big_stack(|| {
            run::<R4400Cache>(true);
            run::<crate::mips_cache_v2::R5000Cache>(true);
            run::<crate::mips_cache_shadow::R10000ShadowCache>(false);
            run::<crate::mips_cache_shadow::R12000ShadowCache>(false);
        });
    }

    /// A long that rounds up to 2^63 is inexact. Comparing a saturating cast
    /// of the result back to i64 called i64::MAX exact, because 2^63
    /// saturates to i64::MAX.
    #[test]
    fn cvt_from_long_to_2_to_the_63_is_inexact() {
        on_big_stack(|| {
            for funct in [FUNCT_FCVT_S, FUNCT_FCVT_D] {
                for v in [i64::MAX, i64::MAX - 511] {
                    let (s, fd, fcsr) = conv_case::<crate::mips_cache_shadow::R10000ShadowCache>(RS_L, funct, v as u64, 0);
                    assert_eq!(s, EXEC_COMPLETE);
                    let got = if funct == FUNCT_FCVT_S { f32::from_bits(fd as u32) as f64 } else { f64::from_bits(fd) };
                    assert_eq!(got, 9223372036854775808.0, "{v} rounds to 2^63");
                    assert_eq!(fcsr & FCSR_C_ALL, FCSR_C_I, "{v} Cause.I");
                    assert_eq!(fcsr & 0x7c, 0x04, "{v} Flag.I");
                }
            }
        });
    }

    /// An enabled Inexact on an integer-to-float conversion traps with Cause.I
    /// and leaves fd and the Flags alone, as every trapped FP exception does.
    #[test]
    fn cvt_from_int_inexact_trap_leaves_fd() {
        const ENABLE_I: u32 = 0x80;
        on_big_stack(|| {
            for (fmt, v) in [(RS_W, 0x0100_0001u64), (RS_L, (1u64 << 40) + 1)] {
                let (s, fd, fcsr) = conv_case::<R4400Cache>(fmt, FUNCT_FCVT_S, v, ENABLE_I);
                assert!(s & EXEC_IS_EXCEPTION != 0, "{v:#x} traps");
                assert_eq!(fcsr & FCSR_C_ALL, FCSR_C_I, "{v:#x} Cause.I");
                assert_eq!(fcsr & 0x7c, 0, "{v:#x} no Flag");
                assert_eq!(fd, CONV_OLD, "{v:#x} fd untouched");
            }
        });
    }

    /// A long conversion on the R4400 and R5000 hands a result outside
    /// [-2^53, 2^53) to software (VR5000 UM 9.4.6, inferred for the R4400);
    /// the R12000 converts the full range.
    #[test]
    fn cvt_to_long_is_unimplemented_past_53_bits_on_the_r4000_class() {
        fn run<C: CpuModel + From<Arc<dyn BusDevice>>>(limited: bool) {
            let p53 = (1i64 << 53) as f64;
            for (instr_fmt, funct, src, want, out) in [
                (RS_D, FUNCT_FCVT_L, (p53 - 1.0).to_bits(), (1i64 << 53) - 1, false),
                (RS_D, FUNCT_FCVT_L, (-p53).to_bits(), -(1i64 << 53), false),
                (RS_D, FUNCT_FCVT_L, p53.to_bits(), 1i64 << 53, true),
                (RS_D, FUNCT_FROUND_L, (-p53 - 2.0).to_bits(), -(1i64 << 53) - 2, true),
                (RS_S, FUNCT_FCVT_L, ((1u64 << 60) as f32).to_bits() as u64, 1i64 << 60, true),
            ] {
                let r = conv_case::<C>(instr_fmt, funct, src, 0);
                let what = format!("{} {funct:#x} {want}", C::NAME);
                if out && limited {
                    assert_unimplemented(r, &what);
                } else {
                    assert_eq!(r.0, EXEC_COMPLETE, "{what}");
                    assert_eq!(r.1 as i64, want, "{what}");
                }
            }
        }
        on_big_stack(|| {
            run::<R4400Cache>(true);
            run::<crate::mips_cache_v2::R5000Cache>(true);
            run::<crate::mips_cache_shadow::R12000ShadowCache>(false);
        });
    }

    /// A denormal or quiet-NaN source to a conversion is Unimplemented
    /// Operation on every part ("only trapped if the instruction is a convert
    /// or computational operation", R4000 UM 7.x; R10000 UM p. 309 for the
    /// denormal). The conversions used to round a denormal to 0 or ±1 with
    /// Inexact and narrow or widen it on the host.
    #[test]
    fn conversions_of_denormal_and_quiet_nan_sources_are_unimplemented() {
        fn run<C: CpuModel + From<Arc<dyn BusDevice>>>() {
            let ds: u64 = 0x0000_0000_0000_0001; // smallest double denormal
            let ss: u64 = 0x8000_0001; // negative single denormal
            let qd: u64 = 0x7FF7_FFFF_FFFF_FFFF; // MIPS quiet NaN
            let qs: u64 = 0x7FBF_FFFF;
            for (fmt, funct, src, name) in [
                (RS_S, FUNCT_FTRUNC_W, ss, "trunc.w.s denormal"),
                (RS_S, FUNCT_FCEIL_W, ss, "ceil.w.s denormal"),
                (RS_D, FUNCT_FCVT_W, ds, "cvt.w.d denormal"),
                (RS_D, FUNCT_FROUND_L, ds, "round.l.d denormal"),
                (RS_S, FUNCT_FCVT_D, ss, "cvt.d.s denormal"),
                (RS_S, FUNCT_FCVT_D, qs, "cvt.d.s quiet NaN"),
                (RS_D, FUNCT_FCVT_S, ds, "cvt.s.d denormal"),
                (RS_D, FUNCT_FCVT_S, qd, "cvt.s.d quiet NaN"),
            ] {
                // FS set as well: it flushes results, not operands.
                assert_unimplemented(conv_case::<C>(fmt, funct, src, 0x0100_0000), &format!("{} {name}", C::NAME));
            }
        }
        on_big_stack(|| {
            run::<R4400Cache>();
            run::<crate::mips_cache_v2::R5000Cache>();
            run::<crate::mips_cache_shadow::R10000ShadowCache>();
        });
    }

    /// A signalling NaN to CVT.D.S is Invalid: the MIPS default NaN untrapped,
    /// a trap with fd untouched when Enable.V is set. Widening it on the host
    /// set the fraction MSB, which hands on another signalling NaN.
    #[test]
    fn cvt_d_s_of_a_signalling_nan_is_invalid() {
        on_big_stack(|| {
            let (s, fd, fcsr) = conv_case::<R4400Cache>(RS_S, FUNCT_FCVT_D, 0x7FC0_0001, 0);
            assert_eq!(s, EXEC_COMPLETE);
            assert_eq!(fd, 0x7FF7_FFFF_FFFF_FFFF, "default NaN");
            assert_eq!(fcsr & FCSR_C_ALL, FCSR_C_V);
            assert_eq!(fcsr & 0x7c, 0x40);
            let (s, fd, fcsr) = conv_case::<R4400Cache>(RS_S, FUNCT_FCVT_D, 0x7FC0_0001, 0x800);
            assert!(s & EXEC_IS_EXCEPTION != 0);
            assert_eq!(fd, CONV_OLD);
            assert_eq!(fcsr & FCSR_C_ALL, FCSR_C_V);
            // Infinities and zeros still widen exactly.
            for (src, want) in [(0x7F80_0000u64, f64::INFINITY), (0x8000_0000, -0.0)] {
                let (s, fd, fcsr) = conv_case::<R4400Cache>(RS_S, FUNCT_FCVT_D, src, 0);
                assert_eq!(s, EXEC_COMPLETE);
                assert_eq!(fd, want.to_bits());
                assert_eq!(fcsr & FCSR_C_ALL, 0);
            }
        });
    }

    /// CVT.S.D overflow raises Inexact with Overflow (R4000 UM Table 7-1;
    /// `fpu/cvt_s_d_rounds`), in every rounding mode, including the modes
    /// that deliver ±MAX. Between MAX and 2^128 the rounded value with an
    /// unbounded exponent can still be MAX, which is Inexact alone.
    #[test]
    fn cvt_s_d_overflow_raises_inexact_too() {
        const MAX: u64 = 0x7F7F_FFFF;
        const INF: u64 = 0x7F80_0000;
        let big = f64::from_bits(0x4C70_0000_0000_0000); // 2^200
        let just_over_max = f32::MAX as f64 * (1.0 + 2f64.powi(-30)); // < MAX + half an ulp
        on_big_stack(move || {
            for (src, rm, want, cause) in [
                (big, 0u32, INF, FCSR_C_O | FCSR_C_I),
                (big, 1, MAX, FCSR_C_O | FCSR_C_I),
                (big, 2, INF, FCSR_C_O | FCSR_C_I),
                (big, 3, MAX, FCSR_C_O | FCSR_C_I),
                (-big, 2, MAX | 0x8000_0000, FCSR_C_O | FCSR_C_I),
                (just_over_max, 0, MAX, FCSR_C_I),
                (just_over_max, 1, MAX, FCSR_C_I),
                (just_over_max, 2, INF, FCSR_C_O | FCSR_C_I),
            ] {
                let (s, fd, fcsr) = conv_case::<R4400Cache>(RS_D, FUNCT_FCVT_S, src.to_bits(), rm);
                assert_eq!(s, EXEC_COMPLETE, "{src} rm={rm}");
                assert_eq!(fd as u32 as u64, want, "{src} rm={rm}");
                assert_eq!(fcsr & FCSR_C_ALL, cause, "{src} rm={rm} Cause");
                assert_eq!(fcsr & 0x7c, cause >> 10, "{src} rm={rm} Flag");
            }
            // Enable.I alone traps an overflow, since it raises Inexact too.
            let (s, fd, fcsr) = conv_case::<R4400Cache>(RS_D, FUNCT_FCVT_S, big.to_bits(), 0x80);
            assert!(s & EXEC_IS_EXCEPTION != 0);
            assert_eq!(fd, CONV_OLD);
            assert_eq!(fcsr & FCSR_C_ALL, FCSR_C_O | FCSR_C_I);
        });
    }

    /// A CVT.S.D result too small for a normal single underflows. With FS
    /// clear, or Underflow or Inexact enabled, that is Unimplemented
    /// Operation; with FS set it flushes to a zero of the source's sign with
    /// Underflow and Inexact, as arithmetic does (`fpu_update_fcsr_full`).
    #[test]
    fn cvt_s_d_underflow_follows_the_fs_rules() {
        const FS: u32 = 0x0100_0000;
        on_big_stack(|| {
            for src in [1.0e-40f64, -1.0e-40, 1.0e-300] {
                assert_unimplemented(conv_case::<R4400Cache>(RS_D, FUNCT_FCVT_S, src.to_bits(), 0), &format!("{src} FS=0"));
                assert_unimplemented(conv_case::<R4400Cache>(RS_D, FUNCT_FCVT_S, src.to_bits(), FS | 0x100), &format!("{src} Enable.U"));
                let (s, fd, fcsr) = conv_case::<R4400Cache>(RS_D, FUNCT_FCVT_S, src.to_bits(), FS);
                assert_eq!(s, EXEC_COMPLETE, "{src}");
                assert_eq!(fd as u32, if src < 0.0 { 0x8000_0000 } else { 0 }, "{src} flushed");
                assert_eq!(fcsr & FCSR_C_ALL, FCSR_C_U | FCSR_C_I, "{src} Cause");
                assert_eq!(fcsr & 0x7c, 0x0c, "{src} Flag");
            }
            // The smallest normal single narrows exactly.
            let (s, fd, fcsr) = conv_case::<R4400Cache>(RS_D, FUNCT_FCVT_S, (f32::MIN_POSITIVE as f64).to_bits(), 0);
            assert_eq!(s, EXEC_COMPLETE);
            assert_eq!(fd as u32, f32::MIN_POSITIVE.to_bits());
            assert_eq!(fcsr & FCSR_C_ALL, 0);
        });
    }

    /// ROUND rounds to nearest, ties to even, whatever FCSR.RM says, and
    /// CVT.W follows RM.
    #[test]
    fn round_ignores_rm_and_cvt_follows_it() {
        on_big_stack(|| {
            for rm in 0..4u32 {
                for (x, want) in [(2.5f64, 2i32), (3.5, 4), (-2.5, -2), (-3.5, -4), (0.5, 0), (-0.5, 0), (1.5, 2), (2.4999, 2)] {
                    let (s, fd, _) = conv_case::<R4400Cache>(RS_D, FUNCT_FROUND_W, x.to_bits(), rm);
                    assert_eq!(s, EXEC_COMPLETE);
                    assert_eq!(fd as u32 as i32, want, "round.w.d {x} rm={rm}");
                }
                let (_, fd, fcsr) = conv_case::<R4400Cache>(RS_D, FUNCT_FCVT_W, (-2.5f64).to_bits(), rm);
                assert_eq!(fd as u32 as i32, [-2, -2, -2, -3][rm as usize], "cvt.w.d -2.5 rm={rm}");
                assert_eq!(fcsr & FCSR_C_ALL, FCSR_C_I, "cvt.w.d -2.5 rm={rm} Inexact");
            }
        });
    }

    /// The R10000 converts to a long "only up to 51 bits; otherwise an
    /// Unimplemented Operation exception is taken" (R10000 UM v2.0 p. 312):
    /// 2^52 traps there and converts on the R12000, whose manual has no such
    /// limit. Both ends of [-2^51, 2^51) convert.
    #[test]
    fn cvt_l_stops_at_51_bits_on_the_r10000() {
        const FCSR_CE: u32 = 0x0002_0000;
        const OLD: u64 = 0x5a5a_5a5a_5a5a_5a5a;
        fn run<C: CpuModel + From<Arc<dyn BusDevice>>>(limited: bool) {
            let mut exec = tlb_exec::<C>(Arc::new(MockMemory::new()));
            exec.set_cp0_status(exec.core.cp0_status | STATUS_CU1 | STATUS_FR);
            let cvt_l_d = make_cop1_compute(RS_D, 0, 1, 2, FUNCT_FCVT_L);
            let cvt_l_s = make_cop1_compute(RS_S, 0, 1, 2, FUNCT_FCVT_L);
            let p52 = (1i64 << 52) as f64;
            let cases = [
                (cvt_l_d, p52.to_bits(), 1i64 << 52, limited),
                (cvt_l_d, (-p52).to_bits(), -(1i64 << 52), limited),
                (cvt_l_s, (p52 as f32).to_bits() as u64, 1i64 << 52, limited),
                (cvt_l_d, (((1i64 << 51) - 1) as f64).to_bits(), (1i64 << 51) - 1, false),
                (cvt_l_d, (-((1i64 << 51) as f64)).to_bits(), -(1i64 << 51), false),
                (cvt_l_s, ((1i64 << 49) as f32).to_bits() as u64, 1i64 << 49, false),
            ];
            for (instr, input, want, traps) in cases {
                exec.core.fpu_fcsr = 0;
                exec.core.fpr[1] = input;
                exec.core.fpr[2] = OLD;
                let s = exec.exec(instr);
                if traps {
                    assert!(s & EXEC_IS_EXCEPTION != 0, "{want} traps");
                    assert_eq!(exec.core.fpu_fcsr & FCSR_CE, FCSR_CE, "{want} Cause.E");
                    assert_eq!(exec.core.fpr[2], OLD, "{want} fd untouched");
                } else {
                    assert_eq!(s, EXEC_COMPLETE, "{want}");
                    assert_eq!(exec.core.fpr[2] as i64, want, "{want} converts");
                }
            }
        }
        on_big_stack(|| {
            run::<crate::mips_cache_shadow::R10000ShadowCache>(true);
            run::<crate::mips_cache_shadow::R12000ShadowCache>(false);
        });
    }

    /// "undefined opcodes (bits 25:24 are 0 or 1) take Reserved Instruction
    /// exceptions and undefined formats (bits 25:24 are 2 or 3) take
    /// Unimplemented Operation exceptions" on the R10000 (R10000 UM v2.0
    /// p. 357). The R5000 keeps Reserved Instruction for both.
    #[test]
    fn undefined_cop1_formats_are_unimplemented_on_the_r10000_family() {
        const FCSR_CE: u32 = 0x0002_0000;
        fn run<C: CpuModel + From<Arc<dyn BusDevice>>>(r10k: bool) {
            let mut exec = tlb_exec::<C>(Arc::new(MockMemory::new()));
            exec.set_cp0_status(exec.core.cp0_status | STATUS_CU1 | STATUS_FR);
            for (name, instr, unimplemented) in [
                ("rs=7", (OP_COP1 << 26) | (7 << 21), false),
                ("fmt=18 add", make_cop1_compute(18, 2, 1, 3, FUNCT_FADD), r10k),
                ("fmt=31 add", make_cop1_compute(31, 2, 1, 3, FUNCT_FADD), r10k),
            ] {
                exec.core.fpu_fcsr = 0;
                let s = exec.exec(instr);
                assert!(s & EXEC_IS_EXCEPTION != 0, "{name} traps");
                let want = if unimplemented { crate::mips_exec::EXC_FPE } else { EXC_RI };
                assert_eq!((s >> 2) & 0x1F, want, "{name} exception");
                assert_eq!(exec.core.fpu_fcsr & FCSR_CE != 0, unimplemented, "{name} Cause.E");
            }
        }
        on_big_stack(|| {
            run::<crate::mips_cache_shadow::R10000ShadowCache>(true);
            run::<crate::mips_cache_shadow::R12000ShadowCache>(true);
            run::<crate::mips_cache_v2::R5000Cache>(false);
        });
    }

    /// MOVZ.S, MOVN.S, MOVT.S and MOVF.S write fd on the R10000 family even
    /// when the condition is false: the old low word stays and, with FR set,
    /// the upper word is zeroed, "even though the condition is false"
    /// (R10000 UM v2.0 p. 313). The R5000 leaves an unmoved fd alone.
    #[test]
    fn untaken_single_conditional_moves_clear_the_upper_word_on_the_r10000_family() {
        const OLD: u64 = 0xdead_beef_5a5a_5a5a;
        fn run<C: CpuModel + From<Arc<dyn BusDevice>>>(clears: bool) {
            let mut exec = tlb_exec::<C>(Arc::new(MockMemory::new()));
            exec.set_cp0_status(exec.core.cp0_status | STATUS_CU1 | STATUS_FR);
            exec.core.fpu_fcsr = 0; // $fcc0 false
            // (name, instruction, moves) with fs = $f1, fd = $f3; $8 = 0, $9 = 1.
            let cases = [
                ("movz.s untaken", make_cop1_compute(RS_S, 9, 1, 3, FUNCT_FMOVZ), false),
                ("movn.s untaken", make_cop1_compute(RS_S, 8, 1, 3, FUNCT_FMOVN), false),
                ("movt.s untaken", make_cop1_compute(RS_S, 1, 1, 3, FUNCT_FMOVCF), false),
                ("movf.s taken", make_cop1_compute(RS_S, 0, 1, 3, FUNCT_FMOVCF), true),
                ("movz.s taken", make_cop1_compute(RS_S, 8, 1, 3, FUNCT_FMOVZ), true),
            ];
            for (name, instr, moves) in cases {
                exec.core.gpr[8] = 0;
                exec.core.gpr[9] = 1;
                exec.core.fpr[1] = 0x2989_815b_3fc0_0000; // 1.5
                exec.core.fpr[3] = OLD;
                assert_eq!(exec.exec(instr), EXEC_COMPLETE, "{name}");
                let low = if moves { 0x3fc0_0000 } else { OLD as u32 };
                assert_eq!(exec.core.fpr[3] as u32, low, "{name} low word");
                if clears {
                    assert_eq!(exec.core.fpr[3] >> 32, 0, "{name} upper word");
                } else if !moves {
                    assert_eq!(exec.core.fpr[3], OLD, "{name} untouched");
                }
            }
        }
        on_big_stack(|| {
            run::<crate::mips_cache_shadow::R10000ShadowCache>(true);
            run::<crate::mips_cache_v2::R5000Cache>(false);
        });
    }

    #[cfg(feature = "tlbcheck")]
    #[test]
    fn test_tlbwi_breaks_on_duplicate_entry() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_tlbwi_breaks_on_duplicate_entry_inner(); })
            .unwrap().join().unwrap();
    }
    #[cfg(feature = "tlbcheck")]
    fn test_tlbwi_breaks_on_duplicate_entry_inner() {
        use crate::mips_tlb::MipsTlb;

        let (mut exec, _) = create_executor_with_tlb(MipsTlb::default());
        let tlbwi_instr = (OP_COP0 << 26) | (0x10 << 21) | 0x02;

        // Write a valid entry at index 5: VPN2=0x100, ASID=10.
        exec.core.cp0_index = 5;
        exec.core.cp0_pagemask = 0;
        exec.core.cp0_entryhi = (0x100 << 13) | 10;
        exec.core.cp0_entrylo0 = (0x50 << 6) | (3 << 3) | (1 << 2) | (1 << 1);
        exec.core.cp0_entrylo1 = (0x51 << 6) | (3 << 3) | (1 << 2) | (1 << 1);
        assert_eq!(exec.exec(tlbwi_instr), EXEC_COMPLETE);

        // Write the exact same VPN2/ASID at a different index (6): this is
        // precisely the "duplicate TLB entry" condition IRIX itself panics
        // on. tlbcheck should catch it right here and return EXEC_BREAKPOINT
        // instead of silently continuing, with PC already retired past the
        // TLBWI (matching how other breakpoints leave PC at the next instr).
        let pc_before = exec.core.pc;
        exec.core.cp0_index = 6;
        assert_eq!(exec.exec(tlbwi_instr), EXEC_BREAKPOINT);
        assert_eq!(exec.core.pc, pc_before.wrapping_add(4));

        // The checker re-scans the whole TLB on every write, so the 5/6
        // duplicate keeps tripping EXEC_BREAKPOINT on any further write until
        // it's actually resolved — confirming it isn't a one-shot fluke.
        //
        // Note there is no way to *resolve* this duplicate from here without
        // hitting the separate vmap-dangling bug covered by
        // test_tlbcheck_detects_vmap_left_dangling_by_overlap_repair: any
        // further write to index 6 (moving it to a new VPN2, or clearing it
        // to invalid) calls vmap_erase(6), which wipes vmap[0x100] back to
        // VMAP_MISS and orphans index 5's still-valid claim — so this test
        // stops at "detected and not a one-shot fluke" rather than also
        // trying to demonstrate a clean recovery.
        exec.core.cp0_index = 7;
        exec.core.cp0_entryhi = (0x200 << 13) | 10;
        assert_eq!(exec.exec(tlbwi_instr), EXEC_BREAKPOINT);
    }

    // Regression test for a real vmap bug tlbcheck surfaced (now fixed via
    // MipsTlb::vmap_replace, see clanker/cpu/tlbcheck-vmap-dangling-slot-bug.md):
    // when two entries transiently share a VPN2 (e.g. mid TLBWR churn picks a
    // colliding victim index) and the later one then moves to a new VPN2,
    // the vmap must NOT simply blank the shared slot — it needs to re-derive
    // whether some *other* entry still legitimately covers it and restore
    // that claim. This drives exactly that sequence and confirms the TLB
    // ends up fully consistent again (no lingering EXEC_BREAKPOINT) once the
    // real duplicate is resolved, with entry 5's original mapping intact.
    #[cfg(feature = "tlbcheck")]
    #[test]
    fn test_tlbcheck_vmap_survives_overlap_repair() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_tlbcheck_vmap_survives_overlap_repair_inner(); })
            .unwrap().join().unwrap();
    }
    #[cfg(feature = "tlbcheck")]
    fn test_tlbcheck_vmap_survives_overlap_repair_inner() {
        use crate::mips_tlb::MipsTlb;

        let (mut exec, _) = create_executor_with_tlb(MipsTlb::default());
        let tlbwi_instr = (OP_COP0 << 26) | (0x10 << 21) | 0x02;

        // Index 5: VPN2=0x100, ASID=10 (valid).
        exec.core.cp0_index = 5;
        exec.core.cp0_pagemask = 0;
        exec.core.cp0_entryhi = (0x100 << 13) | 10;
        exec.core.cp0_entrylo0 = (0x50 << 6) | (3 << 3) | (1 << 2) | (1 << 1);
        exec.core.cp0_entrylo1 = (0x51 << 6) | (3 << 3) | (1 << 2) | (1 << 1);
        assert_eq!(exec.exec(tlbwi_instr), EXEC_COMPLETE);

        // Index 6: same VPN2/ASID — a transient overlap, as ordinary TLBWR
        // replacement could produce. tlbcheck flags it (see the duplicate-
        // detection test); here we drive past it to observe the vmap fallout.
        exec.core.cp0_index = 6;
        assert_eq!(exec.exec(tlbwi_instr), EXEC_BREAKPOINT);

        // Index 6 moves on to a fresh VPN2, as a real replacement algorithm
        // would do on its next victim pick — index 5's still-valid mapping at
        // VPN2=0x100 is never touched. This resolves the duplicate, and with
        // vmap_replace's restore step, entry 5 correctly reclaims its slot
        // instead of being left dangling at VMAP_MISS — no more violations.
        exec.core.cp0_index = 6;
        exec.core.cp0_entryhi = (0x300 << 13) | 10;
        assert_eq!(exec.exec(tlbwi_instr), EXEC_COMPLETE);

        // Confirm entry 5 is genuinely still reachable through the vmap fast
        // path, not just "no violation reported" — translate() must still
        // find it.
        use crate::mips_tlb::{AccessType, Tlb, TlbResult};
        let va = 0x100u64 << 13;
        match exec.tlb.translate::<0>(va, 10, AccessType::Read) {
            TlbResult::Hit { phys_addr, .. } => {
                assert_eq!(phys_addr, 0x50 << 12, "expected entry 5's PFN, got phys_addr={:#x}", phys_addr);
            }
            other => panic!("expected Hit against entry 5's still-valid mapping, got {:?}", other),
        }
    }

    #[test]
    fn test_mfc0_mtc0() {
        let (mut exec, _) = create_executor();

        // Test MTC0 - Move to CP0
        // Load value 0x12345678 into r1
        exec.core.write_gpr(1, 0x12345678);

        // MTC0 r1, Index (CP0 reg 0)
        // COP0 with RS=MTC0 (0x04), RT=1, RD=0
        let mtc0_instr = (OP_COP0 << 26) | (0x04 << 21) | (1 << 16) | (0 << 11);
        assert_eq!(exec.exec(mtc0_instr), EXEC_COMPLETE);

        // Verify CP0.Index was set. Index is not a plain 32-bit field: only the
        // slot bits [5:0] and the TLBP-failure bit [31] are implemented, so the
        // reserved bits of 0x12345678 read back as zero (0x78 & 0x3F == 0x38).
        assert_eq!(exec.core.cp0_index, 0x12345678 & (crate::mips_exec::CP0_INDEX_P | crate::mips_exec::CP0_INDEX_SLOT_MASK));
        assert_eq!(exec.core.cp0_index, 0x38);

        // Test MFC0 - Move from CP0
        // Clear r2
        exec.core.write_gpr(2, 0);

        // MFC0 r2, Index (CP0 reg 0)
        // COP0 with RS=MFC0 (0x00), RT=2, RD=0
        let mfc0_instr = (OP_COP0 << 26) | (0x00 << 21) | (2 << 16) | (0 << 11);
        assert_eq!(exec.exec(mfc0_instr), EXEC_COMPLETE);

        // Verify r2 was loaded with the Index value as actually stored — the
        // masked one, not the value originally written.
        assert_eq!(exec.core.read_gpr(2), 0x38);
    }

    #[test]
    fn test_eret_in_a_not_taken_branch_slot_does_not_hijack_epc() {
        // ERET has no delay slot, but it can BE one. A not-taken branch routes
        // its slot through `branch_delay(pc+8)` so a fault there still reports
        // EPC=branch/BD=1 — which leaves `in_delay_slot` set and
        // `delay_slot_target` pointing past the branch. If ERET doesn't clear
        // the flag, `handle_exec_complete` jumps to that stale target instead
        // of EPC, hijacking the first instruction at the return address.
        let (mut exec, _) = create_executor();

        exec.core.cp0_epc = 0xFFFF_FFFF_BFC0_0100;
        exec.core.cp0_status = 0x02; // EXL
        exec.core.pc = 0xFFFF_FFFF_BFC0_0200;

        // Stage exactly what a not-taken branch leaves behind.
        exec.core.in_delay_slot = true;
        exec.core.delay_slot_target = 0xFFFF_FFFF_DEAD_BEEF;

        let eret_instr = (OP_COP0 << 26) | (0x10 << 21) | 0x18;
        assert_eq!(exec.exec(eret_instr), EXEC_COMPLETE);

        assert_eq!(exec.core.pc, 0xFFFF_FFFF_BFC0_0100,
            "ERET must land on EPC, not the stale delay_slot_target");
        assert!(!exec.core.in_delay_slot,
            "ERET must clear in_delay_slot, or the next handle_exec_complete jumps to the stale target");
    }

    /// `WAIT` **completes**: the MIPS spec stalls the processor *after* the
    /// instruction graduates, so an interrupt taken during the stall reports
    /// `EPC = WAIT + 4` and `ERET` resumes at the *following* instruction.
    ///
    /// This matters for IRIX's idle path: `R4Kasm.s`'s `wait_for_interrupt`
    /// is `mtc0 a1,C0_SR; c0 C0_WAIT; NOP_0_4; j ra` — the function is meant
    /// to RETURN once an interrupt has been taken. An implementation that
    /// left PC on the WAIT (e.g. returning EXEC_RETRY) would re-execute it
    /// forever and never reach the `j ra`.
    ///
    /// WAIT is also the only ISA-level difference between the R4400 and
    /// R5000 profiles on an IRIX 6.5 boot — the R4400 build idles in a plain
    /// C spin loop instead (`machdep.c`'s `#else` arm).
    #[test]
    fn test_wait_completes_and_advances_pc() {
        let (mut exec, _) = create_executor();

        let pc = 0xFFFF_FFFF_8000_1000u64;
        exec.core.pc = pc;
        let wait_instr = (OP_COP0 << 26) | (RS_TLB << 21) | FUNCT_WAIT;
        assert_eq!(wait_instr, 0x4200_0020,
            "encoding sanity: the word IRIX's wait_for_interrupt_fix_loc executes");

        // Interrupts enabled and one already pending, so the stall ends
        // immediately and we observe the completed PC.
        exec.core.cp0_status |= crate::mips_core::STATUS_IE;
        exec.core.cp0_status &= !(crate::mips_core::STATUS_EXL | crate::mips_core::STATUS_ERL);
        exec.core.cp0_status |= crate::mips_core::CAUSE_IP2;
        exec.core.hot.interrupts.store(crate::mips_core::CAUSE_IP2 as u64, std::sync::atomic::Ordering::Relaxed);

        assert_eq!(exec.exec(wait_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, pc + 4,
            "WAIT graduates — PC must advance so the following `j ra` is reachable");
    }

    /// A WAIT whose interrupts cannot be taken — `Status.IE` clear, or
    /// `EXL`/`ERL` set — with nothing requested must NOT graduate. It returns
    /// `EXEC_RETRY` with PC still on the instruction, so the guest waits while
    /// the CPU thread keeps returning to its run loop, so the monitor, debugger
    /// and soft-reset check stay responsive. Spinning inside the instruction
    /// instead would freeze all three.
    #[test]
    fn test_wait_with_interrupts_disabled_retries_without_advancing() {
        let wait_instr = (OP_COP0 << 26) | (RS_TLB << 21) | FUNCT_WAIT;
        let pc = 0xFFFF_FFFF_8000_1000u64;

        // IE clear.
        let (mut exec, _) = create_executor();
        exec.core.pc = pc;
        exec.core.cp0_status &= !crate::mips_core::STATUS_IE;
        assert_eq!(exec.exec(wait_instr), crate::mips_exec::EXEC_RETRY);
        assert_eq!(exec.core.pc, pc, "PC must stay on the WAIT");

        // EXL set (IE on, but exception level masks delivery just the same).
        let (mut exec, _) = create_executor();
        exec.core.pc = pc;
        exec.core.cp0_status |= crate::mips_core::STATUS_IE | crate::mips_core::STATUS_EXL;
        assert_eq!(exec.exec(wait_instr), crate::mips_exec::EXEC_RETRY);
        assert_eq!(exec.core.pc, pc, "EXL is just as unreleasable as IE=0");
    }

    /// A requested interrupt the IM bits pass ends a WAIT executed with IE
    /// clear: the WAIT graduates, no exception is taken, and the interrupt
    /// waits for software to enable it. OpenBSD's R5000/RM52xx idle
    /// (`cpu_idle_cycle_rm7k`) clears IE around its WAIT; answering RETRY
    /// held an idle OpenBSD O2 on the WAIT for good with its clock interrupt
    /// pending. Fix: WAIT with IE clear.
    #[test]
    fn test_wait_with_ie_clear_completes_on_a_requested_interrupt() {
        let wait_instr = (OP_COP0 << 26) | (RS_TLB << 21) | FUNCT_WAIT;
        let pc = 0xFFFF_FFFF_8000_1000u64;
        let (mut exec, _) = create_executor();
        exec.core.pc = pc;
        exec.core.cp0_status &= !(crate::mips_core::STATUS_IE | crate::mips_core::STATUS_EXL | crate::mips_core::STATUS_ERL);
        exec.core.cp0_status &= !crate::mips_core::STATUS_IM_MASK;
        exec.core.cp0_status |= crate::mips_core::CAUSE_IP7; // IM7
        exec.core.cp0_cause = 0;
        let epc = exec.core.cp0_epc;
        // An interrupt IM masks does not end it.
        exec.core.hot.interrupts.store(crate::mips_core::CAUSE_IP2 as u64, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(exec.exec(wait_instr), crate::mips_exec::EXEC_RETRY);
        assert_eq!(exec.core.pc, pc);
        // The clock's IP7, which IM passes, does.
        exec.core.hot.interrupts.store(crate::mips_core::CAUSE_IP7 as u64, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(exec.exec(wait_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, pc + 4, "the WAIT graduates");
        assert_eq!(exec.core.cp0_epc, epc, "and takes no exception");
    }

    /// The stall ends as soon as an enabled, unmasked interrupt is pending —
    /// the architectural wake. Seeded in `hot.interrupts` the way a device
    /// thread raises one, so this also pins that `exec_wait` polls the atomic
    /// rather than only `cp0_cause`.
    #[test]
    fn test_wait_wakes_on_a_pending_interrupt() {
        let (mut exec, _) = create_executor();

        let pc = 0xFFFF_FFFF_8000_1000u64;
        exec.core.pc = pc;

        // Kernel mode, interrupts on, IP2 unmasked — then raise IP2 exactly
        // like a device would.
        exec.core.cp0_status |= crate::mips_core::STATUS_IE;
        exec.core.cp0_status &= !(crate::mips_core::STATUS_EXL | crate::mips_core::STATUS_ERL);
        exec.core.cp0_status |= crate::mips_core::CAUSE_IP2; // IM bit for IP2 (same bit position)
        exec.core.hot.interrupts.store(crate::mips_core::CAUSE_IP2 as u64, std::sync::atomic::Ordering::Relaxed);

        let before = exec.core.hot.cycles;
        let wait_instr = (OP_COP0 << 26) | (RS_TLB << 21) | FUNCT_WAIT;
        assert_eq!(exec.exec(wait_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, pc + 4);
        // Did not spin forever, and the guest clock is not required to have
        // moved (the wake condition was already true on the first poll).
        assert!(exec.core.hot.cycles >= before);
    }

    /// The stall moves the cycle counter at the pacing rate so cycle readers
    /// see time pass, but it retires nothing: the MIPS figure must not count
    /// it, or an idle guest sitting in WAIT reads about 100 MIPS.
    #[test]
    fn test_wait_stall_is_not_retired() {
        let (mut exec, _) = create_executor();
        exec.core.pc = 0xFFFF_FFFF_8000_1000;
        exec.core.cp0_status |= crate::mips_core::STATUS_IE | crate::mips_core::CAUSE_IP2;
        exec.core.cp0_status &= !(crate::mips_core::STATUS_EXL | crate::mips_core::STATUS_ERL);
        let cycles = exec.cycles_ptr();
        let before = cycles.retired();

        struct Irq(*const std::sync::atomic::AtomicU64);
        unsafe impl Send for Irq {}
        let irq = Irq(exec.interrupts_ptr());
        // Raise the interrupt only once the stall has run for the cycles the
        // assertion needs, as seen from here. A fixed sleep started before
        // the WAIT can end before the stall has run that long.
        let seen = cycles;
        let raiser = std::thread::spawn(move || {
            let irq = irq;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while seen.get() < before + 1_000_000 && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            // SAFETY: the executor outlives this thread, which is joined below.
            unsafe { &*irq.0 }.fetch_or(crate::mips_core::CAUSE_IP2 as u64, std::sync::atomic::Ordering::SeqCst);
        });
        let wait_instr = (OP_COP0 << 26) | (RS_TLB << 21) | FUNCT_WAIT;
        assert_eq!(exec.exec(wait_instr), EXEC_COMPLETE);
        raiser.join().unwrap();

        assert!(cycles.get() >= before + 1_000_000, "the stall advances the clock 1M cycles (10 ms) before the interrupt");
        assert_eq!(cycles.retired(), before, "a stall retires nothing");
    }

    #[cfg(all(feature = "idle-pause", not(feature = "ci_clock")))]
    #[test]
    fn test_wait_sleeps_on_the_host_until_an_interrupt() {
        let (mut exec, _) = create_executor();
        exec.core.pc = 0xFFFF_FFFF_8000_1000;
        exec.core.cp0_status |= crate::mips_core::STATUS_IE | crate::mips_core::CAUSE_IP2;
        exec.core.cp0_status &= !(crate::mips_core::STATUS_EXL | crate::mips_core::STATUS_ERL);

        struct Irq(*const std::sync::atomic::AtomicU64);
        unsafe impl Send for Irq {}
        let irq = Irq(exec.interrupts_ptr());
        let parking = exec.core.parking.clone();
        let device = std::thread::spawn(move || {
            let irq = irq;
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the executor outlives this thread, which is joined below.
            unsafe { &*irq.0 }.fetch_or(crate::mips_core::CAUSE_IP2 as u64, std::sync::atomic::Ordering::SeqCst);
            parking.wake();
        });
        let wait_instr = (OP_COP0 << 26) | (RS_TLB << 21) | FUNCT_WAIT;
        let stalled = std::time::Instant::now();
        assert_eq!(exec.exec(wait_instr), EXEC_COMPLETE);
        let stalled = stalled.elapsed().as_nanos() as u64;
        device.join().unwrap();

        let slept = exec.core.parking.stats.sleep_ns.load(std::sync::atomic::Ordering::Relaxed);
        assert!(slept > stalled / 2, "slept {slept} ns of a {stalled} ns stall");
    }

    /// A soft reset must escape the stall even when interrupts are enabled but
    /// nothing is pending — otherwise a reset could not break into an idle
    /// guest.
    #[test]
    fn test_wait_breaks_out_on_soft_reset() {
        let (mut exec, _) = create_executor();

        exec.core.pc = 0xFFFF_FFFF_8000_1000;
        exec.core.cp0_status |= crate::mips_core::STATUS_IE;
        exec.core.cp0_status &= !(crate::mips_core::STATUS_EXL | crate::mips_core::STATUS_ERL);
        // Interrupts enabled, none pending -> would spin; the reset bit is the
        // only thing that ends it.
        exec.core.hot.interrupts.store(1u64 << 63, std::sync::atomic::Ordering::Relaxed);

        let wait_instr = (OP_COP0 << 26) | (RS_TLB << 21) | FUNCT_WAIT;
        assert_eq!(exec.exec(wait_instr), EXEC_COMPLETE);
    }

    /// A CPU another thread holds retires nothing more, with interrupts
    /// enabled or not: the run loop parks it at the end of the batch with
    /// the guest where the hold found it, not a batch further on.
    #[test]
    fn a_held_cpu_retires_nothing_until_released() {
        use std::sync::atomic::Ordering;
        let (mut exec, mem) = create_executor();
        let pc_base: u64 = 0xFFFFFFFF80001000;
        mem.set_word(pc_base & 0x1FFFFFFF, make_i(OP_ADDIU, 0, 2, 7)); // addiu v0, zero, 7
        exec.core.pc = pc_base;
        for ie in [false, true] {
            if ie {
                exec.core.cp0_status |= crate::mips_core::STATUS_IE;
            }
            exec.core.hot.interrupts.store(crate::smp::HOST_PARK_BIT, Ordering::Relaxed);
            for _ in 0..10 {
                assert_eq!(exec.step_int(), crate::mips_exec::EXEC_RETRY);
            }
            assert_eq!(exec.core.pc, pc_base, "held with IE={ie}: the PC stays put");
            assert_eq!(exec.core.read_gpr(2), 0, "held with IE={ie}: nothing executed");
        }
        exec.core.hot.interrupts.store(0, Ordering::Relaxed);
        assert_eq!(exec.step_int(), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 7, "released, the instruction runs");
    }

    /// Under `ci_clock` a WAIT stall runs no steps, so the stall must raise
    /// IP7 when it passes the Compare deadline. A soft reset after 1 s stops
    /// a regression instead of hanging.
    #[cfg(feature = "ci_clock")]
    #[test]
    fn ci_clock_wait_wakes_on_the_compare_deadline() {
        let (mut exec, _) = create_executor();
        exec.core.pc = 0xFFFF_FFFF_8000_1000;
        exec.core.cp0_status |= crate::mips_core::STATUS_IE
            | (1 << (crate::mips_core::STATUS_IM_SHIFT + 7));
        exec.core.cp0_status &= !(crate::mips_core::STATUS_EXL | crate::mips_core::STATUS_ERL);
        let deadline = exec.core.hot.cycles + 100_000; // 1 ms of stall at 10 ns/cycle
        exec.core.count_fire_cycle = deadline;

        struct Irq(*const std::sync::atomic::AtomicU64);
        unsafe impl Send for Irq {}
        let irq = Irq(exec.interrupts_ptr());
        let (done, stop) = std::sync::mpsc::channel::<()>();
        let watchdog = std::thread::spawn(move || {
            let irq = irq;
            if stop.recv_timeout(std::time::Duration::from_secs(1)).is_err() {
                // SAFETY: the executor outlives this thread, which is joined below.
                unsafe { &*irq.0 }.fetch_or(crate::mips_exec::SOFT_RESET_BIT, std::sync::atomic::Ordering::SeqCst);
            }
        });
        let wait_instr = (OP_COP0 << 26) | (RS_TLB << 21) | FUNCT_WAIT;
        assert_eq!(exec.exec(wait_instr), EXEC_COMPLETE);
        let _ = done.send(());
        watchdog.join().unwrap();

        let pending = exec.core.hot.interrupts.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(pending & crate::mips_exec::SOFT_RESET_BIT, 0,
            "the stall ran 1 s past a 1 ms Compare deadline");
        assert_ne!(pending & crate::mips_core::CAUSE_IP7 as u64, 0, "IP7 must be pending");
        assert!(exec.core.hot.cycles >= deadline);
    }

    #[test]
    fn test_eret() {
        let (mut exec, _) = create_executor();

        // Test ERET from exception level (EXL=1)
        exec.core.cp0_epc = 0xBFC00100;
        exec.core.cp0_status = 0x02;  // EXL bit set
        exec.core.pc = 0xBFC00200;

        // Execute ERET instruction
        // COP0 with RS=TLB (0x10) and FUNCT=ERET (0x18)
        // ERET sets PC directly (no delay slot).
        let eret_instr = (OP_COP0 << 26) | (0x10 << 21) | 0x18;
        assert_eq!(exec.exec(eret_instr), EXEC_COMPLETE);

        // Verify PC was restored from EPC and EXL was cleared
        assert_eq!(exec.core.pc, 0xBFC00100);
        assert_eq!(exec.core.cp0_status & 0x02, 0);  // EXL should be cleared
        // KSU is 0 (kernel) here, so clearing EXL leaves Kernel — asserted so this
        // test stops being silently compatible with a stale privilege state.
        assert!(matches!(exec.core.get_privilege_mode(),
                         crate::mips_core::PrivilegeMode::Kernel));

        // Test ERET from error level (ERL=1)
        exec.core.cp0_errorepc = 0xBFC00300;
        exec.core.cp0_status = 0x04;  // ERL bit set
        exec.core.pc = 0xBFC00400;

        assert_eq!(exec.exec(eret_instr), EXEC_COMPLETE);

        // Verify PC was restored from ErrorEPC and ERL was cleared
        assert_eq!(exec.core.pc, 0xBFC00300);
        assert_eq!(exec.core.cp0_status & 0x04, 0);  // ERL should be cleared
        assert!(matches!(exec.core.get_privilege_mode(),
                         crate::mips_core::PrivilegeMode::Kernel));
    }

    /// ERET into user mode must re-derive `translate_fn`.
    ///
    /// ERET clears EXL/ERL by direct field write, so `write_cp0`'s Status callback
    /// never fires — `exec_eret` must resync itself or the guest runs user code
    /// through the kernel translator, with KSEG0/KSEG1/KSEG3 wide open.
    ///
    /// Flushing the nanotlb/nutlb (which ERET already did before this fix) cannot
    /// substitute: the flush *guarantees* the next access misses and therefore calls
    /// `translate_fn`, so a stale pointer is certain to be consulted, not bypassed.
    ///
    /// Note this transition is invisible in a real IRIX boot: kernels write Status
    /// with the target KSU while EXL is still 1, and `get_privilege_mode` reports
    /// Kernel whenever EXL|ERL is set, so the callback installs the *kernel*
    /// translator and ERET is what should flip it to user. That is exactly why the
    /// bug survived — see the ERET arm of `resync_privilege_state`'s callers.
    #[test]
    fn test_eret_to_user_mode_refuses_kseg0() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_eret_to_user_mode_refuses_kseg0_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_eret_to_user_mode_refuses_kseg0_inner() {
        use crate::mips_tlb::{MipsTlb, AccessType};
        use crate::mips_core::{STATUS_ERL, STATUS_EXL, STATUS_KSU_MASK,
                               STATUS_KSU_SHIFT, KSU_USER, PrivilegeMode};

        let (mut exec, _mem) = create_executor_with_tlb(MipsTlb::default());

        // Kernel, mid-exception: KSU=USER but EXL=1 — the real MIPS idiom. Privilege
        // is Kernel because EXL wins, so this is the kernel translator.
        let status = (exec.core.cp0_status & !STATUS_KSU_MASK & !STATUS_ERL)
            | ((KSU_USER as u32) << STATUS_KSU_SHIFT) | STATUS_EXL;
        exec.set_cp0_status(status);
        assert!(matches!(exec.core.get_privilege_mode(), PrivilegeMode::Kernel),
                "setup: EXL=1 must report Kernel regardless of KSU");

        // Guard against a vacuous pass: KSEG0 must be *accepted* before the ERET.
        let kseg0: u64 = 0xFFFF_FFFF_8000_9000;
        let before = (exec.translate_fn)(&mut exec, kseg0, AccessType::Read);
        assert!(!before.is_exception(),
                "setup: the kernel translator must accept KSEG0 before the ERET");

        // ERET clears EXL, dropping to the KSU already programmed: user mode.
        exec.core.cp0_epc = 0x0000_0000_0040_0000;
        let eret_instr = (OP_COP0 << 26) | (0x10 << 21) | 0x18;
        assert_eq!(exec.exec(eret_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x0000_0000_0040_0000);
        assert_eq!(exec.core.cp0_status & STATUS_EXL, 0, "ERET must clear EXL");
        assert!(matches!(exec.core.get_privilege_mode(), PrivilegeMode::User),
                "after ERET with KSU=USER and EXL clear, privilege must be User");

        // The actual regression: a fresh, never-cached kernel-only VA must now fault.
        let probe = (exec.translate_fn)(&mut exec, kseg0, AccessType::Read);
        assert!(probe.is_exception(),
                "after ERET into user mode the user translator must refuse KSEG0; \
                 it did not, so exec_eret left the kernel translate_fn installed");
    }

    /// Exception delivery from user mode must re-derive `translate_fn` too.
    ///
    /// This is the mirror of `test_eret_to_user_mode_refuses_kseg0`, and it is the
    /// half that disarms a double-fault hang: `deliver_exception_at` sets EXL and
    /// points PC at the handler vector (KSEG0/KSEG1) by direct field write. If the
    /// user translator were still installed, the fetch of the handler's own first
    /// instruction would take a spurious ADEL — and since EXL is already set,
    /// `was_exl` suppresses the EPC update, so the guest never recovers.
    #[test]
    fn test_exception_from_user_accepts_kseg0() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_exception_from_user_accepts_kseg0_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_exception_from_user_accepts_kseg0_inner() {
        use crate::mips_tlb::{MipsTlb, AccessType};
        use crate::mips_core::{STATUS_ERL, STATUS_EXL, STATUS_KSU_MASK,
                               STATUS_KSU_SHIFT, KSU_USER, PrivilegeMode};

        let (mut exec, _mem) = create_executor_with_tlb(MipsTlb::default());

        // Genuine user mode: KSU=USER with both EXL and ERL clear.
        let user_status = (exec.core.cp0_status & !STATUS_KSU_MASK & !STATUS_EXL & !STATUS_ERL)
            | ((KSU_USER as u32) << STATUS_KSU_SHIFT);
        exec.set_cp0_status(user_status);
        assert!(matches!(exec.core.get_privilege_mode(), PrivilegeMode::User),
                "setup: should be in user mode");

        let kseg0: u64 = 0xFFFF_FFFF_8000_9000;
        let before = (exec.translate_fn)(&mut exec, kseg0, AccessType::Read);
        assert!(before.is_exception(),
                "setup: the user translator must refuse KSEG0 before the exception");

        // SYSCALL from user mode. Routes to handle_exception_syscall under jitv2 and
        // handle_exception otherwise; both must resync.
        exec.core.pc = 0x0000_0000_0040_0000;
        let syscall_instr: u32 = 0x0000_000C;
        exec.exec(syscall_instr);

        assert_ne!(exec.core.cp0_status & STATUS_EXL, 0,
                   "exception delivery must set EXL");
        assert!(matches!(exec.core.get_privilege_mode(), PrivilegeMode::Kernel),
                "EXL forces Kernel privilege");

        // The handler vector lives in KSEG0/KSEG1 — the translator must now accept it,
        // or the guest cannot fetch its own exception handler.
        let probe = (exec.translate_fn)(&mut exec, kseg0, AccessType::Read);
        assert!(!probe.is_exception(),
                "after taking an exception from user mode the kernel translator must \
                 accept KSEG0; it did not, so the handler vector fetch would fault");

        // And concretely: the PC the exception actually set must be translatable.
        let vector = exec.core.pc;
        let vprobe = (exec.translate_fn)(&mut exec, vector, AccessType::Fetch);
        assert!(!vprobe.is_exception(),
                "the exception vector {vector:#x} itself must be fetchable");
    }

    /// `Index` selects a TLB slot from bits \[5:0\] — by masking, never modulo.
    ///
    /// `%` folds out-of-range values back onto *valid* slots, which is silent
    /// corruption rather than a no-op:
    ///   - a failed `TLBP` sets bit 31, and `0x8000_0000 % 48 == 32`, so a
    ///     TLBWI after a missed probe overwrote a live entry 32;
    ///   - `49 % 48 == 1` and `63 % 48 == 15`, mapping out-of-range indices
    ///     onto the low, typically *wired*, entries.
    ///
    /// Matches MAME's r4000 and mips3 cores, which both do `Index & 0x3f`
    /// followed by a bounds check. Note the post-fix failed-probe case writes
    /// entry 0, which is the architectural behaviour, not a safety net.
    #[test]
    fn test_tlb_index_masks_rather_than_wraps() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_tlb_index_masks_rather_than_wraps_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_tlb_index_masks_rather_than_wraps_inner() {
        use crate::mips_tlb::{MipsTlb, Tlb};

        let (mut exec, _) = create_executor_with_tlb(MipsTlb::default());
        let tlbwi_instr = (OP_COP0 << 26) | (0x10 << 21) | 0x02;

        // Park a recognisable entry in slot 32 — the slot `0x8000_0000 % 48`
        // used to land on. Written through the real CP0 path so the entry's
        // derived fields are built exactly as hardware would.
        exec.core.cp0_index = 32;
        exec.core.cp0_entryhi = (0x2AA << 13) | 7;
        exec.core.cp0_entrylo0 = (0x77 << 6) | (3 << 3) | (1 << 2) | (1 << 1);
        exec.core.cp0_entrylo1 = (0x78 << 6) | (3 << 3) | (1 << 2) | (1 << 1);
        exec.core.cp0_pagemask = 0;
        assert_eq!(exec.exec(tlbwi_instr), EXEC_COMPLETE);
        let before = exec.tlb.read(32);
        assert_eq!(before.entry_hi, (0x2AA << 13) | 7, "setup: entry 32 must be written");

        // A failed TLBP leaves Index = 0x8000_0000. Set it the way hardware
        // does — directly, not through MTC0, which masks.
        exec.core.cp0_index = crate::mips_exec::CP0_INDEX_P;
        exec.core.cp0_entryhi = (0x100 << 13) | 5;
        exec.core.cp0_entrylo0 = (0x50 << 6) | (3 << 3) | (1 << 2) | (1 << 1);
        exec.core.cp0_entrylo1 = (0x51 << 6) | (3 << 3) | (1 << 2) | (1 << 1);
        exec.core.cp0_pagemask = 0;
        exec.exec(tlbwi_instr);

        let after = exec.tlb.read(32);
        assert_eq!(after.entry_hi, before.entry_hi,
                   "TLBWI after a failed TLBP must not touch entry 32 — \
                    `Index % 48` mapped 0x8000_0000 onto slot 32 and clobbered it");
        assert_eq!(after.entry_lo, before.entry_lo, "entry 32 EntryLo must be untouched");

        // MTC0 must bound the slot field: 49 must not become entry 1.
        let e1_before = exec.tlb.read(1);
        exec.core.write_gpr(8, 49);
        let mtc0_index = (OP_COP0 << 26) | (0x04 << 21) | (8 << 16) | (0 << 11);
        assert_eq!(exec.exec(mtc0_index), EXEC_COMPLETE);
        assert_eq!(exec.core.cp0_index & crate::mips_exec::CP0_INDEX_SLOT_MASK, 49,
                   "49 fits in the 6-bit slot field and must survive the MTC0 mask");
        exec.exec(tlbwi_instr);
        let e1_after = exec.tlb.read(1);
        assert_eq!(e1_after.entry_hi, e1_before.entry_hi,
                   "Index=49 is out of range for a 48-entry TLB and must be a no-op, \
                    not `49 % 48` == wired entry 1");

        // Reserved bits [30:6] must not survive an MTC0.
        exec.core.write_gpr(8, 0x7FFF_FFC0u64);
        assert_eq!(exec.exec(mtc0_index), EXEC_COMPLETE);
        assert_eq!(exec.core.cp0_index, 0,
                   "reserved Index bits [30:6] must read back as zero");

        // The probe-failure bit must round-trip through MTC0, so software can
        // save and restore Index across a context switch.
        exec.core.write_gpr(8, (crate::mips_exec::CP0_INDEX_P | 5) as u64);
        assert_eq!(exec.exec(mtc0_index), EXEC_COMPLETE);
        assert_eq!(exec.core.cp0_index, crate::mips_exec::CP0_INDEX_P | 5,
                   "the TLBP failure bit must survive MTC0 — MFC0 readback is how \
                    software tests for a probe miss");
    }

    /// A 32-bit TLB miss must leave `EntryHi.Region` matching the address's
    /// segment: `11` for KSSEG/KSEG3, `00` for KUSEG.
    ///
    /// The mask used to be `EH_VPN2_32` alone, which wiped bits \[63:32\] and left
    /// Region = `00` (User) even for a kernel-segment miss. A refill handler that
    /// then issued TLBWI would commit the entry under the wrong region.
    /// (cpucritique.md TLB-4.)
    ///
    /// The fix needs no branch on bit 31: in 32-bit mode every address reaching
    /// the TLB is sign-extended, so bits \[63:32\] are all-1 for KSSEG/KSEG3 and
    /// all-0 for KUSEG — keeping EH_REGION in the mask lets the region fall out
    /// of the sign extension. This test pins both directions so a future
    /// "simplification" back to the 32-bit-only mask is caught.
    #[test]
    fn test_tlb_miss_preserves_entryhi_region_32bit() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_tlb_miss_preserves_entryhi_region_32bit_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_tlb_miss_preserves_entryhi_region_32bit_inner() {
        use crate::mips_tlb::{MipsTlb, AccessType};
        const EH_REGION: u64 = 0xC000_0000_0000_0000;

        let (mut exec, _mem) = create_executor_with_tlb(MipsTlb::default());
        // Clear ERL so KUSEG actually goes through the TLB rather than the
        // unmapped identity window.
        exec.core.cp0_status &= !crate::mips_core::STATUS_ERL;
        exec.resync_privilege_state();
        exec.core.cp0_entryhi = 0x2A; // a distinctive ASID to prove it survives

        // KSEG3 miss: Region must read back as 0b11.
        let kseg3: u64 = 0xFFFF_FFFF_E000_4000;
        let r = (exec.translate_fn)(&mut exec, kseg3, AccessType::Read);
        assert!(r.is_exception(), "setup: an empty TLB must miss on KSEG3");
        assert_eq!((exec.core.cp0_entryhi & EH_REGION) >> 62, 0b11,
                   "EntryHi.Region must be 11 for a 32-bit KSEG3 miss, not 00 — \
                    a refill handler's TLBWI would otherwise commit the wrong region");
        assert_eq!(exec.core.cp0_entryhi & 0xFF, 0x2A, "ASID must be preserved");
        assert_eq!(exec.core.cp0_badvaddr, kseg3);

        // KSSEG likewise.
        let ksseg: u64 = 0xFFFF_FFFF_C000_8000;
        let r = (exec.translate_fn)(&mut exec, ksseg, AccessType::Read);
        assert!(r.is_exception(), "setup: an empty TLB must miss on KSSEG");
        assert_eq!((exec.core.cp0_entryhi & EH_REGION) >> 62, 0b11,
                   "EntryHi.Region must be 11 for a 32-bit KSSEG miss");

        // KUSEG must stay 00 — the sign extension gives this for free, but pin it
        // so the mask change cannot silently promote user misses to kernel region.
        let kuseg: u64 = 0x0000_0000_0040_0000;
        let r = (exec.translate_fn)(&mut exec, kuseg, AccessType::Read);
        assert!(r.is_exception(), "setup: an empty TLB must miss on KUSEG");
        assert_eq!((exec.core.cp0_entryhi & EH_REGION) >> 62, 0b00,
                   "EntryHi.Region must remain 00 for a 32-bit KUSEG miss");
    }

    /// `deliver_exception_at` must clear `in_delay_slot` itself.
    ///
    /// The vector's first instruction is never in a delay slot, and `bd` has
    /// already been consumed into Cause.BD/EPC by the time we get there. This
    /// used to be done by each of the three executor wrappers instead, which left
    /// the bare-`MipsCore` caller in `bin/jitv2_verify.rs` — which has no wrapper
    /// — able to enter a handler with the flag still set. Asserted directly on
    /// `MipsCore` because that is precisely the path that had no coverage.
    #[test]
    fn test_deliver_exception_clears_in_delay_slot() {
        use crate::mips_core::{MipsCore, deliver_exception_at};

        let mut core = MipsCore::new();
        core.in_delay_slot = true;
        core.pc = 0xFFFF_FFFF_8000_1004;

        // bd = true: the BD information must survive into Cause/EPC even though
        // the live flag is cleared.
        let fault_pc = core.pc;
        deliver_exception_at(&mut core, crate::mips_exec::exec_exception(
            crate::mips_exec::EXC_SYS), fault_pc, true);

        assert!(!core.in_delay_slot,
                "deliver_exception_at must clear in_delay_slot — the handler's \
                 first instruction is never in a delay slot");
        assert_ne!(core.cp0_cause & crate::mips_core::CAUSE_BD, 0,
                   "Cause.BD must still record that the faulting instruction was \
                    in a delay slot");
        assert_eq!(core.cp0_epc, 0xFFFF_FFFF_8000_1000,
                   "EPC must point at the branch, i.e. fault_pc - 4");
    }

    /// A Cache Error goes to the uncached vector (0xA000_0100, or 0xBFC0_0300
    /// under BEV) with ERL and ErrorEPC, and changes nothing else: Cause, EPC
    /// and EXL keep whatever they held (R4000 UM ch. 5, VR5000 UM 7.3.9).
    #[test]
    fn test_cache_error_takes_the_uncached_vector_with_erl() {
        use crate::mips_core::{MipsCore, deliver_exception_at, STATUS_BEV, STATUS_ERL, STATUS_EXL};
        use crate::mips_exec::EXEC_CACHE_ERR;

        for (bev, vector) in [(false, 0xFFFF_FFFF_A000_0100u64), (true, 0xFFFF_FFFF_BFC0_0300)] {
            let mut core = MipsCore::new();
            core.cp0_status = if bev { STATUS_BEV } else { 0 };
            core.cp0_cause = 0x1234;
            core.cp0_epc = 0x5678;
            deliver_exception_at(&mut core, EXEC_CACHE_ERR, 0xFFFF_FFFF_8800_0010, true);

            assert_eq!(core.pc, vector, "BEV={bev}");
            assert_eq!(core.cp0_errorepc, 0xFFFF_FFFF_8800_000C, "ErrorEPC: the branch, for a delay slot");
            assert_ne!(core.cp0_status & STATUS_ERL, 0, "ERL set");
            assert_eq!(core.cp0_status & STATUS_EXL, 0, "EXL untouched");
            assert_eq!((core.cp0_cause, core.cp0_epc), (0x1234, 0x5678), "Cause/EPC untouched");
            assert!(!core.in_delay_slot);
        }
    }

    /// CP0 instructions must be refused in user mode unless Status.CU0 is set.
    ///
    /// `exec_cop0` is the single dispatch point for MFC0/MTC0/TLB*/ERET/WAIT, and
    /// it had no privilege check at all: a user process could `MTC0 $x, Status`
    /// itself straight into kernel mode. That is a strictly bigger hole than the
    /// stale-`translate_fn` bug, since it needs no stale state to exploit.
    ///
    /// Kernel-or-CU0 is the R4400 rule; Supervisor gets no implicit access.
    #[test]
    fn test_cop0_requires_kernel_or_cu0() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_cop0_requires_kernel_or_cu0_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_cop0_requires_kernel_or_cu0_inner() {
        use crate::mips_tlb::MipsTlb;
        use crate::mips_core::{STATUS_ERL, STATUS_EXL, STATUS_KSU_MASK,
                               STATUS_KSU_SHIFT, KSU_USER, STATUS_CU0, PrivilegeMode};

        let (mut exec, _mem) = create_executor_with_tlb(MipsTlb::default());

        // Genuine user mode, CU0 clear.
        let user_status = (exec.core.cp0_status & !STATUS_KSU_MASK & !STATUS_EXL
                           & !STATUS_ERL & !STATUS_CU0)
            | ((KSU_USER as u32) << STATUS_KSU_SHIFT);
        exec.set_cp0_status(user_status);
        assert!(matches!(exec.core.get_privilege_mode(), PrivilegeMode::User),
                "setup: should be in user mode with CU0 clear");

        // MTC0 $8 -> Status(12): the privilege escalation this gate exists to stop.
        // Load a would-be kernel Status into $8 so a successful write is obvious.
        let kernel_status = user_status & !STATUS_KSU_MASK; // KSU=0 == kernel
        exec.core.write_gpr(8, kernel_status as u64);
        let mtc0_status = (OP_COP0 << 26) | (0x04 << 21) | (8 << 16) | (12 << 11);

        let status_before = exec.core.cp0_status;
        let s = exec.exec(mtc0_status);
        assert!(s & EXEC_IS_EXCEPTION != 0,
                "MTC0 from user mode without CU0 must raise an exception");
        assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_CPU,
                   "must be Coprocessor Unusable (EXC_CPU)");
        assert_eq!((exec.core.cp0_cause & crate::mips_core::CAUSE_CE_MASK)
                       >> crate::mips_core::CAUSE_CE_SHIFT,
                   0, "Cause.CE must name coprocessor 0");
        // The escalation must not have happened. Exception delivery sets EXL, so
        // compare only the field the instruction tried to write: KSU.
        assert_eq!(exec.core.cp0_status & STATUS_KSU_MASK,
                   status_before & STATUS_KSU_MASK,
                   "the refused MTC0 must not have changed KSU — a user process \
                    must not be able to write itself into kernel mode");

        // Same instruction, now with CU0 granted: it must be allowed through.
        let (mut exec2, _mem2) = create_executor_with_tlb(MipsTlb::default());
        let user_cu0 = (exec2.core.cp0_status & !STATUS_KSU_MASK & !STATUS_EXL & !STATUS_ERL)
            | ((KSU_USER as u32) << STATUS_KSU_SHIFT) | STATUS_CU0;
        exec2.set_cp0_status(user_cu0);
        assert!(matches!(exec2.core.get_privilege_mode(), PrivilegeMode::User),
                "setup: user mode, but with CU0 set");
        exec2.core.write_gpr(8, (user_cu0 | (1 << 3)) as u64); // any distinguishable value
        let s2 = exec2.exec(mtc0_status);
        assert_eq!(s2 & EXEC_IS_EXCEPTION, 0,
                   "with CU0 set, CP0 access from user mode must be permitted");
    }

    /// A soft reset taken while the guest is in user mode must still be able to
    /// fetch the reset vector.
    ///
    /// `core.reset(true)` rewrites cp0_status to BEV|ERL|SR and points PC at
    /// 0xBFC00000 (KSEG1) by direct field write. Without a resync the user
    /// translator stays installed and the reset vector fetch takes a spurious ADEL.
    /// Unlike the ERET/exception cases this one is reachable in principle today —
    /// it survives only because IRIX takes soft resets from kernel mode.
    #[test]
    fn test_soft_reset_from_user_fetches_reset_vector() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_soft_reset_from_user_fetches_reset_vector_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_soft_reset_from_user_fetches_reset_vector_inner() {
        use crate::mips_tlb::{MipsTlb, AccessType};
        use crate::mips_core::{STATUS_ERL, STATUS_EXL, STATUS_KSU_MASK,
                               STATUS_KSU_SHIFT, KSU_USER, PrivilegeMode};

        let (mut exec, _mem) = create_executor_with_tlb(MipsTlb::default());

        let user_status = (exec.core.cp0_status & !STATUS_KSU_MASK & !STATUS_EXL & !STATUS_ERL)
            | ((KSU_USER as u32) << STATUS_KSU_SHIFT);
        exec.set_cp0_status(user_status);
        assert!(matches!(exec.core.get_privilege_mode(), PrivilegeMode::User),
                "setup: should be in user mode when the reset arrives");

        // Drive the real soft-reset path in step()'s preamble rather than calling
        // core.reset(true) by hand, so the macro expansion under test is the one that
        // actually runs. Bit 63 is SOFT_RESET_BIT, the same bit MipsCpu::signal sets.
        exec.core.hot.interrupts.fetch_or(1u64 << 63, std::sync::atomic::Ordering::SeqCst);
        let status = exec.step_int();
        assert_eq!(status, crate::mips_exec::EXEC_RETRY,
                   "a soft reset retires no instruction, so it must report EXEC_RETRY");

        assert_eq!(exec.core.pc, 0xFFFFFFFF_BFC00000,
                   "soft reset must land on the KSEG1 reset vector");

        // The reset vector must be fetchable. reset() sets ERL, which forces Kernel,
        // so a correctly resynced executor holds the kernel translator here.
        let reset_vector = exec.core.pc;
        let probe = (exec.translate_fn)(&mut exec, reset_vector, AccessType::Fetch);
        assert!(!probe.is_exception(),
                "the reset vector must be fetchable after a soft reset from user mode; \
                 it was not, so the pre-reset user translate_fn survived the reset");
    }

    #[test]
    fn test_branch_likely_taken() {
        let (mut exec, _) = create_executor();

        // Test BEQL (Branch on Equal Likely) - TAKEN
        exec.core.pc = 0x1000;
        exec.core.write_gpr(1, 42);
        exec.core.write_gpr(2, 42);

        // BEQL r1, r2, offset=4 (branch to 0x1000 + 4 + 4*4 = 0x1014)
        let beql_instr = make_i(OP_BEQL, 1, 2, 4);
        { let _s = exec.exec(beql_instr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x1014 ); };

        // PC should be at 0x1004 (delay slot)
        assert_eq!(exec.core.pc, 0x1004);

        // Now execute a NOP in the delay slot
        let nop = make_r(0, 0, 0, 0, 0, 0);
        assert_eq!(exec.exec(nop), EXEC_COMPLETE);

        // After delay slot, PC should be at target
        assert_eq!(exec.core.pc, 0x1014);

        // Test BNEL (Branch on Not Equal Likely) - TAKEN
        exec.core.pc = 0x2000;
        exec.core.write_gpr(1, 42);
        exec.core.write_gpr(2, 100);

        // BNEL r1, r2, offset=8
        let bnel_instr = make_i(OP_BNEL, 1, 2, 8);
        { let _s = exec.exec(bnel_instr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x2024 ); };

        // Execute delay slot NOP
        assert_eq!(exec.exec(nop), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x2024);

        // Test BLEZL (Branch on Less than or Equal to Zero Likely) - TAKEN
        exec.core.pc = 0x3000;
        exec.core.write_gpr(1, 0);

        let blezl_instr = make_i(OP_BLEZL, 1, 0, 2);
        { let _s = exec.exec(blezl_instr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x300C ); };

        assert_eq!(exec.exec(nop), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x300C);

        // Test BGTZL (Branch on Greater Than Zero Likely) - TAKEN
        exec.core.pc = 0x4000;
        exec.core.write_gpr(1, 100);

        let bgtzl_instr = make_i(OP_BGTZL, 1, 0, 2);
        { let _s = exec.exec(bgtzl_instr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x400C ); };

        assert_eq!(exec.exec(nop), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x400C);
    }

    #[test]
    fn test_branch_likely_not_taken() {
        let (mut exec, _) = create_executor();

        // Test BEQL (Branch on Equal Likely) - NOT TAKEN
        // The key test: delay slot should be NULLIFIED (not executed)
        exec.core.pc = 0x1000;
        exec.core.write_gpr(1, 42);
        exec.core.write_gpr(2, 100);
        exec.core.write_gpr(3, 0);  // r3 = 0

        // BEQL r1, r2, offset=4 (won't branch because r1 != r2)
        let beql_instr = make_i(OP_BEQL, 1, 2, 4);
        assert_eq!(exec.exec(beql_instr), EXEC_COMPLETE);

        // PC should skip both the branch instruction AND the delay slot (PC + 8)
        assert_eq!(exec.core.pc, 0x1008);

        // Verify that if we had an instruction in the delay slot that modifies r3,
        // it would NOT execute. Let's test this by setting up the scenario again:
        exec.core.pc = 0x2000;
        exec.core.write_gpr(1, 42);
        exec.core.write_gpr(2, 100);
        exec.core.write_gpr(3, 0);  // r3 = 0

        // BNEL r1, r2, offset=4 (won't branch because we'll make them equal)
        exec.core.write_gpr(1, 42);
        exec.core.write_gpr(2, 42);
        let bnel_instr = make_i(OP_BNEL, 1, 2, 4);
        assert_eq!(exec.exec(bnel_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x2008);

        // Test BLEZL - NOT TAKEN
        exec.core.pc = 0x3000;
        exec.core.write_gpr(1, 100);  // positive value

        let blezl_instr = make_i(OP_BLEZL, 1, 0, 2);
        assert_eq!(exec.exec(blezl_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x3008);

        // Test BGTZL - NOT TAKEN
        exec.core.pc = 0x4000;
        exec.core.write_gpr(1, 0);  // zero

        let bgtzl_instr = make_i(OP_BGTZL, 1, 0, 2);
        assert_eq!(exec.exec(bgtzl_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x4008);

        // Test BGTZL with negative - NOT TAKEN
        exec.core.pc = 0x5000;
        exec.core.write_gpr(1, -10i64 as u64);

        let bgtzl_instr = make_i(OP_BGTZL, 1, 0, 2);
        assert_eq!(exec.exec(bgtzl_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x5008);
    }

    #[test]
    fn test_branch_likely_regimm() {
        let (mut exec, _) = create_executor();

        // Test BLTZL (Branch on Less Than Zero Likely) - TAKEN
        exec.core.pc = 0x1000;
        exec.core.write_gpr(1, -10i64 as u64);

        let bltzl_instr = make_i(OP_REGIMM, 1, RT_BLTZL, 4);
        { let _s = exec.exec(bltzl_instr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x1014 ); };

        let nop = make_r(0, 0, 0, 0, 0, 0);
        assert_eq!(exec.exec(nop), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x1014);

        // Test BLTZL - NOT TAKEN
        exec.core.pc = 0x2000;
        exec.core.write_gpr(1, 100);

        let bltzl_instr = make_i(OP_REGIMM, 1, RT_BLTZL, 4);
        assert_eq!(exec.exec(bltzl_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x2008);

        // Test BGEZL (Branch on Greater Than or Equal to Zero Likely) - TAKEN
        exec.core.pc = 0x3000;
        exec.core.write_gpr(1, 0);

        let bgezl_instr = make_i(OP_REGIMM, 1, RT_BGEZL, 4);
        { let _s = exec.exec(bgezl_instr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x3014 ); };

        assert_eq!(exec.exec(nop), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x3014);

        // Test BGEZL - NOT TAKEN
        exec.core.pc = 0x4000;
        exec.core.write_gpr(1, -10i64 as u64);

        let bgezl_instr = make_i(OP_REGIMM, 1, RT_BGEZL, 4);
        assert_eq!(exec.exec(bgezl_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x4008);

        // Test BLTZALL (Branch on Less Than Zero And Link Likely) - TAKEN
        exec.core.pc = 0x5000;
        exec.core.write_gpr(1, -10i64 as u64);
        exec.core.write_gpr(31, 0);

        let bltzall_instr = make_i(OP_REGIMM, 1, RT_BLTZALL, 4);
        { let _s = exec.exec(bltzall_instr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x5014 ); };
        assert_eq!(exec.core.read_gpr(31), 0x5008);  // Return address saved

        assert_eq!(exec.exec(nop), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x5014);

        // Test BGEZALL (Branch on Greater Than or Equal to Zero And Link Likely) - NOT TAKEN
        exec.core.pc = 0x6000;
        exec.core.write_gpr(1, -10i64 as u64);
        exec.core.write_gpr(31, 0);

        let bgezall_instr = make_i(OP_REGIMM, 1, RT_BGEZALL, 4);
        assert_eq!(exec.exec(bgezall_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(31), 0x6008);  // Return address still saved even though not taken
        assert_eq!(exec.core.pc, 0x6008);
    }

    #[test]
    fn test_unaligned_word_load_store() {
        let (mut exec, mem) = create_executor();

        // Set up 64-bit kernel mode
        exec.core.cp0_status |= STATUS_KX;
        exec.core.pc = 0xFFFFFFFF_A0001000;

        // Set up test data in memory at address 0x1000-0x1007
        // Memory layout (big-endian):
        // 0x1000: 0x11
        // 0x1001: 0x22
        // 0x1002: 0x33
        // 0x1003: 0x44
        // 0x1004: 0x55
        // 0x1005: 0x66
        // 0x1006: 0x77
        // 0x1007: 0x88
        mem.set_word(0x1000, 0x11223344);
        mem.set_word(0x1004, 0x55667788);

        // Test LWL and LWR to load unaligned word at 0x1001-0x1004
        // Expected result: 0x22334455

        // Initialize rt with pattern
        exec.core.write_gpr(2, 0xDEADBEEF);

        // LWL $2, 0x1001($0)  - loads bytes 0x22, 0x33, 0x44
        let lwl_instr = make_i(OP_LWL, 0, 2, 0x1001);
        assert_eq!(exec.exec(lwl_instr), EXEC_COMPLETE);
        // After LWL from offset 1: loads 3 bytes, result should be 0x223344EF
        assert_eq!(exec.core.read_gpr(2) as u32, 0x223344EF);

        // LWR $2, 0x1004($0)  - loads byte 0x55
        let lwr_instr = make_i(OP_LWR, 0, 2, 0x1004);
        assert_eq!(exec.exec(lwr_instr), EXEC_COMPLETE);
        // After LWR from offset 0: loads 1 byte, result should be 0x22334455
        assert_eq!(exec.core.read_gpr(2) as u32, 0x22334455);

        // Test SWL and SWR to store unaligned word
        // Store 0xAABBCCDD at 0x1009-0x100C

        exec.core.write_gpr(3, 0xAABBCCDD);

        // SWL $3, 0x1009($0)  - stores 0xAA, 0xBB, 0xCC
        let swl_instr = make_i(OP_SWL, 0, 3, 0x1009);
        assert_eq!(exec.exec(swl_instr), EXEC_COMPLETE);

        // SWR $3, 0x100C($0)  - stores 0xDD
        let swr_instr = make_i(OP_SWR, 0, 3, 0x100C);
        assert_eq!(exec.exec(swr_instr), EXEC_COMPLETE);

        // Verify the stored data
        assert_eq!(mem.get_byte(0x1009), 0xAA);
        assert_eq!(mem.get_byte(0x100A), 0xBB);
        assert_eq!(mem.get_byte(0x100B), 0xCC);
        assert_eq!(mem.get_byte(0x100C), 0xDD);
    }

    #[test]
    fn test_unaligned_word_all_offsets() {
        let (mut exec, mem) = create_executor();

        exec.core.cp0_status |= STATUS_KX;
        exec.core.pc = 0xFFFFFFFF_A0001000;

        // Test all 4 byte offsets for word unaligned access
        mem.set_word(0x2000, 0x11223344);
        mem.set_word(0x2004, 0x55667788);

        // Offset 0: LWL loads all 4 bytes
        exec.core.write_gpr(4, 0x00000000);
        let lwl = make_i(OP_LWL, 0, 4, 0x2000);
        exec.exec(lwl);
        assert_eq!(exec.core.read_gpr(4) as u32, 0x11223344);

        // Offset 1: LWL loads 3 bytes
        exec.core.write_gpr(4, 0x000000FF);
        let lwl = make_i(OP_LWL, 0, 4, 0x2001);
        exec.exec(lwl);
        assert_eq!(exec.core.read_gpr(4) as u32, 0x223344FF);

        // Offset 2: LWL loads 2 bytes
        exec.core.write_gpr(4, 0x0000FFFF);
        let lwl = make_i(OP_LWL, 0, 4, 0x2002);
        exec.exec(lwl);
        assert_eq!(exec.core.read_gpr(4) as u32, 0x3344FFFF);

        // Offset 3: LWL loads 1 byte
        exec.core.write_gpr(4, 0x00FFFFFF);
        let lwl = make_i(OP_LWL, 0, 4, 0x2003);
        exec.exec(lwl);
        assert_eq!(exec.core.read_gpr(4) as u32, 0x44FFFFFF);

        // Offset 0: LWR loads 1 byte
        exec.core.write_gpr(4, 0xFFFFFF00);
        let lwr = make_i(OP_LWR, 0, 4, 0x2000);
        exec.exec(lwr);
        assert_eq!(exec.core.read_gpr(4) as u32, 0xFFFFFF11);

        // Offset 1: LWR loads 2 bytes
        exec.core.write_gpr(4, 0xFFFF0000);
        let lwr = make_i(OP_LWR, 0, 4, 0x2001);
        exec.exec(lwr);
        assert_eq!(exec.core.read_gpr(4) as u32, 0xFFFF1122);

        // Offset 2: LWR loads 3 bytes
        exec.core.write_gpr(4, 0xFF000000);
        let lwr = make_i(OP_LWR, 0, 4, 0x2002);
        exec.exec(lwr);
        assert_eq!(exec.core.read_gpr(4) as u32, 0xFF112233);

        // Offset 3: LWR loads all 4 bytes
        exec.core.write_gpr(4, 0x00000000);
        let lwr = make_i(OP_LWR, 0, 4, 0x2003);
        exec.exec(lwr);
        assert_eq!(exec.core.read_gpr(4) as u32, 0x11223344);
    }

    #[test]
    fn test_unaligned_doubleword_load_store() {
        let (mut exec, mem) = create_executor();

        // Set up 64-bit kernel mode
        exec.core.cp0_status |= STATUS_KX;
        exec.core.pc = 0xFFFFFFFF_A0001000;

        // Set up test data in memory
        mem.set_double(0x3000, 0x1122334455667788);
        mem.set_double(0x3008, 0x99AABBCCDDEEFF00);

        // Test LDL and LDR to load unaligned doubleword at 0x3003-0x300A
        // LDL at 0x3003 (offset 3): loads from byte 3-7 (5 bytes: 0x44,0x55,0x66,0x77,0x88)
        // LDR at 0x300A (offset 2): loads from byte 0-2 (3 bytes: 0x99,0xAA,0xBB)
        // Combined result: 0x44556677_8899AABB

        exec.core.write_gpr(5, 0xFFFFFFFF_FFFFFFFF);

        // LDL $5, 0x3003($0)  - loads 5 bytes from offset 3
        let ldl_instr = make_i(OP_LDL, 0, 5, 0x3003);
        assert_eq!(exec.exec(ldl_instr), EXEC_COMPLETE);
        // After LDL: upper 5 bytes loaded, lower 3 preserved
        assert_eq!(exec.core.read_gpr(5), 0x44556677_88FFFFFF);

        // LDR $5, 0x300A($0)  - loads 3 bytes from offset 2
        let ldr_instr = make_i(OP_LDR, 0, 5, 0x300A);
        assert_eq!(exec.exec(ldr_instr), EXEC_COMPLETE);
        // After LDR: upper 5 bytes preserved, lower 3 loaded
        assert_eq!(exec.core.read_gpr(5), 0x44556677_8899AABB);

        // Test SDL and SDR to store unaligned doubleword
        // Value: 0xFEDCBA9876543210
        // SDL at 0x3013 (aligned 0x3010, offset 3): stores upper portion (5 bytes: FE,DC,BA,98,76)
        // SDR at 0x301A (aligned 0x3018, offset 2): stores lower portion (3 bytes: 54,32,10)
        exec.core.write_gpr(6, 0xFEDCBA98_76543210);

        // SDL $6, 0x3013($0)  - stores 5 bytes at offset 3 of doubleword 0x3010
        let sdl_instr = make_i(OP_SDL, 0, 6, 0x3013);
        assert_eq!(exec.exec(sdl_instr), EXEC_COMPLETE);

        // SDR $6, 0x301A($0)  - stores 3 bytes at offset 2 of doubleword 0x3018
        let sdr_instr = make_i(OP_SDR, 0, 6, 0x301A);
        assert_eq!(exec.exec(sdr_instr), EXEC_COMPLETE);

        // Verify the stored data
        // SDL at 0x3013-0x3017: FE, DC, BA, 98, 76
        assert_eq!(mem.get_byte(0x3013), 0xFE);
        assert_eq!(mem.get_byte(0x3014), 0xDC);
        assert_eq!(mem.get_byte(0x3015), 0xBA);
        assert_eq!(mem.get_byte(0x3016), 0x98);
        assert_eq!(mem.get_byte(0x3017), 0x76);
        // SDR at 0x3018-0x301A: 54, 32, 10
        assert_eq!(mem.get_byte(0x3018), 0x54);
        assert_eq!(mem.get_byte(0x3019), 0x32);
        assert_eq!(mem.get_byte(0x301A), 0x10);
    }

    #[test]
    fn test_unaligned_complete_word_sequence() {
        // Test a complete unaligned word load using LWL followed by LWR
        let (mut exec, mem) = create_executor();

        exec.core.cp0_status |= STATUS_KX;
        exec.core.pc = 0xFFFFFFFF_A0001000;

        // Place test value 0x12345678 at unaligned address 0x4001
        mem.set_word(0x4000, 0xAA123456);
        mem.set_word(0x4004, 0x78BBBBBB);

        // Load word at 0x4001 using LWL + LWR
        exec.core.write_gpr(7, 0);

        let lwl = make_i(OP_LWL, 0, 7, 0x4001);
        exec.exec(lwl);

        let lwr = make_i(OP_LWR, 0, 7, 0x4004);
        exec.exec(lwr);

        assert_eq!(exec.core.read_gpr(7) as u32, 0x12345678);

        // Store word 0xABCDEF01 at unaligned address 0x5002 using SWL + SWR
        exec.core.write_gpr(8, 0xABCDEF01);

        let swl = make_i(OP_SWL, 0, 8, 0x5002);
        exec.exec(swl);

        let swr = make_i(OP_SWR, 0, 8, 0x5005);
        exec.exec(swr);

        // Verify stored bytes
        assert_eq!(mem.get_byte(0x5002), 0xAB);
        assert_eq!(mem.get_byte(0x5003), 0xCD);
        assert_eq!(mem.get_byte(0x5004), 0xEF);
        assert_eq!(mem.get_byte(0x5005), 0x01);
    }

    #[test]
    fn test_variable_shifts() {
        let (mut exec, _) = create_executor();

        // Test SLLV (Shift Left Logical Variable)
        exec.core.write_gpr(1, 4);  // Shift amount in rs
        exec.core.write_gpr(2, 0x1); // Value to shift in rt
        let sllv_instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_SLLV);
        assert_eq!(exec.exec(sllv_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0x10); // 0x1 << 4 = 0x10

        // Test SLLV with shift amount > 31 (should use only low 5 bits)
        exec.core.write_gpr(1, 36);  // 36 & 0x1F = 4
        exec.core.write_gpr(2, 0x1);
        assert_eq!(exec.exec(sllv_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0x10); // Still shifts by 4

        // Test SRLV (Shift Right Logical Variable)
        exec.core.write_gpr(1, 4);  // Shift amount
        exec.core.write_gpr(2, 0x80000000); // Value with high bit set
        let srlv_instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_SRLV);
        assert_eq!(exec.exec(srlv_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3) as u32, 0x08000000); // Logical shift fills with 0

        // Test SRAV (Shift Right Arithmetic Variable)
        exec.core.write_gpr(1, 4);  // Shift amount
        exec.core.write_gpr(2, 0xFFFFFFF0); // Negative value in 32-bit
        let srav_instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_SRAV);
        assert_eq!(exec.exec(srav_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3) as i32, -1); // Arithmetic shift preserves sign
    }

    #[test]
    fn test_hi_lo_moves() {
        let (mut exec, _) = create_executor();

        // Test MTHI (Move To HI)
        exec.core.write_gpr(1, 0x12345678_9ABCDEF0);
        let mthi_instr = make_r(OP_SPECIAL, 1, 0, 0, 0, FUNCT_MTHI);
        assert_eq!(exec.exec(mthi_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.hi, 0x12345678_9ABCDEF0);

        // Test MFHI (Move From HI)
        exec.core.write_gpr(2, 0);
        let mfhi_instr = make_r(OP_SPECIAL, 0, 0, 2, 0, FUNCT_MFHI);
        assert_eq!(exec.exec(mfhi_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0x12345678_9ABCDEF0);

        // Test MTLO (Move To LO)
        exec.core.write_gpr(3, 0xFEDCBA98_76543210);
        let mtlo_instr = make_r(OP_SPECIAL, 3, 0, 0, 0, FUNCT_MTLO);
        assert_eq!(exec.exec(mtlo_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.lo, 0xFEDCBA98_76543210);

        // Test MFLO (Move From LO)
        exec.core.write_gpr(4, 0);
        let mflo_instr = make_r(OP_SPECIAL, 0, 0, 4, 0, FUNCT_MFLO);
        assert_eq!(exec.exec(mflo_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(4), 0xFEDCBA98_76543210);
    }

    #[test]
    fn test_multiplication() {
        let (mut exec, _) = create_executor();

        // Test MULT (Multiply Signed)
        // Positive * Positive
        exec.core.write_gpr(1, 1000);  // 1000
        exec.core.write_gpr(2, 2000);  // 2000
        let mult_instr = make_r(OP_SPECIAL, 1, 2, 0, 0, FUNCT_MULT);
        assert_eq!(exec.exec(mult_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.lo, 2000000); // Result = 2,000,000
        assert_eq!(exec.core.hi, 0);

        // Negative * Positive
        exec.core.write_gpr(1, 0xFFFFFFFF_FFFFFC18); // -1000 in 64-bit
        exec.core.write_gpr(2, 2000);
        assert_eq!(exec.exec(mult_instr), EXEC_COMPLETE);
        let result = (exec.core.hi as i64) << 32 | (exec.core.lo as u32 as u64) as i64;
        assert_eq!(result, -2000000);

        // Large positive multiplication that overflows 32-bit
        exec.core.write_gpr(1, 0x10000);  // 65536
        exec.core.write_gpr(2, 0x10000);  // 65536
        assert_eq!(exec.exec(mult_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.lo, 0);  // Low 32 bits
        assert_eq!(exec.core.hi as u32, 1);  // High 32 bits

        // Test MULTU (Multiply Unsigned)
        exec.core.write_gpr(1, 0xFFFFFFFF); // Max unsigned 32-bit value
        exec.core.write_gpr(2, 2);
        let multu_instr = make_r(OP_SPECIAL, 1, 2, 0, 0, FUNCT_MULTU);
        assert_eq!(exec.exec(multu_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.lo as u32, 0xFFFFFFFE); // Low 32 bits
        assert_eq!(exec.core.hi as u32, 1); // High 32 bits
    }

    #[test]
    fn test_division() {
        let (mut exec, _) = create_executor();

        // Test DIV (Divide Signed)
        exec.core.write_gpr(1, 100);  // Dividend
        exec.core.write_gpr(2, 7);    // Divisor
        let div_instr = make_r(OP_SPECIAL, 1, 2, 0, 0, FUNCT_DIV);
        assert_eq!(exec.exec(div_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.lo as i32, 14); // Quotient: 100 / 7 = 14
        assert_eq!(exec.core.hi as i32, 2);  // Remainder: 100 % 7 = 2

        // Test negative dividend
        exec.core.write_gpr(1, 0xFFFFFFFF_FFFFFF9C); // -100 in 64-bit
        exec.core.write_gpr(2, 7);
        assert_eq!(exec.exec(div_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.lo as i32, -14); // Quotient: -100 / 7 = -14
        assert_eq!(exec.core.hi as i32, -2);  // Remainder: -100 % 7 = -2

        // Test division by zero (should not crash)
        exec.core.write_gpr(1, 100);
        exec.core.write_gpr(2, 0);
        let old_hi = exec.core.hi;
        let old_lo = exec.core.lo;
        assert_eq!(exec.exec(div_instr), EXEC_COMPLETE);
        // HI and LO should be unchanged on division by zero
        assert_eq!(exec.core.hi, old_hi);
        assert_eq!(exec.core.lo, old_lo);

        // Test DIVU (Divide Unsigned)
        exec.core.write_gpr(1, 0xFFFFFFFF); // Max unsigned 32-bit value
        exec.core.write_gpr(2, 2);
        let divu_instr = make_r(OP_SPECIAL, 1, 2, 0, 0, FUNCT_DIVU);
        assert_eq!(exec.exec(divu_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.lo as u32, 0x7FFFFFFF); // Quotient
        assert_eq!(exec.core.hi as u32, 1);          // Remainder

        // Test DIVU division by zero
        exec.core.write_gpr(1, 100);
        exec.core.write_gpr(2, 0);
        let old_hi = exec.core.hi;
        let old_lo = exec.core.lo;
        assert_eq!(exec.exec(divu_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.hi, old_hi);
        assert_eq!(exec.core.lo, old_lo);
    }

    #[test]
    fn test_mult_div_integration() {
        // Test a complete multiply-divide sequence with HI/LO access
        let (mut exec, _) = create_executor();

        // Multiply two numbers
        exec.core.write_gpr(1, 123);
        exec.core.write_gpr(2, 456);
        let mult_instr = make_r(OP_SPECIAL, 1, 2, 0, 0, FUNCT_MULT);
        assert_eq!(exec.exec(mult_instr), EXEC_COMPLETE);

        // Read result from LO (low 32 bits of product)
        exec.core.write_gpr(5, 0);
        let mflo_instr = make_r(OP_SPECIAL, 0, 0, 5, 0, FUNCT_MFLO);
        assert_eq!(exec.exec(mflo_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(5), 123 * 456);

        // Read HI (high 32 bits, should be 0 for this small product)
        exec.core.write_gpr(6, 0);
        let mfhi_instr = make_r(OP_SPECIAL, 0, 0, 6, 0, FUNCT_MFHI);
        assert_eq!(exec.exec(mfhi_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(6), 0);

        // Now divide
        exec.core.write_gpr(3, 1000);
        exec.core.write_gpr(4, 13);
        let div_instr = make_r(OP_SPECIAL, 3, 4, 0, 0, FUNCT_DIV);
        assert_eq!(exec.exec(div_instr), EXEC_COMPLETE);

        // Read quotient from LO
        exec.core.write_gpr(7, 0);
        let mflo_instr2 = make_r(OP_SPECIAL, 0, 0, 7, 0, FUNCT_MFLO);
        assert_eq!(exec.exec(mflo_instr2), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(7) as i32, 76); // 1000 / 13 = 76

        // Read remainder from HI
        exec.core.write_gpr(8, 0);
        let mfhi_instr2 = make_r(OP_SPECIAL, 0, 0, 8, 0, FUNCT_MFHI);
        assert_eq!(exec.exec(mfhi_instr2), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(8) as i32, 12); // 1000 % 13 = 12
    }

    // ===== FPU (COP1) Tests =====

    // Helper to make FPU instructions
    fn make_cop1_move(rs: u32, rt: u32, fs: u32) -> u32 {
        // COP1 with RS field, RT (GPR), FS (FPR)
        (OP_COP1 << 26) | ((rs & 0x1F) << 21) | ((rt & 0x1F) << 16) | ((fs & 0x1F) << 11)
    }

    fn make_cop1_compute(fmt: u32, ft: u32, fs: u32, fd: u32, funct: u32) -> u32 {
        // COP1 with format (RS), FT, FS, FD, FUNCT
        (OP_COP1 << 26) | ((fmt & 0x1F) << 21) | ((ft & 0x1F) << 16) | ((fs & 0x1F) << 11) | ((fd & 0x1F) << 6) | (funct & 0x3F)
    }

    fn make_cop1_branch(cond: u32, offset: i16) -> u32 {
        // BC1F/BC1T/BC1FL/BC1TL
        (OP_COP1 << 26) | (RS_BC1 << 21) | ((cond & 0x1F) << 16) | ((offset as u16) as u32)
    }

    #[test]
    fn test_fpu_data_transfer() {
        let (mut exec, _) = create_executor();

        // Enable FPU (set CU1 bit in Status)
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Test MTC1 - Move Word To FPU
        exec.core.write_gpr(1, 0x3F800000); // 1.0 in IEEE 754 single precision
        let mtc1_instr = make_cop1_move(RS_MTC1, 1, 0);
        assert_eq!(exec.exec(mtc1_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_w(0), 0x3F800000);

        // Test MFC1 - Move Word From FPU
        exec.core.write_gpr(2, 0);
        let mfc1_instr = make_cop1_move(RS_MFC1, 2, 0);
        assert_eq!(exec.exec(mfc1_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0x3F800000);

        // Test DMTC1 - Move Doubleword To FPU (64-bit mode)
        exec.core.cp0_status |= STATUS_KX; // Enable 64-bit kernel mode
        exec.core.write_gpr(3, 0x3FF00000_00000000); // 1.0 in IEEE 754 double precision
        let dmtc1_instr = make_cop1_move(RS_DMTC1, 3, 1);
        assert_eq!(exec.exec(dmtc1_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_l(1), 0x3FF00000_00000000);

        // Test DMFC1 - Move Doubleword From FPU
        exec.core.write_gpr(4, 0);
        let dmfc1_instr = make_cop1_move(RS_DMFC1, 4, 1);
        assert_eq!(exec.exec(dmfc1_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(4), 0x3FF00000_00000000);
    }

    #[test]
    fn test_fpu_control_registers() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Test CTC1 - Move Control Word To FPU (FCSR)
        exec.core.write_gpr(1, 0x00000001); // Set rounding mode to RZ (Round toward Zero)
        let ctc1_instr = make_cop1_move(RS_CTC1, 1, 31); // Reg 31 = FCSR
        assert_eq!(exec.exec(ctc1_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.fpu_fcsr & 0x3, 0x1);

        // Test CFC1 - Move Control Word From FPU
        exec.core.write_gpr(2, 0);
        let cfc1_instr = make_cop1_move(RS_CFC1, 2, 31);
        assert_eq!(exec.exec(cfc1_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2) & 0x3, 0x1);
    }

    #[test]
    fn test_fpu_load_store() {
        let (mut exec, mem) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Test LWC1 - Load Word to FPU
        mem.set_word(0x2000, 0x40490FDB); // pi (3.14159...) in float
        exec.core.write_gpr(5, 0x2000);
        let lwc1_instr = make_i(OP_LWC1, 5, 0, 0); // ft=0 (f0)
        let pc_before = exec.core.pc;
        assert_eq!(exec.exec(lwc1_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_w(0), 0x40490FDB);
        assert_eq!(exec.core.pc, pc_before.wrapping_add(4), "LWC1 must advance PC by 4");
        // Verify it's actually pi
        let pi_val = exec.core.read_fpr_s(0);
        assert!((pi_val - 3.14159265).abs() < 0.0001);

        // Test SWC1 - Store Word from FPU
        mem.set_word(0x2004, 0);
        exec.core.write_gpr(6, 0x2004);
        let swc1_instr = make_i(OP_SWC1, 6, 0, 0);
        let pc_before = exec.core.pc;
        assert_eq!(exec.exec(swc1_instr), EXEC_COMPLETE);
        assert_eq!(mem.get_word(0x2004), 0x40490FDB);
        assert_eq!(exec.core.pc, pc_before.wrapping_add(4), "SWC1 must advance PC by 4");

        // Test LDC1 - Load Doubleword to FPU
        mem.set_double(0x3000, 0x400921FB_54442D18); // pi in double precision
        exec.core.write_gpr(7, 0x3000);
        let ldc1_instr = make_i(OP_LDC1, 7, 1, 0); // ft=1 (f1)
        let pc_before = exec.core.pc;
        assert_eq!(exec.exec(ldc1_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_l(1), 0x400921FB_54442D18);
        assert_eq!(exec.core.pc, pc_before.wrapping_add(4), "LDC1 must advance PC by 4");

        // Test SDC1 - Store Doubleword from FPU
        mem.set_double(0x3008, 0);
        exec.core.write_gpr(8, 0x3008);
        let sdc1_instr = make_i(OP_SDC1, 8, 1, 0);
        let pc_before = exec.core.pc;
        assert_eq!(exec.exec(sdc1_instr), EXEC_COMPLETE);
        assert_eq!(mem.get_double(0x3008), 0x400921FB_54442D18);
        assert_eq!(exec.core.pc, pc_before.wrapping_add(4), "SDC1 must advance PC by 4");
    }

    #[test]
    fn test_fpu_add_sub_single() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Test ADD.S - Single Precision Addition
        exec.core.write_fpr_s(1, 2.5);
        exec.core.write_fpr_s(2, 3.5);
        let add_s_instr = make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FADD);
        assert_eq!(exec.exec(add_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(0), 6.0);

        // Test SUB.S - Single Precision Subtraction
        exec.core.write_fpr_s(3, 10.0);
        exec.core.write_fpr_s(4, 4.5);
        let sub_s_instr = make_cop1_compute(RS_S, 4, 3, 5, FUNCT_FSUB);
        assert_eq!(exec.exec(sub_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(5), 5.5);
    }

    /// R4000/VR5000 manuals: a denormalized operand to a computational
    /// instruction is Unimplemented Operation (Cause.E) — the hardware never
    /// computes an answer, so the destination is left untouched. See
    /// clanker/cpu/fpu-exception-model-vs-r4400.md.
    #[test]
    fn test_fpu_denorm_operand_is_unimplemented() {
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        exec.core.write_fpr_w(1, 0x0000_0001); // smallest denormal single
        exec.core.write_fpr_s(2, 1.0);
        exec.core.write_fpr_w(0, 0x5a5a5a5a); // sentinel, must survive a trap untouched

        let add_s = make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FADD);
        let s = exec.exec(add_s);
        assert!(s & EXEC_IS_EXCEPTION != 0, "denormal operand must trap");
        assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE);
        assert_eq!(exec.core.read_fpu_control(31) & 0x0002_0000, 0x0002_0000, "Cause.E must be set");
        assert_eq!(exec.core.read_fpr_w(0), 0x5a5a5a5a, "destination must be untouched on trap");
    }

    /// Same rule for a quiet NaN operand — the surprising half of the table:
    /// an R4400/R5000 does not propagate NaN through ADD in hardware. The
    /// MIPS encoding has a quiet NaN with the fraction MSB clear.
    #[test]
    fn test_fpu_qnan_operand_is_unimplemented() {
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        exec.core.write_fpr_w(1, 0x7FA0_0000); // quiet NaN
        exec.core.write_fpr_s(2, 1.0);
        exec.core.write_fpr_w(0, 0x5a5a5a5a);

        let add_s = make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FADD);
        let s = exec.exec(add_s);
        assert!(s & EXEC_IS_EXCEPTION != 0, "qNaN operand must trap");
        assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE);
        assert_eq!(exec.core.read_fpr_w(0), 0x5a5a5a5a, "destination must be untouched on trap");
    }

    /// The default NaN an untrapped Invalid Operation delivers (0x7FBFFFFF,
    /// 0x7FF7FFFF_FFFFFFFF) is a quiet NaN in the MIPS encoding, so used as an
    /// operand it is not an Invalid Operation. It takes the quiet-NaN path
    /// (Unimplemented Operation), the same as any other quiet NaN. Under
    /// IEEE 754-2008 the fraction MSB set means quiet, which would make this
    /// pattern signalling.
    #[test]
    fn test_fpu_default_nan_operand_is_not_invalid() {
        for (is_d, nan) in [(false, 0x7FBF_FFFFu64), (true, 0x7FF7_FFFF_FFFF_FFFFu64)] {
            for funct in [FUNCT_FADD, FUNCT_FMUL, FUNCT_FDIV] {
                let (mut exec, _) = create_executor();
                exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
                exec.update_fpr_mode();

                let fmt = if is_d { RS_D } else { RS_S };
                if is_d {
                    exec.core.write_fpr_d(1, f64::from_bits(nan));
                    exec.core.write_fpr_d(2, 1.0);
                    exec.core.write_fpr_d(0, f64::from_bits(0x5a5a_5a5a_5a5a_5a5a));
                } else {
                    exec.core.write_fpr_w(1, nan as u32);
                    exec.core.write_fpr_s(2, 1.0);
                    exec.core.write_fpr_w(0, 0x5a5a_5a5a);
                }
                let s = exec.exec(make_cop1_compute(fmt, 2, 1, 0, funct));
                let fcsr = exec.core.read_fpu_control(31);
                let what = format!("is_d={is_d} funct={funct:#x}");
                assert!(s & EXEC_IS_EXCEPTION != 0, "{what}: quiet NaN operand traps");
                assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE, "{what}");
                assert_eq!(fcsr & 0x0002_0000, 0x0002_0000, "{what}: Cause.E");
                assert_eq!(fcsr & 0x0001_0000, 0, "{what}: no Cause.V");
                assert_eq!(fcsr & 0x40, 0, "{what}: no Flag.V");
            }
        }
    }

    /// A signalling NaN (fraction MSB set, MIPS encoding) operand is an
    /// Invalid Operation, not Unimplemented: untrapped it sets Cause.V and
    /// Flag.V and completes. cpu-tests `fpu/qnan_operand` measures this on an
    /// R4400 with 0x7FC00000.
    #[test]
    fn test_fpu_snan_operand_is_invalid() {
        for (is_d, nan) in [(false, 0x7FC0_0000u64), (true, 0x7FF8_0000_0000_0000u64),
                            (false, 0x7FFF_FFFFu64), (true, 0xFFF8_0000_0000_0001u64)] {
            for funct in [FUNCT_FADD, FUNCT_FMUL, FUNCT_FDIV] {
                let (mut exec, _) = create_executor();
                exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
                exec.update_fpr_mode();

                let fmt = if is_d { RS_D } else { RS_S };
                if is_d {
                    exec.core.write_fpr_d(1, f64::from_bits(nan));
                    exec.core.write_fpr_d(2, 1.0);
                } else {
                    exec.core.write_fpr_w(1, nan as u32);
                    exec.core.write_fpr_s(2, 1.0);
                }
                let s = exec.exec(make_cop1_compute(fmt, 2, 1, 0, funct));
                let fcsr = exec.core.read_fpu_control(31);
                let what = format!("is_d={is_d} nan={nan:#x} funct={funct:#x}");
                assert!(s & EXEC_IS_EXCEPTION == 0, "{what}: untrapped Invalid completes");
                assert_eq!(fcsr & 0x0001_f000, 0x0001_0000, "{what}: Cause is V alone");
                assert_eq!(fcsr & 0x7c, 0x40, "{what}: Flag is V alone");
            }
        }

        // With the Invalid enable set it traps, Cause.V, destination untouched.
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();
        exec.core.fpu_fcsr = 0x0000_0800;
        exec.core.write_fpr_w(1, 0x7FC0_0000);
        exec.core.write_fpr_s(2, 1.0);
        exec.core.write_fpr_w(0, 0x5a5a_5a5a);
        let s = exec.exec(make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FADD));
        assert!(s & EXEC_IS_EXCEPTION != 0, "enabled Invalid traps");
        assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE);
        assert_eq!(exec.core.read_fpu_control(31) & 0x0001_f000, 0x0001_0000, "Cause is V alone");
        assert_eq!(exec.core.read_fpr_w(0), 0x5a5a_5a5a, "destination untouched on trap");
    }

    /// Denormalized result, FS clear: Unimplemented Operation, destination
    /// untouched. 2^-126 * 0.5 = 2^-127, denormal in single precision.
    #[test]
    fn test_fpu_denorm_result_without_fs_is_unimplemented() {
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        exec.core.write_fpr_s(1, f32::from_bits(0x0080_0000)); // 2^-126, smallest normal
        exec.core.write_fpr_s(2, 0.5);
        exec.core.write_fpr_w(0, 0x5a5a5a5a);
        exec.core.fpu_fcsr &= !0x0100_0000; // FS clear

        let mul_s = make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FMUL);
        let s = exec.exec(mul_s);
        assert!(s & EXEC_IS_EXCEPTION != 0, "denormal result without FS must trap");
        assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE);
        assert_eq!(exec.core.read_fpu_control(31) & 0x0002_0000, 0x0002_0000, "Cause.E must be set");
        assert_eq!(exec.core.read_fpr_w(0), 0x5a5a5a5a, "destination must be untouched on trap");
    }

    /// Denormalized result, FS set, neither U nor I trap enabled: flushed to
    /// a signed zero (sign of the intermediate result) and Cause.U+I set —
    /// no trap.
    #[test]
    fn test_fpu_denorm_result_flushed_with_fs() {
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        exec.core.write_fpr_s(1, f32::from_bits(0x0080_0000)); // 2^-126
        exec.core.write_fpr_s(2, 0.5);
        exec.core.fpu_fcsr = 0x0100_0000; // FS set, no enables

        let mul_s = make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FMUL);
        assert_eq!(exec.exec(mul_s), EXEC_COMPLETE, "flush-to-zero must not trap");
        assert_eq!(exec.core.read_fpr_s(0), 0.0);
        assert!(exec.core.read_fpr_s(0).is_sign_positive());
        let fcsr = exec.core.read_fpu_control(31);
        assert_eq!(fcsr & 0x0000_3000, 0x0000_3000, "Cause.U and Cause.I must both be set");
        assert_eq!(fcsr & 0x0000_000c, 0x0000_000c, "Flag.U and Flag.I must both be set");

        // Sign of the intermediate result survives the flush.
        exec.core.write_fpr_s(1, f32::from_bits(0x8080_0000)); // -2^-126
        exec.core.fpu_fcsr = 0x0100_0000;
        assert_eq!(exec.exec(mul_s), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(0), 0.0);
        assert!(exec.core.read_fpr_s(0).is_sign_negative());
    }

    /// FS alone is not enough: with Underflow trapping enabled, the same
    /// multiply reverts to Unimplemented Operation instead of flushing.
    #[test]
    fn test_fpu_underflow_enable_forces_unimplemented() {
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        exec.core.write_fpr_s(1, f32::from_bits(0x0080_0000));
        exec.core.write_fpr_s(2, 0.5);
        exec.core.write_fpr_w(0, 0x5a5a5a5a);
        exec.core.fpu_fcsr = 0x0100_0000 | 0x0000_0100; // FS set, U enable set

        let mul_s = make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FMUL);
        let s = exec.exec(mul_s);
        assert!(s & EXEC_IS_EXCEPTION != 0, "underflow-enable must force Unimplemented, not flush");
        assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE);
        assert_eq!(exec.core.read_fpu_control(31) & 0x0002_0000, 0x0002_0000, "Cause.E must be set");
        assert_eq!(exec.core.read_fpu_control(31) & 0x0000_2000, 0, "Cause.U must NOT be set — this is E, not U");
        assert_eq!(exec.core.read_fpr_w(0), 0x5a5a5a5a, "destination must be untouched on trap");
    }

    /// Compare is explicitly exempt from the denormal-operand rule.
    #[test]
    fn test_fpu_denorm_compare_does_not_trap() {
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        exec.core.write_fpr_w(1, 0x0000_0001); // smallest denormal
        exec.core.write_fpr_s(2, 1.0);
        let c_lt_s = make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FC_LT);
        assert_eq!(exec.exec(c_lt_s), EXEC_COMPLETE, "compare must not trap on a denormal operand");
        assert!(exec.core.get_fpu_cc(0), "denorm < 1.0 must be true");
    }

    /// MOV is exempt from the denormal-operand rule too — it's a bit copy,
    /// not an arithmetic operation.
    #[test]
    fn test_fpu_denorm_move_does_not_trap() {
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        exec.core.write_fpr_w(1, 0x0000_0001);
        let mov_s = make_cop1_compute(RS_S, 0, 1, 2, FUNCT_FMOV);
        assert_eq!(exec.exec(mov_s), EXEC_COMPLETE, "MOV must not trap on a denormal operand");
        assert_eq!(exec.core.read_fpr_w(2), 0x0000_0001);
    }

    #[test]
    fn test_fpu_mul_div_single() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Test MUL.S - Single Precision Multiplication
        exec.core.write_fpr_s(1, 2.0);
        exec.core.write_fpr_s(2, 3.0);
        let mul_s_instr = make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FMUL);
        assert_eq!(exec.exec(mul_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(0), 6.0);

        // Test DIV.S - Single Precision Division
        exec.core.write_fpr_s(3, 10.0);
        exec.core.write_fpr_s(4, 4.0);
        let div_s_instr = make_cop1_compute(RS_S, 4, 3, 5, FUNCT_FDIV);
        assert_eq!(exec.exec(div_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(5), 2.5);
    }

    #[test]
    fn test_fpu_sqrt_abs_neg_single() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Test SQRT.S - Square Root
        exec.core.write_fpr_s(1, 9.0);
        let sqrt_s_instr = make_cop1_compute(RS_S, 0, 1, 0, FUNCT_FSQRT);
        assert_eq!(exec.exec(sqrt_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(0), 3.0);

        // Test ABS.S - Absolute Value
        exec.core.write_fpr_s(2, -5.5);
        let abs_s_instr = make_cop1_compute(RS_S, 0, 2, 3, FUNCT_FABS);
        assert_eq!(exec.exec(abs_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(3), 5.5);

        // Test NEG.S - Negate
        exec.core.write_fpr_s(4, 7.25);
        let neg_s_instr = make_cop1_compute(RS_S, 0, 4, 5, FUNCT_FNEG);
        assert_eq!(exec.exec(neg_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(5), -7.25);

        // Test MOV.S - Move
        exec.core.write_fpr_s(6, 42.0);
        let mov_s_instr = make_cop1_compute(RS_S, 0, 6, 7, FUNCT_FMOV);
        assert_eq!(exec.exec(mov_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(7), 42.0);
    }

    #[test]
    fn test_fpu_add_sub_double() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Test ADD.D - Double Precision Addition
        exec.core.write_fpr_d(1, 2.5);
        exec.core.write_fpr_d(2, 3.5);
        let add_d_instr = make_cop1_compute(RS_D, 2, 1, 0, FUNCT_FADD);
        assert_eq!(exec.exec(add_d_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(0), 6.0);

        // Test SUB.D - Double Precision Subtraction
        exec.core.write_fpr_d(3, 10.0);
        exec.core.write_fpr_d(4, 4.5);
        let sub_d_instr = make_cop1_compute(RS_D, 4, 3, 5, FUNCT_FSUB);
        assert_eq!(exec.exec(sub_d_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(5), 5.5);
    }

    #[test]
    fn test_fpu_mul_div_double() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Test MUL.D - Double Precision Multiplication
        exec.core.write_fpr_d(1, 2.0);
        exec.core.write_fpr_d(2, 3.0);
        let mul_d_instr = make_cop1_compute(RS_D, 2, 1, 0, FUNCT_FMUL);
        assert_eq!(exec.exec(mul_d_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(0), 6.0);

        // Test DIV.D - Double Precision Division
        exec.core.write_fpr_d(3, 10.0);
        exec.core.write_fpr_d(4, 4.0);
        let div_d_instr = make_cop1_compute(RS_D, 4, 3, 5, FUNCT_FDIV);
        assert_eq!(exec.exec(div_d_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(5), 2.5);
    }

    /// Runs one ADD/SUB/MUL/DIV with FCSR set to `fcsr` (through CTC1's own
    /// path, so the host rounding mode follows RM) and a sentinel in the
    /// destination. Returns the status, the destination bits and FCSR.
    /// Puts the host back in round-to-nearest before returning, since test
    /// threads are reused.
    fn fpu_top_case(fmt: u32, funct: u32, a: u64, b: u64, fcsr: u32) -> (crate::mips_exec::ExecStatus, u64, u32) {
        struct RestoreRounding;
        impl Drop for RestoreRounding {
            fn drop(&mut self) { crate::platform::set_fpu_mode(0); }
        }
        let _restore = RestoreRounding;
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();
        exec.core.write_fpu_control(31, fcsr);
        if fmt == RS_S {
            exec.core.write_fpr_w(1, a as u32);
            exec.core.write_fpr_w(2, b as u32);
            exec.core.write_fpr_w(0, 0x5a5a5a5a);
        } else {
            exec.core.write_fpr_l(1, a);
            exec.core.write_fpr_l(2, b);
            exec.core.write_fpr_l(0, 0x5a5a5a5a_5a5a5a5a);
        }
        let s = exec.exec(make_cop1_compute(fmt, 2, 1, 0, funct));
        let r = if fmt == RS_S { exec.core.read_fpr_w(0) as u64 } else { exec.core.read_fpr_l(0) };
        (s, r, exec.core.fpu_fcsr)
    }

    const FCSR_CAUSE_V: u32 = 0x0001_0000;
    const FCSR_CAUSE_Z: u32 = 0x0000_8000;
    const FCSR_CAUSE_OI: u32 = 0x0000_5000;
    const FCSR_FLAG_V: u32 = 0x0000_0040;
    const FCSR_FLAG_OI: u32 = 0x0000_0014;
    const FCSR_ENABLE_ALL: u32 = 0x0000_0F80;
    const FCSR_ENABLE_O: u32 = 0x0000_0200;
    const FCSR_ENABLE_V: u32 = 0x0000_0800;

    /// Invalid operations: infinity minus infinity, zero times infinity,
    /// 0/0 and infinity/infinity (VR5000 manual U11761EJ6V0UM, 9.4.2, the
    /// MIPS IV list). Untrapped, Cause.V and Flag.V are set and the result
    /// is the default quiet NaN, 0x7FBFFFFF / 0x7FF7FFFF_FFFFFFFF (MIPS64
    /// Volume I, Table 6.3, original NaN encoding). 0/0 is not a divide by
    /// zero: Z needs a finite nonzero dividend (9.4.3).
    #[test]
    fn test_fpu_invalid_operation_untrapped() {
        let si = f32::INFINITY.to_bits() as u64;
        let s0 = 0u64;
        let s1 = 1.0f32.to_bits() as u64;
        let di = f64::INFINITY.to_bits();
        let d1 = 1.0f64.to_bits();
        let cases = [
            (RS_S, FUNCT_FADD, si, (-f32::INFINITY).to_bits() as u64),
            (RS_S, FUNCT_FSUB, si, si),
            (RS_S, FUNCT_FMUL, s0, si),
            (RS_S, FUNCT_FDIV, s0, s0),
            (RS_S, FUNCT_FDIV, si, si),
            (RS_D, FUNCT_FADD, di, (-f64::INFINITY).to_bits()),
            (RS_D, FUNCT_FSUB, di, di),
            (RS_D, FUNCT_FMUL, di, 0),
            (RS_D, FUNCT_FDIV, 0, 0),
            (RS_D, FUNCT_FDIV, di, di),
        ];
        for (fmt, funct, a, b) in cases {
            let (s, r, fcsr) = fpu_top_case(fmt, funct, a, b, 0);
            assert_eq!(s, EXEC_COMPLETE, "fmt={fmt} funct={funct}");
            let want = if fmt == RS_S { 0x7FBF_FFFF } else { 0x7FF7_FFFF_FFFF_FFFF };
            assert_eq!(r, want, "default NaN, fmt={fmt} funct={funct}");
            assert_eq!(fcsr, FCSR_CAUSE_V | FCSR_FLAG_V, "fmt={fmt} funct={funct}");
        }
        // Not invalid: these stay as they were.
        let (_, r, fcsr) = fpu_top_case(RS_S, FUNCT_FDIV, s1, s0, 0);
        assert_eq!((r, fcsr), (si, FCSR_CAUSE_Z | 0x20), "1/0 is a divide by zero");
        let (_, r, fcsr) = fpu_top_case(RS_S, FUNCT_FDIV, si, s0, 0);
        assert_eq!((r, fcsr), (si, 0), "infinity/0 is an exact infinity");
        let (_, r, fcsr) = fpu_top_case(RS_D, FUNCT_FADD, di, d1, 0);
        assert_eq!((r, fcsr), (di, 0), "infinity plus a finite number is exact");
    }

    /// The default NaN an Invalid Operation delivers, fed back in as an
    /// operand, is a quiet NaN and not a second Invalid Operation. A
    /// signalling NaN operand delivers the default NaN too. Both formats.
    #[test]
    fn test_fpu_default_nan_result_reused_as_operand() {
        for (fmt, snan, one) in [
            (RS_S, 0x7FC0_0000u64, 1.0f32.to_bits() as u64),
            (RS_D, 0x7FF8_0000_0000_0000, 1.0f64.to_bits()),
        ] {
            let (s, default_nan, fcsr) = fpu_top_case(fmt, FUNCT_FADD, snan, one, 0);
            assert_eq!(s, EXEC_COMPLETE, "fmt={fmt}");
            let want = if fmt == RS_S { 0x7FBF_FFFF } else { 0x7FF7_FFFF_FFFF_FFFF };
            assert_eq!(default_nan, want, "sNaN operand delivers the default NaN, fmt={fmt}");
            assert_eq!(fcsr, FCSR_CAUSE_V | FCSR_FLAG_V, "fmt={fmt}");

            let (s, r, fcsr) = fpu_top_case(fmt, FUNCT_FADD, default_nan, one, 0);
            assert!(s & EXEC_IS_EXCEPTION != 0, "quiet NaN operand traps, fmt={fmt}");
            assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE);
            assert_eq!(fcsr, 0x0002_0000, "Cause.E alone, no Invalid, fmt={fmt}");
            let sentinel = if fmt == RS_S { 0x5a5a5a5a } else { 0x5a5a5a5a_5a5a5a5a };
            assert_eq!(r, sentinel, "destination untouched, fmt={fmt}");
        }
    }

    /// The same invalid 0/0 with every exception enabled, as a diagnostic
    /// does: Cause.V alone (not Z), a Floating-Point exception, and the
    /// result and Flag bits untouched. R10000 User's Manual v2.0, 15.4:
    /// "When a Cause bit is set and its corresponding Enable bit is also
    /// set, an exception is taken on the instruction. The result of the
    /// instruction is not stored, and the Flag bits are not changed."
    #[test]
    fn test_fpu_invalid_operation_trapped() {
        for fmt in [RS_S, RS_D] {
            let (s, r, fcsr) = fpu_top_case(fmt, FUNCT_FDIV, 0, 0, FCSR_ENABLE_ALL);
            assert!(s & EXEC_IS_EXCEPTION != 0, "fmt={fmt}");
            assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE);
            assert_eq!(fcsr, FCSR_ENABLE_ALL | FCSR_CAUSE_V, "fmt={fmt}");
            let sentinel = if fmt == RS_S { 0x5a5a5a5a } else { 0x5a5a5a5a_5a5a5a5a };
            assert_eq!(r, sentinel, "destination untouched, fmt={fmt}");
        }
    }

    /// Overflow from finite operands, all four rounding modes. VR5000 manual
    /// 9.4.4: Overflow "also sets the Inexact exception and Flag bits", and
    /// the untrapped result follows Table 9-1: RN gives a signed infinity;
    /// RZ the largest finite number with the result's sign; RP +infinity or
    /// the most negative finite number; RM the largest finite number or
    /// -infinity.
    #[test]
    fn test_fpu_overflow_result_per_rounding_mode() {
        let smax = f32::MAX.to_bits() as u64;
        let sinf = f32::INFINITY.to_bits() as u64;
        let sneg = |b: u64| b | 0x8000_0000;
        let dmax = f64::MAX.to_bits();
        let dinf = f64::INFINITY.to_bits();
        let dneg = |b: u64| b | 0x8000_0000_0000_0000;
        // (rm, positive result, negative result)
        let s_want = [(0, sinf, sneg(sinf)), (1, smax, sneg(smax)), (2, sinf, sneg(smax)), (3, smax, sneg(sinf))];
        let d_want = [(0, dinf, dneg(dinf)), (1, dmax, dneg(dmax)), (2, dinf, dneg(dmax)), (3, dmax, dneg(dinf))];
        for (rm, pos, neg) in s_want {
            for (funct, a, b, want) in [
                (FUNCT_FADD, smax, smax, pos),
                (FUNCT_FSUB, sneg(smax), smax, neg),
                (FUNCT_FMUL, smax, 2.0f32.to_bits() as u64, pos),
                (FUNCT_FDIV, sneg(smax), 0.5f32.to_bits() as u64, neg),
            ] {
                let (s, r, fcsr) = fpu_top_case(RS_S, funct, a, b, rm);
                assert_eq!(s, EXEC_COMPLETE, "rm={rm} funct={funct}");
                assert_eq!(r, want, "single rm={rm} funct={funct}");
                assert_eq!(fcsr, rm | FCSR_CAUSE_OI | FCSR_FLAG_OI, "single rm={rm} funct={funct}");
            }
        }
        for (rm, pos, neg) in d_want {
            for (funct, a, b, want) in [
                (FUNCT_FADD, dmax, dmax, pos),
                (FUNCT_FSUB, dneg(dmax), dmax, neg),
                (FUNCT_FMUL, 2.0f64.to_bits(), dmax, pos),
                (FUNCT_FDIV, dneg(dmax), 0.5f64.to_bits(), neg),
            ] {
                let (s, r, fcsr) = fpu_top_case(RS_D, funct, a, b, rm);
                assert_eq!(s, EXEC_COMPLETE, "rm={rm} funct={funct}");
                assert_eq!(r, want, "double rm={rm} funct={funct}");
                assert_eq!(fcsr, rm | FCSR_CAUSE_OI | FCSR_FLAG_OI, "double rm={rm} funct={funct}");
            }
        }
    }

    /// A largest-finite result that is not an overflow raises nothing: MAX
    /// times 1 is exact, and MAX plus 1 rounded toward zero is MAX because
    /// the exact sum is below 2^128 (2^1024 for double). Nor does a double
    /// just below MAX.
    #[test]
    fn test_fpu_largest_finite_result_is_not_overflow() {
        let smax = f32::MAX.to_bits() as u64;
        let dmax = f64::MAX.to_bits();
        for rm in 0..4 {
            let (_, r, fcsr) = fpu_top_case(RS_S, FUNCT_FMUL, smax, 1.0f32.to_bits() as u64, rm);
            assert_eq!((r, fcsr), (smax, rm), "single MAX*1 rm={rm}");
            let (_, r, fcsr) = fpu_top_case(RS_D, FUNCT_FMUL, dmax, 1.0f64.to_bits(), rm);
            assert_eq!((r, fcsr), (dmax, rm), "double MAX*1 rm={rm}");
            // Shares MAX's high word, which is all the double-precision
            // range test looks at.
            let near = 0x7FEF_FFFF_0000_0000u64;
            let (_, r, fcsr) = fpu_top_case(RS_D, FUNCT_FMUL, near, 1.0f64.to_bits(), rm);
            assert_eq!((r, fcsr), (near, rm), "double just below MAX rm={rm}");
        }
        let (_, r, fcsr) = fpu_top_case(RS_S, FUNCT_FADD, smax, 1.0f32.to_bits() as u64, 1);
        assert_eq!((r, fcsr), (smax, 1), "single MAX+1 toward zero");
        let (_, r, fcsr) = fpu_top_case(RS_D, FUNCT_FADD, dmax, 1.0f64.to_bits(), 1);
        assert_eq!((r, fcsr), (dmax, 1), "double MAX+1 toward zero");
    }

    /// Overflow with its Enable set traps with Cause.O and Cause.I (VR5000
    /// Table 9-2, "Exponent overflow O,I"), destination and Flags untouched.
    #[test]
    fn test_fpu_overflow_trapped() {
        let (s, r, fcsr) = fpu_top_case(RS_S, FUNCT_FADD, f32::MAX.to_bits() as u64, f32::MAX.to_bits() as u64, FCSR_ENABLE_O);
        assert!(s & EXEC_IS_EXCEPTION != 0);
        assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE);
        assert_eq!(fcsr, FCSR_ENABLE_O | FCSR_CAUSE_OI);
        assert_eq!(r, 0x5a5a5a5a);
        let (s, r, fcsr) = fpu_top_case(RS_D, FUNCT_FMUL, f64::MAX.to_bits(), 4.0f64.to_bits(), FCSR_ENABLE_O);
        assert!(s & EXEC_IS_EXCEPTION != 0);
        assert_eq!(fcsr, FCSR_ENABLE_O | FCSR_CAUSE_OI);
        assert_eq!(r, 0x5a5a5a5a_5a5a5a5a);
    }

    /// Runs one instruction with f1 = `a`, f2 = `b`, f4 = `c` and a sentinel
    /// in f0, the destination. Returns the status, the destination bits
    /// (read as a word when `double_result` is false) and FCSR.
    fn fpu_instr_case(instr: u32, double: bool, a: u64, b: u64, c: u64, fcsr: u32, double_result: bool) -> (crate::mips_exec::ExecStatus, u64, u32) {
        struct RestoreRounding;
        impl Drop for RestoreRounding {
            fn drop(&mut self) { crate::platform::set_fpu_mode(0); }
        }
        let _restore = RestoreRounding;
        let (mut exec, _) = create_executor_m4();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();
        exec.core.write_fpu_control(31, fcsr);
        if double {
            exec.core.write_fpr_l(1, a);
            exec.core.write_fpr_l(2, b);
            exec.core.write_fpr_l(4, c);
        } else {
            exec.core.write_fpr_w(1, a as u32);
            exec.core.write_fpr_w(2, b as u32);
            exec.core.write_fpr_w(4, c as u32);
        }
        exec.core.write_fpr_l(0, 0x5a5a5a5a_5a5a5a5a);
        let s = exec.exec(instr);
        let r = if double_result { exec.core.read_fpr_l(0) } else { exec.core.read_fpr_w(0) as u64 };
        (s, r, exec.core.fpu_fcsr)
    }

    /// Instructions whose invalid result does not come through the plain
    /// arithmetic path: SQRT and RSQRT of -1, every multiply-add on
    /// infinity times zero, and CVT.S.D of a signalling NaN (quiet bit set,
    /// the MIPS encoding). Each entry is (instruction, source is double,
    /// f1, f2, f4, result is double); f2 is zero, f4 is 1.0.
    fn fpu_invalid_producers() -> Vec<(u32, bool, u64, u64, u64, bool)> {
        let mut v = Vec::new();
        for (fmt, d) in [(RS_S, false), (RS_D, true)] {
            let (m1, inf, zero, one) = if d {
                ((-1.0f64).to_bits(), f64::INFINITY.to_bits(), 0u64, 1.0f64.to_bits())
            } else {
                ((-1.0f32).to_bits() as u64, f32::INFINITY.to_bits() as u64, 0u64, 1.0f32.to_bits() as u64)
            };
            v.push((make_cop1_compute(fmt, 0, 1, 0, FUNCT_FSQRT), d, m1, zero, one, d));
            v.push((make_cop1_compute(fmt, 0, 1, 0, FUNCT_FRSQRT), d, m1, zero, one, d));
            // fd = fs * ft op fr with fs = f1 (infinity), ft = f2 (zero), fr = f4.
            let functs = if d {
                [FUNCT_MADD_D, FUNCT_MSUB_D, FUNCT_NMADD_D, FUNCT_NMSUB_D]
            } else {
                [FUNCT_MADD_S, FUNCT_MSUB_S, FUNCT_NMADD_S, FUNCT_NMSUB_S]
            };
            for funct in functs {
                v.push((make_cop1x(4, 2, 1, 0, funct), d, inf, zero, one, d));
            }
        }
        v.push((make_cop1_compute(RS_D, 0, 1, 0, FUNCT_FCVT_S), true, 0x7FF8_0000_0000_0000, 0, 0, false));
        v
    }

    /// SQRT, RSQRT, the multiply-add family and CVT.S.D give the default
    /// quiet NaN with Cause.V and Flag.V for an invalid operation (VR5000
    /// manual U11761EJ6V0UM, 9.4.2; MIPS64 Volume I, Table 6.3), not the
    /// host's NaN, which is a signalling NaN under the MIPS encoding.
    #[test]
    fn test_fpu_invalid_unary_and_madd_untrapped() {
        for (instr, dbl, a, b, c, dbl_result) in fpu_invalid_producers() {
            let (s, r, fcsr) = fpu_instr_case(instr, dbl, a, b, c, 0, dbl_result);
            assert_eq!(s, EXEC_COMPLETE, "instr={instr:#010x}");
            let want = if dbl_result { 0x7FF7_FFFF_FFFF_FFFFu64 } else { 0x7FBF_FFFF };
            assert_eq!(r, want, "default NaN, instr={instr:#010x}");
            assert_eq!(fcsr, FCSR_CAUSE_V | FCSR_FLAG_V, "instr={instr:#010x}");
        }
    }

    /// The same operations with Enable.V set raise a Floating-Point
    /// exception with Cause.V, store nothing and leave the Flags alone
    /// (R10000 User's Manual v2.0, 15.4).
    #[test]
    fn test_fpu_invalid_unary_and_madd_trapped() {
        for (instr, dbl, a, b, c, dbl_result) in fpu_invalid_producers() {
            let (s, r, fcsr) = fpu_instr_case(instr, dbl, a, b, c, FCSR_ENABLE_V, dbl_result);
            assert!(s & EXEC_IS_EXCEPTION != 0, "instr={instr:#010x}");
            assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE, "instr={instr:#010x}");
            assert_eq!(fcsr, FCSR_ENABLE_V | FCSR_CAUSE_V, "instr={instr:#010x}");
            let sentinel = if dbl_result { 0x5a5a5a5a_5a5a5a5a } else { 0x5a5a5a5a };
            assert_eq!(r, sentinel, "destination untouched, instr={instr:#010x}");
        }
    }

    #[test]
    fn test_fpu_sqrt_abs_neg_double() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Test SQRT.D - Square Root
        exec.core.write_fpr_d(1, 16.0);
        let sqrt_d_instr = make_cop1_compute(RS_D, 0, 1, 0, FUNCT_FSQRT);
        assert_eq!(exec.exec(sqrt_d_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(0), 4.0);

        // Test ABS.D - Absolute Value
        exec.core.write_fpr_d(2, -12.75);
        let abs_d_instr = make_cop1_compute(RS_D, 0, 2, 3, FUNCT_FABS);
        assert_eq!(exec.exec(abs_d_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(3), 12.75);

        // Test NEG.D - Negate
        exec.core.write_fpr_d(4, 99.5);
        let neg_d_instr = make_cop1_compute(RS_D, 0, 4, 5, FUNCT_FNEG);
        assert_eq!(exec.exec(neg_d_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(5), -99.5);
    }

    #[test]
    fn test_fpu_conversions() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Test CVT.D.S - Single to Double
        exec.core.write_fpr_s(1, 3.14159);
        let cvt_d_s_instr = make_cop1_compute(RS_S, 0, 1, 0, FUNCT_FCVT_D);
        assert_eq!(exec.exec(cvt_d_s_instr), EXEC_COMPLETE);
        let result = exec.core.read_fpr_d(0);
        assert!((result - 3.14159).abs() < 0.00001);

        // Test CVT.S.D - Double to Single
        exec.core.write_fpr_d(2, 2.71828);
        let cvt_s_d_instr = make_cop1_compute(RS_D, 0, 2, 3, FUNCT_FCVT_S);
        assert_eq!(exec.exec(cvt_s_d_instr), EXEC_COMPLETE);
        let result = exec.core.read_fpr_s(3);
        assert!((result - 2.71828).abs() < 0.00001);

        // Test CVT.W.S - Single to Word
        exec.core.write_fpr_s(4, 42.7);
        let cvt_w_s_instr = make_cop1_compute(RS_S, 0, 4, 5, FUNCT_FCVT_W);
        assert_eq!(exec.exec(cvt_w_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_w(5) as i32, 43); // Rounds to nearest

        // Test CVT.S.W - Word to Single
        exec.core.write_fpr_w(6, 100u32);
        let cvt_s_w_instr = make_cop1_compute(RS_W, 0, 6, 7, FUNCT_FCVT_S);
        assert_eq!(exec.exec(cvt_s_w_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(7), 100.0);

        // Test CVT.D.W - Word to Double
        exec.core.write_fpr_w(8, 200u32);
        let cvt_d_w_instr = make_cop1_compute(RS_W, 0, 8, 9, FUNCT_FCVT_D);
        assert_eq!(exec.exec(cvt_d_w_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(9), 200.0);
    }

    #[test]
    fn test_fpu_rounding() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Test TRUNC.W.S - Truncate to Word
        exec.core.write_fpr_s(1, 3.9);
        let trunc_w_s_instr = make_cop1_compute(RS_S, 0, 1, 0, FUNCT_FTRUNC_W);
        assert_eq!(exec.exec(trunc_w_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_w(0) as i32, 3);

        // Test ROUND.W.S - Round to Word
        exec.core.write_fpr_s(2, 3.5);
        let round_w_s_instr = make_cop1_compute(RS_S, 0, 2, 3, FUNCT_FROUND_W);
        assert_eq!(exec.exec(round_w_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_w(3) as i32, 4);

        // Test CEIL.W.S - Ceiling to Word
        exec.core.write_fpr_s(4, 3.1);
        let ceil_w_s_instr = make_cop1_compute(RS_S, 0, 4, 5, FUNCT_FCEIL_W);
        assert_eq!(exec.exec(ceil_w_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_w(5) as i32, 4);

        // Test FLOOR.W.S - Floor to Word
        exec.core.write_fpr_s(6, 3.9);
        let floor_w_s_instr = make_cop1_compute(RS_S, 0, 6, 7, FUNCT_FFLOOR_W);
        assert_eq!(exec.exec(floor_w_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_w(7) as i32, 3);

        // Test negative values
        exec.core.write_fpr_s(8, -2.7);
        let trunc_neg_instr = make_cop1_compute(RS_S, 0, 8, 9, FUNCT_FTRUNC_W);
        assert_eq!(exec.exec(trunc_neg_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_w(9) as i32, -2); // Truncate toward zero

        exec.core.write_fpr_s(10, -2.7);
        let floor_neg_instr = make_cop1_compute(RS_S, 0, 10, 11, FUNCT_FFLOOR_W);
        assert_eq!(exec.exec(floor_neg_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_w(11) as i32, -3); // Floor toward -inf
    }

    #[test]
    fn test_fpu_comparisons() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Test C.EQ.S - Equal
        exec.core.write_fpr_s(1, 5.0);
        exec.core.write_fpr_s(2, 5.0);
        let c_eq_s_instr = make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FC_EQ);
        assert_eq!(exec.exec(c_eq_s_instr), EXEC_COMPLETE);
        assert!(exec.core.get_fpu_cc(0)); // Condition code should be true

        // Test C.EQ.S - Not Equal
        exec.core.write_fpr_s(3, 5.0);
        exec.core.write_fpr_s(4, 6.0);
        let c_eq_s_instr2 = make_cop1_compute(RS_S, 4, 3, 0, FUNCT_FC_EQ);
        assert_eq!(exec.exec(c_eq_s_instr2), EXEC_COMPLETE);
        assert!(!exec.core.get_fpu_cc(0)); // Condition code should be false

        // Test C.LT.S - Less Than
        exec.core.write_fpr_s(5, 3.0);
        exec.core.write_fpr_s(6, 7.0);
        let c_lt_s_instr = make_cop1_compute(RS_S, 6, 5, 0, FUNCT_FC_LT);
        assert_eq!(exec.exec(c_lt_s_instr), EXEC_COMPLETE);
        assert!(exec.core.get_fpu_cc(0)); // 3.0 < 7.0

        // Test C.LE.S - Less Than or Equal
        exec.core.write_fpr_s(7, 4.0);
        exec.core.write_fpr_s(8, 4.0);
        let c_le_s_instr = make_cop1_compute(RS_S, 8, 7, 0, FUNCT_FC_LE);
        assert_eq!(exec.exec(c_le_s_instr), EXEC_COMPLETE);
        assert!(exec.core.get_fpu_cc(0)); // 4.0 <= 4.0

        // Test C.OLT.D - Ordered Less Than (Double)
        exec.core.write_fpr_d(9, 1.5);
        exec.core.write_fpr_d(10, 2.5);
        let c_olt_d_instr = make_cop1_compute(RS_D, 10, 9, 0, FUNCT_FC_OLT);
        assert_eq!(exec.exec(c_olt_d_instr), EXEC_COMPLETE);
        assert!(exec.core.get_fpu_cc(0)); // 1.5 < 2.5

        // Test C.OLE.D - Ordered Less Than or Equal (Double)
        exec.core.write_fpr_d(11, 3.5);
        exec.core.write_fpr_d(12, 3.5);
        let c_ole_d_instr = make_cop1_compute(RS_D, 12, 11, 0, FUNCT_FC_OLE);
        assert_eq!(exec.exec(c_ole_d_instr), EXEC_COMPLETE);
        assert!(exec.core.get_fpu_cc(0)); // 3.5 <= 3.5
    }

    #[test]
    fn test_fpu_branches() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();
        exec.core.pc = 0x1000;

        // Set condition code to true
        exec.core.set_fpu_cc(0, true);

        // Test BC1T - Branch on FPU True (should branch)
        let bc1t_instr = make_cop1_branch(1, 4); // offset=4 -> target=0x1000+4+4*4=0x1014
        { let _s = exec.exec(bc1t_instr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x1014 ); };

        // Reset
        exec.core.pc = 0x2000;

        // Test BC1F - Branch on FPU False (should not branch, CC is true)
        let bc1f_instr = make_cop1_branch(0, 4);
        assert_eq!(exec.exec(bc1f_instr), EXEC_COMPLETE);

        // Set condition code to false
        exec.core.set_fpu_cc(0, false);
        exec.core.pc = 0x3000;

        // Test BC1F - Branch on FPU False (should branch, CC is false)
        let bc1f_instr2 = make_cop1_branch(0, 4);
        { let _s = exec.exec(bc1f_instr2); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x3014 ); };

        // Test BC1TL - Branch on FPU True Likely (should not branch and nullify)
        exec.core.set_fpu_cc(0, false);
        exec.core.pc = 0x4000;
        let bc1tl_instr = make_cop1_branch(3, 4); // bit 1 set = likely
        assert_eq!(exec.exec(bc1tl_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x4008); // PC+8 (skip delay slot)

        // Test BC1FL - Branch on FPU False Likely (should not branch and nullify)
        exec.core.set_fpu_cc(0, true);
        exec.core.pc = 0x5000;
        let bc1fl_instr = make_cop1_branch(2, 4); // bit 1 set = likely, bit 0 clear = false
        assert_eq!(exec.exec(bc1fl_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.pc, 0x5008);
    }

    #[test]
    fn test_fpu_exception_disabled() {
        let (mut exec, _) = create_executor();

        // FPU is disabled (CU1 not set)
        exec.core.cp0_status &= !STATUS_CU1;

        // Attempt MTC1 - should trigger coprocessor unusable exception
        exec.core.write_gpr(1, 0x3F800000);
        let mtc1_instr = make_cop1_move(RS_MTC1, 1, 0);
        { let _s = exec.exec(mtc1_instr); assert!(_s & EXEC_IS_EXCEPTION != 0, "Expected coprocessor unusable exception"); assert_eq!((_s >> 2) & 0x1F, crate::mips_exec::EXC_CPU); }

        // Attempt LWC1 - should also trigger exception
        exec.core.write_gpr(2, 0x1000);
        let lwc1_instr = make_i(OP_LWC1, 2, 0, 0);
        { let _s = exec.exec(lwc1_instr); assert!(_s & EXEC_IS_EXCEPTION != 0, "Expected coprocessor unusable exception"); assert_eq!((_s >> 2) & 0x1F, crate::mips_exec::EXC_CPU); }
    }

    #[test]
    fn test_fpu_long_conversions() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR | STATUS_KX; // Enable FPU and 64-bit mode
        exec.update_fpr_mode();

        // Test CVT.L.S - Single to Long
        exec.core.write_fpr_s(1, 123456.75);
        let cvt_l_s_instr = make_cop1_compute(RS_S, 0, 1, 0, FUNCT_FCVT_L);
        assert_eq!(exec.exec(cvt_l_s_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_l(0) as i64, 123457); // Rounds to nearest

        // Test CVT.L.D - Double to Long
        exec.core.write_fpr_d(2, 987654.25);
        let cvt_l_d_instr = make_cop1_compute(RS_D, 0, 2, 3, FUNCT_FCVT_L);
        assert_eq!(exec.exec(cvt_l_d_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_l(3) as i64, 987654);

        // Test CVT.S.L - Long to Single
        exec.core.write_fpr_l(4, 555555i64 as u64);
        let cvt_s_l_instr = make_cop1_compute(RS_L, 0, 4, 5, FUNCT_FCVT_S);
        assert_eq!(exec.exec(cvt_s_l_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(5), 555555.0);

        // Test CVT.D.L - Long to Double
        exec.core.write_fpr_l(6, 999999i64 as u64);
        let cvt_d_l_instr = make_cop1_compute(RS_L, 0, 6, 7, FUNCT_FCVT_D);
        assert_eq!(exec.exec(cvt_d_l_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(7), 999999.0);

        // Test TRUNC.L.D - Truncate Double to Long
        exec.core.write_fpr_d(8, 12345.99);
        let trunc_l_d_instr = make_cop1_compute(RS_D, 0, 8, 9, FUNCT_FTRUNC_L);
        assert_eq!(exec.exec(trunc_l_d_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_l(9) as i64, 12345);

        // Test with negative values
        exec.core.write_fpr_d(10, -54321.75);
        let cvt_l_d_neg_instr = make_cop1_compute(RS_D, 0, 10, 11, FUNCT_FCVT_L);
        assert_eq!(exec.exec(cvt_l_d_neg_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_l(11) as i64, -54322); // Rounds to nearest
    }

    #[test]
    fn test_fpu_nan_comparisons() {
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Create NaN value
        let nan = f32::NAN;
        exec.core.write_fpr_s(1, nan);
        exec.core.write_fpr_s(2, 5.0);

        // Test C.EQ.S with NaN - should be false
        let c_eq_s_instr = make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FC_EQ);
        assert_eq!(exec.exec(c_eq_s_instr), EXEC_COMPLETE);
        assert!(!exec.core.get_fpu_cc(0)); // NaN != anything

        // Test C.UN.S - Unordered (true if either operand is NaN)
        let c_un_s_instr = make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FC_UN);
        assert_eq!(exec.exec(c_un_s_instr), EXEC_COMPLETE);
        assert!(exec.core.get_fpu_cc(0)); // Unordered because of NaN

        // Test C.UEQ.S - Unordered or Equal
        let c_ueq_s_instr = make_cop1_compute(RS_S, 2, 1, 0, FUNCT_FC_UEQ);
        assert_eq!(exec.exec(c_ueq_s_instr), EXEC_COMPLETE);
        assert!(exec.core.get_fpu_cc(0)); // Unordered (NaN)

        // Test with double precision NaN
        let nan_d = f64::NAN;
        exec.core.write_fpr_d(3, nan_d);
        exec.core.write_fpr_d(4, 10.0);

        let c_olt_d_instr = make_cop1_compute(RS_D, 4, 3, 0, FUNCT_FC_OLT);
        assert_eq!(exec.exec(c_olt_d_instr), EXEC_COMPLETE);
        assert!(!exec.core.get_fpu_cc(0)); // OLT (ordered) is false with NaN

        let c_ult_d_instr = make_cop1_compute(RS_D, 4, 3, 0, FUNCT_FC_ULT);
        assert_eq!(exec.exec(c_ult_d_instr), EXEC_COMPLETE);
        assert!(exec.core.get_fpu_cc(0)); // ULT (unordered or less) is true with NaN
    }

    /// C.cond.fmt raises Invalid for a signalling NaN under every predicate,
    /// and for a quiet NaN only under the eight signalling predicates
    /// (cond bit 3). Cause is rewritten by every compare, ordinary operands
    /// included. The quiet and signalling encodings are the MIPS ones (the
    /// fraction MSB set means signalling); see `test_fpu_snan_operand_is_invalid`.
    #[test]
    fn test_fpu_compare_invalid_per_predicate() {
        const CAUSE: u32 = 0x0001_f000;
        const CAUSE_V: u32 = 0x0001_0000;
        const FLAG_V: u32 = 0x40;
        const FLAG_I: u32 = 0x04; // pre-set sticky flag, must survive
        const ENABLE_V: u32 = 0x800;
        const CC0: u32 = 0x0080_0000;

        // (name, fs, ft, a NaN is present, a signalling NaN is present)
        let cases_s: [(&str, f32, f32, bool, bool); 6] = [
            ("ordinary", 1.0, 2.0, false, false),
            ("qnan,ord", f32::from_bits(0x7FBF_FFFF), 1.0, true, false),
            ("ord,qnan", 1.0, f32::from_bits(0xFFBF_FFFF), true, false),
            ("snan,ord", f32::from_bits(0x7FC0_0000), 1.0, true, true),
            ("ord,snan", 1.0, f32::from_bits(0xFFC0_0001), true, true),
            ("qnan,snan", f32::from_bits(0x7FBF_FFFF), f32::from_bits(0x7FC0_0000), true, true),
        ];
        let cases_d: [(&str, f64, f64, bool, bool); 6] = [
            ("ordinary", 1.0, 2.0, false, false),
            ("qnan,ord", f64::from_bits(0x7FF7_FFFF_FFFF_FFFF), 1.0, true, false),
            ("ord,qnan", 1.0, f64::from_bits(0xFFF7_FFFF_FFFF_FFFF), true, false),
            ("snan,ord", f64::from_bits(0x7FF8_0000_0000_0000), 1.0, true, true),
            ("ord,snan", 1.0, f64::from_bits(0xFFF8_0000_0000_0001), true, true),
            ("qnan,snan", f64::from_bits(0x7FF7_FFFF_FFFF_FFFF), f64::from_bits(0x7FF8_0000_0000_0000), true, true),
        ];

        // One executor for every case: building one dominates the test's
        // time. Each case rewrites the state it reads, and the registers an
        // enabled trap writes (Status, Cause, EPC, PC) go back to their
        // starting values first.
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();
        let (status, cause, epc, pc) = (exec.core.cp0_status, exec.core.cp0_cause, exec.core.cp0_epc, exec.core.pc);

        for is_d in [false, true] {
            for i in 0..6 {
                let (name, a_nan, a_snan) = if is_d {
                    (cases_d[i].0, cases_d[i].3, cases_d[i].4)
                } else {
                    (cases_s[i].0, cases_s[i].3, cases_s[i].4)
                };
                for funct in FUNCT_FC_F..=FUNCT_FC_NGT {
                    for enable in [0, ENABLE_V] {
                        exec.core.cp0_status = status;
                        exec.core.cp0_cause = cause;
                        exec.core.cp0_epc = epc;
                        exec.core.pc = pc;
                        exec.core.in_delay_slot = false;
                        // Stale Cause everywhere, cc0 set, one sticky flag.
                        let before = CAUSE | CC0 | FLAG_I | enable;
                        exec.core.fpu_fcsr = before;
                        let (less, equal) = if is_d {
                            let (_, x, y, _, _) = cases_d[i];
                            exec.core.write_fpr_d(1, x);
                            exec.core.write_fpr_d(2, y);
                            (x < y, x == y)
                        } else {
                            let (_, x, y, _, _) = cases_s[i];
                            exec.core.write_fpr_s(1, x);
                            exec.core.write_fpr_s(2, y);
                            (x < y, x == y)
                        };
                        let fmt = if is_d { RS_D } else { RS_S };
                        let s = exec.exec(make_cop1_compute(fmt, 2, 1, 0, funct));
                        let fcsr = exec.core.read_fpu_control(31);
                        let what = format!("is_d={is_d} {name} funct={funct:#x} enable={enable:#x}");

                        let signalling_predicate = funct & 0x8 != 0;
                        let invalid = a_snan || (signalling_predicate && a_nan);
                        if invalid && enable != 0 {
                            assert!(s & EXEC_IS_EXCEPTION != 0, "{what}: enabled Invalid traps");
                            assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE, "{what}");
                            assert_eq!(fcsr & CAUSE, CAUSE_V, "{what}: Cause is V alone");
                            assert_eq!(fcsr & 0x7c, FLAG_I, "{what}: trap leaves Flags alone");
                            assert_eq!(fcsr & CC0, CC0, "{what}: trap leaves cc0 alone");
                            continue;
                        }
                        assert_eq!(s, EXEC_COMPLETE, "{what}");
                        assert_eq!(fcsr & CAUSE, if invalid { CAUSE_V } else { 0 }, "{what}: Cause");
                        assert_eq!(fcsr & 0x7c, FLAG_I | if invalid { FLAG_V } else { 0 }, "{what}: Flags");
                        assert_eq!(fcsr & ENABLE_V, enable, "{what}: Enable kept");
                        // bit0 unordered, bit1 equal, bit2 less
                        let want = ((funct & 1) != 0 && a_nan)
                            || ((funct & 2) != 0 && equal)
                            || ((funct & 4) != 0 && less);
                        assert_eq!(exec.core.get_fpu_cc(0), want, "{what}: cc0");
                    }
                }
            }
        }
    }

    #[test]
    fn test_fpu_complete_computation() {
        // Comprehensive test: (a + b) * (c - d) / e, then convert and compare
        let (mut exec, _) = create_executor();

        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Set up values: a=10, b=5, c=20, d=8, e=3
        exec.core.write_fpr_s(0, 10.0); // a
        exec.core.write_fpr_s(1, 5.0);  // b
        exec.core.write_fpr_s(2, 20.0); // c
        exec.core.write_fpr_s(3, 8.0);  // d
        exec.core.write_fpr_s(4, 3.0);  // e

        // Compute a + b -> f5
        let add_instr = make_cop1_compute(RS_S, 1, 0, 5, FUNCT_FADD);
        exec.exec(add_instr);
        assert_eq!(exec.core.read_fpr_s(5), 15.0);

        // Compute c - d -> f6
        let sub_instr = make_cop1_compute(RS_S, 3, 2, 6, FUNCT_FSUB);
        exec.exec(sub_instr);
        assert_eq!(exec.core.read_fpr_s(6), 12.0);

        // Compute f5 * f6 -> f7
        let mul_instr = make_cop1_compute(RS_S, 6, 5, 7, FUNCT_FMUL);
        exec.exec(mul_instr);
        assert_eq!(exec.core.read_fpr_s(7), 180.0);

        // Compute f7 / e -> f8
        let div_instr = make_cop1_compute(RS_S, 4, 7, 8, FUNCT_FDIV);
        exec.exec(div_instr);
        assert_eq!(exec.core.read_fpr_s(8), 60.0);

        // Convert to double precision
        let cvt_d_instr = make_cop1_compute(RS_S, 0, 8, 9, FUNCT_FCVT_D);
        exec.exec(cvt_d_instr);
        assert_eq!(exec.core.read_fpr_d(9), 60.0);

        // Convert to word
        let cvt_w_instr = make_cop1_compute(RS_S, 0, 8, 10, FUNCT_FCVT_W);
        exec.exec(cvt_w_instr);
        assert_eq!(exec.core.read_fpr_w(10) as i32, 60);

        // Compare result with 50.0 (check if 60.0 > 50.0)
        exec.core.write_fpr_s(11, 50.0);
        let cmp_instr = make_cop1_compute(RS_S, 8, 11, 0, FUNCT_FC_LT);
        exec.exec(cmp_instr);
        assert!(exec.core.get_fpu_cc(0)); // 50.0 < 60.0 is true
    }

    #[test]
    fn test_stack_pointer_operations() {
        let (mut exec, mem) = create_executor();

        // Initialize registers
        let sp = 29;
        let t0 = 8;
        let t1 = 9;
        let t2 = 10;
        let t3 = 11;
        
        // Use KSEG1 address (uncached, unmapped)
        // Must be sign-extended for 32-bit mode compatibility check
        let initial_sp = 0xFFFFFFFF_A0001000u64;
        let phys_sp = 0x1000u64;

        exec.core.write_gpr(sp, initial_sp);
        exec.core.write_gpr(t0, 0xDEADBEEF);
        exec.core.write_gpr(t1, 0xCAFEBABE);

        // 1. Allocate stack frame (8 bytes): ADDIU $sp, $sp, -8
        let alloc_instr = make_i(OP_ADDIU, sp, sp, (-8i16) as u16);
        assert_eq!(exec.exec(alloc_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(sp), initial_sp - 8);

        // 2. Store t0 at sp+4: SW $t0, 4($sp)
        let sw_t0 = make_i(OP_SW, sp, t0, 4);
        assert_eq!(exec.exec(sw_t0), EXEC_COMPLETE);

        // 3. Store t1 at sp+0: SW $t1, 0($sp)
        let sw_t1 = make_i(OP_SW, sp, t1, 0);
        assert_eq!(exec.exec(sw_t1), EXEC_COMPLETE);

        // Verify memory content (at physical address)
        assert_eq!(mem.get_word(phys_sp - 4), 0xDEADBEEF);
        assert_eq!(mem.get_word(phys_sp - 8), 0xCAFEBABE);

        // 4. Load from sp+4 into t2: LW $t2, 4($sp)
        let lw_t2 = make_i(OP_LW, sp, t2, 4);
        assert_eq!(exec.exec(lw_t2), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(t2), 0xFFFFFFFF_DEADBEEF);

        // 5. Load from sp+0 into t3: LW $t3, 0($sp)
        let lw_t3 = make_i(OP_LW, sp, t3, 0);
        assert_eq!(exec.exec(lw_t3), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(t3), 0xFFFFFFFF_CAFEBABE);

        // 6. Deallocate stack frame: ADDIU $sp, $sp, 8
        let dealloc_instr = make_i(OP_ADDIU, sp, sp, 8);
        assert_eq!(exec.exec(dealloc_instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(sp), initial_sp);
    }

    #[test]
    fn test_slt_operations() {
        let (mut exec, _) = create_executor();

        // SLT r3, r1, r2 (Signed)
        // 10 < 20 -> 1
        exec.core.write_gpr(1, 10);
        exec.core.write_gpr(2, 20);
        let instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_SLT);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 1);

        // 20 < 10 -> 0
        exec.core.write_gpr(1, 20);
        exec.core.write_gpr(2, 10);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0);

        // -10 < 10 -> 1
        exec.core.write_gpr(1, -10i64 as u64);
        exec.core.write_gpr(2, 10);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 1);

        // SLTU r3, r1, r2 (Unsigned)
        // -1 (Max Int) < 10 -> 0
        let instr_u = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_SLTU);
        exec.core.write_gpr(1, -1i64 as u64); // 0xFF...FF
        exec.core.write_gpr(2, 10);
        assert_eq!(exec.exec(instr_u), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0);

        // SLTI r2, r1, imm (Signed)
        // 10 < 20 -> 1
        exec.core.write_gpr(1, 10);
        let instr_i = make_i(OP_SLTI, 1, 2, 20);
        assert_eq!(exec.exec(instr_i), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1);

        // SLTIU r2, r1, imm (Unsigned)
        // 10 < 20 -> 1
        let instr_iu = make_i(OP_SLTIU, 1, 2, 20);
        assert_eq!(exec.exec(instr_iu), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1);
        
        // SLTIU with sign-extended immediate treated as unsigned
        // r1 = 0, imm = -1 (0xFFFF -> 0xFF...FF)
        // 0 < Max -> 1
        exec.core.write_gpr(1, 0);
        let instr_iu_neg = make_i(OP_SLTIU, 1, 2, 0xFFFF);
        assert_eq!(exec.exec(instr_iu_neg), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1);
    }

    #[test]
    fn test_extended_logic() {
        let (mut exec, _) = create_executor();

        // XOR r3, r1, r2
        exec.core.write_gpr(1, 0xF0F0F0F0);
        exec.core.write_gpr(2, 0x0F0F0F0F);
        let instr_xor = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_XOR);
        assert_eq!(exec.exec(instr_xor), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0xFFFFFFFF);

        // NOR r3, r1, r2
        // ~(0xF0... | 0x0F...) = ~0x...FFFFFFFF = 0xFFFFFFFF00000000
        let instr_nor = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_NOR);
        assert_eq!(exec.exec(instr_nor), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0xFFFFFFFF00000000);

        // XORI r2, r1, imm
        exec.core.write_gpr(1, 0xF0F0F0F0);
        let instr_xori = make_i(OP_XORI, 1, 2, 0xFFFF);
        assert_eq!(exec.exec(instr_xori), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0xF0F00F0F); // 0xF0F0F0F0 ^ 0x0000FFFF
    }

    #[test]
    fn test_srl() {
        let (mut exec, _) = create_executor();
        
        // SRL r2, r1, 4
        exec.core.write_gpr(1, 0xF0000000);
        let instr = make_r(OP_SPECIAL, 0, 1, 2, 4, FUNCT_SRL);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0x0F000000);
    }

    #[test]
    fn test_register_jumps() {
        let (mut exec, _) = create_executor();

        // JR r1
        exec.core.write_gpr(1, 0x1000);
        let instr_jr = make_r(OP_SPECIAL, 1, 0, 0, 0, FUNCT_JR);
        { let _s = exec.exec(instr_jr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x1000); }

        // JALR r1, r31 (default)
        exec.core.pc = 0x2000;
        exec.core.write_gpr(1, 0x3000);
        let instr_jalr = make_r(OP_SPECIAL, 1, 0, 31, 0, FUNCT_JALR);
        { let _s = exec.exec(instr_jalr); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x3000); assert_eq!(exec.core.read_gpr(31), 0x2008); }
    }

    #[test]
    fn test_traps() {
        let (mut exec, _) = create_executor();

        // TGE r1, r2 (Trap if r1 >= r2)
        exec.core.write_gpr(1, 10);
        exec.core.write_gpr(2, 5);
        let instr_tge = make_r(OP_SPECIAL, 1, 2, 0, 0, FUNCT_TGE);
        { let _s = exec.exec(instr_tge); assert!(_s & EXEC_IS_EXCEPTION != 0, "Expected Trap exception"); assert_eq!((_s >> 2) & 0x1F, EXC_TR); }

        // TGE r1, r2 (No trap if r1 < r2)
        exec.core.write_gpr(1, 5);
        exec.core.write_gpr(2, 10);
        assert_eq!(exec.exec(instr_tge), EXEC_COMPLETE);

        // TEQI r1, imm (Trap if r1 == imm)
        exec.core.write_gpr(1, 10);
        let instr_teqi = make_i(OP_REGIMM, 1, RT_TEQI, 10);
        { let _s = exec.exec(instr_teqi); assert!(_s & EXEC_IS_EXCEPTION != 0, "Expected Trap exception"); assert_eq!((_s >> 2) & 0x1F, EXC_TR); }
    }

    #[test]
    fn test_conditional_moves() {
        let (mut exec, _) = create_executor_m4();

        // MOVZ r3, r1, r2 (Move r1 to r3 if r2 == 0)
        exec.core.write_gpr(1, 0xDEADBEEF);
        exec.core.write_gpr(2, 0);
        exec.core.write_gpr(3, 0);
        let instr_movz = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_MOVZ);
        assert_eq!(exec.exec(instr_movz), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0xDEADBEEF);

        // MOVZ (No move if r2 != 0)
        exec.core.write_gpr(2, 1);
        exec.core.write_gpr(3, 0);
        assert_eq!(exec.exec(instr_movz), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0);

        // MOVN r3, r1, r2 (Move r1 to r3 if r2 != 0)
        exec.core.write_gpr(2, 1);
        let instr_movn = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_MOVN);
        assert_eq!(exec.exec(instr_movn), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0xDEADBEEF);
    }

    /// `ll stats` must actually count: an LL takes a reservation, a failed SC
    /// bumps `fail` and the consecutive-failure run, and a success resets the
    /// run while bumping `ok`.
    ///
    /// The `max_run` column is the point of the whole histogram — it answers
    /// "is a kernel LL/SC loop failing to make progress?", which is the shape
    /// of "processes sleep forever while everything else runs" (IRIX builds
    /// every atomic on LL/SC loops, `mutex_bitlock` on `k_flags` included).
    #[cfg(feature = "llstats")]
    #[test]
    fn test_ll_stats_counts_reservations_and_failure_runs() {
        let (mut exec, mem) = create_executor();

        let addr = 0x1000;
        mem.set_word(addr, 0x1234_5678);
        exec.core.write_gpr(1, addr as u64);

        let instr_ll = make_i(OP_LL, 1, 2, 0);
        let instr_sc = make_i(OP_SC, 1, 2, 0);

        // One LL, then an SC that succeeds.
        assert_eq!(exec.exec(instr_ll), EXEC_COMPLETE);
        let key = exec.cache.get_lladdr();
        assert_eq!(exec.exec(instr_sc), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1);
        {
            let st = *crate::mips_exec::ll_stats_lookup(&exec.ll_stats, key).expect("LL must have been recorded");
            assert_eq!(st.ll, 1);
            assert_eq!(st.ok, 1);
            assert_eq!(st.fail, 0);
            assert_eq!(st.max_run, 0, "no failures yet");
        }

        // Two SCs with no reservation: both fail, building a run of 2.
        assert_eq!(exec.exec(instr_sc), EXEC_COMPLETE);
        assert_eq!(exec.exec(instr_sc), EXEC_COMPLETE);
        {
            let st = *crate::mips_exec::ll_stats_lookup(&exec.ll_stats, key).unwrap();
            assert_eq!(st.fail, 2);
            assert_eq!(st.cur_run, 2, "consecutive failures accumulate");
            assert_eq!(st.max_run, 2, "and are remembered as the worst run");
        }

        // A fresh LL + successful SC resets the live run but keeps the max.
        assert_eq!(exec.exec(instr_ll), EXEC_COMPLETE);
        assert_eq!(exec.exec(instr_sc), EXEC_COMPLETE);
        {
            let st = *crate::mips_exec::ll_stats_lookup(&exec.ll_stats, key).unwrap();
            assert_eq!(st.ll, 2);
            assert_eq!(st.ok, 2);
            assert_eq!(st.cur_run, 0, "a success ends the run");
            assert_eq!(st.max_run, 2, "but max_run is the historical worst");
        }
    }

    /// An `LL` with no matching `SC` shows up as *unresolved* — the column
    /// `ll stats` now sorts on.
    ///
    /// This is the signature worth hunting: a thread took a reservation and
    /// then went to sleep without completing its LL/SC loop. A row with
    /// `ll == sc_ok` and no failures is a loop working perfectly, which is why
    /// sorting on `max_run` alone buried the signal behind a thousand healthy
    /// rows.
    #[cfg(feature = "llstats")]
    #[test]
    fn test_ll_stats_reports_unresolved_reservations() {
        let (mut exec, mem) = create_executor();

        let addr = 0x1000;
        mem.set_word(addr, 0x1234_5678);
        exec.core.write_gpr(1, addr as u64);

        // Two LLs, only one completed by an SC.
        let instr_ll = make_i(OP_LL, 1, 2, 0);
        let instr_sc = make_i(OP_SC, 1, 2, 0);
        assert_eq!(exec.exec(instr_ll), EXEC_COMPLETE);
        let key = exec.cache.get_lladdr();
        assert_eq!(exec.exec(instr_sc), EXEC_COMPLETE);
        assert_eq!(exec.exec(instr_ll), EXEC_COMPLETE); // abandoned

        let st = *crate::mips_exec::ll_stats_lookup(&exec.ll_stats, key).unwrap();
        assert_eq!(st.ll, 2);
        assert_eq!(st.ok, 1);
        assert_eq!(st.fail, 0);
        assert_eq!(st.ll - (st.ok + st.fail), 1,
            "one reservation was taken and never resolved by an SC");
    }

    /// `fetchverify`, interpreter half: the detector must report a cached
    /// decode that disagrees with memory, and stay silent when it agrees.
    ///
    /// Driven through `fetch_verify_interp` directly rather than by rewriting
    /// memory under a live `step_int`: the harness's `set_word` goes through a
    /// path that also refreshes the decode slot, so a memory poke does not
    /// actually produce a stale cache. What matters is the comparison itself —
    /// that a disagreement stops execution with `pc` on the offending
    /// instruction, and that agreement costs nothing.
    ///
    /// This is the class `jitv2_lockstep` cannot see: lockstep compares the JIT
    /// against the interpreter, so if both hold the same stale bytes they agree
    /// and nothing fires. Comparing against memory is the only way to catch it.
    #[cfg(feature = "fetchverify")]
    #[test]
    fn test_fetchverify_interp_catches_stale_decode() {
        // The jitv2 equivalence harness disables the detector process-wide (its
        // MockMemory legitimately holds no instruction words — see
        // `seeded_executor_over`), `cargo test` runs everything in one process,
        // and there is no ordering guarantee between them. Rather than fight
        // over a global, skip when it is off: under `--features fetchverify`
        // without jitv2 (the combination this test is really for) nothing
        // disables it and the body always runs.
        let (mut exec, mem) = create_executor();
        // Per-core flag, so no other test can turn this off underneath us —
        // which is exactly what a process-global version did (1-3 spurious
        // failures per run). See `MipsCore::fetch_verify_on`.
        exec.core.fetch_verify_on = true;

        let pc = 0xFFFF_FFFF_8000_1000u64;
        let phys = 0x1000;
        let in_memory = make_i(OP_ADDIU, 0, 1, 5);
        mem.set_word(phys, in_memory);

        let m0 = crate::mips_exec::FETCH_VERIFY_MISMATCHES
            .load(std::sync::atomic::Ordering::Relaxed);
        let c0 = crate::mips_exec::FETCH_VERIFY_CHECKS
            .load(std::sync::atomic::Ordering::Relaxed);

        // Agreement: silent, but still counted as a check.
        assert_eq!(exec.fetch_verify_interp(pc, in_memory), EXEC_COMPLETE);
        assert_eq!(
            crate::mips_exec::FETCH_VERIFY_MISMATCHES.load(std::sync::atomic::Ordering::Relaxed),
            m0, "a word matching memory must not be reported");
        assert!(crate::mips_exec::FETCH_VERIFY_CHECKS
            .load(std::sync::atomic::Ordering::Relaxed) > c0,
            "but it must count as a check — a stuck 0 means verification is off");

        // Disagreement: stop, with pc left on the offending instruction.
        let stale = make_i(OP_ADDIU, 0, 2, 9);
        assert_ne!(stale, in_memory);
        assert_eq!(exec.fetch_verify_interp(pc, stale), EXEC_BREAKPOINT,
            "a cached decode that disagrees with memory must stop, not execute");
        assert_eq!(exec.core.pc, pc, "and must leave pc on the offending instruction");
        assert!(crate::mips_exec::FETCH_VERIFY_MISMATCHES
            .load(std::sync::atomic::Ordering::Relaxed) > m0,
            "the mismatch counter must record it");
    }

    /// `SC` succeeds on the **LLbit alone**; `LLAddr` is not part of its
    /// success condition.
    ///
    /// R4000 manual: LLAddr is a diagnostic register, written by LL and
    /// readable by software. MAME's `r4000.cpp` agrees exactly — `case 0x38:
    /// // SC` tests `m_ll_active` only, and writes `m_cp0[CP0_LLAddr]` at LL
    /// time purely so the guest can read it back.
    ///
    /// This used to compare `phys_addr` against `LLAddr` and fail SC on a
    /// mismatch, which can only ever make SC fail where hardware succeeds —
    /// LLAddr is a single global register while the LLbit is the real
    /// reservation. It matters because IRIX builds every kernel atomic on
    /// LL/SC loops (`atomic_ops.h`), including the `mutex_bitlock` on
    /// `k_flags` that `kthread.h` says guards "all locking in the sync
    /// routines" — i.e. sleep and wakeup.
    #[test]
    fn test_sc_succeeds_on_llbit_alone_ignoring_lladdr() {
        let (mut exec, mem) = create_executor();

        let addr = 0x1000;
        mem.set_word(addr, 0x1234_5678);
        exec.core.write_gpr(1, addr as u64);

        let instr_ll = make_i(OP_LL, 1, 2, 0);
        assert_eq!(exec.exec(instr_ll), EXEC_COMPLETE);
        assert!(exec.cache.get_llbit());

        // Point LLAddr somewhere else entirely, leaving the LLbit set. On
        // hardware the reservation is the LLbit, so the SC must still succeed.
        exec.cache.set_lladdr(0x0BAD_BEEF);

        exec.core.write_gpr(2, 0xDEAD_BEEF);
        let instr_sc = make_i(OP_SC, 1, 2, 0);
        assert_eq!(exec.exec(instr_sc), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1,
            "SC must succeed on the LLbit alone — LLAddr is diagnostic, not a gate");
        assert_eq!(mem.get_word(addr), 0xDEAD_BEEF, "and the store must actually land");
        assert!(!exec.cache.get_llbit(), "a successful SC clears the reservation");
    }

    /// LLAddr holds PA[PA_BITS-1:4]: 32 bits on the R4400, 36 on the R10000,
    /// whose physical addresses are 40 bits wide. LL records the whole field,
    /// and a DMTC0 keeps only the bits that exist.
    #[test]
    fn lladdr_holds_the_models_physical_address_width() {
        fn check<C: crate::mips_cache_v2::CpuModel + From<Arc<dyn BusDevice>>>(want: u64) {
            let mem = Arc::new(MockMemory::new());
            let bus: Arc<dyn BusDevice> = mem.clone();
            let mut exec = MipsExecutor::<PassthroughTlb, C>::new(
                bus, PassthroughTlb::default(), &MipsCpuConfig::indy());
            disable_jitv2(&mut exec);
            assert_eq!(C::LLADDR_MASK, want);

            // DMTC0 $1, LLAddr with every bit set.
            exec.core.write_gpr(1, u64::MAX);
            assert_eq!(exec.exec((0x10 << 26) | (5 << 21) | (1 << 16) | (17 << 11)), EXEC_COMPLETE);
            assert_eq!(exec.core.read_cp0(17), want);

            // LL through uncached xkphys, from just below the top of the
            // model's physical space.
            let pa = (want << 4) & !0xFFF;
            mem.set_word(pa, 0x1234_5678);
            exec.core.cp0_status |= crate::mips_core::STATUS_KX;
            exec.resync_privilege_state();
            exec.core.write_gpr(1, 0x9000_0000_0000_0000 | pa);
            assert_eq!(exec.exec(make_i(OP_LL, 1, 2, 0)), EXEC_COMPLETE);
            assert_eq!(exec.core.read_gpr(2), 0x1234_5678);
            assert_eq!(exec.core.read_cp0(17), pa >> 4);
        }
        check::<PassthroughCache>(0xFFFF_FFFF);
        check::<crate::mips_cache_v2::R10000Cache>(0xF_FFFF_FFFF);
        check::<crate::mips_cache_shadow::R10000ShadowCache>(0xF_FFFF_FFFF);
    }

    /// A mapped uncached page's attribute (EntryLo 63:62, carried to physical
    /// bits 58:57) reaches the bus on a board that decodes them, the Origin
    /// 200 and Origin 2000 (IP27), and is folded away on the Octane (40
    /// bits), Indigo2 and O2 (32), which is what keeps those machines
    /// unchanged.
    #[test]
    fn mapped_uncached_attribute_is_folded_by_the_boards_physical_mask() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                use crate::mips_tlb::MipsTlb;
                const VA: u64 = 0x4000_0000;

                fn translate<C: CpuModel + From<Arc<dyn BusDevice>>>(
                    phys_mask: u64, alias: Option<(u64, u64, u64)>, pfn: u64,
                ) -> u64 {
                    let bus: Arc<dyn BusDevice> = Arc::new(MockMemory::new());
                    let cfg = MipsCpuConfig::for_model::<C>(Arc::new(crate::memory_map::ip22::memory_map(false)));
                    let mut exec = Box::new(MipsExecutor::<MipsTlb, C>::new(
                        bus, MipsTlb::default(), &cfg));
                    disable_jitv2(&mut exec);
                    exec.install_status_cb();
                    let dmtc0 = |exec: &mut Box<MipsExecutor<MipsTlb, C>>, rd: u32, value: u64| {
                        exec.core.write_gpr(1, value);
                        let op = (OP_COP0 << 26) | (RS_DMTC0 << 21) | (1 << 16) | (rd << 11);
                        assert_eq!(exec.exec(op), EXEC_COMPLETE);
                    };
                    let status = (exec.core.cp0_status & !crate::mips_core::STATUS_ERL) | STATUS_KX;
                    dmtc0(&mut exec, 12, status as u64);
                    dmtc0(&mut exec, 10, VA);
                    dmtc0(&mut exec, 0, 0);
                    dmtc0(&mut exec, 5, 0);
                    // C=2 (uncached), valid, dirty, attribute 1 in bits 63:62.
                    dmtc0(&mut exec, 2, (1 << 62) | (pfn << 6) | (2 << 3) | (1 << 2) | (1 << 1));
                    dmtc0(&mut exec, 3, 0);
                    assert_eq!(exec.exec((OP_COP0 << 26) | (RS_TLB << 21) | FUNCT_TLBWI), EXEC_COMPLETE);
                    exec.phys_mask = phys_mask;
                    exec.phys_alias = alias;
                    exec.debug_translate(VA).phys
                }

                type R10K = crate::mips_cache_shadow::R10000ShadowCache;
                type R14K = crate::mips_cache_shadow::R12000ShadowCache;
                const PA: u64 = 0x0d10_0000;
                assert_eq!(translate::<R14K>(u64::MAX, None, PA >> 12), (1 << 57) | PA,
                    "no mask: the attribute reaches the bus");
                assert_eq!(translate::<R10K>(crate::build::CPU_PHYS_MASK, None, PA >> 12), (1 << 57) | PA,
                    "IP27 keeps bits 58:57, and its bus routes by them");
                for (name, mask) in [("Octane", (1u64 << 40) - 1), ("Indigo2/O2", u32::MAX as u64)] {
                    assert_eq!(translate::<R10K>(mask, None, PA >> 12), PA, "{name} folds it away");
                }
                assert_eq!(translate::<crate::mips_cache_v2::R4400Cache>(u64::MAX, None, PA >> 12), PA,
                    "a model without the attribute never stores it");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    /// The Indy, Indigo2 and O2 decode 32 physical bits, and IRIX relies on
    /// it: on the IP28 the kernel stack's wired entry carries PTE software
    /// bits as PA\[34:33\]. `phys_mask` must fold them away before the bus.
    #[test]
    fn phys_mask_folds_physical_bits_the_board_ignores() {
        let (mut exec, _mem) = create_executor();
        exec.core.cp0_status |= crate::mips_core::STATUS_KX;
        exec.resync_privilege_state();
        let va = 0x9000_0006_2040_44d4;
        assert_eq!(exec.debug_translate(va).phys, 0x6_2040_44d4, "no fold by default");
        exec.phys_mask = u32::MAX as u64;
        assert_eq!(exec.debug_translate(va).phys, 0x2040_44d4);
    }

    /// The other half: SC must still FAIL when the LLbit is clear (an
    /// intervening exception/ERET, or no LL at all). Guards against "fixing"
    /// the LLAddr check by making SC unconditionally succeed.
    #[test]
    fn test_sc_fails_when_llbit_is_clear() {
        let (mut exec, mem) = create_executor();

        let addr = 0x1000;
        mem.set_word(addr, 0x1234_5678);
        exec.core.write_gpr(1, addr as u64);
        exec.core.write_gpr(2, 0xDEAD_BEEF);

        // No LL at all: the reservation was never taken.
        assert!(!exec.cache.get_llbit());
        let instr_sc = make_i(OP_SC, 1, 2, 0);
        assert_eq!(exec.exec(instr_sc), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0, "SC with no reservation must fail");
        assert_eq!(mem.get_word(addr), 0x1234_5678, "and must not store");
    }

    #[test]
    fn test_atomic_ll_sc() {
        let (mut exec, mem) = create_executor();
        
        let addr = 0x1000;
        mem.set_word(addr, 0x12345678);
        exec.core.write_gpr(1, addr as u64);

        // LL r2, 0(r1)
        let instr_ll = make_i(OP_LL, 1, 2, 0);
        assert_eq!(exec.exec(instr_ll), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0x12345678);
        assert!(exec.cache.get_llbit());

        // SC r2, 0(r1) - Should succeed
        exec.core.write_gpr(2, 0xDEADBEEF);
        let instr_sc = make_i(OP_SC, 1, 2, 0);
        assert_eq!(exec.exec(instr_sc), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1); // Success
        assert_eq!(mem.get_word(addr), 0xDEADBEEF);
        assert!(!exec.cache.get_llbit()); // Cleared

        // SC Fail case (LLBit clear)
        exec.core.write_gpr(2, 0xCAFEBABE);
        assert_eq!(exec.exec(instr_sc), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0); // Fail
        assert_eq!(mem.get_word(addr), 0xDEADBEEF); // Memory unchanged
    }

    /// A host call is answered in place: from user mode, `syscall` with a
    /// registered number (here the self-test service through IRIX's indirect
    /// form, `v0` = 1000, the number in `$4`) sets `v0`/`v1`/`a3` and moves on
    /// to the next instruction with no exception. From kernel mode the same
    /// instruction is an ordinary Syscall exception.
    #[test]
    #[cfg(feature = "hostcall")]
    fn host_call_answers_user_syscall_and_leaves_kernel_alone() {
        use crate::mips_core::{STATUS_ERL, STATUS_EXL, STATUS_KSU_MASK, STATUS_KSU_SHIFT, KSU_USER};
        iris_hostcall::register(iris_hostcall::SELFTEST, Box::new(iris_hostcall::SelfTest));
        let syscall = make_r(OP_SPECIAL, 0, 0, 0, 0, FUNCT_SYSCALL);
        let set_call = |exec: &mut MipsExecutor<PassthroughTlb, PassthroughCache>, args: &[u64]| {
            exec.core.write_gpr(2, iris_hostcall::SYS_SYSCALL as u64);
            exec.core.write_gpr(4, iris_hostcall::SELFTEST as u64);
            for i in 0..7 {
                exec.core.write_gpr(5 + i as u32, args.get(i).copied().unwrap_or(0));
            }
        };

        // Kernel mode: an ordinary exception.
        let (mut exec, _) = create_executor();
        set_call(&mut exec, &[iris_hostcall::SelfTest::PING, 7]);
        let s = exec.exec(syscall);
        assert!(s & EXEC_IS_EXCEPTION != 0 && (s >> 2) & 0x1F == EXC_SYS,
                "a kernel-mode syscall must stay IRIX's");

        // User mode: PING answers 0x1215 and the count of arguments before the
        // first 0, with a3 = 0 (success) and no exception.
        let (mut exec, mem) = create_executor();
        let user = (exec.core.cp0_status & !STATUS_KSU_MASK & !STATUS_EXL & !STATUS_ERL)
            | ((KSU_USER as u32) << STATUS_KSU_SHIFT);
        exec.set_cp0_status(user);
        exec.core.pc = 0x0040_0000;
        set_call(&mut exec, &[iris_hostcall::SelfTest::PING, 7, 9]);
        let s = exec.exec(syscall);
        assert_eq!(s & EXEC_IS_EXCEPTION, 0, "a host call must not raise an exception");
        assert_eq!(exec.core.read_gpr(2), 0x1215);
        assert_eq!(exec.core.read_gpr(3), 2);
        assert_eq!(exec.core.read_gpr(7), 0);
        assert_eq!(exec.core.cp0_status & STATUS_EXL, 0);

        // SUM reads the program's memory through the TLB: the bytes of one
        // word at a user address.
        mem.set_word(0x0010_0000, 0x0102_0304);
        set_call(&mut exec, &[iris_hostcall::SelfTest::SUM, 0x0010_0000, 4]);
        let s = exec.exec(syscall);
        assert_eq!(s & EXEC_IS_EXCEPTION, 0);
        assert_eq!((exec.core.read_gpr(2), exec.core.read_gpr(7)), (10, 0));

        // Bytes written come back in their order, whether whole doublewords
        // (an aligned start) or not.
        struct Count;
        impl iris_hostcall::Service for Count {
            fn call(&mut self, mem: &mut dyn iris_hostcall::GuestMemory, args: &[u64; 8]) -> iris_hostcall::Reply {
                let bytes: Vec<u8> = (1..=args[1] as u8).collect();
                mem.write(args[0], &bytes).map_or_else(Into::into, |_| iris_hostcall::Reply::Ok(args[1], 0))
            }
        }
        iris_hostcall::register(3008, Box::new(Count));
        for (at, len, words) in [(0x0010_0000, 12, [0x0102_0304, 0x0506_0708, 0x090A_0B0C]), (0x0010_0104, 8, [0x0102_0304, 0x0506_0708, 0])] {
            set_call(&mut exec, &[at as u64, len]);
            exec.core.write_gpr(4, 3008);
            assert_eq!(exec.exec(syscall) & EXEC_IS_EXCEPTION, 0);
            assert_eq!((exec.core.read_gpr(2), exec.core.read_gpr(7)), (len, 0));
            for (i, w) in words.iter().enumerate() {
                assert_eq!(mem.get_word(at + i as u64 * 4), *w, "word {i} at {at:#x}");
            }
        }

        // A kernel address is refused, not read: the need-page answer, a3 = 1.
        set_call(&mut exec, &[iris_hostcall::SelfTest::SUM, 0xFFFF_FFFF_8000_0000, 4]);
        let s = exec.exec(syscall);
        assert_eq!(s & EXEC_IS_EXCEPTION, 0);
        assert_eq!((exec.core.read_gpr(2), exec.core.read_gpr(7)),
                   (iris_hostcall::ENEEDPAGE, 1));
    }

    #[test]
    fn test_syscall_break() {
        let (mut exec, _) = create_executor();

        let instr_syscall = make_r(OP_SPECIAL, 0, 0, 0, 0, FUNCT_SYSCALL);
        { let _s = exec.exec(instr_syscall); assert!(_s & EXEC_IS_EXCEPTION != 0, "Expected Syscall exception"); assert_eq!((_s >> 2) & 0x1F, EXC_SYS); }

        let instr_break = make_r(OP_SPECIAL, 0, 0, 0, 0, FUNCT_BREAK);
        { let _s = exec.exec(instr_break); assert!(_s & EXEC_IS_EXCEPTION != 0, "Expected Breakpoint exception"); assert_eq!((_s >> 2) & 0x1F, EXC_BP); }
    }

    #[test]
    fn test_remaining_branches() {
        let (mut exec, _) = create_executor();
        exec.core.pc = 0x1000;

        // BLTZ r1, offset
        exec.core.write_gpr(1, -1i64 as u64);
        let instr_bltz = make_i(OP_REGIMM, 1, RT_BLTZ, 4);
        { let _s = exec.exec(instr_bltz); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x1014); }

        // BGEZ r1, offset
        let (mut exec, _) = create_executor();
        exec.core.pc = 0x1000;
        exec.core.write_gpr(1, 0);
        let instr_bgez = make_i(OP_REGIMM, 1, RT_BGEZ, 4);
        { let _s = exec.exec(instr_bgez); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x1014); }

        // BLEZ r1, offset
        let (mut exec, _) = create_executor();
        exec.core.pc = 0x1000;
        exec.core.write_gpr(1, 0);
        let instr_blez = make_i(OP_BLEZ, 1, 0, 4);
        { let _s = exec.exec(instr_blez); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x1014); }

        // BGTZ r1, offset
        let (mut exec, _) = create_executor();
        exec.core.pc = 0x1000;
        exec.core.write_gpr(1, 1);
        let instr_bgtz = make_i(OP_BGTZ, 1, 0, 4);
        { let _s = exec.exec(instr_bgtz); assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x1014); }
    }

    #[test]
    fn test_cop0_64bit() {
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_KX; // Enable 64-bit

        // DMTC0 r1, Index
        exec.core.write_gpr(1, 0x1234567890ABCDEF);
        let instr_dmtc0 = (OP_COP0 << 26) | (RS_DMTC0 << 21) | (1 << 16) | (0 << 11);
        assert_eq!(exec.exec(instr_dmtc0), EXEC_COMPLETE);
        // Index is 32-bit (truncated from the 64-bit write) *and* narrow: only
        // slot bits [5:0] and the TLBP-failure bit [31] are implemented.
        // 0x90ABCDEF -> P set (bit 31) | (0xEF & 0x3F) == 0x2F.
        assert_eq!(exec.core.cp0_index, crate::mips_exec::CP0_INDEX_P | 0x2F);
        
        // DMTC0 r1, Context (u64)
        let instr_dmtc0_ctx = (OP_COP0 << 26) | (RS_DMTC0 << 21) | (1 << 16) | (4 << 11);
        assert_eq!(exec.exec(instr_dmtc0_ctx), EXEC_COMPLETE);
        assert_eq!(exec.core.cp0_context, 0x1234567890ABCDEF);

        // DMFC0 r2, Context
        let instr_dmfc0 = (OP_COP0 << 26) | (RS_DMFC0 << 21) | (2 << 16) | (4 << 11);
        assert_eq!(exec.exec(instr_dmfc0), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0x1234567890ABCDEF);
    }

    #[test]
    fn test_tlb_random_write() {
        // See stack_size comment on test_tlb_instructions above.
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_tlb_random_write_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_tlb_random_write_inner() {
        use crate::mips_tlb::Tlb;
        let (mut exec, _) = create_executor_with_tlb(crate::mips_tlb::MipsTlb::default());

        // TLBWR
        exec.core.cp0_random = 10;
        exec.core.cp0_entryhi = 0xDEADBEEF;
        let instr_tlbwr = (OP_COP0 << 26) | (0x10 << 21) | 0x06;
        assert_eq!(exec.exec(instr_tlbwr), EXEC_COMPLETE);

        let entry = exec.tlb.read(10);
        // Per MIPS R4000 spec: G bit (bit 12) in EntryHi is computed from EntryLo0 and EntryLo1 G bits.
        // Since EntryLo0/1 are not set in this test, G bit will be cleared (bit 12 = 0).
        // EH_WM also zeroes reserved bits 11:8, so 0xDEADBEEF → 0xDEADA0EF.
        const EH_WM: u64 = 0xC000_00FF_FFFF_E0FF;
        assert_eq!(entry.entry_hi, 0xDEADBEEF & EH_WM & !0x1000); // 0xDEADA0EF
    }

    /// TLBWR on an executor with no TLB (PassthroughTlb has no entries)
    /// writes nothing, as TLBWI does for an Index past the end. Random still
    /// counts over the CPU model's entries, so taking it modulo the TLB's
    /// size divided by zero.
    #[test]
    fn tlbwr_with_no_tlb_entries_writes_nothing() {
        let (mut exec, _) = create_executor();
        exec.core.cp0_random = 10;
        let instr_tlbwr = (OP_COP0 << 26) | (0x10 << 21) | 0x06;
        assert_eq!(exec.exec(instr_tlbwr), EXEC_COMPLETE);
    }

    #[test]
    fn test_cache() {
        let (mut exec, _) = create_executor();
        // CACHE 0, 0(r1)
        exec.core.write_gpr(1, 0x1000);
        let instr_cache = make_i(OP_CACHE, 1, 0, 0);
        // Requires CP0 usable
        exec.core.cp0_status |= crate::mips_core::STATUS_CU0;
        assert_eq!(exec.exec(instr_cache), EXEC_COMPLETE);
    }

    #[test]
    fn test_pref() {
        let (mut exec, _) = create_executor_m4();
        exec.core.write_gpr(1, 0x1000);
        // PREF 0, 0(r1)
        let instr_pref = make_i(OP_PREF, 1, 0, 0);
        assert_eq!(exec.exec(instr_pref), EXEC_COMPLETE);
    }

    #[test]
    fn test_dadd_daddu() {
        let (mut exec, _) = create_executor();

        // DADD r3, r1, r2
        exec.core.write_gpr(1, 0x100000000);
        exec.core.write_gpr(2, 0x200000000);
        let instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_DADD);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0x300000000);

        // DADD Overflow
        exec.core.write_gpr(1, i64::MAX as u64);
        exec.core.write_gpr(2, 1);
        { let _s = exec.exec(instr); assert!(_s & EXEC_IS_EXCEPTION != 0, "Expected overflow exception"); assert_eq!((_s >> 2) & 0x1F, EXC_OV); }

        // DADDU (No overflow)
        let instr_u = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_DADDU);
        assert_eq!(exec.exec(instr_u), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), i64::MIN as u64);
    }

    #[test]
    fn test_dsub_dsubu() {
        let (mut exec, _) = create_executor();

        // DSUB r3, r1, r2
        exec.core.write_gpr(1, 0x300000000);
        exec.core.write_gpr(2, 0x100000000);
        let instr = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_DSUB);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0x200000000);

        // DSUB Overflow
        exec.core.write_gpr(1, i64::MIN as u64);
        exec.core.write_gpr(2, 1);
        { let _s = exec.exec(instr); assert!(_s & EXEC_IS_EXCEPTION != 0, "Expected overflow exception"); assert_eq!((_s >> 2) & 0x1F, EXC_OV); }

        // DSUBU (No overflow)
        let instr_u = make_r(OP_SPECIAL, 1, 2, 3, 0, FUNCT_DSUBU);
        assert_eq!(exec.exec(instr_u), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), i64::MAX as u64);
    }

    #[test]
    fn test_daddi_daddiu() {
        let (mut exec, _) = create_executor();

        // DADDI r2, r1, imm
        exec.core.write_gpr(1, 0x100000000);
        let instr = make_i(OP_DADDI, 1, 2, 1);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0x100000001);

        // DADDI Overflow
        exec.core.write_gpr(1, i64::MAX as u64);
        let instr_ov = make_i(OP_DADDI, 1, 2, 1);
        { let _s = exec.exec(instr_ov); assert!(_s & EXEC_IS_EXCEPTION != 0, "Expected overflow exception"); assert_eq!((_s >> 2) & 0x1F, EXC_OV); }

        // DADDIU
        let instr_u = make_i(OP_DADDIU, 1, 2, 1);
        assert_eq!(exec.exec(instr_u), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), i64::MIN as u64);
    }

    #[test]
    fn test_dshifts() {
        let (mut exec, _) = create_executor();

        // DSLL r2, r1, sa
        exec.core.write_gpr(1, 1);
        let instr_dsll = make_r(OP_SPECIAL, 0, 1, 2, 1, FUNCT_DSLL);
        assert_eq!(exec.exec(instr_dsll), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1 << 1);

        // DSRL
        exec.core.write_gpr(1, 1u64 << 63);
        let instr_dsrl = make_r(OP_SPECIAL, 0, 1, 2, 1, FUNCT_DSRL);
        assert_eq!(exec.exec(instr_dsrl), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1u64 << 62);

        // DSRA (Arithmetic)
        exec.core.write_gpr(1, !0u64); // -1
        let instr_dsra = make_r(OP_SPECIAL, 0, 1, 2, 1, FUNCT_DSRA);
        assert_eq!(exec.exec(instr_dsra), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), !0u64);

        // DSLL32
        exec.core.write_gpr(1, 1);
        let instr_dsll32 = make_r(OP_SPECIAL, 0, 1, 2, 1, FUNCT_DSLL32); // Shift 1 + 32 = 33
        assert_eq!(exec.exec(instr_dsll32), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1 << 33);

        // DSRL32
        exec.core.write_gpr(1, 1u64 << 33);
        let instr_dsrl32 = make_r(OP_SPECIAL, 0, 1, 2, 1, FUNCT_DSRL32); // Shift 1 + 32 = 33
        assert_eq!(exec.exec(instr_dsrl32), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1);

        // DSRA32
        exec.core.write_gpr(1, !0u64);
        let instr_dsra32 = make_r(OP_SPECIAL, 0, 1, 2, 1, FUNCT_DSRA32);
        assert_eq!(exec.exec(instr_dsra32), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), !0u64);
    }

    #[test]
    fn test_dshifts_variable() {
        let (mut exec, _) = create_executor();

        // DSLLV r2, r1, rs (shift amount in rs)
        exec.core.write_gpr(1, 1); // Value
        exec.core.write_gpr(3, 33); // Shift amount
        let instr_dsllv = make_r(OP_SPECIAL, 3, 1, 2, 0, FUNCT_DSLLV);
        assert_eq!(exec.exec(instr_dsllv), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1 << 33);

        // DSRLV
        exec.core.write_gpr(1, 1u64 << 33);
        exec.core.write_gpr(3, 33);
        let instr_dsrlv = make_r(OP_SPECIAL, 3, 1, 2, 0, FUNCT_DSRLV);
        assert_eq!(exec.exec(instr_dsrlv), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1);

        // DSRAV
        exec.core.write_gpr(1, !0u64);
        exec.core.write_gpr(3, 33);
        let instr_dsrav = make_r(OP_SPECIAL, 3, 1, 2, 0, FUNCT_DSRAV);
        assert_eq!(exec.exec(instr_dsrav), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), !0u64);
    }

    #[test]
    fn test_dmult_ddiv() {
        let (mut exec, _) = create_executor();

        // DMULT
        exec.core.write_gpr(1, 0x100000000);
        exec.core.write_gpr(2, 0x100000000);
        let instr_dmult = make_r(OP_SPECIAL, 1, 2, 0, 0, FUNCT_DMULT);
        assert_eq!(exec.exec(instr_dmult), EXEC_COMPLETE);
        assert_eq!(exec.core.lo, 0);
        assert_eq!(exec.core.hi, 1);

        // DMULTU
        exec.core.write_gpr(1, !0u64);
        exec.core.write_gpr(2, !0u64);
        let instr_dmultu = make_r(OP_SPECIAL, 1, 2, 0, 0, FUNCT_DMULTU);
        assert_eq!(exec.exec(instr_dmultu), EXEC_COMPLETE);
        assert_eq!(exec.core.lo, 1);
        assert_eq!(exec.core.hi, !0u64 - 1);

        // DDIV
        exec.core.write_gpr(1, 100);
        exec.core.write_gpr(2, 3);
        let instr_ddiv = make_r(OP_SPECIAL, 1, 2, 0, 0, FUNCT_DDIV);
        assert_eq!(exec.exec(instr_ddiv), EXEC_COMPLETE);
        assert_eq!(exec.core.lo, 33);
        assert_eq!(exec.core.hi, 1);

        // DDIVU
        exec.core.write_gpr(1, 100);
        exec.core.write_gpr(2, 3);
        let instr_ddivu = make_r(OP_SPECIAL, 1, 2, 0, 0, FUNCT_DDIVU);
        assert_eq!(exec.exec(instr_ddivu), EXEC_COMPLETE);
        assert_eq!(exec.core.lo, 33);
        assert_eq!(exec.core.hi, 1);
    }

    // Helper for COP1X instructions (MIPS IV)
    fn make_cop1x(rs: u32, rt: u32, rd: u32, sa: u32, funct: u32) -> u32 {
        (OP_COP1X << 26) | ((rs & 0x1F) << 21) | ((rt & 0x1F) << 16) | ((rd & 0x1F) << 11) | ((sa & 0x1F) << 6) | (funct & 0x3F)
    }

    #[test]
    fn test_fpu_round_long() {
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // ROUND.L.S (Round to Long from Single)
        exec.core.write_fpr_s(1, 3.6);
        let round_l_s = make_cop1_compute(RS_S, 0, 1, 2, FUNCT_FROUND_L);
        assert_eq!(exec.exec(round_l_s), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_l(2) as i64, 4);

        // CEIL.L.D (Ceil to Long from Double)
        exec.core.write_fpr_d(3, 3.1);
        let ceil_l_d = make_cop1_compute(RS_D, 0, 3, 4, FUNCT_FCEIL_L);
        assert_eq!(exec.exec(ceil_l_d), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_l(4) as i64, 4);

        // FLOOR.L.S (Floor to Long from Single)
        exec.core.write_fpr_s(5, 3.9);
        let floor_l_s = make_cop1_compute(RS_S, 0, 5, 6, FUNCT_FFLOOR_L);
        assert_eq!(exec.exec(floor_l_s), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_l(6) as i64, 3);
    }

    #[test]
    fn test_fpu_mov_cond() {
        let (mut exec, _) = create_executor_m4();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // MOVZ.S fd, fs, rt (Move if GPR[rt] == 0)
        exec.core.write_fpr_s(1, 1.23);
        exec.core.write_fpr_s(2, 0.0);
        exec.core.write_gpr(3, 0); // Condition true
        
        // MOVZ.S f2, f1, r3
        // Format: COP1(17) | S(16) | rt(3) | fs(1) | fd(2) | MOVZ(18)
        // Note: make_cop1_compute takes (fmt, ft, fs, fd, funct).
        // For MOVZ, ft field is rt (GPR).
        let movz_s = make_cop1_compute(RS_S, 3, 1, 2, FUNCT_FMOVZ);
        assert_eq!(exec.exec(movz_s), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(2), 1.23);

        // MOVN.D fd, fs, rt (Move if GPR[rt] != 0)
        exec.core.write_fpr_d(4, 4.56);
        exec.core.write_fpr_d(5, 0.0);
        exec.core.write_gpr(6, 0); // Condition false
        
        let movn_d = make_cop1_compute(RS_D, 6, 4, 5, FUNCT_FMOVN);
        assert_eq!(exec.exec(movn_d), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(5), 0.0); // Should not move

        exec.core.write_gpr(6, 1); // Condition true
        assert_eq!(exec.exec(movn_d), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(5), 4.56);
    }

    #[test]
    fn test_fpu_recip_rsqrt() {
        let (mut exec, _) = create_executor_m4();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // RECIP.S
        exec.core.write_fpr_s(1, 2.0);
        let recip_s = make_cop1_compute(RS_S, 0, 1, 2, FUNCT_FRECIP);
        assert_eq!(exec.exec(recip_s), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(2), 0.5);

        // RSQRT.D
        exec.core.write_fpr_d(3, 4.0);
        let rsqrt_d = make_cop1_compute(RS_D, 0, 3, 4, FUNCT_FRSQRT);
        assert_eq!(exec.exec(rsqrt_d), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(4), 0.5); // 1 / sqrt(4) = 1/2 = 0.5
    }

    /// RECIP of a number above 2^126 (single) or 2^1022 (double) has a
    /// denormal result, and gets the same rule as any other: flushed to a
    /// signed zero with FS set, Unimplemented Operation with FS clear (R10000
    /// User's Manual v2.0, Figure 15-7, Flush (FS) bit). Seed 4844 of the
    /// olperi diagnostic takes RECIP.S of 0x7EDDA9BE with FS and the Divide
    /// by Zero enable set; the denormal it got back then reached a DIV.S
    /// divisor.
    #[test]
    fn test_fpu_recip_denorm_result_follows_fs() {
        let (mut exec, _) = create_executor_m4();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();
        let recip_s = make_cop1_compute(RS_S, 0, 1, 2, FUNCT_FRECIP);
        let recip_d = make_cop1_compute(RS_D, 0, 1, 2, FUNCT_FRECIP);

        for (op, neg) in [(0x7EDD_A9BEu32, false), (0x7F00_0000, false), (0xFF00_0000, true)] {
            exec.core.write_fpr_w(1, op);
            exec.core.write_fpr_w(2, 0x5a5a_5a5a);
            exec.core.fpu_fcsr = 0x0100_0400; // FS, Enable Z: what olperi runs with
            assert_eq!(exec.exec(recip_s), EXEC_COMPLETE, "recip.s {op:#x}: flushed, no trap");
            assert_eq!(exec.core.read_fpr_w(2), if neg { 0x8000_0000 } else { 0 }, "recip.s {op:#x}");
            assert_eq!(exec.core.read_fpu_control(31), 0x0100_340c, "recip.s {op:#x}: Cause and Flag U|I");

            exec.core.fpu_fcsr = 0; // FS clear
            let s = exec.exec(recip_s);
            assert!(s & EXEC_IS_EXCEPTION != 0, "recip.s {op:#x}: denormal result without FS must trap");
            assert_eq!((s >> 2) & 0x1F, crate::mips_exec::EXC_FPE);
            assert_eq!(exec.core.read_fpu_control(31) & 0x0003_f000, 0x0002_0000, "recip.s {op:#x}: Cause E alone");
            assert_eq!(exec.core.read_fpr_w(2), if neg { 0x8000_0000 } else { 0 }, "recip.s {op:#x}: fd untouched");
        }

        exec.core.write_fpr_l(1, 0xFFE0_0000_0000_0000); // -2^1023
        exec.core.fpu_fcsr = 0x0100_0000;
        assert_eq!(exec.exec(recip_d), EXEC_COMPLETE, "recip.d: flushed, no trap");
        assert_eq!(exec.core.read_fpr_l(2), 0x8000_0000_0000_0000);
        assert_eq!(exec.core.read_fpu_control(31), 0x0100_300c);

        // The top of the normal range still comes back normal.
        exec.core.write_fpr_w(1, 0x7E80_0000); // 2^126
        exec.core.fpu_fcsr = 0x0100_0000;
        assert_eq!(exec.exec(recip_s), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_w(2), 0x0080_0000);
        assert_eq!(exec.core.read_fpu_control(31), 0x0100_0000);
    }

    /// A multiply-add whose sum is denormal follows the same rule. The
    /// product, 2^-125 (single) or 2^-1021 (double), is normal; adding or
    /// subtracting 1.75 times the smallest normal leaves an exact 2^-128 or
    /// 2^-1024. NMADD and NMSUB negate it, so the flushed zero is negative.
    /// Seed 7770 of olperi took NMADD.S to 0x0000AD08 with FS set.
    #[test]
    fn test_fpu_madd_denorm_result_follows_fs() {
        let (mut exec, _) = create_executor_m4();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();
        // fr = f1, ft = f2, fs = f3, fd = f4
        for (funct, fr_neg, neg) in [
            (FUNCT_MADD_S, true, false), (FUNCT_MSUB_S, false, false),
            (FUNCT_NMADD_S, true, true), (FUNCT_NMSUB_S, false, true),
        ] {
            for is_d in [false, true] {
                let (fs, fr, sign) = if is_d {
                    (0x0020_0000_0000_0000u64, 0x001C_0000_0000_0000u64, 1u64 << 63)
                } else {
                    (0x0100_0000, 0x00E0_0000, 1 << 31)
                };
                let (one, mask) = if is_d { (0x3FF0_0000_0000_0000, u64::MAX) } else { (0x3F80_0000, 0xFFFF_FFFF) };
                // FR=1, so a single is the low word.
                exec.core.write_fpr_l(1, fr | if fr_neg { sign } else { 0 });
                exec.core.write_fpr_l(2, one);
                exec.core.write_fpr_l(3, fs);
                exec.core.write_fpr_l(4, 0x5a5a_5a5a);
                let instr = make_cop1x(1, 2, 3, 4, funct + is_d as u32);

                exec.core.fpu_fcsr = 0x0100_0000; // FS, no enables
                assert_eq!(exec.exec(instr), EXEC_COMPLETE, "funct {funct:#x} d={is_d}: flushed, no trap");
                assert_eq!(exec.core.read_fpr_l(4) & mask, if neg { sign } else { 0 }, "funct {funct:#x} d={is_d}");
                assert_eq!(exec.core.read_fpu_control(31), 0x0100_300c, "funct {funct:#x} d={is_d}: Cause and Flag U|I");

                exec.core.write_fpr_l(4, 0x5a5a_5a5a);
                exec.core.fpu_fcsr = 0; // FS clear
                let s = exec.exec(instr);
                assert!(s & EXEC_IS_EXCEPTION != 0, "funct {funct:#x} d={is_d}: denormal result without FS must trap");
                assert_eq!(exec.core.read_fpu_control(31) & 0x0003_f000, 0x0002_0000, "funct {funct:#x} d={is_d}: Cause E alone");
                assert_eq!(exec.core.read_fpr_l(4), 0x5a5a_5a5a, "funct {funct:#x} d={is_d}: fd untouched");
            }
        }
    }

    #[test]
    fn test_cop1x_load_store() {
        let (mut exec, mem) = create_executor_m4();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // LWXC1 fd, index(base)
        // Addr = base + index
        mem.set_word(0x1004, 0x3F800000); // 1.0
        exec.core.write_gpr(1, 0x1000); // Base
        exec.core.write_gpr(2, 4);      // Index
        
        // LWXC1 f3, r2(r1)
        // rs=base(1), rt=index(2), fd=3 (in sa field 10..6)
        let lwxc1 = make_cop1x(1, 2, 0, 3, FUNCT_LWXC1);
        let pc_before = exec.core.pc;
        assert_eq!(exec.exec(lwxc1), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(3), 1.0);
        assert_eq!(exec.core.pc, pc_before.wrapping_add(4), "LWXC1 must advance PC by 4");

        // SWXC1 fs, index(base)
        // fs is in rd field (15..11)
        exec.core.write_fpr_s(4, 2.0); // 0x40000000
        exec.core.write_gpr(5, 0x2000);
        exec.core.write_gpr(6, 8);

        // SWXC1 f4, r6(r5)
        // rs=5, rt=6, rd=4 (fs)
        let swxc1 = make_cop1x(5, 6, 4, 0, FUNCT_SWXC1);
        let pc_before = exec.core.pc;
        assert_eq!(exec.exec(swxc1), EXEC_COMPLETE);
        assert_eq!(mem.get_word(0x2008), 0x40000000);
        assert_eq!(exec.core.pc, pc_before.wrapping_add(4), "SWXC1 must advance PC by 4");

        // LDXC1 / SDXC1 (Double)
        mem.set_double(0x3008, 0x3FF0000000000000); // 1.0 double
        exec.core.write_gpr(7, 0x3000);
        exec.core.write_gpr(8, 8);

        // LDXC1 f0, r8(r7)
        let ldxc1 = make_cop1x(7, 8, 0, 0, FUNCT_LDXC1);
        let pc_before = exec.core.pc;
        assert_eq!(exec.exec(ldxc1), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(0), 1.0);
        assert_eq!(exec.core.pc, pc_before.wrapping_add(4), "LDXC1 must advance PC by 4");

        // SDXC1 f0, r8(r7) -> store 1.0 double to 0x3008
        mem.set_double(0x3008, 0);
        let sdxc1 = make_cop1x(7, 8, 0, 0, FUNCT_SDXC1);
        let pc_before = exec.core.pc;
        assert_eq!(exec.exec(sdxc1), EXEC_COMPLETE);
        assert_eq!(mem.get_double(0x3008), 0x3FF0000000000000);
        assert_eq!(exec.core.pc, pc_before.wrapping_add(4), "SDXC1 must advance PC by 4");
    }

    #[test]
    fn test_cop1x_madd() {
        let (mut exec, _) = create_executor_m4();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // MADD.S fd, fr, fs, ft
        // fd = fs * ft + fr
        exec.core.write_fpr_s(1, 2.0); // fr
        exec.core.write_fpr_s(2, 3.0); // fs
        exec.core.write_fpr_s(3, 4.0); // ft
        
        // MADD.S f4, f1, f2, f3
        // rs=fr(1), rt=ft(3), rd=fs(2), sa=fd(4)
        let madd_s = make_cop1x(1, 3, 2, 4, FUNCT_MADD_S);
        assert_eq!(exec.exec(madd_s), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(4), 14.0); // 3*4 + 2 = 14

        // MSUB.D fd, fr, fs, ft
        // fd = fs * ft - fr
        exec.core.write_fpr_d(5, 2.0); // fr
        exec.core.write_fpr_d(6, 3.0); // fs
        exec.core.write_fpr_d(7, 4.0); // ft
        
        // MSUB.D f8, f5, f6, f7
        let msub_d = make_cop1x(5, 7, 6, 8, FUNCT_MSUB_D);
        assert_eq!(exec.exec(msub_d), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(8), 10.0); // 3*4 - 2 = 10
    }

    // Covers the remaining MIPS IV COP1X multiply-add ops not exercised by test_cop1x_madd
    // (MADD.D, MSUB.S, NMADD.S/D, NMSUB.S/D) — fd = fs*ft +/- fr, negated for NMADD/NMSUB.
    #[test]
    fn test_cop1x_madd_remaining_variants() {
        let (mut exec, _) = create_executor_m4();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // MADD.D fd, fr, fs, ft: fd = fs*ft + fr
        exec.core.write_fpr_d(1, 2.0); // fr
        exec.core.write_fpr_d(2, 3.0); // fs
        exec.core.write_fpr_d(3, 4.0); // ft
        let madd_d = make_cop1x(1, 3, 2, 4, FUNCT_MADD_D);
        assert_eq!(exec.exec(madd_d), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(4), 14.0); // 3*4 + 2 = 14

        // MSUB.S fd, fr, fs, ft: fd = fs*ft - fr
        exec.core.write_fpr_s(5, 2.0); // fr
        exec.core.write_fpr_s(6, 3.0); // fs
        exec.core.write_fpr_s(7, 4.0); // ft
        let msub_s = make_cop1x(5, 7, 6, 8, FUNCT_MSUB_S);
        assert_eq!(exec.exec(msub_s), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(8), 10.0); // 3*4 - 2 = 10

        // NMADD.S fd, fr, fs, ft: fd = -(fs*ft + fr)
        exec.core.write_fpr_s(9, 2.0);  // fr
        exec.core.write_fpr_s(10, 3.0); // fs
        exec.core.write_fpr_s(11, 4.0); // ft
        let nmadd_s = make_cop1x(9, 11, 10, 12, FUNCT_NMADD_S);
        assert_eq!(exec.exec(nmadd_s), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(12), -14.0); // -(3*4 + 2) = -14

        // NMADD.D fd, fr, fs, ft: fd = -(fs*ft + fr)
        exec.core.write_fpr_d(13, 2.0); // fr
        exec.core.write_fpr_d(14, 3.0); // fs
        exec.core.write_fpr_d(15, 4.0); // ft
        let nmadd_d = make_cop1x(13, 15, 14, 16, FUNCT_NMADD_D);
        assert_eq!(exec.exec(nmadd_d), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(16), -14.0); // -(3*4 + 2) = -14

        // NMSUB.S fd, fr, fs, ft: fd = -(fs*ft - fr)
        exec.core.write_fpr_s(17, 2.0); // fr
        exec.core.write_fpr_s(18, 3.0); // fs
        exec.core.write_fpr_s(19, 4.0); // ft
        let nmsub_s = make_cop1x(17, 19, 18, 20, FUNCT_NMSUB_S);
        assert_eq!(exec.exec(nmsub_s), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(20), -10.0); // -(3*4 - 2) = -10

        // NMSUB.D fd, fr, fs, ft: fd = -(fs*ft - fr)
        exec.core.write_fpr_d(21, 2.0); // fr
        exec.core.write_fpr_d(22, 3.0); // fs
        exec.core.write_fpr_d(23, 4.0); // ft
        let nmsub_d = make_cop1x(21, 23, 22, 24, FUNCT_NMSUB_D);
        assert_eq!(exec.exec(nmsub_d), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(24), -10.0); // -(3*4 - 2) = -10
    }

    // MIPS IV's multiply-add is not fused: the product is rounded to the
    // format before fr is added. With fs*ft = 1 - 2^-60 exactly (2^-26 in
    // single), the rounded product is 1.0, so fs*ft - 1 is exactly 0; a fused
    // multiply-add would give -2^-60 (-2^-26).
    #[test]
    fn test_cop1x_madd_rounds_the_product() {
        let (mut exec, _) = create_executor_m4();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        exec.core.write_fpr_d(1, -1.0); // fr
        exec.core.write_fpr_d(2, 1.0 + f64::powi(2.0, -30)); // fs
        exec.core.write_fpr_d(3, 1.0 - f64::powi(2.0, -30)); // ft
        assert_eq!(exec.exec(make_cop1x(1, 3, 2, 4, FUNCT_MADD_D)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(4).to_bits(), 0.0f64.to_bits());
        // NMADD.D: -(+0.0) is -0.0.
        assert_eq!(exec.exec(make_cop1x(1, 3, 2, 5, FUNCT_NMADD_D)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(5).to_bits(), (-0.0f64).to_bits());
        // MSUB.D with fr = +1: fs*ft - 1.
        exec.core.write_fpr_d(6, 1.0);
        assert_eq!(exec.exec(make_cop1x(6, 3, 2, 7, FUNCT_MSUB_D)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(7).to_bits(), 0.0f64.to_bits());

        exec.core.write_fpr_s(8, -1.0); // fr
        exec.core.write_fpr_s(9, 1.0 + f32::powi(2.0, -13)); // fs
        exec.core.write_fpr_s(10, 1.0 - f32::powi(2.0, -13)); // ft
        assert_eq!(exec.exec(make_cop1x(8, 10, 9, 11, FUNCT_MADD_S)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(11).to_bits(), 0.0f32.to_bits());
        exec.core.write_fpr_s(12, 1.0);
        assert_eq!(exec.exec(make_cop1x(12, 10, 9, 13, FUNCT_NMSUB_S)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(13).to_bits(), (-0.0f32).to_bits());
    }

    // Covers SDXC1 (missing from test_cop1x_load_store, which only checks LWXC1/SWXC1/LDXC1)
    // and PREFX (COP1X prefetch — architecturally a hint/no-op).
    #[test]
    fn test_cop1x_sdxc1_and_prefx() {
        let (mut exec, mem) = create_executor_m4();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // SDXC1 fs, index(base): store doubleword FPR to base+index
        exec.core.write_fpr_d(4, 1.0); // 0x3FF0000000000000
        exec.core.write_gpr(5, 0x4000); // base
        exec.core.write_gpr(6, 8);      // index

        // SDXC1 f4, r6(r5) — rs=base(5), rt=index(6), rd=fs(4)
        let sdxc1 = make_cop1x(5, 6, 4, 0, FUNCT_SDXC1);
        assert_eq!(exec.exec(sdxc1), EXEC_COMPLETE);
        assert_eq!(mem.get_double(0x4008), 0x3FF0000000000000);

        // PREFX is a hint; must complete without side effects.
        let prefx = make_cop1x(5, 6, 0, 0, FUNCT_PREFX);
        assert_eq!(exec.exec(prefx), EXEC_COMPLETE);
    }

    // Covers LLD/SCD (64-bit load-linked/store-conditional), the MIPS III siblings
    // of LL/SC that had no dedicated test.
    #[test]
    fn test_lld_scd() {
        let (mut exec, mem) = create_executor();

        let addr = 0x2000u64;
        mem.set_double(addr, 0x0123456789ABCDEF);
        exec.core.write_gpr(1, addr);

        // LLD r2, 0(r1)
        let instr_lld = make_i(OP_LLD, 1, 2, 0);
        assert_eq!(exec.exec(instr_lld), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0x0123456789ABCDEF);
        assert!(exec.cache.get_llbit());

        // SCD r2, 0(r1) — should succeed
        exec.core.write_gpr(2, 0xFEDCBA9876543210);
        let instr_scd = make_i(OP_SCD, 1, 2, 0);
        assert_eq!(exec.exec(instr_scd), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1); // Success
        assert_eq!(mem.get_double(addr), 0xFEDCBA9876543210);
        assert!(!exec.cache.get_llbit()); // Cleared

        // SCD fail case (LLBit clear from prior successful store)
        exec.core.write_gpr(2, 0xAAAAAAAAAAAAAAAA);
        assert_eq!(exec.exec(instr_scd), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0); // Fail
        assert_eq!(mem.get_double(addr), 0xFEDCBA9876543210); // Memory unchanged
    }

    #[test]
    fn test_movci() {
        let (mut exec, _) = create_executor_m4();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Helper to create MOVCI instruction
        // MOVCI: op=SPECIAL, rs=rs, cc|nd|tf in bits [20:16], rd=rd, funct=MOVCI
        fn make_movci(rd: u32, rs: u32, cc: u32, tf: bool) -> u32 {
            let tf_bit = if tf { 1 } else { 0 };
            (0 << 26) | (rs << 21) | (cc << 18) | (tf_bit << 16) | (rd << 11) | FUNCT_MOVCI
        }

        // Test MOVT (move if CC true) with CC0
        exec.core.set_fpu_cc(0, true);
        exec.core.write_gpr(2, 0x1234);
        exec.core.write_gpr(3, 0x5678);

        // MOVT r3, r2, $fcc0 - should move because CC0 is true
        let movt_cc0 = make_movci(3, 2, 0, true);
        assert_eq!(exec.exec(movt_cc0), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0x1234);

        // Test MOVF (move if CC false) with CC0
        exec.core.set_fpu_cc(0, true);
        exec.core.write_gpr(4, 0xAAAA);
        exec.core.write_gpr(5, 0xBBBB);

        // MOVF r5, r4, $fcc0 - should NOT move because CC0 is true
        let movf_cc0 = make_movci(5, 4, 0, false);
        assert_eq!(exec.exec(movf_cc0), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(5), 0xBBBB); // Unchanged

        // Test with CC3
        exec.core.set_fpu_cc(3, false);
        exec.core.write_gpr(6, 0xDEAD);
        exec.core.write_gpr(7, 0xBEEF);

        // MOVF r7, r6, $fcc3 - should move because CC3 is false
        let movf_cc3 = make_movci(7, 6, 3, false);
        assert_eq!(exec.exec(movf_cc3), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(7), 0xDEAD);

        // Test MOVT with false condition - no move
        exec.core.set_fpu_cc(5, false);
        exec.core.write_gpr(8, 0x1111);
        exec.core.write_gpr(9, 0x2222);

        // MOVT r9, r8, $fcc5 - should NOT move because CC5 is false
        let movt_cc5 = make_movci(9, 8, 5, true);
        assert_eq!(exec.exec(movt_cc5), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(9), 0x2222); // Unchanged
    }

    #[test]
    fn test_fpu_movcf() {
        let (mut exec, _) = create_executor_m4();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Helper to create MOVCF.S/D instruction
        // Format: op=COP1, rs=fmt, cc|nd|tf in bits [20:16], fs=fs, fd=fd, funct=FMOVCF
        fn make_fmovcf(fmt: u32, fd: u32, fs: u32, cc: u32, tf: bool) -> u32 {
            let tf_bit = if tf { 1 } else { 0 };
            (OP_COP1 << 26) | (fmt << 21) | (cc << 18) | (tf_bit << 16) | (fs << 11) | (fd << 6) | FUNCT_FMOVCF
        }

        // Test MOVT.S with CC0 true
        exec.core.set_fpu_cc(0, true);
        exec.core.write_fpr_s(1, 3.14);
        exec.core.write_fpr_s(2, 2.71);

        // MOVT.S f2, f1, $fcc0 - should move
        let movt_s_cc0 = make_fmovcf(RS_S, 2, 1, 0, true);
        assert_eq!(exec.exec(movt_s_cc0), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(2), 3.14);

        // Test MOVF.D with CC2 false
        exec.core.set_fpu_cc(2, false);
        exec.core.write_fpr_d(3, 1.414);
        exec.core.write_fpr_d(4, 2.718);

        // MOVF.D f4, f3, $fcc2 - should move
        let movf_d_cc2 = make_fmovcf(RS_D, 4, 3, 2, false);
        assert_eq!(exec.exec(movf_d_cc2), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(4), 1.414);

        // Test MOVT.S with false condition - no move
        exec.core.set_fpu_cc(4, false);
        exec.core.write_fpr_s(5, 9.99);
        exec.core.write_fpr_s(6, 8.88);

        // MOVT.S f6, f5, $fcc4 - should NOT move
        let movt_s_cc4 = make_fmovcf(RS_S, 6, 5, 4, true);
        assert_eq!(exec.exec(movt_s_cc4), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_s(6), 8.88); // Unchanged

        // Test MOVF.D with true condition - no move
        exec.core.set_fpu_cc(7, true);
        assert_eq!(exec.core.get_fpu_cc(7), true, "CC7 should be set to true");
        exec.core.write_fpr_d(10, 5.55);
        assert_eq!(exec.core.get_fpu_cc(7), true, "CC7 should still be true after write_fpr_d");
        exec.core.write_fpr_d(12, 6.66);
        assert_eq!(exec.core.get_fpu_cc(7), true, "CC7 should still be true");

        // MOVF.D f12, f10, $fcc7 - should NOT move
        let movf_d_cc7 = make_fmovcf(RS_D, 12, 10, 7, false);
        assert_eq!(exec.exec(movf_d_cc7), EXEC_COMPLETE);
        assert_eq!(exec.core.read_fpr_d(12), 6.66); // Unchanged
    }

    #[test]
    fn test_fpu_multi_cc_compare_and_branch() {
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        // Helper to create FPU compare with CC field
        // c.eq.s $cc, fs, ft
        // Format: op=COP1, rs=S, ft=ft, fs=fs, cc in bits [10:8], funct=FC_EQ
        fn make_compare_s(cc: u32, fs: u32, ft: u32, cond: u32) -> u32 {
            (OP_COP1 << 26) | (RS_S << 21) | (ft << 16) | (fs << 11) | ((cc & 0x7) << 8) | cond
        }

        // Helper to create BC1T/BC1F with CC field
        // bc1t $cc, offset
        // Format: op=COP1, rs=BC1, cc in bits [20:18], tf in bit [16], likely in bit [17], offset
        fn make_bc1(cc: u32, tf: bool, likely: bool, offset: i16) -> u32 {
            let tf_bit = if tf { 1 } else { 0 };
            let likely_bit = if likely { 2 } else { 0 };
            let rt = tf_bit | likely_bit | (cc << 2); // cc goes in upper bits of rt field
            (OP_COP1 << 26) | (RS_BC1 << 21) | (rt << 16) | (offset as u16 as u32)
        }

        // Set up FPU registers
        exec.core.write_fpr_s(1, 5.0);
        exec.core.write_fpr_s(2, 5.0);
        exec.core.write_fpr_s(3, 3.0);
        exec.core.write_fpr_s(4, 7.0);

        // Compare equal on CC0: f1 == f2 (5.0 == 5.0) -> true
        let cmp_eq_cc0 = make_compare_s(0, 1, 2, FUNCT_FC_EQ);
        assert_eq!(exec.exec(cmp_eq_cc0), EXEC_COMPLETE);
        assert_eq!(exec.core.get_fpu_cc(0), true);

        // Compare less than on CC3: f3 < f4 (3.0 < 7.0) -> true
        let cmp_lt_cc3 = make_compare_s(3, 3, 4, FUNCT_FC_LT);
        assert_eq!(exec.exec(cmp_lt_cc3), EXEC_COMPLETE);
        assert_eq!(exec.core.get_fpu_cc(3), true);

        // Compare equal on CC5: f3 == f4 (3.0 == 7.0) -> false
        let cmp_eq_cc5 = make_compare_s(5, 3, 4, FUNCT_FC_EQ);
        assert_eq!(exec.exec(cmp_eq_cc5), EXEC_COMPLETE);
        assert_eq!(exec.core.get_fpu_cc(5), false);

        // Test BC1T on CC0 (should branch - CC0 is true)
        exec.core.pc = 0x1000;
        let bc1t_cc0 = make_bc1(0, true, false, 4); // offset 4 -> PC+4+(4<<2) = 0x1000+4+16 = 0x1014
        let result = exec.exec(bc1t_cc0);
        { assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x1014); }

        // Test BC1F on CC0 (should not branch - CC0 is true)
        exec.core.pc = 0x2000;
        let bc1f_cc0 = make_bc1(0, false, false, 4);
        let result = exec.exec(bc1f_cc0);
        assert_eq!(result, EXEC_COMPLETE);

        // Test BC1T on CC3 (should branch - CC3 is true)
        exec.core.pc = 0x3000;
        let bc1t_cc3 = make_bc1(3, true, false, 8); // offset 8 -> PC+4+(8<<2) = 0x3000+4+32 = 0x3024
        let result = exec.exec(bc1t_cc3);
        { assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x3024); }

        // Test BC1F on CC5 (should branch - CC5 is false)
        exec.core.pc = 0x4000;
        let bc1f_cc5 = make_bc1(5, false, false, -2); // offset -2 -> PC+4+(-2<<2) = 0x4000+4-8 = 0x3FFC
        let result = exec.exec(bc1f_cc5);
        { assert!(exec.core.in_delay_slot, "Expected BranchDelay"); assert_eq!(exec.core.delay_slot_target, 0x3FFC); }

        // Test BC1TL (likely) on CC5 (should not take, nullify delay slot - CC5 is false)
        exec.core.pc = 0x5000;
        let bc1tl_cc5 = make_bc1(5, true, true, 4);
        let result = exec.exec(bc1tl_cc5);
        assert_eq!(result, EXEC_COMPLETE);
    }

    #[test]
    fn test_fpu_cc1_7_visible_via_fcsr_readback() {
        // Regression test: cc1..cc7 (FCSR bits 25..31) must be readable via a plain
        // `cfc1 $rt, $31` (FCSR), not just via get_fpu_cc()/BC1. Before this was fixed,
        // c.cond.fmt with a non-zero cc field only updated a side `fpu_fccr` cache and
        // synced cc0 into FCSR bit 23, silently dropping cc1..cc7 from FCSR itself --
        // so guest code doing `c.lt.d $fcc2, ...; cfc1 $t0, $31; andi $t0, 1<<27` would
        // always see 0 for that condition, regardless of the actual compare result.
        let (mut exec, _) = create_executor();
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();

        for cc in 0u32..8 {
            exec.core.set_fpu_cc(cc, true);
            let expected_bit = if cc == 0 { 23 } else { 24 + cc };

            let cfc1_instr = make_cop1_move(RS_CFC1, 10, 31);
            assert_eq!(exec.exec(cfc1_instr), EXEC_COMPLETE);
            let fcsr = exec.core.read_gpr(10) as u32;
            assert_eq!((fcsr >> expected_bit) & 1, 1, "cc{cc} not visible in FCSR readback");

            exec.core.set_fpu_cc(cc, false);
            assert_eq!(exec.core.read_fpu_control(31) >> expected_bit & 1, 0);
        }

        // Multiple cc bits set simultaneously must all coexist in one FCSR read.
        exec.core.set_fpu_cc(0, true);
        exec.core.set_fpu_cc(2, true);
        exec.core.set_fpu_cc(7, true);
        let fcsr = exec.core.read_fpu_control(31);
        assert_eq!((fcsr >> 23) & 1, 1, "cc0");
        assert_eq!((fcsr >> 26) & 1, 1, "cc2");
        assert_eq!((fcsr >> 31) & 1, 1, "cc7");
        assert_eq!(exec.core.get_fpu_cc(1), false);
        assert_eq!(exec.core.get_fpu_cc(3), false);

        // Writing FCSR directly (ctc1 $31) must also make cc1..cc7 visible to
        // get_fpu_cc()/BC1, not just cc0.
        exec.core.write_gpr(11, (1u64 << 23) | (1u64 << 30)); // cc0 and cc6
        let ctc1_instr = make_cop1_move(RS_CTC1, 11, 31);
        assert_eq!(exec.exec(ctc1_instr), EXEC_COMPLETE);
        assert!(exec.core.get_fpu_cc(0));
        assert!(exec.core.get_fpu_cc(6));
        assert!(!exec.core.get_fpu_cc(2));

        // FCCR (control reg 25) must round-trip the same 8 condition bits as FCSR.
        let fccr = exec.core.read_fpu_control(25);
        assert_eq!(fccr & 0x1, 1, "FCCR cc0");
        assert_eq!((fccr >> 6) & 0x1, 1, "FCCR cc6");
        exec.core.write_fpu_control(25, 0xFF);
        for cc in 0u32..8 {
            assert!(exec.core.get_fpu_cc(cc), "cc{cc} should be set after FCCR write");
        }
    }

    /// Same shape as `MockMemory`, but with a real per-page gen counter —
    /// used only by `test_r4000cache_step_sequence`, the one test in this
    /// file that actually wants jitv2 dispatch to fire. Every other test
    /// uses the shared `MockMemory` via `create_executor`/friends, which
    /// disable every jitv2 gate at the executor level (see
    /// `disable_jitv2`'s doc comment) so jitv2 never intercepts them.
    #[cfg(feature = "jitv2")]
    struct JitCapableMockMemory {
        data: Mutex<HashMap<u64, u8>>,
        gens: Mutex<HashMap<u32, Box<std::sync::atomic::AtomicU64>>>,
    }

    #[cfg(feature = "jitv2")]
    impl JitCapableMockMemory {
        fn new() -> Self {
            Self { data: Mutex::new(HashMap::new()), gens: Mutex::new(HashMap::new()) }
        }
        fn set_double(&self, addr: u64, val: u64) {
            for (i, b) in val.to_be_bytes().iter().enumerate() {
                self.data.lock().unwrap().insert(addr + i as u64, *b);
            }
        }
        fn get_word(&self, addr: u64) -> u32 {
            let mut bytes = [0u8; 4];
            for i in 0..4 { bytes[i] = *self.data.lock().unwrap().get(&(addr + i as u64)).unwrap_or(&0); }
            u32::from_be_bytes(bytes)
        }
        fn get_double(&self, addr: u64) -> u64 {
            let mut bytes = [0u8; 8];
            for i in 0..8 { bytes[i] = *self.data.lock().unwrap().get(&(addr + i as u64)).unwrap_or(&0); }
            u64::from_be_bytes(bytes)
        }
    }

    #[cfg(feature = "jitv2")]
    impl BusDevice for JitCapableMockMemory {
        fn read8(&self, addr: u64) -> BusRead8 {
            BusRead8::ok(*self.data.lock().unwrap().get(&(addr as u64)).unwrap_or(&0))
        }
        fn write8(&self, addr: u64, val: u8) -> u32 { self.data.lock().unwrap().insert(addr as u64, val); BUS_OK }
        fn read16(&self, addr: u64) -> BusRead16 {
            let a = (addr & !1) as u64;
            let mut b = [0u8; 2];
            for i in 0..2 { b[i] = *self.data.lock().unwrap().get(&(a + i as u64)).unwrap_or(&0); }
            BusRead16::ok(u16::from_be_bytes(b))
        }
        fn write16(&self, addr: u64, val: u16) -> u32 {
            let a = (addr & !1) as u64;
            for (i, b) in val.to_be_bytes().iter().enumerate() { self.data.lock().unwrap().insert(a + i as u64, *b); }
            BUS_OK
        }
        fn read32(&self, addr: u64) -> BusRead32 { BusRead32::ok(self.get_word((addr & !3) as u64)) }
        fn write32(&self, addr: u64, val: u32) -> u32 {
            let a = (addr & !3) as u64;
            for (i, b) in val.to_be_bytes().iter().enumerate() { self.data.lock().unwrap().insert(a + i as u64, *b); }
            BUS_OK
        }
        fn read64(&self, addr: u64) -> BusRead64 { BusRead64::ok(self.get_double((addr & !7) as u64)) }
        fn write64(&self, addr: u64, val: u64) -> u32 { self.set_double((addr & !7) as u64, val); BUS_OK }
        fn gen_ptr(&self, addr: u64) -> *const std::sync::atomic::AtomicU64 {
            let page = (addr / crate::jitv2::PAGE_SIZE as u64) as u32;
            let mut gens = self.gens.lock().unwrap();
            let counter = gens.entry(page).or_insert_with(|| Box::new(std::sync::atomic::AtomicU64::new(0)));
            counter.as_ref() as *const std::sync::atomic::AtomicU64
        }
        fn code_page(&self, addr: u64) -> Option<crate::traits::CodePage> {
            Some(crate::traits::CodeKey::flat_page(addr, self.gen_ptr(addr)))
        }
    }

    #[test]
    #[cfg(feature = "jitv2")]
    fn test_r4000cache_step_sequence() {
        // Exercise the full R4400Cache path: kseg0 fetch → L2 fill → L1I fill → exec_decoded.
        // PC 0x80000000 → phys 0x00000000 (kseg0, cacheable). Uses
        // JitCapableMockMemory (not the shared MockMemory) plus
        // install_jit_hooks specifically so jitv2 dispatch is exercisable
        // here, unlike every other test in this file.
        let mem = Arc::new(JitCapableMockMemory::new());
        let mem_bus: Arc<dyn BusDevice> = mem.clone();
        let cfg = MipsCpuConfig::indy();
        let mut exec: MipsExecutor<PassthroughTlb, R4400Cache> = MipsExecutor::new(mem_bus, PassthroughTlb::default(), &cfg);
        exec.install_jit_hooks();

        // Write instructions into memory as big-endian u32s packed into u64 chunks.
        // Offset 0:  ADDIU r1, r0, 42
        // Offset 4:  ADDIU r2, r0, 7
        // Offset 8:  ADDU  r3, r1, r2
        // Offset 12: NOP (SLL r0,r0,0)
        let addiu_r1 = make_i(OP_ADDIU as u32, 0, 1, 42);
        let addiu_r2 = make_i(OP_ADDIU as u32, 0, 2, 7);
        let addu_r3  = make_r(OP_SPECIAL as u32, 1, 2, 3, 0, FUNCT_ADDU as u32);
        let nop      = 0u32;

        // L2 fills via read64; pack two instructions per 8-byte chunk (big-endian MIPS)
        mem.set_double(0,  ((addiu_r1 as u64) << 32) | addiu_r2 as u64);
        mem.set_double(8,  ((addu_r3  as u64) << 32) | nop as u64);

        // kseg0 PC must be sign-extended to 64-bit (0x80000000 has sign bit set)
        let pc_base: u64 = 0xFFFFFFFF80000000;
        exec.core.pc = pc_base;

        assert_eq!(exec.step_int(), EXEC_COMPLETE, "ADDIU r1,r0,42");
        assert_eq!(exec.core.read_gpr(1), 42,  "r1 should be 42");

        assert_eq!(exec.step_int(), EXEC_COMPLETE, "ADDIU r2,r0,7");
        assert_eq!(exec.core.read_gpr(2), 7,   "r2 should be 7");

        assert_eq!(exec.step_int(), EXEC_COMPLETE, "ADDU r3,r1,r2");
        assert_eq!(exec.core.read_gpr(3), 49,  "r3 should be 49");

        // Re-execute the same sequence — this time all three instructions hit L1I
        // (same virtual address, same cache line still valid).
        exec.core.pc = pc_base;
        exec.core.write_gpr(1, 0);
        exec.core.write_gpr(2, 0);
        exec.core.write_gpr(3, 0);
        assert_eq!(exec.step_int(), EXEC_COMPLETE, "cache-hit ADDIU r1,r0,42");
        assert_eq!(exec.core.read_gpr(1), 42);
        assert_eq!(exec.step_int(), EXEC_COMPLETE, "cache-hit ADDIU r2,r0,7");
        assert_eq!(exec.core.read_gpr(2), 7);
        assert_eq!(exec.step_int(), EXEC_COMPLETE, "cache-hit ADDU r3,r1,r2");
        assert_eq!(exec.core.read_gpr(3), 49);
    }

    #[test]
    fn test_decoded_instr_size() {
        // DecodedInstr lives in the flat L2 decoded-instruction array (SIZE/4
        // entries — hundreds of thousands at the default 1MB L2), so any growth
        // here multiplies across the whole array and degrades cache-line packing
        // for every fetch, not just branches. A prior attempt to add delay-slot
        // fusion lookahead as `next: Option<u32>` grew this from 24 to 32 bytes
        // (Option<u32> can't be niche-packed) and measurably regressed
        // whetstone/dhrystone. The flags-byte + transient-imm design must not
        // reintroduce that growth.
        assert_eq!(std::mem::size_of::<DecodedInstr>(), 24, "DecodedInstr grew past its 24-byte budget");
    }

    #[test]
    #[cfg(feature = "opcodefusion")]
    fn test_branch_nop_fusion() {
        // Exercise the fused branch+NOP-delay-slot path (see FLAG_IMM_IS_NEXT):
        // BEQ/BNE/JR taken through the real I-cache with a literal NOP in the
        // delay slot must jump straight to the target in one step(), never
        // setting in_delay_slot, and must still execute a normal instruction
        // placed after the NOP when not taken.
        let (mut exec, mem) = create_executor_with_r4000cache();
        let pc_base: u64 = 0xFFFFFFFF80000000;

        // Offset 0:  BEQ r0, r0, +3 (always taken -> offset 0 + 4 + 3*4 = 16)
        // Offset 4:  NOP (delay slot, fused away)
        // Offset 8:  ADDIU r1, r0, 111  (must NOT execute — skipped by the branch)
        // Offset 12: ADDIU r2, r0, 222  (must NOT execute)
        // Offset 16: ADDIU r3, r0, 42   (branch target)
        let beq_taken = make_i(OP_BEQ as u32, 0, 0, 3);
        let nop = 0u32;
        let addiu_r1 = make_i(OP_ADDIU as u32, 0, 1, 111);
        let addiu_r2 = make_i(OP_ADDIU as u32, 0, 2, 222);
        let addiu_r3 = make_i(OP_ADDIU as u32, 0, 3, 42);
        mem.set_double(0,  ((beq_taken as u64) << 32) | nop as u64);
        mem.set_double(8,  ((addiu_r1 as u64) << 32) | addiu_r2 as u64);
        mem.set_double(16, ((addiu_r3 as u64) << 32) | nop as u64);

        // Not-taken case lives in a separate 128-byte L2 line (offset 128+) so
        // writing it doesn't mutate a line that's already been fetched/cached
        // above — memory must be written before it's ever fetched, same as real
        // hardware requires a cache flush for genuinely self-modifying code.
        let bne_never = make_i(OP_BNE as u32, 0, 0, 3);
        mem.set_double(128, ((bne_never as u64) << 32) | nop as u64);
        mem.set_double(136, ((addiu_r1 as u64) << 32) | nop as u64);

        // JR ra fused case in its own line too.
        let jr_ra = make_r(OP_SPECIAL as u32, 31, 0, 0, 0, FUNCT_JR as u32);
        mem.set_double(256, ((jr_ra as u64) << 32) | nop as u64);

        exec.core.pc = pc_base;
        let s = exec.step_int();
        assert_eq!(s, EXEC_COMPLETE, "fused taken BEQ sets PC directly, no delay slot");
        assert_eq!(exec.core.pc, pc_base + 16, "PC should jump straight to branch target");
        assert!(!exec.core.in_delay_slot, "fused path must never set in_delay_slot");

        let s = exec.step_int();
        assert_eq!(s, EXEC_COMPLETE, "ADDIU r3,r0,42");
        assert_eq!(exec.core.read_gpr(3), 42);
        assert_eq!(exec.core.read_gpr(1), 0, "skipped ADDIU r1 must not have executed");
        assert_eq!(exec.core.read_gpr(2), 0, "skipped ADDIU r2 must not have executed");

        // Not-taken case: BNE r0,r0 (never taken) + NOP delay slot, then a real
        // instruction right after — must execute (PC+=8 skip of branch+NOP only).
        exec.core.pc = pc_base + 128;
        exec.core.write_gpr(1, 0);
        exec.step_int();
        assert_eq!(exec.core.pc, pc_base + 136, "PC should skip branch+NOP (PC+=8)");
        assert!(!exec.core.in_delay_slot);
        assert_eq!(exec.step_int(), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 111, "instruction after skipped NOP must execute");

        // JR ra fused with NOP delay slot: unconditional, PC=target directly.
        exec.core.pc = pc_base + 256;
        exec.core.write_gpr(31, pc_base + 300);
        let s = exec.step_int();
        assert_eq!(s, EXEC_COMPLETE, "fused JR sets PC directly");
        assert_eq!(exec.core.pc, pc_base + 300, "PC should jump straight to r31");
        assert!(!exec.core.in_delay_slot);
    }

    #[test]
    #[cfg(feature = "opcodefusion")]
    fn test_branch_nop_fusion_self_modifying_delay_slot() {
        // If the delay slot word is rewritten AFTER the branch has already been
        // fetched/decoded once (picking the fused handler), the writeback path
        // must mark the branch's slot FLAG_NOT_DECODED again — otherwise the
        // cached fused handler pointer goes stale and the newly-written
        // delay-slot instruction would be silently skipped forever.
        let (mut exec, mem) = create_executor_with_r4000cache();
        let pc_base: u64 = 0xFFFFFFFF80000000;

        let beq_taken = make_i(OP_BEQ as u32, 0, 0, 3);
        let nop = 0u32;
        let addiu_r3 = make_i(OP_ADDIU as u32, 0, 3, 42);
        mem.set_double(0, ((beq_taken as u64) << 32) | nop as u64);
        mem.set_double(16, ((addiu_r3 as u64) << 32) | nop as u64);

        // First execution: decode-time fusion picks exec_beq_nop.
        exec.core.pc = pc_base;
        exec.step_int();
        assert_eq!(exec.core.pc, pc_base + 16);
        exec.step_int();
        assert_eq!(exec.core.read_gpr(3), 42);

        // Now overwrite the delay slot (offset 4) with a real instruction via the
        // standard self-modifying-code idiom real guest code must use: SW, then
        // CACHE Hit_Writeback_Invalidate (D) to push the store to L2, then CACHE
        // Hit_Invalidate (I) so the next fetch re-reads L2 instead of a stale
        // I-cache line. A raw backing-memory poke wouldn't be visible to the
        // cache at all — this exercises the real invalidation path in
        // writeback_l1d_line that syncs l2.instrs (and, via our fetch() change,
        // recomputes `next` and forces a re-decode).
        let addiu_r1 = make_i(OP_ADDIU as u32, 0, 1, 77);
        exec.core.write_gpr(4, addiu_r1 as u64);
        exec.core.write_gpr(5, pc_base);
        let sw = make_i(OP_SW, 5, 4, 4); // SW r4, 4(r5)
        assert_eq!(exec.exec(sw), EXEC_COMPLETE);
        let cache_hwbinv_d = make_i(OP_CACHE, 5, C_HWBINV | CACH_PD, 4);
        assert_eq!(exec.exec(cache_hwbinv_d), EXEC_COMPLETE);
        let cache_hinv_i = make_i(OP_CACHE, 5, C_HINV | CACH_PI, 4);
        assert_eq!(exec.exec(cache_hinv_i), EXEC_COMPLETE);

        exec.core.pc = pc_base;
        exec.core.write_gpr(1, 0);
        exec.core.write_gpr(3, 0);
        let s = exec.step_int();
        assert!(exec.core.in_delay_slot, "must re-decode as unfused branch once delay slot is no longer a NOP");
        assert_eq!(exec.core.delay_slot_target, pc_base + 16);
        let s2 = exec.step_int();
        assert_eq!(s2, EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 77, "rewritten delay-slot instruction must execute, not be skipped");
    }

    #[test]
    #[cfg(feature = "opcodefusion")]
    fn test_lui_ori_addiu_fusion() {
        // LUI+ORI and LUI+ADDIU are the standard 32-bit-immediate materialization
        // idiom (`lui rX,hi; {ori,addiu} rX,rX,lo`) and should fuse into a single
        // handler call (exec_lui_imm32 / exec_lui_simm32) when the second
        // instruction is same-register. Neither ORI nor ADDIU can fault, so
        // there's no exception-exclusion concern like with branch delay slots.
        let (mut exec, mem) = create_executor_with_r4000cache();
        let pc_base: u64 = 0xFFFFFFFF80000000;

        // All instruction words are written before the first fetch touches this
        // L2 line — writing to `mem` after a line is cached doesn't invalidate
        // it (that's what real self-modifying code needs an explicit CACHE flush
        // for; see test_branch_nop_fusion_self_modifying_delay_slot), so every
        // word this test depends on must be in place up front.
        //
        // Offset 0:  LUI v1, 0xa874 ; ORI v1, v1, 0x74f0 (no carry: bit15 of lo
        //            set, but ORI never carries — just verifies OR-combine).
        // Offset 8:  LUI v0, 0x1234 ; ADDIU v0, v0, 0x5678 (lo16 bit15 clear: no carry).
        // Offset 16: LUI v0, 0x1234 ; ADDIU v0, v0, 0xFFFF (lo16 = -1: carries,
        //            borrowing 1 from the hi16 half — must match exec_addiu's
        //            wrapping-add semantics exactly, not a naive OR).
        // Offset 24: LUI v0, 0x1234 ; ADDIU v1, v0, 0x5678 — different DEST
        //            register (v1 vs v0) — must NOT fuse.
        // Offset 32: NOP NOP (landing pad for the unfused case above).
        let lui = make_i(OP_LUI as u32, 0, 3, 0xa874);
        let ori = make_i(OP_ORI as u32, 3, 3, 0x74f0);
        let lui2 = make_i(OP_LUI as u32, 0, 2, 0x1234);
        let addiu2 = make_i(OP_ADDIU as u32, 2, 2, 0x5678);
        let lui3 = make_i(OP_LUI as u32, 0, 2, 0x1234);
        let addiu3 = make_i(OP_ADDIU as u32, 2, 2, 0xFFFF);
        let lui4 = make_i(OP_LUI as u32, 0, 2, 0x1234);
        let addiu4 = make_i(OP_ADDIU as u32, 2, 3, 0x5678);
        let nop = 0u32;
        mem.set_double(0, ((lui as u64) << 32) | ori as u64);
        mem.set_double(8, ((lui2 as u64) << 32) | addiu2 as u64);
        mem.set_double(16, ((lui3 as u64) << 32) | addiu3 as u64);
        mem.set_double(24, ((lui4 as u64) << 32) | addiu4 as u64);
        mem.set_double(32, ((nop as u64) << 32) | nop as u64);

        exec.core.pc = pc_base;
        let s = exec.step_int();
        assert_eq!(s, EXEC_COMPLETE, "fused LUI+ORI should complete in one step");
        assert_eq!(exec.core.pc, pc_base + 8, "PC should skip both fused instructions");
        assert_eq!(exec.core.read_gpr(3) as u32, 0xa87474f0);
        // Upper 32 bits: LUI's result is sign-extended (0xa874<<16 has bit31 set),
        // and ORI never touches or clears the upper bits — must still be all 1s.
        assert_eq!(exec.core.read_gpr(3), 0xFFFFFFFFa87474f0);

        let s = exec.step_int();
        assert_eq!(s, EXEC_COMPLETE, "fused LUI+ADDIU should complete in one step");
        assert_eq!(exec.core.pc, pc_base + 16);
        assert_eq!(exec.core.read_gpr(2), 0x12345678);

        let s = exec.step_int();
        assert_eq!(s, EXEC_COMPLETE);
        assert_eq!(exec.core.pc, pc_base + 24);
        // lui=0x12340000, addiu adds sign_extend(0xFFFF)=-1 -> 0x1233FFFF
        assert_eq!(exec.core.read_gpr(2), 0x1233FFFF);

        exec.core.pc = pc_base + 24;
        exec.core.write_gpr(2, 0);
        exec.core.write_gpr(3, 0);
        let s = exec.step_int();
        assert_eq!(s, EXEC_COMPLETE, "unfused LUI should report plain EXEC_COMPLETE");
        assert_eq!(exec.core.pc, pc_base + 28, "unfused: PC advances by 4, not 8");
        // 0x1234's bit 15 is clear, so LUI's sign-extension is a no-op here.
        assert_eq!(exec.core.read_gpr(2), 0x0000000012340000, "LUI alone must have run");
        let s2 = exec.step_int();
        assert_eq!(s2, EXEC_COMPLETE);
        assert_eq!(exec.core.pc, pc_base + 32);
        assert_eq!(exec.core.read_gpr(3), 0x12345678, "ADDIU v1,v0,0x5678 using v0 set by LUI");
    }

    #[test]
    #[cfg(feature = "opcodefusion")]
    fn test_addr_calc_load_store_fusion() {
        // ADDU/SUBU/ADDIU immediately followed by a load/store using the
        // arithmetic op's destination as base register should fuse into one
        // handler call (exec_addu_ls/exec_subu_ls/exec_addiu_ls), skipping the
        // separate fetch/decode of the load/store — any offset is fine, the
        // fused handler reads the load/store's own offset field.
        let (mut exec, mem) = create_executor_with_r4000cache();
        let pc_base: u64 = 0xFFFFFFFF80000000;
        let nop = 0u32;

        // Offset 0: ADDIU t0, a0, 4 ; LW v0, 8(t0)  (nonzero base-calc imm AND
        // nonzero load offset, to prove neither is dropped).
        let addiu = make_i(OP_ADDIU as u32, 4 /*a0*/, 8 /*t0*/, 4);
        let lw = make_i(OP_LW as u32, 8 /*t0*/, 2 /*v0*/, 8);
        mem.set_double(0, ((addiu as u64) << 32) | lw as u64);

        // Offset 8: ADDU t1, a0, a1 ; SW v0, 0(t1)
        let addu = make_r(OP_SPECIAL as u32, 4, 5, 9 /*t1*/, 0, FUNCT_ADDU as u32);
        let sw = make_i(OP_SW, 9 /*t1*/, 2 /*v0*/, 0);
        mem.set_double(8, ((addu as u64) << 32) | sw as u64);

        // Backing memory for the LW at effective address a0(4)+4+8.
        let base_addr = 0x2000u64;
        mem.set_word(base_addr + 4 + 8, 0xCAFEF00D);
        mem.set_double(16, ((nop as u64) << 32) | nop as u64); // landing pad

        exec.core.write_gpr(4 /*a0*/, base_addr);
        exec.core.pc = pc_base;
        let s = exec.step_int();
        assert_eq!(s, EXEC_COMPLETE, "fused ADDIU+LW should report plain EXEC_COMPLETE");
        assert_eq!(exec.core.pc, pc_base + 8, "PC should skip both fused instructions");
        assert_eq!(exec.core.read_gpr(8 /*t0*/), base_addr + 4, "ADDIU result must still be written");
        // 0xCAFEF00D has bit 31 set, so LW sign-extends to 64 bits.
        assert_eq!(exec.core.read_gpr(2 /*v0*/), 0xFFFFFFFFCAFEF00D, "LW must load through the fused address");

        exec.core.write_gpr(5 /*a1*/, 0x10);
        let s = exec.step_int();
        assert_eq!(s, EXEC_COMPLETE, "fused ADDU+SW should report plain EXEC_COMPLETE");
        assert_eq!(exec.core.pc, pc_base + 16);
        assert_eq!(exec.core.read_gpr(9 /*t1*/), base_addr + 0x10);
        assert_eq!(mem.get_word(base_addr + 0x10), 0xCAFEF00D, "SW must store v0 through the fused address");
    }

    #[test]
    #[cfg(feature = "opcodefusion")]
    fn test_addr_calc_load_store_fusion_fault() {
        // A fused pair whose load/store faults (misaligned access here, for
        // simplicity) must report the exception, and cp0_epc must point at
        // the LOAD/STORE's own address — not the address-calc instruction's —
        // exactly as if the two had executed unfused. This is why the fused
        // handler advances PC by 4 for the address-calc BEFORE running the
        // load/store: handle_exception reads self.core.pc directly.
        let (mut exec, mem) = create_executor_with_r4000cache();
        let pc_base: u64 = 0xFFFFFFFF80000000;

        // ADDIU t0, a0, 0 ; LW v0, 1(t0)  -- offset 1 misaligns any word base.
        let addiu = make_i(OP_ADDIU as u32, 4, 8, 0);
        let lw = make_i(OP_LW as u32, 8, 2, 1);
        mem.set_double(0, ((addiu as u64) << 32) | lw as u64);

        exec.core.write_gpr(4, 0x3000);
        exec.core.pc = pc_base;
        let s = exec.step_int();
        assert!(s & EXEC_IS_EXCEPTION != 0, "misaligned fused load must fault");
        assert_eq!((s >> 2) & 0x1F, EXC_ADEL);
        assert_eq!(exec.core.cp0_epc, pc_base + 4,
            "cp0_epc must point at the LOAD's address (pc_base+4), not the ADDIU's (pc_base)");
        assert_eq!(exec.core.read_gpr(8), 0x3000, "ADDIU result must still have been written before the fault");
    }

    #[test]
    #[cfg(feature = "opcodefusion")]
    fn test_addr_calc_load_store_fusion_retry() {
        // A device that answers a fused pair's load with BUS_BUSY (IMPACT's
        // registers do while its FIFO is full) wants a retry, not an
        // exception. The pair must return EXEC_RETRY with PC on the load and
        // the ADDU retired, and the next step must run only the load. #270:
        // the IP22 PROM took this as an ExcCode 0 exception and panicked.
        let (mut exec, mem) = create_executor_with_r4000cache();
        let pc_base: u64 = 0xFFFFFFFF80000000;
        let nop = 0u32;

        // ADDU t0, a0, a1 ; LBU v0, 3(t0)   (the PROM's own pattern)
        let addu = make_r(OP_SPECIAL as u32, 4, 5, 8, 0, FUNCT_ADDU as u32);
        let lbu = make_i(OP_LBU as u32, 8, 2, 3);
        mem.set_double(0, ((addu as u64) << 32) | lbu as u64);
        mem.set_double(8, ((nop as u64) << 32) | nop as u64);

        // Uncached (kseg1), so the read reaches the device on every try.
        mem.set_byte(0x5003, 0x5A);
        *mem.busy_once.lock().unwrap() = Some(0x5003);
        exec.core.write_gpr(4, 0xFFFFFFFFA0005000);
        exec.core.write_gpr(5, 0);
        let cause = exec.core.cp0_cause;

        exec.core.pc = pc_base;
        let s = exec.step_int();
        assert_eq!(s, crate::mips_exec::EXEC_RETRY, "a busy device is a retry, not an exception");
        assert_eq!(exec.core.pc, pc_base + 4, "PC must stay on the load");
        assert_eq!(exec.core.cp0_cause, cause, "no exception may be raised");
        assert_eq!(exec.core.read_gpr(8), 0xFFFFFFFFA0005000, "ADDU has retired");
        assert_eq!(exec.core.read_gpr(2), 0, "the load has not");

        let s = exec.step_int();
        assert_eq!(s, EXEC_COMPLETE, "the retried load completes");
        assert_eq!(exec.core.pc, pc_base + 8);
        assert_eq!(exec.core.read_gpr(2), 0x5A);
    }

    #[test]
    #[cfg(feature = "opcodefusion")]
    fn test_addr_calc_load_store_fusion_in_delay_slot() {
        // If the fused ADDIU+LW is itself sitting in another branch's delay
        // slot, it can't also skip to the load/store — a delay slot is
        // exactly one instruction. Must fall back to plain ADDIU completion
        // (which lets exec_decoded's normal EXEC_COMPLETE-in-delay-slot path
        // redirect PC to delay_slot_target), leaving the LW to be
        // fetched/decoded/executed normally as the real next instruction.
        let (mut exec, mem) = create_executor_with_r4000cache();
        let pc_base: u64 = 0xFFFFFFFF80000000;
        let nop = 0u32;

        // Offset 0: BEQ r0,r0,+3 (always taken -> target = 0+4+3*4 = 16)
        // Offset 4: ADDIU t0,a0,4 ; LW v0,8(t0)   <- delay slot (NOT a NOP,
        //           so branch fusion itself does not kick in here; this is
        //           purely testing addr-calc+load fusion's own delay-slot check)
        // Offset 16: branch target landing pad
        let beq_taken = make_i(OP_BEQ as u32, 0, 0, 3);
        let addiu = make_i(OP_ADDIU as u32, 4, 8, 4);
        let lw = make_i(OP_LW as u32, 8, 2, 8);
        mem.set_double(0, ((beq_taken as u64) << 32) | addiu as u64);
        mem.set_double(8, ((lw as u64) << 32) | nop as u64);
        mem.set_double(16, ((nop as u64) << 32) | nop as u64);

        let base_addr = 0x4000u64;
        mem.set_word(base_addr + 4 + 8, 0xABCD1234);
        exec.core.write_gpr(4, base_addr);

        exec.core.pc = pc_base;
        let s = exec.step_int();
        assert!(exec.core.in_delay_slot, "BEQ taken, real delay slot begins");
        assert_eq!(exec.core.pc, pc_base + 4);

        // Execute the ADDIU (in the delay slot): must NOT fuse away the LW —
        // it should behave like plain ADDIU and let PC redirect to the branch
        // target via the delay-slot mechanism.
        let s2 = exec.step_int();
        assert_eq!(s2, EXEC_COMPLETE, "ADDIU in delay slot falls back to plain completion");
        assert_eq!(exec.core.pc, pc_base + 16, "PC must redirect to branch target, not pc+8");
        assert!(!exec.core.in_delay_slot);
        assert_eq!(exec.core.read_gpr(8), base_addr + 4, "ADDIU result must still be written");
        assert_eq!(exec.core.read_gpr(2), 0, "LW must NOT have executed as part of the fused pair");

        // The LW at offset 8 was never consumed — confirm it's still there
        // and executes normally on its own next time it's reached. (Not
        // reached by falling through here since branch redirected past it;
        // this just documents that the fused handler didn't corrupt/consume
        // that memory word.)
        assert_eq!(mem.get_word(8), lw);
    }

    #[test]
    fn test_virtual_coherency_exception() {
        #[allow(unused_imports)]
        use crate::mips_exec::{MipsExecutor, MipsCpuConfig, EXC_VCED, EXC_VCEI};
        use crate::mips_tlb::PassthroughTlb;
        #[allow(unused_imports)]
        use crate::mips_cache_v2::R4400Cache;
        #[allow(unused_imports)]
        use crate::mips_core::STATUS_KX;
        use crate::traits::{BUS_OK, BUS_VCE};

        let (exec, mem) = create_executor_with_r4000cache();

        // Set up two virtual addresses with different bits [14:12] that map to same physical address
        // Virtual address bits [14:12] become PIdx in L2 cache tag
        //
        // virt1 = 0x0000_0000 (bits [14:12] = 0b000)
        // virt2 = 0x0000_1000 (bits [14:12] = 0b001)
        // Both map to same physical address through PassthroughTlb
        let phys_addr = 0x100000u64;  // Some physical address
        let virt1 = phys_addr;         // PIdx = (phys_addr >> 12) & 0x7 = 0
        let virt2 = phys_addr ^ 0x1000; // PIdx = ((phys_addr ^ 0x1000) >> 12) & 0x7 = 1

        // Store some data at the physical address
        mem.set_word(phys_addr, 0xDEADBEEF);

        // First access with virt1 - this fills L2 with PIdx=0
        let result = exec.cache.read::<4>(virt1, phys_addr);
        assert_eq!(result.status, BUS_OK, "First access should succeed");
        assert_eq!(result.data, 0xDEADBEEF, "First access should return correct data");

        // Second access with virt2 mapping to same phys_addr but different virt PIdx
        // This should trigger VCE because:
        // - L1 miss (different virtual index)
        // - L2 hit (same physical address)
        // - virt PIdx (1) != stored PIdx in L2 tag (0)
        let result = exec.cache.read::<4>(virt2, phys_addr);
        assert_eq!(result.status, BUS_VCE,
                   "Second access with different virtual index should trigger VCE");

        // Test VCEI (instruction fetch)
        mem.set_word(phys_addr + 0x1000, 0x00000000);

        let result = exec.cache.fetch(virt1, phys_addr + 0x1000);
        assert_eq!(result.status, crate::mips_exec::EXEC_COMPLETE, "First fetch should succeed");

        let result = exec.cache.fetch(virt2, phys_addr + 0x1000);
        assert_eq!(result.status, crate::mips_exec::exec_exception_const(crate::mips_exec::EXC_VCEI),
                   "Second fetch with different virtual index should trigger VCEI");
    }

    // Tests verifying correctness of pre-processed imm field in DecodedInstr.
    // Each test exercises a specific encoding path set at decode time.

    #[test]
    fn test_imm_sign_extension() {
        let (mut exec, _) = create_executor();

        // ADDIU with negative immediate: imm = 0xFFFF = -1 sign-extended
        // r1=0 + (-1) = -1 = 0xFFFFFFFFFFFFFFFF
        exec.core.write_gpr(1, 0);
        let instr = make_i(OP_ADDIU, 1, 2, 0xFFFF);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0xFFFFFFFFFFFFFFFF);

        // ADDIU with negative immediate sign-extends to 64-bit result
        // r1=1 + (-2) = -1 = 0xFFFFFFFFFFFFFFFF
        exec.core.write_gpr(1, 1);
        let instr = make_i(OP_ADDIU, 1, 2, 0xFFFE); // -2
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0xFFFFFFFFFFFFFFFF);

        // DADDIU with negative immediate
        exec.core.write_gpr(1, 0x100000000u64);
        let instr = make_i(OP_DADDIU, 1, 2, 0xFFFF); // r1 + (-1)
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0xFFFFFFFF);
    }

    #[test]
    fn test_lui_sign_extension() {
        let (mut exec, _) = create_executor();

        // LUI 0x1234 -> 0x0000000012340000 (positive, no sign extension needed)
        let instr = make_i(OP_LUI, 0, 1, 0x1234);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0x0000000012340000);

        // LUI 0x8000 -> (0x8000 << 16) as i32 = 0x80000000 as i32 = -2147483648
        // sign-extended to 64-bit: 0xFFFFFFFF80000000
        let instr = make_i(OP_LUI, 0, 1, 0x8000);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0xFFFFFFFF80000000);

        // LUI 0xFFFF -> (0xFFFF << 16) as i32 = 0xFFFF0000 as i32 = -65536
        // sign-extended to 64-bit: 0xFFFFFFFFFFFF0000
        let instr = make_i(OP_LUI, 0, 1, 0xFFFF);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0xFFFFFFFFFFFF0000);
    }

    #[test]
    fn test_imm_zero_extension() {
        let (mut exec, _) = create_executor();

        // ANDI with 0xFFFF: zero-extended, not sign-extended.
        // r1 = 0xFFFFFFFFFFFFFFFF; r1 & 0xFFFF = 0x000000000000FFFF
        exec.core.write_gpr(1, 0xFFFFFFFFFFFFFFFF);
        let instr = make_i(OP_ANDI, 1, 2, 0xFFFF);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0x000000000000FFFF);

        // ORI with 0x8000: zero-extended (not sign-extended to 0xFFFFFFFFFFFF8000)
        exec.core.write_gpr(1, 0);
        let instr = make_i(OP_ORI, 1, 2, 0x8000);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0x0000000000008000);

        // XORI with 0xFFFF: zero-extended
        exec.core.write_gpr(1, 0xFFFFFFFFFFFF0000);
        let instr = make_i(OP_XORI, 1, 2, 0xFFFF);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0xFFFFFFFFFFFFFFFF);
    }

    #[test]
    fn test_branch_negative_offset() {
        let (mut exec, _) = create_executor();

        // BEQ with negative offset: branch backwards
        // PC=0x2000, offset=-4 (0xFFFC), target = 0x2004 + (-4)*4 = 0x2004 - 16 = 0x1FF4
        exec.core.pc = 0x2000;
        exec.core.write_gpr(1, 5);
        exec.core.write_gpr(2, 5);
        let instr = make_i(OP_BEQ, 1, 2, 0xFFFC); // -4
        let s = exec.exec(instr);
        assert!(exec.core.in_delay_slot);
        assert_eq!(exec.core.delay_slot_target, 0x2004u64.wrapping_add((-4i64 * 4) as u64));

        // BGTZ with negative offset (not taken because rs=0)
        exec.core.pc = 0x2000;
        exec.core.write_gpr(1, 0);
        let instr = make_i(OP_BGTZ, 1, 0, 0xFFFC);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);

        // BLTZ with negative offset (taken because rs < 0)
        exec.core.pc = 0x2000;
        exec.core.write_gpr(1, (-1i64) as u64);
        let instr = make_i(OP_REGIMM, 1, RT_BLTZ as u32, 0xFFFC);
        let s = exec.exec(instr);
        assert!(exec.core.in_delay_slot);
        assert_eq!(exec.core.delay_slot_target, 0x2004u64.wrapping_add((-4i64 * 4) as u64));
    }

    #[test]
    fn test_j_target_preshifted() {
        let (mut exec, _) = create_executor();

        // J with target=1: address = (PC+4 & ~0x0FFFFFFF) | (1 << 2) = 4
        exec.core.pc = 0x1000;
        let instr = make_j(OP_J, 1);
        let s = exec.exec(instr);
        assert!(exec.core.in_delay_slot);
        assert_eq!(exec.core.delay_slot_target, 4);

        // J with max target=0x3FFFFFF: low 28 bits = 0xFFFFFFFC
        exec.core.pc = 0x1000;
        let instr = make_j(OP_J, 0x3FFFFFF);
        let s = exec.exec(instr);
        assert!(exec.core.in_delay_slot);
        assert_eq!(exec.core.delay_slot_target, (0x1004u64 & 0xFFFFFFFF_F0000000) | 0x0FFFFFFC);

        // JAL saves return address
        exec.core.pc = 0x1000;
        let instr = make_j(OP_JAL, 0x100);
        let s = exec.exec(instr);
        assert!(exec.core.in_delay_slot);
        assert_eq!(exec.core.delay_slot_target, (0x1004u64 & 0xFFFFFFFF_F0000000) | 0x400);
        assert_eq!(exec.core.read_gpr(31), 0x1008);
    }

    #[test]
    fn test_sltiu_sign_extended_unsigned_compare() {
        let (mut exec, _) = create_executor();

        // SLTIU: imm=0xFFFF sign-extends to 0xFFFFFFFFFFFFFFFF (max u64).
        // Any rs < 0xFFFFFFFFFFFFFFFF should set rt=1.
        exec.core.write_gpr(1, 0);
        let instr = make_i(OP_SLTIU, 1, 2, 0xFFFF);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1); // 0 < 0xFFFFFFFFFFFFFFFF

        // rs = 0xFFFFFFFFFFFFFFFF should NOT be less than 0xFFFFFFFFFFFFFFFF
        exec.core.write_gpr(1, 0xFFFFFFFFFFFFFFFF);
        let instr = make_i(OP_SLTIU, 1, 2, 0xFFFF);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0);

        // SLTI: imm=0xFFFF = -1 signed. rs=0 is NOT less than -1 (signed).
        exec.core.write_gpr(1, 0);
        let instr = make_i(OP_SLTI, 1, 2, 0xFFFF);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0); // 0 >= -1

        // rs = -2 IS less than -1.
        exec.core.write_gpr(1, (-2i64) as u64);
        let instr = make_i(OP_SLTI, 1, 2, 0xFFFF);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 1);
    }

    #[test]
    fn test_load_store_negative_offset() {
        let (mut exec, mem) = create_executor();

        // LW with negative offset: base=0x1010, offset=-16 (0xFFF0), addr=0x1000
        mem.set_word(0x1000, 0xDEADBEEF);
        exec.core.write_gpr(1, 0x1010);
        let instr = make_i(OP_LW, 1, 2, 0xFFF0); // -16
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0xFFFFFFFFDEADBEEF); // LW sign-extends

        // SW with negative offset
        exec.core.write_gpr(2, 0x12345678);
        let instr = make_i(OP_SW, 1, 2, 0xFFF0);
        assert_eq!(exec.exec(instr), EXEC_COMPLETE);
        assert_eq!(mem.get_word(0x1000), 0x12345678);
    }

    // =========================================================================
    // FR=0 mode tests
    // =========================================================================
    //
    // In FR=0 the 32 architectural FPRs map onto 16 physical 64-bit slots:
    //   physical fpr[n]  bits 31:0  = FPR(2n)   (even register)
    //   physical fpr[n]  bits 63:32 = FPR(2n+1) (odd register)
    //
    // A double/long in FPR(2n) occupies the entire 64-bit even slot.
    // Only even registers may be used as double/long operands.

    // Helper: switch executor to FR=0 (CU1 set, FR clear)
    fn setup_fr0(exec: &mut MipsExecutor<PassthroughTlb, PassthroughCache>) {
        exec.core.cp0_status = (exec.core.cp0_status | STATUS_CU1) & !STATUS_FR;
        exec.update_fpr_mode();
    }

    // Helper: switch executor to FR=1 (CU1 set, FR set)
    fn setup_fr1(exec: &mut MipsExecutor<PassthroughTlb, PassthroughCache>) {
        exec.core.cp0_status |= STATUS_CU1 | STATUS_FR;
        exec.update_fpr_mode();
    }

    /// FR=0: odd register (FPR1) is the upper 32 bits of physical slot 0.
    /// Writing FPR1 via MTC1 must land in fpr\[0\] bits 63:32.
    /// Writing FPR0 via MTC1 must land in fpr\[0\] bits 31:0.
    #[test]
    fn test_fr0_register_aliasing_mtc1_mfc1() {
        let (mut exec, _) = create_executor();
        setup_fr0(&mut exec);

        // MTC1 r1 -> FPR0 (even): should write lower half of slot 0
        exec.core.write_gpr(1, 0x3F800000u64); // 1.0f
        assert_eq!(exec.exec(make_cop1_move(RS_MTC1, 1, 0)), EXEC_COMPLETE);

        // MTC1 r2 -> FPR1 (odd): should write upper half of slot 0
        exec.core.write_gpr(2, 0x40000000u64); // 2.0f
        assert_eq!(exec.exec(make_cop1_move(RS_MTC1, 2, 1)), EXEC_COMPLETE);

        // Verify slot 0 contains both words: hi=2.0f lo=1.0f
        assert_eq!(exec.core.fpr[0], 0x40000000_3F800000u64,
            "fpr[0] should hold FPR1 in upper half and FPR0 in lower half");

        // MFC1 FPR0 -> r3: should get lower half (1.0f)
        assert_eq!(exec.exec(make_cop1_move(RS_MFC1, 3, 0)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(3), 0x3F800000u64);

        // MFC1 FPR1 -> r4: should get upper half (2.0f)
        assert_eq!(exec.exec(make_cop1_move(RS_MFC1, 4, 1)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(4), 0x40000000u64);
    }

    /// FR=0: LWC1/SWC1 with odd register accesses upper half of even slot.
    #[test]
    fn test_fr0_lwc1_swc1_odd_register() {
        let (mut exec, mem) = create_executor();
        setup_fr0(&mut exec);

        // LWC1 to FPR3 (odd): loads into upper half of slot 2 (fpr[2])
        mem.set_word(0x1000, 0x40400000); // 3.0f
        exec.core.write_gpr(5, 0x1000);
        assert_eq!(exec.exec(make_i(OP_LWC1, 5, 3, 0)), EXEC_COMPLETE);
        assert_eq!((exec.core.fpr[2] >> 32) as u32, 0x40400000,
            "LWC1 to odd FPR3 should write upper half of slot 2");

        // SWC1 from FPR3 (odd): stores upper half of slot 2
        mem.set_word(0x1004, 0);
        exec.core.write_gpr(6, 0x1004);
        assert_eq!(exec.exec(make_i(OP_SWC1, 6, 3, 0)), EXEC_COMPLETE);
        assert_eq!(mem.get_word(0x1004), 0x40400000);
    }

    /// FR=0: ADD.S with odd source/dest registers uses upper halves correctly.
    #[test]
    fn test_fr0_single_arithmetic_odd_regs() {
        let (mut exec, _) = create_executor();
        setup_fr0(&mut exec);

        // Load 2.5 into FPR1 (odd = upper half of slot 0)
        // Load 3.5 into FPR3 (odd = upper half of slot 2)
        exec.core.write_gpr(1, 2.5f32.to_bits() as u64);
        exec.core.write_gpr(2, 3.5f32.to_bits() as u64);
        assert_eq!(exec.exec(make_cop1_move(RS_MTC1, 1, 1)), EXEC_COMPLETE); // FPR1
        assert_eq!(exec.exec(make_cop1_move(RS_MTC1, 2, 3)), EXEC_COMPLETE); // FPR3

        // ADD.S FPR1 + FPR3 -> FPR5 (odd = upper half of slot 4)
        let add_s = make_cop1_compute(RS_S, 3, 1, 5, FUNCT_FADD);
        assert_eq!(exec.exec(add_s), EXEC_COMPLETE);

        // Read back FPR5 via MFC1
        assert_eq!(exec.exec(make_cop1_move(RS_MFC1, 10, 5)), EXEC_COMPLETE);
        let result = f32::from_bits(exec.core.read_gpr(10) as u32);
        assert_eq!(result, 6.0f32);
    }

    /// FR=0: ADD.D uses the full 64-bit even slot; reg must be even.
    #[test]
    fn test_fr0_double_arithmetic() {
        let (mut exec, _) = create_executor();
        setup_fr0(&mut exec);

        // Write doubles directly into even physical slots
        exec.core.fpr[0] = 2.5f64.to_bits(); // FPR0
        exec.core.fpr[2] = 3.5f64.to_bits(); // FPR2

        // ADD.D FPR0 + FPR2 -> FPR4
        let add_d = make_cop1_compute(RS_D, 2, 0, 4, FUNCT_FADD);
        assert_eq!(exec.exec(add_d), EXEC_COMPLETE);
        assert_eq!(f64::from_bits(exec.core.fpr[4]), 6.0f64);

        // MUL.D FPR0 * FPR2 -> FPR4
        exec.core.fpr[0] = 4.0f64.to_bits();
        exec.core.fpr[2] = 3.0f64.to_bits();
        let mul_d = make_cop1_compute(RS_D, 2, 0, 4, FUNCT_FMUL);
        assert_eq!(exec.exec(mul_d), EXEC_COMPLETE);
        assert_eq!(f64::from_bits(exec.core.fpr[4]), 12.0f64);
    }

    /// FR=0: LDC1/SDC1 load/store the full 64-bit even slot.
    #[test]
    fn test_fr0_ldc1_sdc1() {
        let (mut exec, mem) = create_executor();
        setup_fr0(&mut exec);

        let pi_bits = std::f64::consts::PI.to_bits();
        mem.set_double(0x2000, pi_bits);
        exec.core.write_gpr(1, 0x2000);

        // LDC1 to FPR0 (even): loads into slot 0
        assert_eq!(exec.exec(make_i(OP_LDC1, 1, 0, 0)), EXEC_COMPLETE);
        assert_eq!(exec.core.fpr[0], pi_bits);
        assert_eq!(f64::from_bits(exec.core.fpr[0]), std::f64::consts::PI);

        // SDC1 from FPR0 (even): stores slot 0
        mem.set_double(0x2008, 0);
        exec.core.write_gpr(2, 0x2008);
        assert_eq!(exec.exec(make_i(OP_SDC1, 2, 0, 0)), EXEC_COMPLETE);
        assert_eq!(mem.get_double(0x2008), pi_bits);
    }

    /// FR=0: Writing a double into an even slot makes both halves visible
    /// as the corresponding even/odd single-precision registers.
    #[test]
    fn test_fr0_double_single_aliasing() {
        let (mut exec, _) = create_executor();
        setup_fr0(&mut exec);

        // Write a known bit pattern as a double into FPR0 (even slot 0)
        // lo=0x11111111, hi=0x22222222
        exec.core.fpr[0] = 0x22222222_11111111u64;

        // MFC1 FPR0 -> should get lo word (0x11111111)
        assert_eq!(exec.exec(make_cop1_move(RS_MFC1, 1, 0)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(1), 0x11111111u64);

        // MFC1 FPR1 -> should get hi word (0x22222222)
        assert_eq!(exec.exec(make_cop1_move(RS_MFC1, 2, 1)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(2), 0x22222222u64);

        // Write 0xAAAAAAAA into FPR1 (odd) via MTC1 — only hi changes
        exec.core.write_gpr(3, 0xAAAAAAAAu64);
        assert_eq!(exec.exec(make_cop1_move(RS_MTC1, 3, 1)), EXEC_COMPLETE);
        assert_eq!(exec.core.fpr[0], 0xAAAAAAAA_11111111u64,
            "writing odd FPR1 must update upper half only, leave lower half intact");
    }

    /// Switching FR=1 -> FR=0: data already in even slots is preserved and
    /// accessible as doubles; odd slots are now aliased to upper halves.
    /// Switching FR=0 -> FR=1: even slot data unchanged; upper-half values
    /// written under FR=0 are visible in odd slots under FR=1.
    #[test]
    fn test_fr_mode_switch_aliasing() {
        let (mut exec, _) = create_executor();

        // --- Start in FR=1 ---
        setup_fr1(&mut exec);

        // Write independent values into all four slots 0-3
        exec.core.fpr[0] = 0x00000000_3F800000u64; // fpr[0] lo=1.0f, hi=0
        exec.core.fpr[1] = 0x00000000_40000000u64; // fpr[1] lo=2.0f, hi=0
        exec.core.fpr[2] = 0x00000000_40400000u64; // fpr[2] lo=3.0f, hi=0
        exec.core.fpr[3] = 0x00000000_40800000u64; // fpr[3] lo=4.0f, hi=0

        // Under FR=1: MFC1 FPR1 reads fpr[1] bits 31:0 = 2.0f
        assert_eq!(exec.exec(make_cop1_move(RS_MFC1, 10, 1)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(10), 2.0f32.to_bits() as u64);

        // --- Switch to FR=0 ---
        setup_fr0(&mut exec);

        // slot 0 is unchanged: lo=1.0f, hi=0
        // Under FR=0: FPR0 = lo of slot 0 = 1.0f
        assert_eq!(exec.exec(make_cop1_move(RS_MFC1, 10, 0)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(10), 1.0f32.to_bits() as u64);

        // Under FR=0: FPR1 = hi of slot 0 = 0 (was 0 when we set it in FR=1)
        assert_eq!(exec.exec(make_cop1_move(RS_MFC1, 10, 1)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(10), 0u64);

        // Write 5.0f into FPR1 (odd) via MTC1 under FR=0 -> goes into hi of slot 0
        exec.core.write_gpr(11, 5.0f32.to_bits() as u64);
        assert_eq!(exec.exec(make_cop1_move(RS_MTC1, 11, 1)), EXEC_COMPLETE);
        assert_eq!(exec.core.fpr[0], 0x40A00000_3F800000u64,
            "FR=0 MTC1->FPR1 should write upper half of slot 0");

        // --- Switch back to FR=1 ---
        setup_fr1(&mut exec);

        // slot 0 is now 0x40A00000_3F800000; under FR=1 fpr[0] is untouched
        assert_eq!(exec.core.fpr[0], 0x40A00000_3F800000u64);

        // Under FR=1: MFC1 FPR1 reads fpr[1] bits 31:0 (the original 2.0f)
        assert_eq!(exec.exec(make_cop1_move(RS_MFC1, 10, 1)), EXEC_COMPLETE);
        assert_eq!(exec.core.read_gpr(10), 2.0f32.to_bits() as u64);
    }

    // ================= T1: XTLB refill vector follows the MODE ==============
    //
    // The R4400 chooses between the TLB-refill vector (offset 0x000) and the
    // XTLB-refill vector (0x080) from `Status.KX`/`SX`/`UX` for the mode the
    // miss was taken in — NOT from the shape of the faulting address. IRIX 6.5
    // on IP22 runs with KX=0 (`trap.c`), so nothing we boot exercises this;
    // these tests are the only coverage the fix has. Do not delete them as
    // "untested code" — they ARE the test.
    //
    // Before the fix, `translate_64bit_impl`'s kseg3/ksseg compat arm passed
    // `XTLB=0`, which had two effects, one per use of that const param:
    //   1. wrong vector — a KX=1 kernel's cksseg miss went to 0x000
    //   2. wrong compare width — `vcmp32` drops EntryHi's Region field, so a
    //      cksseg VA could alias an xuseg entry with a colliding VPN2[31:13]
    // Both are asserted below.

    /// Map `va`'s VPN2 to `pfn` at TLB index `index`, global, valid, dirty.
    /// Writes through the real TLBWI path so the shadow/vmap stay coherent.
    fn tlb_map_global(
        exec: &mut MipsExecutor<crate::mips_tlb::MipsTlb, PassthroughCache>,
        index: u32, va: u64, pfn: u64,
    ) {
        // Region + VPN2, exactly as update_tlb_exception_registers commits it.
        const EH_VPN_MASK: u64 = 0xC000_00FF_FFFF_E000;
        exec.core.cp0_index = index;
        exec.core.cp0_pagemask = 0; // 4KB
        exec.core.cp0_entryhi = va & EH_VPN_MASK;
        // Even and odd halves both valid; VA bit 12 picks between them.
        let lo = |p: u64| (p << 6) | (3 << 3) | (1 << 2) | (1 << 1) | 1; // C=3,D,V,G
        exec.core.cp0_entrylo0 = lo(pfn);
        exec.core.cp0_entrylo1 = lo(pfn + 1);
        let tlbwi = (OP_COP0 << 26) | (0x10 << 21) | 0x02;
        assert_eq!(exec.exec(tlbwi), EXEC_COMPLETE);
    }

    /// Put the executor in 64-bit kernel mode with a *live* (not ERL/EXL)
    /// context, so TLB segments actually translate through the TLB.
    fn enter_kx_kernel(exec: &mut MipsExecutor<crate::mips_tlb::MipsTlb, PassthroughCache>) {
        use crate::mips_core::{STATUS_KX, STATUS_ERL, STATUS_EXL};
        exec.core.cp0_status &= !(STATUS_ERL | STATUS_EXL);
        exec.core.cp0_status |= STATUS_KX;
        exec.update_translate_fn();
        assert!(exec.core.is_64bit_mode(), "test setup: KX must give 64-bit mode");
    }

    #[test]
    fn test_xtlb_vector_chosen_by_kx_not_address_shape() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_xtlb_vector_chosen_by_kx_not_address_shape_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_xtlb_vector_chosen_by_kx_not_address_shape_inner() {
        use crate::mips_tlb::MipsTlb;
        use crate::mips_exec::EXEC_IS_XTLB_REFILL;
        use crate::mips_core::STATUS_KX;

        let (mut exec, _mem) = create_executor_with_tlb(MipsTlb::default());

        // A 32-bit-shaped kseg3 address, sign-extended — the compat range.
        // Nothing maps it, so every access below is a refill miss.
        let cksseg = 0xFFFF_FFFF_C000_0000u64;

        // --- KX=1: must take the XTLB vector (0x080) ---
        enter_kx_kernel(&mut exec);
        let st = exec.read_data::<4>(cksseg).expect_err("empty TLB must miss");
        assert_ne!(st & EXEC_IS_TLB_REFILL, 0, "should be a refill miss");
        assert_ne!(st & EXEC_IS_XTLB_REFILL, 0,
            "with KX=1 a kseg3-compat refill miss must vector to XTLB (0x080). \
             The vector follows Status.KX, not the 32-bit shape of the address; \
             this failing means translate_64bit_impl's compat arm passed XTLB=0.");

        // --- KX=0: must take the 32-bit UTLB vector (0x000) ---
        exec.core.cp0_status &= !STATUS_KX;
        exec.update_translate_fn();
        assert!(!exec.core.is_64bit_mode());
        let st = exec.read_data::<4>(cksseg).expect_err("empty TLB must miss");
        assert_ne!(st & EXEC_IS_TLB_REFILL, 0, "should be a refill miss");
        assert_eq!(st & EXEC_IS_XTLB_REFILL, 0,
            "with KX=0 the same address must use the 32-bit refill vector");

        // A true 64-bit xkseg address was already XTLB before the fix; assert
        // it still is, so the change is narrowed to the compat arm.
        enter_kx_kernel(&mut exec);
        let st = exec.read_data::<4>(0xC000_0000_0000_0000u64)
            .expect_err("empty TLB must miss");
        assert_ne!(st & EXEC_IS_XTLB_REFILL, 0, "true xkseg is unchanged: XTLB");
    }

    /// The R10000 picks the refill vector by the missing address's Status bit
    /// (UX, SX or KX; R10000 UM v2.0 pp. 333-334), the R4400 by the current
    /// mode: a 64-bit kernel missing on kuseg takes the 32-bit vector on the
    /// R10000 only. Fix: refill vector.
    #[test]
    fn r10000_refill_vector_follows_the_address_space() {
        use crate::mips_cache_shadow::R10000ShadowCache as R10k;
        use crate::mips_core::{STATUS_ERL, STATUS_EXL, STATUS_SX, STATUS_UX};
        use crate::mips_exec::EXEC_IS_XTLB_REFILL;
        // A kernel-mode read of `va` with `xbits` in Status and an empty TLB:
        // does it miss through the XTLB vector?
        fn xrefill<C: CpuModel + From<Arc<dyn BusDevice>>>(xbits: u32, va: u64) -> bool {
            let mut exec = tlb_exec::<C>(Arc::new(MockMemory::new()));
            exec.set_cp0_status((exec.core.cp0_status & !(STATUS_ERL | STATUS_EXL | STATUS_KX | 0x18)) | xbits);
            let st = exec.read_data::<4>(va).expect_err("empty TLB must miss");
            assert_ne!(st & EXEC_IS_TLB_REFILL, 0);
            st & EXEC_IS_XTLB_REFILL != 0
        }
        on_big_stack(|| {
            assert!(!xrefill::<R10k>(STATUS_KX, 0), "kuseg follows UX");
            assert!(xrefill::<R10k>(STATUS_UX, 0));
            assert!(xrefill::<R4400Cache>(STATUS_KX, 0), "R4400 follows the mode");
            assert!(!xrefill::<R10k>(STATUS_KX, 1 << 62) && xrefill::<R10k>(STATUS_KX | STATUS_SX, 1 << 62), "xsseg follows SX");
            // Compatibility ksseg and xkseg follow KX.
            const CKSSEG: u64 = 0xFFFF_FFFF_C000_0000;
            const XKSEG: u64 = 0xC000_0000_0000_0000;
            assert!(xrefill::<R10k>(STATUS_KX, CKSSEG) && xrefill::<R10k>(STATUS_KX, XKSEG), "kernel space follows KX");
            assert!(xrefill::<R10k>(STATUS_KX | STATUS_UX, 0), "kuseg with UX set");
            // 32-bit kernel: compatibility space refills through 0x000, whatever UX says.
            assert!(!xrefill::<R10k>(0, CKSSEG) && !xrefill::<R10k>(STATUS_UX, CKSSEG));
            assert!(!xrefill::<R10k>(0, 0));
            assert!(!xrefill::<R4400Cache>(STATUS_UX, 0), "R4400 follows the mode");
        });
    }

    #[test]
    fn test_xtlb_compare_width_disambiguates_region_field() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_xtlb_compare_width_disambiguates_region_field_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_xtlb_compare_width_disambiguates_region_field_inner() {
        use crate::mips_tlb::MipsTlb;

        let (mut exec, mem) = create_executor_with_tlb(MipsTlb::default());
        enter_kx_kernel(&mut exec);

        // Two addresses whose VPN2[31:13] are identical but whose Region
        // fields differ: xuseg (R=00) vs kseg3-compat (R=11).
        let xuseg  = 0x0000_0000_C000_0000u64;
        let cksseg = 0xFFFF_FFFF_C000_0000u64;
        assert_eq!((xuseg >> 13) & 0x7FFFF, (cksseg >> 13) & 0x7FFFF,
                   "test setup: the two VAs must collide in VPN2[31:13]");

        // Map ONLY the xuseg one.
        tlb_map_global(&mut exec, 5, xuseg, 0x70);
        mem.set_word(0x70000, 0x1234_5678);

        // The mapped address reads back, confirming the entry is live.
        assert_eq!(exec.read_data::<4>(xuseg).unwrap(), 0x1234_5678,
                   "setup: xuseg VA must hit its own entry");

        // The cksseg address must MISS: same VPN2[31:13], different Region.
        // Before the fix this arm compared with `vcmp32`, which drops Region,
        // so it spuriously hit the xuseg entry and returned that page's data.
        let err = exec.read_data::<4>(cksseg).expect_err(
            "a kseg3-compat VA must NOT alias an xuseg entry that merely \
             collides in VPN2[31:13] — the Region field distinguishes them, \
             and under KX=1 the compare must include it (vcmp64)");
        assert_ne!(err & EXEC_IS_TLB_REFILL, 0, "and it should be a refill miss");
    }

    #[test]
    fn test_tlbp_region_field_symmetry_under_kx() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| { test_tlbp_region_field_symmetry_under_kx_inner(); })
            .unwrap().join().unwrap();
    }
    fn test_tlbp_region_field_symmetry_under_kx_inner() {
        use crate::mips_tlb::MipsTlb;

        let (mut exec, _mem) = create_executor_with_tlb(MipsTlb::default());
        enter_kx_kernel(&mut exec);

        let xuseg  = 0x0000_0000_C000_0000u64;
        let cksseg = 0xFFFF_FFFF_C000_0000u64;
        tlb_map_global(&mut exec, 5, xuseg, 0x70);

        let tlbp = (OP_COP0 << 26) | (0x10 << 21) | 0x08;
        const EH_VPN_MASK: u64 = 0xC000_00FF_FFFF_E000;

        // R=00 (xuseg): finds index 5.
        exec.core.cp0_entryhi = xuseg & EH_VPN_MASK;
        exec.core.cp0_index = 0xFFFF_FFFF;
        assert_eq!(exec.exec(tlbp), EXEC_COMPLETE);
        assert_eq!(exec.core.cp0_index, 5,
                   "TLBP with the entry's own Region must find it");

        // R=11 (kseg3-compat): must report no match.
        //
        // Honest scope note: unlike the two tests above, this one passed
        // BEFORE the T1 fix as well — `exec_tlbp` masks EntryHi with
        // EH_VPN_MASK, so `virt_addr >> 32` is 0xC00000FF, never the
        // 0xFFFFFFFF the old `is_xtlb_address` tested for. The compat arm it
        // was checking is unreachable from a masked EntryHi, so TLBP always
        // took the 64-bit compare. This test is therefore a *consistency*
        // assertion, not a regression test: it pins that TLBP and a real
        // access through `tlb_translate_impl` now agree on Region, which is
        // the property the fix makes true on the access side. Keep it — a
        // future change to either side that breaks the agreement fails here.
        exec.core.cp0_entryhi = cksseg & EH_VPN_MASK;
        exec.core.cp0_index = 0;
        assert_eq!(exec.exec(tlbp), EXEC_COMPLETE);
        assert_eq!(exec.core.cp0_index & 0x8000_0000, 0x8000_0000,
                   "TLBP for a kseg3-compat VPN2 must set the P bit: it differs \
                    from the xuseg entry in Region, so it is not a match");
    }

    // ============ T3: Config.K0 cacheability, per model ====================
    //
    // `Config.K0` and EntryLo's C field share an encoding, but **the two parts
    // decode it differently** — verified against docs/datasheets/cpu/R4000_um2.pdf Table 4-6
    // and docs/"docs/datasheets/cpu/VR5000 User Manual.pdf" Table 6-6:
    //
    //   C | R4400                             | VR5000
    //   --+-----------------------------------+-------------------------------
    //   0 | Reserved                          | Cacheable write-through, no WA
    //   1 | Reserved                          | Cacheable write-through, WA
    //   2 | Uncached                          | Uncached
    //   3 | Cacheable noncoherent             | Cacheable noncoherent
    //   4 | Cacheable coherent exclusive      | Reserved
    //   5 | Cacheable coherent excl-on-write  | Reserved
    //   6 | Cacheable coherent update-on-write| Reserved
    //   7 | Reserved                          | Reserved
    //
    // 4/5/6 are coherent variants on R4400, NOT write-through; the
    // write-through modes are R5000's 0/1 — the encodings R4400 reserves. The
    // two tables are near-mirror images, so a single shared table is wrong for
    // one part or the other.
    //
    // Only 2 and 3 occur in practice (the PROM flips K0 between them around
    // cache work; IRIX maps pages C=3), so these tests are the only coverage
    // for the rest.

    #[test]
    fn test_decode_cache_attr_matches_the_r4400_table() {
        let (exec, _mem) = create_executor(); // PassthroughCache => MIPS4 = false
        type E = MipsExecutor<PassthroughTlb, PassthroughCache>;
        let _ = &exec;

        // R4400 UM Table 4-6.
        for (c, want_cached) in [(0u32, false), (1, false), (2, false), (3, true),
                                 (4, true), (5, true), (6, true), (7, false)] {
            let attr = E::decode_cache_attr(c);
            let cached = attr & 0x7 != crate::mips_exec::TR_UNCACHED;
            assert_eq!(cached, want_cached,
                "R4400 C={c} should be {} per UM Table 4-6",
                if want_cached { "CACHED" } else { "uncached" });
        }
        // The coherent variants decode as coherent, not plain cacheable.
        for c in [4u32, 5, 6] {
            assert_eq!(E::decode_cache_attr(c), crate::mips_exec::TR_CACHEABLE_COH,
                       "R4400 C={c} is a cacheable COHERENT variant");
        }
        assert_eq!(E::decode_cache_attr(3), crate::mips_exec::TR_CACHEABLE);
    }

    #[test]
    fn test_decode_cache_attr_matches_the_r10000_table() {
        type E = MipsExecutor<PassthroughTlb, crate::mips_cache_shadow::R10000ShadowCache>;
        // R10000 UM Table 4-1: MIPS IV, but 4/5 are the coherent algorithms
        // (the O2's IRIX runs KSEG0 with K0=5) and 0/1 are reserved.
        for (c, want) in [(0u32, crate::mips_exec::TR_UNCACHED),
                          (1, crate::mips_exec::TR_UNCACHED),
                          (2, crate::mips_exec::TR_UNCACHED),
                          (3, crate::mips_exec::TR_CACHEABLE),
                          (4, crate::mips_exec::TR_CACHEABLE_COH),
                          (5, crate::mips_exec::TR_CACHEABLE_COH),
                          (6, crate::mips_exec::TR_UNCACHED),
                          (7, crate::mips_exec::TR_UNCACHED)] {
            assert_eq!(E::decode_cache_attr(c), want, "R10000 C={c} per UM Table 4-1");
        }
    }

    /// A mapped page decodes its C field with the model's table, as KSEG0
    /// does. The Octane's IRIX maps every user page C=4; when the TLB read
    /// that as uncached, each user fetch, load and store went to the bus.
    #[test]
    fn test_a_mapped_page_uses_the_models_cache_attr_table() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                use crate::mips_cache_shadow::R10000ShadowCache;
                use crate::mips_tlb::MipsTlb;
                fn cached<C: CpuModel + From<Arc<dyn BusDevice>>>(c: u64) -> bool {
                    let mem: Arc<dyn BusDevice> = Arc::new(MockMemory::new());
                    let mut exec = MipsExecutor::<MipsTlb, C>::new(mem, MipsTlb::default(), &MipsCpuConfig::indy());
                    disable_jitv2(&mut exec);
                    // Out of reset ERL makes kuseg an uncached identity window.
                    exec.core.cp0_status &= !crate::mips_core::STATUS_ERL;
                    exec.resync_privilege_state();
                    exec.core.cp0_index = 3;
                    exec.core.cp0_pagemask = 0;
                    exec.core.cp0_entryhi = 0x100 << 13;
                    exec.core.cp0_entrylo0 = (0x50 << 6) | (c << 3) | (1 << 2) | (1 << 1);
                    exec.core.cp0_entrylo1 = 0;
                    assert_eq!(exec.exec((OP_COP0 << 26) | (0x10 << 21) | 0x02), EXEC_COMPLETE);
                    let tr = exec.debug_translate(0x100 << 13);
                    assert!(!tr.is_exception(), "C={c}: the page must translate");
                    assert_eq!(tr.phys, 0x50000, "C={c}: through the TLB");
                    tr.is_cached()
                }
                assert!(cached::<R10000ShadowCache>(4), "R10000 C=4 is coherent, cached");
                assert!(cached::<R10000ShadowCache>(5), "R10000 C=5 is coherent, cached");
                assert!(!cached::<R10000ShadowCache>(6), "R10000 C=6 is reserved");
                assert!(cached::<R4400Cache>(6), "R4400 C=6 is coherent update-on-write");
                assert!(cached::<PassthroughCacheM4>(0), "R5000 C=0 is write-through, cached");
                assert!(!cached::<PassthroughCacheM4>(4), "R5000 C=4 is reserved");
            })
            .unwrap().join().unwrap();
    }

    /// xkphys takes its C field from address bits 61:59 with the same table.
    #[test]
    fn test_xkphys_uses_the_models_cache_attr_table() {
        type E = MipsExecutor<PassthroughTlb, crate::mips_cache_shadow::R10000ShadowCache>;
        let mem: Arc<dyn BusDevice> = Arc::new(MockMemory::new());
        let mut exec = E::new(mem, PassthroughTlb::default(), &MipsCpuConfig::indy());
        disable_jitv2(&mut exec);
        exec.core.cp0_status |= STATUS_KX;
        exec.resync_privilege_state();
        for (va, want) in [(0x9000_0000_2000_0000u64, false), (0x9800_0000_2000_0000, true),
                           (0xa000_0000_2000_0000, true), (0xa800_0000_2000_0000, true),
                           (0xb800_0000_2000_0000, false)] {
            let tr = exec.debug_translate(va);
            assert!(!tr.is_exception(), "{va:#x} must translate");
            assert_eq!(tr.is_cached(), want, "{va:#x}");
            assert_eq!(tr.phys, 0x2000_0000, "{va:#x}");
        }
    }

    #[test]
    fn test_decode_cache_attr_matches_the_vr5000_table() {
        let (exec, _mem) = create_executor_m4(); // PassthroughCacheM4 => MIPS4 = true
        type E = MipsExecutor<PassthroughTlb, PassthroughCacheM4>;
        let _ = &exec;

        // VR5000 UM Table 6-6 — note 0/1 cacheable and 4/5/6 reserved, the
        // reverse of R4400. Getting this backwards maps every R5000
        // write-through page to uncached.
        for (c, want_cached) in [(0u32, true), (1, true), (2, false), (3, true),
                                 (4, false), (5, false), (6, false), (7, false)] {
            let attr = E::decode_cache_attr(c);
            let cached = attr & 0x7 != crate::mips_exec::TR_UNCACHED;
            assert_eq!(cached, want_cached,
                "R5000 C={c} should be {} per VR5000 UM Table 6-6",
                if want_cached { "CACHED" } else { "uncached" });
        }
        // Write-through folds onto write-back: the cache model has no
        // write-through path, and write-back is the closest representable
        // behaviour (uncached would be a coherency error, not a safe default).
        for c in [0u32, 1] {
            assert_eq!(E::decode_cache_attr(c), crate::mips_exec::TR_CACHEABLE,
                       "R5000 C={c} (write-through) folds onto write-back");
        }
    }

    /// The two tables must actually differ — a shared table would satisfy each
    /// of the tests above only if they happened to agree, and they don't.
    #[test]
    fn test_the_two_cache_attr_tables_are_not_the_same() {
        type R4K = MipsExecutor<PassthroughTlb, PassthroughCache>;
        type R5K = MipsExecutor<PassthroughTlb, PassthroughCacheM4>;
        let un = crate::mips_exec::TR_UNCACHED;

        // C=0/1: cacheable on R5000, reserved (uncached) on R4400.
        for c in [0u32, 1] {
            assert_eq!(R4K::decode_cache_attr(c), un, "R4400 C={c} reserved");
            assert_ne!(R5K::decode_cache_attr(c), un, "R5000 C={c} cacheable");
        }
        // C=4/5/6: the exact reverse.
        for c in [4u32, 5, 6] {
            assert_ne!(R4K::decode_cache_attr(c), un, "R4400 C={c} coherent");
            assert_eq!(R5K::decode_cache_attr(c), un, "R5000 C={c} reserved");
        }
        // The two that matter agree on both parts.
        assert_eq!(R4K::decode_cache_attr(2), R5K::decode_cache_attr(2));
        assert_eq!(R4K::decode_cache_attr(3), R5K::decode_cache_attr(3));
    }

    #[test]
    fn test_kseg0_cacheability_follows_config_k0() {
        let (mut exec, _mem) = create_executor();

        let kseg0  = 0x8000_0000u64;
        let kseg1  = 0xA000_0000u64;

        // Reset value is K0=3 (cacheable, non-coherent) — the IRIX case.
        assert_eq!(exec.core.cp0_config & 0x7, 3, "reset Config.K0 should be 3");
        assert!(exec.debug_translate(kseg0).is_cached(),
                "K0=3: KSEG0 is cached");

        // K0=2 (uncached) — what PROM/kernel cache-init code sets while it
        // sizes or invalidates the caches. Written through MTC0 so the
        // nutlb-flush barrier in handle_cp0_side_effects is exercised too.
        exec.core.write_gpr(9, (exec.core.cp0_config & !0x7) as u64 | 2);
        let mtc0_config = (OP_COP0 << 26) | (0x04 << 21) | (9 << 16) | (16 << 11);
        assert_eq!(exec.exec(mtc0_config), EXEC_COMPLETE);
        assert_eq!(exec.core.cp0_config & 0x7, 2, "K0 should now read 2");

        assert!(!exec.debug_translate(kseg0).is_cached(),
                "K0=2 must make KSEG0 UNCACHED. Hardcoding TR_CACHEABLE here \
                 defeated exactly the cache-init window K0=2 exists for.");

        // KSEG1 is architecturally always uncached, never K0-controlled.
        assert!(!exec.debug_translate(kseg1).is_cached(), "KSEG1 always uncached");

        // Back to 3 and confirm it re-caches — i.e. the attribute is read
        // live, and no stale nutlb/translation state pins the old value.
        exec.core.write_gpr(9, (exec.core.cp0_config & !0x7) as u64 | 3);
        assert_eq!(exec.exec(mtc0_config), EXEC_COMPLETE);
        assert!(exec.debug_translate(kseg0).is_cached(),
                "K0 back to 3 must restore cached KSEG0");

        // The nutlb barrier — cached *translations* only. A K0 write does not
        // write back or invalidate L1/L2 (real hardware doesn't either; getting
        // dirty lines out before changing cacheability is software's job). It
        // must drop nutlb entries, because `nutlb_fill` stores the attribute
        // inside the entry and the tag records nothing about which K0 filled
        // it, so stale entries would keep serving the old cacheability.
        let any_valid = |e: &MipsExecutor<PassthroughTlb, PassthroughCache>| {
            e.core.nutlb_valid.iter().any(|arr| arr.iter().any(|w| *w != 0))
        };

        // ERL must be clear to fill at all: `nutlb_fill` treats ERL=1 as a
        // do-not-cache window (docs/nutlb-design.md §5), and reset leaves it set.
        exec.core.cp0_status &= !crate::mips_core::STATUS_ERL;
        exec.update_translate_fn();
        let _ = exec.read_data::<4>(kseg0);
        assert!(any_valid(&exec), "setup: a KSEG0 access should fill the nutlb");

        exec.core.write_gpr(9, (exec.core.cp0_config & !0x7) as u64 | 2);
        assert_eq!(exec.exec(mtc0_config), EXEC_COMPLETE);
        assert!(!any_valid(&exec),
                "a Config write must flush the nutlb — its entries cache the \
                 cache attribute and carry nothing identifying which K0 filled \
                 them, so nothing else would drop them");

        // `translate_impl` reads K0 live, so it is correct either way; this
        // pins that the two agree rather than only the slow path being right.
        assert!(!exec.debug_translate(kseg0).is_cached(),
                "the translation path must honour the new K0 immediately");

        exec.core.write_gpr(9, (exec.core.cp0_config & !0x7) as u64 | 3);
        assert_eq!(exec.exec(mtc0_config), EXEC_COMPLETE);
        assert!(exec.debug_translate(kseg0).is_cached());

        // Reserved encodings: not defined on this part, so treat as uncached
        // rather than guessing a cacheable variant.
        for k0 in [0u64, 1, 7] {
            exec.core.write_gpr(9, (exec.core.cp0_config & !0x7) as u64 | k0);
            assert_eq!(exec.exec(mtc0_config), EXEC_COMPLETE);
            assert!(!exec.debug_translate(kseg0).is_cached(),
                    "reserved K0={k0} should read as uncached");
        }
    }

    /// Config's line-size bits IB (5) and DB (4) are fixed by the part, not
    /// by software: an MTC0 that clears them must leave them as reset set
    /// them. The R5000 Indy PROM writes Config with IB and DB clear, and
    /// NetBSD then sized the R5000's I-cache line as 16 bytes and panicked
    /// ("r5k picache line size 16", techomancer/iris#773).
    #[test]
    fn config_line_size_bits_ignore_mtc0() {
        use crate::mips_cache_v2::R5000Cache;
        fn check<C: CpuModel + From<Arc<dyn BusDevice>>>(ib_db: u32) {
            let mem: Arc<dyn BusDevice> = Arc::new(MockMemory::new());
            let mut exec = MipsExecutor::<PassthroughTlb, C>::new(mem, PassthroughTlb::default(), &MipsCpuConfig::indy());
            disable_jitv2(&mut exec);
            let reset = exec.core.cp0_config;
            assert_eq!(reset & 0x30, ib_db, "{} reset IB/DB", C::NAME);
            let mtc0_config = (OP_COP0 << 26) | (0x04 << 21) | (9 << 16) | (16 << 11);
            // Flip IB and DB, set K0 to 2: only K0 may change.
            exec.core.write_gpr(9, ((reset ^ 0x30) & !7 | 2) as u64);
            assert_eq!(exec.exec(mtc0_config), EXEC_COMPLETE);
            assert_eq!(exec.core.cp0_config, reset & !7 | 2, "{}: IB/DB must stay", C::NAME);
        }
        check::<R4400Cache>(0);
        check::<R5000Cache>(0x30);
    }

    // ============ C1: misaligned instruction address raises AdEL ===========
    //
    // Before the fix nothing checked PC alignment, so a misaligned target
    // fetched and executed the word *containing* the address — silently
    // running an instruction the guest never branched to. cpucritique C1.
    //
    // The check lives at the two terminals that install a register-sourced PC
    // (`handle_exec_complete` for a retiring delay slot, `exec_complete_pc_set`
    // for ERET and the fused jr_nop) rather than on every fetch: only JR/JALR
    // and ERET can produce a misaligned PC. See `check_pc_alignment`.
    //
    // The ordering that matters: the delay slot's side effect must still be
    // applied. `exec_jr` does not validate its target, so the slot executes and
    // the fault arrives as that slot retires — same step, side effect first.

    #[test]
    fn test_misaligned_jr_target_raises_adel_not_silent_execution() {
        let (mut exec, mem) = create_executor();

        // 0x1000: JR r8      (r8 = 0x2002, misaligned)
        // 0x1004: ADDIU r9, r0, 0x55   <- delay slot, MUST still take effect
        // 0x2000: ADDIU r10, r0, 0x77  <- the word CONTAINING 0x2002;
        //                                 must NOT execute
        mem.set_word(0x1000, (OP_SPECIAL << 26) | (8 << 21) | FUNCT_JR);
        mem.set_word(0x1004, make_i(OP_ADDIU, 0, 9, 0x55));
        mem.set_word(0x2000, make_i(OP_ADDIU, 0, 10, 0x77));

        exec.core.write_gpr(8, 0x2002);
        exec.core.pc = 0x1000;

        // JR itself must not fault — it only arms the delay slot. R4400 defers
        // the fault to the target, which is why the check is not in exec_jr.
        assert_eq!(exec.step_int(), EXEC_COMPLETE, "JR itself must not fault");
        assert!(exec.core.in_delay_slot, "JR should have armed a delay slot");

        // The delay slot executes, and the AdEL arrives as it retires — the
        // moment the misaligned target actually becomes PC.
        let st = exec.step_int();
        assert_ne!(st & EXEC_IS_EXCEPTION, 0,
                   "the misaligned target must raise as the delay slot retires");
        assert_eq!(st, exec_exception(EXC_ADEL),
                   "a misaligned instruction address raises AdEL");

        // The slot's side effect survives: it is architecturally visible even
        // though the transfer it belonged to faulted.
        assert_eq!(exec.core.read_gpr(9), 0x55,
                   "the delay slot's write must still have happened — putting \
                    the check in exec_jr would have skipped it");

        assert_eq!(exec.core.cp0_badvaddr, 0x2002,
                   "BadVAddr gets the misaligned address itself");
        assert_eq!(exec.core.cp0_epc, 0x2002,
                   "EPC points at the misaligned target, not at the JR");
        assert_eq!(exec.core.cp0_cause & (1 << 31), 0,
                   "BD clear: the fault is on the target's fetch, and the slot \
                    has already retired");
        assert_eq!(exec.core.read_gpr(10), 0,
                   "the word CONTAINING 0x2002 must not have executed — that \
                    silent execution is the bug C1 fixes");
    }

    #[test]
    fn test_misaligned_eret_target_raises_adel() {
        use crate::mips_core::{STATUS_EXL, STATUS_ERL};

        let (mut exec, mem) = create_executor();

        // ERET is the other register-sourced PC install, and unlike JR it has
        // no delay slot — it goes straight through exec_complete_pc_set.
        let eret = (OP_COP0 << 26) | (0x10 << 21) | 0x18;
        mem.set_word(0x1000, eret);
        mem.set_word(0x3000, make_i(OP_ADDIU, 0, 11, 0x99)); // must NOT run

        exec.core.cp0_status &= !STATUS_ERL;
        exec.core.cp0_status |= STATUS_EXL; // ERET returns via EPC, not ErrorEPC
        exec.core.cp0_epc = 0x3001;         // misaligned return address
        exec.core.pc = 0x1000;

        let st = exec.step_int();
        assert_eq!(st, exec_exception(EXC_ADEL),
                   "ERET to a misaligned EPC must raise AdEL");
        assert_eq!(exec.core.cp0_badvaddr, 0x3001);
        assert_eq!(exec.core.read_gpr(11), 0,
                   "the word containing the misaligned EPC must not execute");
    }

    #[test]
    fn test_aligned_targets_are_unaffected_by_the_alignment_check() {
        let (mut exec, mem) = create_executor();

        // Guard against the check firing on legitimate transfers. JR to an
        // aligned target, delay slot, and the target instruction all run.
        mem.set_word(0x1000, (OP_SPECIAL << 26) | (8 << 21) | FUNCT_JR);
        mem.set_word(0x1004, make_i(OP_ADDIU, 0, 9, 0x11));
        mem.set_word(0x2000, make_i(OP_ADDIU, 0, 10, 0x22));

        exec.core.write_gpr(8, 0x2000);
        exec.core.pc = 0x1000;

        assert_eq!(exec.step_int(), EXEC_COMPLETE); // JR
        assert_eq!(exec.step_int(), EXEC_COMPLETE); // delay slot retires -> 0x2000
        assert_eq!(exec.core.pc, 0x2000, "aligned target installs normally");
        assert_eq!(exec.step_int(), EXEC_COMPLETE); // target
        assert_eq!(exec.core.read_gpr(9), 0x11);
        assert_eq!(exec.core.read_gpr(10), 0x22);
    }

    #[test]
    fn test_all_three_misalignments_of_a_jr_target_fault() {
        let (mut exec, mem) = create_executor();

        mem.set_word(0x1000, (OP_SPECIAL << 26) | (8 << 21) | FUNCT_JR);
        mem.set_word(0x1004, 0); // NOP delay slot

        for off in [1u64, 2, 3] {
            exec.core.cp0_status &= !crate::mips_core::STATUS_EXL;
            exec.core.in_delay_slot = false;
            exec.core.write_gpr(8, 0x2000 + off);
            exec.core.pc = 0x1000;

            assert_eq!(exec.step_int(), EXEC_COMPLETE, "JR (off={off})");
            assert_eq!(exec.step_int(), exec_exception(EXC_ADEL),
                       "a target misaligned by {off} must raise AdEL");
            assert_eq!(exec.core.cp0_badvaddr, 0x2000 + off);
        }
    }

    // ── Monitor command semantics ────────────────────────────────────────

    /// A writer the tests can read back.
    #[derive(Clone, Default)]
    struct Capture(Arc<parking_lot::Mutex<Vec<u8>>>);
    impl std::io::Write for Capture {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> { self.0.lock().extend_from_slice(b); Ok(b.len()) }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }

    /// Run a monitor command, returning (result, output).
    fn mon(cpu: &crate::mips_exec::MipsCpu<PassthroughTlb, PassthroughCache>, line: &str) -> (Result<(), String>, String) {
        let words: Vec<&str> = line.split_whitespace().collect();
        let cap = Capture::default();
        let r = crate::mips_exec::CpuDevice::monitor_execute(cpu, words[0], &words[1..], Box::new(cap.clone()));
        let out = String::from_utf8_lossy(&cap.0.lock()).into_owned();
        (r, out)
    }

    /// An unaligned load or store that misses the TLB reports its effective address.
    #[test]
    fn unaligned_faults_report_the_effective_address() {
        use crate::mips_tlb::MipsTlb;
        std::thread::Builder::new().stack_size(16 * 1024 * 1024).spawn(|| {
            let (mut exec, _mem) = create_executor_with_tlb(MipsTlb::default());
            exec.core.cp0_status &= !crate::mips_core::STATUS_ERL;
            for op in [OP_LWL, OP_LWR, OP_SWL, OP_SWR, OP_LDL, OP_LDR, OP_SDL, OP_SDR] {
                exec.core.cp0_status &= !crate::mips_core::STATUS_EXL;
                exec.resync_privilege_state();
                exec.core.write_gpr(2, 0x0043_0fec);
                let st = exec.exec(make_i(op, 2, 1, 23));
                assert_ne!(st & EXEC_IS_EXCEPTION, 0, "{op:#x} misses the TLB");
                assert_eq!(exec.core.cp0_badvaddr, 0x0043_1003, "{op:#x}");
            }
        }).unwrap().join().unwrap();
    }

    /// A cold reset takes the byte order it is sent; the reset pin keeps it.
    #[test]
    fn a_cold_reset_latches_the_byte_order_and_a_soft_one_keeps_it() {
        use crate::traits::{Device, Signal};
        use crate::mips_exec::{CpuDevice, CONFIG_BE};
        let (mut exec, _mem) = create_executor();
        exec.core.pc = 0xffff_ffff_8000_0000;
        let cpu = crate::mips_exec::MipsCpu::new(exec);
        let be = |c: &crate::mips_exec::MipsCpu<PassthroughTlb, PassthroughCache>| {
            (unsafe { &*c.core_ptr() }.cp0_config >> CONFIG_BE) & 1 == 1
        };
        let reset = |c: &crate::mips_exec::MipsCpu<PassthroughTlb, PassthroughCache>, sig| {
            c.signal(sig);
            c.step_n_inline(1).unwrap();
        };
        assert!(be(&cpu));
        reset(&cpu, Signal::ColdReset(false));
        assert!(!be(&cpu), "cold reset latches little-endian");
        let core = unsafe { &*cpu.core_ptr() };
        assert_eq!(core.pc, 0xffff_ffff_bfc0_0000);
        assert_eq!(core.cp0_status & crate::mips_core::STATUS_SR, 0, "a cold reset is not a soft one");

        reset(&cpu, Signal::Reset(true));
        assert!(!be(&cpu), "the reset pin keeps the order");
        assert_ne!(core.cp0_status & crate::mips_core::STATUS_SR, 0);

        reset(&cpu, Signal::ColdReset(true));
        assert!(be(&cpu));

        // One CPUCTRL0 write can ask for both; the cold one covers the other.
        for both in [[Signal::ColdReset(false), Signal::Reset(true)], [Signal::Reset(true), Signal::ColdReset(false)]] {
            reset(&cpu, Signal::ColdReset(true));
            cpu.signal(both[0]);
            reset(&cpu, both[1]);
            assert!(!be(&cpu), "{both:?}");
            assert_eq!(core.cp0_status & crate::mips_core::STATUS_SR, 0, "{both:?}");
        }
    }

    /// The cycle counter is the machine's clock under `ci_clock`, so resetting the
    /// CPU of a running machine leaves it going, and what is dated by it.
    #[test]
    fn a_cold_reset_keeps_the_cycle_counter_running() {
        use crate::traits::{Device, Signal};
        let cpu = nop_cpu();
        cpu.step_n_inline(500).unwrap();
        let core = unsafe { &*cpu.core_ptr() };
        let before = core.hot.cycles;
        assert!(before >= 500);
        cpu.signal(Signal::ColdReset(true));
        cpu.step_n_inline(1).unwrap();
        assert_eq!(core.pc, 0xffff_ffff_bfc0_0000, "the reset was taken");
        assert!(core.hot.cycles >= before, "{} went back from {before}", core.hot.cycles);
        assert!(core.cp0_random_cycle >= before, "Random counts from the reset");
        // A machine power-on does start it again.
        crate::traits::Resettable::power_on(&cpu);
        assert_eq!(core.hot.cycles, 0);
    }

    /// Only the R4400 has a little-endian mode: another model stays big-endian
    /// whatever it is told, and still takes the reset.
    #[test]
    fn a_model_without_a_little_endian_mode_stays_big_endian() {
        use crate::mips_cache_v2::{R5000Cache, R10000Cache};
        use crate::mips_cache_shadow::{R4400ShadowCache, R5000ShadowCache};
        assert!(R4400Cache::LITTLE_ENDIAN && R4400ShadowCache::LITTLE_ENDIAN);
        assert!(!R5000Cache::LITTLE_ENDIAN && !R5000ShadowCache::LITTLE_ENDIAN && !R10000Cache::LITTLE_ENDIAN);

        use crate::traits::{Device, Signal};
        let (exec, _mem) = create_executor_m4();
        let cpu = crate::mips_exec::MipsCpu::new(exec);
        cpu.signal(Signal::ColdReset(false));
        cpu.step_n_inline(1).unwrap();
        let core = unsafe { &*cpu.core_ptr() };
        assert_eq!(core.pc, 0xffff_ffff_bfc0_0000, "the reset was taken");
        assert_ne!(core.cp0_config >> crate::mips_exec::CONFIG_BE & 1, 0);
    }

    // A little-endian image: byte `a` of the program's address space sits at
    // `a ^ 7` of the big-endian mock, the doubleword lane rule for a byte.
    const X: u64 = 0x1000;

    fn le_executor() -> (MipsExecutor<PassthroughTlb, PassthroughCache>, Arc<MockMemory>) {
        let (mut exec, mem) = create_executor();
        exec.latch_byte_order(false);
        (exec, mem)
    }

    fn le_image(mem: &MockMemory, bytes: &[u8]) {
        for (i, b) in bytes.iter().enumerate() { mem.set_byte((X + i as u64) ^ 7, *b); }
    }

    fn le_bytes(mem: &MockMemory, len: usize) -> Vec<u8> {
        (0..len as u64).map(|i| mem.get_byte((X + i) ^ 7)).collect()
    }

    const IMAGE: [u8; 16] = [0x81, 0x92, 0xA3, 0xB4, 0xC5, 0xD6, 0xE7, 0xF8, 0x09, 0x1A, 0x2B, 0x3C, 0x4D, 0x5E, 0x6F, 0x70];

    #[test]
    fn little_endian_loads_and_stores_follow_the_doubleword_lanes() {
        let (mut exec, mem) = le_executor();
        le_image(&mem, &IMAGE);
        exec.core.write_gpr(2, X);
        let mut load = |op, off: u16| { assert_eq!(exec.exec(make_i(op, 2, 1, off)), EXEC_COMPLETE); exec.core.read_gpr(1) };
        for k in 0..16usize {
            assert_eq!(load(OP_LBU, k as u16), IMAGE[k] as u64, "lbu {k}");
            assert_eq!(load(OP_LB, k as u16), IMAGE[k] as i8 as i64 as u64, "lb {k}");
        }
        for k in (0..16usize).step_by(2) {
            let h = u16::from_le_bytes(IMAGE[k..k + 2].try_into().unwrap());
            assert_eq!(load(OP_LHU, k as u16), h as u64, "lhu {k}");
            assert_eq!(load(OP_LH, k as u16), h as i16 as i64 as u64, "lh {k}");
        }
        for k in (0..16usize).step_by(4) {
            let w = u32::from_le_bytes(IMAGE[k..k + 4].try_into().unwrap());
            assert_eq!(load(OP_LW, k as u16), w as i32 as i64 as u64, "lw {k}");
            assert_eq!(load(OP_LWU, k as u16), w as u64, "lwu {k}");
        }
        for k in (0..16usize).step_by(8) {
            assert_eq!(load(OP_LD, k as u16), u64::from_le_bytes(IMAGE[k..k + 8].try_into().unwrap()), "ld {k}");
        }
        assert_eq!(exec.debug_read(X + 4, 4).unwrap(), u32::from_le_bytes(IMAGE[4..8].try_into().unwrap()) as u64);
        assert_eq!(exec.debug_read(X + 1, 1).unwrap(), IMAGE[1] as u64);

        // Stores land where the same loads find them.
        let v = 0x1122_3344_5566_7788u64;
        exec.core.write_gpr(1, v);
        let mut want = IMAGE.to_vec();
        for (op, off, n) in [(OP_SD, 8u16, 8usize), (OP_SW, 4, 4), (OP_SH, 2, 2), (OP_SB, 1, 1)] {
            assert_eq!(exec.exec(make_i(op, 2, 1, off)), EXEC_COMPLETE);
            want[off as usize..off as usize + n].copy_from_slice(&v.to_le_bytes()[..n]);
            assert_eq!(le_bytes(&mem, 16), want, "store of {n} bytes at {off}");
        }
    }

    /// LWL, LWR, SWL, SWR, LDL, LDR, SDL and SDR move the bytes the manual
    /// names for a little-endian CPU, at every alignment.
    #[test]
    fn little_endian_unaligned_accesses_move_the_named_bytes() {
        let reg = 0xF0E1_D2C3_B4A5_9687u64;
        for k in 0..8u64 {
            for (op, store, size, left) in [
                (OP_LWL, false, 4, true), (OP_LWR, false, 4, false), (OP_SWL, true, 4, true), (OP_SWR, true, 4, false),
                (OP_LDL, false, 8, true), (OP_LDR, false, 8, false), (OP_SDL, true, 8, true), (OP_SDR, true, 8, false),
            ] {
                if size == 4 && k > 3 { continue; }
                let (mut exec, mem) = le_executor();
                le_image(&mem, &IMAGE);
                exec.core.write_gpr(2, X + k);
                exec.core.write_gpr(1, reg);
                assert_eq!(exec.exec(make_i(op, 2, 1, 0)), EXEC_COMPLETE);

                // Reference: the bytes from the address towards the high (left) or low (right) end of its unit.
                let (base, b) = (k & !(size - 1), (k & (size - 1)) as usize);
                let (base, size) = (base as usize, size as usize);
                let span: Vec<usize> = if left { (0..=b).collect() } else { (b..size).collect() };
                // Register byte for memory byte j of the span.
                let rbyte = |j: usize| if left { size - 1 - b + j } else { j - b };
                let mut want_mem = IMAGE.to_vec();
                let mut want_reg = reg.to_le_bytes();
                for &j in &span {
                    if store { want_mem[base + j] = reg.to_le_bytes()[rbyte(j)]; } else { want_reg[rbyte(j)] = IMAGE[base + j]; }
                }
                let mut got = u64::from_le_bytes(want_reg);
                if size == 4 { got = got as u32 as i32 as i64 as u64; }
                if store {
                    assert_eq!(le_bytes(&mem, 16), want_mem, "{op:#x} at offset {k}");
                    assert_eq!(exec.core.read_gpr(1), reg);
                } else {
                    assert_eq!(exec.core.read_gpr(1), got, "{op:#x} at offset {k}");
                }
            }
        }
    }

    /// A big-endian program stores 0x11223344 at X and 0x55667788 at X+4, and a
    /// little-endian program then loads what the doubleword lanes put there.
    #[test]
    fn memory_is_doubleword_invariant_across_the_byte_order() {
        let (mut exec, mem) = create_executor();
        exec.core.write_gpr(2, X);
        for (off, v) in [(0u16, 0x1122_3344u64), (4, 0x5566_7788)] {
            exec.core.write_gpr(1, v);
            assert_eq!(exec.exec(make_i(OP_SW, 2, 1, off)), EXEC_COMPLETE);
        }
        exec.latch_byte_order(false);
        let mut load = |op, off| { assert_eq!(exec.exec(make_i(op, 2, 1, off)), EXEC_COMPLETE); exec.core.read_gpr(1) };
        assert_eq!(load(OP_LW, 0), 0x5566_7788);
        assert_eq!(load(OP_LW, 4), 0x1122_3344);
        assert_eq!(load(OP_LBU, 0), 0x88);
        assert_eq!(load(OP_LBU, 7), 0x11);
        assert_eq!(load(OP_LHU, 0), 0x7788);
        // A doubleword is the same bits either way.
        assert_eq!(load(OP_LD, 0), 0x1122_3344_5566_7788);
        assert_eq!(mem.get_word(X), 0x1122_3344);
    }

    /// A little-endian CPU fetches the other word of the doubleword: the
    /// instruction at PC is where a big-endian CPU keeps PC ^ 4.
    #[test]
    fn a_little_endian_fetch_reads_the_other_word() {
        let (mut exec, mem) = le_executor();
        mem.set_word(0x1004, make_i(OP_ADDIU, 0, 1, 5));
        mem.set_word(0x1000, make_i(OP_ADDIU, 0, 2, 7));
        exec.core.pc = 0xFFFF_FFFF_8000_1000;
        assert_eq!(exec.step_int(), EXEC_COMPLETE);
        assert_eq!(exec.step_int(), EXEC_COMPLETE);
        assert_eq!((exec.core.read_gpr(1), exec.core.read_gpr(2)), (5, 7));
    }

    /// A snapshot of a little-endian CPU restores one: the fetch and the loads
    /// run in its byte order again.
    #[test]
    fn a_restored_little_endian_cpu_runs_little_endian() {
        use crate::traits::Saveable;
        use crate::mips_exec::CpuDevice;
        let (mut exec, _mem) = le_executor();
        exec.core.pc = 0xFFFF_FFFF_8000_1000;
        let saved = crate::mips_exec::MipsCpu::new(exec).save_state();

        let (exec, mem) = create_executor();
        mem.set_word(0x1004, make_i(OP_ADDIU, 0, 1, 5));
        mem.set_word(0x1000, make_i(OP_LW, 0, 2, 0x1008));
        mem.set_word(0x1008, 0x1111_2222);
        mem.set_word(0x100C, 0x3333_4444);
        let cpu = crate::mips_exec::MipsCpu::new(exec);
        cpu.load_state(&saved).unwrap();
        cpu.step_n_inline(2).unwrap();
        let core = unsafe { &*cpu.core_ptr() };
        assert_eq!((core.read_gpr(1), core.read_gpr(2)), (5, 0x3333_4444));
    }

    /// BadVAddr is the address the program used, not the lane it maps to.
    #[test]
    fn little_endian_faults_report_the_original_address() {
        use crate::mips_tlb::MipsTlb;
        std::thread::Builder::new().stack_size(16 * 1024 * 1024).spawn(|| {
            let (mut exec, _mem) = create_executor_with_tlb(MipsTlb::default());
            exec.latch_byte_order(false);
            // ERL clear, so kuseg goes through the (empty) TLB.
            exec.core.cp0_status &= !crate::mips_core::STATUS_ERL;
            exec.resync_privilege_state();
            for (op, va) in [(OP_LBU, 0x0040_2003u64), (OP_LB, 0x0040_2001), (OP_LHU, 0x0040_2006), (OP_LH, 0x0040_2002), (OP_SB, 0x0040_2005), (OP_LW, 0x0040_2004)] {
                exec.core.write_gpr(2, va);
                exec.core.cp0_badvaddr = 0;
                exec.core.cp0_status &= !crate::mips_core::STATUS_EXL;
                exec.resync_privilege_state();
                let st = exec.exec(make_i(op, 2, 1, 0));
                assert_ne!(st & EXEC_IS_EXCEPTION, 0, "{op:#x} misses the TLB");
                assert_eq!(exec.core.cp0_badvaddr, va, "{op:#x} BadVAddr");
            }
            // An address error reports the misaligned address too.
            exec.core.write_gpr(2, X + 1);
            assert_eq!((exec.exec(make_i(OP_LHU, 2, 1, 0)) >> 2) & 0x1F, EXC_ADEL);
            assert_eq!(exec.core.cp0_badvaddr, X + 1);
        }).unwrap().join().unwrap();
    }

    /// A cold reset that changes the byte order applies from the next instruction, mid-batch,
    /// so the reset vector runs little-endian. Fetched big-endian, the program stores nothing.
    #[test]
    fn a_cold_reset_to_little_endian_runs_the_reset_vector_little_endian() {
        use crate::traits::{Device, Signal};
        let (mut exec, mem) = create_executor();
        // Count loops at 0x3000 until the reset, so it lands mid-batch.
        mem.set_word(0x1000, make_i(OP_ADDIU, 3, 3, 1));
        mem.set_word(0x1004, make_i(OP_SW, 0, 3, 0x3000));
        mem.set_word(0x1008, make_i(OP_BEQ, 0, 0, 0xFFFD));
        mem.set_word(0x100C, 0);
        exec.core.pc = 0xffff_ffff_8000_1000;
        let vector = 0x1fc0_0000;
        let program = [
            make_i(OP_LUI, 0, 1, 0xa000),  // $1 = 0xa0000000
            make_i(OP_ORI, 1, 1, 0x2000),  // needs the lui before it
            make_i(OP_ORI, 0, 2, 0x2a),
            make_i(OP_SW, 1, 2, 0),
            make_i(OP_BEQ, 0, 0, 0xFFFF),
            0,
        ];
        for (i, word) in program.iter().enumerate() {
            mem.set_word(vector + ((i * 4) ^ 4) as u64, *word);
        }
        let cpu = crate::mips_exec::MipsCpu::new(exec);
        cpu.start();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while mem.get_word(0x3000) < 1000 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        cpu.signal(Signal::ColdReset(false));
        // A little-endian word at 0x2000 sits in the big-endian numbering at 0x2004.
        while mem.get_word(0x2004) != 0x2a && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        cpu.stop();
        assert_eq!(mem.get_word(0x2004), 0x2a, "the reset vector ran little-endian from its first word");
    }

    /// A CPU executing NOPs (zeroed mock memory) from 0x80000000 upward.
    fn nop_cpu() -> crate::mips_exec::MipsCpu<PassthroughTlb, PassthroughCache> {
        let (mut exec, _mem) = create_executor();
        exec.core.pc = 0xffff_ffff_8000_0000;
        crate::mips_exec::MipsCpu::new(exec)
    }

    /// `loadsym` goes to the selected CPU and a breakpoint to every CPU. With
    /// a symbol table per CPU the unselected ones refused the name and the
    /// whole command failed with "unknown symbol".
    #[test]
    fn a_symbol_loaded_once_names_a_breakpoint_on_every_cpu() {
        use crate::traits::Device;
        let map = std::env::temp_dir().join(format!("iris-symtest-{}.map", std::process::id()));
        std::fs::write(&map, "ffffffff80001000 T sendsig\n").unwrap();
        let cpus: Vec<Arc<dyn crate::mips_exec::CpuDevice>> = vec![Arc::new(nop_cpu()), Arc::new(nop_cpu())];
        let monitor = crate::cpu_monitor::CpuMonitor::new(cpus);
        let run = |line: &str| {
            let words: Vec<&str> = line.split_whitespace().collect();
            let cap = Capture::default();
            let r = monitor.execute_command(words[0], &words[1..], Box::new(cap.clone()));
            let out = String::from_utf8_lossy(&cap.0.lock()).into_owned();
            (r, out)
        };
        let (r, _) = run(&format!("loadsym {}", map.display()));
        std::fs::remove_file(&map).ok();
        assert!(r.is_ok(), "{:?}", r);
        let (r, out) = run("b sendsig if a1 == 11");
        assert!(r.is_ok(), "{:?}", r);
        assert!(out.contains("sendsig") && out.contains("if a1 == 11"), "{}", out);
        // The unselected CPU has it too, by name.
        let (r, out) = run("cpu 1 bl");
        assert!(r.is_ok(), "{:?}", r);
        assert!(out.contains("sendsig"), "{}", out);
    }

    // `lightning` compiles breakpoint checks out of the run loop, so nothing
    // would ever stop the CPU at the breakpoint.
    #[cfg(not(feature = "lightning"))]
    #[test]
    fn breakpoints_can_be_set_while_running_and_report_their_hit() {
        // The guest spins on one instruction, so it is running for as long as
        // the test needs and cannot reach the breakpoint on its own schedule:
        // the breakpoint's condition is false until the test makes it true.
        // (A sled that ran into the breakpoint raced the checks below, which
        // need a running CPU, whenever the host was busy.)
        let (mut exec, mem) = create_executor();
        mem.set_word(0x1000, (OP_BEQ << 26) | 0xFFFF); // beq $0, $0, self
        mem.set_word(0x1004, 0);
        exec.core.pc = 0xffff_ffff_8000_1000;
        exec.core.write_gpr(4, 1); // a0 != 0
        let cpu = crate::mips_exec::MipsCpu::new(exec);
        crate::traits::Device::start(&cpu);
        assert!(cpu.is_running());
        // Adding a breakpoint pauses the core and resumes it.
        let (r, out) = mon(&cpu, "bp add 0x80001000 pc if a0 == 0");
        assert!(r.is_ok(), "{:?}", r);
        assert!(out.contains("Breakpoint added: 1:") && out.contains("if a0 == 0"), "{}", out);
        assert!(cpu.is_running(), "the core resumes after the breakpoint is added");
        // Run control is refused while running, with one clear message.
        let (r, _) = mon(&cpu, "step");
        assert!(r.unwrap_err().contains("CPU is running"));
        // Status never blocks.
        let (r, out) = mon(&cpu, "status");
        assert!(r.is_ok());
        assert!(out.starts_with("running"), "{}", out);
        // The condition is false, so the spin passes the breakpoint untouched.
        let (r, out) = mon(&cpu, "wait 50");
        assert!(r.is_ok());
        assert!(out.contains("still running after 50 ms"), "{}", out);
        // Make the condition true; the breakpoint stops the core, and wait says which one.
        let (r, _) = mon(&cpu, "setreg a0 0");
        assert!(r.is_ok());
        let (r, out) = mon(&cpu, "wait 10000");
        assert!(r.is_ok());
        assert!(out.contains("stopped pc=ffffffff80001000"), "{}", out);
        assert!(out.contains("breakpoint 1:") && out.contains("hit 1 time"), "{}", out);
        assert!(!cpu.is_running());
        let (_, out) = mon(&cpu, "bp list");
        assert!(out.contains("[hits 1]"), "{}", out);
    }

    /// Two RAM banks of 1 MiB at 0 and 1 MiB, which a store to nothing swaps:
    /// a memory controller moving banks.
    #[cfg(feature = "jitv2")]
    struct SwapBus {
        banks: [crate::mem::Memory; 2],
        swapped: std::sync::atomic::AtomicBool,
    }

    #[cfg(feature = "jitv2")]
    impl SwapBus {
        fn at(&self, addr: u64) -> (&crate::mem::Memory, u64) {
            let swapped = self.swapped.load(std::sync::atomic::Ordering::Relaxed);
            let bank = ((addr >> 20) & 1) as usize ^ swapped as usize;
            (&self.banks[bank], addr & 0xF_FFFF)
        }
    }

    #[cfg(feature = "jitv2")]
    impl BusDevice for SwapBus {
        fn read8(&self, a: u64) -> BusRead8 { let (d, a) = self.at(a); d.read8(a) }
        fn write8(&self, a: u64, v: u8) -> u32 { let (d, a) = self.at(a); d.write8(a, v) }
        fn read16(&self, a: u64) -> BusRead16 { let (d, a) = self.at(a); d.read16(a) }
        fn write16(&self, a: u64, v: u16) -> u32 { let (d, a) = self.at(a); d.write16(a, v) }
        fn read32(&self, a: u64) -> BusRead32 { let (d, a) = self.at(a); d.read32(a) }
        fn write32(&self, a: u64, v: u32) -> u32 { let (d, a) = self.at(a); d.write32(a, v) }
        fn read64(&self, a: u64) -> BusRead64 { let (d, a) = self.at(a); d.read64(a) }
        fn write64(&self, a: u64, v: u64) -> u32 { let (d, a) = self.at(a); d.write64(a, v) }
        fn gen_ptr(&self, a: u64) -> *const std::sync::atomic::AtomicU64 { let (d, a) = self.at(a); d.gen_ptr(a) }
        fn code_page(&self, a: u64) -> Option<crate::traits::CodePage> { let (d, a) = self.at(a); d.code_page(a) }
    }

    /// While the compile FIFO is full, a page executed hard enough still gets
    /// onto the hot lane, and one the full lane refused tries again.
    #[cfg(all(feature = "jitv2", not(feature = "lightning")))]
    #[test]
    fn a_hot_page_reaches_the_hot_lane_while_the_fifo_is_full() {
        use crate::jitv2::jitv2::{CompileRequest, PhysicalCodePage, COMPILE_QUEUE_CAPACITY, HOT_PROMOTE_ARRIVALS};
        let bus = Arc::new(crate::mem::Memory::new(1));
        let mut exec: MipsExecutor<PassthroughTlb, PassthroughCache> =
            MipsExecutor::new(bus.clone() as Arc<dyn BusDevice>, PassthroughTlb::default(), &MipsCpuConfig::indy());
        #[cfg(feature = "fetchverify")]
        { exec.core.fetch_verify_on = false; }
        exec.install_jit_hooks();
        for i in 0..4 {
            bus.write32(0x1000 + 4 * i, make_i(OP_ADDIU, 2, 2, 1));
        }
        let mut filler = PhysicalCodePage::new(0, std::ptr::null());
        let fifo = exec.jitv2_compile_queue_handle.clone();
        for _ in 0..COMPILE_QUEUE_CAPACITY {
            fifo.push(CompileRequest { page: &mut filler, compiled_for_fr1: false, cpu: 0, tenancy: 0 }).unwrap();
        }
        let lane = exec.jitv2_hot_queue_handle.clone();
        while lane.push(CompileRequest { page: &mut filler, compiled_for_fr1: false, cpu: 0, tenancy: 0 }).is_ok() {}
        let mut arrive = |n| {
            for _ in 0..n {
                exec.core.pc = 0xffff_ffff_8000_1000;
                exec.core.in_delay_slot = false;
                exec.core.jit_trigger = true;
                exec.step_jit();
            }
        };
        arrive(HOT_PROMOTE_ARRIVALS);
        lane.pop().unwrap();
        assert!(lane.push(CompileRequest { page: &mut filler, compiled_for_fr1: false, cpu: 0, tenancy: 0 }).is_ok(), "a full lane took nothing");
        lane.pop().unwrap();
        arrive(HOT_PROMOTE_ARRIVALS);
        let page = exec.jitv2_current_page();
        let hot: Vec<_> = std::iter::from_fn(|| lane.pop()).map(|r| r.page).collect();
        assert_eq!(hot.last(), Some(&page), "the page jumped the full FIFO once the lane had room");
        while fifo.pop().is_some() {}
    }

    /// A queued page the full hot lane refused is promoted again once the lane
    /// has room and the page is still hot.
    #[cfg(all(feature = "jitv2", not(feature = "lightning")))]
    #[test]
    fn a_queued_page_the_full_hot_lane_refused_is_promoted_again() {
        use crate::jitv2::jitv2::{CompileRequest, PhysicalCodePage, HOT_PROMOTE_ARRIVALS};
        let bus = Arc::new(crate::mem::Memory::new(1));
        let mut exec: MipsExecutor<PassthroughTlb, PassthroughCache> =
            MipsExecutor::new(bus.clone() as Arc<dyn BusDevice>, PassthroughTlb::default(), &MipsCpuConfig::indy());
        #[cfg(feature = "fetchverify")]
        { exec.core.fetch_verify_on = false; }
        exec.install_jit_hooks();
        for i in 0..4 {
            bus.write32(0x1000 + 4 * i, make_i(OP_ADDIU, 2, 2, 1));
        }
        let mut filler = PhysicalCodePage::new(0, std::ptr::null());
        let lane = exec.jitv2_hot_queue_handle.clone();
        let fifo = exec.jitv2_compile_queue_handle.clone();
        while lane.push(CompileRequest { page: &mut filler, compiled_for_fr1: false, cpu: 0, tenancy: 0 }).is_ok() {}
        let mut arrive = |n| {
            for _ in 0..n {
                exec.core.pc = 0xffff_ffff_8000_1000;
                exec.core.in_delay_slot = false;
                exec.core.jit_trigger = true;
                exec.step_jit();
            }
        };
        // The first arrival queues the page in the FIFO; the rest find it queued.
        arrive(1 + HOT_PROMOTE_ARRIVALS);
        assert_eq!(fifo.len(), 1, "queued in the FIFO");
        lane.pop().unwrap();
        arrive(HOT_PROMOTE_ARRIVALS);
        let page = exec.jitv2_current_page();
        let hot: Vec<_> = std::iter::from_fn(|| lane.pop()).map(|r| r.page).collect();
        assert_eq!(hot.last(), Some(&page), "promoted again once the lane had room");
        while fifo.pop().is_some() {}
    }

    /// Compiled code is keyed by the bank it was compiled from: when a remap
    /// puts another bank at its address, the address runs that bank's page,
    /// and the code is found again, not recompiled, where its bank went.
    #[cfg(all(feature = "jitv2", not(feature = "lightning")))]
    #[test]
    fn compiled_code_follows_its_bank_through_a_remap() {
        use std::sync::atomic::Ordering;
        let bus = Arc::new(SwapBus { banks: [crate::mem::Memory::new(1), crate::mem::Memory::new(1)], swapped: Default::default() });
        let mut exec: MipsExecutor<PassthroughTlb, PassthroughCache> =
            MipsExecutor::new(bus.clone() as Arc<dyn BusDevice>, PassthroughTlb::default(), &MipsCpuConfig::indy());
        exec.jitv2_inline_compile = true;
        #[cfg(feature = "fetchverify")]
        { exec.core.fetch_verify_on = false; }
        exec.install_jit_hooks();
        // Each bank adds its own number to r2 four times and returns.
        for (bank, add) in [(0u64, 1u16), (1, 2)] {
            for i in 0..4 {
                bus.write32((bank << 20) + 0x1000 + 4 * i, make_i(OP_ADDIU, 2, 2, add));
            }
            bus.write32((bank << 20) + 0x1010, make_r(OP_SPECIAL, 31, 0, 0, 0, FUNCT_JR));
        }
        exec.core.gpr[31] = 0xffff_ffff_8000_f000;
        let arrive = |exec: &mut MipsExecutor<PassthroughTlb, PassthroughCache>, pc: u64| {
            exec.core.pc = pc;
            exec.core.in_delay_slot = false;
            exec.core.jit_trigger = true;
            exec.step_jit();
            exec.jitv2_current_page()
        };
        let low = arrive(&mut exec, 0xffff_ffff_8000_1000);
        assert!(!low.is_null());
        let low = unsafe { &*low };
        let key0 = bus.banks[0].code_page(0x1000).unwrap().key;
        let key1 = bus.banks[1].code_page(0x1000).unwrap().key;
        assert_eq!(low.key, key0, "the page is keyed by its bank, not its address");
        assert!(low.is_runnable(0));
        let compiles = low.compiles_since_flush();

        // The controller swaps the banks, and tells the CPU as a machine does.
        bus.swapped.store(true, Ordering::Relaxed);
        exec.jitv2_layout_changed();
        assert!(low.is_runnable(0), "a remap drops no code");
        assert_eq!(low.addr_of(0), None, "the CPU no longer knows where the page is");

        let other = arrive(&mut exec, 0xffff_ffff_8000_1000);
        assert!(!std::ptr::eq(other, low), "the address now holds the other bank's page");
        assert_eq!(unsafe { &*other }.key, key1);

        let moved = arrive(&mut exec, 0xffff_ffff_8010_1000);
        assert!(std::ptr::eq(moved, low), "the first bank's page is found at its new address");
        assert_eq!(low.addr_of(0), Some((0x101, false)));
        assert_eq!(low.compiles_since_flush(), compiles, "and runs the code it already had");
        let jit = exec.jitv2.clone();
        assert_eq!(jit.lock().pages_used(), 2);
    }

    /// A remap request posted while the CPU is stopped is taken by a step,
    /// and drops no compiled code.
    #[cfg(feature = "jitv2")]
    #[test]
    fn a_remap_request_keeps_compiled_code() {
        use crate::mips_exec::CpuDevice;
        let mem = Arc::new(MockMemory::new());
        let bus: Arc<dyn BusDevice> = mem.clone();
        let mut exec: MipsExecutor<PassthroughTlb, PassthroughCache> =
            MipsExecutor::new(bus, PassthroughTlb::default(), &MipsCpuConfig::indy());
        exec.jitv2_inline_compile = true;
        #[cfg(feature = "fetchverify")]
        { exec.core.fetch_verify_on = false; }
        mem.set_word(0x1000, (OP_BEQ << 26) | 0xFFFF); // beq $0, $0, self
        mem.set_word(0x1004, 0);
        exec.core.pc = 0xffff_ffff_8000_1000;
        let jit = exec.jitv2.clone();
        let cpu = Arc::new(crate::mips_exec::MipsCpu::new(exec));
        let world = crate::smp::World::with_parking(cpu.park_slot().parking().clone());
        world.set_slots(vec![cpu.park_slot()]);
        let page = || {
            let mut jit = jit.lock();
            let slot = jit.page_for(1, 0x1000, mem.as_ref(), false).expect("a page for the spin");
            jit.page_ptr(slot)
        };
        crate::traits::Device::start(&*cpu);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !unsafe { (*page()).is_runnable(0) } {
            assert!(std::time::Instant::now() < deadline, "the spin was never compiled");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        crate::traits::Device::stop(&*cpu);
        let before = page();
        let remaps = jit.lock().stats.remaps.load(std::sync::atomic::Ordering::Relaxed);
        world.layout_changed();
        cpu.step_n_inline(0).unwrap();
        assert_eq!(jit.lock().stats.remaps.load(std::sync::atomic::Ordering::Relaxed), remaps + 1, "the step took the request");
        assert!(unsafe { (*before).is_runnable(0) }, "the page keeps its code through a remap");
        assert_eq!(jit.lock().pages_used(), 1);
    }

    /// 64 entries on one page (four adds and a return each), sync compile.
    #[cfg(all(feature = "jitv2", not(feature = "lightning")))]
    fn sync_arrival_rig() -> (MipsExecutor<PassthroughTlb, PassthroughCache>, Arc<JitCapableMockMemory>) {
        let mem = Arc::new(JitCapableMockMemory::new());
        let bus: Arc<dyn BusDevice> = mem.clone();
        let mut exec: MipsExecutor<PassthroughTlb, PassthroughCache> =
            MipsExecutor::new(bus, PassthroughTlb::default(), &MipsCpuConfig::indy());
        exec.jitv2_inline_compile = true;
        #[cfg(feature = "fetchverify")]
        { exec.core.fetch_verify_on = false; }
        exec.install_jit_hooks();
        for slot in 0..64 {
            let at = 0x1000 + 0x40 * slot;
            for i in 0..4 {
                mem.write32(at + 4 * i, make_i(OP_ADDIU, 2, 2, 1));
            }
            mem.write32(at + 16, make_r(OP_SPECIAL, 31, 0, 0, 0, FUNCT_JR));
        }
        exec.core.gpr[31] = 0xffff_ffff_8000_f000;
        (exec, mem)
    }

    #[cfg(all(feature = "jitv2", not(feature = "lightning")))]
    fn sync_arrive(exec: &mut MipsExecutor<PassthroughTlb, PassthroughCache>, slot: u64) {
        exec.core.pc = 0xffff_ffff_8000_1000 + 0x40 * slot;
        exec.core.in_delay_slot = false;
        exec.core.jit_trigger = true;
        exec.step_jit();
    }

    #[cfg(all(feature = "jitv2", not(feature = "lightning")))]
    fn sync_compiles(exec: &MipsExecutor<PassthroughTlb, PassthroughCache>, mem: &JitCapableMockMemory) -> u32 {
        let jit = exec.jitv2.clone();
        let mut jit = jit.lock();
        let slot = jit.page_for(1, 0x1000, mem, false).expect("the page");
        unsafe { &*jit.page_ptr(slot) }.compiles_since_flush()
    }

    /// New entries on a page with code compile once when it gets hot, not per entry.
    #[cfg(all(feature = "jitv2", not(feature = "lightning")))]
    #[test]
    fn sync_compile_recompiles_a_page_once_per_hot_promotion() {
        use crate::jitv2::jitv2::HOT_PROMOTE_ARRIVALS;
        let (mut exec, mem) = sync_arrival_rig();
        sync_arrive(&mut exec, 0);
        assert_eq!(sync_compiles(&exec, &mem), 1, "a page with no code compiles at once");
        for slot in 1..64 {
            sync_arrive(&mut exec, slot);
        }
        assert_eq!(sync_compiles(&exec, &mem), 1, "63 new entries did not recompile it");
        for i in 0..HOT_PROMOTE_ARRIVALS as u64 {
            sync_arrive(&mut exec, 1 + i % 63);
        }
        assert_eq!(sync_compiles(&exec, &mem), 2, "the hot page recompiled once for all of them");
    }

    /// Interpreted arrivals on a page with code never set the in-flight flag `j2 pcp` shows.
    #[cfg(all(feature = "jitv2", not(feature = "lightning")))]
    #[test]
    fn sync_compile_leaves_a_page_with_code_unscheduled() {
        let (mut exec, mem) = sync_arrival_rig();
        sync_arrive(&mut exec, 0);
        for slot in 1..8 {
            sync_arrive(&mut exec, slot);
        }
        let jit = exec.jitv2.clone();
        let mut jit = jit.lock();
        let slot = jit.page_for(1, 0x1000, &*mem, false).expect("the page");
        assert!(!unsafe { &*jit.page_ptr(slot) }.is_scheduled());
    }

    /// A stale page waits to get hot too: stores between new entries don't compile per arrival.
    #[cfg(all(feature = "jitv2", not(feature = "lightning")))]
    #[test]
    fn sync_compile_does_not_recompile_a_stale_page_per_arrival() {
        let (mut exec, mem) = sync_arrival_rig();
        sync_arrive(&mut exec, 0);
        for slot in 1..64 {
            unsafe { &*mem.gen_ptr(0x1000) }.fetch_add(1, std::sync::atomic::Ordering::Release);
            sync_arrive(&mut exec, slot);
        }
        assert_eq!(sync_compiles(&exec, &mem), 1, "63 stores and new entries did not recompile it");
    }

    /// A monitor command stops and restarts a running CPU through the park bit,
    /// which a hold also uses, so a held CPU must stay held.
    #[test]
    fn a_monitor_command_leaves_a_held_cpu_held() {
        use crate::smp::{HOLD_HEART, HOST_PARK_BIT};
        use std::sync::atomic::Ordering;
        let cpu = nop_cpu();
        let park = crate::mips_exec::CpuDevice::park_slot(&cpu);
        park.hold(HOLD_HEART);
        crate::traits::Device::start(&cpu);
        park.wait_parked();

        let (r, _) = mon(&cpu, "regs");
        assert!(r.is_ok());
        assert!(cpu.is_running());
        let word = unsafe { &*cpu.interrupts_ptr() };
        assert_ne!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0, "the command released the hold");

        park.release(HOLD_HEART);
        assert_eq!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0);
        crate::traits::Device::stop(&cpu);
    }

    /// A remap posts a JIT flush through the park bit; a monitor `step` must take it.
    #[cfg(feature = "jitv2")]
    #[test]
    fn a_monitor_step_after_a_remap_still_steps() {
        let cpu = nop_cpu();
        let slot = crate::mips_exec::CpuDevice::park_slot(&cpu);
        let world = crate::smp::World::with_parking(slot.parking().clone());
        world.set_slots(vec![slot]);
        world.layout_changed();
        let (r, out) = mon(&cpu, "step 2");
        assert!(r.is_ok(), "{:?}", r);
        assert!(!out.contains("giving up"), "{}", out);
    }

    /// A guest spinning in a region the JIT compiled never returns to the run
    /// loop on its own, so `stop` used to join a thread that only looked at
    /// `running` between steps. The spin is one `beq` to itself, the smallest
    /// loop jitv2 keeps inside compiled code; the test waits until that code
    /// is published and then requires `stop` to return.
    #[cfg(all(feature = "jitv2", not(feature = "lightning")))]
    #[test]
    fn stop_returns_while_the_guest_spins_in_compiled_code() {
        use std::time::{Duration, Instant};
        let mem = Arc::new(MockMemory::new());
        let bus: Arc<dyn BusDevice> = mem.clone();
        let mut exec: MipsExecutor<PassthroughTlb, PassthroughCache> =
            MipsExecutor::new(bus, PassthroughTlb::default(), &MipsCpuConfig::indy());
        // Compile in the CPU thread, so no compile worker has to exist.
        exec.jitv2_inline_compile = true;
        #[cfg(feature = "fetchverify")]
        { exec.core.fetch_verify_on = false; }
        mem.set_word(0x1000, (OP_BEQ << 26) | 0xFFFF); // beq $0, $0, self
        mem.set_word(0x1004, 0);
        exec.core.pc = 0xffff_ffff_8000_1000;
        let jit = exec.jitv2.clone();
        let cpu = Arc::new(crate::mips_exec::MipsCpu::new(exec));
        crate::traits::Device::start(&*cpu);

        let compiled = || {
            let mut jit = jit.lock();
            let slot = jit.page_for(1, 0x1000, mem.as_ref(), false).expect("page for the spin");
            unsafe { (*jit.page_ptr(slot)).is_runnable(0) }
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !compiled() {
            assert!(Instant::now() < deadline, "the spin was never compiled");
            std::thread::sleep(Duration::from_millis(1));
        }
        // Let it reach the loop inside compiled code.
        std::thread::sleep(Duration::from_millis(50));

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let stopper = cpu.clone();
        std::thread::spawn(move || {
            crate::traits::Device::stop(&*stopper);
            let _ = done_tx.send(());
        });
        // A failed run leaves the stopper and the spinning CPU behind; the
        // test process exits regardless.
        done_rx.recv_timeout(Duration::from_secs(5)).expect("stop did not return while the guest spun in compiled code");
        assert!(!cpu.is_running());

        // The stop request must not outlive the stop: the CPU runs again, and
        // stops again.
        crate::traits::Device::start(&*cpu);
        assert!(cpu.is_running());
        std::thread::sleep(Duration::from_millis(20));
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let stopper = cpu.clone();
        std::thread::spawn(move || {
            crate::traits::Device::stop(&*stopper);
            let _ = done_tx.send(());
        });
        done_rx.recv_timeout(Duration::from_secs(5)).expect("second stop did not return");
    }

    /// Under `ci_clock` no timer thread raises IP7, and a spin on one `beq`
    /// never leaves compiled code, so compiled code must test the deadline.
    #[cfg(all(feature = "jitv2", feature = "ci_clock"))]
    #[test]
    fn ci_clock_a_compiled_spin_takes_the_compare_deadline() {
        use crate::mips_core::{STATUS_EXL, STATUS_IE, STATUS_IM_SHIFT};
        use crate::smp::HOST_PARK_BIT;
        use std::sync::atomic::Ordering;
        let mem = Arc::new(MockMemory::new());
        let bus: Arc<dyn BusDevice> = mem.clone();
        let mut exec: MipsExecutor<PassthroughTlb, PassthroughCache> =
            MipsExecutor::new(bus, PassthroughTlb::default(), &MipsCpuConfig::indy());
        exec.jitv2_inline_compile = true;
        // Compiled code calls the Compare hook at a cycle flush.
        exec.install_jit_hooks();
        #[cfg(feature = "fetchverify")]
        { exec.core.fetch_verify_on = false; }
        mem.set_word(0x1000, (OP_BEQ << 26) | 0xFFFF); // beq $0, $0, self
        mem.set_word(0x1004, 0);
        exec.core.pc = 0xffff_ffff_8000_1000;
        exec.core.cp0_status = STATUS_IE | (1 << (STATUS_IM_SHIFT + 7));
        exec.core.count_fire_cycle = 100;

        // A failed run spins in compiled code for good; the park bit, which
        // compiled code does see, gets it out so the test fails instead.
        struct Irq(*const std::sync::atomic::AtomicU64);
        unsafe impl Send for Irq {}
        let irq = Irq(exec.interrupts_ptr());
        let (done, stop) = std::sync::mpsc::channel::<()>();
        let watchdog = std::thread::spawn(move || {
            let irq = irq;
            if stop.recv_timeout(std::time::Duration::from_secs(2)).is_err() {
                // SAFETY: the executor outlives this thread, which is joined below.
                unsafe { &*irq.0 }.fetch_or(HOST_PARK_BIT, Ordering::SeqCst);
            }
        });
        for _ in 0..100_000 {
            exec.step_jit();
            if exec.core.cp0_status & STATUS_EXL != 0
                || exec.core.hot.interrupts.load(Ordering::SeqCst) & HOST_PARK_BIT != 0 {
                break;
            }
        }
        let _ = done.send(());
        watchdog.join().unwrap();
        assert_eq!(exec.core.hot.interrupts.load(Ordering::SeqCst) & HOST_PARK_BIT, 0,
            "the compiled spin ran 2 s past the deadline");
        assert_ne!(exec.core.cp0_status & STATUS_EXL, 0, "no interrupt taken");
    }

    /// The core of a stopped `MipsCpu`, for a test to set up or inspect.
    fn stopped_core(cpu: &crate::mips_exec::MipsCpu<PassthroughTlb, PassthroughCache>) -> &mut crate::mips_core::MipsCore {
        assert!(!cpu.is_running());
        // SAFETY: the CPU thread is not running, and the executor outlives
        // the test's use of the reference.
        unsafe { &mut *(cpu.core_ptr() as *mut crate::mips_core::MipsCore) }
    }

    /// The monitor's `cop0` dump reads Count the way a debugger does: the
    /// guest's last read, which a later Compare write is classified against,
    /// stays what the guest read (issue 302).
    #[test]
    fn the_monitor_cop0_dump_is_not_a_guest_count_read() {
        let cpu = nop_cpu();
        let core = stopped_core(&cpu);
        core.count_last_guest_read = 0x1234;
        core.cp0_count = 0x8000;
        core.reanchor_count_and_reschedule();
        let (r, out) = mon(&cpu, "cop0");
        assert!(r.is_ok(), "{:?}", r);
        assert!(out.contains("Count"), "{}", out);
        assert_eq!(stopped_core(&cpu).count_last_guest_read, 0x1234);
    }

    /// A snapshot carries the guest's last Count read, so a Compare write
    /// right after the restore is classified as it would have been without
    /// the snapshot. A snapshot without it takes the restored Count.
    #[test]
    fn a_snapshot_keeps_the_guests_last_count_read() {
        use crate::traits::Saveable;
        let cpu = nop_cpu();
        stopped_core(&cpu).count_last_guest_read = 0x1234;
        stopped_core(&cpu).cp0_count = 0x2000;
        let saved = cpu.save_state();
        stopped_core(&cpu).count_last_guest_read = 0xdead_beef;
        cpu.load_state(&saved).unwrap();
        assert_eq!(stopped_core(&cpu).count_last_guest_read, 0x1234);

        let mut old = saved.clone();
        old.get_mut("cp0").unwrap().as_table_mut().unwrap().remove("count_last_guest_read");
        stopped_core(&cpu).count_last_guest_read = 0xdead_beef;
        cpu.load_state(&old).unwrap();
        assert_eq!(stopped_core(&cpu).count_last_guest_read, 0x2000);
    }

    /// Entry points requested before a restore were found in other contents.
    #[cfg(feature = "jitv2")]
    #[test]
    fn a_snapshot_restore_forgets_compile_requests() {
        use crate::traits::Saveable;
        let cpu = nop_cpu();
        let saved = cpu.save_state();
        let jit = cpu.jitv2();
        let mem = JitCapableMockMemory::new();
        let page = jit.lock().page_for(1, 0x1000, &mem, false).unwrap();
        let requested = |offset| unsafe { &*jit.lock().page_ptr(page) }.is_requested(offset);
        unsafe { &*jit.lock().page_ptr(page) }.mark_requested(4);
        assert!(requested(4));
        cpu.load_state(&saved).unwrap();
        assert!(!requested(4));
    }

    /// `mfc0 t0, Count` in a loop, with Compare armed 1 ms ahead and no
    /// timer thread at all: only the Count read can see Count step over
    /// Compare. It must raise IP7, and the loop must take the interrupt,
    /// interpreted and (under jitv2) compiled.
    #[cfg(not(feature = "ci_clock"))]
    fn count_read_loop_takes_the_timer(jit: bool) {
        use crate::mips_core::{STATUS_EXL, STATUS_IE, STATUS_IM_SHIFT};
        use crate::smp::HOST_PARK_BIT;
        use std::sync::atomic::Ordering;
        use std::time::{Duration, Instant};
        // Compiling expects the default jitv2 enable table.
        #[cfg(feature = "jitv2")]
        let _table = crate::jitv2::opcode_support::table_stable();
        let mem = Arc::new(MockMemory::new());
        let bus: Arc<dyn BusDevice> = mem.clone();
        let mut exec: MipsExecutor<PassthroughTlb, PassthroughCache> =
            MipsExecutor::new(bus, PassthroughTlb::default(), &MipsCpuConfig::indy());
        #[cfg(feature = "jitv2")]
        {
            exec.jitv2_inline_compile = true;
            exec.install_jit_hooks();
        }
        #[cfg(feature = "fetchverify")]
        { exec.core.fetch_verify_on = false; }
        // A native entry word, so the region does not start on the CP0 head.
        mem.set_word(0x1000, 0); // nop
        mem.set_word(0x1004, (OP_COP0 << 26) | (RS_MFC0 << 21) | (8 << 16) | (9 << 11)); // mfc0 t0, Count
        mem.set_word(0x1008, (OP_BEQ << 26) | 0xFFFD); // beq $0, $0, 0x1000
        mem.set_word(0x100C, 0);
        exec.core.pc = 0xffff_ffff_8000_1000;
        // IE stays off until the deadline is armed: nothing may be taken
        // while the loop gets compiled.
        exec.core.cp0_status = 1 << (STATUS_IM_SHIFT + 7);
        exec.core.set_count_hz(90_000_000); // the O2's Count
        exec.core.write_cp0(9, 0);
        // Out of reach while the loop gets compiled.
        exec.core.write_cp0(11, 0x8000_0000);

        let parked = |exec: &MipsExecutor<PassthroughTlb, PassthroughCache>| {
            exec.core.hot.interrupts.load(Ordering::SeqCst) & HOST_PARK_BIT != 0
        };
        let step = |exec: &mut MipsExecutor<PassthroughTlb, PassthroughCache>| {
            #[cfg(feature = "jitv2")]
            if jit { exec.step_jit(); return; }
            let _ = jit;
            exec.step_int();
        };

        #[cfg(feature = "jitv2")]
        if jit {
            let jv = exec.jitv2.clone();
            let compiled = || {
                let mut jv = jv.lock();
                let slot = jv.page_for(1, 0x1000, mem.as_ref(), false).expect("page for the loop");
                unsafe { (*jv.page_ptr(slot)).is_runnable(0) }
            };
            // Arrive at the loop head with a compile request, as a page
            // crossing does.
            for _ in 0..16 {
                if compiled() { break; }
                exec.core.pc = 0xffff_ffff_8000_1000;
                exec.core.in_delay_slot = false;
                exec.core.jit_trigger = true;
                step(&mut exec);
            }
            assert!(compiled(), "the loop was never compiled");
            exec.core.pc = 0xffff_ffff_8000_1000;
            exec.core.in_delay_slot = false;
        }

        // A failed run loops for good; the park bit, which compiled code does
        // see, gets it out so the test fails instead.
        struct Irq(*const std::sync::atomic::AtomicU64);
        unsafe impl Send for Irq {}
        let irq = Irq(exec.interrupts_ptr());
        let (done, stop) = std::sync::mpsc::channel::<()>();
        let watchdog = std::thread::spawn(move || {
            let irq = irq;
            if stop.recv_timeout(Duration::from_secs(5)).is_err() {
                // SAFETY: the executor outlives this thread, which is joined below.
                unsafe { &*irq.0 }.fetch_or(HOST_PARK_BIT, Ordering::SeqCst);
            }
        });

        // The Count write starts the 1 ms, so the clock is read before it: a
        // host that stalls anywhere from here on only makes the interrupt
        // later. `count_now` would not do as the start, because until the next
        // instruction it repeats the last Count, however old that is.
        let t0 = Instant::now();
        exec.core.write_cp0(9, 0);
        exec.core.write_cp0(11, 90_000);
        exec.core.cp0_status |= STATUS_IE;
        assert_eq!(exec.core.hot.interrupts.load(Ordering::SeqCst) & crate::mips_core::CAUSE_IP7 as u64, 0);
        while exec.core.cp0_status & STATUS_EXL == 0 && !parked(&exec) {
            step(&mut exec);
        }
        let _ = done.send(());
        watchdog.join().unwrap();
        assert!(!parked(&exec), "the loop ran 5 s past a 1 ms Compare deadline (jit = {jit})");
        assert_ne!(exec.core.cp0_status & STATUS_EXL, 0, "no interrupt taken");
        assert!(t0.elapsed() >= Duration::from_micros(900), "taken before Count reached Compare");
    }

    #[cfg(not(feature = "ci_clock"))]
    #[test]
    fn an_interpreted_count_read_past_compare_takes_the_timer() {
        count_read_loop_takes_the_timer(false);
    }

    #[cfg(all(feature = "jitv2", not(feature = "ci_clock")))]
    #[test]
    fn a_compiled_count_read_past_compare_takes_the_timer() {
        count_read_loop_takes_the_timer(true);
    }

    #[test]
    fn bad_conditions_are_refused_and_lists_round_trip() {
        let cpu = nop_cpu();
        let (r, _) = mon(&cpu, "bp add 0x80001000 pc if c0_badaddr == 0");
        assert!(r.unwrap_err().contains("bad condition"), "a typo must not make a silent breakpoint");
        assert!(mon(&cpu, "bp add 0x80001000 pc if (c0_badvaddr & 0xc0000000) == 0x80000000").0.is_ok());
        assert!(mon(&cpu, "bp add 0x80002000 write").0.is_ok());
        assert!(mon(&cpu, "bp disable 2").0.is_ok());
        assert!(mon(&cpu, "bp ignore 1 3").0.is_ok());
        let path = std::env::temp_dir().join(format!("iris-bp-{}.txt", std::process::id()));
        let p = path.to_str().unwrap();
        assert!(mon(&cpu, &format!("bp save {}", p)).0.is_ok());
        assert!(mon(&cpu, "bp clear").0.is_ok());
        assert!(!mon(&cpu, "bp list").1.contains("1:"));
        let (r, out) = mon(&cpu, &format!("bp load {}", p));
        assert!(r.is_ok(), "{:?} {}", r, out);
        let (_, list) = mon(&cpu, "bp list");
        assert!(list.contains("if (c0_badvaddr & 0xc0000000) == 0x80000000"), "{}", list);
        assert!(list.contains("write disabled"), "{}", list);
        let _ = std::fs::remove_file(&path);
    }

    /// `irqs_taken` counts the interrupts that may have made work for other
    /// CPUs: every taken interrupt but the CP0 timer's tick alone.
    #[test]
    fn irqs_taken_leaves_out_the_timer_tick_alone() {
        use crate::mips_core::{CAUSE_IP2, CAUSE_IP7, STATUS_IE, STATUS_IM_SHIFT};
        use std::sync::atomic::Ordering;
        let (mut exec, _mem) = create_executor();
        let take = |exec: &mut MipsExecutor<_, _>, lines: u32| {
            exec.core.cp0_status = STATUS_IE | (0xFF << STATUS_IM_SHIFT);
            exec.core.cp0_cause = 0;
            exec.core.pc = 0xFFFF_FFFF_8000_1000;
            exec.core.hot.interrupts.store(lines as u64, Ordering::SeqCst);
            exec.step_int();
            assert_ne!(exec.core.cp0_status & crate::mips_core::STATUS_EXL, 0, "the interrupt was taken");
        };
        exec.core.smp = true;
        take(&mut exec, CAUSE_IP7);
        assert_eq!(exec.core.irqs_taken, 0, "a timer tick alone is not counted");
        assert_eq!(exec.core.irq_lines_untold, 0, "nor are the other CPUs told of it");
        // Only the idle parker tells the other CPUs anything.
        let told = |lines: u32| if cfg!(feature = "idle-pause") { lines } else { 0 };
        // The next is too early for a clock's, unless the host stalls.
        for _ in 0..50 {
            if exec.core.irq_lines_untold == 0 {
                take(&mut exec, CAUSE_IP7);
            }
        }
        assert_eq!(exec.core.irqs_taken, 0);
        assert_eq!(exec.core.irq_lines_untold, told(CAUSE_IP7), "they are when it is a fast timer's");
        take(&mut exec, CAUSE_IP2);
        assert_eq!(exec.core.irqs_taken, 1);
        take(&mut exec, CAUSE_IP2 | CAUSE_IP7);
        assert_eq!(exec.core.irqs_taken, 2, "a device line with the tick is counted");
        assert_eq!(exec.core.irq_lines_untold, told(CAUSE_IP2 | CAUSE_IP7));
        // A machine with one CPU has nobody to tell.
        (exec.core.smp, exec.core.irq_lines_untold) = (false, 0);
        take(&mut exec, CAUSE_IP2);
        assert_eq!((exec.core.irqs_taken, exec.core.irq_lines_untold), (3, 0));
    }

    /// The end of an interrupt's handler has the other CPUs look for work:
    /// the `ERET` back into a program, or the write to Status with which IRIX
    /// starts its idle loop again. An exception inside the handler (a TLB
    /// refill) and a change of level there do not yet.
    #[cfg(feature = "idle-pause")]
    #[test]
    fn the_end_of_an_interrupt_handler_tells_the_other_cpus() {
        use crate::mips_core::{CAUSE_IP2, CAUSE_IP7, STATUS_EXL, STATUS_IE, STATUS_IM_SHIFT};
        use std::sync::atomic::Ordering;
        const BASE: u64 = 0xFFFF_FFFF_8000_0000;
        let all = 0xFF << STATUS_IM_SHIFT;
        for by_eret in [true, false] {
            let (mut exec, mem) = create_executor();
            mem.set_word(0x1000, make_r(OP_COP0, RS_TLB, 0, 0, 0, FUNCT_ERET));
            mem.set_word(0x1100, make_r(OP_COP0, RS_MTC0, 2, 12, 0, 0));
            exec.core.smp = true;
            let parking = exec.core.parking.clone();
            parking.seen.store(0b11, Ordering::SeqCst);
            // The timer's interrupt came in the middle of a device's handler.
            exec.core.irq_lines_untold = CAUSE_IP2 | CAUSE_IP7;
            let mut to = |status: u32| {
                if by_eret {
                    exec.core.cp0_status = status | STATUS_EXL;
                    exec.core.cp0_epc = BASE + 0x2000;
                    exec.core.pc = BASE + 0x1000;
                } else {
                    exec.core.cp0_status = 0;
                    exec.core.write_gpr(2, status as u64);
                    exec.core.pc = BASE + 0x1100;
                }
                exec.step_int();
                assert_eq!(exec.core.cp0_status & (STATUS_IE | all), status, "the instruction ran");
                parking.kicked.swap(0, Ordering::SeqCst)
            };
            assert_eq!(to(STATUS_IE | all & !(CAUSE_IP2 | CAUSE_IP7)), 0, "in the timer's handler: its line is masked");
            assert_eq!(to(STATUS_IE | all & !CAUSE_IP2), 0b10, "back in the device's");
            assert_eq!(to(STATUS_IE | all & !CAUSE_IP2), 0, "told once");
            assert_eq!(to(all), 0, "no interrupt is taken yet");
            assert_eq!(to(STATUS_IE | all), 0b10, "and that is done too");
            assert_eq!(to(STATUS_IE | all), 0);
        }
    }

    /// The kernel pattern that hung a real IRIX 6.5.22 boot after hours:
    /// a loop that raises the spl (`splhi`: only IP6, the bus error, left
    /// unmasked on IP22), spins a while, drops it again (`splx`) and tests a
    /// flag that an interrupt handler sets. Most of each pass is masked, so
    /// the idle detector sees the repeated state there and parks; the
    /// timer's interrupt then arrives *masked*. `park` used to wait for
    /// `ip & im`, which a masked line never satisfies, so the CPU slept
    /// through the interrupt that would have been taken a few instructions
    /// later at `splx` - for good. This runs the guest, the 1000-step
    /// batches and the park exactly as `MipsCpu::start`'s loop does, raises
    /// IP4 from another thread the way a device does, and requires the loop
    /// to finish. See clanker/perf/idle-pause-masked-interrupt-must-wake.md.
    #[cfg(feature = "idle-pause")]
    #[test]
    fn idle_park_wakes_for_an_interrupt_masked_by_a_raised_spl() {
        use crate::idle_park::IdleParkState;
        use crate::mips_core::{CAUSE_IP4, STATUS_EXL, STATUS_IE, STATUS_IM_SHIFT};
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        use std::sync::mpsc::channel;
        use std::time::Duration;

        const T0: u32 = 8; // flag's address
        const T1: u32 = 9; // splhi: IE | IM6
        const T2: u32 = 10; // splx: IE | every IM bit
        const T3: u32 = 11; // the flag, read
        const T4: u32 = 12; // 1, for the handler to store
        const T5: u32 = 13; // the handler's Status: EXL | IE | IM6
        const STATUS: u32 = 12;
        // A pass is NOPS + 6 = 197 instructions. The PC-cluster detector
        // samples every 32 instructions, so the loop length must not share a
        // factor with the sample interval in a way that aliases to one PC;
        // 197 is coprime with 32 and with the 1000-instruction batch.
        const NOPS: u32 = 191;
        let mtc0 = |rt: u32, rd: u32| (OP_COP0 << 26) | (0x04 << 21) | (rt << 16) | (rd << 11);
        let lw = |rt: u32, base: u32| (OP_LW << 26) | (base << 21) | (rt << 16);
        let sw = |rt: u32, base: u32| (OP_SW << 26) | (base << 21) | (rt << 16);
        let beq = |rs: u32, rt: u32, off: i32| (OP_BEQ << 26) | (rs << 21) | (rt << 16) | (off as u32 & 0xFFFF);
        let eret = (OP_COP0 << 26) | (RS_TLB << 21) | FUNCT_ERET;
        let im6 = 1u32 << (STATUS_IM_SHIFT + 6);
        let loop_pa = 0x1000u64;
        let done_pa = loop_pa + 4 * (NOPS as u64 + 6);
        let kseg0 = |pa: u64| 0xFFFF_FFFF_8000_0000u64 | pa;

        struct Ptr(*const AtomicU64);
        unsafe impl Send for Ptr {}

        let parking = std::sync::Arc::new(crate::smp::Parking::new());
        let cpu_parking = parking.clone();
        let running = std::sync::Arc::new(AtomicBool::new(true));
        let (ptr_tx, ptr_rx) = channel::<Ptr>();
        let (done_tx, done_rx) = channel::<Result<u32, u64>>();
        let run = running.clone();
        let cpu = std::thread::spawn(move || {
            let (mut exec, mem) = create_executor();
            exec.core.parking = cpu_parking;
            // the loop
            let mut a = loop_pa;
            let mut put = |w: u32| { mem.set_word(a, w); a += 4; };
            put(mtc0(T1, STATUS)); // splhi
            for _ in 0..NOPS {
                put(0); // masked: nothing changes, so the state repeats
            }
            put(mtc0(T2, STATUS)); // splx: a pending interrupt is taken here
            put(0);
            put(lw(T3, T0));
            put(beq(T3, 0, -(NOPS as i32 + 5)));
            put(0);
            put(beq(0, 0, -1)); // done: spin here
            put(0);
            // the handler: the flag set, IP4 left masked, back
            for (k, w) in [sw(T4, T0), mtc0(T5, STATUS), 0, 0, eret, 0].iter().enumerate() {
                mem.set_word(0x180 + 4 * k as u64, *w);
            }
            exec.core.gpr[T0 as usize] = kseg0(0x2000);
            exec.core.gpr[T1 as usize] = (STATUS_IE | im6) as u64;
            exec.core.gpr[T2 as usize] = (STATUS_IE | (0xFF << STATUS_IM_SHIFT)) as u64;
            exec.core.gpr[T4 as usize] = 1;
            exec.core.gpr[T5 as usize] = (STATUS_EXL | STATUS_IE | im6) as u64;
            // mid-pass, masked, as a batch would leave it
            exec.core.cp0_status = STATUS_IE | im6;
            exec.core.pc = kseg0(loop_pa + 4 * 100);
            exec.core.cp0_compare = 1; // (park only once a deadline is armed)
            ptr_tx.send(Ptr(&exec.core.hot.interrupts as *const AtomicU64)).unwrap();

            let mut idle = IdleParkState::ready();
            let mut parks = 0u32;
            while run.load(Ordering::Relaxed) {
                for _ in 0..1000 {
                    exec.step_int();
                    idle.sample(&exec.core);
                }
                if exec.core.pc == kseg0(done_pa) || exec.core.pc == kseg0(done_pa + 4) {
                    done_tx.send(Ok(parks)).unwrap();
                    return;
                }
                match idle.update(&exec.core) {
                    crate::idle_park::IdleDecision::Park => {
                        parks += 1;
                        idle.park(&mut exec.core, &run);
                    }
                    crate::idle_park::IdleDecision::Pace => {
                        parks += 1;
                        idle.pace(&mut exec.core, &run);
                    }
                    crate::idle_park::IdleDecision::None => {}
                }
            }
            done_tx.send(Err(exec.core.pc)).unwrap();
        });

        let p = ptr_rx.recv().unwrap();
        // the guest parked in the masked stretch: now the timer
        let t0 = std::time::Instant::now();
        while !parking.any_parked() && t0.elapsed() < Duration::from_secs(5) {
            std::thread::yield_now();
        }
        unsafe { &*p.0 }.fetch_or(CAUSE_IP4 as u64, Ordering::SeqCst);
        parking.wake();
        let got = match done_rx.recv_timeout(Duration::from_secs(5)) {
            Ok(r) => r,
            Err(_) => {
                running.store(false, Ordering::SeqCst); // let `park` go
                done_rx.recv_timeout(Duration::from_secs(5)).expect("CPU thread")
            }
        };
        cpu.join().unwrap();
        match got {
            Ok(parks) => assert!(parks > 0,
                "the masked stretch should have been parked in before IP4 came: \
                 the test isn't exercising the park"),
            Err(pc) => panic!("still at {pc:#x} 5 s after IP4 was raised: the CPU \
                               parked through an interrupt masked only by the spl"),
        }
    }

    /// A bus whose reads fail, recording each time it is asked to explain
    /// a failure.
    struct FailingProbe {
        explains: bool,
        asked: Mutex<Vec<(u64, usize)>>,
    }

    impl BusDevice for FailingProbe {
        fn read32(&self, addr: u64) -> BusRead32 {
            if addr == 0x2000 { BusRead32::ok(0x1234_5678) } else { BusRead32::err() }
        }
        fn describe_fault(&self, addr: u64, size: usize) -> Option<String> {
            self.asked.lock().unwrap().push((addr, size));
            self.explains.then(|| "probe failed".to_string())
        }
    }

    /// A described fault is labelled but not different: the same exception
    /// and BadVAddr, and the bus is asked only after a read has failed.
    #[test]
    fn test_described_uncached_read_fault_still_raises_the_bus_error() {
        // `describe_fault` is asked only when the notice prints; keep other
        // tests' notices at the same site and key from suppressing it.
        let _due = crate::devlog::NoticeAlwaysDue::new();
        let mut outcome = Vec::new();
        for explains in [false, true] {
            let bus = Arc::new(FailingProbe { explains, asked: Mutex::new(Vec::new()) });
            let dev: Arc<dyn BusDevice> = bus.clone();
            let mut exec: MipsExecutor<PassthroughTlb, PassthroughCache> = MipsExecutor::new(dev, PassthroughTlb::default(), &MipsCpuConfig::indy());
            disable_jitv2(&mut exec);
            exec.core.write_gpr(4, 0xFFFFFFFF_A0000000u64);

            // A good read never asks.
            let ok = exec.exec(make_i(OP_LW, 4, 8, 0x2000));
            assert_eq!(ok, EXEC_COMPLETE);
            assert_eq!(exec.core.read_gpr(8) as u32, 0x1234_5678);
            assert!(bus.asked.lock().unwrap().is_empty());

            let st = exec.exec(make_i(OP_LW, 4, 9, 0x100));
            assert_ne!(st, EXEC_COMPLETE, "the read must still fault");
            assert_eq!(*bus.asked.lock().unwrap(), vec![(0x100, 4)]);
            outcome.push((st, exec.core.cp0_badvaddr, exec.core.cp0_cause));
        }
        assert_eq!(outcome[0], outcome[1], "an explanation must not change what the guest sees");
    }

    /// An uncached instruction fetch from a failing bus takes the instruction
    /// bus error, with or without a description: the same status, Cause, EPC
    /// and BadVAddr, and the bus is asked once, after the fetch failed.
    #[test]
    fn test_described_uncached_fetch_fault_still_raises_the_bus_error() {
        // `describe_fault` is asked only when the notice prints; keep other
        // tests' notices at the same site and key from suppressing it.
        let _due = crate::devlog::NoticeAlwaysDue::new();
        let mut outcome = Vec::new();
        for explains in [false, true] {
            let bus = Arc::new(FailingProbe { explains, asked: Mutex::new(Vec::new()) });
            let dev: Arc<dyn BusDevice> = bus.clone();
            let mut exec: MipsExecutor<PassthroughTlb, PassthroughCache> = MipsExecutor::new(dev, PassthroughTlb::default(), &MipsCpuConfig::indy());
            disable_jitv2(&mut exec);
            exec.core.cp0_badvaddr = 0x5555;
            exec.core.pc = 0xFFFFFFFF_A0000100;

            // The bus's BUS_ERR becomes IBE; a bus error leaves BadVAddr alone.
            assert_eq!(exec.step_int(), exec_exception(crate::mips_exec::EXC_IBE));
            assert_eq!(exec.core.cp0_epc, 0xFFFFFFFF_A0000100);
            assert_eq!(exec.core.cp0_badvaddr, 0x5555);
            assert_eq!(*bus.asked.lock().unwrap(), vec![(0x100, 4)]);
            outcome.push(exec.core.cp0_cause);
        }
        assert_eq!(outcome[0], outcome[1], "an explanation must not change what the guest sees");
    }

    type TlbExec<C> = Box<MipsExecutor<crate::mips_tlb::MipsTlb, C>>;

    fn on_big_stack(f: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new().stack_size(16 << 20).spawn(f).unwrap().join().unwrap(); // MipsTlb is large
    }

    /// A 64-bit kernel executor with a TLB, over `bus`.
    fn tlb_exec<C: CpuModel + From<Arc<dyn BusDevice>>>(bus: Arc<dyn BusDevice>) -> TlbExec<C> {
        let cfg = MipsCpuConfig::for_model::<C>(Arc::new(crate::memory_map::ip22::memory_map(false)));
        let mut exec = Box::new(MipsExecutor::new(bus, crate::mips_tlb::MipsTlb::new(C::TLB_ENTRIES), &cfg));
        disable_jitv2(&mut exec);
        exec.install_status_cb();
        exec.set_cp0_status((exec.core.cp0_status & !crate::mips_core::STATUS_ERL) | STATUS_KX);
        exec
    }

    /// Write CP0 registers `regs` (register, value), then run the TLB op `funct`.
    fn tlb_op<C: CpuModel>(exec: &mut TlbExec<C>, regs: &[(u32, u64)], funct: u32) {
        for &(rd, value) in regs {
            exec.core.write_gpr(1, value);
            assert_eq!(exec.exec((OP_COP0 << 26) | (RS_DMTC0 << 21) | (1 << 16) | (rd << 11)), EXEC_COMPLETE);
        }
        assert_eq!(exec.exec((OP_COP0 << 26) | (RS_TLB << 21) | funct), EXEC_COMPLETE);
    }

    /// EntryHi and the TLB keep VPN2 bits 43:40, which the R4400's 40-bit
    /// address space lacks. Fix: R10000 address widths.
    #[test]
    fn cp0_entryhi_and_tlb_match_full_xuseg_va() {
        on_big_stack(|| {
            const VA: u64 = 0x0000_0123_4000_0000;
            fn check<C: CpuModel + From<Arc<dyn BusDevice>>>(full_va: bool) {
                let mem = Arc::new(MockMemory::new());
                mem.set_word(0x5_0000, 0xdead_beef);
                let mut exec = tlb_exec::<C>(mem);
                let lo0 = ((0x5_0000u64 >> 12) << 6) | (3 << 3) | (1 << 2) | (1 << 1);
                tlb_op(&mut exec, &[(10, VA), (0, 0), (5, 0), (2, lo0), (3, 0)], FUNCT_TLBWI);
                let result = exec.read_data::<4>(VA);
                if full_va {
                    assert_eq!((exec.core.cp0_entryhi, result), (VA, Ok(0xdead_beef)));
                } else {
                    assert_eq!((result.unwrap_err() >> 2) & 0x1f, EXC_ADEL);
                }
            }
            check::<crate::mips_cache_shadow::R4400ShadowCache>(false);
            check::<crate::mips_cache_shadow::R10000ShadowCache>(true);
        });
    }

    /// An R10000 TLB write clears the EntryLo bits FrameMask names (R10000 UM
    /// v2.0 p. 260) and the PFN bits a 16 KB page leaves out (pp. 299-300), and
    /// keeps the wider PFN and attribute; the R4400 has no FrameMask.
    /// Fix: FrameMask, the wider EntryLo, TLBR's page-size masking.
    #[test]
    fn tlb_write_applies_framemask_and_page_size_on_the_r10000() {
        use crate::mips_cache_shadow::{R4400ShadowCache, R10000ShadowCache};
        fn entry<C: CpuModel + From<Arc<dyn BusDevice>>>(framemask: u64) -> (u64, u64, u64) {
            const VA: u64 = 0x4000_0000;
            let lo0 = (0xC0_0300_4000u64 >> 12 << 6) | 0xC0 | (3 << 3) | (1 << 2) | (1 << 1) | (3 << 62);
            let mut exec = tlb_exec::<C>(Arc::new(MockMemory::new()));
            tlb_op(&mut exec, &[(10, VA), (0, 0), (5, 0x6000), (21, framemask), (2, lo0), (3, 0)], FUNCT_TLBWI);
            let phys = exec.debug_translate(VA).phys;
            tlb_op(&mut exec, &[(10, VA), (2, 0)], FUNCT_TLBP);
            tlb_op(&mut exec, &[], FUNCT_TLBR);
            (exec.core.read_cp0(21), phys, exec.core.read_cp0(2))
        }
        on_big_stack(|| {
            let lo = (0xC0_0300_4000u64 >> 12 << 6) | (3 << 3) | (1 << 2) | (1 << 1);
            // FrameMask 0xC000 is EntryLo 33:32; higher bits of the write are ignored.
            assert_eq!(entry::<R10000ShadowCache>(0xFFFF_C000), (0xC000, 0x0300_4000, (3 << 62) | (lo & !(3 << 32))));
            assert_eq!(entry::<R10000ShadowCache>(0), (0, 0xC0_0300_4000, (3 << 62) | lo));
            assert_eq!(entry::<R4400ShadowCache>(0xFFFF_C000), (0, 0x0300_4000, (lo & 0x3FFF_FFFF) | 0xC0));
            // The R16000 types share the R10000 family's TLB.
            let masked = (3 << 62) | (lo & !(3 << 32));
            assert_eq!(entry::<crate::mips_cache_shadow::R16000ShadowCache>(0xFFFF_C000), (0xC000, 0x0300_4000, masked));
            assert_eq!(entry::<crate::mips_cache_shadow::R16000Scache8ShadowCache>(0xFFFF_C000), (0xC000, 0x0300_4000, masked));
            assert_eq!(entry::<crate::mips_cache_shadow::R16000Scache16ShadowCache>(0xFFFF_C000), (0xC000, 0x0300_4000, masked));
            // So do the R12000 types, and the full R10000 model.
            assert_eq!(entry::<crate::mips_cache_shadow::R12000ShadowCache>(0xFFFF_C000), (0xC000, 0x0300_4000, masked));
            assert_eq!(entry::<crate::mips_cache_shadow::R12000O2ShadowCache>(0xFFFF_C000), (0xC000, 0x0300_4000, masked));
            assert_eq!(entry::<crate::mips_cache_shadow::R12000Scache8ShadowCache>(0xFFFF_C000), (0xC000, 0x0300_4000, masked));
            assert_eq!(entry::<crate::mips_cache_v2::R10000Cache>(0xFFFF_C000), (0xC000, 0x0300_4000, masked));
        });
    }

    /// A bus where nothing answers: every read and write is refused.
    struct RefusingBus;
    impl BusDevice for RefusingBus {}

    /// A store the system refuses completes on the R10000, which sends it as a
    /// write request that gets no response (R10000 UM pp. 104, 316); the R5000
    /// and a load keep the Data Bus Error. SWL takes the masked-store path.
    /// Fix: refused uncached stores.
    #[test]
    fn refused_uncached_store_completes_only_on_the_r10000() {
        fn run<C: CpuModel + From<Arc<dyn BusDevice>>>(op: u32) -> (u32, u64) {
            let bus: Arc<dyn BusDevice> = Arc::new(RefusingBus);
            let mut exec = MipsExecutor::<PassthroughTlb, C>::new(bus, PassthroughTlb::default(), &MipsCpuConfig::indy());
            disable_jitv2(&mut exec);
            exec.cache.set_llbit(true);
            exec.core.write_gpr(4, 0xFFFF_FFFF_A100_0000); // kseg1: uncached
            exec.core.write_gpr(6, 0x1234_5678);
            let st = exec.exec(make_i(op, 4, 6, 4));
            if st == EXEC_COMPLETE {
                // A posted store takes no exception, and the next instruction runs.
                assert_eq!(exec.core.cp0_status & crate::mips_core::STATUS_EXL, 0, "{} op {op:#x}", C::NAME);
                assert_eq!(exec.exec(make_i(OP_ADDIU, 0, 5, 7)), EXEC_COMPLETE);
                assert_eq!(exec.core.read_gpr(5), 7, "{} op {op:#x}", C::NAME);
            }
            (st, exec.core.read_gpr(6))
        }
        use crate::traits::BUS_ERR;
        type R10K = crate::mips_cache_v2::R10000Cache;
        type R5K = crate::mips_cache_shadow::R5000ShadowCache;
        for op in [OP_SW, OP_SWL] {
            assert_eq!((run::<R10K>(op).0, run::<R5K>(op).0), (EXEC_COMPLETE, BUS_ERR), "op {op:#x}");
            // The shadow R10000 and the later family parts post the store too.
            assert_eq!(run::<crate::mips_cache_shadow::R10000ShadowCache>(op).0, EXEC_COMPLETE, "op {op:#x}");
            assert_eq!(run::<crate::mips_cache_shadow::R12000ShadowCache>(op).0, EXEC_COMPLETE, "op {op:#x}");
            assert_eq!(run::<crate::mips_cache_shadow::R16000ShadowCache>(op).0, EXEC_COMPLETE, "op {op:#x}");
        }
        assert_eq!(run::<R5K>(OP_SC).0, BUS_ERR, "the R5000's SC faults like its store");
        assert_eq!(run::<R10K>(OP_SC), (EXEC_COMPLETE, 1), "SC succeeds");
        assert_eq!(run::<R10K>(OP_LW).0, BUS_ERR, "a refused load still faults");
    }

    /// The `j2` commands read code and claim pages through the cacheable bus,
    /// as the JIT does. Here `sysad` refuses everything, so a read through it
    /// would miss the code and the generation counter.
    #[cfg(feature = "jitv2")]
    #[test]
    fn j2_commands_read_code_through_the_cacheable_bus() {
        use std::sync::atomic::Ordering;
        fn cpu_with_cacheable_code() -> crate::mips_exec::MipsCpu<PassthroughTlb, PassthroughCache> {
            let mem = Arc::new(JitCapableMockMemory::new());
            mem.set_double(0x1000, 0); // nops
            unsafe { (*mem.gen_ptr(0x1000)).store(7, Ordering::Relaxed) };
            let refusing: Arc<dyn BusDevice> = Arc::new(RefusingBus);
            let mut exec: MipsExecutor<PassthroughTlb, PassthroughCache> =
                MipsExecutor::new(refusing, PassthroughTlb::default(), &MipsCpuConfig::indy());
            exec.set_cached_bus(mem);
            crate::mips_exec::MipsCpu::new(exec)
        }
        let cpu = cpu_with_cacheable_code();
        let (r, out) = mon(&cpu, "j2 analyze 0x1000");
        assert!(r.is_ok() && out.contains("analyze phys=0x00001000"), "analyze: {r:?} {out}");
        let (r, _) = mon(&cpu, "j2 deny 0x1000");
        assert!(r.is_ok(), "deny: {r:?}");
        let (_, out) = mon(&cpu, "j2 pcp 0xffffffff80001000");
        assert!(out.contains("gen=7 "), "deny claimed the page with the wrong counter: {out}");

        let cpu = cpu_with_cacheable_code();
        let dump = crate::test_temp::TempPath::new("j2-dumppcp");
        let (r, out) = mon(&cpu, &format!("j2 dumppcp 0x1000 {}", dump.display()));
        assert!(r.is_ok() && out.contains("gen 7 "), "dumppcp: {r:?} {out}");
    }

    /// A bus error on an instruction fetch is IBE (ExcCode 6), not DBE, on the
    /// uncached (kseg1) and cache-fill (kseg0) paths of every cache model, and
    /// in a delay slot EPC is the branch with BD set (R4000 UM p. 134; VR5000
    /// UM p. 168; R10000 UM p. 346). A refused load stays DBE, see
    /// `refused_uncached_store_completes_only_on_the_r10000`. Fix: fetch bus
    /// error code.
    #[test]
    fn instruction_fetch_bus_error_is_ibe_on_every_model() {
        use crate::mips_cache_shadow::*;
        use crate::mips_cache_v2::{R10000Cache, R5000Cache};
        use crate::mips_core::CAUSE_BD;
        use crate::mips_exec::EXC_IBE;
        fn check<C: CpuModel + From<Arc<dyn BusDevice>>>() {
            for (pc, in_slot) in [(0xFFFF_FFFF_A000_0100u64, false), (0xFFFF_FFFF_8000_0100, false), (0xFFFF_FFFF_A000_0104, true)] {
                let bus: Arc<dyn BusDevice> = Arc::new(RefusingBus);
                let mut exec = MipsExecutor::<PassthroughTlb, C>::new(bus, PassthroughTlb::default(), &MipsCpuConfig::indy());
                disable_jitv2(&mut exec);
                (exec.core.pc, exec.core.in_delay_slot) = (pc, in_slot);
                assert_eq!(exec.step_int(), exec_exception(EXC_IBE), "{} pc {pc:#x}", C::NAME);
                assert_eq!((exec.core.cp0_epc, exec.core.cp0_cause & CAUSE_BD != 0), (pc - 4 * in_slot as u64, in_slot));
            }
        }
        check::<PassthroughCache>(); check::<R4400Cache>(); check::<R5000Cache>(); check::<R10000Cache>();
        check::<R4400ShadowCache>(); check::<R5000ShadowCache>(); check::<R10000ShadowCache>();
    }

    /// The O2's RAM alias at 0x8000_0000 is matched on the 32 bits the board
    /// decodes, so a PTE software bit above the PFN (PA 0x1_8000_0000) cannot
    /// send a mapped page to the PCI window. Fix: O2 memory alias.
    #[test]
    fn phys_alias_is_matched_after_the_physical_mask() {
        on_big_stack(|| {
            let mut exec = tlb_exec::<crate::mips_cache_shadow::R4400ShadowCache>(Arc::new(MockMemory::new()));
            exec.phys_mask = u32::MAX as u64;
            exec.phys_alias = Some((0x8000_0000, 0x1000_0000, 0));
            let lo0 = (0x18_0000 << 6) | (3 << 3) | (1 << 2) | (1 << 1);
            tlb_op(&mut exec, &[(0, 0), (5, 0), (10, 0x4000_0000), (2, lo0), (3, 0)], FUNCT_TLBWI);
            assert_eq!(exec.debug_translate(0x4000_0000).phys, 0);
        });
    }

    /// The O2's 64-bit PCI memory window (PA 0x2_0000_0000, OpenBSD's devices
    /// from 0x2_8000_0000) shares its low 32 bits with the no-ECC alias. A page
    /// there reaches the PCI window the bus decodes at 0x8000_0000, not RAM;
    /// the alias and its masked match still hold everywhere else. Fix:
    /// OpenBSD's AIC-7880 registers on the O2.
    #[test]
    fn phys_alias_bypass_keeps_the_o2_pci_memory_window_off_memory() {
        on_big_stack(|| {
            let mut exec = tlb_exec::<crate::mips_cache_shadow::R4400ShadowCache>(Arc::new(MockMemory::new()));
            exec.phys_mask = u32::MAX as u64;
            exec.phys_alias = Some((0x8000_0000, 0x4000_0000, 0x4000_0000));
            exec.phys_alias_bypass = Some((0x2_0000_0000, 0x1_0000_0000));
            let page = |pfn: u64| (pfn << 6) | (2 << 3) | (1 << 2) | (1 << 1);
            // VPN2 0x4000_0000: even page PCI at 0x2_8000_1000, odd page the alias.
            tlb_op(&mut exec, &[(0, 0), (5, 0), (10, 0x4000_0000), (2, page(0x28_0001)), (3, page(0x8_0001))], FUNCT_TLBWI);
            assert_eq!(exec.debug_translate(0x4000_0000).phys, 0x8000_1000, "PCI memory window");
            assert_eq!(exec.debug_translate(0x4000_1000).phys, 0x4000_1000, "no-ECC alias");
            // A software bit above the PFN still folds onto memory.
            tlb_op(&mut exec, &[(0, 1), (5, 0), (10, 0x4000_2000), (2, page(0x18_0000)), (3, 0)], FUNCT_TLBWI);
            assert_eq!(exec.debug_translate(0x4000_2000).phys, 0x4000_0000);
        });
    }

    /// Compiled LWR reads `core.lwr_upper_below` rather than decoding Status, so
    /// it must follow the mode through ERET, which changes it without a Status
    /// write. Fix: partial LWR.
    #[test]
    fn lwr_upper_below_follows_the_mode_through_status_writes_and_eret() {
        use crate::mips_core::{STATUS_EXL, STATUS_KX, STATUS_UX};
        fn check<C: CpuModel + From<Arc<dyn BusDevice>>>(keeps_upper: bool) {
            let cfg = MipsCpuConfig::for_model::<C>(Arc::new(crate::memory_map::ip22::memory_map(false)));
            let mut exec = Box::new(MipsExecutor::<PassthroughTlb, C>::new(
                Arc::new(MockMemory::new()), PassthroughTlb::default(), &cfg));
            disable_jitv2(&mut exec);
            exec.set_cp0_status(STATUS_KX);
            assert_eq!(exec.core.lwr_upper_below, if keeps_upper { 3 } else { 0 }, "{} kernel KX", C::NAME);
            exec.set_cp0_status((2 << 3) | STATUS_UX | STATUS_EXL); // EXL forces kernel mode, KX clear
            assert_eq!(exec.core.lwr_upper_below, 0);
            exec.core.cp0_epc = 0x1000;
            assert_eq!(exec.exec(0x4200_0018), EXEC_COMPLETE, "ERET");
            assert_eq!(exec.core.lwr_upper_below, if keeps_upper { 3 } else { 0 }, "{} ERET to user, UX set", C::NAME);
        }
        check::<crate::mips_cache_shadow::R10000ShadowCache>(true);
        check::<crate::mips_cache_shadow::R5000ShadowCache>(false);
    }

    /// A partial LWR keeps rt\[63:32\] only on the R10000 family, and only while the
    /// current privilege level's own addressing bit (KX, SX or UX) is set. Runs the
    /// instruction after each way the mode changes: a Status write at each level,
    /// an exception entry (EXL forces kernel, KX decides) and ERET. Fix: partial LWR.
    #[test]
    fn lwr_keeps_the_upper_word_only_in_64_bit_mode_on_the_r10000() {
        use crate::mips_core::{STATUS_EXL, STATUS_KX, STATUS_SX, STATUS_UX};
        const SUPERVISOR: u32 = 1 << 3;
        const USER: u32 = 2 << 3;
        fn check<C: CpuModel + From<Arc<dyn BusDevice>>>(keeps_upper: bool) {
            let cfg = MipsCpuConfig::for_model::<C>(Arc::new(crate::memory_map::ip22::memory_map(false)));
            let mem = Arc::new(MockMemory::new());
            mem.set_word(0x2000, 0x1122_3344);
            let mut exec = Box::new(MipsExecutor::<PassthroughTlb, C>::new(mem, PassthroughTlb::default(), &cfg));
            disable_jitv2(&mut exec);
            // LWR at offset 0 merges one byte into rt[7:0] and, in 64-bit mode on
            // the R10000, leaves rt[63:32] alone.
            let lwr = |exec: &mut MipsExecutor<PassthroughTlb, C>, what: &str, wide: bool| {
                exec.core.write_gpr(4, 0xAABB_CCDD_FFFF_FF00);
                assert_eq!(exec.exec(make_i(OP_LWR, 0, 4, 0x2000)), EXEC_COMPLETE, "{what}");
                let want = if wide && keeps_upper { 0xAABB_CCDD_FFFF_FF11 } else { 0xFFFF_FFFF_FFFF_FF11 };
                assert_eq!(exec.core.read_gpr(4), want, "{} {what}", C::NAME);
            };
            // Each level against each of the three bits: only its own counts.
            for (ksu, name, own) in [(0, "kernel", STATUS_KX), (SUPERVISOR, "supervisor", STATUS_SX), (USER, "user", STATUS_UX)] {
                for bits in [0, STATUS_KX, STATUS_SX, STATUS_UX, STATUS_KX | STATUS_SX | STATUS_UX] {
                    exec.set_cp0_status(ksu | bits);
                    lwr(&mut exec, &format!("{name} status {bits:#x}"), bits & own != 0);
                }
            }
            // Exception entry from 64-bit user mode: EXL forces kernel, KX clear.
            exec.set_cp0_status(USER | STATUS_UX);
            lwr(&mut exec, "user UX before the exception", true);
            exec.core.pc = 0x40_0000;
            exec.exec(make_r(OP_SPECIAL, 0, 0, 0, 0, FUNCT_SYSCALL));
            assert_ne!(exec.core.cp0_status & STATUS_EXL, 0);
            lwr(&mut exec, "in the handler, KX clear", false);
            // ERET back to 64-bit user mode.
            assert_eq!(exec.exec(0x4200_0018), EXEC_COMPLETE, "ERET");
            lwr(&mut exec, "after ERET to user UX", true);
            // Exception entry with KX set stays 64-bit.
            exec.set_cp0_status(USER | STATUS_UX | STATUS_KX);
            exec.core.pc = 0x40_0000;
            exec.exec(make_r(OP_SPECIAL, 0, 0, 0, 0, FUNCT_SYSCALL));
            lwr(&mut exec, "in the handler, KX set", true);
        }
        check::<crate::mips_cache_shadow::R10000ShadowCache>(true);
        check::<crate::mips_cache_shadow::R5000ShadowCache>(false);
    }

    /// Config SS (bits 18:16) is log2(secondary size / 512 KB) and SB (bit 13) is
    /// set for 128-byte lines (NEC U10278EJ4V0UM p.230): a 2 MB R12000 reads
    /// SS=2, and the O2's 64-byte lines clear SB. Fix: Config reports each part.
    #[test]
    fn config_reports_the_secondary_cache_of_each_part() {
        use crate::mips_cache_shadow::*;
        fn ss_sb<C: CpuModel + From<Arc<dyn BusDevice>>>() -> (u64, u64) {
            let c = tlb_exec::<C>(Arc::new(MockMemory::new())).core.read_cp0(16);
            ((c >> 16) & 7, (c >> 13) & 1)
        }
        on_big_stack(|| {
            assert_eq!(ss_sb::<R10000ShadowCache>(), (1, 1));
            assert_eq!(ss_sb::<R12000ShadowCache>(), (2, 1));
            assert_eq!(ss_sb::<R12000O2ShadowCache>(), (2, 0));
            // 4, 8 and 16 MB with 128-byte lines: SS codes 3, 4 and 5.
            assert_eq!(ss_sb::<R16000ShadowCache>(), (3, 1));
            assert_eq!(ss_sb::<R16000Scache8ShadowCache>(), (4, 1));
            assert_eq!(ss_sb::<R16000Scache16ShadowCache>(), (5, 1));
        });
    }

    /// The whole reset Config word of every R10000-family type: 32 KB primary
    /// caches (IC and DC, bits 31:26), SS and SB from the secondary cache,
    /// big endian (bit 15) and K0 uncached; EC, SC, DN, PM, DSD and SK read
    /// zero. The PRId and Config a board presents for a particular part come
    /// from the board, not from here.
    #[test]
    fn config_is_the_family_word_for_every_r10000_family_type() {
        use crate::mips_cache_shadow::*;
        fn config<C: CpuModel + From<Arc<dyn BusDevice>>>() -> u64 {
            tlb_exec::<C>(Arc::new(MockMemory::new())).core.read_cp0(16)
        }
        on_big_stack(|| {
            let word = |ss: u64, sb: u64| (0b011_011 << 26) | (ss << 16) | (sb << 13) | (1 << 15) | 2;
            for (name, c, ss, sb) in [
                ("R10000", config::<crate::mips_cache_v2::R10000Cache>(), 1, 1),
                ("R10000 shadow", config::<R10000ShadowCache>(), 1, 1),
                ("R10000 O2", config::<R10000O2ShadowCache>(), 1, 0),
                ("R12000", config::<R12000ShadowCache>(), 2, 1),
                ("R12000 4 MB", config::<R12000Module4MShadowCache>(), 3, 1),
                ("R12000 8 MB", config::<R12000Scache8ShadowCache>(), 4, 1),
                ("R12000 O2", config::<R12000O2ShadowCache>(), 2, 0),
                ("R16000", config::<R16000ShadowCache>(), 3, 1),
                ("R16000 8 MB", config::<R16000Scache8ShadowCache>(), 4, 1),
                ("R16000 16 MB", config::<R16000Scache16ShadowCache>(), 5, 1),
            ] {
                assert_eq!(c, word(ss, sb), "{name}: Config {c:#x}");
            }
        });
    }

    /// EntryLo0 and EntryLo1 keep the bits the part implements: on the R10000
    /// family a 28-bit PFN (33:6) and the uncached attribute (63:62), bits
    /// 61:34 reading zero (R10000 UM v2.0 pp. 239-240); on the R4400 and R5000
    /// bits 29:0. FrameMask keeps bits 15:0 on the family and does not exist
    /// elsewhere. Written with every bit set and read back through DMFC0.
    #[test]
    fn entrylo_and_framemask_keep_the_bits_each_part_implements() {
        use crate::mips_cache_shadow::*;
        use crate::mips_cache_v2::{R10000Cache, R5000Cache};
        // (EntryLo0, EntryLo1, FrameMask) after writing all ones.
        fn readback<C: CpuModel + From<Arc<dyn BusDevice>>>() -> (u64, u64, u64) {
            let mut exec = tlb_exec::<C>(Arc::new(MockMemory::new()));
            for rd in [2u32, 3, 21] {
                exec.core.write_gpr(1, u64::MAX);
                assert_eq!(exec.exec((OP_COP0 << 26) | (RS_DMTC0 << 21) | (1 << 16) | (rd << 11)), EXEC_COMPLETE);
            }
            let dmfc0 = |exec: &mut TlbExec<C>, rd: u32| {
                assert_eq!(exec.exec((OP_COP0 << 26) | (1 << 21) | (2 << 16) | (rd << 11)), EXEC_COMPLETE);
                exec.core.read_gpr(2)
            };
            (dmfc0(&mut exec, 2), dmfc0(&mut exec, 3), dmfc0(&mut exec, 21))
        }
        on_big_stack(|| {
            const FAMILY: (u64, u64, u64) = (0xC000_0003_FFFF_FFFF, 0xC000_0003_FFFF_FFFF, 0xFFFF);
            const OTHER: (u64, u64, u64) = (0x3FFF_FFFF, 0x3FFF_FFFF, 0);
            assert_eq!(readback::<R4400Cache>(), OTHER, "R4400");
            assert_eq!(readback::<R4400ShadowCache>(), OTHER, "R4400 shadow");
            assert_eq!(readback::<R5000Cache>(), OTHER, "R5000");
            assert_eq!(readback::<R5000ShadowCache>(), OTHER, "R5000 shadow");
            assert_eq!(readback::<R10000Cache>(), FAMILY, "R10000");
            assert_eq!(readback::<R10000ShadowCache>(), FAMILY, "R10000 shadow");
            assert_eq!(readback::<R12000ShadowCache>(), FAMILY, "R12000");
            assert_eq!(readback::<R12000O2ShadowCache>(), FAMILY, "R12000 O2");
            assert_eq!(readback::<R16000ShadowCache>(), FAMILY, "R16000");
            assert_eq!(readback::<R16000Scache16ShadowCache>(), FAMILY, "R16000 16 MB");
        });
    }

    /// TLBWR applies FrameMask and the page size as TLBWI does, to both halves
    /// of the entry, and TLBR returns what the TLB holds. The patterns are the
    /// PROM diagnostic's on 16 KB pages, where EntryLo bits 7:6 go unused: the
    /// R10000 writes them as zero (R10000 UM v2.0 pp. 299-300), the R4400
    /// keeps bits 29:0 as written. Translation is the same on both, from the
    /// 16 KB frame.
    #[test]
    fn tlbwr_masks_as_tlbwi_and_tlbr_returns_the_masked_entry() {
        use crate::mips_cache_shadow::{R4400ShadowCache, R10000ShadowCache};
        const VA: u64 = 0x4000_0000;
        // Write (lo0, lo1) on 16 KB pages with `framemask` through `funct`,
        // find the entry with TLBP, clear both EntryLo registers and TLBR it:
        // (EntryLo0, EntryLo1, physical address of VA + 0x3000).
        fn entry<C: CpuModel + From<Arc<dyn BusDevice>>>(funct: u32, framemask: u64, lo0: u64, lo1: u64) -> (u64, u64, u64) {
            let mut exec = tlb_exec::<C>(Arc::new(MockMemory::new()));
            tlb_op(&mut exec, &[(10, VA), (0, 0), (5, 0x6000), (21, framemask), (2, lo0), (3, lo1)], funct);
            let phys = exec.debug_translate(VA + 0x3000).phys;
            tlb_op(&mut exec, &[(10, VA)], FUNCT_TLBP);
            tlb_op(&mut exec, &[(2, 0), (3, 0)], FUNCT_TLBR);
            (exec.core.read_cp0(2), exec.core.read_cp0(3), phys)
        }
        on_big_stack(|| {
            for funct in [FUNCT_TLBWI, FUNCT_TLBWR] {
                let (lo0, lo1) = (0xFFFF_FFFF_A5A5_A5A4, 0x5A5A_5A58);
                let r10k = entry::<R10000ShadowCache>(funct, 0, lo0, lo1);
                assert_eq!((r10k.0, r10k.1), (0xC000_0003_A5A5_A524, 0x5A5A_5A18), "R10000 {funct:#x}");
                let r4k = entry::<R4400ShadowCache>(funct, 0, lo0, lo1);
                assert_eq!((r4k.0, r4k.1), (0x25A5_A5A4, 0x1A5A_5A58), "R4400 {funct:#x}");

                // PFN bits for 0x0300_7000 on a 16 KB page: both parts
                // translate from the frame, and only the R10000 drops 7:6.
                let lo = ((0x0300_7000u64 >> 12) << 6) | (3 << 3) | (1 << 2) | (1 << 1);
                assert_eq!(entry::<R10000ShadowCache>(funct, 0, lo, 0), (lo & !0xC0, 0, 0x0300_7000), "R10000 {funct:#x}");
                assert_eq!(entry::<R4400ShadowCache>(funct, 0, lo, 0), (lo, 0, 0x0300_7000), "R4400 {funct:#x}");

                // FrameMask bit 0 clears EntryLo bit 18, physical bit 24, on
                // the family only; higher bits of the write are ignored.
                let lo = ((0x0300_4000u64 >> 12) << 6) | (3 << 3) | (1 << 2) | (1 << 1);
                assert_eq!(entry::<R10000ShadowCache>(funct, 0xFFFF_0001, lo, 0), (lo & !(1 << 18), 0, 0x0200_7000), "R10000 {funct:#x}");
                assert_eq!(entry::<R4400ShadowCache>(funct, 0xFFFF_0001, lo, 0), (lo, 0, 0x0300_7000), "R4400 {funct:#x}");
            }
        });
    }

    /// A partial LWR keeps bits 63:32 of the destination on every R10000-family
    /// part while the current mode's own addressing bit is set, whatever the
    /// other two hold; a complete word (offset 3) sign-extends everywhere, and
    /// the R4400 and R5000 always sign-extend.
    #[test]
    fn partial_lwr_keeps_the_upper_word_on_the_r10000_family() {
        use crate::mips_core::{STATUS_KX, STATUS_SX, STATUS_UX};
        const USER: u32 = 2 << 3;
        const SUPER: u32 = 1 << 3;
        fn check<C: CpuModel + From<Arc<dyn BusDevice>>>(model_keeps_upper: bool) {
            let mem = Arc::new(MockMemory::new());
            mem.set_word(0x2000, 0x89ab_cdef);
            let cfg = MipsCpuConfig::for_model::<C>(Arc::new(crate::memory_map::ip22::memory_map(false)));
            let mut exec = Box::new(MipsExecutor::<PassthroughTlb, C>::new(mem, PassthroughTlb::default(), &cfg));
            disable_jitv2(&mut exec);
            exec.core.write_gpr(1, 0x2000);
            let old = 0x8123_4567_a1b2_c3d4u64;
            // (Status, 64-bit operations on for the mode, name).
            for (status, ops64, mode) in [
                (STATUS_KX, true, "kernel KX=1"),
                (0, false, "kernel KX=0"),
                (USER | STATUS_UX, true, "user UX=1"),
                (USER | STATUS_KX | STATUS_SX, false, "user UX=0"),
                (SUPER | STATUS_SX, true, "supervisor SX=1"),
                (SUPER | STATUS_KX | STATUS_UX, false, "supervisor SX=0"),
            ] {
                exec.set_cp0_status(status);
                for (offset, word) in [0xa1b2_c389u32, 0xa1b2_89ab, 0xa189_abcd, 0x89ab_cdef].into_iter().enumerate() {
                    exec.core.write_gpr(2, old);
                    assert_eq!(exec.exec(make_i(OP_LWR, 1, 2, offset as u16)), EXEC_COMPLETE);
                    let expected = if model_keeps_upper && ops64 && offset != 3 {
                        (old & 0xffff_ffff_0000_0000) | word as u64
                    } else {
                        word as i32 as i64 as u64
                    };
                    assert_eq!(exec.core.read_gpr(2), expected, "{} LWR offset {offset}, {mode}", C::NAME);
                }
            }
        }
        on_big_stack(|| {
            check::<crate::mips_cache_shadow::R4400ShadowCache>(false);
            check::<crate::mips_cache_shadow::R5000ShadowCache>(false);
            check::<crate::mips_cache_shadow::R10000ShadowCache>(true);
            check::<crate::mips_cache_v2::R10000Cache>(true);
            check::<crate::mips_cache_shadow::R12000ShadowCache>(true);
            check::<crate::mips_cache_shadow::R16000ShadowCache>(true);
        });
    }

    /// The dispatch gate counts hot-lane arrivals per CPU and folds them into
    /// the page's shared counter in batches, so the CPU thread's hot path
    /// keeps no shared write at all (see `jitv2_note_arrival`). The batch
    /// must still count every arrival: the promotion threshold is on
    /// arrivals, not on calls, so a page that is executed hard while its
    /// request waits must still be promoted to the hot lane.
    #[cfg(feature = "jitv2")]
    #[test]
    fn hot_lane_arrivals_are_counted_per_cpu_and_folded_in_batches() {
        use crate::jitv2::jitv2::{PhysicalCodePage, HOT_ARRIVAL_BATCH, HOT_PROMOTE_ARRIVALS};

        let (mut exec, _mem) = create_executor();
        let page = PhysicalCodePage::new(1, std::ptr::null());
        assert!(page.try_schedule_page(), "the page's request is queued");

        // Nothing is promoted before the threshold: the per-CPU count is
        // folded in every batch of arrivals, so the shared counter only
        // moves in batches, and the promotion lands on the first arrival
        // after a fold reaches the threshold.
        let folds = HOT_PROMOTE_ARRIVALS.div_ceil(HOT_ARRIVAL_BATCH);
        for _ in 0..(folds * HOT_ARRIVAL_BATCH - 1) {
            assert!(!exec.jitv2_note_arrival(&page), "not hot yet");
        }
        assert!(exec.jitv2_note_arrival(&page), "promoted once the batch crosses the threshold");
        assert!(!exec.jitv2_note_arrival(&page), "and only once per wait");
    }

    /// The arrivals counted for a page the CPU leaves belong to that page:
    /// the count is folded into its shared counter when the CPU moves on, so
    /// a page the CPU visits in short bursts still reaches the promotion
    /// threshold. Counting at another page folds the first one too, and the
    /// executor forgets the page once folded (it may be recycled after the
    /// CPU leaves it).
    #[cfg(feature = "jitv2")]
    #[test]
    fn hot_lane_arrivals_are_folded_into_the_page_the_cpu_leaves() {
        use crate::jitv2::jitv2::{PhysicalCodePage, HOT_ARRIVAL_BATCH, HOT_PROMOTE_ARRIVALS};

        let (mut exec, _mem) = create_executor();
        let page = PhysicalCodePage::new(1, std::ptr::null());
        let other = PhysicalCodePage::new(2, std::ptr::null());
        assert!(page.try_schedule_page(), "the page's request is queued");
        assert!(other.try_schedule_page(), "the other page's request is queued");

        // Fewer arrivals than a batch: lost unless folded when the CPU leaves.
        let held = HOT_ARRIVAL_BATCH - 1;
        for _ in 0..held {
            assert!(!exec.jitv2_note_arrival(&page), "not hot yet");
        }
        // The CPU leaves the page (what `jitv2_track_pcp` does on a page
        // change): the held count lands on the page it was made at.
        exec.jitv2_fold_arrivals();
        // Exactly `held` arrivals reached the shared counter: one short of
        // the threshold stays cold, the rest crosses it.
        page.note_waiting_arrivals(HOT_PROMOTE_ARRIVALS - held - 1);
        assert!(!page.take_hot_promotion(), "the fold added exactly the held arrivals");
        page.note_waiting_arrivals(1);
        assert!(page.take_hot_promotion(), "the page reached the threshold across the fold");

        // A second fold has nothing left to add: the page was forgotten.
        exec.jitv2_fold_arrivals();

        // Counting at another page folds the count held for the first one.
        for _ in 0..held {
            exec.jitv2_note_arrival(&other);
        }
        exec.jitv2_note_arrival(&page);
        other.note_waiting_arrivals(HOT_PROMOTE_ARRIVALS - held);
        assert!(other.take_hot_promotion(), "switching pages folded the other page's count");
    }

    /// A page whose request has already been served must not collect the
    /// arrivals counted for it: the shared counter is reset with the
    /// request, so folding them in afterwards would count them against the
    /// *next* wait.
    #[cfg(feature = "jitv2")]
    #[test]
    fn hot_lane_arrivals_are_dropped_when_the_page_is_no_longer_scheduled() {
        use crate::jitv2::jitv2::PhysicalCodePage;

        let (mut exec, _mem) = create_executor();
        let page = PhysicalCodePage::new(1, std::ptr::null());
        // The page has no request in flight.
        assert!(!exec.jitv2_note_arrival(&page), "an unscheduled page is never promoted");
    }
}
