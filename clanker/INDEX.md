# clanker/ index

Every note in `clanker/`, by category. Paths are relative to `clanker/`.

**Kind** says how to read a note:

| Kind | Meaning |
|---|---|
| rule | A current invariant or gotcha, usually learned from a fixed bug. Follow it. |
| design | How a subsystem is built and why. Check it against the code before relying on details. |
| howto | A procedure, checklist or baseline to work from. |
| measure | Measurements behind a decision. The numbers are dated; re-measure before reusing them. |
| open | An unresolved question, known limitation or parked idea. |
| history | Superseded or retired. Kept for the reasoning; do not follow it as current. |
| plan | A plan or task brief (in `plans/`); its own status line says what landed. |

When you add, move or retire a note, update this file in the same change.

**Environment variables:** [env.md](env.md) lists every one iris reads (generated from
`iris-env/src/vars.rs`; `iris --env all` prints them with their values). There are no
old aliases: a name not in that table is not read.


## cpu/

CPU architecture: CP0, TLB and its fast paths, caches, FPU, LL/SC, CPU models. Behaviour both engines share.

| Note | Kind | Title |
|---|---|---|
| [ppmem-remaps-on-multiprocessors.md](cpu/ppmem-remaps-on-multiprocessors.md) | rule | On a multiprocessor a ppmem remap parks the other CPUs and never touches a page a view holds; `docs/ppmem-design.md` §5.1 ("no locking") holds for one CPU only |
| [cached-flash-is-a-cache-with-two-cpus.md](cpu/cached-flash-is-a-cache-with-two-cpus.md) | rule | With two CPUs, cached flash reads must hold their lines: a fetch through to a chip in status mode executes `0x80808080` |
| [cache-lines-live-in-the-cpus-view.md](cpu/cache-lines-live-in-the-cpus-view.md) | design | A valid R10000-family cache line, or R5000 primary data line, makes its page private in that CPU's own copy of ppmem's window; the uncached path and other masters keep memory. How CACHE operands translate, the limits, and how to see what is held |
| [cache-attributes-and-fetch-alignment.md](cpu/cache-attributes-and-fetch-alignment.md) | rule | Cache attributes and fetch alignment: three hardcodings, all wrong |
| [a-debugger-count-read-is-not-the-guests.md](cpu/a-debugger-count-read-is-not-the-guests.md) | rule | Only the guest's MFC0 may set `count_last_guest_read`; a monitor `cop0` dump or a snapshot restore that moved it made a stalled Compare write look like an ack and IP7 wait a Count wrap (issue 302) |
| [cache-tag-index-and-check-bits.md](cpu/cache-tag-index-and-check-bits.md) | rule | Cache tags: index ops index by address; check bits are generated, not stored |
| [config-line-size-bits-are-read-only.md](cpu/config-line-size-bits-are-read-only.md) | rule | Config IB/DB (line sizes) ignore MTC0; the Indy PROM clears them and NetBSD on an R5000 then panicked "r5k picache line size 16" |
| [cop0-requires-kernel-or-cu0.md](cpu/cop0-requires-kernel-or-cu0.md) | rule | CP0 instructions must be gated on Kernel-or-CU0 |
| [cp0-index-masks-never-wraps.md](cpu/cp0-index-masks-never-wraps.md) | rule | CP0 `Index` selects a TLB slot by masking, never modulo |
| [cp0-status-writes-must-resync-privilege-state.md](cpu/cp0-status-writes-must-resync-privilege-state.md) | rule | Every `cp0_status` write must call `resync_privilege_state()` |
| [cpu-count-is-wallclock-derived.md](cpu/cpu-count-is-wallclock-derived.md) | rule | CP0 Count is wallclock-derived, so Count tests flake |
| [cpu-model-is-runtime-not-compile-time.md](cpu/cpu-model-is-runtime-not-compile-time.md) | design | The emulated CPU is a runtime flag now, not a cargo feature |
| [decode-cache-index-must-survive-page-colouring.md](cpu/decode-cache-index-must-survive-page-colouring.md) | rule | Decode cache indexed by `pfn % 64` thrashed on the O2's coloured text pages; hash the page number. Also: O2 shadow model ran with an empty RAM bitmap in interpreter builds |
| [entryhi-region-falls-out-of-sign-extension.md](cpu/entryhi-region-falls-out-of-sign-extension.md) | rule | EntryHi.Region on a 32-bit TLB miss comes free from sign extension |
| [cvt-to-int-inexact-is-judged-against-the-source.md](cpu/cvt-to-int-inexact-is-judged-against-the-source.md) | rule | A float-to-integer conversion's Inexact is judged against the source, in both engines |
| [fpu-conversions-hand-the-hard-cases-to-software.md](cpu/fpu-conversions-hand-the-hard-cases-to-software.md) | rule | Conversions take Unimplemented Operation for denormal/quiet-NaN sources, unrepresentable results and longs past the part's range; Invalid default is 2^31-1 whatever the sign; CVT.S.D overflow raises I too |
| [fpu-exception-model-vs-r4400.md](cpu/fpu-exception-model-vs-r4400.md) | open | What IRIS's FPU does that an R4400's does not |
| [fused-load-store-passes-retry-through.md](cpu/fused-load-store-passes-retry-through.md) | rule | A fused ADDU/ADDIU+load/store must pass EXEC_RETRY through; raising it gave IP22+IMPACT a spurious ExcCode 0 PROM panic under `lightning` (#270) |
| [instr_stats_insmap_generalization.md](cpu/instr_stats_insmap_generalization.md) | design | instr_stats generalized into a decode+exec instruction map (insmap) |
| [intrfast-self-overwrite-investigation.md](cpu/intrfast-self-overwrite-investigation.md) | open | intrfast (0x08016xxx) gets overwritten with data mid-boot — investigation in progress |
| [movci-is-cp1-by-behaviour-not-encoding.md](cpu/movci-is-cp1-by-behaviour-not-encoding.md) | rule | MOVF/MOVT are CP1 accesses with an integer encoding |
| [arm-hosts-need-ordered-guest-accesses.md](cpu/arm-hosts-need-ordered-guest-accesses.md) | rule | On an ARM host guest loads and stores must be ordered accesses (`ldar`, `stlr`); `tools/irix/order.c` proves it inside IRIX |
| [mp-llsc-is-a-host-compare-exchange.md](cpu/mp-llsc-is-a-host-compare-exchange.md) | design | MP LL/SC: SC is a host compare-exchange on the data, not a line-ownership tracker |
| [nanotlb-asid-mutation-flush.md](cpu/nanotlb-asid-mutation-flush.md) | rule | nanotlb must be flushed on ASID mutation, not just on privilege transition |
| [translation-status-flush-filter.md](cpu/translation-status-flush-filter.md) | rule | skip the nutlb/nanotlb flush on a CP0 Status write that changes no translation-relevant bit (and on a no-op write) |
| [nutlb-erl-guard-defeats-permission-test.md](cpu/nutlb-erl-guard-defeats-permission-test.md) | history | nutlb: the ERL guard bit defeats the permission test entirely |
| [narrow-nutlb-flush-sites.md](cpu/narrow-nutlb-flush-sites.md) | rule | skip the TLB barrier on MTC0/TLBR writes that keep the ASID and on nested exceptions that change no translation Status bit |
| [r5000-taglo-is-the-r4400-pstate.md](cpu/r5000-taglo-is-the-r4400-pstate.md) | rule | R5000 L1 TagLo uses the R4400 PState encoding |
| [r5k-l1i-cache-bugs.md](cpu/r5k-l1i-cache-bugs.md) | open | R5000 secondary cache: no working configuration currently exists |
| [sc-succeeds-on-llbit-alone.md](cpu/sc-succeeds-on-llbit-alone.md) | rule | `SC` succeeds on the LLbit alone — `LLAddr` is not a gate |
| [tcache-discards-dirty-data-semantics.md](cpu/tcache-discards-dirty-data-semantics.md) | rule | tcache makes L1-D write-through, so Hit_Invalidate cannot discard |
| [tcache-l2-instr-coherency.md](cpu/tcache-l2-instr-coherency.md) | rule | tcache: L2 decoded-instruction coherency, and how it was broken |
| [tlb-c-field-uses-the-models-table.md](cpu/tlb-c-field-uses-the-models-table.md) | rule | The TLB decodes EntryLo C with the CPU model's table; C=4 read as uncached sent every Octane user access to the bus |
| [tlbcheck-vmap-dangling-slot-bug.md](cpu/tlbcheck-vmap-dangling-slot-bug.md) | rule | tlbcheck: vmap fast-path can strand a still-valid TLB entry as a phantom Miss |
| [tlbcheck-vmap-scan-performance.md](cpu/tlbcheck-vmap-scan-performance.md) | measure | tlbcheck: naive vmap re-derivation cost ~800us/call, dominated boot time |
| [wait-is-not-a-nop.md](cpu/wait-is-not-a-nop.md) | rule | `WAIT` is not a NOP — and `InstrKind::Nop` never meant "nop"; with IE clear it completes once an IM-passed interrupt is requested (OpenBSD R5000 idle) |
| [xtlb-vector-follows-mode-not-address.md](cpu/xtlb-vector-follows-mode-not-address.md) | rule | The XTLB refill vector follows the MODE, not the address shape |

## jitv2/

The MIPS JIT (`iris-cpu/src/jitv2/`): design, Cranelift codegen, delay slots, invalidation, lockstep, measurements. Read `jit-v2-design.md` first. `jitv2/bc1/` holds the guest benchmark behind `bc1-is-an-ordinary-branch.md`.

| Note | Kind | Title |
|---|---|---|
| [alias-pages-must-share-generation-counters.md](jitv2/alias-pages-must-share-generation-counters.md) | rule | An aliased physical page must share its generation counter |
| [pages-are-keyed-by-bank-and-offset.md](jitv2/pages-are-keyed-by-bank-and-offset.md) | design | A code page is keyed by bank:offset (`CodeKey`), found through `code_page` on the bus; frame tables per address space; remaps flush nothing; one pool per machine |
| [always-taken-branches-have-no-not-taken-edge.md](jitv2/always-taken-branches-have-no-not-taken-edge.md) | rule | `b`/`bal` (BEQ rs==rt, BLEZ/BGEZ zero and Likely forms) get no not-taken edge; walker and codegen share `branch_always_taken`; 9% fewer walked words |
| [bc1-is-an-ordinary-branch.md](jitv2/bc1-is-an-ordinary-branch.md) | measure | BC1 is an ordinary PC-relative branch, and compiling it is worth ~4x |
| [block-fragmentation-blocks-cse.md](jitv2/block-fragmentation-blocks-cse.md) | measure | Block fragmentation, not callouts, is what starves `opt_level=speed` |
| [callout-arg0-is-core-ptr.md](jitv2/callout-arg0-is-core-ptr.md) | rule | JIT→Rust callouts: arg 0 is always the `MipsCore` pointer |
| [code-size-does-not-predict-speed.md](jitv2/code-size-does-not-predict-speed.md) | measure | Emitted-code size did not predict speed — four changes, one marginal win |
| [codegen-gotchas.md](jitv2/codegen-gotchas.md) | rule | JIT v2 codegen gotchas |
| [compile-pool-size-on-small-hosts.md](jitv2/compile-pool-size-on-small-hosts.md) | rule | The compile pool is sized for the host as well as the guest: one worker per guest CPU, capped by the host's usable CPUs; the guest's own CPUs are not counted against it |
| [compile-workers-park-the-cpu-never-halt-it.md](jitv2/compile-workers-park-the-cpu-never-halt-it.md) | rule | A compile worker parks the CPU for a flush through the CPU's world, never halts it; every CPU has one world (`World::solo` when alone) |
| [compile-pool-starts-after-the-windows.md](jitv2/compile-pool-starts-after-the-windows.md) | rule | Start the compile pool after the ppmem windows: workers read the cache geometry once, and an early one compiles every load and store as a call out |
| [compile-workers-park-instead-of-polling.md](jitv2/compile-workers-park-instead-of-polling.md) | rule | The compile pool parks; the producer wakes it: an idle worker cost 1.4% of a core polling every 200µs |
| [compile-time-profile.md](jitv2/compile-time-profile.md) | measure | An IRIX boot is bound by how much jitv2 compiles: workers saturated, where a compile's time goes (regalloc 37%, egraph 20%), and why a faster allocator or `opt_level=none` only buys more recompiles |
| [compile-churn-avoidance-snapshot.md](jitv2/compile-churn-avoidance-snapshot.md) | design | Compile churn avoidance: skip a recompile whose inputs did not change |
| [irix-swaps-the-tlb-refill-handler-per-process.md](jitv2/irix-swaps-the-tlb-refill-handler-per-process.md) | rule | IRIX swaps the TLB refill handler in place, so a page keeps its last functions; how to compare settings under host load |
| [cop0-does-not-have-to-end-a-region.md](jitv2/cop0-does-not-have-to-end-a-region.md) | design | CP0 does not have to end a region |
| [corpus-capture-from-the-pcp-cache.md](jitv2/corpus-capture-from-the-pcp-cache.md) | howto | Corpus capture: `j2 corpus`, and the two bitmaps that look interchangeable |
| [deferred-delay-slots-unified.md](jitv2/deferred-delay-slots-unified.md) | design | A branch whose delay slot can't be inlined: one path, not two |
| [deliver-exception-clears-in-delay-slot.md](jitv2/deliver-exception-clears-in-delay-slot.md) | rule | `deliver_exception_at` clears `in_delay_slot` itself |
| [dev-trace-stub-must-not-split-entry-block.md](jitv2/dev-trace-stub-must-not-split-entry-block.md) | rule | `developer` trace stubs must not be filled before the dispatch switch is emitted |
| [dirty-cache-page-probe.md](jitv2/dirty-cache-page-probe.md) | history | jitv2: the dirty-cache blind spot, and the probe that closes it |
| [dispatch-gate-shared-writes.md](jitv2/dispatch-gate-shared-writes.md) | rule | The dispatch gate must not write shared per-page state on every arrival: five atomic RMWs per arrival ping-ponged with the compile worker; test-then-set, count per CPU, reuse the gate's translation |
| [emit_absolute_pc_exit-in_delay_slot-followup.md](jitv2/emit_absolute_pc_exit-in_delay_slot-followup.md) | open | Follow-up: `emit_absolute_pc_exit` should own its own `in_delay_slot=false` clear |
| [entry-word-bail-must-not-touch-pc-or-bd.md](jitv2/entry-word-bail-must-not-touch-pc-or-bd.md) | rule | An entry-word bail must not touch `pc` or `in_delay_slot` |
| [entry-word-internal-and-external-copies.md](jitv2/entry-word-internal-and-external-copies.md) | rule | An entry word is emitted twice (`EntryCopy`): in-region edges get compile-time pc/BD and no foreign-slot check; the dispatch copy keeps both |
| [flush-preserved-entry-point-inflation.md](jitv2/flush-preserved-entry-point-inflation.md) | rule | Flush-preserved pages inherited the previous program's entry points |
| [fpu-flags-are-computed-not-read.md](jitv2/fpu-flags-are-computed-not-read.md) | rule | FPU exception flags are computed from bit patterns, never read from the host |
| [fr1-pin-must-be-re-derived.md](jitv2/fr1-pin-must-be-re-derived.md) | rule | A page's pinned FR mode must be re-derived, not pinned for life |
| [gpr0-was-loaded-from-memory.md](jitv2/gpr0-was-loaded-from-memory.md) | rule | `$zero` was being loaded from memory, 79 times in one region |
| [inlined-slot-pc-bd-bracket.md](jitv2/inlined-slot-pc-bd-bracket.md) | rule | The inlined delay slot's `core.pc` / `in_delay_slot` bracket |
| [cache-index-ops-stay-in-a-region.md](jitv2/cache-index-ops-stay-in-a-region.md) | rule | Index CACHE operations on the primaries stay in a region and are skipped where they do nothing; the I one must still end it when the page changed |
| [tlb-writes-stay-in-a-region.md](jitv2/tlb-writes-stay-in-a-region.md) | rule | TLBP/TLBWR/TLBWI stay in a region as fallback heads; behind a write the region goes on only in kseg0/kseg1; `probe` asks the vmap first |
| [instructions-jitv2-still-interprets.md](jitv2/instructions-jitv2-still-interprets.md) | history | What jitv2 still interprets, and which of it is worth compiling |
| [gpr-cache.md](jitv2/gpr-cache.md) | rule | Guest registers are cached in host registers only inside loops, and written through: the rule for callouts, the load/store join, suite and IRIX measurements, what was dropped, and compile time as the bigger lever |
| [cause-reads-the-lines-not-the-latch.md](jitv2/cause-reads-the-lines-not-the-latch.md) | rule | A Cause read takes IP2..IP7 from `hot.interrupts`: compiled code never merges a line that dropped, and IRIX on the O2 hung in its CRIME dispatcher rereading it |
| [software-interrupts-must-show-in-the-pending-word.md](jitv2/software-interrupts-must-show-in-the-pending-word.md) | rule | Cause IP0/IP1 must be mirrored into `hot.interrupts`: compiled code polls only that word, so a pending software interrupt waited for the next hardware interrupt; Tezro quake froze up to 1.3 s on IRIX's deferred wake-up |
| [interrupt-check-frequency-gates-gpr-forwarding.md](jitv2/interrupt-check-frequency-gates-gpr-forwarding.md) | measure | The pending-interrupt check, not block structure, is what blocks GPR forwarding |
| [j2_per_instruction_category_toggle.md](jitv2/j2_per_instruction_category_toggle.md) | design | j2 per-instruction/category enable toggle |
| [jit-page-probe-must-be-retired-on-drop.md](jitv2/jit-page-probe-must-be-retired-on-drop.md) | history | The jitv2 dirty-page probe must be retired when its cache dies |
| [jit-v2-design.md](jitv2/jit-v2-design.md) | design | IRIS JIT v2 design: implemented; the current state (compile pool included) at the top, the original plan and as-built notes below |
| [arena-ring-and-page-recycling-rules.md](jitv2/arena-ring-and-page-recycling-rules.md) | rule | The orders the arena ring and page-slot recycling depend on: refuse, sweep, kick, recycle; tenancy before CPU slot words, all SeqCst; publish the slot under the pool lock |
| [jitv2_lockstep_region_ending_double_page_jump.md](jitv2/jitv2_lockstep_region_ending_double_page_jump.md) | rule | jitv2_lockstep: region-ending words landed 1-2 pages off (double-page-jump) |
| [jitv2_lui_fusion_foreign_delay_slot_hazard.md](jitv2/jitv2_lui_fusion_foreign_delay_slot_hazard.md) | rule | jitv2 LUI+ORI/ADDIU fusion: missing foreign-delay-slot guard (fixed, then gated off by default) |
| [lockstep-must-disable-inline-memory.md](jitv2/lockstep-must-disable-inline-memory.md) | rule | jitv2_lockstep must disable the inline load/store path |
| [mem-helper-batch-must-not-use-a-vec.md](jitv2/mem-helper-batch-must-not-use-a-vec.md) | rule | The memory-helper batch must not be collected in a `Vec` |
| [nested-delay-slot-across-page-boundary.md](jitv2/nested-delay-slot-across-page-boundary.md) | rule | Nested delay slot across a page boundary (jitv2 codegen) |
| [read-status-in-registers.md](jitv2/read-status-in-registers.md) | rule | JIT memory hooks return status in registers, never memory |
| [retry-bail-in-delay-slot-must-arm-the-branch.md](jitv2/retry-bail-in-delay-slot-must-arm-the-branch.md) | rule | A retry bail out of an inlined delay slot must arm the branch |
| [smc-writes-to-executing-page.md](jitv2/smc-writes-to-executing-page.md) | design | Self-modifying writes onto the page being executed (`jitv2_smc_check`) |
| [hot-lane-under-a-full-queue.md](jitv2/hot-lane-under-a-full-queue.md) | rule | The hot lane must work while the compile FIFO is full: keep the count across a dropped push, a short lane, a refused promotion re-arms its page |
| [sync-compile-gates-on-hot.md](jitv2/sync-compile-gates-on-hot.md) | rule | Sync compile gates a page with code on the pool's hot count, and never sets `page_scheduled` |
| [unsupported-instructions.md](jitv2/unsupported-instructions.md) | design | JIT v2 instruction coverage and interpreter boundaries |
| [what-actually-blocks-gpr-forwarding.md](jitv2/what-actually-blocks-gpr-forwarding.md) | measure | What actually blocks GPR store-to-load forwarding (and what doesn't) |

## devices/

Non-graphics devices: MC/MEMCFG and RAM banks, HPC3, VDMA, EEPROMs and NVRAM, PS/2, audio host backends, the O2 (IP32).

| Note | Kind | Title |
|---|---|---|
| [hal2-loopback-must-be-bounded.md](devices/hal2-loopback-must-be-bounded.md) | rule | AES TX may run with RX stopped; cap the internal loopback queue and discard oldest words on overflow |
| [pic-flush-packets-go-to-memory-with-any-vector.md](devices/pic-flush-packets-go-to-memory-with-any-vector.md) | rule | IRIX flushes PIO reads by forcing a PIC input aimed at a memory word (vector 0xed) and spinning for 0x1ed; a level check meant for the PI dropped it and hung Tezro audio programs. `envy` + CPU PC sampling found it |
| [refreshing-the-generated-register-files.md](devices/refreshing-the-generated-register-files.md) | rule | The Hub and Bedrock register files are byte-for-byte copies of the chips repository's generated files; how to refresh them and what the contract test then catches |
| [ip35-board-eeprom-cpu-config.md](devices/ip35-board-eeprom-cpu-config.md) | rule | The IP35 PROM checks its flash CPU record against the node board EEPROM's format-3 extended data (`CpuContext`); the field layout and how it was read out of the PROM |
| [a-dropped-machine-must-free-its-cpus.md](devices/a-dropped-machine-must-free-its-cpus.md) | rule | Never `forget` a CPU `Arc` after handing out a weak one: CPU 0's batch hook holds the board, so the Fuel, Tezro and Origin 3200 kept every disk and the flash open after drop (failed on Windows) |
| [ip35-boot-window-memory-is-the-zero-holders.md](devices/ip35-boot-window-memory-is-the-zero-holders.md) | rule | Two-node IP35: memory behind the boot window at node field zero is the zero holder's for every node; keeping it on the reader gave node 1 its own RAM for 4 MiB of node 0 and corrupted IRIX (found by bisecting FC, JIT, graphics, second CPU, then diffing a piped disk region) |
| [hub-second-processor-slice-runs-zeros.md](devices/hub-second-processor-slice-runs-zeros.md) | resolved | IP27: two slices on a Hub node shared their PROM cache-line stack and lost the PROM's pair liveness poll and flag-word handshake under host load (fixed: per-processor cached views, a PI hold bounded by the partner's retired cycles) |
| [ip35-rendezvous-hold-must-stop-the-cpu-at-once.md](devices/ip35-rendezvous-hold-must-stop-the-cpu-at-once.md) | rule | A held CPU must retire nothing more; running out its batch let a Tezro PROM's PI1 pass a barrier alone and start the copied PROM early (measured on a fork's rendezvous) |
| [draw-marks-tell-the-display-what-shows.md](devices/draw-marks-tell-the-display-what-shows.md) | rule | IMPACT and VPro compose only when drawing landed in a buffer the screen shows: a draw marks its store, planes and box after its stores (`display::Marks`); a path that cannot must say "anything"; `display verify on` checks the verdicts; measurements |
| [which-interrupt-is-the-irix-clock-tick.md](devices/which-interrupt-is-the-irix-clock-tick.md) | rule | IRIX's clock tick per machine: the 8254 timers 0+1 on Indy/Indigo2 (100 Hz + 1 kHz fast clock), CP0 Compare everywhere else (100 Hz; Octane mixes in fast clock and timeouts); how the programmed Compare rate is recovered when Count is zeroed each tick |
| [pci-layer-design.md](devices/pci-layer-design.md) | design | The PCI layer: headers change only through the bus, byte orders are per-window values, `pci/` imports no card or SCSI; the stale-run and delivery-order hazards, the SeqCst handshake, and what the first attempt got wrong |
| [onyx2-mediaio-rad1-is-not-the-octanes.md](devices/onyx2-mediaio-rad1-is-not-the-octanes.md) | rule | The Onyx2's MediaIO RAD1 (`Rad1::mediaio()`): revision 0x70 (7.0; 0xc0 panicked the kernel), 0x88/0x8c are not a mute (every other second was silent), its counter runs from reset |
| [hal2-cs4216-volume-and-clocking.md](devices/hal2-cs4216-volume-and-clocking.md) | rule | HAL2 and CS4216: speaker volume is the PBUS PIO ch2 MDAC (`0x1fbd8800`/`0x1fbd8804`), and clocking is SM3-Slave from HAL2 |
| [sn-node-traps.md](devices/sn-node-traps.md) | rule | Node machines (`hub`, `bedrock`): the uncached attribute selects a decode and is never an address bit; a park slot is not a CPU number (`ip27` CPUs are 0 and 2, and `stop_others` indexed by number waits for itself); a register read after firmware ran is not a reset value; plus a six-point checklist for node code |
| [sn0-node-zero-and-bridge-hosts.md](devices/sn0-node-zero-and-bridge-hosts.md) | rule | SN0 machines: a renumbered node sends node zero's cached window beyond its alias to the Hub that holds zero (and loses the ppmem fast path); a Bridge behind a Crossbow reaches the host at the widget the guest programs, gated by that port's link |
| [dec-ppb-decodes-32-bit-io.md](devices/dec-ppb-decodes-32-bit-io.md) | rule | The DEC 21154 in front of a `bridge = true` card decodes 32-bit I/O (0x30/0x32); IRIX puts the ISP2200's I/O BAR at 0x200000; a bridge's upper halves and bridge control must refresh the bus in front; ISA enable |
| [octane-personal-video-evo.md](devices/octane-personal-video-evo.md) | open | Octane Personal Video (`dev/evo.rs`, `dev/evo_vgi1.rs`): how `giobr`/`evo` detect and start the board, how capture works, the timings IRIX programs, how to test it in the guest, and what is left (muxes) |
| [o2-mace-video-av1.md](devices/o2-mace-video-av1.md) | open | O2 video capture (`dev/mace_video.rs`, `dev/mace_vchan.rs`): how `mvp` detects the Analog A/V board, the shadowed descriptor queue, field interrupts and MSC, the timings IRIX programs, how to test it in the guest, and what is left |
| [rad-digital-card.md](devices/rad-digital-card.md) | rule | The RAD digital card: revision 0xd0, status bits, and its word order on MACE |
| [rad-status-ring-waits-for-a-late-driver.md](devices/rad-status-ring-waits-for-a-late-driver.md) | rule | "RAD thread held off": the card must not fill the status ring of a late driver |
| [pci-layer-open.md](devices/pci-layer-open.md) | open | PCI layer open items: restore vs reset and the AIC-7880 chip reset, the O2's RST#, Bridge reset pins and master time-out approximations, the 2 GB window's reserved range, no external ATE SSRAM, MACE 64-bit PIO |
| [virtio-serial-design.md](devices/virtio-serial-design.md) | design | virtio-serial: one transport-neutral core, mmio in a GIO slot (IP22/24/28) and pci (IP30, IP53); threading, byte order and open items |
| [virtio-9p-design.md](devices/virtio-9p-design.md) | design | virtio-9p: 9P2000.L server over a host directory; why every path is walked with `O_NOFOLLOW`, what a fid is, open items |
| [empty-gio-slot-reads-bus-error.md](devices/empty-gio-slot-reads-bus-error.md) | rule | Reads of an empty GIO slot end in a bus error (ABORT_EN); all ones made the PROM poll a phantom Newport 200 000 times headless |
| [embedded-prom-compression.md](devices/embedded-prom-compression.md) | measure | Which compression the built-in PROMs use: deflate per PROM against LZMA2, zstd and dictionaries, sizes, decode times and git cost; why deflate won |
| [audio-test-suite.md](devices/audio-test-suite.md) | howto | The audio test suite (`test/audiotest`): rates x channels x widths through the audio library, playaiff and sfplay, checked against the Octane's capture |
| [cpal-alsa-busy-poll.md](devices/cpal-alsa-busy-poll.md) | history | cpal's ALSA backend could spin a core (cpal is gone; the poll trap matters for a future ALSA backend) |
| [host-audio-is-iris-audio.md](devices/host-audio-is-iris-audio.md) | rule | Host audio is the `iris-audio` crate: devices write guest-rate frames, nothing else |
| [decode-table-is-host-mapped.md](devices/decode-table-is-host-mapped.md) | rule | The physical decode table is a sparse host mapping over 40 bits: change it only through `fill`, set the default first, compare entries with `entry_eq` |
| [mc-decodes-32-physical-bits.md](devices/mc-decodes-32-physical-bits.md) | rule | Indy/Indigo2/O2 decode 32 physical bits; IRIX PTE software bits reach PA[35:32]; fold with `MipsExecutor::phys_mask`, never decode them |
| [extended-ram-memcfg.md](devices/extended-ram-memcfg.md) | rule | Extended RAM — MEMCFG synthesis for himem banks |
| [ip28-sysclk-divisor-is-four.md](devices/ip28-sysclk-divisor-is-four.md) | rule | IP28 Config.EC is 7 (SysClk = CPU/4) and the MC counts at that clock; EC 0 made the PROM's CTRLD 0x2F9B and IRIX warned of an old PROM every boot; healthy `mc regs` CTRLD history |
| [hpc3-arming-wakes-the-dma-peripheral.md](devices/hpc3-arming-wakes-the-dma-peripheral.md) | rule | HPC3 arming wakes the DMA peripheral; device threads do not poll for it |
| [hpc3-rx-channel-refused-while-active.md](devices/hpc3-rx-channel-refused-while-active.md) | history | A receive channel that refuses while reporting itself active |
| [seeq-tx-must-not-outrun-the-cpu.md](devices/seeq-tx-must-not-outrun-the-cpu.md) | rule | A SEEQ transmit frame waits for the CPU to run `TX_GAP_CYCLES`: IRIX 5.3 hangs in its TX restart walk if a packet it just queued is sent before it reads ACTIVE |
| [indigo2-eeprom-byte-lane-gap.md](devices/indigo2-eeprom-byte-lane-gap.md) | rule | Indigo2 motherboard EEPROM: PROM writes via byte access, HPC3 only handled 32-bit |
| [ip28-512mb-banks.md](devices/ip28-512mb-banks.md) | howto | IP28 512 MB banks |
| [o2-icon-backdrop-crosshatch.md](devices/o2-icon-backdrop-crosshatch.md) | open | O2 icon boxes crosshatch: GL dithers the panel's own colour, truncated just under the 5-bit grid; the guest's drawing, unconfirmed against hardware; `re dither off` compares |
| [o2-timing-interrupts-are-line-compares.md](devices/o2-timing-interrupts-are-line-compares.md) | rule | GBE has four line-compare interrupts and no vblank one; IRIX uses lines 1028 and ~976; the refresh thread raises them as line events; the old "dispatcher never returns" hang did not reproduce |
| [ioc-shared-status-bits-are-wired-or.md](devices/ioc-shared-status-bits-are-wired-or.md) | rule | An IOC status bit several sources drive (Indigo2 GIO slots, direct graphics pins) is the OR of their levels; acks drop a source's level, not the bit; snapshots keep levels. Open: the Indy second head's pins |
| [second-newport-needs-slot0-and-board-rev-4.md](devices/second-newport-needs-slot0-and-board-rev-4.md) | rule | IRIX probes a second Newport only at 0x1F4F0000; an Indy needs board revision 4; its retrace and FIFO share the slot's GIO_EXP0 pin |
| [o2-readback-transfer-registers.md](devices/o2-readback-transfer-registers.md) | rule | O2 glReadPixels and glDrawPixels/lrectwrite: transfers to and from linear buffers under the GL bit, GL vertices, edge type, steps and linStride as IRIX uses them |
| [o2-texture-mode-bit-24-picks-subtiled-texels.md](devices/o2-texture-mode-bit-24-picks-subtiled-texels.md) | rule | O2 Texture.mode bit 24 clear = plain 512-byte tile rows (DM pbuffer textures, GLCRMTEXUSEONCE), issue 951; open: small unsubtiled levels differ on real hardware |
| [o2-clip-id-plane-layout.md](devices/o2-clip-id-plane-layout.md) | rule | O2 clip-ID plane: TLB.cid one tile wide, 1 bit/pixel MSB-left, two maps at byte column 0/256, MTE buffer 6; >5 rectangles: see o2-x-server-reads-ib-control-for-clip-id |
| [o2-mip-lod-and-filtering.md](devices/o2-mip-lod-and-filtering.md) | rule | O2 LOD: rho in 1/512 texel, (rho9 + 31) >> (5 + e) sixteenths per octave, NEAREST levels switch at half; bilinear weights 4 bits, filtered texels truncated to 8 bits; open: glprim tex scene blends 1/16 lower |
| [o2-stencil-ops-and-narrow-visuals.md](devices/o2-stencil-ops-and-narrow-visuals.md) | rule | O2 stencil ops KEEP ZERO REPLACE INCR DECR INVERT (3 is INCR), GL compare order; 5,5,5 and 3,3,2 visuals live in 32-bit words (A1R5G5B5 half, dithered RG3B2 low byte) |
| [o2-dither-matrix-measured.md](devices/o2-dither-matrix-measured.md) | rule | O2 dither measured on hardware: floor(v(2^n-1)/255 + M/16), its own 4x4 matrix (not IRIX's software one), flat FG at c + 1/2 |
| [o2-antialiased-line-coverage-measured.md](devices/o2-antialiased-line-coverage-measured.md) | rule | O2 GL_LINE_SMOOTH in hardware: Antialias.line/cov, coverage table measured (aatest), 1/16 distance index, end coverage in 1/64; AA points are the driver's |
| [o2-texture-divider-drops-12-rounding-bits.md](devices/o2-texture-divider-drops-12-rounding-bits.md) | rule | O2 texture s/q: the engine drops the steppers' low 12 bits (the driver's 0x800 rounding) before dividing; texels on exact boundaries now match |
| [o2-points-take-fg-and-floor.md](devices/o2-points-take-fg-and-floor.md) | rule | O2 GL points: colour from FG even with SHADE set, position floored (lines round) |
| [o2-x-server-reads-ib-control-for-clip-id.md](devices/o2-x-server-reads-ib-control-for-clip-id.md) | rule | O2 clip-ID for >5 rectangles needs IntfBuf.ctl bit 0 read as 1: kernel board info byte 0x29 = CRIME rev + that bit; with 1 the X server cuts clip lists to 5 masks |
| [o2-line-stipple-repeat-and-fog-mix.md](devices/o2-line-stipple-repeat-and-fog-mix.md) | rule | O2 line stipple repeat count, carry-over only for GL lines; fog mix Fc + f8 (C - Fc) / 255; open: shaded colours dither differently from flat ones (5,5,5 and 3,3,2 near-misses) |
| [ip32-o2-bringup-log.md](devices/ip32-o2-bringup-log.md) | history | The O2 (IP32) bring-up log: PROM, POST, CRIME/MACE/GBE, SCSI, PCI, the OSes |
| [ip32-headless-irix-panics.md](devices/ip32-headless-irix-panics.md) | rule | O2 TLBMISS at 0xff800000 in early boot was `crmFifoWait` timing out on our host-thread RE; status polls now wait for the engine (fixed) |
| [o2-prom-does-not-wait-for-its-mte-clear.md](devices/o2-prom-does-not-wait-for-its-mte-clear.md) | rule | O2 PROM 4.18 clears low memory with the MTE and reads RE status once without waiting; a late engine thread wiped its cookie (`SL-9600-8E>`) or its POST code. A status read now answers busy until every queued transfer is done. Issue #301's 1-in-70 serial loader was this: 0 of 400 stressed boots since. `IRIS_CRIME_RE_LAG_US` opens the window on demand |
| [spaceball-5000-flx-on-a-usb-adapter.md](devices/spaceball-5000-flx-on-a-usb-adapter.md) | rule | Spaceball 5000 FLX under IRIX: real device via `hostserial` (init sequence, CTS=RTS/RI=DTR, FTDI modem lag, dropouts: the device resets itself with no IRIX involved, `tools/spaceball-check.py`) and the emulated one with `tools/fake-spacenavd.py` (confidence test ignores events that leave Tx unchanged, shows Rz as RX; no stalls at line rate); from USB: Tx dither and held repeat, spacenavd forwards one device and never sends the return to centre, SpacePilot button order |
| [ioc4-uart-clock-follows-the-pic-bus-speed.md](devices/ioc4-uart-clock-follows-the-pic-bus-speed.md) | rule | Tezro: IRIX picks the IOC4 UART clock from the PIC's reported bus speed (33 MHz → 33.33 MHz), not register 0x24; a 66.67 MHz model doubled every IRIX-set rate on ttyd3/ttyd4 |
| [ip30-octane-bringup.md](devices/ip30-octane-bringup.md) | rule | What the Octane's PROM insists on (memory sizing, the Bridge status bit, empty slots, IOC3 bits, the one-wire parts' formats, its device tree) and what booting it through to IRIX added (cached flash lines, low-memory JIT counters, the ISP stall, HQ4 before a context switch) |
| [ip30-memory-past-4gb-takes-a-16gb-window.md](devices/ip30-memory-past-4gb-takes-a-16gb-window.md) | design | Octane past 4 GB: 16 GB window, 256 MB per bitmap bit, per-machine shift |
| [ip30-module-name-must-match-active-cpus.md](devices/ip30-module-name-must-match-active-cpus.md) | rule | Octane: the module record must say PM10 for one CPU and PM20 for two, or the PROM fails its NIC diagnostic |
| [ip30-low-memory-aliases-sdram.md](devices/ip30-low-memory-aliases-sdram.md) | rule | Octane: the 16 KiB at physical 0 is the first 16 KiB of SDRAM, which the processor reaches only there (0x2000_0000..+16 KiB bus-errors, as the stock IDE memory diagnostics expect); shares its JIT page generations; the guard holds on the table path only (the ppmem window maps whole units); DMA reach unknown |
| [ip30-prom-stores-into-flash-stay-in-cache.md](devices/ip30-prom-stores-into-flash-stay-in-cache.md) | rule | Octane: the PROM's cached stores into its own flash never reach the Bridge; `CachedFlashLines` holds them, and drops them when the PROM flushes the secondary cache, or the VPro does not reopen after a failed boot (approximation: no write-back) |
| [ip30-prom-disk-load-of-a-large-elf-overruns-a-dma-list.md](devices/ip30-prom-disk-load-of-a-large-elf-overruns-a-dma-list.md) | rule | Octane PROM 4.17 reads a volume-header ELF segment in one SCSI command; over ~720 KB it times out (8-entry ring), over ~1.1 MB its page list overruns the adapter array and it panics. `mkvh` splits segments to 512 KB |
| [ip30-linux-7.3-guest.md](devices/ip30-linux-7.3-guest.md) | howto | Octane: mainline Linux 7.3 config, the PROM/Linux PCI window mismatch and the root-bus scan past device 7 (kernel patch), TFTP or volume-header boot, no power-off |
| [divo-firmware-and-driver.md](devices/divo-firmware-and-driver.md) | open | DIVO (`dev/divo.rs`): what the driver waits for (message mask, video off with images queued, flash burn), the files IRIX 6.5.30 lacks, the Hub and Bedrock machines (big windows need the whole XIO space), how to test it, and what is left |
| [machine-clock-and-timer.md](devices/machine-clock-and-timer.md) | design | The one machine `Clock` (stops with the machine, `restore`, `Clock::stepped` for tests, per-thread clamp over quanta host time) and `hptimer::Timer`, the deadline a device owns: how to build, arm, stop, resync in the callback, save and test one |
| [ip30-device-timing-on-hptimer.md](devices/ip30-device-timing-on-hptimer.md) | design | Octane: IOC3, RAD1 status and the ISP1040 selection and hold-off deadlines are `Timer`s on the machine clock; threads only where something blocks (the ISP1040 ring, serial receive, NVRAM writer); RAD1's output pump stays a host-time recurring timer |
| [ip30-openbsd-needs-64gb-window-and-slot-4-empty.md](devices/ip30-openbsd-needs-64gb-window-and-slot-4-empty.md) | rule | Octane: OpenBSD 6.9 reaches PCI through the Bridges' 64 GB windows (IOC3 at 0xF0_4050_0000) and takes the SuperIO interrupt from the first empty Bridge slot, so virtio goes in slots 6 and 7 (`bridge_slot`); what it attaches |
| [impact-id-word-answers-narrow-reads.md](devices/impact-id-word-answers-narrow-reads.md) | rule | High IMPACT: the GIO ID word must also answer 8- and 16-bit reads at its byte lanes; OpenBSD 6.9's `gio_id()` otherwise rejects the board, never attaches the Impact console, and the kernel runs silent in `sched_idle` (#833) |
| [node-machine-proms-choose-their-console-by-the-keyboard.md](devices/node-machine-proms-choose-their-console-by-the-keyboard.md) | rule | A black screen on a new Onyx2, Onyx 3000, Fuel or Tezro: the Onyx2 had no keyboard slot, New Machine fitted no board, and the Onyx PROMs write `console=d` into an empty NVRAM (a new store keeps `g` and the machine restarts once; the PROM sums the store itself); Fuel and Tezro choose `g` themselves; the RAD card's slots; nothing drawn through Metal can be captured with the screen locked |
| [ip30-ps2-keyboard-runs-set-3.md](devices/ip30-ps2-keyboard-runs-set-3.md) | rule | Octane: PROM 4.17 and IRIX's `ioc3_pckm` put the PS/2 keyboard in scan code set 3 (Linux/OpenBSD use 2); K_RD slot order, CLAMP_THREE, role by F2 answer; how the PROM's keyboard sequence was traced |
| [a-restart-needs-the-warm-reset.md](devices/a-restart-needs-the-warm-reset.md) | rule | Octane: the PROM pulses HEART's mode bit 26 on every start; unless that resets every card, one left running overwrites the disk controller's firmware ("Unable to boot" after `shutdown -i6`) |
| [ip30-promdrive.py](devices/ip30-promdrive.py) | howto | Drives the Octane PROM on its TCP serial console: waits for the maintenance menu, enters the command monitor, runs commands, echoes everything |
| [aic7880-emulation-vs-spec.md](devices/aic7880-emulation-vs-spec.md) | open | AIC-7880: where the O2 SCSI model departs from `docs/dev/aic7880.md` (HLE above the sequencer, reset values, wide strap, residuals, interrupt gating, config space) |
| [aic7880-seqdis.py](devices/aic7880-seqdis.py) | howto | Disassembler for an AIC-7xxx sequencer image in a C byte array (the HIM's image the O2 downloads) |
| [aic7880-patchsim.py](devices/aic7880-patchsim.py) | howto | Reproduces the Linux aic7xxx firmware patch selection and critical sections for a 7880 |
| [o2-no-ecc-alias-is-memory.md](devices/o2-no-ecc-alias-is-memory.md) | rule | O2: physical 0x00_8000_0000 is CRIME's no-ECC memory alias, folded onto RAM by the CPU (netstat/Netscape hang, /dev/mem all ones); the 64-bit PCI memory window at 0x2_0000_0000 bypasses it (OpenBSD `ahc` not responding) |
| [o2-openbsd-warm-reboot-loop.md](devices/o2-openbsd-warm-reboot-loop.md) | open | O2: issue 308 (OpenBSD 6.9 damaged after a warm reboot) not reproduced in 89 warm reboots on R5000/R10000, HEAD and 5e871a2b^; the reboot-and-checksum loop, what is ruled out and not covered |
| [o2-cache-handover-full-to-shadow.md](devices/o2-cache-handover-full-to-shadow.md) | history | O2 cache as it was until 2026-10-30: the full model through POST, the shadow model after, switched by PC range and a tag-store trigger |
| [o2-prom-stack-is-a-cached-page-at-phys-0.md](devices/o2-prom-stack-is-a-cached-page-at-phys-0.md) | design | O2 PROM stack: one tag-installed page at physical 0 that the memory test overwrites through KSEG1. Retired: the CPU's cached view holds it now |
| [memcfg-limit-is-not-the-bank-size.md](devices/memcfg-limit-is-not-the-bank-size.md) | rule | MEMCFG: `limit` is the slot, `addr_mask+1` is the mirror period — they differ |
| [nvram-persistence.md](devices/nvram-persistence.md) | design | Battery-backed state on Stop |
| [ip22-8042-translates-when-command-byte-bit-6-is-set.md](devices/ip22-8042-translates-when-command-byte-bit-6-is-set.md) | rule | Indy/Indigo2: the 8042 must translate set 2 to set 1 while command-byte bit 6 is on (NetBSD sysinst cursor keys, endless repeat, #765); direct-port hosts never translate |
| [ps2-movement-before-attach-hides-the-mouse.md](devices/ps2-movement-before-attach-hides-the-mouse.md) | rule | IRIX looks for the mouse once, behind at most 18 bytes: a command to the mouse drops its queued movement, or moving it during the start leaves IRIX without a mouse |
| [ps2-aux-mux-probe-and-status-bit.md](devices/ps2-aux-mux-probe-and-status-bit.md) | rule | PS/2 mouse not detected under Linux 3.2 guests (and keyboard sometimes flaky too) |
| [vdma-gio-side-is-always-whole-qwords.md](devices/vdma-gio-side-is-always-whole-qwords.md) | rule | The GIO side of a VDMA transfer is always whole qwords — only memory is ragged |
| [vdma-stride-is-the-gap-after-a-line.md](devices/vdma-stride-is-the-gap-after-a-line.md) | rule | A VDMA stride is the gap after a line: only 0 is contiguous, a stride of one line width is every other line |
| [vdma-transfers-are-always-translated.md](devices/vdma-transfers-are-always-translated.md) | rule | VDMA image transfers are always address-translated |
| [vdma-8-byte-ptes-map-2mb.md](devices/vdma-8-byte-ptes-map-2mb.md) | rule | VDMA 8-byte PTEs (IRIX 4.0.5): the PTE is the first word; one µTLB entry maps 2 MB, tag vaddr[31:21] |
| [serial-clients-never-hold-the-guest.md](devices/serial-clients-never-hold-the-guest.md) | rule | A slow serial client never holds the guest: per-client 1 MiB queue, oldest dropped in whole telnet units and counted; log and CI first |
| [a-second-head-slot-is-not-the-main-slot.md](devices/a-second-head-slot-is-not-the-main-slot.md) | rule | A board at `gio0` sits beside the machine's own: counted as naming the main slot it suppressed the default board, so a config with only the second head listed (`set_dual_head`) had no primary Newport (broken 2026-11-29 to 12-22) |
| [machine-slots.md](devices/machine-slots.md) | design | A machine is a list of slots and `[[devices]]` are placed into it: the four types, the placement order, how a machine declares its slots, how `[scsi.N]` is translated, what `--list-slots` prints |

## scsi/

WD33C93A, SCSI targets (disk, CD-ROM, DaynaPort) and guest SCSI drivers.

| Note | Kind | Title |
|---|---|---|
| [a-write-cdb-must-outlive-its-data-request.md](scsi/a-write-cdb-must-outlive-its-data-request.md) | rule | A write CDB must outlive the chip's request for its data |
| [daynaport-target-gotchas.md](scsi/daynaport-target-gotchas.md) | rule | DaynaPort target: the three things that bite |
| [isp2200-linux-logs-in-through-ring-mailbox-entries.md](scsi/isp2200-linux-logs-in-through-ring-mailbox-entries.md) | rule | Linux qla2xxx logs in to ISP2200 loop ports with 0x0074 and with type 0x39 mailbox entries in the request ring; both must be answered or no FC disk appears |
| [linux-lun-scan-and-mode-sense-gaps.md](scsi/linux-lun-scan-and-mode-sense-gaps.md) | rule | Linux SCSI probe noise: phantom LUNs, missing Caching page, no MODE SENSE(10) |
| [miniroot-install-hang-scsi0-dma-irq-storm.md](scsi/miniroot-install-hang-scsi0-dma-irq-storm.md) | rule | IRIX miniroot install hangs on iris: SCSI0_DMA IRQ storm (FIXED) |
| [windows-cannot-fsync-a-directory.md](scsi/windows-cannot-fsync-a-directory.md) | rule | Windows cannot fsync a directory: raw COW overlays failed every sidecar rewrite |
| [readonly-raw-nodes-have-nothing-to-flush.md](scsi/readonly-raw-nodes-have-nothing-to-flush.md) | rule | Read-only raw flushes are no-ops; Windows refuses to flush a handle without write access |
| [openbsd.md](scsi/openbsd.md) | rule | OpenBSD SCSI Boot Crash — Investigation Notes |
| [octane-internal-bus-probes-only-ids-1-3.md](scsi/octane-internal-bus-probes-only-ids-1-3.md) | rule | Octane: the internal SCSI bus is probed only at ids 1-3; CD-ROMs go on controller 1 |

## net/

The NAT stack and its built-in services: DNS, TCP, NFS, rsh, BOOTP/TFTP.

| Note | Kind | Title |
|---|---|---|
| [live-network-settings-must-survive-restarts.md](net/live-network-settings-must-survive-restarts.md) | rule | Retain explicit subnet, forward and capture-interface choices after one-shot notifications are consumed; apply them when a renewed link builds its backend |
| [release-forward-listeners-before-rebind.md](net/release-forward-listeners-before-rebind.md) | rule | Release old static forwarding sockets before rebinding their ports |
| [nat-readopts-the-gateway-when-the-guest-moves-subnet.md](net/nat-readopts-the-gateway-when-the-guest-moves-subnet.md) | rule | A guest re-addressed after boot gets its new gateway; the boot-time adoption no longer locks it out ~20 min later |
| [nat-dns-host-resolver.md](net/nat-dns-host-resolver.md) | rule | NAT DNS follows the host's DNS server |
| [nat-tcp-slow-host-reader.md](net/nat-tcp-slow-host-reader.md) | rule | NAT TCP: a slow host reader must not lose the guest's data |
| [a-nic-restart-must-join-its-old-backend.md](net/a-nic-restart-must-join-its-old-backend.md) | rule | Every NIC runs its backend through `net::link::Session`: a restart joins the old backend before the new one binds, or a reset loses the port forwards |
| [a-held-test-port-must-be-wildcard-on-macos.md](net/a-held-test-port-must-be-wildcard-on-macos.md) | rule | A test that holds a forward's port must hold the wildcard address: macOS refuses a second bind of the same address and port without SO_REUSEPORT |
| [nat-throughput-and-latency.md](net/nat-throughput-and-latency.md) | measure | NAT throughput and latency: what actually limited it |
| [nfs-irix-6530-mount.md](net/nfs-irix-6530-mount.md) | rule | IRIX 6.5.30 asks for mountd over TCP; the share is UDP only, so mount with `-o proto=udp` (a plain mount fails); MOUNT v3 must list AUTH_UNIX |
| [nfs-dot-and-dotdot-must-resolve-server-side.md](net/nfs-dot-and-dotdot-must-resolve-server-side.md) | rule | NFS LOOKUP `..` must resolve on the server — the client does not synthesize it |
| [nfs-fileid-1-panics-irix53-imon.md](net/nfs-fileid-1-panics-irix53-imon.md) | rule | NFS fileid 1 panics IRIX 5.3 through imon (fam) |
| [nfs-readdir-must-respect-count-and-fit-one-datagram.md](net/nfs-readdir-must-respect-count-and-fit-one-datagram.md) | rule | NFS READDIR replies must respect the client's `count` and fit one UDP datagram |
| [prom-bootp-tftp-boot.md](net/prom-bootp-tftp-boot.md) | rule | PROM `boot -f bootp()file`: what the ARCS PROM demands of BOOTP and TFTP |
| [rsh-forward-needs-reserved-source-port.md](net/rsh-forward-needs-reserved-source-port.md) | rule | Inbound port-forwards to rsh/rlogin need a reserved source port |

## video/

VINO video input and the IndyCam.

| Note | Kind | Title |
|---|---|---|
| [camera-format-negotiation.md](video/camera-format-negotiation.md) | rule | Host camera frames are in the format negotiated, not YUYV; how modes are chosen and MJPEG decoded |
| [raster-auto-is-the-apps-choice.md](wgpu/raster-auto-is-the-apps-choice.md) | design | `raster = "auto"`: GPU for IMPACT/VPro in direct-presenting shells with a CPU fallback; `cpu` everywhere else |
| [iphone-duo-is-two-sizes-of-one-scene.md](macos/iphone-duo-is-two-sizes-of-one-scene.md) | howto | The Duo resizes the one scene between its screens; what was checked, and how to capture the inner screen |
| [the-ios-camera-is-its-own-avfoundation-backend.md](video/the-ios-camera-is-its-own-avfoundation-backend.md) | howto | iOS captures through `camera_avf.rs`, not nokhwa; `--cfg iris_camera_avf` runs it on a Mac; front camera seen on an iPhone |
| [the-android-camera-is-camera2-through-the-ndk.md](video/the-android-camera-is-camera2-through-the-ndk.md) | howto | Android captures through `camera_ndk.rs`; what Kotlin reports, who has the camera, rotation, levels; checked on an emulator only |
| [hd-video-is-a-host-call.md](video/hd-video-is-a-host-call.md) | design | HD input bypasses the video boards: host call 3001 latches a frame per grab and copies it in strips the TLB can hold |
| [indycam-cdmc-register-map.md](video/indycam-cdmc-register-map.md) | design | IndyCam CDMC register map and power-on defaults |
| [indycam-end-to-end-capture.md](video/indycam-end-to-end-capture.md) | history | IndyCam end-to-end capture on iris — campaign notes |
| [vino-attach-via-sysid-bit4.md](video/vino-attach-via-sysid-bit4.md) | rule | IRIX vino driver attach gated on SYSID bit 4 — set it |
| [vino-capture-on-6.5-progress.md](video/vino-capture-on-6.5-progress.md) | history | VINO capture on IRIX 6.5.22 — campaign progress |
| [vino-gio-alias-offset.md](video/vino-gio-alias-offset.md) | rule | VINO GIO64 alias offset — must subtract 0x1F000000, not 0x01000000 |
| [vino-verification-checklist.md](video/vino-verification-checklist.md) | howto | VINO / IndyCam verification checklist |

## rex3/

Newport (REX3): drawing semantics, HOSTRW, GFIFO, the REX3 JIT, trace and recording.

| Note | Kind | Title |
|---|---|---|
| [irix-swaps-buffers-in-the-retrace-handler.md](rex3/irix-swaps-buffers-in-the-retrace-handler.md) | rule | From the shipped kernel modules (Newport, GR2, IMPACT): a swap request schedules, the retrace handler writes the mode and hands the buffer back; Newport's flip is an XMAP9 mode write (bit 0) that waits for BACKBUSY only, never for the graphics FIFO, which is why the emulator's fence must guard capture |
| [check-the-flip-fence-after-copying-the-planes.md](rex3/check-the-flip-fence-after-copying-the-planes.md) | rule | A page flip during CPU capture can combine a new XMAP mode with a partially copied back buffer. |
| [video-timing-from-vc2-and-bt445-pll.md](rex3/video-timing-from-vc2-and-bt445-pll.md) | rule | Newport refresh rate: VC2 table totals at the Bt445 PLL clock (20 MHz x M / ((N + 1) x 2^P), fitted to the `.u` format files and register read-backs); checked with `setmon -n` |
| [cursor-drawn-3px-right-of-x-pointer.md](rex3/cursor-drawn-3px-right-of-x-pointer.md) | open | Newport draws the hardware cursor 3 px right of the X pointer (measured by corner pinning) |
| [alphahost-fields-and-aline-alpha.md](rex3/alphahost-fields-and-aline-alpha.md) | rule | REX3 source alpha: host fields and antialiased lines |
| [batched-hostrw-in-the-jit.md](rex3/batched-hostrw-in-the-jit.md) | rule | Batched HOSTRW in the REX3 JIT — and how the equivalence test lied twice |
| [blendalpha-and-alpha-blending.md](rex3/blendalpha-and-alpha-blending.md) | rule | REX3 BLENDALPHA: what it selects, and why the `blast` billboard exposes it |
| [cidmatch-aux-plane-base.md](rex3/cidmatch-aux-plane-base.md) | rule | CIDMATCH probe used the wrong framebuffer base on aux-plane draws — 2026-09-18 |
| [cidmatch-is-a-mask.md](rex3/cidmatch-is-a-mask.md) | rule | CIDMATCH selects permitted CIDs |
| [fastclear-packs-colorvram-in-rgb-mode.md](rex3/fastclear-packs-colorvram-in-rgb-mode.md) | rule | Fastclear packs the 24-bit COLORVRAM to 4/8/12bpp in RGB mode; Xsgi fills 8-bit TrueColor windows that way (were red ramps). At 24 bits, plane order only with RWPACKED (NetBSD); IRIX writes packed BGR |
| [fastclear-cid-divergence.md](rex3/fastclear-cid-divergence.md) | rule | FASTCLEAR + CID checking: three code paths, two of which ignored CID — 2026-09-15 |
| [gfifo-batching-constraints.md](rex3/gfifo-batching-constraints.md) | measure | Batching GFIFO publication: what must still be ordered |
| [REX3 synthetic replay corpus](../iris-ng1/src/testdata/README.md) | howto | Redistributable zero-state corpus, strict CPU gate and optional hardware GPU replay |
| [guest-synthetic-capture-and-replay-divergence.md](rex3/guest-synthetic-capture-and-replay-divergence.md) | open | Guest REX3 scanout works; five old compiled captures need recapture |
| [host-full-block-replicates.md](rex3/host-full-block-replicates.md) | rule | A host DRAW BLOCK with STOPONY fills the whole block from HOSTRW |
| [hostrw-batching-design.md](rex3/hostrw-batching-design.md) | design | Batched HOSTRW / VDMA — design sketch |
| [hostrw-row-boundary-forces-a-word-flush.md](rex3/hostrw-row-boundary-forces-a-word-flush.md) | rule | A row boundary forces a HOSTRW word flush — unconditionally |
| [hostrw-tests-must-use-partial-word-rows.md](rex3/hostrw-tests-must-use-partial-word-rows.md) | rule | HOSTRW tests must use rows that do not fill a whole 64-bit word |
| [jit-reads-take-the-plane-bits.md](rex3/jit-reads-take-the-plane-bits.md) | rule | Compiled READ and SCR2SCR reads take the plane's bits, as the interpreter does |
| [line-plus-host-not-jittable.md](rex3/line-plus-host-not-jittable.md) | rule | Lines with COLORHOST/ALPHAHOST: legal, but Cranelift refuses them |
| [prefetch-primes-the-pio-read-pipeline.md](rex3/prefetch-primes-the-pio-read-pipeline.md) | rule | PREFETCH primes the PIO read pipeline — the `0xdeadbeef` GO is the primer |
| [rex-jit-queue-retry.md](rex3/rex-jit-queue-retry.md) | rule | Retry rejected REX JIT compile requests |
| [rex3-fline-fractional-bresenham.md](rex3/rex3-fline-fractional-bresenham.md) | open | REX3 F_LINE fractional Bresenham — fixes and open A_LINE follow-up |
| [rex3-hostr-row-wrap-under-stopony.md](rex3/rex3-hostr-row-wrap-under-stopony.md) | rule | REX3 HOSTR row-wrap under STOPONY: two independent word-boundary bugs |
| [shade-dda-clamp-open-question.md](rex3/shade-dda-clamp-open-question.md) | open | Shade DDA clamping: clamped accumulator, or clamped output? — OPEN, 2026-09-15 |
| [soft-z-lines-zpattern-and-bresround.md](rex3/soft-z-lines-zpattern-and-bresround.md) | rule | IRIS GL software-Z lines: ZPATTERN reload and BRESROUND |
| [stepz-steps-over-one-pixel.md](rex3/stepz-steps-over-one-pixel.md) | rule | STEPZ: a GO that steps over one pixel |
| [trace-and-recording.md](rex3/trace-and-recording.md) | design | REX3 trace and recording (rex3_trace.rs, rex3_rec.rs) |

## gr2/

GR2 (XZ/Extreme): HQ2 HLE, GL state, FIN handshakes, the RE3 span JIT. Hardware facts live in the local `ignore/gr2` headers.

| Note | Kind | Title |
|---|---|---|
| [DESIGN.md](gr2/DESIGN.md) | design | GR2 design |
| [video-timing-from-vc1-tables.md](gr2/video-timing-from-vc1-tables.md) | rule | GR2 refresh rate: the VC1 frame and line-state table formats (units of five clocks), two known clocks; PROM-checked only. Also the O2's totals and dot clock |
| [real-xz-comparison.md](gr2/real-xz-comparison.md) | open | Real Indy XZ vs emulated, same suites: fixed colour floor(v*256), quad fan, 4 GE; open EXP2 fog, local spot, X XYBitmap / 4-bit TrueColor / overlay XReadDisplay; glx-window-life kills Xsgi (piglit X restart hook); running on a real machine |
| [vdma-timeout-and-tracing.md](gr2/vdma-timeout-and-tracing.md) | rule | IRIX's VDMA wait is 500 000 DELAY(1) polls (a few hundred ms host); full GR2 tracing slows GEDMA DMA past it (VDMA TIMEOUT, board reset, kernel fault); measure untraced with `log mc on`; GIO32 path translates per page |
| [bringup.md](gr2/bringup.md) | howto | GR2 bring-up: emulator-side gotchas |
| [cx-save-must-wait-for-hq.md](gr2/cx-save-must-wait-for-hq.md) | rule | Context save: GEDMA reads must wait for the queued 0x1E1 |
| [8-bit-blits-cost-the-sync-not-the-path.md](gr2/8-bit-blits-cost-the-sync-not-the-path.md) | measure | XZ 8-bit frames: XShm and glDrawPixels are the same GEDMA; per-frame sync is the cost; never use glPixelZoom |
| [fin2-wait-must-stall.md](gr2/fin2-wait-must-stall.md) | rule | FIN2 polls must not outrun the HQ2 (pixel DMA timeout) |
| [fin3-must-track-pending-finish.md](gr2/fin3-must-track-pending-finish.md) | rule | GR2 FIN3 must not be satisfied by an older Finish |
| [gedma-read-port.md](gr2/gedma-read-port.md) | rule | HQ2_GEDMA reads: a ring the HQ2 fills, busy while the HQ2 has work |
| [gl-clipping.md](gr2/gl-clipping.md) | rule | GR2 GL HLE must clip to the view volume and user planes |
| [gl-state-is-per-context.md](gr2/gl-state-is-per-context.md) | rule | GR2 GL state goes through kernel memory on context switches |
| [gl-test-suites.md](gr2/gl-test-suites.md) | howto | GR2: the GL test suites (pixtest, blendtest, glstate, vissweep) |
| [gl-window-clipping.md](gr2/gl-window-clipping.md) | rule | GR2 GL window clipping comes from 0x1E5, per context |
| [re3-jit.md](gr2/re3-jit.md) | design | The RE3 span JIT (`gr2-jit`) |
| [irix-405-gl-tokens-are-one-higher.md](gr2/irix-405-gl-tokens-are-one-higher.md) | rule | IRIX 4.0.5's GL tokens 0x0A0-0x0DC are one higher than 5.3/6.5 (zclear, finish, pixel DMA, read done, two-sided, lighting); detected from the microcode start; headless has no keyboard |
| [irix-405-gl-readbacks-at-shram-3c00.md](gr2/irix-405-gl-readbacks-at-shram-3c00.md) | rule | IRIX 4.0.5's libgl reads getcpos / getgpos / getcolor / readpixels answers at shram 0x3C00 (5.3+: 0x4022); zeros gave gr_osview NaN matrices; getgpos is 4.0.5 0x0CF; irisstep markers |
| [microcode-fingerprints.md](gr2/microcode-fingerprints.md) | rule | HQ2/GE7 microcode hashed as written, latched at start, logged and in `gr2 status`; fingerprints of 4.0.5H, 5.3, 6.5 and the PROM textport |

## mgras/

IMPACT (MGRAS/GR4): HQ3/GE HLE, RSS raster, pixel memory, the raster JIT. Hardware facts live in the local `ignore/gr4` headers.

| Note | Kind | Title |
|---|---|---|
| [DESIGN.md](mgras/DESIGN.md) | design | MGRAS (IMPACT / GR4) design |
| [ci-copypixels-unloaded-mask.md](mgras/ci-copypixels-unloaded-mask.md) | rule | Colour-index glCopyPixels runs a pipeline whose state is never loaded |
| [detail-textures-follow-the-drivers-table.md](mgras/detail-textures-follow-the-drivers-table.md) | rule | IMPACT detail textures, measured on a real board: base + w (detail - 0.53) / 32 from the driver's table at k = 32 2^LOD, nothing from the TXLOD index on; level -2 is broken on the board; run dettex with --impact |
| [dma-past-the-mapped-window.md](mgras/dma-past-the-mapped-window.md) | open | A host DMA past the kernel's mapped page window wrote the IP28 exception vectors; it now stops there, the virtual-DMA TLB-miss refill is not modelled |
| [dcb-device-numbers.md](mgras/dcb-device-numbers.md) | design | DCB device numbers: trust the kernel's dcbctrl writes, not header names |
| [video-timing-from-vc3-and-dac-pll.md](mgras/video-timing-from-vc3-and-dac-pll.md) | rule | IMPACT refresh rate: VC3 table totals at the DAC PLL clock (33 MHz reference, formula fitted to the format files); `.sdb` layout; rates checked with `setmon -n` |
| [display-snapshot-before-retrace.md](mgras/display-snapshot-before-retrace.md) | history | The frame was taken before the retrace pulse (2026-10-28); the display refresh thread takes it after the blank (2026-11-14). The handler ran 7 ms late in the old trace: what to watch if tearing returns |
| [fog-per-pixel-through-a-table.md](mgras/fog-per-pixel-through-a-table.md) | rule | RGBA fog is a table over window depth (biased index, 32 steps EXP / 512 linear), fogged in pixel pairs; the GE HLE builds it from the projection (model-private FOG_LUT) |
| [gl-lines-follow-diamond-exit.md](mgras/gl-lines-follow-diamond-exit.md) | rule | GL lines are drawn by diamond exit with the minor offset (even widths judged half a pixel off); the start pixel is in, colours extrapolate to the first centre; smooth width-1 lines and smooth points follow measured coverage (a smooth point's pixel box is latched at glPointSize), wider smooth lines are aliased |
| [subtract-blend-follows-the-real-board.md](mgras/subtract-blend-follows-the-real-board.md) | rule | IMPACT's SUBTRACT / REVERSE_SUBTRACT drop or un-invert factors for some alpha/constant pairs; the GE HLE copies the board (309 of 312 cells) |
| [swap-waits-for-raster.md](mgras/swap-waits-for-raster.md) | rule | Report SCHEDULE_SWAP only once the raster engines have drawn the frame |
| [engine-pipeline-performance.md](mgras/engine-pipeline-performance.md) | measure | The CPU -> HQ -> raster pipeline: what made it slow |
| [eram-state-ideas.md](mgras/eram-state-ideas.md) | open | GE state and ERAM: ideas for later (not built) |
| [eram-transfers-come-once-per-ge.md](mgras/eram-transfers-come-once-per-ge.md) | rule | ERAM transfers come once per GE11 (Maximum Impact) |
| [fences-idea.md](mgras/fences-idea.md) | open | Pipeline fences (idea, not built) |
| [gl-state-map.md](mgras/gl-state-map.md) | design | Mapping GL state queries to the GE (glstate, statemap, probes) |
| [gr4-jit.md](mgras/gr4-jit.md) | design | The raster JIT (`gr4-jit`) and its Cranelift pitfalls |
| [guest-gl-benchmarks-miss-board-time.md](mgras/guest-gl-benchmarks-miss-board-time.md) | rule | Board-bound GL work slows the guest clock (and guest benchmarks lie) |
| [header-errata.md](mgras/header-errata.md) | design | ignore/gr4 headers: known errata (fold back into the headers) |
| [hq4-microcode-moves-eram-state.md](mgras/hq4-microcode-moves-eram-state.md) | rule | The Octane's IMPACT microcode keeps ERAM state 0x8C words higher |
| [replay-hashing-dominates-replay-time.md](mgras/replay-hashing-dominates-replay-time.md) | rule | IRIS_MGRAS_REPLAY_HASHES_OUT/_IN hash pixel memory at every checkpoint: about 130 s of a 13 s sgiquake GPU replay; time replays without them |
| [mid-session-replays-need-the-live-drbsize.md](mgras/mid-session-replays-need-the-live-drbsize.md) | rule | A recording started mid-session lacks DRBsize; replay it with IRIS_MGRAS_REPLAY_INIT=16e=<live value> or buffers wrap and alias (and the GPU unit races) |
| [mirai-pixel-zoom-and-scissor-query.md](mgras/mirai-pixel-zoom-and-scissor-query.md) | rule | Mirai: flipped glDrawPixels and the scissor-enable readback |
| [real-high-impact.md](mgras/real-high-impact.md) | howto | The real High IMPACT (purple) and its emulated twin: access, share, screen saver, the cloned image's network, identity bytes, GE fresh-context words, what differs |
| [pixel-path-pixtest.md](mgras/pixel-path-pixtest.md) | howto | IMPACT pixel path: pixtest and what it settled |
| [texture-colour-tables.md](mgras/texture-colour-tables.md) | rule | SGI_texture_color_table: 768 auto-incrementing device writes at 0x9000_0000 outside any pixel op, TEXMODE1 15:13; lookup after filtering (RGB per channel, L through R), modelled in interp/JIT/wgpu and matched on purple |
| [texture-readback-follows-libglcore.md](mgras/texture-readback-follows-libglcore.md) | rule | glGetTexImage of ALPHA, LUMINANCE, INTENSITY and RGB textures is libGLcore's, not the board's |
| [window-origin-is-signed.md](mgras/window-origin-is-signed.md) | rule | The GL window origin's halves are signed |

## odyssey/

Odyssey (VPro V6/V8/V10/V12): the Octane2/Fuel/Tezro graphics board. Modelled on the Octane (a `vpro` `[[devices]]` entry with `model = "v12"` and the other three).

| Note | Kind | Title |
|---|---|---|
| [pattern-shape-0-is-plane-anchored-32x32.md](odyssey/pattern-shape-0-is-plane-anchored-32x32.md) | rule | X pattern quads with shape 0 sample a 32x32 pattern at plane coordinates (MSB first); taken for "no pattern", menu check marks filled solid |
| [x-30-bit-save-under-is-write-code-0x10c.md](odyssey/x-30-bit-save-under-is-write-code-0x10c.md) | rule | the TrueColor save-under reads with packed write code 0x10c (ABGR 2_10_10_10_REV); looked up by low byte it was refused and text under the cursor vanished |
| [luminance-texture-uploads-keep-their-bytes.md](odyssey/luminance-texture-uploads-keep-their-bytes.md) | rule | L8 and LA8 textures uploaded by address (word 4 0x80001000, codes 0x42/0x48) keep their bytes, not 4/4/4/4; buttonfly glyphs drew as boxes. `vpro status` checks every level against the upload that wrote it; run test/gltest/texpack.sh |
| [write-pair-names-the-field-packing-not-the-pixel-mode.md](odyssey/write-pair-names-the-field-packing-not-the-pixel-mode.md) | rule | Copies and screen DMA puts pack the destination as word 7's write format/type says (COLOR_INDEX, RGBA/US_4_4_4_4), not as the selected pixel mode, which is often another window's: Icon Catalog scroll garbage and red/green tabs |
| [x-index-reads-by-address-return-the-field-byte.md](odyssey/x-index-reads-by-address-return-the-field-byte.md) | rule | The X server saves screen pixels with colour-index DMA reads of board memory by address (word 0 `0x2000`, format byte `0x41`); refusing them left black blocks where Motif text cursors had been. Answer with the field's byte |
| [gaps-found-by-the-2026-11-07-sweeps.md](odyssey/gaps-found-by-the-2026-11-07-sweeps.md) | open | Model gaps the full test sweep found on both raster units: CI8 reads return 0, X screen reads over some windows are noise, 10:10:10:2 pbuffers and 12-bit z16 visuals, double-buffered gltest shows only the clear |
| [wide-modes-checked-against-x-and-gl-readbacks.md](odyssey/wide-modes-checked-against-x-and-gl-readbacks.md) | measure | 2560-wide VPro modes from data/vfs: 1440 and 1600 run, 2048 lines refused by X; method: gamma 1.0, xwd and `glprim --fullscreen` readbacks against the screen, left/right viewport halves; CPU and wgpu exact; the granite desk background and saver blanking are not bugs |
| [video-timing-from-the-vtg-tables-and-clock-part.md](odyssey/video-timing-from-the-vtg-tables-and-clock-part.md) | rule | VPro refresh rate: frame and line tables (VC2-style entries, picture lines by state bit 6) at the I2C clock part's frequency (two parts, 12 MHz reference), sniffed from the two-wire control words; rates checked with `setmon -n` |
| [vpro-line-rasterisation-on-a-real-v10.md](odyssey/vpro-line-rasterisation-on-a-real-v10.md) | measure | linetest on octopus: aliased line pixels match the model (centre rule, minor replication, flat ends); smoothed lines are a per-column minor-distance table with a 255 plateau, not area coverage, plus an undecoded near-45-degree spill |
| [solidview-profile-2026-11-07.md](odyssey/solidview-profile-2026-11-07.md) | measure | SolidView: lines dominate (465k, 8.7 px each); GPU unit 6.1 s to 2.5 s; open: GPU line kernel needs exact maths, one-pixel off-by-one on the GPU unit, threaded CPU unit slower than inline |
| [bringup.md](odyssey/bringup.md) | howto | VPro on the Octane: board catalogue, Crossbow code 5, PROM/IRIX minimums, disk images |
| [gotchas.md](odyssey/gotchas.md) | rule | VPro gotchas: IMPACT installs lack the driver, textport FIFO cost, the f64 depth path |
| [monitor-reads-quiesce-the-board.md](odyssey/monitor-reads-quiesce-the-board.md) | design | `vpro` state commands quiesce the board through `BoardLocks::quiesce` (format under the guard, write after); pixel, screen and memory dumps read board memory lock-free as the display does |
| [wid-copies-move-the-bytes-the-masks-name.md](odyssey/wid-copies-move-the-bytes-the-masks-name.md) | rule | The X server fills a menu's overlay with whole-pixel copies in the window-id buffer under draw mask 0xc: copy raw only between like fields, write only the bytes the draw and plane masks name |
| [edge-flag-and-window-reads.md](odyssey/edge-flag-and-window-reads.md) | rule | glEdgeFlag is two zero-operand words (`0x2f00c02e` true, `0x3000c02e` false); a read or copy from a window takes its colour layout from the window's display mode, not the header's format byte; an ambiguous class-0 read is stencil unless the window shows indices; two-sided lighting; separate specular (TEX_MODE bit 19), sphere-map texgen (0x06c), pixel-transfer scale and bias on images |
| [drawpixels-depth-rides-in-the-image-box.md](odyssey/drawpixels-depth-rides-in-the-image-box.md) | rule | glDrawPixels' depth is box operands 6 and 9 (DEPTH_S x (1 + ndc), range applied by the board), not the 0x3cf8-0x3cfb blocks; depth-tested image pixels go through fragment_q |
| [image-header-count-15-is-fifteen.md](odyssey/image-header-count-15-is-fifteen.md) | rule | the `0x4570` header's first-burst count is literal (0 = 16); read as 16, 31-byte rows (Motif slider handles) sheared |
| [front-and-back-arrives-as-front.md](odyssey/front-and-back-arrives-as-front.md) | rule | FRONT_AND_BACK draws front only after a clear on a 16-byte frame buffer (the library's two-pass clear); a real 32 MB V10 runs 8 bytes: set the guest with `setmon -d 8` to compare |
| [public-references.md](odyssey/public-references.md) | open | Odyssey (VPro) public references: two console-level drivers, no GL stream |
| [test-encoder-hides-decoder-mistakes.md](odyssey/test-encoder-hides-decoder-mistakes.md) | rule | Golden scenes reach the pipeline's words through a test encoder that mirrors the decoder, so they cannot catch a misread word (bit 23 winding); judge on a real-stream replay |
| [ring-wakeup-needs-seqcst-head-store.md](odyssey/ring-wakeup-needs-seqcst-head-store.md) | rule | The shader and back-end rings' sleep handshake lost wake-ups: a Release head store let the sleeping-flag load pass it; both sides must be SeqCst |
| [v10-hardware-limits.md](odyssey/v10-hardware-limits.md) | measure | A real V10's visuals (4444, 5551, 8888, 10:10:10:2; no 12/12/12/12, no multisample), limits (viewport 3840, texture 512, subpixel 3), pbuffers (screen-sized, 2048 refused) and the driver's accumulation and smooth-primitive antialiasing |
| [v10-vs-emulator-first-comparison.md](odyssey/v10-vs-emulator-first-comparison.md) | measure | Board against emulator: aliased lines, stipples, points, polygon modes identical; smooth lines/points differ; ~45 pixel-path failures (colour index, scale-bias, maps, signed texture uploads, stencil draws) and depth read-back precision; how to run the comparison |
| [trace-and-recording.md](odyssey/trace-and-recording.md) | design | `vpro trace` (gputrace, four classes, hooks and their cost) and `vpro rec` (the recorder slot, marks, lock order, what a mid-session recording can and cannot show) |
| [threads-and-locks.md](odyssey/threads-and-locks.md) | design | VPro threads, who owns the board and raster state, the processors' lock, the lock-free display, the command ring and its ordering rules |
| [texture-unit-registers-only.md](odyssey/texture-unit-registers-only.md) | rule | No struct that is not a register unless it caches expensive decode or holds data in flight; texture registers in draw state slots (copy-on-write), one latch, monomorphised address and gather fns, a per-quad 8x8 tap window, board memory masked, no refusals; repr(C) |
| [lanes-field-view-is-eight-bytes.md](odyssey/lanes-field-view-is-eight-bytes.md) | rule | Window moves copy 16-byte pixels as two 8-byte halves; a lanes field's view length must be 8, not 6 (ghost text in title bars) |
| [gl-reads-and-copies-as-traced.md](odyssey/gl-reads-and-copies-as-traced.md) | rule | What the GL library sends for glReadPixels (a DMA get; with transfer, a filtered copy to scratch first), glCopyPixels (one copy inside an image at zoom +-1, scratch and a textured image otherwise, depth and stencil through the host) and glCopyTexImage (a copy into the level, y reversed); the copy's walk bits against the image box give the mirror; copies run as the GPU unit's kernel |
| [draw-pixels-direction-is-in-the-image-box.md](odyssey/draw-pixels-direction-is-in-the-image-box.md) | rule | VPro: a DMA glDrawPixels runs from Y1 of its box to Y2; word 7 bit 27 only selects the transform path (videoin was upside down) |
| [screen-tiles.md](odyssey/screen-tiles.md) | design | The fragment pipeline on screen tiles: one command per primitive, its index on every tile it touches, one owner per tile walks, shades and stores in order; bit-exact; Quake replay 86 s (three stages) to 18 s (64-pixel tiles, 16 workers) |
| [texture-upload-words-traced-2026-11-12.md](odyssey/texture-upload-words-traced-2026-11-12.md) | rule | a DMA upload's word 4 can name a field wider than its pixel (sgiquake1 RGBA4/RGB5_A1 levels): the selected level's packing applies; image header codes per GL packed type, bit 10 = swap bytes, 5:6:5 under types 0xa and 0xc; the gamma ramp changes per session, compare unit screenshots under one ramp |
| [quake-gpu-unit-profile-2026-11-07.md](odyssey/quake-gpu-unit-profile-2026-11-07.md) | measure | sgiquake1 keeps a never-clipping user plane on, which sent every triangle to CPU shading (fixed exactly by `user_side`); the raster kernel then went 168 -> 96 VGPRs (one call site per stage, quad exchange, a tap loop that cannot unroll): 12.9 -> 8.2 s; how to measure registers; a destination tile cache in LDS measured slower (ceiling 4%, +17% after its register fixes); per-lane values held across hooks cost VGPRs; coarse list binning: bin 1.07 -> 0.20 s, raster +4% unexplained; binning by edges/spans (VPro and IMPACT): prims per busy tile 10.1 -> 4.9 and 3.6 -> 1.3, bin+raster -13%/-12% (-17% at a pinned GPU clock; unpinned times ran near 1.2 of 2.6 GHz); live sgiquake timedemo on IP28 27 fps, guest-CPU-bound |
| [quake-replay-is-fragment-bound.md](odyssey/quake-replay-is-fragment-bound.md) | measure | Whole Quake replay at 2 workers: ~550 cycles per textured fragment (texture 48%), front end waits most of the run, fences moved onto the ring (no wall change); quads as lanes plus fearless_simd kernels took the full replay from ~193 s to 152 s; unpinned workers on the 2990WX cost 60% more CPU across dies |
| [a-refused-command-store-answers-busy-never-spins.md](odyssey/a-refused-command-store-answers-busy-never-spins.md) | rule | RAD "thread held off" under Quake: the room check counted retired stores while the GFifo head is published lazily, so `write_command` spun on the host with no interrupts; check the ring's own view and answer busy |
| [sharegroup-warning-at-gl-exit-is-normal.md](odyssey/sharegroup-warning-at-gl-exit-is-normal.md) | rule | `odsy: attempted sharegroup operation from unbound gfxp` at GL program exit is normal: a real V10 logs it 57 times when tyrquake quits; only a sign of trouble mid-run or after a teardown |
| [dma-o2p-warning-at-x-start-is-harmless.md](odyssey/dma-o2p-warning-at-x-start-is-harmless.md) | rule | "odsy board 0: dma: o2p:2 csv:0x2" at X start: a swap's softsync during the first DMA, before its mark is written; nothing to fix |
| [packed-dma-texture-uploads-use-write-code.md](odyssey/packed-dma-texture-uploads-use-write-code.md) | rule | VPro direct DMA texture uploads without `DEST_SELECT` (e.g. `GL_RGB5_A1`/`GL_UNSIGNED_SHORT_5_5_5_1`, `fmt 0x80001000`, `ctl 0x320000eb`) decode via `write_form` and pack via `write_codec` (`FIELD_PACKED`); dropping them left ioquake3 baked lightmaps black/corrupted |
| [ioquake3-profile-2026-12-26.md](odyssey/ioquake3-profile-2026-12-26.md) | measure | Live ioquake3 on Octane VPro V12: `step_jit` 10 KiB -> 40 B frame, `CommandFifo` exclusive push & cache-line split, cached `TexSlot` cut wgpu render-thread time 22-29% (16.6 fps, 18.4 fps with `IRIS_JIT_PAGES=16384`); `--raster cpu` (4 threads) is raster-bound at 7.3 fps (800x600) and ~3.7 fps (1280x1024) |
| [a-readback-is-one-gpu-wait-a-picture.md](odyssey/a-readback-is-one-gpu-wait-a-picture.md) | measure | Strips of a glReadPixels are fetched in one GPU wait (79 -> 67 ms a picture); CPU raster is faster still for a program that reads every frame (39.5 ms) |
| [bus-wait-must-check-fifo-slice.md](odyssey/bus-wait-must-check-fifo-slice.md) | rule | `BoardLocks::bus_read` and `bus_write` must check `fifo.pending() \|\| fifo.slice` (in that order) before borrowing `BoardCell`, or a waiting access races with `odyssey-work`'s post-retire `gpu_upload_tick()` and corrupts `GpuRaster` batches/textures; keep `0x120004` non-waiting in `HostInterface` |


## kona/

The InfiniteReality (KONA) graphics pipe's host interface.

| Note | Kind | Title |
|---|---|---|
| [front-end.md](kona/front-end.md) | design | The Host Interface Processor: attach interface, the command queue on `GFifo`, which accesses wait, the job seam to a back end, approximations |
| [token-census.md](kona/token-census.md) | measurement | The token families two recorded streams (the PROM to its graphics menu, IRIX to the 4Dwm desktop) send, how far a replay into `NullBackend` stays exact, and the selectors QEMU's decoder leaves unresolved |
| [what-a-video-effects-program-needs-probed-live.md](kona/what-a-video-effects-program-needs-probed-live.md) | history | Vertex arrays, copies into a texture, share groups, a read drawable and pbuffers on a live Onyx 3000 guest: what failed, what the guest sends for each, and the results after the fixes |
| [tile-scheduled-flag-needs-seqcst.md](kona/tile-scheduled-flag-needs-seqcst.md) | rule | The tile scheduler's `tail`/`scheduled` hand-off is a store-buffering pair: SeqCst on all four accesses, or a job is never run and `submit`/`drain` spin forever |

## hostgl/

Host GL pass-through for guest GL programs (`iris-hostgl`).

| Note | Kind | Title |
|---|---|---|
| [host-calls-hold-the-cpu-thread.md](hostgl/host-calls-hold-the-cpu-thread.md) | rule | Host calls hold the CPU thread: long work goes to the GL thread |
| [linux-egl-and-mesa.md](hostgl/linux-egl-and-mesa.md) | rule | Host GL on Linux: EGL, glvnd and Mesa |
| [host-services-for-every-machine.md](hostgl/host-services-for-every-machine.md) | rule | Host-call services are registered for every machine in `workstation::build_machine`, not only in `Machine::new` |

## gui/

`iris-gui` and the standalone window: threading, input capture, keyboards, platform crashes.

| Note | Kind | Title |
|---|---|---|
| [screen-follows-the-board.md](gui/screen-follows-the-board.md) | design | The board's `Screen` grows to its mode (`fit`/`set_size`, never shrinks, up to 8192); read and write it with `screen.stride()`; Newport/IMPACT still write rows of 2048 (asserted); VPro's 2560x2048 limits and the snapshot marks conversion |
| [a-restore-waits-through-the-start-questions.md](gui/a-restore-waits-through-the-start-questions.md) | rule | Restoring a stopped machine survives the questions Power On stops for (convert a slow CHD, missing disks, grant); it used to boot fresh |
| [01-overview.md](gui/01-overview.md) | design | iris-gui — overview |
| [toolbar-menu-button-hides-its-first-entry.md](gui/toolbar-menu-button-hides-its-first-entry.md) | rule | AppKit: `NSMenuToolbarItem` hides the first entry of a menu filled as it opens; unhide after filling |
| [debug-builds-never-start-the-cpu.md](gui/debug-builds-never-start-the-cpu.md) | rule | Debug front-end builds park the CPU at reset; `start` on the monitor |
| [a-sleeping-shell-needs-a-timed-tick-for-autosave.md](gui/a-sleeping-shell-needs-a-timed-tick-for-autosave.md) | rule | Shells that tick only on wakes must schedule a tick at `autosave_due_in()` |
| [gtk4-has-no-pointer-lock-capture-goes-below-it.md](gui/gtk4-has-no-pointer-lock-capture-goes-below-it.md) | rule | GDK 4 has no grab, lock, confine or warp, so the Linux shell captures below it: Wayland pointer constraints plus a relative pointer on GDK's own connection, or a confining `XGrabPointer` with a warp back to the middle |
| [gtk4-has-no-pointer-lock-use-follow-mode.md](gui/gtk4-has-no-pointer-lock-use-follow-mode.md) | history | Superseded: said the Linux shell must use Follow mode, which left Capture (the default) with no working mouse |
| [a-settings-field-kind-reaches-three-renderers.md](gui/a-settings-field-kind-reaches-three-renderers.md) | rule | A new `FieldKind` needs an arm in the AppKit, GTK and Win32 renderers and nowhere else; it reports through the four `Value` variants, and `FieldKind::Action` replaces per-section button hacks |
| [adw-dialog-size-comes-from-the-content-not-a-preferences-page.md](gui/adw-dialog-size-comes-from-the-content-not-a-preferences-page.md) | rule | `AdwDialog` content-width/height default to -1 (the content's own size); the scroller must propagate its natural height and an `AdwPreferencesPage` hides it, and a homogeneous `GtkStack` gives the tallest step's size for free |
| [drive-the-gtk-shell-and-screenshot-it.md](gui/drive-the-gtk-shell-and-screenshot-it.md) | howto | Driving `iris-gtk` with `IRIS_GTK_SCRIPT`, and the window painting itself into a PNG through its own GSK renderer (Wayland cannot grab another process's window) |
| [linux-packages-carry-the-gtk-app.md](gui/linux-packages-carry-the-gtk-app.md) | rule | The Linux deb/rpm/pkg/AppImage ship `iris-gtk` under the old names; the `target/release/` asset prefix is magic, `cargo generate-rpm -p` takes a directory, and quick-sharun skips Adwaita |
| [drive-the-win32-shell-and-screenshot-it.md](gui/drive-the-win32-shell-and-screenshot-it.md) | howto | Driving `iris-win32` with `IRIS_WIN32_SCRIPT` on a scratch library (`IRIS_GUI_DATA_DIR`), and `PrintWindow` screenshots of its Direct2D windows |
| [drive-the-android-shell-on-an-emulator.md](gui/drive-the-android-shell-on-an-emulator.md) | howto | Drive the Android shell in an emulator (taps by label, pinch, folding, release build), and what has never been run |
| [disk-browser-xfs-log-replay.md](gui/disk-browser-xfs-log-replay.md) | rule | Disk browser: XFS opens read-only until Edit Anyway; fs-xfs 0.2 cannot see an unreplayed log |
| [fs-xfs-deletes-leave-freed-inodes-half-cleared.md](gui/fs-xfs-deletes-leave-freed-inodes-half-cleared.md) | open | fs-xfs 0.2.3: a deleted file's inode keeps nlink/nblocks, and its log replay miscounts sb_fdblocks; how to check XFS edits with xfs_check against a baseline |
| [disk-core-create-modes-carry-the-file-type.md](gui/disk-core-create-modes-carry-the-file-type.md) | rule | Disk browser: `create_file`/`create_directory` modes must include S_IFREG/S_IFDIR |
| [cdrom-hot-insert-remount.md](gui/cdrom-hot-insert-remount.md) | rule | GUI CD-ROM insert must hot-load + remount /CDROM |
| [cmd-q-bypasses-close-intercept-fold-on-poweroff.md](gui/cmd-q-bypasses-close-intercept-fold-on-poweroff.md) | rule | macOS Cmd+Q bypasses the close-intercept — fold CHD overlays on power-off, not just quit |
| [cycles-ptr-must-be-cleared-before-dropping-the-machine.md](gui/cycles-ptr-must-be-cleared-before-dropping-the-machine.md) | rule | iris-gui: clear the cached `CyclesPtr` before dropping the Machine |
| [summary-and-disk-preflight-live-in-summary-rs.md](gui/summary-and-disk-preflight-live-in-summary-rs.md) | rule | iris-gui summary and missing-disk preflight are per-profile, in `summary.rs` |
| [removed-config-keys-must-be-folded-not-deleted.md](gui/removed-config-keys-must-be-folded-not-deleted.md) | rule | Retired MachineConfig keys: keep + fold in `fold_deprecated`, or old gui.json locks the GUI |
| [json-null-cannot-reach-a-toml-table.md](gui/json-null-cannot-reach-a-toml-table.md) | rule | A legacy key typed `toml::Table` rejects the JSON `null` an older gui.json wrote for `None` (`size_mb`), locking every front end; the lenient legacy reader (null-stripping, per-machine quarantine, last-resort key drop), the literal-text fixture corpus, and `tools/config-compat.py` |
| [egui-default-font-glyph-coverage-avoid-tofu.md](gui/egui-default-font-glyph-coverage-avoid-tofu.md) | rule | egui default fonts: which glyphs render, which are tofu |
| [gfxdisplay-is-generic-new-boards-need-no-gui-wiring.md](gui/gfxdisplay-is-generic-new-boards-need-no-gui-wiring.md) | design | A new graphics board needs no `iris-gui` capture wiring |
| [gui-frame-sink-carries-only-the-damaged-band.md](gui/gui-frame-sink-carries-only-the-damaged-band.md) | rule | iris-gui's frame sink carries only the damaged band — screenshots and VNC read `screen.rgba`, never the sink |
| [gui-owns-the-winit-event-loop.md](gui/gui-owns-the-winit-event-loop.md) | rule | iris-gui must not create a `winit::EventLoop` — eframe owns the process's one, which is why `IRIS_GUI_GL` always fell back |
| [gl-teardown-must-run-on-the-refresh-thread.md](gui/gl-teardown-must-run-on-the-refresh-thread.md) | rule | GL teardown must run on the REX3-Refresh thread |
| [gui_mouse_integration.md](gui/gui_mouse_integration.md) | design | GUI mouse integration — current approach, and the classic-Mac absolute-mouse pattern |
| [gui-reads-configs-through-core-parse.md](gui/gui-reads-configs-through-core-parse.md) | rule | iris-gui must read configs with `machines::parse` (`from_toml_str` + `fold_cards`) and write them with `MachineConfig::to_toml(Dump::Full)`, or automatic thread counts, unset banks and older card flags are lost |
| [gui-disks-and-cards-are-devices-by-slot.md](gui/gui-disks-and-cards-are-devices-by-slot.md) | rule | Disks and cards are `[[devices]]` keyed by `scsi_slot`; use `disk`/`set_disk`/`disks()`; the folded card flags (`ultra64.enabled`, ...) compile but are dead |
| [i18n-catalog-gotchas.md](gui/i18n-catalog-gotchas.md) | rule | GUI text catalogs (i18n) gotchas |
| [keyboard-capture-egui-steals-tab-arrows-esc-and-ctrl-cxv.md](gui/keyboard-capture-egui-steals-tab-arrows-esc-and-ctrl-cxv.md) | rule | Keyboard capture: egui steals Tab/arrows/Esc, and egui-winit eats Ctrl+C/X/V |
| [keyboard-layout-send-physical-keys-not-logical.md](gui/keyboard-layout-send-physical-keys-not-logical.md) | rule | Non-US keyboard layouts: send physical key positions, never logical keys |
| [profile-menus-must-use-core-hardware-tables.md](gui/profile-menus-must-use-core-hardware-tables.md) | rule | GUI profile menus, NVRAM, console routing and backing-file paths must follow the selected platform |
| [machine-profile-vs-guest-ip22.md](gui/machine-profile-vs-guest-ip22.md) | design | Machine profile vs guest "IP22" in Software Manager |
| [windows-silent-exit-0xc000041d.md](gui/windows-silent-exit-0xc000041d.md) | rule | Windows: CLI vanishes with exit 0xC000041D and no message |
| [winit-window-calls-must-be-on-event-thread.md](gui/winit-window-calls-must-be-on-event-thread.md) | rule | Window methods must only be called on the event-loop thread (Windows crash) |
| [wgpu-raster-needs-egl-not-glx.md](gui/wgpu-raster-needs-egl-not-glx.md) | rule | `--raster wgpu` panics in `eglMakeCurrent` (BadAccess) unless the window's GL is EGL, not GLX |
| [rfd-linux-dlopens-libdbus-bundle-it-in-the-appimage.md](gui/rfd-linux-dlopens-libdbus-bundle-it-in-the-appimage.md) | rule | rfd on Linux dlopens libdbus: bundle it in the AppImage, and detect "no picker" from rfd's log |
| [gtk-context-menus-unparent-after-the-action.md](gui/gtk-context-menus-unparent-after-the-action.md) | rule | GTK runs a menu item's action after `closed`: unparent the popover from an idle callback, and never parent it to a ListBox |

## vnc/

The VNC server, the host input layer (`screen`/`ptr`/`key`) and pointer steering.

| Note | Kind | Title |
|---|---|---|
| [synthetic-text-uses-us-key-mapping.md](vnc/synthetic-text-uses-us-key-mapping.md) | rule | Synthetic US text uses ANSI key mapping without changing physical ISO/JIS keyboard mapping |
| [pointer-steering-and-hotspots.md](vnc/pointer-steering-and-hotspots.md) | design | Steering the relative mouse by the hardware cursor: X's acceleration curve, hotspots from corner pinning, busy guests |
| [frame-capture-and-damage.md](vnc/frame-capture-and-damage.md) | design | What VNC reads (rgba + frame_seq), which boards keep rgba current themselves, Newport capture and forced SW compositor, tile damage |

## macos/

Mac App Store and sandbox constraints.

| Note | Kind | Title |
|---|---|---|
| [appstore-private-api.md](macos/appstore-private-api.md) | rule | Mac App Store rejects winit's private SkyLight blur API (`CGSSetWindowBackgroundBlurRadius`) |
| [mac-build-numbers-must-beat-every-upload.md](macos/mac-build-numbers-must-beat-every-upload.md) | rule | App Store version stays fixed per release (one Beta App Review) and date-shaped above the approved `20260824.1231`, with `2.0` as the name; the Mac build number is `20261129.<run>` because it must beat every earlier upload |
| [app-nap-throttles-background-work.md](macos/app-nap-throttles-background-work.md) | rule | App Nap halves a machine's speed once its window is covered, unless the program holds a latency-critical NSProcessInfo activity (`[perf] full_speed_hidden`, off by default for heat and battery); disk work needs one too, an ordinary one |
| [split-view-controller-and-window-size-gotchas.md](macos/split-view-controller-and-window-size-gotchas.md) | rule | Under NSSplitViewController page constraints above 500 grow the window; the split autosave restores a stale collapse; full screen takes the sidebar out of the split (AppKit reveals a collapsed one and narrows the display) and pins the display to the pane's edges; a wizard is measured per step with `fittingSize` and pins its buttons to the bottom; the display refits from its clip view; debug builds wait for the monitor's `start` |
| [ppmem-shm-open-is-refused-in-the-app-sandbox.md](macos/ppmem-shm-open-is-refused-in-the-app-sandbox.md) | rule | The App Sandbox refuses ppmem's POSIX shm_open; macOS falls back to Mach memory entries (`IRIS_MEM_PPMEM_BACKEND=mach` to test) |
| [core-on-ios.md](macos/core-on-ios.md) | rule | The core and the iPad and iPhone shell on iOS: what is left out or replaced, what the iPhone layout needed, how to build, drive the shell headless in a simulator (and why screenshots fail there), and why a simulator run does not prove a device works |
| [chd-fold-needs-folder-grant-not-file-grant.md](macos/chd-fold-needs-folder-grant-not-file-grant.md) | rule | macOS App Sandbox: the CHD on-exit fold needs a *folder* grant, not a file grant |
| [test-the-app-sandbox-locally-without-the-app-store.md](macos/test-the-app-sandbox-locally-without-the-app-store.md) | howto | Test the macOS App Sandbox locally — no App Store round-trip needed |
| [drive-the-appkit-shell-with-the-screen-locked.md](macos/drive-the-appkit-shell-with-the-screen-locked.md) | howto | Script steps, scripted prompt answers and window captures for the AppKit shell; what stalls a script |
| [winit-030-window-handle-main-thread-only.md](macos/winit-030-window-handle-main-thread-only.md) | rule | winit 0.30 macOS: window_handle() only works on the main thread |
| [uikit-refuses-to-present-on-a-moving-sheet.md](macos/uikit-refuses-to-present-on-a-moving-sheet.md) | rule | iPad: UIKit drops a sheet presented on one still sliding in or out, and the shell then thought it open; `ui::present` waits, `ui::dismiss` withdraws a waiting one |
| [one-serial-port-is-for-midi.md](macos/one-serial-port-is-for-midi.md) | design | One serial port is for MIDI, the others stay with the network; In and Out are chosen apart, because few Mac MIDI names are both and a bus echoes |
| [coremidi-needs-a-run-loop-thread.md](macos/coremidi-needs-a-run-loop-thread.md) | rule | CoreMIDI finds devices that come later only if the process's first client was made on a thread with a run loop |
| [frame-length-waits-end-late.md](macos/frame-length-waits-end-late.md) | rule | On macOS a timed park of a frame ends about 3.6 ms late, so the refresh ran at 52 Hz; beside busy programs the timer thread came up to 10 ms late, and the sound broke up. A thread that keeps a schedule calls `thread_affinity::keep_time` (time-constraint policy; a QoS class does not help) |
| [a-yield-gives-the-priority-away.md](macos/a-yield-gives-the-priority-away.md) | rule | macOS's `sched_yield` drops a thread to priority 0 for up to 10 ms, in every contended lock too; what the picture or a deadline waits for parks, naps or spins instead |
| [syphon-needs-the-main-run-loop.md](macos/syphon-needs-the-main-run-loop.md) | design | `iris-syphon` compiles Syphon's core alone and fills the IOSurfaces itself; servers are only discovered while the main thread's run loop runs, so examples test it and unit tests cannot; row 0 is the bottom |
| [other-programs-starve-the-guest.md](macos/other-programs-starve-the-guest.md) | measure | Busy programs beside IRIS cut a guest from 29 to 5 fps with 1.5 s stops; the CPU, drawing and timer threads now ask for priority (`favour`). macOS grants it only to a program started as an app |

## snapshot/

Snapshots, `iris-ci`, scratch volumes, round-trip tests.

| Note | Kind | Title |
|---|---|---|
| [ci-mode-overlay-is-in-the-temporary-directory.md](snapshot/ci-mode-overlay-is-in-the-temporary-directory.md) | howto | CI mode overlay path is $TMPDIR/iris-ci-PID-START-scsiID.overlay |
| [iris-ci-is-the-canonical-ci-socket-interface.md](snapshot/iris-ci-is-the-canonical-ci-socket-interface.md) | howto | iris-ci is the canonical CI socket interface |
| [l1d-tag-must-match-the-cache-line-layout.md](snapshot/l1d-tag-must-match-the-cache-line-layout.md) | rule | L1D cache tag must match one manual layout, not two |
| [machine-pointer-holders-must-share-the-drop-slot.md](snapshot/machine-pointer-holders-must-share-the-drop-slot.md) | rule | Raw `*mut Machine` holders must share the slot that Drop nulls |
| [per-device-saveloadsave-round-trip-is-the-regression-net.md](snapshot/per-device-saveloadsave-round-trip-is-the-regression-net.md) | rule | Per-device save→load→save round-trip is the regression net |
| [a-chd-disk-is-recorded-by-its-logical-size.md](snapshot/a-chd-disk-is-recorded-by-its-logical-size.md) | rule | A snapshot records a CHD's logical size: an uncompressed CHD's file grows as writes append hunks, so states saved on one stopped loading |
| [shared-save-load-and-rollback.md](snapshot/shared-save-load-and-rollback.md) | design | One snapshot save, load, CI restore and rollback for every machine: machines supply six `Workstation` hooks and the shared code does the rest; what stays per machine, risks to schema 11 |
| [sn-machine-snapshots.md](snapshot/sn-machine-snapshots.md) | design | SN machine snapshots: the `board` state and three memory lists, NodeSnapshot/IoSnapshot, lists joined across nodes, what refuses (IR pipes, PROM cache phase, IP35 presence join, USB), the deskside and IP35 parts, NAT forgets the guest MAC after save/load (open), test gotchas (idle save leaves the clock stopped), next stages |
| [scratch-scsi-volume-sgi-vh-layout-and-irix-raw-device-gotchas.md](snapshot/scratch-scsi-volume-sgi-vh-layout-and-irix-raw-device-gotchas.md) | howto | Scratch SCSI volume - SGI VH layout and IRIX raw-device gotchas |
| [snapshot-manifest-format-snapshottoml-schema-version1.md](snapshot/snapshot-manifest-format-snapshottoml-schema-version1.md) | history | Snapshot manifest format (snapshot.toml schema_version=1) |
| [snapshot-v2-device-state-is-postcard-encoded-binvalue-bin.md](snapshot/snapshot-v2-device-state-is-postcard-encoded-binvalue-bin.md) | design | Snapshot v2 device state is postcard-encoded BinValue *.bin |

## perf/

Host performance: idle parking, thread parking, GFIFO, benchmarks.

| Note | Kind | Title |
|---|---|---|
| [a-by-value-rex3context-costs-every-caller-a-megabyte-frame.md](perf/a-by-value-rex3context-costs-every-caller-a-megabyte-frame.md) | rule | Copying `Rex3Context` (1 MiB HostRW inline) by value gave every inlining caller a 1 MiB stack-probed frame: a third of the GPU raster thread per GO; keep such copies `#[inline(never)]`, with an objdump check |
| [newport-gpu-raster-is-bound-by-per-go-cost.md](perf/newport-gpu-raster-is-bound-by-per-go-cost.md) | measure | Newport GPU raster on GL demos: the per-GO CPU cost (clock reads, locks, 1024-slot batches, a Vec per span) bound it, not the 256-byte state upload; then the per-pixel shade DDA (now closed form; COLORRED carries junk in bits 20-30); replay A/B numbers and how to measure |
| [gfifo-consumer-that-catches-up-slows-the-producer.md](perf/gfifo-consumer-that-catches-up-slows-the-producer.md) | rule | A GFIFO consumer that keeps pace makes every push a cache-line transfer; the Newport processor lingers (256 entries / 20 us) before going idle |
| [const-key-kernels-need-no-closures.md](perf/const-key-kernels-need-no-closures.md) | rule | Kernels specialised by inlining a `const` key: a closure on the pixel path may stay out of line, and then runs with the key not constant (CRIME built-in kernels: 31% of cycles); use `#[inline(always)]` functions, no `from_fn`/`map` closures |
| [crime-re-false-sharing-and-dies.md](perf/crime-re-false-sharing-and-dies.md) | rule | CRIME RE: register mutex padded off the CPU store path's lines (desktop replay 2x); more than 3 threads slower on the 2990WX unless kept on one CCX |
| [decode-cache-conflicts-vary-by-boot.md](perf/decode-cache-conflicts-vary-by-boot.md) | measure | The shadow cache's 64-page decode cache conflicts differently on every boot: up to 25% interpreter variance per boot, gone with 256 pages; compare builds over several boots |
| [bench-first-numbers.md](perf/bench-first-numbers.md) | history | First benchmark matrix — 2026-08-21 |
| [chd-codecs-compressed-disks-sync-on-every-stop.md](perf/chd-codecs-compressed-disks-sync-on-every-stop.md) | measure | A compressed CHD rebuilds the whole disk on every stop (lzma 143 s, zstd ~110 s for a 4.3 GB IRIX disk); uncompressed never syncs and boots fastest |
| [guest-compiler-changes-the-benchmark.md](perf/guest-compiler-changes-the-benchmark.md) | measure | The guest compiler is part of the benchmark: GCC 14.2 against 16.2.1 changes Dhrystone and rotate90 by 37% in guest instructions, and the pin that fixes it |
| [gfifo-backend-experiment.md](perf/gfifo-backend-experiment.md) | history | GFIFO backend: swappable ring for benchmarking — 2026-09-14 |
| [gui-idle-refresh.md](perf/gui-idle-refresh.md) | rule | Status-bar-only heartbeat refresh skips the compose and (in iris-gui) publishes nothing; iris-gui uploads only the damaged scanlines |
| [hal2-pump-thread.md](perf/hal2-pump-thread.md) | rule | HAL2 dedicated pump thread — reverted, do not reintroduce as-is |
| [hardware-profiles.md](perf/hardware-profiles.md) | design | Hardware profiles vs MAME (Phase 3) |
| [hot-path-inlining-must-be-explicit.md](perf/hot-path-inlining-must-be-explicit.md) | rule | Hot-path inlining must be stated, not left to the inliner |
| [little-endian-code-stays-out-of-the-hot-text.md](perf/little-endian-code-stays-out-of-the-hot-text.md) | rule | A second byte order must leave the big-endian step and handlers as they were |
| [idle-park-smp-run-queue-polling.md](perf/idle-park-smp-run-queue-polling.md) | rule | SMP idle parking: idle IRIX CPUs poll run queues without an IPI and stop their clocks; every park slice ends to poll, a CPU that ran a device/IPI handler or work kicks the others to poll when the handler ends (not on its own CP0 scheduling tick, but on a fast timer's: IRIX's sound thread hangs on one) so all-idle parks last 10 ms, only the newest batch's samples decide a re-park, a CPU parks only in a loop another idle CPU shares, and under jitv2 a probe run of interpreted batches finds the idle loop and learns its (PC, return address) exit signature |
| [idle-pause-masked-interrupt-must-wake.md](perf/idle-pause-masked-interrupt-must-wake.md) | rule | idle-pause: a masked interrupt must end the park too |
| [idle-park-uniprocessor-scan-is-not-idle.md](perf/idle-park-uniprocessor-scan-is-not-idle.md) | rule | One CPU: a kernel symbol scan looks idle; park only a loop whose s0-s7 repeat (Octane boot/shutdown crawl at 2 MIPS) |
| [idle-pause-uniprocessor-park-must-end.md](perf/idle-pause-uniprocessor-park-must-end.md) | rule | idle-pause: a uniprocessor park must end on a time bound, not only on a line |
| [idle-pause-must-not-park-with-interrupts-masked.md](perf/idle-pause-must-not-park-with-interrupts-masked.md) | rule | The idle-park heuristic must not park when Status.IM is zero |
| [idle-pause-wake-the-parked-cpu.md](perf/idle-pause-wake-the-parked-cpu.md) | rule | idle-pause: an interrupt must unpark the CPU thread, not wait for the slice |
| [idle-pause-work.md](perf/idle-pause-work.md) | history | Idle-pause work — findings & handoff |
| [idle-poll-backoffs-for-small-hosts.md](perf/idle-poll-backoffs-for-small-hosts.md) | rule | Idle poll backoffs: sleeps in milliseconds, not microseconds |
| [pdma-bulk-and-small-host-graphics-threads.md](perf/pdma-bulk-and-small-host-graphics-threads.md) | rule | HPC3 PDMA moves descriptor runs in one bus copy, not a locked byte at a time (WD33C93A, SEEQ); a short bulk read is the dry point; unset graphics thread counts shed a worker on hosts with at most four usable CPUs |
| [gfx-impact-vpro-raster-opts.md](perf/gfx-impact-vpro-raster-opts.md) | measure | IMPACT interpreter fills store row runs (34 -> ~800 Mpix/s) and its triangle loop steps planes instead of multiplying; VPro walk steps edges, skips a provable owned() test, pairs replaced stores, hoists texture wrap dispatch, and parks instead of yield-spinning for tile room; 2027-01-01: VPro's X copies by rows and fills of any field in one word (scroll 0.8-0.9 to 0.63-0.70 s), and the same per-pixel copies read in IMPACT, Newport and GR2, unmeasured |
| [mgras-jit-fills-and-texture.md](perf/mgras-jit-fills-and-texture.md) | measure | Row-run fills beat the gr4 JIT's per-pixel fill (fill_span runs first, deep36 included); JIT triangle/gl_line step plane accumulators; interpreter texel fetch loads whole TRAM cells once and TEXMODE1/TXENV ride in Sampler (-19% textured) |
| [o2-crime-texture-and-wait.md](perf/o2-crime-texture-and-wait.md) | measure | O2 interpreter texture: pow2 wrap masks instead of rem_euclid divisions, one aligned load per texel, reciprocal-estimate tex_coord (-15% textured); raster thread parks instead of yield-spinning for bin room; GBE scan-out was already memoised; plane-stepping the interpreter triangle measured neutral and was reverted |
| [o2-crime-row-transfers.md](perf/o2-crime-row-transfers.md) | measure | CRIME transfers between tiled and linear buffers by runs of words, about 25 times faster than per pixel; since 2027-01-01 also copies between tiled buffers (the X server's scrolls, 17.6 to 0.42 ns a pixel, through the logic op and one byte lane) and stippled text spans; what IRIX's desktop sends, by count |
| [thread-waits-park-on-small-hosts.md](perf/thread-waits-park-on-small-hosts.md) | rule | Producer waits (KONA hip, Newport processor backstop) park after spin+yield instead of yield-spinning on the cores their workers need; the 2ms Newport backstop stays only while a wgpu batch ages; audited already-right waits (GR2/MGRAS/Odyssey/CRIME/SCSI/NIC/jit-compile) |
| [wake-a-worker-only-when-those-awake-fall-behind.md](perf/wake-a-worker-only-when-those-awake-fall-behind.md) | rule | A drawing pool (VPro tiles, CRIME bins) wakes a worker only when the threads awake have more than four pieces each: a wake-up per tile made six VPro workers four times slower than two on small primitives; CRIME's idle workers kept two cores busy looking |
| [display-heartbeat-and-bar-costs.md](perf/display-heartbeat-and-bar-costs.md) | rule | The wgpu presenter takes an `unchanged` signal and skips the frame upload/unpack on a heartbeat (as GL already did); the refresh thread draws the status bar only when a renderer shows it, the bar allocates nothing (8.9 -> 5.0 us on an i3), and screenshots copy only the rows they save; GR2's xmap-index compositor measured slower and was dropped, MGRAS engine counts stay un-capped by host (snapshots record them) |
| [memory-measurements-2026-12.md](perf/memory-measurements-2026-12.md) | measure | PpMemory block ops are memcpy-class (16-32 GB/s, bench_block guard); shadow vs full interpreter re-measured (full keeps aggregate+median, auto stays full); vmap/dispatch/scalar paths already minimal |
| [llsc-fallback-reload-and-translate.md](perf/llsc-fallback-reload-and-translate.md) | rule | jitv2 fallback heads reload only the GPR they wrote (`ll`/`sc`, `mfc0` write `rt`; other admitted COP0/cache words write none) and an aligned uniprocessor SC translates once: sys/llsc −7.6% by iris-bench ab; hit-CACHE fallback heads and SCHED_IDLE compile workers measured no/gain-negative and were dropped |
| [multicore-pool-sizing-and-thp.md](perf/multicore-pool-sizing-and-thp.md) | rule | Above the worker cap the jitv2 pool runs at the cap whatever the guest size (a 1-CPU guest on a big host was idling it through compile-bound boot; small hosts keep the guest-tied size, extra workers measured slower there); ppmem windows get MADV_HUGEPAGE on Linux (mem/latency_dram −6.0% by ab, verified engaged in smaps); tcmalloc measured no effect |
| [positioned-io-and-chd-reads.md](perf/positioned-io-and-chd-reads.md) | rule | Raw/COW-base disk transfers use positioned IO (`read_exact_at`/`write_all_at`, one syscall; ~743 vs ~840 ns/op measured), CHD reads fill the caller's buffer directly (no alloc+memset+second copy), and the AIC7880/ISP1040/ISP2200 gathers DMA straight into the reserved payload instead of a per-segment scratch Vec |
| [positioned-io-and-chd-reads.md](perf/positioned-io-and-chd-reads.md) | rule | Raw/COW-base disk transfers use positioned IO (`read_exact_at`/`write_all_at`, one syscall; ~743 vs ~840 ns/op measured), hard-disk CHD reads fill the caller's buffer directly (no alloc+memset+second copy; gain not measured on a CHD), and the AIC7880/ISP1040/ISP2200 gathers DMA straight into the reserved payload instead of a per-segment scratch Vec (the zero-fill stays); the helpers retry `Interrupted` |
| [simd-audit-2026-12.md](perf/simd-audit-2026-12.md) | measure | Odyssey row fills are slice stores (Clear 109 -> 215 Mpix/s; arms keyed on field position in word); texture filter blend and identity-gamma compose measured not-worth-it (autovec / never fires); gathers don't pay on this core class |
| [resampler-fir-accumulators.md](perf/resampler-fir-accumulators.md) | rule | iris-audio's rate converter runs four FIR partial sums (one dependent add chain was latency-bound; output no longer bit-identical, test with tolerances), copies coefficients at exact phases instead of interpolating, and wraps its history without a modulo: ~70 -> ~61 ns/output frame stereo 44.1k->48k on an i3; HAL2 bulk reads weighed and skipped (PBUS width-16 packed layout) |
| [phase3-platform.md](perf/phase3-platform.md) | design | Phase 3 platform notes |
| [rex3-dirty-uploads-cut-presentation-traffic.md](perf/rex3-dirty-uploads-cut-presentation-traffic.md) | measure | REX3 dirty uploads cut source-plane presentation traffic |
| [rex3-processor-must-park-when-idle.md](perf/rex3-processor-must-park-when-idle.md) | rule | The REX3-Processor thread must park when the gfifo is idle |
| [shadow-cache-r4400-r5000.md](perf/shadow-cache-r4400-r5000.md) | design | Shadow cache for R4400/R5000: what it is for, what it costs |
| [window-presents-only-what-changed.md](perf/window-presents-only-what-changed.md) | rule | The window presents only what changed: an unchanged picture is not uploaded or composed again, the mip chain is rebuilt only when the picture changes and only when the window minifies it, and IMPACT's mark test walks the VC3 window-ID runs |
| [windows-timer-waits-round-to-the-system-tick.md](perf/windows-timer-waits-round-to-the-system-tick.md) | rule | On Windows a timed park rounds up to the 15.6 ms system tick (the guest clock ran at 64-80 Hz, glquake looked hung after a timedemo); the hptimer waits on a high-resolution waitable timer, plans around its 0.5 ms grid, and raises the process timer resolution; never pace below the tick with park_timeout or wait_timeout |

## testing/

Test harnesses: cpu-tests and bench, JIT equivalence tests, CI flakiness, disk hygiene, real-hardware runs. How to run the suites and what CI does with them: [TESTING.md](../TESTING.md).

| Note | Kind | Title |
|---|---|---|
| [o2-image-sweep-against-the-real-o2.md](testing/o2-image-sweep-against-the-real-o2.md) | howto | Comparing the emulated O2 with the real one (192.168.86.5): NAS relay, imgsweep.sh/imgsweep-compare.sh, lodtest, cidtest.sh with xcover, irix-sh background-job gotcha |
| [count-deadline-starts-at-a-count-write.md](testing/count-deadline-starts-at-a-count-write.md) | rule | Host-timed Count tests: read `Instant::now()`, then write Count, then Compare; `count_now` repeats a stale Count until the next instruction |
| [cpu-tests-must-not-depend-on-code-size.md](testing/cpu-tests-must-not-depend-on-code-size.md) | rule | cpu-tests: a moved stack broke `index_tag_rt` (discarded dirty lines) and `load_miss_third` (a silent Virtual Coherency exception); clean lines first, keep VA[14:12] |
| [cpu-tests-make-dry-run-is-a-fork-bomb.md](testing/cpu-tests-make-dry-run-is-a-fork-bomb.md) | rule | `make -n` in cpu-tests recurses without end: 11k processes and an OOM |
| [ci-irix53-disk.md](testing/ci-irix53-disk.md) | howto | The boot test's stock IRIX 5.3 disk: its pinned URL and checksum, how it was built, and how to rotate it |
| [ci-unattended-irix-boot.md](testing/ci-unattended-irix-boot.md) | howto | Unattended IRIX boot under `--ci`: seed NVRAM first, and what the boot test needs from the disk |
| [arcs-console-from-bare-metal.md](testing/arcs-console-from-bare-metal.md) | howto | Calling ARCS firmware from the bare-metal harness |
| [bare-metal-harness-platform-assumptions.md](testing/bare-metal-harness-platform-assumptions.md) | howto | What the bare-metal suites assume about the machine |
| [benchmark-suite-gotchas.md](testing/benchmark-suite-gotchas.md) | howto | Writing benchmark kernels for `bench/` — things that bit |
| [cpu-tests-known-failure-baseline.md](testing/cpu-tests-known-failure-baseline.md) | howto | cpu-tests: the known-failure baseline, judged by test name under `cargo test`, and how to use it |
| [cpu-tests-scorecard-drift.md](testing/cpu-tests-scorecard-drift.md) | history | The cpu-tests scorecard in README.md is stale |
| [device-tests-must-free-their-boards.md](testing/device-tests-must-free-their-boards.md) | rule | Device tests must free their boards (`TestBoard`), not `Box::leak` them |
| [device-write-must-honour-bus-busy.md](testing/device-write-must-honour-bus-busy.md) | rule | Test harnesses calling `write32` on a device must honour `BUS_BUSY` — 2026-09-15 |
| [disk-image-hygiene.md](testing/disk-image-hygiene.md) | howto | Disk Image Hygiene Rules |
| [embedding-the-emulator-in-process.md](testing/embedding-the-emulator-in-process.md) | design | Running a bare-metal image inside the host process |
| [equiv-test-caller-must-preserve-ra.md](testing/equiv-test-caller-must-preserve-ra.md) | rule | A synthetic call chain must preserve `ra`, or it never returns |
| [equiv-test-install-jit-hooks-unconditionally.md](testing/equiv-test-install-jit-hooks-unconditionally.md) | rule | `run_multipage` must install JIT hooks on the interpreter arm too |
| [equiv-test-isa-level-must-match-jit.md](testing/equiv-test-isa-level-must-match-jit.md) | rule | `equiv_test`'s reference interpreter must sit at the JIT's ISA level |
| [fetchverify-stale-code-detector.md](testing/fetchverify-stale-code-detector.md) | design | `fetchverify`: catching stale code that lockstep cannot see |
| [installed-probe-test-is-load-flaky.md](testing/installed-probe-test-is-load-flaky.md) | history | `installed_probe_round_trips_to_the_compile_side` is load-flaky |
| [macos-utility-priority-slows-guest-disks.md](testing/macos-utility-priority-slows-guest-disks.md) | rule | `taskpolicy -c utility` on a test machine lowers its disk tier: X took 30-40 s to start; use `nice` alone |
| [loading-code-before-post-ram-is-unmapped.md](testing/loading-code-before-post-ram-is-unmapped.md) | rule | Loading code before POST: RAM is unmapped, and the write is silent |
| [piglit-on-irix.md](testing/piglit-on-irix.md) | howto | piglit's IRIX branch against IRIS: the board lists, moving files in and out of guests and real machines, comparing emulated and real VPro runs |
| [running-cpu-tests-on-real-hardware.md](testing/running-cpu-tests-on-real-hardware.md) | howto | Running cpu-tests on a real SGI Indy |
| [scc-serial-output-from-bare-metal-code.md](testing/scc-serial-output-from-bare-metal-code.md) | rule | Getting serial output out of bare-metal guest code |
| [sgi-volume-directory-layout-verified-on-real-media.md](testing/sgi-volume-directory-layout-verified-on-real-media.md) | rule | SGI volume directory: layout verified against real media |
| [silent-app-quit-debug.md](testing/silent-app-quit-debug.md) | howto | Silent IRIX app quit — debug capture checklist |
| [one-syphon-name-per-test-machine.md](testing/one-syphon-name-per-test-machine.md) | rule | Two machines of one build publish the same Syphon name: a frame counter watches the wrong one. A hard link per machine gives each its own |

## irix/

Running IRIX as a guest: install, network setup, shell quirks, X defaults.

| Note | Kind | Title |
|---|---|---|
| [irix-405h-needs-gio-timeouts-off.md](irix/irix-405h-needs-gio-timeouts-off.md) | rule | IRIX 4.0.5H probes the empty second GR2 slot unprotected and panics on the GIO timeout bus error: `gio_timeout_aborts = false`; the WD33C93 Disconnect-after-timeout fix it also needed |
| [irix-405h-ido-maint-eoe1-removes-libc-s.md](irix/irix-405h-ido-maint-eoe1-removes-libc-s.md) | rule | IDO 4.1.1's maint_eoe1 replaces 4.0.5H's eoe1.sw.lib and so deletes /lib/libc_s (4Dwm dies): deselect it; the IRIX 4 product descriptor layout |
| [irix-405-rtc-year-from-1970.md](irix/irix-405-rtc-year-from-1970.md) | rule | IRIX 4.0.5 reads the DS1286 year from 1970 (later: 1940): `[rtc_offset] years = -30`, or time wraps to 1920 and NFS attributes of a new mount are never fetched |
| [midi-on-a-serial-port.md](irix/midi-on-a-serial-port.md) | howto | Testing MIDI in a guest: `startmidi -p rs232` on RS-232 ports, a minimal libmd sender, checking the synth with `serial` and `IRIS_AUDIO_CAPTURE_MIDI` |
| [midi-interface-removed-under-a-listener.md](irix/midi-interface-removed-under-a-listener.md) | rule | IRIX 6.5: never remove a MIDI interface (`stopmidi`, `mdUnRegister`) that a program listens to: the next one counts a listener too few and goes quiet, and about 1 in 1,300 panics the kernel; what an internal interface does with messages nobody reads |
| [midisynth-delay.md](irix/midisynth-delay.md) | measure | IRIX's synthesizer holds a note back 29 ms while others sound; 22 with a `stereoQueueSize` of 768; 15 with 512, which leaves gaps on a busy host; smaller queues are silently ignored; an instrument takes 150 to 300 ms to load |
| [b9600-is-a-number-not-a-cflag-bit.md](irix/b9600-is-a-number-not-a-cflag-bit.md) | rule | IRIX 6.5's `B9600` is 9600: OR-ing it into `c_cflag` sets PARENB and HUPCL; use `cfsetospeed` |
| [telnet-lines-are-cut-at-256.md](irix/telnet-lines-are-cut-at-256.md) | rule | A command line sent over telnet is cut at 256 characters (tty canonical mode): keep `irix-sh.py run` commands short or push a script; some images' xdm grabs the server until a console login |
| [backgrounded-shutdown-dies-with-its-telnet-session.md](irix/backgrounded-shutdown-dies-with-its-telnet-session.md) | rule | `shutdown ... &` over irix-sh.py dies with the telnet session when the guest is busy, so it looks like a hang; run it in the foreground or under `nohup` |
| [fx-label-create-writes-root-and-swap.md](irix/fx-label-create-writes-root-and-swap.md) | measure | `fx` `label/create/all` on a blank disk writes root (XFS type) and a 128 MB swap as well as the volume header and sgiinfo, and nothing else; the miniroot does not create swap, so iris does not pre-provision disks |
| [cdrom-changer-eject-no-mediad-remount.md](irix/cdrom-changer-eject-no-mediad-remount.md) | open | CD changer `cdrom-eject` does not trigger a `mediad` remount |
| [sash-draws-on-console-g-without-a-graphics-console.md](irix/sash-draws-on-console-g-without-a-graphics-console.md) | rule | sash64 crashes (TLB refill, null font table) when `console=g` and the PROM has no graphics console: a headless Fuel needs `setenv console d` before Install System Software |
| [a-disk-from-another-machine-numbers-the-keyboard-second.md](irix/a-disk-from-another-machine-numbers-the-keyboard-second.md) | rule | Dead keys on a working desktop: `/etc/ioconfig.conf` kept number 0 for a keyboard the disk saw in another machine, so X opens the null keyboard; how to see it and the two-line fix |
| [a-headless-install-needs-its-graphics-files-reinstalled.md](irix/a-headless-install-needs-its-graphics-files-reinstalled.md) | howto | An IRIX installed without graphics has no Xsgi or /usr/gfx: CD images as disks, `install fresh`, Xservers.N, windowsystem on |
| [delay-loop-calibrated-cold.md](irix/delay-loop-calibrated-cold.md) | open | IRIX calibrates its microsecond delay loop cold, so JIT runs make every delay short (Octane "RAD UST not incrementing") |
| [default-visual-24bit.md](irix/default-visual-24bit.md) | rule | The ip28 guest's X server defaults to 24-bit TrueColor |
| [irix-csh-scratch-raw-device-gotchas-when-you-cant-use-iris-ci.md](irix/irix-csh-scratch-raw-device-gotchas-when-you-cant-use-iris-ci.md) | howto | IRIX csh + scratch raw-device gotchas (when you can't use iris-ci) |
| [irix-install.md](irix/irix-install.md) | howto | Installing IRIX on iris (from scratch) |
| [keyboard-issues.md](irix/keyboard-issues.md) | open | IRIX Keyboard Issues |
| [networking.md](irix/networking.md) | howto | IRIX 6.5 Networking Configuration |
| [octane-halt-request-outlives-a-quit.md](irix/octane-halt-request-outlives-a-quit.md) | rule | Octane: quitting during the PROM's halt leaves the next boot at "Okay to power off" |

## wgpu/

The host-GPU raster path (`iris-display/src/wgpu`, `src/dev/<board>/wgpu`): what the kernels may assume of a GPU, and how they are held to the CPU models.

| Note | Kind | Title |
|---|---|---|
| [metal-is-admitted-for-the-raster-units.md](wgpu/metal-is-admitted-for-the-raster-units.md) | measure | Newport, IMPACT and VPro on Metal (Apple M1, 2026-12-22): every GPU suite passes with the hardware-gated tests, each board's PROM screen is byte-identical to the CPU raster's, and an IRIX 6.5 desktop with Showcase on Newport matches too (xterm scrolling 2.6x slower than the CPU raster); not done: IMPACT/VPro under IRIX, 3D, tuning, iOS (the simulator has no indirect dispatch); how to run a board headless for it |
| [apple-surfaces-are-made-on-the-main-thread.md](wgpu/apple-surfaces-are-made-on-the-main-thread.md) | rule | wgpu makes a Metal surface only on the main thread: `DirectRenderer` leaves the window alone on Apple targets and the shell calls `DirectHead::attach`; the Mac shell's child view per head, and how to test it on a scratch library; `auto` is Metal on iOS too, and default limits are lowered to the adapter's (the simulator has 15 inter-stage variables) |
| [gl-backend-presents-only-on-the-windows-display.md](wgpu/gl-backend-presents-only-on-the-windows-display.md) | rule | wgpu's GL backend presents only from an instance opened on the window's display; without it, surfaceless EGL and a readback per frame through the GL renderer. Headless/CI/iris-gui stay displayless; keep PreferEgl when the GL renderer shares a thread with a board device |
| [gpu-floats-are-not-the-hosts.md](wgpu/gpu-floats-are-not-the-hosts.md) | rule | GPU float division is not correctly rounded and products get fused: use `div_exact` and a bit-observable f32 barrier before comparing with the CPU model (measured on RADV and D3D12) |
| [vram-accesses-are-atomic.md](wgpu/vram-accesses-are-atomic.md) | design | Board memory on the GPU is accessed with atomics, because two pixels can share a word; texel reads use a second plain binding (1%); what relaxed atomics compile to; never mix atomic and plain on one word |
| [the-mirror-and-its-dirty-maps.md](wgpu/the-mirror-and-its-dirty-maps.md) | design | The GPU unit's board memory has a CPU mirror; dirty maps both ways keep them in step, and the front end must wait before it touches memory |
| [a-workgroup-costs-a-microsecond-bin-with-fewer.md](wgpu/a-workgroup-costs-a-microsecond-bin-with-fewer.md) | rule | The common bin pass ran a workgroup per 4x4 tiles and a workgroup costs about 1.3 us on an M1 whatever it does (one primitive: 1.65 ms); now 8x8 tiles a workgroup, a lane a tile, fed by a `mark` dispatch and a mask buffer it leaves zeroed; bin time down 2.6x to 4x on Newport, VPro and IMPACT; unverified on Vulkan and D3D12 |
| [pass-the-state-slots-index-not-the-slot.md](wgpu/pass-the-state-slots-index-not-the-slot.md) | rule | Newport's kernel passed each command's 256-byte state slot by value to forty functions; read in place, a recorded xterm scroll replays in 1.91 s on Metal instead of 6.03 s (JIT 1.33 s); lanes run in step, so per-lane early exits save nothing; bisect a kernel with `IRIS_WGPU_DUMP`/`IRIS_WGPU_LOAD`; what is left (the common bin pass is now the largest piece); IMPACT and VPro read in place already, with their PROM numbers on Metal and why no IRIX load was to hand |
| [read-storage-in-place.md](wgpu/read-storage-in-place.md) | rule | Read records, slots and tables from their buffers in place: a 4.8 KB struct copied by value gave silently wrong texels on RADV once the kernel grew |
| [swaps-wait-on-stream-positions-not-fences.md](wgpu/swaps-wait-on-stream-positions-not-fences.md) | design | A swap latches once the GPU unit has submitted the stores before its arm (stream positions, no CPU wait); polled idle words could follow the same scheme (open, minor) |
| [window-id-bytes-are-written-through-to-the-mirror.md](wgpu/window-id-bytes-are-written-through-to-the-mirror.md) | rule | The front end reads window-id bytes without a wait, so the GPU unit's id and overlay byte stores are made in the mirror too; found with replays that compare both raster units |
| [aliased-pixels-race-across-tiles.md](wgpu/aliased-pixels-race-across-tiles.md) | rule | Two framebuffer pixels sharing a memory word race across the GPU unit's tiles; IMPACT's narrow `DRBsize` rows and overlapping page runs alias, IRIX's layouts do not; GPU parity tests use unaliased layouts |
| [cpu-written-buffers-live-in-host-memory.md](wgpu/cpu-written-buffers-live-in-host-memory.md) | rule | No Queue::write_buffer; CPU-written GPU buffers are HostBuffers (Vulkan host memory, mapped once) in per-batch sets; one static upload ring; small memory blocks; nothing in the 256 MiB BAR window; run GPU tests with few threads |
| [2d-fills-are-one-record-not-pixels.md](wgpu/2d-fills-are-one-record-not-pixels.md) | rule | X/PROM fills, id writes and pattern spans go through Board::fill_box: one constant-word blit record per buffer on the GPU unit, row spans on the CPU; the slot is cached; PROM power-on 4.2 s to 0.16 s drawing on the GPU unit |
| [drop-the-surface-texture-before-configure.md](wgpu/drop-the-surface-texture-before-configure.md) | rule | Never `Surface::configure` while a `SurfaceTexture` is held: on Suboptimal drop it, configure, acquire again; the window stayed broken after a border drag otherwise (fixed 5b9c80b2) |
| [configure-the-surface-with-submitters-held-out.md](wgpu/configure-the-surface-with-submitters-held-out.md) | rule | `Surface::configure` fails ("GPU to come idle") if another thread submits during its wait, and the uncaptured error poisoned `Gpu::check` for every board; use `Gpu::configure_surface` (uploads lock + error scope) |


## build/

Toolchain, dependency upgrades, platform build issues.

| Note | Kind | Title |
|---|---|---|
| [chd-disks-need-features-chd-at-build-time.md](build/chd-disks-need-features-chd-at-build-time.md) | history | CHD disk images require `--features chd` at build time |
| [libchdman-offline-needs-force-source.md](build/libchdman-offline-needs-force-source.md) | rule | libchdman-rs builds offline only with LIBCHDMAN_FORCE_SOURCE |
| [dependency-upgrade-gotchas.md](build/dependency-upgrade-gotchas.md) | howto | Dependency upgrade gotchas (2026-08 sweep); Cargo.lock is tracked since 2026-12-17, update it on purpose |
| [windows-0.34-binds-waitonaddress-to-vertdll.md](build/windows-0.34-binds-waitonaddress-to-vertdll.md) | rule | windows 0.34's import library binds WaitOnAddress to vertdll.dll; keep it out of the Windows tree |
| [mmap-rs-fixed-address-aliasing.md](build/mmap-rs-fixed-address-aliasing.md) | design | Host memory aliasing: what mmap-rs actually supports (and where it doesn't) |

## plans/

Plans, task briefs and reviews written for agents. Each states its own status; most are done and kept for their reasoning.

| Note | Kind | Title |
|---|---|---|
| [crate-split.md](plans/crate-split.md) | plan | Splitting `iris` into crates: build-time and runtime measurements, what Gemini got wrong, iris-base and iris-mem done, Newport composes its own frame (GL compositor retired), next steps |
| [display-refresh-common-layer.md](plans/display-refresh-common-layer.md) | plan | Issue #742: one refresh thread for all boards, guest-programmed refresh rate, vblank/compose/present callbacks, heads and host monitors, stereo (SBS, display glasses); survey of today's six display threads and of each board's timing, stereo and dual-head hardware |
| [wgpu-ui.md](plans/wgpu-ui.md) | plan | The iris window on wgpu: a presenter in `iris-display/src/wgpu`, the board's device shared, VPro frames presented with no readback; GL compositor retired 2026-12-18, wgpu default next |
| [cow-chd-sync-plan.md](plans/cow-chd-sync-plan.md) | plan | Plan: copy-on-write protection + "Syncing CHD file…" apply-on-shutdown |
| [serial-peripherals.md](plans/serial-peripherals.md) | plan | Peripherals on guest serial ports: host serial passthrough, MIDI (Linux rawmidi bridge, rustysynth), Spaceball (hidraw) and Wacom (libinput) emulated from USB devices or passed through raw; interim `[midi]`/`[wacom]`/`[spaceball]` config; UART line-state plumbing and the SCC/16550 clock bugs found on the way; `[[devices]]` serial family after #871/#872 |
| [GPUTodo.md](plans/GPUTodo.md) | plan | REX3 proper GPU mode: M0-M16 merged (#569, #750, #757, #758, #767); implementation record, backend matrix, validation gates, IMPACT/VPro/GR2 milestones M11-M16 |
| [gpu-hardening.md](plans/gpu-hardening.md) | plan | GPU raster after M16: per-board state (Newport, IMPACT, VPro, GR2, O2, KONA), one contract for the three GPU boards, backend gate, GPU tests in CI, iris-gui direct presenter, adapter/OS matrix, defaults |
| [gui-benchmark-plan.md](plans/gui-benchmark-plan.md) | plan | Benchmark in iris-gui |
| [kona-tile-handoff-race.md](plans/kona-tile-handoff-race.md) | open | KONA tile scheduler strands a job when a tile changes hands (tail store `Release` / load `Acquire` in a store-then-load hand-over): `a_tiled_run_is_bit_exact_with_the_inline_one` hangs on Apple silicon and is ignored; stuck-state dump, cause, candidate two-line `SeqCst` fix with measurements |
| [iris-newgui-plan.md](plans/iris-newgui-plan.md) | plan | Working brief for the new iris-gui: a shared MVC core (`iris-gui/core`: model + controllers, Action/Effect) with egui rewired onto it and native shells on top, AppKit first; where the branches stand, decisions D1-D20, VMware Workstation layout, settings as data from the core hardware tables, status-bar lights and the core disk/audio counters behind them, macOS menu bar, the 2026-11-21 community feedback, the disk browser on the rusty-backup crates (EFS, XFS, ext; import, export, edit; read-only rules; no provisioning), phases, open questions |
| [iris-daynaport-target.md](plans/iris-daynaport-target.md) | plan | Task: add a DaynaPort SCSI/Link target to the IRIS emulator |
| [origin-octane-o2-landing-review.md](plans/origin-octane-o2-landing-review.md) | plan | Review of James Braid's SGI series (547 commits to 2026-11-11, two passes): Origin/Onyx2 two-node, Octane, O2, Fuel/Tezro (IP35), InfiniteReality (KONA); cache-as-RAM, DMA and interrupt paths per machine; ranked findings with status (KONA texture-bind race, Origin node-1 code never JIT-compiled, cross-node IRQs land on node 0, byte-wise DMA on Origin/IP35, BCM5701 lost coalescing wake) |
| [irix7-fork-review.md](plans/irix7-fork-review.md) | plan | The `irix7/iris` fork — change inventory and triage |
| [jitv2-double-buffered-arena.md](plans/jitv2-double-buffered-arena.md) | plan | A ring of three jitv2 code arenas rotated without stopping a CPU: the switch invalidates nothing, the oldest arena is retired by an epoch sweep and a per-CPU retire request, then recycled in place; page slots recycled by a clock with a per-CPU hazard slot and a tenancy count; no refcount |
| [jitv2_performance_analysis.md](plans/jitv2_performance_analysis.md) | plan | jitv2 performance — where to spend effort next |
| [net-stack.md](plans/net-stack.md) | plan | The NAT network stack: analysis and redesign plan |
| [odyssey-architecture-review.md](plans/odyssey-architecture-review.md) | plan | The VPro (Odyssey) model after the merge: data path, threads, debug tooling vs the other boards, T&L overlap, float vs fixed, texture specialisations, JIT feasibility, quad scanline raster |
| [odyssey-quad-pipeline.md](plans/odyssey-quad-pipeline.md) | plan | Plan: a three-stage quad pipeline for the VPro rasteriser (rasteriser, shader, back end on threads; quake1 timedemo as the workload) |
| [wgpu-raster.md](plans/wgpu-raster.md) | plan | Plan: the boards' raster units on the host GPU through wgpu compute (board memory on the GPU, tile-binned batches; common layer landed, VPro first, IMPACT second (raster unit landed, in the board behind `raster = "wgpu"`), GR2 open) |
| [odyssey-board-memory.md](plans/odyssey-board-memory.md) | plan | VPro board memory as the hardware has it: one tiled SDRAM pool addressed by base/pitch/format, replacing the fixed planes and the invented object store; measure the tile layout on a real V10 first |
| [pci-dma-port.md](plans/pci-dma-port.md) | plan | PCI bus masters: one `PciDma` trait, shared on the O2, per device on the Octane's Bridge; Bridge/Xbridge DMA, PIO, interrupt and swap facts; step 1 done |
| [pci-passthrough.md](plans/pci-passthrough.md) | plan | Host PCI devices in emulated slots through Linux VFIO: what the PCI layer already gives, the gaps (sub-dword config writes, a published DMA view per host for the IOMMU, INTx without KVM, snapshots), which Bridge placements map (word values yes, byte stream and doubleword no), MACE's two views as an open case, jitv2 and unseen writes, step order; nothing built |
| [o2-desktop-beside-the-octane.md](plans/o2-desktop-beside-the-octane.md) | plan | The O2's desktop against the Octane's, worked through 2027-01-01: not the second CPU (a one-CPU Octane is as fast) but IRIX on 4 KB pages and 48 TLB entries (3-20 times the exceptions); the pointer's 25 ms is IRIX's own (cursor written in the retrace handler, 50 a second); CRIME and VPro 2D by rows (done); JIT warm-up, timer spin and the Octane's idle measured and left; the window itself not measured (screen locked) |
| [o2-memory-and-locks.md](plans/o2-memory-and-locks.md) | plan | O2 disk I/O gap vs Indy: interrupt re-drive on every access (~205 locks), PCI BAR decode locks, debug logs on hot paths, RAM onto Physical/SparseDeviceMap/PpMemory like the Indy, remaining locks; hardware facts on memory masters |
| [crime-tiled-raster.md](plans/crime-tiled-raster.md) | plan | CRIME RE on 8x8 screen-aligned blocks: one raster thread sets up, walks and bins (clip folded into masks), workers own bins of 32-128 px within memory tiles and run fragment kernels; exact integer interpolants; fences; Cranelift fragment JIT; render-state version ring; built-in Rust kernels per key; M0-M7 done |
| [networking-tab-redesign.md](plans/networking-tab-redesign.md) | plan | Networking tab redesign — design & plan |
| [jitv2-gpr-forwarding.md](plans/jitv2-gpr-forwarding.md) | history | Guest registers as SSA values in jitv2: what xiri and revenir measured and the staged plan; done 2026-11-10, outcome in jitv2/gpr-cache.md |
| [nfsudp-plan.md](plans/nfsudp-plan.md) | plan | Plan: in-core NFSv3-over-UDP server (`src/net/nfsudp.rs`) |
| [pcap-release-plan.md](plans/pcap-release-plan.md) | plan | PCAP release + elevation plan |
| [smp-octane.md](plans/smp-octane.md) | plan | Two CPUs on the Octane: HEART MP registers and PROM/kernel slave flow, CPU core → N instances (park-request bit, CpuShared, debugger extraction), jitv2 shared pool audit and fixes, milestones and foreseen problems |
| [vpro-lines-on-the-triangle-arithmetic.md](plans/vpro-lines-on-the-triangle-arithmetic.md) | plan | VPro lines: integer pixel walk kept, attributes on the triangle's f32/0.15/12.12 arithmetic instead of f64, major-axis t; then a ring primitive for the threaded CPU unit and a REC_LINE GPU kernel; validate on octopus |
| [vnc-server-plan.md](plans/vnc-server-plan.md) | plan | Built-in VNC server: board-agnostic frame tap, damage from frame diffs, pointer steered by the HW cursor, monitor/MCP screenshot + click for agents |
| [onyx2-infinitereality.md](plans/onyx2-infinitereality.md) | plan | Plan: the Onyx2, Onyx 3000 and InfiniteReality in Iris: order of work, decisions, finish line and per-PR rules |
| [multinode.md](plans/multinode.md) | design | Multi-node machines (IP27 and IP35): the product, board, family, `sn` and chip levels; naming rules; how a node, `sn::Machine` and a product's `node_specs`/`build_io` fit together; known approximations and the follow-up list |
| [kona-back-end.md](plans/kona-back-end.md) | design | Design: the InfiniteReality (KONA) board: concrete back end, pipe lock, draw-state table on a tile scheduler, geometry hand-off, ownership, steps and approximations
