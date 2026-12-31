# Feature-completion backlog

Reviewed against repository code through `862d0fe` on **2026-10-07**;
re-audited through `3a3caeb0` on **2026-10-21**. No item was found complete
at that review. IMPACT buffer formats made real progress and its entry now
lists only what is left; the Ethernet FIXME moved to `src/net/engine.rs`.
Checked again against `83c8dddc` on **2026-11-15**: the Ethernet race item is
closed (the FIXME went with `9049e072`), and the items below that the
November commits moved forward say so in a "Progress" line.

The old scratch list (`TODO_archive.md`) has been deleted. Its entries marked
DONE were done; its open reports are quoted in the items below that cite
"old scratch list". Two of its leftovers were not carried over: "examine
locks, possibly switch to spin" (device locks now use `SpinLock` where it
paid off, see `HACKING.md` §5) and "logicop=src fast path" (an unmeasured
REX3 optimisation idea, folded into the Newport item).

This backlog originated with Indy IP24 and Indigo2 IP22/IP28. The emulator
now includes O2, Octane, SN0 and IP35 machines; older entries below apply to
the profiles and devices they name, and are not a complete inventory of the
newer families. See their machine guides and plans for current limits.
Cycle accuracy and instruction-level GE7/GE11 microcode emulation remain
outside the functional-emulation approach.

**Implementation** identifies a gap visible in current source. **Validation**
identifies behavior that needs an observed guest/host test before it can be
considered complete. **Triage** retains an old report that must be reproduced
before treating it as a current bug. Open items below are proposed work, not
fixes performed by the documentation review; checked items record later
milestones. Each checkbox includes its completion condition; update the linked
guide and changelog when it lands.

## First: complete restore and CPU correctness

- [x] **Implementation — GR2 snapshots and rollback.** Schema 10 stores exact
  named state, VRAM and Z/stencil parts after draining accepted HQ2 and RE3
  work. It preserves partial HQ2/GL commands, full RE3 continuation, FIN2 waits
  and unread GEDMA output. Disk, rollback and live checkpoints share the same
  validated representation; XZ/Extreme and board-presence mismatches fail.
  Full XZ/Extreme round trips, continued drawing, reset, invalid late state,
  named-part errors and machine-level disk/in-memory paths have regressions.
  Sources: [GR2 save/load](../iris-gr2/src/lib.rs),
  [machine snapshots/checkpoints](../src/machine.rs).
- [x] **Implementation — IMPACT snapshots and rollback.** Schema 8 stores
  named content-addressed Front/DCB/GE, HQ3, RSS, pixel/clip-ID and TE1 parts,
  plus HQ4/MicroLAN state on Octane. Indigo2 disk snapshots and CI/live
  checkpoints, and Octane disk snapshots, restore the same validated state.
  Restore invalidates runtime JIT state and reseeds the wgpu mirror without
  serializing host GPU objects. Product round trips, partial-CFIFO
  continuation, invalid-state rollback, Octane lifecycle and Vulkan/D3D12
  reseeding have regressions.
  Sources: [MGRAS save/load](../iris-mgras/src/lib.rs),
  [board design](mgras/DESIGN.md).
- [ ] **Validation — IMPACT snapshot workload matrix.** Extend the structural
  and drawing-continuation regressions to guest context eviction, textured
  scenes and guest-programmed resolution changes, with framebuffer/readback
  comparisons before and after disk restore and in-memory rollback.
  Sources: [MGRAS tests](../iris-mgras/src/mgras_tests.rs),
  [Octane HQ4](../iris-mgras/src/hq4.rs).
- [ ] **Implementation/validation — snapshot every active device.** Audit
  HAL2, VINO/CDMC, DaynaPort, Ultra64, host networking, and HostGL against the
  state actually captured in `Machine`. Define reset/reconnect behavior for
  external camera/audio/network/bridge/GL resources. Host sockets and GPU
  objects cannot simply be serialized. Complete when each supported device
  either resumes correctly or has an explicit, enforced restore limitation.
  Source: [snapshot and checkpoint manifests](../src/machine.rs).
- [ ] **Implementation — remaining architectural FPU differences.** Recheck
  remaining hardware-backed discrepancies and add ordinary arithmetic
  rounding/Overflow/Inexact coverage: the common FP arithmetic helper explicitly
  omits Overflow/Inexact calculation. Condition-code, trapped-result/Flag,
  Cause, denormal/FS, and signaling-NaN fixes are already implemented; rerun
  their guest checks rather than treating the old findings as still open.
  Check R4400 unsupported COP1 exception encodings as well. Complete when
  interpreter and JIT agree with independent R4400/R5000 oracle expectations
  and CI limits reflect the actual remaining failures.
  Sources: [findings](../cpu-tests/docs/findings.md),
  [current baselines and historical runs](../cpu-tests/docs/status.md).
- [ ] **Implementation — architectural WatchLo/WatchHi exceptions.** CP0
  registers are stored/read back, but no access checks use them to raise
  `EXC_WATCH`. Implement each CPU model's supported match/access semantics,
  including translation and JIT inline-memory paths. Complete when guest
  watch exceptions have correct Cause/EPC/BD behavior and do not depend on
  monitor/GDB breakpoints.
  Sources: [CP0 registers](../src/cpu/mips_core.rs),
  [execution and memory paths](../src/cpu/mips_exec.rs),
  [JIT memory guards](../src/cpu/jitv2/codegen.rs).

## CPU, cache, JIT, and timing

- [ ] **Validation — R10000 coverage.** Extend the CPU/PROM oracle matrix
  beyond the current R4400/R5000 CI baselines. Exercise 44-bit addresses,
  64-entry TLBs, shadow CACHE/tag/data/ECC operations, MIPS IV, FR modes, and
  exception behavior in both engines. Complete when IP28 PROM diagnostics,
  IRIX boot, and guest CPU tests have recorded, reproducible expectations.
  Progress 2026-11: unit tests per R10000-family part (TLB, Config, LWR,
  posted stores, `d707147e`) and CACHE operand translation (`621b1295`).
  Sources: [R10000 shadow cache](../src/cpu/mips_cache_shadow.rs),
  [CPU suite](../cpu-tests/README.md), [IP28 guide](../docs/indigo2-ip28.md).
- [ ] **Implementation — R5000 secondary cache, if kept as a supported target.**
  `r5ksc` deliberately refuses to compile because its L1I behavior fails
  tests. Fix the cache tests and validate a real supported Indy SC layout
  before exposing it. Decide whether to retain or remove `r5ksc_triton`;
  the supported O2 profile does not use that disabled cache implementation. Complete when every
  advertised cache variant works or is clearly retired.
  Sources: [build guards](../src/lib.rs),
  [L1I investigation](cpu/r5k-l1i-cache-bugs.md).
- [ ] **Validation — JIT opcode fusion.** The optional `jitv2_opcodefusion`
  remains off by default after live boot/shutdown failures. Reproduce remaining
  foreign-delay-slot/page-boundary cases and compare interpreter/JIT behavior
  before changing its default. Complete when the fusion-specific corpus,
  exception tests, and real guest boot/shutdown matrix pass.
  Source: [fusion hazard](jitv2/jitv2_lui_fusion_foreign_delay_slot_hazard.md).
- [ ] **Implementation/validation — writes to executing JIT pages.** Audit
  ordinary stores, masked stores, DMA, and SC/SCD against generation updates
  and currently executing regions. `atomics.rs` explicitly notes that SC to
  its own code page is only checked after region exit. Complete when the
  chosen architectural visibility rules are documented and tested with
  non-vacuous self-modifying-code cases.
  Sources: [atomics](../src/cpu/jitv2/atomics.rs),
  [physical pages](../src/cpu/jitv2/jitv2.rs), [RAM](../src/ppmem/ppmem.rs).
- [ ] **Implementation — resolve `j2 min-calls`.** The monitor stores and
  reports this legacy setting, but whole-page dispatch ignores it. Either
  implement an arrival threshold with a measured benefit or retire the
  misleading control. Complete when monitor behavior and help agree.
  Sources: [setting](../src/cpu/jitv2/jitv2.rs), [monitor](../src/cpu/mips_exec.rs).
- [ ] **Validation — JIT pool and persistent cache lifecycle.** Exercise
  multiworker compilation, arena exhaustion/flush, stop/start, reset, restore,
  cross-CPU/FR/host-architecture cache rejection, and interrupted cache writes.
  Complete when stress runs show no stale execution, deadlocks, or acceptance
  of incompatible cached objects. Existing unit tests and historical cache
  benchmarks alone do not close this item. Progress 2026-11: the pool's stop
  barrier wakes every waiter and is modelled under loom (`f4087258`), and
  `[jitv2] cache` stores pages with the default settings (`4eac4192`).
  Sources: [cache design](../docs/jitv2-persistent-cache.md),
  [compile pool](../src/cpu/jitv2/jitv2.rs).
- [ ] **Triage — interrupt/reset and R5000 IRIX 5.3 reports.** Reproduce the
  archived IP7-after-reset/reboot report and Xsgi crash before making a fix.
  Test Compare acknowledgement/deadlines, PIT-driven ticks, idle-pause wakeups,
  repeated warm resets, and R5000 5.3 desktop startup. Complete when the old
  reports have reproduction evidence or an explicit resolved/not-reproduced
  result. Old scratch list: "IP7 interrupt weirdness after reset/reboot" and
  "Xsgi crash in irix 5.3 R5K", both without further detail. Progress
  2026-11: a race that let a timer delivery set IP7 after the Compare write
  that acknowledged it was fixed from reading the code (`8b4b6ba4`); it is
  not known to explain the old report.

## Graphics

- [x] **Capture — synthetic REX3 guest workloads.** Fourteen private captures
  of seven ROM-free direct-MMIO cases under compiled and interpreted CPU
  rendering passed guest pixel and host screenshot checks. They are not real
  desktop traffic or timing data; raw captures stay private. Details:
  [guest capture and replay validation](rex3/guest-synthetic-capture-and-replay-divergence.md).
- [ ] **Validation — real REX3 desktop capture.** The earlier "missing
  Newport driver" was a headless install dropping the graphics files. An IRIX
  6.5.3 guest installed with Newport mapped now has Xsgi and the NG1 GL
  libraries. Switch it to the graphical console, run a small X/GL workload,
  capture it and verify pixels, then replay it on the CPU and GPU engines.
- [x] **Correctness — REX3 HOSTRW replay state.** Validated: interpreter,
  counter-proven Cranelift, and Vulkan agree on `pixelclip`'s
  `host_shifter = 0xff000001`, full RGB/aux planes, and reads; 9/14 captures
  pass all hashes and reads on all engines (all seven interpreter-origin,
  plus compiled-origin `barsB` and `longfills`). The retained fix persists
  the Cranelift shifter, aligns HOSTRW word boundaries and PIO idle-cursor
  retirement, and corrects compiled offscreen HOSTR reads.
- [ ] **Validation — recapture old compiled-origin cases.** The old `barsA`,
  `windowlike`, `tiny`, `pixelclip`, and `mixed` captures recorded pre-fix live
  compiled state and fail the same mark and final hashes on all current
  engines, with zero differing reads. They are not corpus candidates.
  Recapture them privately after the fix and require matching initial/mark/final
  hashes and reads on every engine; do not waive hashes.
- [x] **Prerequisite — independent strict REX3 corpus.** Seven independently
  generated zero-state cases cover overlap/window blocks, 1,200-pixel spans,
  8x8, 8-pixel and single-pixel draws, HOSTRW residual state and single-word
  DMA, clipping, CI8/mixed fallback, and a 1,024-draw batch/display fence.
  The non-vacuous manifest gate compares reads, hashes, context and full planes
  on the interpreter and counter-proven Cranelift; Linux CI is configured to
  run that gate, deterministic regeneration and link/size security checks.
  A dropped first batch is rejected even when later draws overlap.
  Metal/D3D12 corpus runs, real GFIFO-full back-pressure and broader REX3 modes
  remain open. See the [corpus README](../iris-ng1/src/testdata/README.md).
- [ ] **Implementation — VPro quad worker pool.** Balance shading and stores over a pool fed by the rasteriser in batches of ~16 quads, the rasteriser running a quad itself when the pool is dry, in-order completion by atomics per 8x8-grid position. See `clanker/plans/odyssey-quad-pipeline.md`, "Idea: a quad worker pool".
- [ ] **Implementation — VPro memory access, specialised.** Board-memory
  access goes through run-time field decoding per pixel (`odyssey/view.rs`).
  Monomorphise by field kind and pixel size, address quads from one tile
  base and spans by tile runs, keep the branchy path as the reference.
  Done when the specialised paths match it bit-exact and the Quake replay
  time is measured against it. Plan: `clanker/plans/odyssey-board-memory.md`
  (follow-ups). Progress 2026-11: stores are specialised per format and
  blend, and the display is composed through monomorphised readers.

- [ ] **Implementation — IMPACT buffer formats and 3D state.** Landed since
  the 2026-10-07 review: DRBpointers' second buffer (`[19:10]`), 12-bit RGB
  double buffering in the halves of one word, colour-index double buffering
  by pixel type, 4:4:4, 5:5:5 and 12:12:12 RGB, per-window front/back bank
  selection and swaps, stencil and depth reads and clears, and two raster
  engines for Maximum IMPACT (rows split by `y % 2`). Solid/High now expose
  one fitted GE11, Maximum exposes two, and CONFIG.DestRE routes ordinary
  register state and execution to either RE or both. Still open: the raw
  RDRAM diagnostic window, whose physical swizzle has no available oracle;
  independent per-RSS texture subsystems; the DMA line-count mask; and gaps
  found by broader hardware/application validation.
  Complete when independent guest diagnostics and depth/stencil/double-buffer
  workloads pass on Solid, High, and Maximum configurations.
  Sources: [recorded gaps](mgras/DESIGN.md),
  [pixel memory](../iris-mgras/src/pixmem.rs), [RSS](../iris-mgras/src/rss.rs).
- [ ] **Validation/implementation — IMPACT GL and textures.** Build a token
  and visual coverage matrix for context switching/eviction, geometry,
  clipping, lighting, fog, texture download/formats/filtering/LOD, readback,
  and state shared with X. Implement gaps discovered by captured workloads;
  do not treat recent OKR fixes as exhaustive GL coverage. Complete when
  traces replay and framebuffer/readback comparisons match expected output.
  Sources: [GE HLE](../iris-mgras/src/gl.rs), [TE1](../iris-mgras/src/te1.rs),
  [record/replay](../iris-mgras/src/record.rs).
- [ ] **Implementation/validation — GR2 command and display fidelity.**
  Inventory HQ2 commands that still take the unimplemented-command path;
  prioritize tokens used by shipped X/irisGL software. Resolve the source's
  unverified pixel/context/display-layout assumptions with captured commands
  and hardware references. Complete when XZ/Extreme PROM, X, context,
  pixel-transfer, and 3D workloads pass with independent visual/readback checks.
  Sources: [HQ2](../iris-gr2/src/hq2.rs), [GL](../iris-gr2/src/gl.rs),
  [RE3](../iris-gr2/src/re3.rs), [compositor](../iris-gr2/src/gr2comp.rs).
- [ ] **Triage/validation — Newport cursor and primitive edge cases.**
  Reproduce the old scratch list's concerns: "cursor hotspot alignment"
  (marked half done) and "skip first/last for blocks?". Measure whether a
  `logicop=src` fast path is worth having.
  Compare generic, precompiled, and `rex-jit` paths with an independent
  expected image, including overlays/CID, logic ops, stipples, AA lines,
  blending, and dithering. Complete when old concerns are closed with evidence
  and all drawing paths agree with the intended hardware semantics.
  Sources: [REX3](../iris-ng1/src/rex3.rs),
  [generic drawing](../iris-ng1/src/rex3_generic.rs).
- [ ] **Validation — display modes and frontends.** Check guest-programmed
  IMPACT timings, GR2 scanout, Newport presets/dual heads, screenshots, GUI
  capture, resize/fullscreen, HiDPI, cursor/input alignment, and display-off/on.
  Complete when supported dimensions reach CLI, GUI, and capture without
  clipping or stale rows. Custom physical IMPACT VFO compatibility remains
  a separate hardware question.
  Sources: [display interface](../iris-display/src/gfx_display.rs),
  [IMPACT sizing](../iris-mgras/src/frame.rs), [GUI capture](../iris-gui/core/src/model/framebuffer.rs).

## Audio, video, and peripheral registers

- [ ] **Implementation — HAL2 input and remaining modes.** Codec B currently
  writes silence; quad output discards rear channels; AES uses an internal
  loopback rather than host digital I/O. Define and implement supported host
  input/quad/AES behavior, endian handling, recovered AES clock, and
  timestamp DMA. Output volume (the MDAC) and Codec A's mute and DAC
  attenuation are done (`9e452715`). Complete when guest diagnostics and channel
  recordings verify the advertised modes, or unsupported physical modes are
  explicitly scoped out. Sources: [HAL2](../src/dev/hal2.rs), [guide](../docs/dev/hal2.md).
- [ ] **Validation — audio lifecycle.** Check boot chimes, IRIX playback,
  rate changes, underruns, enable/disable, stop/start, host device changes, and
  restoration on supported hosts. Complete when sound is independently heard
  or recorded with correct duration/pitch and no repeated stale buffers.
  Progress 2026-11: host output is the `iris-audio` crate on every machine,
  which follows default-device changes and runs with no device; CI records
  each card through a PulseAudio null sink on Linux.
  Sources: [HAL2 pacing/output](../src/dev/hal2.rs),
  [host audio](devices/host-audio-is-iris-audio.md).
- [ ] **Implementation/validation — VINO/IndyCam capture.** Finish the
  existing checklist: observe IRIX 5.3/6.5 capture, both channel routes,
  repeated-start I2C, CDMC controls, interlacing/diagonal artifacts, and
  non-640×480 descriptor geometry. Distinguish the modeled CDMC controls from
  remaining hardware-register fidelity and the black-hole HPC1 workaround.
  Complete when captured guest frames match the selected source in real apps.
  Sources: [checklist](video/vino-verification-checklist.md),
  [capture investigation](video/vino-capture-on-6.5-progress.md),
  [VINO](../src/dev/vino.rs), [host sources](../src/video_source.rs).
- [ ] **Investigation — an HD video board for the Octane (DMediaPro DM2).** The DM2
  is the Octane2 V10/V12 board, the DM3 the same design for Onyx2/3000 and Origin:
  1080p/1080i/720p and SD, in and out at once, XIO, an "XG" ASIC and FPGAs (GIF,
  VIF, HDOC, CLINK), and a separate breakout box (VBOB) for the connectors.
  Programs use dmSDK (`ml`), not the VL, so VL programs do not see it. IRIX 6.5.11
  or later; its software (`ml`, `ml_xtdigvid`) is on its own CD (812-1083-006,
  1.1.3ml), not on the 6.5.30 discs. The older HD I/O option uses the VL, but SGI
  lists it for Onyx2 and Origin 2000 only. No register manual is known: the driver
  is the source, as for the DIVO. Complete when dmSDK's own example programs capture
  and play. Sources: SGI 007-4505-001, 007-3968-002.
- [ ] **Implementation — serial interrupt vector modification.** Implement
  Z85C30 WR9 Status Affects Vector rather than only reporting its TODO.
  Validate channel interrupts, baud/framing expectations, and reset behavior.
  Complete when SCC diagnostics see the expected vector values.
  Source: [SCC](../src/dev/z85c30.rs).
- [ ] **Implementation/validation — fullhouse peripheral gaps.** Resolve the
  logged-only extended PX register, EXTIO bus errors, and relevant EISA
  interrupt paths. Audit MC narrow-width accesses that currently panic,
  using hardware behavior to decide whether to return a bus error or a value.
  Complete when diagnostic access sequences behave architecturally and cannot
  abort the host. Sources: [HPC3](../src/dev/hpc3.rs), [IOC](../src/dev/ioc.rs),
  [MC](../src/dev/mc.rs), [IP22 gaps](../docs/indigo2-ip22.md).

## Storage, networking, and bridges

- [ ] **Triage/validation — SCSI media and IRIX 5.3 sense handling.** Reproduce
  the old scratch list's "scsi - cdrom no sense in irix 5.3" report. Exercise empty tray, eject/reinsert,
  changer switching, check conditions, DMA/backpressure, both IP22 controllers,
  raw disks, COW overlays, and CHD sidecars. Complete when install and recovery
  workflows preserve media state and expected sense results across engines.
  Progress 2026-11: a failed write's data phase reports sense, and `scsi del`
  refuses the changer's loaded disc (`c1b7efdb`, `447ef11f`).
  Sources: [SCSI](../src/scsi.rs),
  [controller](../src/dev/wd33c93a.rs).
- [ ] **Validation — disk durability and snapshot coordination.** Check
  interrupted writes, flush/failure paths, snapshot/load with COW and CHD,
  parent/sidecar mismatches, and restore while DMA is pending. Complete when
  guest filesystem checks pass and base images remain intact in overlay modes.
  Progress 2026-11: an overlay cut short by a crash reads back, a failed CHD
  fold restores every drive, a crash between a fold's rename and delete no
  longer strands the diff (`447ef11f`), and a second iris is refused an
  overlay in use (`733e5f32`).
  Sources: [storage](../src/scsi.rs), [snapshots](../src/machine.rs),
  [COW/CHD design](plans/cow-chd-sync-plan.md).
- [x] **Triage — Ethernet completion interrupt race.** Closed 2026-10-31
  (`9049e072`): IRIX's TX-completion handler writes CLRINT before it reads
  the receive channel and the model raises a new interrupt for a later
  frame, so a reply cannot be lost that way. The FIXME and the reply hold it
  justified were removed; TFTP showed no retransmits without the hold.
  Sources: [network control](../src/net/engine.rs),
  [distinct fixed RX issue](devices/hpc3-rx-channel-refused-while-active.md).
- [ ] **Validation — network services and PCAP.** Stress TCP/UDP forwards,
  DNS fallback, DHCP, TFTP boot, NFSv2/v3, reconnects, and stop/reset with live
  traffic. Check PCAP capture permissions/installation on each host and record
  supported interface constraints. Document NFSv2's 32-bit size limit rather
  than claiming files over 4 GiB work through v2. Complete when service tests
  and guest transfers verify data and lifecycle behavior. Progress 2026-11:
  port forwards survive a stop/reset on every NIC
  ([note](net/a-nic-restart-must-join-its-old-backend.md)).
  Sources: [NAT/services](../src/net/mod.rs), [NFS](../src/net/nfsudp.rs),
  [PCAP](../src/net/net_pcap.rs), [GUI capture access](../iris-gui/core/src/model/capture_access.rs).
- [ ] **Implementation — SEEQ transmit gap follow-ups.** PR #961 holds each
  transmit frame until the CPU runs `TX_GAP_CYCLES` (the IRIX 5.3 TX-walk
  hang, [note](devices/seeq-tx-must-not-outrun-the-cpu.md)). Three things are
  left. (1) A switch to turn the gap off, modelled on the WD33C93 deferred
  interrupt (`scsi_deferred_int` key, `--no-scsi-deferred-int`, `scsi defer
  on/off`); 6.5 does not need the gap. (2) An active wait on Windows: the gap
  poll sleeps on a condvar that rounds up to the 1 ms tick, so each held frame
  may cost about 1 ms (estimated, not measured). Spin or yield while the CPU
  counter moves, and sleep only when it has stopped. (3) Join the `seeq-enet`
  thread in `Seeq8003::stop`, as `Wd33c93a::stop` does. The thread reads the
  CPU's cycle counter through a raw `CyclesPtr`, and iris-gui drops the
  machine on Stop and builds a new one in the same process, so a late wake
  can read the freed CPU. Complete when the gap can be turned off, transmit
  throughput is measured before and after on Linux and Windows, and stop joins
  the thread. Sources: [SEEQ](../src/dev/seeq8003.rs),
  [WD33C93 stop](../src/dev/wd33c93a.rs).
- [ ] **Validation/implementation — DaynaPort and Ultra64 bridges.** Verify
  DaynaPort command/status fidelity (including placeholder counters) and
  transfers under load. Test Ultra64 with its actual gopher64 peer: protocol
  mismatch, RAMROM paging, reset/NMI, bidirectional interrupts/RDB, peer loss,
  restart, and shared-memory cleanup. Complete when guest tools perform real
  transfers and recover from peer failures on the advertised hosts.
  Sources: [DaynaPort](../src/dev/daynaport.rs), [Ultra64](../src/dev/ultra64.rs),
  [bridge protocol](../src/ultra_proto.rs).

## Host services, GUI, and delivery

- [ ] **Implementation — HostGL platform and extension coverage.** macOS (CGL)
  and Linux (EGL) have backends; Windows builds register no GL service. Either
  add that backend or keep availability explicit. Inventory unavailable GL
  entry points and finish SGIS detail/sharpen/filter query result lengths,
  which currently report unsupported. Complete when guest capability queries,
  marshalling/readback, contexts/drawables, and representative GL apps behave
  consistently with the exposed extension set.
  Sources: [HostGL](../iris-hostgl/src/lib.rs), [executor](../iris-hostgl/src/exec.rs),
  [entry points](../iris-hostgl/src/calls.rs).
- [ ] **Validation — hostcall ABI and lifecycle.** Exercise o32/n32/n64
  guest callers, endianness, paged/COW pointers, error paths, and machine
  stop/reset. For HostGL include fonts, pixel-store state, accum buffers,
  multiple contexts, and presentation. Complete when results are checked in
  the guest and visible output is verified; registration/build success is
  insufficient. Sources: [hostcall](../iris-hostcall/src/lib.rs),
  [HostGL tests](../iris-hostgl/src/tests.rs).
- [ ] **Validation — GUI hardware/configuration parity.** Check all supported
  profile/CPU/board combinations, configuration import/export/migration,
  persistent cache settings, configurable monitor/serial ports, multiple
  machines, safe-stop/halt, and battery-backed save failures. Complete when
  the selected controls reach the machine and Stop/Quit preserves expected
  state without attaching consoles to another instance. Resolve process-wide
  debug/JIT environment leakage between starts: false/blank config values
  currently preserve variables set by a previous machine Start, so an unchecked
  option can remain active. Define explicit override/clear behavior and verify
  switching between machines.
  Sources: [GUI guide](../iris-gui-README.md), [worker](../iris-gui/core/src/model/handle.rs),
  [configuration](../iris-gui/src/config_ui.rs), [safe stop](../iris-gui/core/src/model/safe_stop.rs).
- [ ] **Validation — host and release matrix.** Observe macOS/Linux/Windows
  GUI and CLI behavior, x86_64/aarch64/RISC-V builds where supported, Windows
  ppmem mapping, installers, AppImage, and App Store bookmark/sandbox paths.
  Include GDB step/break/watch behavior in debug builds and expected disabled
  debugging in lightning/fusion builds. Complete when build results and
  live smoke results are recorded separately with remaining limitations.
  Sources: [Windows ppmem](../src/ppmem/map_windows.rs),
  [GDB](../src/gdb_stub.rs), [packaging workflows](../.github/workflows),
  [sandbox integration](../iris-gui/core/src/model/macos_sandbox.rs).
- [ ] **Maintenance — prevent documentation drift.** Check build-feature
  examples, source links, command help, configuration defaults, repository
  URLs, and changelog landing dates whenever those contracts change. Keep
  historical measurements labeled and tie CPU baseline changes to actual
  oracle results. Complete when review/CI catches stale active examples and
  every new user-facing capability includes its limitations and validation.
  Sources: [README](../README.md), [FEATURES](../FEATURES.md), [HELP](../HELP.md), [HACKING](../HACKING.md),
  [CHANGELOG](../CHANGELOG.md).
