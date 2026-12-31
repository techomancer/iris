# Environment variables

Generated from `iris-env/src/vars.rs` by `cargo run -p iris-env > clanker/env.md`;
a test fails when the two differ. Edit the table there, not here.

Every variable is `IRIS_<AREA>_<WHAT>`, read once, the first time it is
needed. `iris --env` prints the ones set and their values (`--env all`:
every one). Flags: unset is the default shown; `0`, `off`, `false`, `no`
and empty are off, anything else on. Numbers are decimal or `0x` hex.

## CPU

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_CPU_FAVOUR` | flag (on) | macOS: serve the guest's processors, its timers and the threads that draw or carry video before other programs' ordinary work (0: like any thread) |
| `IRIS_CPU_FETCH_VERIFY` | flag (on) | fetchverify builds: check each fetched word against memory (0: skip the check) |
| `IRIS_CPU_SIMD` | text | `sse4.2`: use nothing above SSE4.2 even where the host has AVX2; default: what the host has |

## JIT

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_JIT_ARENA_FLUSH_MB` | number | Stress: retire an arena after this many MB of code |
| `IRIS_JIT_ATOMIC_GEN` | flag (off) | Generate the multiprocessor (atomic) code shapes on one CPU too |
| `IRIS_JIT_BAKE_HOOKS` | flag (off) | Bake debug hook checks into compiled code |
| `IRIS_JIT_CACHE` | flag (off) | Keep compiled pages on disk between runs (also `[jitv2] cache`) |
| `IRIS_JIT_CACHE_DIR` | text | Where the compiled-page cache lives (also `[jitv2] cache_dir`; default: the user cache dir) |
| `IRIS_JIT_CLIF` | flag (off) | Print each compiled region's Cranelift IR |
| `IRIS_JIT_CL_PROBE` | flag (off) | Developer: run the Cranelift probe at startup |
| `IRIS_JIT_CONST_DUMP` | flag (off) | Developer: print the constant probe's code |
| `IRIS_JIT_CONST_MODE` | text | Developer: compile the constant-materialisation probe in this mode |
| `IRIS_JIT_CORPUS_DIR` | text | Write each compiled page's words here (for jitv2-analyze) |
| `IRIS_JIT_DISASM` | flag (off) | Print each compiled region's host disassembly |
| `IRIS_JIT_DISPATCH` | flag (on) | Run compiled code (0: interpreter only, the compile pool still runs; monitor `j2 dispatch`) |
| `IRIS_JIT_ENTRY_PREAMBLE` | flag (on) | Region entry preamble (0: off; monitor `j2 entrypre`) |
| `IRIS_JIT_GPRCACHE` | number | Loop GPR cache size in registers (0: off; monitor `j2 gprcache`) |
| `IRIS_JIT_GPRCACHE_EVERYWHERE` | flag (off) | Use the GPR cache outside loops too (testing) |
| `IRIS_JIT_HASHSTATS` | flag (off) | Count compiled-page hash hits and misses |
| `IRIS_JIT_HASHSTATS_LOG` | text | File the hash statistics go to |
| `IRIS_JIT_INLINE_MEM` | flag (on) | Inline load/store fast paths (0: every access calls the memory helper) |
| `IRIS_JIT_INTRUN` | number | Integer run length the codegen batches (monitor `j2 intrun`) |
| `IRIS_JIT_MEM_HELPERS` | flag (off) | Route inline memory misses through the shared helpers (monitor `j2 memhelpers`) |
| `IRIS_JIT_OPT` | text | Cranelift optimisation level: none or speed (the default) |
| `IRIS_JIT_PAGES` | number | Stress: cap the code arena at this many pages |
| `IRIS_JIT_PIC` | flag (off) | Generate code that does not bake in the CPU core's address |
| `IRIS_JIT_PRINT_OFFSETS` | flag (off) | Developer: print the CPU core field offsets the codegen uses |
| `IRIS_JIT_REGALLOC` | text | Cranelift register allocator: single_pass or backtracking |
| `IRIS_JIT_VERIFY` | flag (off) | Run Cranelift's IR verifier on every compile (always on in tests and developer builds) |

## Idle park

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_IDLE` | flag (on) | Park a CPU that spins in the guest's idle loop (0: never park; also `[debug] no_idle`, monitor `idle`) |
| `IRIS_IDLE_PEER_US` | number | Park length while another CPU runs, in us |
| `IRIS_IDLE_SLICE_US` | number | Park length when every CPU idles, in us |
| `IRIS_IDLE_WARMUP_SECS` | number | Seconds of boot before idle loops are learned |

## Memory

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_MEM_PPMEM_BACKEND` | text | macOS: `mach` maps guest RAM with Mach VM calls instead of mmap |

## Graphics

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_GFX_JIT` | flag (on) | The pixel JITs of every board (0: interpreters only; per board: IRIS_<BOARD>_JIT) |

## Newport (REX3)

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_REX_GPU_STATS` | flag (off) | Count the resident GPU unit's work in detail |
| `IRIS_REX_JIT_PROFILE` | text | Where the REX3 shader profile is kept (default ~/.iris/rex-jit-profile.bin) |

## GR2

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_GR2_JIT` | text | RE3 span JIT: off, sync, async (default; tests: off) |
| `IRIS_GR2_JIT_DISASM` | flag (off) | Print each compiled RE3 shader |

## IMPACT (MGRAS)

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_MGRAS_BIN_EDGES` | flag (on) | GPU unit: test triangle spans per tile when binning (0: boxes only) |
| `IRIS_MGRAS_ENGINES` | number | Raster threads, 1, 2 or 4 (default: 2 on Maximum IMPACT, else 1) |
| `IRIS_MGRAS_JIT` | text | RSS raster JIT: off, sync, async (default; tests: off) |
| `IRIS_MGRAS_JIT_DISASM` | flag (off) | Print each compiled RSS shader |

## O2 (CRIME)

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_CRIME_JIT` | text | Rendering engine JIT: off, sync, async (default; tests: off) |
| `IRIS_CRIME_JIT_DISASM` | flag (off) | Print each compiled kernel |
| `IRIS_CRIME_JIT_KEYS` | flag (off) | Print each key the JIT compiles (for the built-in kernel list) |
| `IRIS_CRIME_NATIVE` | flag (on) | Built-in compiled kernels for the common keys (0: off) |
| `IRIS_CRIME_RE_LAG_US` | number | Testing: hold the rendering engine back this many us per batch |

## VPro

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_VPRO_BACKEND` | text | `inline`: draw on the front-end thread, no raster threads |
| `IRIS_VPRO_BIN_EDGES` | flag (on) | GPU unit: test triangle edges per tile when binning (0: boxes only) |
| `IRIS_VPRO_SHADER` | text | `inline`: shade on the raster thread, no shader workers |
| `IRIS_VPRO_TILE_CACHE` | flag (off) | GPU unit: cache tiles in workgroup memory |
| `IRIS_VPRO_TRACE_WAITS` | flag (off) | GPU unit: count what made the CPU wait or flush |

## Host GPU (wgpu)

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_WGPU_ADAPTER` | text | Pick the GPU whose name contains this |
| `IRIS_WGPU_BATCH_LOG` | text | File each batch is logged to |
| `IRIS_WGPU_BATCH_TIMING` | flag (off) | Time each batch's passes |
| `IRIS_WGPU_DUMP` | text | Write each compiled shader's WGSL to this directory |
| `IRIS_WGPU_LOAD` | text | Load shaders' WGSL from this directory instead (edited dumps) |
| `IRIS_WGPU_SUBGROUPS` | flag (on) | Use subgroup operations where the GPU has them (0: never) |
| `IRIS_WGPU_WARP_DLL` | text | Windows: the WARP software rasteriser DLL to load |

## Host OpenGL (hostgl)

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_HOSTGL_CALLS` | text | Log the GL calls whose names contain this |
| `IRIS_HOSTGL_INLINE` | flag (off) | Run GL calls on the CPU thread instead of the GL thread |
| `IRIS_HOSTGL_QOS` | text | macOS thread classes for the frame path: on (default), quiet (no report), off |
| `IRIS_HOSTGL_STRINGS` | text | `host`: give the guest the host's GL strings, not ours |
| `IRIS_HOSTGL_SURFACES` | flag (on) | macOS: draw into IOSurfaces (0: read pixels back) |

## Audio

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_AUDIO_CAPTURE_HAL2` | text | Indy/Indigo2: copy HAL2's output to this WAV file |
| `IRIS_AUDIO_CAPTURE_ICE1724` | text | Copy the ICE1724 card's output to this WAV file |
| `IRIS_AUDIO_CAPTURE_MACE` | text | O2: copy MACE audio's output to this WAV file |
| `IRIS_AUDIO_CAPTURE_MIDI` | text | Copy the MIDI synthesiser's output to this WAV file |
| `IRIS_AUDIO_CAPTURE_RAD1` | text | Octane and later: copy RAD1's output to this WAV file |
| `IRIS_AUDIO_DUMP` | text | Record every sound card's output as WAV here |
| `IRIS_AUDIO_LOOPBACK` | text | Testing: feed this WAV file to the guest's audio input |

## Machine

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_CHD_DIFF_DIR` | text | Where a compressed CHD's writes go (default: beside it) |
| `IRIS_EXIT_ON_POWEROFF` | flag (on) | Exit the process when the guest powers off (0: stay; the GUI sets it) |
| `IRIS_SNAPSHOT_SKIP_CHECK` | flag (off) | Load a snapshot even when its disks do not match |

## Network

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_NET_NFS_TRACE` | flag (off) | Log every NFS request the built-in server answers |

## Remote access

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_CI_SOCKET` | text | iris-ci: the socket to talk to (default: the config's) |
| `IRIS_VNC_PASSWORD` | text | VNC password (prefer IRIS_VNC_PASSWORD_FILE) |
| `IRIS_VNC_PASSWORD_FILE` | text | File holding the VNC password |

## Diagnostics

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_CRASH_DIAG` | flag (on) | Windows: install the crash exception handlers (0: skip them; the panic hook stays) |
| `IRIS_CRASH_SELFTEST` | text | Crash on purpose at startup (segv, abort, panic) to test the diagnosis |

## Tests, replays and benchmarks

| Variable | Kind | What it does |
|---|---|---|
| `IRIS_CRIME_BIN` | number | O2 engine tests: bin size |
| `IRIS_CRIME_GOURAUD` | text | O2 replay: `frac,vertex` of the Gouraud setup to print |
| `IRIS_CRIME_JIT_CASES` | number | O2 JIT tests: number of cases |
| `IRIS_CRIME_REPLAY` | text | O2 rendering engine replay test: the recording |
| `IRIS_CRIME_REPLAY_BUF` | number | O2 replay: the buffer to show (1 or 2) |
| `IRIS_CRIME_REPLAY_HALF` | text | O2 replay: lo or hi half of a double-pix window |
| `IRIS_CRIME_REPLAY_LOW` | flag (off) | O2 replay: the low buffer |
| `IRIS_CRIME_REPLAY_PNG` | text | O2 replay: write the final screen here |
| `IRIS_CRIME_REPLAY_PRELOAD` | text | O2 replay: memory to load first |
| `IRIS_CRIME_REPLAY_PRELOAD_EVERY` | number | O2 replay: reload it every this many entries |
| `IRIS_CRIME_REPLAY_PX` | text | O2 replay: print this pixel |
| `IRIS_CRIME_SPEED` | text | O2 rendering engine speed test: the trace to time |
| `IRIS_CRIME_SPEED_KEYS` | text | O2 speed test: the keys |
| `IRIS_CRIME_SPEED_PASSES` | number | O2 speed test: passes |
| `IRIS_CRIME_SPEED_PROGRESS` | number | O2 speed test: report progress every this many writes |
| `IRIS_CRIME_THREADS` | number | O2 engine tests: worker threads |
| `IRIS_GR2_BENCH_N` | number | GR2 bench: iterations |
| `IRIS_GR2_JIT_SEED` | number | GR2 JIT sweep: random seed |
| `IRIS_GR2_JIT_SWEEP` | text | GR2 JIT sweep: step factor (a decimal, e.g. 0.35) |
| `IRIS_GR2_REPLAY` | text | GR2 replay test: the trace |
| `IRIS_GR2_REPLAY_OUT` | text | GR2 replay: write the final screen here |
| `IRIS_KONA_GL_RECORDING` | text | KONA replay: the GL demo recording |
| `IRIS_KONA_PROGRESS` | number | KONA replay: print progress every N records |
| `IRIS_KONA_QUAKE_RECORDING` | text | KONA replay: the Quake recording |
| `IRIS_KONA_RECORDINGS` | text | KONA replay: directory of recordings |
| `IRIS_KONA_SHOT_DIR` | text | KONA replay: screenshot directory |
| `IRIS_KONA_STOP_AT` | number | KONA replay: stop at this entry |
| `IRIS_MGRAS_GPU_CHECK_EACH` | flag (off) | IMPACT GPU tests: compare after every record |
| `IRIS_MGRAS_JIT_N` | number | IMPACT JIT bench: iterations |
| `IRIS_MGRAS_JIT_SEED` | number | IMPACT JIT sweep: random seed |
| `IRIS_MGRAS_JIT_SWEEP` | text | IMPACT JIT sweep: step factor (a decimal, e.g. 0.35) |
| `IRIS_MGRAS_REBASELINE` | text | IMPACT rebaseline: the recording whose pinned hashes to rewrite |
| `IRIS_MGRAS_REBASELINE_OUT` | text | IMPACT recordings: where rebaselined hashes go |
| `IRIS_MGRAS_REPLAY` | text | IMPACT replay test: the recording |
| `IRIS_MGRAS_REPLAY_BOARD` | text | IMPACT replay: high or max |
| `IRIS_MGRAS_REPLAY_DUMP` | text | IMPACT replay: dump directory |
| `IRIS_MGRAS_REPLAY_DUMP_AT` | number | IMPACT replay: dump the planes at this entry |
| `IRIS_MGRAS_REPLAY_GPU` | flag (off) | IMPACT replay: on the GPU unit |
| `IRIS_MGRAS_REPLAY_HASHES_IN` | text | IMPACT replay: compare against these hashes |
| `IRIS_MGRAS_REPLAY_HASHES_OUT` | text | IMPACT replay: write hashes here |
| `IRIS_MGRAS_REPLAY_INIT` | text | IMPACT replay: state to start from |
| `IRIS_MGRAS_REPLAY_NOCHECK` | flag (off) | IMPACT replay: do not compare hashes |
| `IRIS_MGRAS_REPLAY_NOSCAN` | flag (off) | IMPACT replay: skip scan-out |
| `IRIS_MGRAS_REPLAY_OCTANE` | flag (off) | IMPACT replay: as the Octane's board |
| `IRIS_MGRAS_REPLAY_OUT` | text | IMPACT replay: write the final screen here |
| `IRIS_MGRAS_REPLAY_TRACE` | text | IMPACT replay: trace file |
| `IRIS_MGRAS_REPLAY_TRACE_MASK` | text | IMPACT replay: trace categories |
| `IRIS_MGRAS_REPLAY_WARM` | flag (off) | IMPACT replay: run twice, time the second |
| `IRIS_MGRAS_SIZE_PROBE` | text | IMPACT size probe test: the recording to measure |
| `IRIS_MGRAS_TEST_BOARD` | text | IMPACT tests: the board model |
| `IRIS_REX_CORPUS_IO_DIR` | text | REX3 corpus I/O tests: the directory |
| `IRIS_REX_CORPUS_MUTATOR_EXPECT` | text | REX3 corpus mutator test: expected outcome |
| `IRIS_REX_CORPUS_MUTATOR_LINK` | text | REX3 corpus mutator test: link to create |
| `IRIS_REX_CORPUS_MUTATOR_TARGET` | text | REX3 corpus mutator test: its target |
| `IRIS_REX_CORPUS_OUT` | text | REX3 corpus: write generated cases here |
| `IRIS_REX_GPU_BACKEND` | text | REX3 tests: the wgpu backend for the resident unit |
| `IRIS_REX_REPLAY` | text | REX3 replay test: the recording |
| `IRIS_REX_REPLAY_ENGINE` | text | REX3 replay: interp, jit or resident |
| `IRIS_REX_REPLAY_LIMIT` | number | REX3 replay: stop after this many entries |
| `IRIS_REX_REPLAY_NOCHECK` | flag (off) | REX3 replay: do not compare checkpoints |
| `IRIS_REX_REPLAY_OUT` | text | REX3 replay: write the final screen here |
| `IRIS_REX_REPLAY_STATE` | text | REX3 replay: dump the register state here |
| `IRIS_REX_REPLAY_TRACE` | text | REX3 replay: write the annotated trace to this file |
| `IRIS_REX_RESIDENT_BACKEND` | text | REX3 resident tests: the wgpu backend (default auto) |
| `IRIS_REX_RESIDENT_PROFILE` | flag (off) | REX3 resident replay: print a profile |
| `IRIS_REX_RESIDENT_REPLAY` | text | REX3 resident replay: the recording |
| `IRIS_REX_RESIDENT_REPLAY_FRAMES` | number | REX3 resident replay: frames to run |
| `IRIS_REX_RESIDENT_REPLAY_LIMIT` | number | REX3 resident replay: stop after this many entries |
| `IRIS_TEST_6DOF` | text | Magellan test: the 6DOF device to read |
| `IRIS_TEST_BENCH_CASE` | text | Benchmarks: the case to run |
| `IRIS_TEST_BENCH_ELF` | text | Benchmark accuracy test: the ELF to run |
| `IRIS_TEST_BENCH_MB` | number | Benchmarks: megabytes |
| `IRIS_TEST_BENCH_N` | number | Benchmarks: iterations |
| `IRIS_TEST_BENCH_RESULTS` | text | Benchmark accuracy test: where the results go |
| `IRIS_TEST_BENCH_SCENE` | text | VPro raster bench: the scene |
| `IRIS_TEST_BENCH_SECS` | text | Benchmarks: seconds to run (a decimal, e.g. 0.5) |
| `IRIS_TEST_CAPTURE` | text | Host audio tests: capture to this file |
| `IRIS_TEST_CPU_ELF` | text | cpu-tests: the ELF to run |
| `IRIS_TEST_GPU` | text | GPU tests: require (fail without a GPU), software (accept a software adapter), skip (open none); default: skip without one |
| `IRIS_TEST_HOT_PATH_BINARY` | text | Hot-path check: the binary to inspect |
| `IRIS_TEST_HTTP_URL` | text | HTTP disk test: the image URL |
| `IRIS_TEST_IP30_PROM` | text | Octane tests: this PROM file instead of the built-in one |
| `IRIS_TEST_JIT_GPR_CACHE_MODE` | text | Equivalence tests: GPR cache mode to compile with (e.g. 31h) |
| `IRIS_TEST_KILL_CHD` | text | Block-node kill test: the CHD the child writes (set by the parent) |
| `IRIS_TEST_MIDI` | text | Host MIDI test: the port to open |
| `IRIS_TEST_PERFETTO_DEMO` | text | Write the Perfetto demo trace to this file |
| `IRIS_TEST_PRINT_CI_SOCKET` | flag (off) | Config test: print the resolved CI socket |
| `IRIS_TEST_PROM_DIR` | text | Real PROM files for the PROM loading test (default ignore/proms) |
| `IRIS_TEST_SUITE_JUNIT` | text | Guest suites: write JUnit XML here |
| `IRIS_TEST_SUITE_TIMEOUT` | number | Guest suites: seconds before a run is killed |
| `IRIS_TEST_TTY` | text | Host serial test: the tty to open |
| `IRIS_TEST_WGPU_BACKEND` | text | wgpu tests: vulkan, dx12, metal, gl |
| `IRIS_VPRO_GOLDEN` | text | VPro golden tests: `tolerance` accepts a moved hash within the scene's limits |
| `IRIS_VPRO_GOLDEN_BLESS` | flag (off) | VPro golden: rewrite the pinned images |
| `IRIS_VPRO_GOLDEN_OUT` | text | VPro golden: output directory |
| `IRIS_VPRO_GOLDEN_SCENE` | text | VPro golden: the scene |
| `IRIS_VPRO_GPU` | flag (off) | VPro tests: every board on the GPU unit |
| `IRIS_VPRO_LINETEST_OUT` | text | VPro line test: output file |
| `IRIS_VPRO_PARITY_DIR` | text | VPro GPU parity: output directory |
| `IRIS_VPRO_REPLAY` | text | VPro replay test: the recording |
| `IRIS_VPRO_REPLAY_BLESS` | flag (off) | VPro replay: rewrite the pinned results |
| `IRIS_VPRO_REPLAY_DIR` | text | VPro replay: directory of recordings |
| `IRIS_VPRO_REPLAY_DUMP` | text | VPro replay: dump directory |
| `IRIS_VPRO_REPLAY_EVERY` | number | VPro replay: check every this many |
| `IRIS_VPRO_REPLAY_GPU` | flag (off) | VPro replay: on the GPU unit |
| `IRIS_VPRO_REPLAY_LAZY` | flag (off) | VPro replay: lazy GPU sync |
| `IRIS_VPRO_REPLAY_LIMIT` | number | VPro replay: stop after this many words |
| `IRIS_VPRO_REPLAY_OUT` | text | VPro replay: write the final screen here |
| `IRIS_VPRO_REPLAY_POOL` | text | VPro threaded replay: `<threads>,<tile>` (default 2,32) |
| `IRIS_VPRO_REPLAY_REQUIRE` | flag (off) | VPro replay: fail when recordings are missing |
| `IRIS_VPRO_REPLAY_SHOTS` | text | VPro replay: screenshot directory |
| `IRIS_VPRO_REPLAY_THREADS` | flag (off) | VPro replay: run on the raster and back-end threads |
| `IRIS_VPRO_REPLAY_TICK` | number | VPro replay: end a slice every N stores |
| `IRIS_VPRO_REPLAY_TRACE` | text | VPro replay: trace file |
| `IRIS_VPRO_REPLAY_WRITES` | text | VPro replay: log memory writes here |
| `IRIS_VPRO_SCANOUT` | text | VPro display bench: comma-separated .scan captures to compose |
| `IRIS_VPRO_SCANOUT_PNG` | text | VPro display bench: write the frame here |
