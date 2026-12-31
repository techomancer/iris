//! The table: every variable IRIS reads. Keep each area's entries together
//! and the help to one line; `clanker/env.md` is generated from it.

macro_rules! vars {
    (@one Flag $id:ident = $n:literal, $a:ident, $d:literal, $h:literal) => {
        pub static $id: crate::Flag = crate::Flag::new($n, crate::Area::$a, $d, $h);
    };
    (@one $k:ident $id:ident = $n:literal, $a:ident, $h:literal) => {
        pub static $id: crate::$k = crate::$k::new($n, crate::Area::$a, $h);
    };
    ($( $k:ident $id:ident = $n:literal, $a:ident, $($rest:literal),+ ; )*) => {
        $( vars!(@one $k $id = $n, $a, $($rest),+); )*
        /// Every variable, in table order.
        pub static ALL: &[crate::Var] = &[ $( crate::Var::$k(&$id) ),* ];
    };
}

vars! {
    // ---- CPU and host ----
    Text CPU_SIMD = "IRIS_CPU_SIMD", Cpu, "`sse4.2`: use nothing above SSE4.2 even where the host has AVX2; default: what the host has";
    Flag CPU_FAVOUR = "IRIS_CPU_FAVOUR", Cpu, true, "macOS: serve the guest's processors, its timers and the threads that draw or carry video before other programs' ordinary work (0: like any thread)";
    Flag CPU_FETCH_VERIFY = "IRIS_CPU_FETCH_VERIFY", Cpu, true, "fetchverify builds: check each fetched word against memory (0: skip the check)";

    // ---- Idle park ----
    Flag IDLE = "IRIS_IDLE", Idle, true, "Park a CPU that spins in the guest's idle loop (0: never park; also `[debug] no_idle`, monitor `idle`)";
    Int IDLE_SLICE_US = "IRIS_IDLE_SLICE_US", Idle, "Park length when every CPU idles, in us";
    Int IDLE_PEER_US = "IRIS_IDLE_PEER_US", Idle, "Park length while another CPU runs, in us";
    Int IDLE_WARMUP_SECS = "IRIS_IDLE_WARMUP_SECS", Idle, "Seconds of boot before idle loops are learned";

    // ---- Memory ----
    Text MEM_PPMEM_BACKEND = "IRIS_MEM_PPMEM_BACKEND", Mem, "macOS: `mach` maps guest RAM with Mach VM calls instead of mmap";

    // ---- JIT (jitv2) ----
    Flag JIT_DISPATCH = "IRIS_JIT_DISPATCH", Jit, true, "Run compiled code (0: interpreter only, the compile pool still runs; monitor `j2 dispatch`)";
    Text JIT_OPT = "IRIS_JIT_OPT", Jit, "Cranelift optimisation level: none or speed (the default)";
    Text JIT_REGALLOC = "IRIS_JIT_REGALLOC", Jit, "Cranelift register allocator: single_pass or backtracking";
    Flag JIT_VERIFY = "IRIS_JIT_VERIFY", Jit, false, "Run Cranelift's IR verifier on every compile (always on in tests and developer builds)";
    Flag JIT_CLIF = "IRIS_JIT_CLIF", Jit, false, "Print each compiled region's Cranelift IR";
    Flag JIT_DISASM = "IRIS_JIT_DISASM", Jit, false, "Print each compiled region's host disassembly";
    Flag JIT_ATOMIC_GEN = "IRIS_JIT_ATOMIC_GEN", Jit, false, "Generate the multiprocessor (atomic) code shapes on one CPU too";
    Flag JIT_PIC = "IRIS_JIT_PIC", Jit, false, "Generate code that does not bake in the CPU core's address";
    Flag JIT_ENTRY_PREAMBLE = "IRIS_JIT_ENTRY_PREAMBLE", Jit, true, "Region entry preamble (0: off; monitor `j2 entrypre`)";
    Int JIT_GPRCACHE = "IRIS_JIT_GPRCACHE", Jit, "Loop GPR cache size in registers (0: off; monitor `j2 gprcache`)";
    Flag JIT_GPRCACHE_EVERYWHERE = "IRIS_JIT_GPRCACHE_EVERYWHERE", Jit, false, "Use the GPR cache outside loops too (testing)";
    Int JIT_INTRUN = "IRIS_JIT_INTRUN", Jit, "Integer run length the codegen batches (monitor `j2 intrun`)";
    Flag JIT_INLINE_MEM = "IRIS_JIT_INLINE_MEM", Jit, true, "Inline load/store fast paths (0: every access calls the memory helper)";
    Flag JIT_MEM_HELPERS = "IRIS_JIT_MEM_HELPERS", Jit, false, "Route inline memory misses through the shared helpers (monitor `j2 memhelpers`)";
    Flag JIT_BAKE_HOOKS = "IRIS_JIT_BAKE_HOOKS", Jit, false, "Bake debug hook checks into compiled code";
    Flag JIT_CACHE = "IRIS_JIT_CACHE", Jit, false, "Keep compiled pages on disk between runs (also `[jitv2] cache`)";
    Text JIT_CACHE_DIR = "IRIS_JIT_CACHE_DIR", Jit, "Where the compiled-page cache lives (also `[jitv2] cache_dir`; default: the user cache dir)";
    Int JIT_PAGES = "IRIS_JIT_PAGES", Jit, "Stress: cap the code arena at this many pages";
    Int JIT_ARENA_FLUSH_MB = "IRIS_JIT_ARENA_FLUSH_MB", Jit, "Stress: retire an arena after this many MB of code";
    Flag JIT_HASHSTATS = "IRIS_JIT_HASHSTATS", Jit, false, "Count compiled-page hash hits and misses";
    Text JIT_HASHSTATS_LOG = "IRIS_JIT_HASHSTATS_LOG", Jit, "File the hash statistics go to";
    Text JIT_CORPUS_DIR = "IRIS_JIT_CORPUS_DIR", Jit, "Write each compiled page's words here (for jitv2-analyze)";
    Flag JIT_CL_PROBE = "IRIS_JIT_CL_PROBE", Jit, false, "Developer: run the Cranelift probe at startup";
    Text JIT_CONST_MODE = "IRIS_JIT_CONST_MODE", Jit, "Developer: compile the constant-materialisation probe in this mode";
    Flag JIT_CONST_DUMP = "IRIS_JIT_CONST_DUMP", Jit, false, "Developer: print the constant probe's code";
    Flag JIT_PRINT_OFFSETS = "IRIS_JIT_PRINT_OFFSETS", Jit, false, "Developer: print the CPU core field offsets the codegen uses";

    // ---- Graphics, every board ----
    Flag GFX_JIT = "IRIS_GFX_JIT", Gfx, true, "The pixel JITs of every board (0: interpreters only; per board: IRIS_<BOARD>_JIT)";

    // ---- Newport (REX3) ----
    Text REX_JIT_PROFILE = "IRIS_REX_JIT_PROFILE", Rex, "Where the REX3 shader profile is kept (default ~/.iris/rex-jit-profile.bin)";
    Flag REX_GPU_STATS = "IRIS_REX_GPU_STATS", Rex, false, "Count the resident GPU unit's work in detail";

    // ---- GR2 ----
    Text GR2_JIT = "IRIS_GR2_JIT", Gr2, "RE3 span JIT: off, sync, async (default; tests: off)";
    Flag GR2_JIT_DISASM = "IRIS_GR2_JIT_DISASM", Gr2, false, "Print each compiled RE3 shader";

    // ---- IMPACT (MGRAS) ----
    Text MGRAS_JIT = "IRIS_MGRAS_JIT", Mgras, "RSS raster JIT: off, sync, async (default; tests: off)";
    Flag MGRAS_JIT_DISASM = "IRIS_MGRAS_JIT_DISASM", Mgras, false, "Print each compiled RSS shader";
    Int MGRAS_ENGINES = "IRIS_MGRAS_ENGINES", Mgras, "Raster threads, 1, 2 or 4 (default: 2 on Maximum IMPACT, else 1)";
    Flag MGRAS_BIN_EDGES = "IRIS_MGRAS_BIN_EDGES", Mgras, true, "GPU unit: test triangle spans per tile when binning (0: boxes only)";

    // ---- O2 (CRIME) ----
    Text CRIME_JIT = "IRIS_CRIME_JIT", Crime, "Rendering engine JIT: off, sync, async (default; tests: off)";
    Flag CRIME_NATIVE = "IRIS_CRIME_NATIVE", Crime, true, "Built-in compiled kernels for the common keys (0: off)";
    Flag CRIME_JIT_DISASM = "IRIS_CRIME_JIT_DISASM", Crime, false, "Print each compiled kernel";
    Flag CRIME_JIT_KEYS = "IRIS_CRIME_JIT_KEYS", Crime, false, "Print each key the JIT compiles (for the built-in kernel list)";
    Int CRIME_RE_LAG_US = "IRIS_CRIME_RE_LAG_US", Crime, "Testing: hold the rendering engine back this many us per batch";

    // ---- VPro ----
    Text VPRO_BACKEND = "IRIS_VPRO_BACKEND", Vpro, "`inline`: draw on the front-end thread, no raster threads";
    Text VPRO_SHADER = "IRIS_VPRO_SHADER", Vpro, "`inline`: shade on the raster thread, no shader workers";
    Flag VPRO_BIN_EDGES = "IRIS_VPRO_BIN_EDGES", Vpro, true, "GPU unit: test triangle edges per tile when binning (0: boxes only)";
    Flag VPRO_TILE_CACHE = "IRIS_VPRO_TILE_CACHE", Vpro, false, "GPU unit: cache tiles in workgroup memory";
    Flag VPRO_TRACE_WAITS = "IRIS_VPRO_TRACE_WAITS", Vpro, false, "GPU unit: count what made the CPU wait or flush";

    // ---- Host GPU (wgpu) ----
    Text WGPU_ADAPTER = "IRIS_WGPU_ADAPTER", Wgpu, "Pick the GPU whose name contains this";
    Flag WGPU_SUBGROUPS = "IRIS_WGPU_SUBGROUPS", Wgpu, true, "Use subgroup operations where the GPU has them (0: never)";
    Flag WGPU_BATCH_TIMING = "IRIS_WGPU_BATCH_TIMING", Wgpu, false, "Time each batch's passes";
    Text WGPU_BATCH_LOG = "IRIS_WGPU_BATCH_LOG", Wgpu, "File each batch is logged to";
    Text WGPU_DUMP = "IRIS_WGPU_DUMP", Wgpu, "Write each compiled shader's WGSL to this directory";
    Text WGPU_LOAD = "IRIS_WGPU_LOAD", Wgpu, "Load shaders' WGSL from this directory instead (edited dumps)";
    Text WGPU_WARP_DLL = "IRIS_WGPU_WARP_DLL", Wgpu, "Windows: the WARP software rasteriser DLL to load";

    // ---- Host OpenGL (hostgl) ----
    Text HOSTGL_QOS = "IRIS_HOSTGL_QOS", HostGl, "macOS thread classes for the frame path: on (default), quiet (no report), off";
    Flag HOSTGL_SURFACES = "IRIS_HOSTGL_SURFACES", HostGl, true, "macOS: draw into IOSurfaces (0: read pixels back)";
    Flag HOSTGL_INLINE = "IRIS_HOSTGL_INLINE", HostGl, false, "Run GL calls on the CPU thread instead of the GL thread";
    Text HOSTGL_STRINGS = "IRIS_HOSTGL_STRINGS", HostGl, "`host`: give the guest the host's GL strings, not ours";
    Text HOSTGL_CALLS = "IRIS_HOSTGL_CALLS", HostGl, "Log the GL calls whose names contain this";

    // ---- Audio ----
    Text AUDIO_DUMP = "IRIS_AUDIO_DUMP", Audio, "Record every sound card's output as WAV here";
    Text AUDIO_CAPTURE_HAL2 = "IRIS_AUDIO_CAPTURE_HAL2", Audio, "Indy/Indigo2: copy HAL2's output to this WAV file";
    Text AUDIO_CAPTURE_MACE = "IRIS_AUDIO_CAPTURE_MACE", Audio, "O2: copy MACE audio's output to this WAV file";
    Text AUDIO_CAPTURE_RAD1 = "IRIS_AUDIO_CAPTURE_RAD1", Audio, "Octane and later: copy RAD1's output to this WAV file";
    Text AUDIO_CAPTURE_ICE1724 = "IRIS_AUDIO_CAPTURE_ICE1724", Audio, "Copy the ICE1724 card's output to this WAV file";
    Text AUDIO_CAPTURE_MIDI = "IRIS_AUDIO_CAPTURE_MIDI", Audio, "Copy the MIDI synthesiser's output to this WAV file";
    Text AUDIO_LOOPBACK = "IRIS_AUDIO_LOOPBACK", Audio, "Testing: feed this WAV file to the guest's audio input";

    // ---- Machine ----
    Flag EXIT_ON_POWEROFF = "IRIS_EXIT_ON_POWEROFF", Machine, true, "Exit the process when the guest powers off (0: stay; the GUI sets it)";
    Text CHD_DIFF_DIR = "IRIS_CHD_DIFF_DIR", Machine, "Where a compressed CHD's writes go (default: beside it)";
    Flag SNAPSHOT_SKIP_CHECK = "IRIS_SNAPSHOT_SKIP_CHECK", Machine, false, "Load a snapshot even when its disks do not match";

    // ---- Network ----
    Flag NET_NFS_TRACE = "IRIS_NET_NFS_TRACE", Net, false, "Log every NFS request the built-in server answers";

    // ---- Remote access ----
    Text CI_SOCKET = "IRIS_CI_SOCKET", Remote, "iris-ci: the socket to talk to (default: the config's)";
    Text VNC_PASSWORD = "IRIS_VNC_PASSWORD", Remote, "VNC password (prefer IRIS_VNC_PASSWORD_FILE)";
    Text VNC_PASSWORD_FILE = "IRIS_VNC_PASSWORD_FILE", Remote, "File holding the VNC password";

    // ---- Diagnostics ----
    Flag CRASH_DIAG = "IRIS_CRASH_DIAG", Debug, true, "Windows: install the crash exception handlers (0: skip them; the panic hook stays)";
    Text CRASH_SELFTEST = "IRIS_CRASH_SELFTEST", Debug, "Crash on purpose at startup (segv, abort, panic) to test the diagnosis";

    // ---- Tests, replays and benchmarks ----
    Text TEST_GPU = "IRIS_TEST_GPU", Test, "GPU tests: require (fail without a GPU), software (accept a software adapter), skip (open none); default: skip without one";
    Text TEST_WGPU_BACKEND = "IRIS_TEST_WGPU_BACKEND", Test, "wgpu tests: vulkan, dx12, metal, gl";
    Text TEST_PROM_DIR = "IRIS_TEST_PROM_DIR", Test, "Real PROM files for the PROM loading test (default ignore/proms)";
    Text TEST_IP30_PROM = "IRIS_TEST_IP30_PROM", Test, "Octane tests: this PROM file instead of the built-in one";
    Text TEST_HTTP_URL = "IRIS_TEST_HTTP_URL", Test, "HTTP disk test: the image URL";
    Text TEST_TTY = "IRIS_TEST_TTY", Test, "Host serial test: the tty to open";
    Text TEST_MIDI = "IRIS_TEST_MIDI", Test, "Host MIDI test: the port to open";
    Text TEST_6DOF = "IRIS_TEST_6DOF", Test, "Magellan test: the 6DOF device to read";
    Flag TEST_PRINT_CI_SOCKET = "IRIS_TEST_PRINT_CI_SOCKET", Test, false, "Config test: print the resolved CI socket";
    Text TEST_CPU_ELF = "IRIS_TEST_CPU_ELF", Test, "cpu-tests: the ELF to run";
    Text TEST_BENCH_ELF = "IRIS_TEST_BENCH_ELF", Test, "Benchmark accuracy test: the ELF to run";
    Text TEST_BENCH_RESULTS = "IRIS_TEST_BENCH_RESULTS", Test, "Benchmark accuracy test: where the results go";
    Int TEST_SUITE_TIMEOUT = "IRIS_TEST_SUITE_TIMEOUT", Test, "Guest suites: seconds before a run is killed";
    Text TEST_SUITE_JUNIT = "IRIS_TEST_SUITE_JUNIT", Test, "Guest suites: write JUnit XML here";
    Text TEST_HOT_PATH_BINARY = "IRIS_TEST_HOT_PATH_BINARY", Test, "Hot-path check: the binary to inspect";
    Text TEST_KILL_CHD = "IRIS_TEST_KILL_CHD", Test, "Block-node kill test: the CHD the child writes (set by the parent)";
    Text TEST_JIT_GPR_CACHE_MODE = "IRIS_TEST_JIT_GPR_CACHE_MODE", Test, "Equivalence tests: GPR cache mode to compile with (e.g. 31h)";
    Text TEST_PERFETTO_DEMO = "IRIS_TEST_PERFETTO_DEMO", Test, "Write the Perfetto demo trace to this file";
    Text TEST_CAPTURE = "IRIS_TEST_CAPTURE", Test, "Host audio tests: capture to this file";
    Int TEST_BENCH_N = "IRIS_TEST_BENCH_N", Test, "Benchmarks: iterations";
    Int TEST_BENCH_MB = "IRIS_TEST_BENCH_MB", Test, "Benchmarks: megabytes";
    Text TEST_BENCH_SECS = "IRIS_TEST_BENCH_SECS", Test, "Benchmarks: seconds to run (a decimal, e.g. 0.5)";
    Text TEST_BENCH_CASE = "IRIS_TEST_BENCH_CASE", Test, "Benchmarks: the case to run";
    Text TEST_BENCH_SCENE = "IRIS_TEST_BENCH_SCENE", Test, "VPro raster bench: the scene";

    Text REX_REPLAY = "IRIS_REX_REPLAY", Test, "REX3 replay test: the recording";
    Text REX_REPLAY_OUT = "IRIS_REX_REPLAY_OUT", Test, "REX3 replay: write the final screen here";
    Text REX_REPLAY_ENGINE = "IRIS_REX_REPLAY_ENGINE", Test, "REX3 replay: interp, jit or resident";
    Int REX_REPLAY_LIMIT = "IRIS_REX_REPLAY_LIMIT", Test, "REX3 replay: stop after this many entries";
    Flag REX_REPLAY_NOCHECK = "IRIS_REX_REPLAY_NOCHECK", Test, false, "REX3 replay: do not compare checkpoints";
    Text REX_REPLAY_STATE = "IRIS_REX_REPLAY_STATE", Test, "REX3 replay: dump the register state here";
    Text REX_REPLAY_TRACE = "IRIS_REX_REPLAY_TRACE", Test, "REX3 replay: write the annotated trace to this file";
    Text REX_GPU_BACKEND = "IRIS_REX_GPU_BACKEND", Test, "REX3 tests: the wgpu backend for the resident unit";
    Text REX_RESIDENT_BACKEND = "IRIS_REX_RESIDENT_BACKEND", Test, "REX3 resident tests: the wgpu backend (default auto)";
    Text REX_RESIDENT_REPLAY = "IRIS_REX_RESIDENT_REPLAY", Test, "REX3 resident replay: the recording";
    Int REX_RESIDENT_REPLAY_LIMIT = "IRIS_REX_RESIDENT_REPLAY_LIMIT", Test, "REX3 resident replay: stop after this many entries";
    Int REX_RESIDENT_REPLAY_FRAMES = "IRIS_REX_RESIDENT_REPLAY_FRAMES", Test, "REX3 resident replay: frames to run";
    Flag REX_RESIDENT_PROFILE = "IRIS_REX_RESIDENT_PROFILE", Test, false, "REX3 resident replay: print a profile";
    Text REX_CORPUS_OUT = "IRIS_REX_CORPUS_OUT", Test, "REX3 corpus: write generated cases here";
    Text REX_CORPUS_IO_DIR = "IRIS_REX_CORPUS_IO_DIR", Test, "REX3 corpus I/O tests: the directory";
    Text REX_CORPUS_MUTATOR_LINK = "IRIS_REX_CORPUS_MUTATOR_LINK", Test, "REX3 corpus mutator test: link to create";
    Text REX_CORPUS_MUTATOR_TARGET = "IRIS_REX_CORPUS_MUTATOR_TARGET", Test, "REX3 corpus mutator test: its target";
    Text REX_CORPUS_MUTATOR_EXPECT = "IRIS_REX_CORPUS_MUTATOR_EXPECT", Test, "REX3 corpus mutator test: expected outcome";

    Text GR2_REPLAY = "IRIS_GR2_REPLAY", Test, "GR2 replay test: the trace";
    Text GR2_REPLAY_OUT = "IRIS_GR2_REPLAY_OUT", Test, "GR2 replay: write the final screen here";
    Int GR2_BENCH_N = "IRIS_GR2_BENCH_N", Test, "GR2 bench: iterations";
    Int GR2_JIT_SEED = "IRIS_GR2_JIT_SEED", Test, "GR2 JIT sweep: random seed";
    Text GR2_JIT_SWEEP = "IRIS_GR2_JIT_SWEEP", Test, "GR2 JIT sweep: step factor (a decimal, e.g. 0.35)";

    Text MGRAS_REPLAY = "IRIS_MGRAS_REPLAY", Test, "IMPACT replay test: the recording";
    Text MGRAS_REPLAY_OUT = "IRIS_MGRAS_REPLAY_OUT", Test, "IMPACT replay: write the final screen here";
    Text MGRAS_REPLAY_BOARD = "IRIS_MGRAS_REPLAY_BOARD", Test, "IMPACT replay: high or max";
    Flag MGRAS_REPLAY_OCTANE = "IRIS_MGRAS_REPLAY_OCTANE", Test, false, "IMPACT replay: as the Octane's board";
    Flag MGRAS_REPLAY_GPU = "IRIS_MGRAS_REPLAY_GPU", Test, false, "IMPACT replay: on the GPU unit";
    Flag MGRAS_REPLAY_WARM = "IRIS_MGRAS_REPLAY_WARM", Test, false, "IMPACT replay: run twice, time the second";
    Text MGRAS_REPLAY_INIT = "IRIS_MGRAS_REPLAY_INIT", Test, "IMPACT replay: state to start from";
    Text MGRAS_REPLAY_TRACE = "IRIS_MGRAS_REPLAY_TRACE", Test, "IMPACT replay: trace file";
    Text MGRAS_REPLAY_TRACE_MASK = "IRIS_MGRAS_REPLAY_TRACE_MASK", Test, "IMPACT replay: trace categories";
    Flag MGRAS_REPLAY_NOCHECK = "IRIS_MGRAS_REPLAY_NOCHECK", Test, false, "IMPACT replay: do not compare hashes";
    Flag MGRAS_REPLAY_NOSCAN = "IRIS_MGRAS_REPLAY_NOSCAN", Test, false, "IMPACT replay: skip scan-out";
    Text MGRAS_REPLAY_HASHES_IN = "IRIS_MGRAS_REPLAY_HASHES_IN", Test, "IMPACT replay: compare against these hashes";
    Text MGRAS_REPLAY_HASHES_OUT = "IRIS_MGRAS_REPLAY_HASHES_OUT", Test, "IMPACT replay: write hashes here";
    Int MGRAS_REPLAY_DUMP_AT = "IRIS_MGRAS_REPLAY_DUMP_AT", Test, "IMPACT replay: dump the planes at this entry";
    Text MGRAS_REPLAY_DUMP = "IRIS_MGRAS_REPLAY_DUMP", Test, "IMPACT replay: dump directory";
    Text MGRAS_REBASELINE = "IRIS_MGRAS_REBASELINE", Test, "IMPACT rebaseline: the recording whose pinned hashes to rewrite";
    Text MGRAS_REBASELINE_OUT = "IRIS_MGRAS_REBASELINE_OUT", Test, "IMPACT recordings: where rebaselined hashes go";
    Text MGRAS_TEST_BOARD = "IRIS_MGRAS_TEST_BOARD", Test, "IMPACT tests: the board model";
    Flag MGRAS_GPU_CHECK_EACH = "IRIS_MGRAS_GPU_CHECK_EACH", Test, false, "IMPACT GPU tests: compare after every record";
    Text MGRAS_SIZE_PROBE = "IRIS_MGRAS_SIZE_PROBE", Test, "IMPACT size probe test: the recording to measure";
    Int MGRAS_JIT_SEED = "IRIS_MGRAS_JIT_SEED", Test, "IMPACT JIT sweep: random seed";
    Text MGRAS_JIT_SWEEP = "IRIS_MGRAS_JIT_SWEEP", Test, "IMPACT JIT sweep: step factor (a decimal, e.g. 0.35)";
    Int MGRAS_JIT_N = "IRIS_MGRAS_JIT_N", Test, "IMPACT JIT bench: iterations";

    Text CRIME_REPLAY = "IRIS_CRIME_REPLAY", Test, "O2 rendering engine replay test: the recording";
    Text CRIME_REPLAY_PNG = "IRIS_CRIME_REPLAY_PNG", Test, "O2 replay: write the final screen here";
    Text CRIME_REPLAY_PRELOAD = "IRIS_CRIME_REPLAY_PRELOAD", Test, "O2 replay: memory to load first";
    Int CRIME_REPLAY_PRELOAD_EVERY = "IRIS_CRIME_REPLAY_PRELOAD_EVERY", Test, "O2 replay: reload it every this many entries";
    Text CRIME_REPLAY_HALF = "IRIS_CRIME_REPLAY_HALF", Test, "O2 replay: lo or hi half of a double-pix window";
    Flag CRIME_REPLAY_LOW = "IRIS_CRIME_REPLAY_LOW", Test, false, "O2 replay: the low buffer";
    Int CRIME_REPLAY_BUF = "IRIS_CRIME_REPLAY_BUF", Test, "O2 replay: the buffer to show (1 or 2)";
    Text CRIME_REPLAY_PX = "IRIS_CRIME_REPLAY_PX", Test, "O2 replay: print this pixel";
    Text CRIME_GOURAUD = "IRIS_CRIME_GOURAUD", Test, "O2 replay: `frac,vertex` of the Gouraud setup to print";
    Text CRIME_SPEED = "IRIS_CRIME_SPEED", Test, "O2 rendering engine speed test: the trace to time";
    Text CRIME_SPEED_KEYS = "IRIS_CRIME_SPEED_KEYS", Test, "O2 speed test: the keys";
    Int CRIME_SPEED_PASSES = "IRIS_CRIME_SPEED_PASSES", Test, "O2 speed test: passes";
    Int CRIME_SPEED_PROGRESS = "IRIS_CRIME_SPEED_PROGRESS", Test, "O2 speed test: report progress every this many writes";
    Int CRIME_BIN = "IRIS_CRIME_BIN", Test, "O2 engine tests: bin size";
    Int CRIME_THREADS = "IRIS_CRIME_THREADS", Test, "O2 engine tests: worker threads";
    Int CRIME_JIT_CASES = "IRIS_CRIME_JIT_CASES", Test, "O2 JIT tests: number of cases";

    Flag VPRO_GPU = "IRIS_VPRO_GPU", Test, false, "VPro tests: every board on the GPU unit";
    Text VPRO_REPLAY = "IRIS_VPRO_REPLAY", Test, "VPro replay test: the recording";
    Text VPRO_REPLAY_OUT = "IRIS_VPRO_REPLAY_OUT", Test, "VPro replay: write the final screen here";
    Text VPRO_REPLAY_DIR = "IRIS_VPRO_REPLAY_DIR", Test, "VPro replay: directory of recordings";
    Flag VPRO_REPLAY_GPU = "IRIS_VPRO_REPLAY_GPU", Test, false, "VPro replay: on the GPU unit";
    Flag VPRO_REPLAY_LAZY = "IRIS_VPRO_REPLAY_LAZY", Test, false, "VPro replay: lazy GPU sync";
    Int VPRO_REPLAY_TICK = "IRIS_VPRO_REPLAY_TICK", Test, "VPro replay: end a slice every N stores";
    Text VPRO_REPLAY_TRACE = "IRIS_VPRO_REPLAY_TRACE", Test, "VPro replay: trace file";
    Flag VPRO_REPLAY_THREADS = "IRIS_VPRO_REPLAY_THREADS", Test, false, "VPro replay: run on the raster and back-end threads";
    Text VPRO_REPLAY_POOL = "IRIS_VPRO_REPLAY_POOL", Test, "VPro threaded replay: `<threads>,<tile>` (default 2,32)";
    Int VPRO_REPLAY_LIMIT = "IRIS_VPRO_REPLAY_LIMIT", Test, "VPro replay: stop after this many words";
    Int VPRO_REPLAY_EVERY = "IRIS_VPRO_REPLAY_EVERY", Test, "VPro replay: check every this many";
    Text VPRO_REPLAY_SHOTS = "IRIS_VPRO_REPLAY_SHOTS", Test, "VPro replay: screenshot directory";
    Text VPRO_REPLAY_DUMP = "IRIS_VPRO_REPLAY_DUMP", Test, "VPro replay: dump directory";
    Flag VPRO_REPLAY_BLESS = "IRIS_VPRO_REPLAY_BLESS", Test, false, "VPro replay: rewrite the pinned results";
    Flag VPRO_REPLAY_REQUIRE = "IRIS_VPRO_REPLAY_REQUIRE", Test, false, "VPro replay: fail when recordings are missing";
    Text VPRO_REPLAY_WRITES = "IRIS_VPRO_REPLAY_WRITES", Test, "VPro replay: log memory writes here";
    Text VPRO_PARITY_DIR = "IRIS_VPRO_PARITY_DIR", Test, "VPro GPU parity: output directory";
    Text VPRO_GOLDEN = "IRIS_VPRO_GOLDEN", Test, "VPro golden tests: `tolerance` accepts a moved hash within the scene's limits";
    Text VPRO_GOLDEN_OUT = "IRIS_VPRO_GOLDEN_OUT", Test, "VPro golden: output directory";
    Text VPRO_GOLDEN_SCENE = "IRIS_VPRO_GOLDEN_SCENE", Test, "VPro golden: the scene";
    Flag VPRO_GOLDEN_BLESS = "IRIS_VPRO_GOLDEN_BLESS", Test, false, "VPro golden: rewrite the pinned images";
    Text VPRO_SCANOUT = "IRIS_VPRO_SCANOUT", Test, "VPro display bench: comma-separated .scan captures to compose";
    Text VPRO_SCANOUT_PNG = "IRIS_VPRO_SCANOUT_PNG", Test, "VPro display bench: write the frame here";
    Text VPRO_LINETEST_OUT = "IRIS_VPRO_LINETEST_OUT", Test, "VPro line test: output file";

    Text KONA_GL_RECORDING = "IRIS_KONA_GL_RECORDING", Test, "KONA replay: the GL demo recording";
    Text KONA_QUAKE_RECORDING = "IRIS_KONA_QUAKE_RECORDING", Test, "KONA replay: the Quake recording";
    Text KONA_RECORDINGS = "IRIS_KONA_RECORDINGS", Test, "KONA replay: directory of recordings";
    Text KONA_SHOT_DIR = "IRIS_KONA_SHOT_DIR", Test, "KONA replay: screenshot directory";
    Int KONA_STOP_AT = "IRIS_KONA_STOP_AT", Test, "KONA replay: stop at this entry";
    Int KONA_PROGRESS = "IRIS_KONA_PROGRESS", Test, "KONA replay: print progress every N records";
}
