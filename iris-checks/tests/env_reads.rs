//! Every IRIS environment variable is read through the `iris-env` registry.
//!
//! A variable read with `std::env::var` and friends is missing from
//! `iris --env` and `clanker/env.md`, ignores a value the GUI or a test set
//! through the registry, and takes its own view of what "off" means. This
//! scans every `.rs` file in the workspace outside `iris-env/` (the registry
//! itself) and `iris-gui/` (its own `IRIS_GUI_*` and platform variables) for
//! `var`, `var_os`, `set_var` or `remove_var` called with a literal `IRIS_`
//! name, or with a name the registry replaced. Read through the static
//! instead (`iris_env::IDLE.on()`); a child process gets one on its
//! `Command` as `.env(iris_env::X.name, ..)`. A test's own re-exec marker
//! held in a constant (`const CHILD: &str = ..`) is not a literal and passes.
//!
//! Not ignored: it reads only sources, so it needs no build of iris.

use regex::Regex;
use std::path::{Path, PathBuf};

/// The names the registry replaced that lacked the `IRIS_` prefix.
const OLD_NAMES: &str = "
    GR2_JIT_DISASM GR4_JIT_DISASM MGRAS_BIN_EDGES CRM_JIT_DISASM CRM_JIT_KEYS VPRO_BIN_EDGES
    VPRO_TILE_CACHE VPRO_GPU_TRACE_WAITS WGPU_ADAPTER_NAME WGPU_NO_SUBGROUPS WGPU_BATCH_TIMING
    WGPU_BATCH_LOG WGPU_TEST_BACKEND BENCH_N BENCH_MB BENCH_SECS BENCH_CASE BENCH_SCENE
    REX3_REPLAY REX3_REPLAY_OUT REX3_REPLAY_ENGINE REX3_REPLAY_LIMIT REX3_REPLAY_NOCHECK
    REX3_REPLAY_STATE REX3_REPLAY_TRACE REX3_GPU_BACKEND REX3_RESIDENT_BACKEND
    REX3_RESIDENT_REPLAY REX3_RESIDENT_REPLAY_LIMIT REX3_RESIDENT_REPLAY_FRAMES
    REX3_RESIDENT_PROFILE REX3_CORPUS_OUT REX3_CORPUS_IO_DIR REX3_CORPUS_MUTATOR_LINK
    REX3_CORPUS_MUTATOR_TARGET REX3_CORPUS_MUTATOR_EXPECT REX3_DMA_BATCH_R REX3_DMA_BATCH_W
    REX3_DMA_PURE_GO GR2_REPLAY GR2_REPLAY_OUT GR2_BENCH_N GR2_JIT_SEED GR2_JIT_SWEEP
    MGRAS_REPLAY MGRAS_REPLAY_OUT MGRAS_REPLAY_BOARD MGRAS_REPLAY_OCTANE MGRAS_REPLAY_GPU
    MGRAS_REPLAY_WARM MGRAS_REPLAY_INIT MGRAS_REPLAY_TRACE MGRAS_REPLAY_TRACE_MASK
    MGRAS_REPLAY_NOCHECK MGRAS_REPLAY_NOSCAN MGRAS_REPLAY_HASHES_IN MGRAS_REPLAY_HASHES_OUT
    MGRAS_REPLAY_DUMP_AT MGRAS_REPLAY_DUMP MGRAS_REBASELINE MGRAS_REBASELINE_OUT
    MGRAS_TEST_BOARD MGRAS_GPU_CHECK_EACH MGRAS_SIZE_PROBE GR4_JIT_SEED GR4_JIT_SWEEP
    RE_REPLAY RE_REPLAY_PNG RE_REPLAY_PRELOAD RE_REPLAY_PRELOAD_EVERY RE_REPLAY_HALF
    RE_REPLAY_LOW RE_REPLAY_BUF RE_REPLAY_PX RE_GOURAUD RE_SPEED RE_SPEED_KEYS RE_SPEED_PASSES
    RE_SPEED_PROGRESS RE_BIN RE_THREADS RE_WORDS CRM_JIT_CASES VPRO_GPU VPRO_REPLAY
    VPRO_REPLAY_OUT VPRO_REPLAY_DIR VPRO_REPLAY_GPU VPRO_REPLAY_LAZY VPRO_REPLAY_TICK
    VPRO_REPLAY_TRACE VPRO_REPLAY_THREADS VPRO_REPLAY_POOL VPRO_REPLAY_LIMIT VPRO_REPLAY_EVERY
    VPRO_REPLAY_SHOTS VPRO_REPLAY_DUMP VPRO_REPLAY_BLESS VPRO_REPLAY_REQUIRE VPRO_REPLAY_WRITES
    VPRO_PARITY_DIR VPRO_GOLDEN VPRO_GOLDEN_OUT VPRO_GOLDEN_SCENE VPRO_GOLDEN_BLESS VPRO_SCANOUT
    VPRO_SCANOUT_PNG LINETEST_OUT KONA_RECORDINGS KONA_SHOT_DIR KONA_STOP_AT KONA_PROGRESS
";

/// Directories not scanned: build output, local files, and the two crates
/// that may name variables directly.
fn skipped(name: &str) -> bool {
    name.starts_with("target") || name.starts_with('.') || matches!(name, "iris-env" | "iris-gui" | "ignore" | "third_party")
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        if p.is_dir() {
            if !skipped(&name) {
                walk(&p, out);
            }
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn iris_variables_are_read_through_the_registry() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let old: Vec<&str> = OLD_NAMES.split_whitespace().collect();
    let names = format!("IRIS_[A-Z0-9_]*|{}", old.join("|"));
    // Not a method (`.var(`), so `Command::env` and the like are not caught.
    let call = Regex::new(&format!(r#"(?:^|[^.\w])(?:var|var_os|set_var|remove_var)\s*\(\s*"({names})""#)).unwrap();
    let mut files = Vec::new();
    walk(root, &mut files);
    assert!(files.len() > 100, "found only {} source files under {}", files.len(), root.display());
    let mut bad = Vec::new();
    for f in &files {
        let Ok(text) = std::fs::read_to_string(f) else { continue };
        // Whole lines of comment may quote old code; leave them out, keeping
        // line numbers.
        let code: String = text
            .lines()
            .map(|l| if l.trim_start().starts_with("//") { "" } else { l })
            .collect::<Vec<_>>()
            .join("\n");
        for m in call.captures_iter(&code) {
            let at = m.get(1).unwrap().start();
            let line = code[..at].matches('\n').count() + 1;
            bad.push(format!("{}:{line}: {}", f.strip_prefix(root).unwrap().display(), &m[1]));
        }
    }
    assert!(
        bad.is_empty(),
        "environment variables read or set around the iris-env registry          (use the static in iris-env/src/vars.rs, adding one if it is new):\n  {}",
        bad.join("\n  ")
    );
}
