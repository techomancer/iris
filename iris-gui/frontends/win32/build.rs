// Bake the release version into APP_VERSION at compile time.
//
// In CI, RELEASE_VERSION is set to the date-stamped tag (e.g. "2025-06-09-02-00").
// Locally, it falls back to the Cargo.toml version with a "-dev" suffix so
// debug builds are distinguishable from releases.
//
// The rerun-if-env-changed directives are required: without them, Cargo's
// build-script caching would keep APP_VERSION frozen at whatever value was
// baked on the first compile, even after RELEASE_VERSION changes between
// the `cargo test` and `cargo build` steps in CI.
fn main() {
    println!("cargo:rerun-if-env-changed=RELEASE_VERSION");
    println!("cargo:rerun-if-env-changed=CARGO_PKG_VERSION");

    let version = std::env::var("RELEASE_VERSION")
        .unwrap_or_else(|_| std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".into()));

    let profile = std::env::var("PROFILE").unwrap_or_default();
    let full_version = if profile == "debug" && std::env::var("RELEASE_VERSION").is_err() {
        format!("{}-dev", version)
    } else {
        version
    };

    println!("cargo:rustc-env=APP_VERSION={}", full_version);

    // Git resolves these paths for both regular checkouts and worktrees.
    for path in ["HEAD", "refs", "packed-refs"] {
        if let Some(path) = git_output(&["rev-parse", "--git-path", path]) {
            if std::path::Path::new(&path).exists() {
                println!("cargo:rerun-if-changed={path}");
            }
        }
    }

    let commit = git_output(&["rev-parse", "--short=8", "HEAD"])
        .unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=APP_COMMIT={commit}");
    if std::env::var("CARGO_CFG_WINDOWS").is_ok() {
        resources();
    }

}

fn git_output(args: &[&str]) -> Option<String> {
    let output = std::process::Command::new("git")
        .args(args)
        .current_dir(std::env::var("CARGO_MANIFEST_DIR").ok()?)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8(output.stdout).ok()?.trim().to_owned();
    if value.is_empty() { None } else { Some(value) }
}

// The icon and the manifest; only a Windows build has a resource compiler.
#[cfg(windows)]
#[allow(dead_code)]
fn resources() {
    println!("cargo:rerun-if-changed=app.rc");
    println!("cargo:rerun-if-changed=app.manifest");
    find_rc();
    // Required, not optional: without the manifest Windows loads the old
    // common controls, which lack TaskDialogIndirect and the subclassing
    // calls, and the program stops at start with "entry point not found".
    if let Err(e) = embed_resource::compile("app.rc", embed_resource::NONE).manifest_required() {
        panic!("the icon and the manifest could not be compiled into iris-win32: {e}");
    }
}

/// embed-resource looks for rc.exe through the registry and does not always
/// find it (a newer Visual Studio, a build script run from `cargo test`), and
/// a binary built without the manifest cannot start. When neither `RC` nor
/// the PATH names one, use the newest Windows SDK's, built for this host.
#[cfg(windows)]
fn find_rc() {
    println!("cargo:rerun-if-env-changed=RC");
    if std::env::var_os("RC").is_some() || std::process::Command::new("rc.exe").arg("/?").output().is_ok() {
        return;
    }
    let host = if cfg!(target_arch = "aarch64") { "arm64" } else { "x64" };
    let roots = ["ProgramFiles(x86)", "ProgramFiles"].iter().filter_map(std::env::var_os).map(|r| std::path::PathBuf::from(r).join("Windows Kits").join("10").join("bin"));
    let mut found: Vec<std::path::PathBuf> = roots
        .filter_map(|bin| std::fs::read_dir(bin).ok())
        .flatten()
        .flatten()
        .map(|version| version.path().join(host).join("rc.exe"))
        .filter(|rc| rc.is_file())
        .collect();
    // The version folders are named 10.0.N.0; the newest sorts last.
    found.sort();
    if let Some(rc) = found.pop() {
        println!("cargo:warning=using {}", rc.display());
        std::env::set_var("RC", rc);
    }
}

#[cfg(not(windows))]
#[allow(dead_code)]
fn resources() {}
