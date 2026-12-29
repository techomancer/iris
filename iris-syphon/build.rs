fn main() {
    #[cfg(target_os = "macos")]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        syphon();
    }
}

/// Syphon's core (third_party/syphon) and the C interface over it.
#[cfg(target_os = "macos")]
fn syphon() {
    let root = std::path::Path::new("../third_party/syphon");
    let dir = root.join("Syphon");
    println!("cargo:rerun-if-changed={}", dir.display());
    println!("cargo:rerun-if-changed=src/shim.m");
    let mut b = cc::Build::new();
    b.include(root).include(&dir).flag("-fobjc-arc").flag("-include").flag(dir.join("Syphon_Prefix.pch"));
    // Syphon's own code is as it came.
    b.warnings(false).flag("-Wno-deprecated-declarations");
    b.file("src/shim.m");
    let mut files: Vec<_> = std::fs::read_dir(&dir).expect("third_party/syphon").map(|e| e.unwrap().path()).collect();
    files.sort();
    for f in files.iter().filter(|f| f.extension().is_some_and(|e| e == "m")) {
        b.file(f);
    }
    b.compile("iris_syphon");
    let mut c = cc::Build::new();
    c.include(&dir).warnings(false).flag("-Wno-deprecated-declarations").file(dir.join("SyphonDispatch.c"));
    c.compile("iris_syphon_dispatch");
    for f in ["Cocoa", "IOSurface", "CoreVideo"] {
        println!("cargo:rustc-link-lib=framework={f}");
    }
}
