//! A Syphon server as an emulated video input takes it, without a machine:
//! `cargo run -p iris-syphon --example syphon -- send Test 20` in one shell,
//! `cargo run --features syphon --example syphon_source -- syphon/Test` in
//! another. An example and not a test because macOS tells a process of the
//! servers there are on its main thread, which a test does not have.

#[cfg(not(all(feature = "syphon", target_os = "macos")))]
fn main() {
    eprintln!("needs macOS and the syphon feature");
}

#[cfg(all(feature = "syphon", target_os = "macos"))]
fn main() {
    use iris::dev::camera::{CameraSource, Fit};
    use iris::video_source::{VideoSource, VideoStandard};
    extern "C" {
        static kCFRunLoopDefaultMode: *const std::ffi::c_void;
        fn CFRunLoopRunInMode(mode: *const std::ffi::c_void, seconds: f64, after: u8) -> i32;
    }
    let name = std::env::args().nth(1).expect("which server: App/Name");
    let t = std::thread::spawn(move || {
        let c = CameraSource::syphon(VideoStandard::Ntsc, &name, (720, 243), Fit::Letterbox).unwrap();
        for _ in 0..10 {
            let t = std::time::Instant::now();
            let f = (0..60).map(|_| c.next_field()).last().unwrap();
            // U Y V Y at the left edge, a tenth of the way down and up.
            let at = |y: usize| &f.pixels[y * 1440..][..4];
            println!("60 fields in {:.2} s; top {:?}, bottom {:?}; {}", t.elapsed().as_secs_f64(), at(24), at(219), c.status());
        }
    });
    while !t.is_finished() {
        unsafe { CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.1, 0) };
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    t.join().unwrap();
}
