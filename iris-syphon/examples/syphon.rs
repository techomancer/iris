//! `syphon list`, `syphon send NAME [SECONDS]` (a moving picture) and
//! `syphon take APP/NAME [SECONDS [FILE.ppm]]`: Syphon without the emulator.

#[cfg(target_os = "macos")]
fn main() {
    use std::time::{Duration, Instant};
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFRunLoopDefaultMode: *const std::ffi::c_void;
        fn CFRunLoopRunInMode(mode: *const std::ffi::c_void, seconds: f64, after: u8) -> i32;
    }
    let turn = |s: f64| {
        let t = Instant::now();
        unsafe { CFRunLoopRunInMode(kCFRunLoopDefaultMode, s, 0) };
        std::thread::sleep(Duration::from_secs_f64(s).saturating_sub(t.elapsed()));
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |n: usize| args.get(n).map_or("", |s| s.as_str());
    let until = Instant::now() + Duration::from_secs(arg(2).parse().unwrap_or(5));
    match arg(0) {
        "send" => {
            let s = iris_syphon::Server::new(arg(1)).expect("no server");
            let (w, h, stride) = (640usize, 480usize, 700usize);
            let mut n = 0usize;
            let mut p = vec![0u32; stride * h];
            while Instant::now() < until {
                for y in 0..h {
                    // Red on top, blue below, a green bar moving across.
                    p[y * stride..][..w].fill(if y < h / 2 { 0xff00_00ff } else { 0xffff_0000 });
                    p[y * stride + n * 4 % (w - 8)..][..8].fill(0xff00_ff00);
                }
                assert!(s.publish(&p, stride, w, h));
                n += 1;
                turn(1.0 / 60.0);
            }
            println!("sent {n} frames, somebody watching: {}", s.has_clients());
        }
        "take" => {
            let (app, name) = iris_syphon::split_name(arg(1));
            let (mut c, mut buf, mut n, mut last) = (None, Vec::new(), 0, None);
            while Instant::now() < until {
                if c.is_none() {
                    c = iris_syphon::Client::new(app, name);
                }
                if let Some(size) = c.as_ref().and_then(|c| c.frame(&mut buf)) {
                    n += 1;
                    last = Some((size, buf[1], buf[(size.0 * (size.1 - 1)) as usize + 1]));
                }
                turn(0.004);
            }
            match last {
                Some(((w, h), top, bottom)) => {
                    println!("took {n} frames of {w}x{h}, top left {top:08x}, bottom left {bottom:08x}");
                    if !arg(3).is_empty() {
                        let mut f = format!("P6 {w} {h} 255\n").into_bytes();
                        f.extend(buf[..(w * h) as usize].iter().flat_map(|c| [(c >> 16) as u8, (c >> 8) as u8, *c as u8]));
                        std::fs::write(arg(3), f).unwrap();
                    }
                }
                None => println!("took nothing"),
            }
        }
        _ => {
            iris_syphon::servers();
            turn(1.0);
            println!("{}", iris_syphon::servers().join("\n"));
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {}
