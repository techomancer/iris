//! The capture loop of a Syphon server's picture: always its newest frame,
//! and black from when the server goes until it is back.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::{publish_argb, Shared};

/// Between looks for a new frame, and for a server that is not there.
const FRAME_POLL: Duration = Duration::from_millis(2);
const SERVER_POLL: Duration = Duration::from_millis(250);

pub(super) fn capture_loop(shared: Arc<Mutex<Shared>>, frame_w: u32, frame_h: u32, name: &str, running: Arc<AtomicBool>) {
    let (app, server) = iris_syphon::split_name(name);
    let mut pixels = Vec::new();
    let mut said = false;
    while running.load(Ordering::Relaxed) {
        let Some(client) = iris_syphon::Client::new(app, server) else {
            if !std::mem::replace(&mut said, true) {
                eprintln!("camera: no Syphon server {name} yet; the picture is black until there is");
            }
            std::thread::sleep(SERVER_POLL);
            continue;
        };
        eprintln!("camera: taking Syphon server {name}");
        said = false;
        let mut looked = Instant::now();
        while running.load(Ordering::Relaxed) {
            if let Some((w, h)) = client.frame(&mut pixels) {
                if w >= 2 && h > 0 {
                    shared.lock().capture_res = Some((w, h));
                    publish_argb(&shared, &pixels[..w as usize * h as usize], w, h, frame_w, frame_h);
                }
            } else {
                if looked.elapsed() > SERVER_POLL {
                    looked = Instant::now();
                    if !client.valid() {
                        break;
                    }
                }
                std::thread::sleep(FRAME_POLL);
            }
        }
        let mut s = shared.lock();
        (s.even, s.odd, s.capture_res) = (None, None, None);
        if let Some(whole) = &mut s.whole {
            whole.clear();
        }
    }
}
