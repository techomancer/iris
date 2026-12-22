//! The log, in Android's: `adb logcat -s iris`.

use std::ffi::{c_char, c_int, CString};

#[link(name = "log")]
extern "C" {
    fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;
}

pub fn write(priority: i32, text: &str) {
    let Ok(text) = CString::new(text.replace('\0', "")) else { return };
    // SAFETY: two NUL-terminated strings, which the call only reads.
    unsafe { __android_log_write(priority, c"iris".as_ptr(), text.as_ptr()) };
}

struct Logger;

impl log::Log for Logger {
    fn enabled(&self, m: &log::Metadata) -> bool {
        // wgpu tells of every resource below a warning.
        m.level() <= if m.target().starts_with("iris") { log::Level::Info } else { log::Level::Warn }
    }

    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            let priority = match r.level() {
                log::Level::Error => 6,
                log::Level::Warn => 5,
                log::Level::Info => 4,
                _ => 3,
            };
            write(priority, &format!("{}: {}", r.target(), r.args()));
        }
    }

    fn flush(&self) {}
}

/// Send `log`'s records and panics to Android's log, and what the emulator
/// prints, which Android would throw away, to `file`, started afresh.
pub fn start(file: &std::path::Path) {
    if log::set_logger(&Logger).is_ok() {
        log::set_max_level(log::LevelFilter::Info);
    }
    std::panic::set_hook(Box::new(|p| write(6, &format!("panic: {p}"))));
    if let Ok(f) = std::fs::File::create(file) {
        use std::os::fd::AsRawFd;
        for out in [1, 2] {
            // SAFETY: both descriptors are open; the copies outlive `f`.
            unsafe { libc::dup2(f.as_raw_fd(), out) };
        }
    }
}
