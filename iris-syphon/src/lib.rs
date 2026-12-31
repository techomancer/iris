//! Video frames to and from other macOS applications through Syphon: a
//! [`Server`] publishes pictures under a name, a [`Client`] takes another
//! application's. Elsewhere than on macOS there are no servers and none can
//! be made.
//!
//! Servers find each other through notifications that macOS delivers on the
//! main thread, so its run loop has to run, as an application's does:
//! [`run_loop`] for a program that has no window.

/// Splits `App/Server`; without a slash it is the application's name.
pub fn split_name(s: &str) -> (&str, &str) {
    s.split_once('/').unwrap_or((s, ""))
}

#[cfg(target_os = "macos")]
mod mac {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::ptr::NonNull;

    extern "C" {
        fn iris_syphon_server_new(name: *const c_char) -> *mut c_void;
        fn iris_syphon_server_free(p: *mut c_void);
        fn iris_syphon_server_has_clients(p: *mut c_void) -> bool;
        fn iris_syphon_server_publish(p: *mut c_void, pixels: *const u32, stride: usize, width: usize, height: usize) -> bool;
        fn iris_syphon_servers() -> *mut c_char;
        fn iris_syphon_client_new(app: *const c_char, name: *const c_char) -> *mut c_void;
        fn iris_syphon_client_free(p: *mut c_void);
        fn iris_syphon_client_valid(p: *mut c_void) -> bool;
        fn iris_syphon_client_frame(p: *mut c_void, out: *mut u32, room: usize, again: bool, width: *mut u32, height: *mut u32) -> c_int;
        fn free(p: *mut c_void);
    }

    fn c(s: &str) -> CString {
        CString::new(s.replace('\0', "")).expect("no NUL is left")
    }

    /// Give the main thread to its run loop, for good. Without one a client
    /// that starts after the server never finds it.
    pub fn run_loop() -> ! {
        extern "C" {
            static kCFRunLoopDefaultMode: *const c_void;
            fn CFRunLoopRunInMode(mode: *const c_void, seconds: f64, after_one: u8) -> i32;
        }
        const FINISHED: i32 = 1;
        loop {
            // It returns at once while nothing listens on it yet.
            if unsafe { CFRunLoopRunInMode(kCFRunLoopDefaultMode, 1e9, 0) } == FINISHED {
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
        }
    }

    /// A picture other applications can take.
    pub struct Server(NonNull<c_void>);

    // SAFETY: Syphon's server and client classes lock their own state.
    unsafe impl Send for Server {}
    unsafe impl Send for Client {}

    impl Server {
        pub fn new(name: &str) -> Option<Self> {
            NonNull::new(unsafe { iris_syphon_server_new(c(name).as_ptr()) }).map(Self)
        }

        /// Whether anybody is taking the picture.
        pub fn has_clients(&self) -> bool {
            unsafe { iris_syphon_server_has_clients(self.0.as_ptr()) }
        }

        /// Publish `width` x `height` of 0xAABBGGRR pixels, the top row
        /// first, in rows of `stride`.
        pub fn publish(&self, pixels: &[u32], stride: usize, width: usize, height: usize) -> bool {
            if width == 0 || height == 0 || width > stride || pixels.len() < stride * (height - 1) + width {
                return false;
            }
            // SAFETY: the rows are within `pixels`, as just checked.
            unsafe { iris_syphon_server_publish(self.0.as_ptr(), pixels.as_ptr(), stride, width, height) }
        }
    }

    impl Drop for Server {
        fn drop(&mut self) {
            unsafe { iris_syphon_server_free(self.0.as_ptr()) }
        }
    }

    /// The servers there are now, as `App/Server`.
    pub fn servers() -> Vec<String> {
        // SAFETY: a string of ours to free.
        unsafe {
            let p = iris_syphon_servers();
            if p.is_null() {
                return Vec::new();
            }
            let s = CStr::from_ptr(p).to_string_lossy().into_owned();
            free(p.cast());
            s.lines().map(str::to_string).collect()
        }
    }

    /// Another application's picture.
    pub struct Client(NonNull<c_void>);

    impl Client {
        /// The first server of `app` called `name`; an empty one is any.
        /// None: there is no such server now.
        pub fn new(app: &str, name: &str) -> Option<Self> {
            NonNull::new(unsafe { iris_syphon_client_new(c(app).as_ptr(), c(name).as_ptr()) }).map(Self)
        }

        /// The server is still there.
        pub fn valid(&self) -> bool {
            unsafe { iris_syphon_client_valid(self.0.as_ptr()) }
        }

        /// The newest frame into `out`, 0xAARRGGBB with the top row first,
        /// and its size. None: nothing new.
        pub fn frame(&self, out: &mut Vec<u32>) -> Option<(u32, u32)> {
            let (mut w, mut h) = (0, 0);
            // Twice when the size grew, and once more should it grow again.
            for go in 0..3 {
                // SAFETY: `out` has the room it is said to have.
                match unsafe { iris_syphon_client_frame(self.0.as_ptr(), out.as_mut_ptr(), out.len(), go > 0, &mut w, &mut h) } {
                    1 => return Some((w, h)),
                    2 => out.resize(w as usize * h as usize, 0),
                    _ => return None,
                }
            }
            None
        }
    }

    impl Drop for Client {
        fn drop(&mut self) {
            unsafe { iris_syphon_client_free(self.0.as_ptr()) }
        }
    }
}

#[cfg(target_os = "macos")]
pub use mac::*;

#[cfg(not(target_os = "macos"))]
mod none {
    pub enum Server {}
    impl Server {
        pub fn new(_name: &str) -> Option<Self> { None }
        pub fn has_clients(&self) -> bool { match *self {} }
        pub fn publish(&self, _: &[u32], _: usize, _: usize, _: usize) -> bool { match *self {} }
    }

    pub enum Client {}
    impl Client {
        pub fn new(_app: &str, _name: &str) -> Option<Self> { None }
        pub fn valid(&self) -> bool { match *self {} }
        pub fn frame(&self, _: &mut Vec<u32>) -> Option<(u32, u32)> { match *self {} }
    }

    pub fn servers() -> Vec<String> { Vec::new() }
}

#[cfg(not(target_os = "macos"))]
pub use none::*;
