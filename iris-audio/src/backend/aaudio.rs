//! The Android backend: an AAudio stream on whatever the device is playing
//! through.
//!
//! AAudio opens the default output and calls back on its own real-time
//! thread for each burst; that callback is the [`Render::render`] call. When
//! the output changes (headphones, Bluetooth, a dock) AAudio does not move
//! the stream: it reports it disconnected, and the stream's thread opens
//! another. Until one starts, the thread takes the frames that are due and
//! discards them, as the [null backend](super::null) does, so the guest
//! never waits for a speaker it does not have.
//!
//! The library is part of the system since Android 8.0; nothing is bundled.
//! The app around this library decides whether sound goes on while it is in
//! the background.

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::Error;
use crate::backend::null::Pacer;
use crate::backend::{Backend, OutputRequest, Render, RenderInfo, StreamHandle};
use crate::format::DeviceFormat;

/// The widest frame sent to the stream; a wider guest is mixed down by the
/// renderer.
const MOST_CHANNELS: usize = 2;
/// How long to wait between attempts to open a stream.
const RETRY: Duration = Duration::from_millis(500);
/// How often a running stream is looked at, should its error callback be
/// missed.
const CHECK: Duration = Duration::from_millis(1000);
/// How often frames are discarded while there is no stream.
const NULL_PERIOD: Duration = Duration::from_millis(5);
/// Bursts kept in the device's buffer: the emulator keeps every core busy,
/// and one burst of slack is not enough for a callback scheduled late.
const BURSTS: i32 = 3;

/// The part of AAudio the backend uses, as the NDK's headers declare it.
#[allow(non_snake_case, non_camel_case_types)]
mod sys {
    use std::ffi::c_void;

    pub enum AAudioStreamBuilder {}
    pub enum AAudioStream {}

    pub const AAUDIO_OK: i32 = 0;
    pub const AAUDIO_DIRECTION_OUTPUT: i32 = 0;
    pub const AAUDIO_FORMAT_PCM_FLOAT: i32 = 2;
    pub const AAUDIO_SHARING_MODE_SHARED: i32 = 1;
    pub const AAUDIO_PERFORMANCE_MODE_LOW_LATENCY: i32 = 12;
    pub const AAUDIO_USAGE_GAME: i32 = 14;
    pub const AAUDIO_CALLBACK_RESULT_CONTINUE: i32 = 0;
    pub const AAUDIO_STREAM_STATE_DISCONNECTED: i32 = 13;

    pub type DataCallback = unsafe extern "C" fn(*mut AAudioStream, *mut c_void, *mut c_void, i32) -> i32;
    pub type ErrorCallback = unsafe extern "C" fn(*mut AAudioStream, *mut c_void, i32);

    #[link(name = "aaudio")]
    unsafe extern "C" {
        pub fn AAudio_createStreamBuilder(builder: *mut *mut AAudioStreamBuilder) -> i32;
        pub fn AAudioStreamBuilder_setDirection(b: *mut AAudioStreamBuilder, direction: i32);
        pub fn AAudioStreamBuilder_setSharingMode(b: *mut AAudioStreamBuilder, mode: i32);
        pub fn AAudioStreamBuilder_setPerformanceMode(b: *mut AAudioStreamBuilder, mode: i32);
        pub fn AAudioStreamBuilder_setFormat(b: *mut AAudioStreamBuilder, format: i32);
        pub fn AAudioStreamBuilder_setChannelCount(b: *mut AAudioStreamBuilder, channels: i32);
        pub fn AAudioStreamBuilder_setUsage(b: *mut AAudioStreamBuilder, usage: i32);
        pub fn AAudioStreamBuilder_setDataCallback(b: *mut AAudioStreamBuilder, callback: DataCallback, user: *mut c_void);
        pub fn AAudioStreamBuilder_setErrorCallback(b: *mut AAudioStreamBuilder, callback: ErrorCallback, user: *mut c_void);
        pub fn AAudioStreamBuilder_openStream(b: *mut AAudioStreamBuilder, stream: *mut *mut AAudioStream) -> i32;
        pub fn AAudioStreamBuilder_delete(b: *mut AAudioStreamBuilder) -> i32;
        pub fn AAudioStream_getSampleRate(s: *mut AAudioStream) -> i32;
        pub fn AAudioStream_getChannelCount(s: *mut AAudioStream) -> i32;
        pub fn AAudioStream_getFormat(s: *mut AAudioStream) -> i32;
        pub fn AAudioStream_getFramesPerBurst(s: *mut AAudioStream) -> i32;
        pub fn AAudioStream_getXRunCount(s: *mut AAudioStream) -> i32;
        pub fn AAudioStream_getState(s: *mut AAudioStream) -> i32;
        pub fn AAudioStream_setBufferSizeInFrames(s: *mut AAudioStream, frames: i32) -> i32;
        pub fn AAudioStream_requestStart(s: *mut AAudioStream) -> i32;
        pub fn AAudioStream_requestStop(s: *mut AAudioStream) -> i32;
        pub fn AAudioStream_close(s: *mut AAudioStream) -> i32;
    }
}

use sys::AAudioStream;

#[derive(Default)]
pub struct AAudioBackend;

impl AAudioBackend {
    pub fn new() -> Self { Self }
}

fn fail(message: impl Into<String>) -> Error {
    Error::Backend { backend: "aaudio", message: message.into() }
}

fn check(what: &str, result: i32) -> Result<(), String> {
    if result >= sys::AAUDIO_OK { Ok(()) } else { Err(format!("{what} failed ({result})")) }
}

/// What the stream's thread, its handle and the callbacks share.
struct Control {
    stop: AtomicBool,
    /// The device went away: the stream must be closed and opened again.
    lost: AtomicBool,
    /// Underruns of streams already closed, so the count never goes back.
    underruns: AtomicU64,
    /// Whether a stream is playing. Its lock is the one the thread sleeps under.
    playing: Mutex<bool>,
    wake: Condvar,
}

impl Control {
    fn playing(&self) -> MutexGuard<'_, bool> {
        self.playing.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Sleep until told to stop, or the stream is lost, or for `timeout`.
    fn wait(&self, timeout: Duration) {
        let held = self.playing();
        if !self.stop.load(Relaxed) && !self.lost.load(Relaxed) {
            let _ = self.wake.wait_timeout(held, timeout);
        }
    }

    fn wake_for(&self, flag: &AtomicBool) {
        // Under the lock, so the thread cannot miss it between looking and
        // falling asleep.
        let _held = self.playing();
        flag.store(true, Relaxed);
        self.wake.notify_all();
    }
}

/// What the data callback works with. The stream's thread sets it up while
/// no stream is running; from a start to the matching close it belongs to
/// AAudio's thread alone.
struct Feed {
    render: Box<dyn Render>,
    control: Arc<Control>,
    format: Option<DeviceFormat>,
}

/// The data callback, on AAudio's real-time thread.
unsafe extern "C" fn on_data(stream: *mut AAudioStream, user: *mut c_void, data: *mut c_void, frames: i32) -> i32 {
    unsafe {
        let feed = &mut *user.cast::<Feed>();
        if let (Some(format), Ok(frames)) = (feed.format, usize::try_from(frames)) {
            let before = feed.control.underruns.load(Relaxed);
            let now = sys::AAudioStream_getXRunCount(stream).max(0) as u64;
            let info = RenderInfo { device_delay: None, device_underruns: before + now };
            feed.render.render(std::slice::from_raw_parts_mut(data.cast::<f32>(), frames * format.channels), &info);
        }
        sys::AAUDIO_CALLBACK_RESULT_CONTINUE
    }
}

/// The error callback: the device is gone. A stream may not be closed from
/// here, so the stream's thread is told. `user` is the [`Control`], which
/// the thread keeps alive past every close.
unsafe extern "C" fn on_error(_stream: *mut AAudioStream, user: *mut c_void, _error: i32) {
    let control = unsafe { &*user.cast::<Control>() };
    control.wake_for(&control.lost);
}

/// A running stream.
struct Session {
    stream: *mut AAudioStream,
    control: Arc<Control>,
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            let runs = sys::AAudioStream_getXRunCount(self.stream).max(0) as u64;
            let _ = sys::AAudioStream_requestStop(self.stream);
            // Closing waits for a callback that is running (since Android
            // 11), so AAudio's thread is out of the `Feed` when it returns.
            let _ = sys::AAudioStream_close(self.stream);
            self.control.underruns.fetch_add(runs, Relaxed);
        }
    }
}

/// Open a stream on the default output and start it.
unsafe fn open(request: &OutputRequest, feed: *mut Feed, control: &Arc<Control>) -> Result<Session, String> {
    unsafe {
        let mut builder = null_mut();
        check("creating the stream builder", sys::AAudio_createStreamBuilder(&mut builder))?;
        control.lost.store(false, Relaxed);
        sys::AAudioStreamBuilder_setDirection(builder, sys::AAUDIO_DIRECTION_OUTPUT);
        sys::AAudioStreamBuilder_setSharingMode(builder, sys::AAUDIO_SHARING_MODE_SHARED);
        sys::AAudioStreamBuilder_setPerformanceMode(builder, sys::AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
        sys::AAudioStreamBuilder_setUsage(builder, sys::AAUDIO_USAGE_GAME);
        sys::AAudioStreamBuilder_setFormat(builder, sys::AAUDIO_FORMAT_PCM_FLOAT);
        sys::AAudioStreamBuilder_setChannelCount(builder, request.channels.clamp(1, MOST_CHANNELS) as i32);
        // No rate is asked for: the device's own leaves the renderer's as
        // the only conversion.
        sys::AAudioStreamBuilder_setDataCallback(builder, on_data, feed.cast());
        sys::AAudioStreamBuilder_setErrorCallback(builder, on_error, Arc::as_ptr(control).cast_mut().cast());
        let mut stream = null_mut();
        let opened = sys::AAudioStreamBuilder_openStream(builder, &mut stream);
        let _ = sys::AAudioStreamBuilder_delete(builder);
        check("opening the output stream", opened)?;
        // From here on dropping the session closes the stream.
        let session = Session { stream, control: control.clone() };
        if sys::AAudioStream_getFormat(stream) != sys::AAUDIO_FORMAT_PCM_FLOAT {
            return Err("the output does not take float samples".into());
        }
        let rate = sys::AAudioStream_getSampleRate(stream);
        let channels = sys::AAudioStream_getChannelCount(stream);
        if rate <= 0 || channels <= 0 {
            return Err(format!("the output has no usable format ({rate} Hz, {channels} channels)"));
        }
        let burst = sys::AAudioStream_getFramesPerBurst(stream).max(1);
        let asked = request.latency.map_or(0, |l| (l.as_secs_f64() * f64::from(rate)) as i32);
        let _ = sys::AAudioStream_setBufferSizeInFrames(stream, asked.max(burst * BURSTS));
        configure(feed, DeviceFormat { rate: rate as u32, channels: channels as usize });
        check("starting the output stream", sys::AAudioStream_requestStart(stream))?;
        Ok(session)
    }
}

/// Tell the renderer its format, if that has changed. Only with no stream
/// running: the feed is this thread's to change then.
unsafe fn configure(feed: *mut Feed, format: DeviceFormat) {
    let feed = unsafe { &mut *feed };
    if feed.format != Some(format) {
        feed.render.configure(format);
        feed.format = Some(format);
    }
}

/// Watch a running stream until its device goes away or it is to stop.
fn watch(session: &Session) {
    let control = &session.control;
    while !control.stop.load(Relaxed) && !control.lost.load(Relaxed) {
        if unsafe { sys::AAudioStream_getState(session.stream) } == sys::AAUDIO_STREAM_STATE_DISCONNECTED {
            return;
        }
        control.wait(CHECK);
    }
}

/// Stand in for the stream for a while: take the frames that are due and
/// discard them.
unsafe fn idle(feed: *mut Feed, pacer: &mut Option<Pacer>, control: &Control, until: Instant) {
    // No stream is running, so the feed is this thread's to use.
    let feed = unsafe { &mut *feed };
    control.lost.store(false, Relaxed);
    let Some(format) = feed.format else { return control.wait(until.saturating_duration_since(Instant::now())) };
    let pacer = match pacer {
        Some(pacer) if pacer.format() == format => pacer,
        _ => pacer.insert(Pacer::new(format)),
    };
    loop {
        pacer.step(&mut *feed.render, 0);
        let now = Instant::now();
        if control.stop.load(Relaxed) || now >= until {
            return;
        }
        control.wait(NULL_PERIOD.min(until - now));
    }
}

/// The stream's thread.
unsafe fn run(control: &Arc<Control>, request: &OutputRequest, render: Box<dyn Render>, ready: SyncSender<Result<(), Error>>) {
    unsafe {
        // Declared before every session, so it is dropped after all of them.
        let mut feed = Box::new(Feed { render, control: control.clone(), format: None });
        let feed: *mut Feed = &raw mut *feed;

        // The caller waits for the first open, so that its failure is the
        // caller's to handle, unless it asked for a stream regardless.
        let mut session = match open(request, feed, control) {
            Ok(s) => Some(s),
            Err(_) if request.null_fallback => {
                if (*feed).format.is_none() {
                    configure(feed, DeviceFormat { rate: request.rate.max(1), channels: request.channels.clamp(1, MOST_CHANNELS) });
                }
                None
            }
            Err(e) => {
                let _ = ready.send(Err(fail(e)));
                return;
            }
        };
        *control.playing() = session.is_some();
        if ready.send(Ok(())).is_err() {
            return;
        }
        drop(ready);

        let mut pacer = None;
        while !control.stop.load(Relaxed) {
            if let Some(s) = session.take() {
                watch(&s);
                drop(s);
                *control.playing() = false;
                continue;
            }
            let began = Instant::now();
            match open(request, feed, control) {
                Ok(s) => {
                    session = Some(s);
                    *control.playing() = true;
                    pacer = None;
                }
                Err(_) => idle(feed, &mut pacer, control, began + RETRY),
            }
        }
    }
}

struct AAudioOutput {
    control: Arc<Control>,
    thread: Option<JoinHandle<()>>,
}

impl StreamHandle for AAudioOutput {
    /// AAudio gives the output's number, not its name.
    fn device(&self) -> String {
        if *self.control.playing() { "Android audio output".into() } else { String::new() }
    }
}

impl Drop for AAudioOutput {
    fn drop(&mut self) {
        self.control.wake_for(&self.control.stop);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Backend for AAudioBackend {
    fn name(&self) -> &'static str { "aaudio" }

    fn open_output(&self, request: &OutputRequest, render: Box<dyn Render>) -> Result<Box<dyn StreamHandle>, Error> {
        let control = Arc::new(Control {
            stop: AtomicBool::new(false),
            lost: AtomicBool::new(false),
            underruns: AtomicU64::new(0),
            playing: Mutex::new(false),
            wake: Condvar::new(),
        });
        let (ready, opened) = sync_channel(1);
        let (control_t, request) = (control.clone(), request.clone());
        let thread = std::thread::Builder::new()
            .name("iris-audio aaudio".into())
            .spawn(move || unsafe { run(&control_t, &request, render, ready) })?;
        match opened.recv() {
            Ok(Ok(())) => Ok(Box::new(AAudioOutput { control, thread: Some(thread) })),
            Ok(Err(e)) => {
                let _ = thread.join();
                Err(e)
            }
            Err(_) => {
                let _ = thread.join();
                Err(fail("the stream's thread ended before it opened the output"))
            }
        }
    }
}
