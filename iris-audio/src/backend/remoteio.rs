//! The iOS backend: an output audio unit on whatever the device is playing
//! through.
//!
//! iOS gives an app one output, RemoteIO, and moves it between the speaker,
//! headphones and the rest by itself, converting the rate as it goes. So
//! there is no device to choose and none to follow, which is most of what
//! the macOS backend does. What is left is the unit itself: its render
//! callback runs on the system's real-time thread and is the
//! [`Render::render`] call.
//!
//! What iOS does take away is the whole output, for a phone call or for
//! another app's sound. The unit then stops asking for frames. The stream's
//! thread notices ([`WATCHDOG`]), closes the unit, and tries to open another
//! twice a second; until one starts it takes the frames that are due and
//! discards them, as the [null backend](super::null) does, so the guest
//! never waits for a speaker it does not have.
//!
//! The app around this library owns the audio session: its category, whether
//! it mixes with other apps, and the length of a buffer
//! (`AVAudioSession.preferredIOBufferDuration`), which is why
//! [`OutputRequest::latency`] is not used here. An app that sets up no
//! session gets the system's defaults, and is silenced with the ringer.

use std::ffi::c_void;
use std::mem::size_of;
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

/// The rate asked for when the unit does not say what it runs at.
const USUAL_RATE: u32 = 48000;
/// The widest frame sent to the unit. iOS plays stereo everywhere; a wider
/// guest is mixed down by the renderer.
const MOST_CHANNELS: usize = 2;
/// How long to wait between attempts to open a unit.
const RETRY: Duration = Duration::from_millis(500);
/// A unit that has asked for frames before, and then does not for this
/// long, has been taken away. One that has not asked yet is left alone:
/// a Bluetooth output takes seconds to start.
const WATCHDOG: Duration = Duration::from_millis(2000);
/// How often frames are discarded while there is no unit.
const NULL_PERIOD: Duration = Duration::from_millis(5);

/// The part of the audio unit interface the backend uses, as Apple's headers
/// declare it.
#[allow(non_snake_case, non_upper_case_globals)]
mod sys {
    use std::ffi::c_void;

    pub type OSStatus = i32;
    pub type AudioComponent = *mut c_void;
    pub type AudioUnit = *mut c_void;

    const fn code(text: &[u8; 4]) -> u32 { u32::from_be_bytes(*text) }

    pub const kAudioUnitType_Output: u32 = code(b"auou");
    pub const kAudioUnitSubType_RemoteIO: u32 = code(b"rioc");
    pub const kAudioUnitManufacturer_Apple: u32 = code(b"appl");
    pub const kAudioUnitScope_Input: u32 = 1;
    pub const kAudioUnitScope_Output: u32 = 2;
    pub const kAudioUnitProperty_StreamFormat: u32 = 8;
    pub const kAudioUnitProperty_SetRenderCallback: u32 = 23;
    pub const kAudioFormatLinearPCM: u32 = code(b"lpcm");
    pub const kAudioFormatFlagIsFloat: u32 = 1 << 0;
    pub const kAudioFormatFlagIsPacked: u32 = 1 << 3;

    #[repr(C)]
    #[derive(Default)]
    pub struct AudioStreamBasicDescription {
        pub mSampleRate: f64,
        pub mFormatID: u32,
        pub mFormatFlags: u32,
        pub mBytesPerPacket: u32,
        pub mFramesPerPacket: u32,
        pub mBytesPerFrame: u32,
        pub mChannelsPerFrame: u32,
        pub mBitsPerChannel: u32,
        pub mReserved: u32,
    }

    #[repr(C)]
    pub struct AudioBuffer {
        pub mNumberChannels: u32,
        pub mDataByteSize: u32,
        pub mData: *mut c_void,
    }

    /// Followed in memory by the rest of its buffers.
    #[repr(C)]
    pub struct AudioBufferList {
        pub mNumberBuffers: u32,
        pub mBuffers: [AudioBuffer; 1],
    }

    #[repr(C)]
    pub struct AudioComponentDescription {
        pub componentType: u32,
        pub componentSubType: u32,
        pub componentManufacturer: u32,
        pub componentFlags: u32,
        pub componentFlagsMask: u32,
    }

    pub type AURenderCallback = unsafe extern "C" fn(
        refcon: *mut c_void,
        flags: *mut u32,
        stamp: *const c_void,
        bus: u32,
        frames: u32,
        data: *mut AudioBufferList,
    ) -> OSStatus;

    #[repr(C)]
    pub struct AURenderCallbackStruct {
        pub inputProc: AURenderCallback,
        pub inputProcRefCon: *mut c_void,
    }

    #[link(name = "AudioToolbox", kind = "framework")]
    unsafe extern "C" {
        pub fn AudioComponentFindNext(after: AudioComponent, description: *const AudioComponentDescription) -> AudioComponent;
        pub fn AudioComponentInstanceNew(component: AudioComponent, instance: *mut AudioUnit) -> OSStatus;
        pub fn AudioComponentInstanceDispose(instance: AudioUnit) -> OSStatus;
        pub fn AudioUnitInitialize(unit: AudioUnit) -> OSStatus;
        pub fn AudioUnitUninitialize(unit: AudioUnit) -> OSStatus;
        pub fn AudioUnitGetProperty(
            unit: AudioUnit,
            property: u32,
            scope: u32,
            element: u32,
            data: *mut c_void,
            size: *mut u32,
        ) -> OSStatus;
        pub fn AudioUnitSetProperty(
            unit: AudioUnit,
            property: u32,
            scope: u32,
            element: u32,
            data: *const c_void,
            size: u32,
        ) -> OSStatus;
        pub fn AudioOutputUnitStart(unit: AudioUnit) -> OSStatus;
        pub fn AudioOutputUnitStop(unit: AudioUnit) -> OSStatus;
    }
}

use sys::{AudioUnit, OSStatus};

#[derive(Default)]
pub struct RemoteIoBackend;

impl RemoteIoBackend {
    pub fn new() -> Self { Self }
}

fn fail(message: impl Into<String>) -> Error {
    Error::Backend { backend: "remoteio", message: message.into() }
}

fn check(what: &str, status: OSStatus) -> Result<(), String> {
    if status == 0 { Ok(()) } else { Err(format!("{what} failed ({status})")) }
}

/// What the stream's thread, its handle and the render callback share.
struct Control {
    stop: AtomicBool,
    /// Buffers rendered since the stream opened, for the watchdog.
    calls: AtomicU64,
    /// Whether a unit is playing. Its lock is the one the thread sleeps under.
    playing: Mutex<bool>,
    wake: Condvar,
}

impl Control {
    fn playing(&self) -> MutexGuard<'_, bool> {
        self.playing.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Sleep until told to stop, or for `timeout`.
    fn wait(&self, timeout: Duration) {
        let held = self.playing();
        if !self.stop.load(Relaxed) {
            let _ = self.wake.wait_timeout(held, timeout);
        }
    }
}

/// What the render callback works with. The stream's thread sets it up while
/// no unit is running; from the start of a unit to its stop it belongs to
/// the system's real-time thread alone.
struct Feed {
    render: Box<dyn Render>,
    control: Arc<Control>,
    format: Option<DeviceFormat>,
}

/// The unit's render callback, on the system's real-time thread.
unsafe extern "C" fn on_render(
    refcon: *mut c_void,
    _flags: *mut u32,
    _stamp: *const c_void,
    _bus: u32,
    frames: u32,
    data: *mut sys::AudioBufferList,
) -> OSStatus {
    unsafe {
        let feed = &mut *refcon.cast::<Feed>();
        let Some(format) = feed.format else { return 0 };
        let samples = frames as usize * format.channels;
        // One interleaved buffer, as the unit's format asks for.
        let buffer = &(*data).mBuffers[0];
        let out = buffer.mData.cast::<f32>();
        if (*data).mNumberBuffers != 1 || out.is_null() || (buffer.mDataByteSize as usize) < samples * 4 {
            // Not the buffer that was asked for, which is not known to
            // happen: silence is the safe answer.
            for i in 0..(*data).mNumberBuffers as usize {
                let buffer = &*(&raw const (*data).mBuffers).cast::<sys::AudioBuffer>().add(i);
                if !buffer.mData.is_null() {
                    buffer.mData.cast::<u8>().write_bytes(0, buffer.mDataByteSize as usize);
                }
            }
            return 0;
        }
        feed.control.calls.fetch_add(1, Relaxed);
        let info = RenderInfo { device_delay: None, device_underruns: 0 };
        feed.render.render(std::slice::from_raw_parts_mut(out, samples), &info);
        0
    }
}

/// A running unit.
struct Session(AudioUnit);

impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            // Stopping waits for a render callback that is running, so the
            // system's thread is out of the `Feed` when this returns.
            let _ = sys::AudioOutputUnitStop(self.0);
            let _ = sys::AudioUnitUninitialize(self.0);
            let _ = sys::AudioComponentInstanceDispose(self.0);
        }
    }
}

/// Open a unit and start it.
unsafe fn open(request: &OutputRequest, feed: *mut Feed) -> Result<Session, String> {
    unsafe {
        let description = sys::AudioComponentDescription {
            componentType: sys::kAudioUnitType_Output,
            componentSubType: sys::kAudioUnitSubType_RemoteIO,
            componentManufacturer: sys::kAudioUnitManufacturer_Apple,
            componentFlags: 0,
            componentFlagsMask: 0,
        };
        let component = sys::AudioComponentFindNext(null_mut(), &description);
        if component.is_null() {
            return Err("there is no output audio unit".into());
        }
        let mut unit: AudioUnit = null_mut();
        check("creating the output audio unit", sys::AudioComponentInstanceNew(component, &mut unit))?;
        // From here on dropping the session closes the unit.
        let session = Session(unit);

        // The rate the hardware runs at is the unit's output side. Feeding
        // it that rate leaves the renderer's as the only conversion.
        let size = size_of::<sys::AudioStreamBasicDescription>() as u32;
        let mut hardware = sys::AudioStreamBasicDescription::default();
        let mut got = size;
        let status = sys::AudioUnitGetProperty(
            unit,
            sys::kAudioUnitProperty_StreamFormat,
            sys::kAudioUnitScope_Output,
            0,
            (&raw mut hardware).cast(),
            &mut got,
        );
        let rate = match hardware.mSampleRate {
            r if status == 0 && (8000.0..=384_000.0).contains(&r) => r.round() as u32,
            _ => USUAL_RATE,
        };
        let format = DeviceFormat { rate, channels: request.channels.clamp(1, MOST_CHANNELS) };

        let channels = format.channels as u32;
        let fed = sys::AudioStreamBasicDescription {
            mSampleRate: f64::from(rate),
            mFormatID: sys::kAudioFormatLinearPCM,
            mFormatFlags: sys::kAudioFormatFlagIsFloat | sys::kAudioFormatFlagIsPacked,
            mBytesPerPacket: 4 * channels,
            mFramesPerPacket: 1,
            mBytesPerFrame: 4 * channels,
            mChannelsPerFrame: channels,
            mBitsPerChannel: 32,
            mReserved: 0,
        };
        check(
            "setting the stream's format",
            sys::AudioUnitSetProperty(
                unit,
                sys::kAudioUnitProperty_StreamFormat,
                sys::kAudioUnitScope_Input,
                0,
                (&raw const fed).cast(),
                size,
            ),
        )?;
        let callback = sys::AURenderCallbackStruct { inputProc: on_render, inputProcRefCon: feed.cast() };
        check(
            "setting the render callback",
            sys::AudioUnitSetProperty(
                unit,
                sys::kAudioUnitProperty_SetRenderCallback,
                sys::kAudioUnitScope_Input,
                0,
                (&raw const callback).cast(),
                size_of::<sys::AURenderCallbackStruct>() as u32,
            ),
        )?;
        configure(feed, format);
        check("initialising the audio unit", sys::AudioUnitInitialize(unit))?;
        check("starting the audio unit", sys::AudioOutputUnitStart(unit))?;
        Ok(session)
    }
}

/// Tell the renderer its format, if that has changed. Only with no unit
/// running: the feed is this thread's to change then.
unsafe fn configure(feed: *mut Feed, format: DeviceFormat) {
    let feed = unsafe { &mut *feed };
    if feed.format != Some(format) {
        feed.render.configure(format);
        feed.format = Some(format);
    }
}

/// Watch a running unit until iOS takes it away or the stream is to stop.
fn watch(control: &Control) {
    let mut seen = control.calls.load(Relaxed);
    let (mut running, mut checked) = (false, Instant::now());
    while !control.stop.load(Relaxed) {
        control.wait(WATCHDOG);
        if checked.elapsed() >= WATCHDOG {
            let calls = control.calls.load(Relaxed);
            if running && calls == seen {
                return;
            }
            running |= calls != seen;
            (seen, checked) = (calls, Instant::now());
        }
    }
}

/// Stand in for the unit for a while: take the frames that are due and
/// discard them.
unsafe fn idle(feed: *mut Feed, pacer: &mut Option<Pacer>, control: &Control, until: Instant) {
    // No unit is running, so the feed is this thread's to use.
    let feed = unsafe { &mut *feed };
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
unsafe fn stream(control: &Arc<Control>, request: &OutputRequest, render: Box<dyn Render>, ready: SyncSender<Result<(), Error>>) {
    unsafe {
        // Declared before every session, so it is dropped after all of them.
        let mut feed = Box::new(Feed { render, control: control.clone(), format: None });
        let feed: *mut Feed = &raw mut *feed;

        // The caller waits for the first open, so that its failure is the
        // caller's to handle, unless it asked for a stream regardless.
        let mut session = match open(request, feed) {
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
            if session.is_some() {
                watch(control);
                session = None;
                *control.playing() = false;
                continue;
            }
            let began = Instant::now();
            match open(request, feed) {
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

struct RemoteIoStream {
    control: Arc<Control>,
    thread: Option<JoinHandle<()>>,
}

impl StreamHandle for RemoteIoStream {
    /// iOS does not name the output to a program without an audio session.
    fn device(&self) -> String {
        if *self.control.playing() { "iOS audio output".into() } else { String::new() }
    }
}

impl Drop for RemoteIoStream {
    fn drop(&mut self) {
        {
            // Under the lock, so the thread cannot miss it between looking
            // and falling asleep.
            let _held = self.control.playing();
            self.control.stop.store(true, Relaxed);
            self.control.wake.notify_all();
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Backend for RemoteIoBackend {
    fn name(&self) -> &'static str { "remoteio" }

    fn open_output(&self, request: &OutputRequest, render: Box<dyn Render>) -> Result<Box<dyn StreamHandle>, Error> {
        let control = Arc::new(Control {
            stop: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            playing: Mutex::new(false),
            wake: Condvar::new(),
        });
        let (ready, opened) = sync_channel(1);
        let (control_t, request) = (control.clone(), request.clone());
        let thread = std::thread::Builder::new()
            .name("iris-audio remoteio".into())
            .spawn(move || unsafe { stream(&control_t, &request, render, ready) })?;
        match opened.recv() {
            Ok(Ok(())) => Ok(Box::new(RemoteIoStream { control, thread: Some(thread) })),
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
