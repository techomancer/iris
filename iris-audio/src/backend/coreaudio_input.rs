//! Recording through CoreAudio: a HAL audio unit with its input side on.
//!
//! The unit calls [`on_input`] on the device's real-time thread when the
//! device has a buffer; that fetches it with `AudioUnitRender` and hands it
//! to the [`Capture`]. It takes up to eight channels, from the one the
//! request names.
//!
//! One thread per stream owns the unit. It looks twice a second whether the
//! stream is still on the right device in the format it was opened with, and
//! opens another unit if not: a named device may come and go, and the default
//! one change. While there is none the guest hears silence.
//!
//! macOS asks the user before a program may record. Until they allow it the
//! unit runs and delivers silence.

use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};

use super::*;
use crate::backend::CaptureInfo;

/// The unit's element for input.
const INPUT: u32 = 1;
/// How often the stream's place is checked.
const LOOK: Duration = Duration::from_millis(500);
/// The largest buffer taken at a time. A device's own is at most 4096 frames.
const MOST: usize = 8192;

/// The devices that record, by name, and how many channels each has.
pub fn devices() -> Vec<(String, usize)> {
    unsafe {
        let wide = |d| device_format(d, sys::kAudioObjectPropertyScopeInput).map_or(0, |f| f.1);
        all().into_iter().filter(|&d| records(d)).filter_map(|d| Some((device_name(d)?, wide(d)))).collect()
    }
}

pub(super) unsafe fn all() -> Vec<AudioObjectID> {
    unsafe {
        let address = address(sys::kAudioHardwarePropertyDevices, sys::kAudioObjectPropertyScopeGlobal);
        let mut size = 0u32;
        if sys::AudioObjectGetPropertyDataSize(sys::kAudioObjectSystemObject, &address, 0, null(), &mut size) != 0 {
            return Vec::new();
        }
        let mut ids = vec![0 as AudioObjectID; size as usize / size_of::<AudioObjectID>()];
        let status =
            sys::AudioObjectGetPropertyData(sys::kAudioObjectSystemObject, &address, 0, null(), &mut size, ids.as_mut_ptr().cast());
        // A device may have gone between the two calls.
        ids.truncate(if status == 0 { size as usize / size_of::<AudioObjectID>() } else { 0 });
        ids
    }
}

unsafe fn records(device: AudioObjectID) -> bool {
    unsafe { device_format(device, sys::kAudioObjectPropertyScopeInput).is_ok_and(|(_, channels)| channels > 0) }
}

/// The device a request names, now.
unsafe fn find(name: Option<&str>) -> Option<AudioObjectID> {
    unsafe {
        match name {
            None => {
                let global = sys::kAudioObjectPropertyScopeGlobal;
                get(sys::kAudioObjectSystemObject, sys::kAudioHardwarePropertyDefaultInputDevice, global, "").ok().filter(|&d| d != 0)
            }
            Some(name) => all().into_iter().find(|&d| records(d) && device_name(d).as_deref() == Some(name)),
        }
    }
}

/// What the input callback works with; the device's thread's from the start
/// of a unit to its stop, else the stream's.
struct Taker {
    capture: Box<dyn Capture>,
    unit: AudioUnit,
    channels: usize,
    buffer: Vec<f32>,
}

unsafe extern "C" fn on_input(
    refcon: *mut c_void,
    flags: *mut u32,
    stamp: *const sys::AudioTimeStamp,
    _bus: u32,
    frames: u32,
    _data: *mut sys::AudioBufferList,
) -> OSStatus {
    unsafe {
        let taker = &mut *refcon.cast::<Taker>();
        let samples = frames as usize * taker.channels;
        if samples > taker.buffer.len() {
            return 0;
        }
        let mut list = sys::AudioBufferList {
            mNumberBuffers: 1,
            mBuffers: [sys::AudioBuffer {
                mNumberChannels: taker.channels as u32,
                mDataByteSize: (samples * 4) as u32,
                mData: taker.buffer.as_mut_ptr().cast(),
            }],
        };
        let status = sys::AudioUnitRender(taker.unit, flags, stamp, INPUT, frames, &mut list);
        if status == 0 {
            taker.capture.capture(&taker.buffer[..samples], &CaptureInfo::default());
        }
        status
    }
}

struct Unit {
    unit: AudioUnit,
    device: AudioObjectID,
    native: (f64, usize),
}

impl Drop for Unit {
    fn drop(&mut self) {
        unsafe {
            // Stopping waits for a callback that is running.
            let _ = sys::AudioOutputUnitStop(self.unit);
            let _ = sys::AudioUnitUninitialize(self.unit);
            let _ = sys::AudioComponentInstanceDispose(self.unit);
        }
    }
}

unsafe fn start(device: AudioObjectID, first: usize, latency: Option<Duration>, taker: *mut Taker) -> Result<Unit, Failure> {
    unsafe {
        let native = device_format(device, sys::kAudioObjectPropertyScopeInput)?;
        let (rate, there) = native;
        if !(rate >= 1.0 && rate <= f64::from(u32::MAX)) || there == 0 {
            return Err(Failure { what: "reading the device's format", status: sys::code(b"!fmt") as OSStatus });
        }
        if first >= there {
            return Err(Failure { what: "finding the channel to begin at: the device has fewer", status: sys::code(b"!chn") as OSStatus });
        }
        // The buffer size is the process's: one an output on the same device
        // has set is left alone unless a size is asked for.
        if let Some(latency) = latency {
            let _ = set(device, sys::kAudioDevicePropertyBufferFrameSize, &((latency.as_secs_f64() * rate).clamp(32.0, 4096.0) as u32));
        }
        let description = sys::AudioComponentDescription {
            componentType: sys::kAudioUnitType_Output,
            componentSubType: sys::kAudioUnitSubType_HALOutput,
            componentManufacturer: sys::kAudioUnitManufacturer_Apple,
            componentFlags: 0,
            componentFlagsMask: 0,
        };
        let component = sys::AudioComponentFindNext(null_mut(), &description);
        if component.is_null() {
            return Err(Failure { what: "finding the audio unit", status: -1 });
        }
        let mut unit: AudioUnit = null_mut();
        check("creating the input audio unit", sys::AudioComponentInstanceNew(component, &mut unit))?;
        // From here on dropping it closes the unit.
        let opened = Unit { unit, device, native };
        unsafe fn put<T>(unit: AudioUnit, what: &'static str, property: u32, scope: u32, element: u32, value: &T) -> Result<(), Failure> {
            check(what, unsafe { sys::AudioUnitSetProperty(unit, property, scope, element, (&raw const *value).cast(), size_of::<T>() as u32) })
        }
        put(unit, "turning input on", sys::kAudioOutputUnitProperty_EnableIO, sys::kAudioUnitScope_Input, INPUT, &1u32)?;
        put(unit, "turning output off", sys::kAudioOutputUnitProperty_EnableIO, sys::kAudioUnitScope_Output, 0, &0u32)?;
        put(unit, "giving the audio unit its device", sys::kAudioOutputUnitProperty_CurrentDevice, sys::kAudioUnitScope_Global, 0, &device)?;
        let channels = (there - first).min(MAX_CHANNELS);
        let given = sys::AudioStreamBasicDescription {
            mSampleRate: rate,
            mFormatID: sys::kAudioFormatLinearPCM,
            mFormatFlags: sys::kAudioFormatFlagIsFloat
                | sys::kAudioFormatFlagIsPacked
                | if cfg!(target_endian = "big") { sys::kAudioFormatFlagIsBigEndian } else { 0 },
            mBytesPerPacket: 4 * channels as u32,
            mFramesPerPacket: 1,
            mBytesPerFrame: 4 * channels as u32,
            mChannelsPerFrame: channels as u32,
            mBitsPerChannel: 32,
            mReserved: 0,
        };
        // What it hands over: the output side of its input element.
        put(unit, "setting the stream's format", sys::kAudioUnitProperty_StreamFormat, sys::kAudioUnitScope_Output, INPUT, &given)?;
        if first > 0 {
            let mut map = [0i32; MAX_CHANNELS];
            for (n, from) in map.iter_mut().enumerate() {
                *from = (first + n) as i32;
            }
            let size = (channels * size_of::<i32>()) as u32;
            let status = sys::AudioUnitSetProperty(unit, CHANNEL_MAP, sys::kAudioUnitScope_Output, INPUT, map.as_ptr().cast(), size);
            check("choosing the device's channels", status)?;
        }
        let callback = sys::AURenderCallbackStruct { inputProc: on_input, inputProcRefCon: taker.cast() };
        put(unit, "setting the input callback", sys::kAudioOutputUnitProperty_SetInputCallback, sys::kAudioUnitScope_Global, 0, &callback)?;
        {
            // It is not running yet, so the taker is this thread's.
            let taker = &mut *taker;
            taker.unit = unit;
            taker.channels = channels;
            taker.buffer.resize(MOST * channels, 0.0);
            taker.capture.configure(DeviceFormat { rate: rate.round() as u32, channels });
        }
        check("initialising the audio unit", sys::AudioUnitInitialize(unit))?;
        check("starting the audio unit", sys::AudioOutputUnitStart(unit))?;
        Ok(opened)
    }
}

/// The stream's thread, until `stop` is hung up.
fn run(request: &InputRequest, capture: Box<dyn Capture>, name: &Mutex<String>, stop: &Receiver<()>) {
    let taker = Box::into_raw(Box::new(Taker { capture, unit: null_mut(), channels: 0, buffer: Vec::new() }));
    let mut unit: Option<Unit> = None;
    let mut said = String::new();
    loop {
        unsafe {
            let device = find(request.device.as_deref());
            let right = unit.as_ref().is_some_and(|u| {
                Some(u.device) == device && device_format(u.device, sys::kAudioObjectPropertyScopeInput).is_ok_and(|f| f == u.native)
            });
            if !right {
                drop(unit.take());
                let opened = device.map(|d| start(d, request.first, request.latency, taker));
                let (now, problem) = match opened {
                    Some(Ok(u)) => {
                        let now = device_name(u.device).unwrap_or_default();
                        unit = Some(u);
                        (now, String::new())
                    }
                    Some(Err(e)) => (String::new(), e.to_string()),
                    None => (String::new(), String::new()),
                };
                if !problem.is_empty() && problem != said {
                    eprintln!("iris-audio: no sound input: {problem}");
                }
                said = problem;
                *name.lock().unwrap_or_else(|e| e.into_inner()) = now;
            }
        }
        if stop.recv_timeout(LOOK) != Err(RecvTimeoutError::Timeout) {
            break;
        }
    }
    drop(unit);
    // SAFETY: from Box::into_raw above, and no unit is left to use it.
    drop(unsafe { Box::from_raw(taker) });
}

struct InputStream {
    name: Arc<Mutex<String>>,
    stop: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl StreamHandle for InputStream {
    fn device(&self) -> String { self.name.lock().unwrap_or_else(|e| e.into_inner()).clone() }
}

impl Drop for InputStream {
    fn drop(&mut self) {
        drop(self.stop.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(super) fn open(request: &InputRequest, capture: Box<dyn Capture>) -> Result<Box<dyn StreamHandle>, Error> {
    let name = Arc::new(Mutex::new(String::new()));
    let (stop, stopped) = channel();
    let (request, name_t) = (request.clone(), name.clone());
    let thread = std::thread::Builder::new()
        .name("iris-audio input".into())
        .spawn(move || run(&request, capture, &name_t, &stopped))?;
    Ok(Box::new(InputStream { name, stop: Some(stop), thread: Some(thread) }))
}
