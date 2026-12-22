//! IRIS for Android tablets, Chromebooks and foldables: the native half.
//!
//! The screens are Kotlin and Jetpack Compose (`app/`). This library holds
//! `iris_gui_core`'s controllers and is a pure view over them, as the other
//! shells are: nothing here names the emulator or the model
//! (`iris-gui/scripts/check-boundaries.sh`). Compose is told what to show as
//! JSON, a section at a time ([`shell::Shell::tick`]), and reports controls
//! by the ids the controllers gave them.
//!
//! The guest's screen does not pass through Kotlin or the JSON: wgpu draws
//! it straight into the app's surface (`screen`).

#[macro_use]
extern crate iris_gui_core;

pub mod incoming;
pub mod json;
pub mod keys;
pub mod shell;

#[cfg(target_os = "android")]
mod jni;
#[cfg(target_os = "android")]
mod log;
#[cfg(target_os = "android")]
mod screen;

/// winit's Android support, which only its key names are used of, names the
/// entry point of apps written wholly in native code. This one is not:
/// nothing calls it.
#[cfg(target_os = "android")]
#[no_mangle]
extern "Rust" fn android_main() {}
