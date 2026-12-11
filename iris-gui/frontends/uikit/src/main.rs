//! IRIS for iPad: a pure view over `iris_gui_core::controller`, as the AppKit
//! shell is (clanker/plans/iris-newgui-plan.md). Nothing here names the
//! emulator or the model; `iris-gui/scripts/check-boundaries.sh` enforces that.
//!
//! A first, small shell: a machine picker, power, the guest's screen, a
//! hardware or on-screen keyboard, and touch, trackpad or mouse as the
//! guest's pointer.

#[cfg(target_os = "ios")]
#[macro_use]
extern crate iris_gui_core;

#[cfg(target_os = "ios")]
mod app;
#[cfg(target_os = "ios")]
mod display;
#[cfg(target_os = "ios")]
mod effects;
#[cfg(target_os = "ios")]
mod keys;
#[cfg(target_os = "ios")]
mod wake;

#[cfg(target_os = "ios")]
fn main() {
    app::run();
}

#[cfg(not(target_os = "ios"))]
fn main() {
    eprintln!("iris-uikit runs on iPadOS only; use iris-appkit on a Mac.");
}
