//! IRIS for iPad: a pure view over `iris_gui_core::controller`, as the AppKit
//! shell is (clanker/plans/iris-newgui-plan.md). Nothing here names the
//! emulator or the model; `iris-gui/scripts/check-boundaries.sh` enforces that.
//!
//! The Mac app's features where iPadOS has a counterpart: the library in a
//! sidebar, the summary page, the toolbar and a More menu for the Mac's
//! menu bar, the status lights, the guest's screen with touch, trackpad,
//! mouse and keyboard, and sheets for what the Mac shows in windows.

#[cfg(target_os = "ios")]
#[macro_use]
extern crate iris_gui_core;

#[cfg(target_os = "ios")]
mod app;
#[cfg(target_os = "ios")]
mod browser;
#[cfg(target_os = "ios")]
mod browser_table;
#[cfg(target_os = "ios")]
mod capture;
#[cfg(target_os = "ios")]
mod create_disk;
#[cfg(target_os = "ios")]
mod display;
#[cfg(target_os = "ios")]
mod effects;
#[cfg(target_os = "ios")]
mod form;
#[cfg(target_os = "ios")]
mod host;
#[cfg(target_os = "ios")]
mod keys;
#[cfg(target_os = "ios")]
mod library;
#[cfg(target_os = "ios")]
mod new_machine;
#[cfg(target_os = "ios")]
mod panels;
#[cfg(target_os = "ios")]
mod prefs;
#[cfg(target_os = "ios")]
mod settings;
#[cfg(target_os = "ios")]
mod sheet;
#[cfg(target_os = "ios")]
mod summary;
#[cfg(target_os = "ios")]
mod ui;
#[cfg(target_os = "ios")]
mod wake;
#[cfg(target_os = "ios")]
mod window;

#[cfg(target_os = "ios")]
fn main() {
    app::run();
}

#[cfg(not(target_os = "ios"))]
fn main() {
    eprintln!("iris-uikit runs on iPadOS only; use iris-appkit on a Mac.");
}
