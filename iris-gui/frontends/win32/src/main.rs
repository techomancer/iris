//! IRIS, the native Windows front end: a pure view over
//! `iris_gui_core::controller` (clanker/plans/iris-newgui-plan.md).
//!
//! Layers and rules: the controller contract (Action in, Effect out,
//! exhaustive matches, widget ids, shortcuts as data). Nothing here names the
//! emulator or the model; `iris-gui/scripts/check-boundaries.sh` enforces
//! that. Win32 for the windows, menus and dialogs, Direct2D and DirectWrite
//! for what is drawn.

// A release build is a Windows program, with no console behind it; a debug
// build keeps the console for the script hooks' output.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

#[cfg(windows)]
#[macro_use]
extern crate iris_gui_core;

#[cfg(windows)]
mod app;
#[cfg(windows)]
mod browser;
#[cfg(windows)]
mod display;
#[cfg(windows)]
mod effects;
#[cfg(windows)]
mod forms;
#[cfg(windows)]
mod gfx;
#[cfg(windows)]
mod icons;
#[cfg(windows)]
mod keys;
#[cfg(windows)]
mod menu;
#[cfg(windows)]
mod panels;
#[cfg(windows)]
mod power;
#[cfg(windows)]
mod shot;
#[cfg(windows)]
mod ui;
#[cfg(windows)]
mod views;
#[cfg(windows)]
mod wake;
#[cfg(windows)]
mod win;
#[cfg(windows)]
mod window;

#[cfg(windows)]
fn main() {
    std::process::exit(app::run());
}

#[cfg(not(windows))]
fn main() {
    eprintln!("iris-win32 runs on Windows; use iris-appkit on macOS and iris-gtk on Linux.");
}
