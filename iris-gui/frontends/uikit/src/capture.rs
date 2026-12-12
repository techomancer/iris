//! Pointer capture: a trackpad or mouse given to the guest outright.
//!
//! Follow mode (the default, and the only way for a finger) steers the
//! guest's pointer toward the iPad's, which trails it a little and cannot
//! move past the screen's edge. Capture hands the guest the raw motion
//! instead, as the Mac app's capture does: what 3D programs and games want.
//!
//! The app asks iPadOS to lock the pointer (the root view controller's
//! `prefersPointerLocked`, see `window.rs`) and reads the mouse through the
//! GameController framework, which reports motion, buttons and the wheel
//! whether or not the pointer is locked. iPadOS only locks the pointer for
//! an app that fills the screen; in a Stage Manager or Split View window the
//! guest still gets the motion, and the iPad's pointer moves too.
//!
//! The controller owns whether input is captured (`DisplayController`); the
//! handlers here pass motion on only while it says so, and only from the
//! main queue, where GameController calls them.

use std::cell::Cell;
use std::ptr::NonNull;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::Bool;
use objc2_foundation::{NSNotification, NSNotificationCenter, NSOperationQueue};
use objc2_game_controller::{GCControllerButtonInput, GCControllerDirectionPad, GCMouse, GCMouseInput};
use iris_gui_core::controller::display::DisplayAction;

thread_local! {
    /// The guest has the pointer.
    static CAPTURED: Cell<bool> = const { Cell::new(false) };
    /// The guest's buttons held now (bit 0 left, 1 right, 2 middle).
    static BUTTONS: Cell<u8> = const { Cell::new(0) };
}

/// Whether the guest has the pointer (what `prefersPointerLocked` answers).
pub fn captured() -> bool {
    CAPTURED.with(|c| c.get())
}

/// Follow the controller's capture state; whether it changed.
pub fn set_captured(on: bool) -> bool {
    if !on {
        BUTTONS.with(|b| b.set(0));
    }
    CAPTURED.with(|c| c.replace(on)) != on
}

/// Whether a mouse or trackpad is attached (capture needs one).
pub fn mouse_present() -> bool {
    // SAFETY: GameController's class getter.
    unsafe { GCMouse::mice() }.count() > 0
}

fn send(dx: f32, dy: f32, wheel_lines: f32) {
    let buttons = BUTTONS.with(|b| b.get());
    crate::app::display(DisplayAction::Pointer { dx, dy, buttons, wheel_lines, wheel_points: 0.0 });
}

fn button(bit: u8, pressed: bool) {
    if !captured() {
        return;
    }
    BUTTONS.with(|b| b.set(if pressed { b.get() | bit } else { b.get() & !bit }));
    send(0.0, 0.0, 0.0);
}

/// Give `mouse`'s motion, buttons and wheel to the guest while captured.
fn wire(mouse: &GCMouse) {
    // SAFETY: GameController's documented handler setters, with blocks of the
    // documented shapes; the input keeps the blocks.
    unsafe {
        let Some(input) = mouse.mouseInput() else { return };
        let moved = RcBlock::new(|_: NonNull<GCMouseInput>, dx: f32, dy: f32| {
            // GameController's y grows upward; the guest's downward.
            if captured() {
                send(dx, -dy, 0.0);
            }
        });
        input.setMouseMovedHandler(&*moved as *const _ as *mut _);
        let press = |bit: u8| RcBlock::new(move |_: NonNull<GCControllerButtonInput>, _value: f32, pressed: Bool| button(bit, pressed.as_bool()));
        let left = press(0x01);
        input.leftButton().setPressedChangedHandler(&*left as *const _ as *mut _);
        if let Some(right) = input.rightButton() {
            let b = press(0x02);
            right.setPressedChangedHandler(&*b as *const _ as *mut _);
        }
        if let Some(middle) = input.middleButton() {
            let b = press(0x04);
            middle.setPressedChangedHandler(&*b as *const _ as *mut _);
        }
        let scrolled = RcBlock::new(|_: NonNull<GCControllerDirectionPad>, _x: f32, y: f32| {
            if captured() && y != 0.0 {
                send(0.0, 0.0, -y);
            }
        });
        input.scroll().setValueChangedHandler(&*scrolled as *const _ as *mut _);
    }
}

/// Wire every mouse attached now and every one attached later. Call once.
pub fn start() {
    // SAFETY: GameController's class getter.
    for m in unsafe { GCMouse::mice() }.iter() {
        wire(&m);
    }
    let connected = RcBlock::new(|note: NonNull<NSNotification>| {
        // SAFETY: the notification GameController posts carries the mouse.
        let note = unsafe { note.as_ref() };
        if let Some(mouse) = note.object().and_then(|o| o.downcast::<GCMouse>().ok()) {
            wire(&mouse);
        }
    });
    // SAFETY: the notification name is GameController's constant; the main
    // queue runs the block, where the rest of the shell lives. The observer
    // is kept for the app's life.
    unsafe {
        let observer = NSNotificationCenter::defaultCenter().addObserverForName_object_queue_usingBlock(
            Some(objc2_game_controller::GCMouseDidConnectNotification),
            None,
            Some(&NSOperationQueue::mainQueue()),
            &connected,
        );
        std::mem::forget::<Retained<_>>(observer);
    }
}
