//! Real pointer capture: the mouse belongs to the guest until it is released.
//!
//! GTK 4 has no pointer lock, warp or grab of its own, so this goes to the
//! display server below it, through GDK's own connection — no second display
//! is opened and no second event loop runs.
//!
//! **Wayland.** `zwp_pointer_constraints_v1` locks the pointer where it is and
//! `zwp_relative_pointer_v1` reports motion as deltas. Both objects are made
//! from managers this module binds on an event queue of its own, on GDK's
//! `wl_display`; because a new object inherits the queue of the manager that
//! created it, their events arrive here and never in GDK's queue. GDK reads
//! the socket as part of its main loop, which fills every queue, so a tick
//! callback only has to drain ours. Under a lock the compositor sends no
//! position at all, which is why the deltas cannot come from GTK.
//!
//! **X11.** A confining `XGrabPointer` keeps the pointer inside the view, and
//! after every motion event it is warped back to the middle of it. GTK still
//! delivers those events, so the delta is simply how far the pointer got from
//! the middle before the warp.
//!
//! Buttons and the wheel need none of this: both servers keep delivering them
//! to the surface, so the view sends them as it always did. Only motion and
//! the cursor change while captured.
//!
//! The shell drives this the way the Windows one drives its raw input:
//! [`set_captured`] follows the display controller, and every delta becomes a
//! `DisplayAction::Pointer`.

use std::cell::{Cell, RefCell};

use gtk::prelude::*;
use gtk::{gdk, glib, graphene};
use gtk4 as gtk;
use iris_gui_core::controller::display::DisplayAction;

/// Which display server is under GTK, decided once from the `GdkDisplay`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Server {
    Wayland,
    X11,
    Other,
}

fn server(display: &gdk::Display) -> Server {
    // The backend is named by its type, the one thing both GDK backends
    // always expose; `gdk_wayland_display_get_type` would need the headers.
    match display.type_().name() {
        "GdkWaylandDisplay" => Server::Wayland,
        "GdkX11Display" => Server::X11,
        _ => Server::Other,
    }
}

thread_local! {
    /// The buttons the view says are held, so a motion delta carries them.
    /// Without this a drag would end the moment the pointer moved: the
    /// controller sends the guest every change of the button mask.
    static BUTTONS: Cell<u8> = const { Cell::new(0) };
    /// The X11 grab, and what the view's middle is in surface pixels.
    static X11: RefCell<Option<x11::Grab>> = const { RefCell::new(None) };
    /// The Wayland lock and its relative pointer, with the tick that drains them.
    static WL: RefCell<Option<wl::Lock>> = const { RefCell::new(None) };
}

/// Whether the mouse can be captured at all here. A compositor without the
/// pointer-constraints protocol cannot lock a pointer, and nothing else can
/// do it for it.
pub fn available(display: &gdk::Display) -> bool {
    match server(display) {
        Server::Wayland => wl::available(display),
        Server::X11 => x11::available(),
        Server::Other => false,
    }
}

/// The buttons held now, as the view sees them. Called on every press and
/// release so a delta sent from the Wayland tick carries the right mask.
pub fn set_buttons(buttons: u8) {
    BUTTONS.set(buttons);
}

fn buttons() -> u8 {
    BUTTONS.get()
}

/// Hold the pointer for `view`, or give it back. Says whether it took: a
/// caller that asked for a capture and got `false` must not pretend the mouse
/// is captured, because the pointer is still the host's.
pub fn set_captured(view: &impl IsA<gtk::Widget>, on: bool) -> bool {
    let view = view.as_ref();
    let Some(display) = view.root().and_then(|r| r.native()).map(|n| n.display()) else {
        return false;
    };
    let took = match server(&display) {
        Server::Wayland => wl::set(view, on),
        Server::X11 => x11::set(view, on),
        Server::Other => false,
    };
    // Hide the cursor only once the pointer is really held. Wayland's lock
    // hides it by itself on most compositors; X11's grab does not, and a
    // visible cursor frozen in the middle of the view looks like a hang.
    if took && on {
        view.set_cursor_from_name(Some("none"));
    } else {
        view.set_cursor(None);
    }
    if !on {
        BUTTONS.set(0);
    }
    took
}

/// A motion event GTK delivered while captured: the delta to send, when this
/// server takes motion from GTK at all.
///
/// X11 answers with how far the pointer moved from the middle of the view and
/// warps it back. Wayland answers `None`: its deltas arrive from the
/// compositor instead, and the position GTK reports under a lock never moves.
pub fn motion(view: &impl IsA<gtk::Widget>, x: f64, y: f64) -> Option<(f32, f32)> {
    x11::motion(view.as_ref(), x, y)
}

/// Send one delta to the guest. Buttons ride along unchanged, so a drag
/// survives the move.
fn send(dx: f32, dy: f32) {
    if dx == 0.0 && dy == 0.0 {
        return;
    }
    crate::app::display(DisplayAction::Pointer { dx, dy, buttons: buttons(), wheel_lines: 0.0, wheel_points: 0.0 });
}

/// The Wayland lock: the pointer constraints and relative pointer protocols.
mod wl {
    use super::*;

    use wayland_client::globals::{registry_queue_init, GlobalListContents};
    use wayland_client::protocol::{wl_pointer::WlPointer, wl_registry::WlRegistry, wl_surface::WlSurface};
    use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle};
    use wayland_protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1::{self, ZwpLockedPointerV1};
    use wayland_protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::{Lifetime, ZwpPointerConstraintsV1};
    use wayland_protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1;
    use wayland_protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1::{self, ZwpRelativePointerV1};

    // GDK's own handles. Declared here rather than taken from a `gdk4-wayland`
    // crate: these four are the whole of what is needed, and a bound crate
    // would have to be kept in step with the gtk4 version as well.
    extern "C" {
        fn gdk_wayland_display_get_wl_display(display: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
        fn gdk_wayland_surface_get_wl_surface(surface: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
        fn gdk_wayland_device_get_wl_pointer(device: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
    }

    /// What the compositor has told us since the last drain.
    #[derive(Default)]
    pub struct Events {
        motion: Vec<(f32, f32)>,
        /// The compositor dropped the lock; the capture is over whatever we think.
        lost: bool,
    }

    pub struct Lock {
        /// GDK's connection, kept so the destroys can be flushed on the way out.
        conn: Connection,
        queue: EventQueue<Events>,
        events: Events,
        locked: ZwpLockedPointerV1,
        relative: ZwpRelativePointerV1,
        tick: Option<gtk::TickCallbackId>,
    }

    impl Drop for Lock {
        fn drop(&mut self) {
            if let Some(tick) = self.tick.take() {
                tick.remove();
            }
            self.relative.destroy();
            self.locked.destroy();
            // The destroys are requests; without a flush the pointer stays
            // locked until GDK next writes, which it may not do while the
            // guest window is idle.
            let _ = self.conn.flush();
        }
    }

    impl Dispatch<ZwpRelativePointerV1, ()> for Events {
        fn event(
            state: &mut Events,
            _: &ZwpRelativePointerV1,
            event: zwp_relative_pointer_v1::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Events>,
        ) {
            // `dx`/`dy` and not the unaccelerated pair: the host's pointer
            // acceleration is what the user has already tuned, and the guest
            // applies its own on top either way.
            if let zwp_relative_pointer_v1::Event::RelativeMotion { dx, dy, .. } = event {
                state.motion.push((dx as f32, dy as f32));
            }
        }
    }

    impl Dispatch<ZwpLockedPointerV1, ()> for Events {
        fn event(
            state: &mut Events,
            _: &ZwpLockedPointerV1,
            event: zwp_locked_pointer_v1::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Events>,
        ) {
            if matches!(event, zwp_locked_pointer_v1::Event::Unlocked) {
                state.lost = true;
            }
        }
    }

    impl Dispatch<WlRegistry, GlobalListContents> for Events {
        fn event(_: &mut Events, _: &WlRegistry, _: <WlRegistry as Proxy>::Event, _: &GlobalListContents, _: &Connection, _: &QueueHandle<Events>) {}
    }

    wayland_client::delegate_noop!(Events: ignore ZwpPointerConstraintsV1);
    wayland_client::delegate_noop!(Events: ignore ZwpRelativePointerManagerV1);

    /// GDK's connection, wrapped so objects can be made on it. The libwayland
    /// backend is what makes this legal: GDK owns the display, we only borrow it.
    fn connect(display: &gdk::Display) -> Option<Connection> {
        let ptr = unsafe { gdk_wayland_display_get_wl_display(display.as_ptr() as *mut _) };
        if ptr.is_null() {
            return None;
        }
        let backend = unsafe { wayland_backend::client::Backend::from_foreign_display(ptr as *mut _) };
        Some(Connection::from_backend(backend))
    }

    /// Wrap one of GDK's own objects, by id, so it can be passed as an argument.
    fn borrow<P: Proxy>(conn: &Connection, ptr: *mut std::ffi::c_void) -> Option<P> {
        if ptr.is_null() {
            return None;
        }
        let id = unsafe { wayland_backend::client::ObjectId::from_ptr(P::interface(), ptr as *mut _) }.ok()?;
        P::from_id(conn, id).ok()
    }

    /// Whether this compositor can lock a pointer and report deltas.
    pub fn available(display: &gdk::Display) -> bool {
        // `query_registry` answers from the globals GDK already has, with no
        // round trip, so this is cheap enough to ask on every menu rebuild.
        query(display, "zwp_pointer_constraints_v1") && query(display, "zwp_relative_pointer_manager_v1")
    }

    fn query(display: &gdk::Display, global: &str) -> bool {
        extern "C" {
            fn gdk_wayland_display_query_registry(display: *mut std::ffi::c_void, global: *const std::ffi::c_char) -> glib::ffi::gboolean;
        }
        let name = std::ffi::CString::new(global).expect("a global's name has no nul");
        unsafe { gdk_wayland_display_query_registry(display.as_ptr() as *mut _, name.as_ptr()) != 0 }
    }

    pub fn set(view: &gtk::Widget, on: bool) -> bool {
        if !on {
            WL.replace(None);
            return true;
        }
        if WL.with_borrow(Option::is_some) {
            return true;
        }
        match engage(view) {
            Some(lock) => {
                WL.replace(Some(lock));
                true
            }
            None => false,
        }
    }

    fn engage(view: &gtk::Widget) -> Option<Lock> {
        let native = view.root()?.native()?;
        let display = native.display();
        let conn = connect(&display)?;
        let (globals, queue) = registry_queue_init::<Events>(&conn).ok()?;
        let qh = queue.handle();
        let constraints: ZwpPointerConstraintsV1 = globals.bind(&qh, 1..=1, ()).ok()?;
        let manager: ZwpRelativePointerManagerV1 = globals.bind(&qh, 1..=1, ()).ok()?;

        let surface: WlSurface = borrow(&conn, unsafe { gdk_wayland_surface_get_wl_surface(native.surface()?.as_ptr() as *mut _) })?;
        let device = display.default_seat()?.pointer()?;
        let pointer: WlPointer = borrow(&conn, unsafe { gdk_wayland_device_get_wl_pointer(device.as_ptr() as *mut _) })?;

        // Persistent, so the lock comes back by itself when the pointer
        // re-enters the surface; a capture that outlives a focus flicker is
        // what the controller's release grace expects.
        let locked = constraints.lock_pointer(&surface, &pointer, None, Lifetime::Persistent, &qh, ());
        let relative = manager.get_relative_pointer(&pointer, &qh, ());
        let mut lock = Lock { conn: conn.clone(), queue, events: Events::default(), locked, relative, tick: None };
        // The requests are only queued until something writes them.
        lock.conn.flush().ok()?;

        let tick = view.add_tick_callback(|_, _| {
            drain();
            glib::ControlFlow::Continue
        });
        lock.tick = Some(tick);
        Some(lock)
    }

    /// Take what the compositor has sent and pass it on. Called once a frame
    /// while captured; `dispatch_pending` does no I/O, so an idle frame costs
    /// nothing.
    fn drain() {
        let (motion, lost) = WL.with_borrow_mut(|held| {
            let Some(lock) = held.as_mut() else { return (Vec::new(), false) };
            // GDK reads the socket; this only takes what is already ours.
            let _ = lock.queue.dispatch_pending(&mut lock.events);
            (std::mem::take(&mut lock.events.motion), std::mem::replace(&mut lock.events.lost, false))
        });
        for (dx, dy) in motion {
            super::send(dx, dy);
        }
        if lost {
            // The compositor took the pointer back (another window's grab, a
            // session switch). Tell the controller, so the shell and the
            // guest agree about who has the mouse.
            crate::app::display(DisplayAction::Release);
        }
    }
}

/// The X11 grab: confine the pointer to the view and warp it back to the middle.
mod x11 {
    use super::*;

    extern "C" {
        fn gdk_x11_display_get_xdisplay(display: *mut std::ffi::c_void) -> *mut x11_dl::xlib::Display;
        fn gdk_x11_surface_get_xid(surface: *mut std::ffi::c_void) -> std::ffi::c_ulong;
    }

    pub struct Grab {
        xlib: x11_dl::xlib::Xlib,
        dpy: *mut x11_dl::xlib::Display,
        xid: std::ffi::c_ulong,
        /// Where the pointer is put back, in the view's own coordinates.
        home: (f64, f64),
        /// The surface pixel that is, which is what `XWarpPointer` wants.
        home_px: (i32, i32),
    }

    impl Drop for Grab {
        fn drop(&mut self) {
            unsafe {
                (self.xlib.XUngrabPointer)(self.dpy, 0);
                (self.xlib.XFlush)(self.dpy);
            }
        }
    }

    /// Xlib is loaded at run time, so a host without it simply cannot capture
    /// under X11 rather than failing to start.
    pub fn available() -> bool {
        x11_dl::xlib::Xlib::open().is_ok()
    }

    pub fn set(view: &gtk::Widget, on: bool) -> bool {
        if !on {
            X11.replace(None);
            return true;
        }
        if X11.with_borrow(Option::is_some) {
            return true;
        }
        match engage(view) {
            Some(grab) => {
                X11.replace(Some(grab));
                true
            }
            None => false,
        }
    }

    fn engage(view: &gtk::Widget) -> Option<Grab> {
        use x11_dl::xlib;

        let native = view.root()?.native()?;
        let display = native.display();
        let xlib = xlib::Xlib::open().ok()?;
        let dpy = unsafe { gdk_x11_display_get_xdisplay(display.as_ptr() as *mut _) };
        let xid = unsafe { gdk_x11_surface_get_xid(native.surface()?.as_ptr() as *mut _) };
        if dpy.is_null() || xid == 0 {
            return None;
        }
        let mut grab = Grab { xlib, dpy, xid, home: (0.0, 0.0), home_px: (0, 0) };
        grab.measure(view)?;

        // `owner_events` true: the pointer cannot leave `confine_to`, but
        // events still reach the widget they are over, so GTK's own handlers
        // keep working and only the delta changes.
        let mask = (xlib::PointerMotionMask | xlib::ButtonPressMask | xlib::ButtonReleaseMask) as std::ffi::c_uint;
        let ok = unsafe {
            (grab.xlib.XGrabPointer)(grab.dpy, grab.xid, 1, mask, xlib::GrabModeAsync, xlib::GrabModeAsync, grab.xid, 0, xlib::CurrentTime)
        };
        if ok != xlib::GrabSuccess {
            return None;
        }
        grab.warp();
        Some(grab)
    }

    impl Grab {
        /// The middle of the view, in its own coordinates and in surface pixels.
        fn measure(&mut self, view: &gtk::Widget) -> Option<()> {
            let (w, h) = (f64::from(view.width()), f64::from(view.height()));
            if w <= 0.0 || h <= 0.0 {
                return None;
            }
            self.home = (w / 2.0, h / 2.0);
            // X11 counts device pixels; GTK hands out logical ones.
            let root = view.root()?;
            let at = view.compute_point(&root, &graphene::Point::new(self.home.0 as f32, self.home.1 as f32))?;
            let scale = view.scale_factor().max(1) as f32;
            self.home_px = ((at.x() * scale) as i32, (at.y() * scale) as i32);
            Some(())
        }

        fn warp(&self) {
            unsafe {
                (self.xlib.XWarpPointer)(self.dpy, 0, self.xid, 0, 0, 0, 0, self.home_px.0, self.home_px.1);
                (self.xlib.XFlush)(self.dpy);
            }
        }
    }

    pub fn motion(view: &gtk::Widget, x: f64, y: f64) -> Option<(f32, f32)> {
        X11.with_borrow_mut(|held| {
            let grab = held.as_mut()?;
            // The view may have been resized since the grab; the middle moves with it.
            if grab.home == (0.0, 0.0) || f64::from(view.width()) / 2.0 != grab.home.0 || f64::from(view.height()) / 2.0 != grab.home.1 {
                grab.measure(view)?;
            }
            let (dx, dy) = (x - grab.home.0, y - grab.home.1);
            // The warp's own motion event, which must not be a delta of its own.
            if dx == 0.0 && dy == 0.0 {
                return None;
            }
            grab.warp();
            Some((dx as f32, dy as f32))
        })
    }
}
