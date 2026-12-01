# GTK 4 has no pointer lock; capture is made below it

**Kind:** rule. Confirmed 2026-12-01 against GTK 4.22.4.

## The rule

GDK 4 exposes no way to grab, lock, confine or warp a pointer. The only
grab-related entry point in the installed headers is
`gdk_display_device_is_grabbed`, which only reports. GTK 3's
`gdk_pointer_grab` and `gdk_device_warp` are gone and have no successor.

So a GTK 4 app that needs real pointer capture has to go to the display
server underneath, through GDK's own connection:

| Server | Mechanism |
|---|---|
| Wayland | `zwp_pointer_constraints_v1.lock_pointer` + `zwp_relative_pointer_v1` |
| X11 | `XGrabPointer` with `confine_to`, plus `XWarpPointer` back to the middle |

`iris-gui/frontends/gtk4/src/capture.rs` does both. Check this before
reaching for a GTK API that sounds like it should exist.

## The symptom this caused

The Linux app had no working mouse in the guest on a fresh install, and it
looked like a missing feature rather than a bug:

- the GTK shell only ever sent `DisplayAction::PointerAt`, an absolute
  position, because that is all it could produce;
- `DisplayController::apply_with` **drops** `PointerAt` unless the pointer
  mode is Follow (`let (true, Some(p)) = (follow, pointer) else { return fx }`);
- `PointerMode::Capture` is `#[default]`.

Three correct-looking pieces, no working mouse. The GTK shell was also the
only shell that never called `follows_pointer`, which is the cheapest way to
spot this class of mismatch: if a shell ignores a preference that the core
branches on, the two disagree silently.

## Gotchas in the Wayland path

- **Under a lock the compositor sends no position at all.** Motion must come
  from the relative-pointer protocol; GTK's `EventControllerMotion` goes
  quiet, so a shell that computes deltas from GTK positions gets nothing.
  This is the bug QEMU's GTK backend has.
- **A new Wayland object inherits the event queue of the object that created
  it**, not of its arguments. Binding the two managers on a queue of our own
  is what keeps their children's events out of GDK's queue; creating them from
  GDK's own `wl_pointer` would deliver the events to GDK, which would drop
  them.
- **The libwayland backend is required**, not preferred:
  `wayland-backend/client_system`. Only it can wrap GDK's `wl_display` and
  GDK's existing proxies (`Backend::from_foreign_display`, `ObjectId::from_ptr`).
  The pure-Rust backend cannot.
- **GDK reads the socket**, so only `dispatch_pending` is ever needed — never
  a blocking dispatch, which would fight GDK's main loop. A tick callback
  drains the queue once a frame.
- **Requests need a flush.** `destroy` on the lock is only a request; without
  `Connection::flush` the pointer can stay locked until GDK next writes, which
  an idle window may not do for a while.
- Buttons and the wheel keep arriving through GTK while the pointer is held,
  on both servers. Only motion and the cursor change.

## Gotchas in the X11 path

- `owner_events: true` on the grab, so events still reach the widget they are
  over and GTK's own handlers keep working.
- The warp's own motion event reports the middle of the view: treat a
  zero delta as the echo and send nothing, or every real move is doubled.
- `XWarpPointer` counts device pixels; GTK hands out logical ones. Multiply by
  the scale factor or capture drifts on a HiDPI screen.

## Also still true of GTK's own button handling

A `gtk::GestureClick` with `set_button(0)` reports every button. The held mask
comes from the event state (`BUTTON1_MASK` and friends), and the pressed or
released button has to be added to or removed from it by hand, because the
state describes the moment *before* the event.

While the pointer is held, the shell also has to tell `capture.rs` the held
mask on every press and release: the Wayland deltas arrive on a tick of their
own, and a delta sent with an empty mask would end a drag, because the core
sends the guest every change of the button mask it sees.

## Related

- [[gtk4-has-no-pointer-lock-use-follow-mode]] — the superseded note this
  replaces, and why it misled.
- [[removed-config-keys-must-be-folded-not-deleted]] — the same shape of bug:
  two layers each correct alone, disagreeing in the middle.
