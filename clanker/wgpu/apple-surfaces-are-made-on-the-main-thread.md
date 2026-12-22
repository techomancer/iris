# Apple surfaces are made on the main thread, and iOS needs two device fixes

Status: rule, 2026-12-22 (branch `apple-wgpu-display`). Seen in an iPhone 17
simulator (iOS 27.2) and in the AppKit shell on an Apple-silicon Mac (an Indy
PROM's screen at Actual Size and Fit, a scripted pointer; the window resized
with the script's `window:W,H`, full screen, the detached display window and
back, minimised and restored from lldb). Not run: a real iPhone or iPad. Two
heads were tried on the Mac with a second Newport added to an Indy by hand
(`type = "newport"`, `at = "gio0"`): head 0 never draws and head 1 is black
at the PROM, the same on the shell from before this work, so that machine
shows nothing about the new path. Reviewed by a second session the same
day; its findings are folded in below, and after them both shells were run
again: a real stop and a second start draw on each (the Mac three starts),
and on the iPhone the library shown over a running machine and back neither
froze the app nor lost the picture. The Mac's layer count was not measured.

Scripting a stop: Power Off asks with a three-way choice (Cancel, Shut down
IRIX, Force stop), so the answer hook wants `choose:2`; `yes` dismisses it
and the machine keeps running.

**Symptom.** With the UIKit shell's view given to `DirectHead`, the first
start would panic in `raw-window-metal` ("can only access UIView on the main
thread"): `DirectRenderer::new` runs on the machine's thread and made the
surface there.

**Cause.** wgpu's Metal backend reads the view's layer when it makes a
surface (`Layer::from_ui_view`, `from_ns_view`), which only the main thread
may do. Configuring and presenting are fine on any thread.

**Rule.** On Apple targets `DirectRenderer::new` leaves the window alone and
sets the head's `pending` flag, and the shell calls `DirectHead::attach` from
its main thread while a machine runs (both shells do, every tick).
`set_window` from the shell is already on the main thread. A new Apple shell
must call `attach`, or nothing is drawn. `attach` returns the error when the
surface cannot be made; the shells show it as a toast.

**Do not take the head's lock on every tick.** The machine's display thread
holds `DirectHead::state` across a whole present, `nextDrawable` included,
which with vertical sync is up to a refresh. `attach` and `size` therefore go
by two atomics (`pending`, `shown`) and lock only when a machine waits.

A view whose own layer is a `CAMetalLayer` (`layerClass`) gets the surface on
that layer; wgpu sets the drawable's size when the shell calls
`DirectHead::resize`, so the view sets only `contentsScale`.

**Two device fixes iOS needed** (`iris-display/src/wgpu/device.rs`):

- `backend = "auto"` chose Metal on macOS only, and Vulkan then GL
  elsewhere; iOS has neither. It is Metal on every Apple target now.
- `Limits::default()` asks for 16 inter-stage shader variables; the iOS
  simulator's GPU has 15, and a request above the adapter's fails outright.
  The defaults are lowered to the adapter's (`or_worse_values_from`), and
  `Caps::below_default` names the first one that fell short. A window only
  draws a quad; a board's GPU raster is written against the defaults, so
  `gate::open_raster_gpu` refuses a device with `below_default` set, as
  the device request itself used to.

**The Mac shell** (`iris-gui/frontends/appkit/src/display.rs`). Its
display view keeps its own layout (scrolling at Actual Size, two heads side
by side, the window closing up around the picture), so each head has a child
`HeadView` placed exactly over its picture's rectangle and given to its
`DirectHead` with a placer that fills the window; `hitTest:` returns nil so
the display view keeps the mouse. `poll` (every tick while running) attaches
and takes up a new picture size; `draw` re-places the children.

**Give wgpu a view whose own layer is a `CAMetalLayer`.** Given a view with
a plain layer, `raw-window-metal` adds a new Metal sublayer (with observers)
for every surface and nothing ever removes it: one leaked layer, and its last
drawable, per machine start. `HeadView` hosts its own `CAMetalLayer` (set
before `wantsLayer`), as the UIKit view does through `layerClass`, and the
shell sets its `contentsScale`.

**A Mac window off screen needs no handling.** wgpu 30's Metal
`acquire_texture` returns `Occluded` while the hosting `NSWindow` is not
visible and `Presenter` skips the frame. (A first version took the window
away and gave it back, which only multiplied the leak above.) That check is
macOS only: on iOS a `DisplayView` gives its window up in `didMoveToWindow`
when it leaves its window (back at the library on an iPhone with the machine
running) and gets it again at the next layout. Whether `nextDrawable` would
in fact stall there was not measured.

**Testing the Mac shell without the user's library.** `IRIS_GUI_DATA_DIR`
names a scratch library (the pidfile is in it too, so no running IRIS is
touched); `IRIS_APPKIT_SCRIPT="select:NAME;toolbar.power-on;menu.view-fit;at:X,Y;dump:display"`
drives it, and `screencapture -x -o -l <window id>` pictures only its window
(the id from `CGWindowListCopyWindowInfo`, owner `iris-appkit`).

**A frame that comes while the window is hidden is kept.** wgpu's
`Occluded` covers a window behind others, not only a minimised one, and
`Presenter::present` used to return before taking such a frame in. With a
still guest screen the window then came back black (a GPU frame is unpacked
only in `present`) or a frame behind. `present` now uploads or unpacks
whatever the surface says, and `DirectHead::redraw` shows the layers again;
the AppKit shell calls it from its occlusion change (`DisplayView::reshow`).
A test window started from a background shell is usually occluded:
`screencapture -l` of it shows the stale layer, which looks exactly like a
rendering bug.

`State::check` also prints to stderr: the shells install no logger, and
`log::error!` alone said nothing.

The raster units accept Metal since the same day:
[metal-is-admitted-for-the-raster-units.md](metal-is-admitted-for-the-raster-units.md).
