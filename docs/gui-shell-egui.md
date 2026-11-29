# The cross-platform app (egui shell)

`iris-gui` is the original IRIS front end. It is written with egui, a Rust
GUI library that draws its own widgets, so one program runs on Windows, Linux
and macOS. No download carries it any more; it builds from a checkout.

It is also the oldest of the shells, and that shapes this page. **The egui app
was written before the controllers existed.** It has since been moved onto
them for most of what it does, but it still reaches past them in places, and
it is being replaced platform by platform by the native shells
([macOS](gui-shell-appkit.md), [Linux](gui-shell-gtk4.md) and
[Windows](gui-shell-win32.md)). New features should go into the controllers and the native
shells; treat this app as something to keep working, not something to
extend. For the overall design, read
[gui-architecture.md](gui-architecture.md) first.

- Crate: `iris-gui`, in `iris-gui/` (its sources are `iris-gui/src`).
- Toolkit: egui, through the `eframe` application framework; native file
  choosers through the `rfd` crate.
- Run from a checkout: `cargo run -p iris-gui --release`.

## How the app starts and runs

`main()` in `src/main.rs` loads the preferences, claims the single-instance
lock, and calls `eframe::run_native`, which owns the event loop and the
window. From then on eframe calls one method, `App::ui`, each time the window
needs to be redrawn.

This is the big difference from the native shells. egui is an
*immediate-mode* toolkit: there are no long-lived buttons to update. Every
redraw runs the code for the whole window again, and that code both draws
each control and asks whether it was just clicked. There is therefore no
separate `refresh` step. One pass of `App::ui` does everything in order:

1. `handle_events` calls `AppController::tick` and runs the effects it
   returns.
2. The pass draws the control column, the menus, the configuration tabs and
   the guest's screen, applying an action wherever a control was used.
3. Any dialog a controller asked for is drawn, and its answer applied.

`App` holds the `AppController` and applies actions through `run_app`, which
is this shell's `dispatch`: apply, then `run_effects`.

### Waking

The shell's `Notify` is `EguiWake` in `main.rs`. Its `wake` asks egui for a
repaint, which eframe turns into a redraw from any thread. So a finished job
or a new frame causes one more pass of `App::ui`, and the tick happens at the
top of that pass.

Because a redraw is the only thing that ever happens, the app also asks for
one on a slow timer (every 250 ms when the screen is quiet) so that the
status readouts stay current. A quiet guest still costs almost nothing.

### Carrying out effects

`src/effects.rs` holds `EffectHost`. It differs from the native shells in a
way that follows from immediate mode:

- File and folder pickers are native and modal (`rfd`, wrapped by
  `src/filedialog.rs`), so their answers are available at once.
- Confirmations, text prompts, choices and alerts are **drawn by the app
  itself** as egui windows. `EffectHost::run` only queues them;
  `EffectHost::show` draws the front one on every pass and returns an
  `Answer` on the pass in which the user clicks a button.
- Opening and revealing files goes through `src/host.rs`, and copying to the
  clipboard through egui.

`filedialog.rs` is worth reading before touching any picker. Its long header
explains the rules for where a dialog opens and why they differ by platform,
and how the app tells a cancelled dialog from one that could not be shown at
all on a Linux system with no file-chooser service.

## Map of the source

All paths are under `iris-gui/src/`.

| File | What it is |
|---|---|
| `main.rs` | `main`, the `App`, the per-frame `ui` pass, the menus, the screen panel, most small windows |
| `effects.rs` | `EffectHost`: the effect runner and the app-drawn dialogs |
| `input.rs` | egui keyboard and pointer events to `DisplayAction`s; grabbing the cursor |
| `config_ui.rs` | The configuration tabs |
| `extra_ui.rs` | Less common settings and the complete-configuration (TOML) editor |
| `scsi_menu.rs` | The SCSI menu: per-drive actions |
| `bench_ui.rs` | The Benchmark tab, over the shared `BenchController` |
| `dialogs/new_machine.rs` | The New Machine dialog |
| `dialogs/create_disk.rs` | The blank disk image dialog |
| `filedialog.rs` | Where file dialogs open, and detecting a missing chooser |
| `host.rs` | Opening URLs and files, revealing a file in the file manager |
| `i18n.rs` | egui helpers for optional captions and tooltips |

`iris-gui/build.rs` bakes the version into the binary.

## Closer look: where it follows the controllers, and where it does not

It helps to know which parts of this app are a good example of the
architecture and which are history.

**Through the controllers.** The machine library, selecting, renaming and
deleting machines, power on and off with their safety questions, saved
states, discs, quitting (including saving disks first), the serial console,
the camera test, Check Networking, the benchmark, and all keyboard and mouse
input go through `AppController` and its actions, exactly as in the native
shells. Every confirmation and prompt is an `Effect`.

**Past the controllers.** Other parts still work the way the app did before
the split:

- `main.rs` imports model modules directly (`iris_gui_core::model::...`) and
  names emulator types (`iris::...`).
- The configuration tabs (`config_ui.rs`, `extra_ui.rs`) are hand-written
  screens that edit the machine's configuration in place, through
  `AppController::config_mut`, and then tell the controller that something
  changed (`AppAction::ConfigEdited`). The native shells instead draw the
  settings from the controller's list of fields and never see the
  configuration itself.
- A few live changes are sent straight to the emulator's worker thread as
  `Cmd` messages, for example an edited list of port forwards.
- The menus and their shortcuts are written out in `main.rs` rather than
  taken from the shared command and key tables.

The boundary script knows this. `iris-gui/scripts/check-boundaries.sh`
enforces the layer rules for everything under `iris-gui/frontends/` but only
reports the egui app's count when run with `-v`; it does not fail on it.

What this means in practice: a rule that exists only in `config_ui.rs` does
not exist for the native apps. If you fix behaviour there, check whether the
same rule should be in a controller, and put it there if so.

## Closer look: the screen and captured input

**The picture.** The guest's screen is an egui texture. On each pass,
`upload_fb_texture` in `main.rs` takes the newest frame from the frame sink.
If the frame carries only a band of changed rows, it patches just that band
into the existing texture; a whole frame replaces it. The buffer then goes
back to the sink. The size it is drawn at comes from the shared sizing rule,
so a machine looks the same size here as in the native apps. A machine with
two display heads is drawn as two textures side by side.

Unlike the native shells, this app reads the frame sinks directly from the
emulator handle rather than through `SessionController::frame_sinks`; that is
one of the leftovers described above.

**Input.** `input::pump` runs once per pass. Before capture, a click on the
screen yields `DisplayAction::Capture`. While captured, it turns egui's
events into physical keys and relative mouse movement and returns them as
`DisplayAction`s; the display controller decides what the special chords do.
`input.rs` also grabs or frees the host cursor to match the controller's
capture state.

egui has habits of its own that this file works around. It turns Ctrl+C,
Ctrl+X and Ctrl+V into clipboard commands and discards the key press, so the
guest would never see them; `pump` sends the letter to the guest itself in
that case. And egui has no name for some keys found only on Japanese
keyboards, so one of them is recognised by elimination.

## Closer look: one window, drawn every frame

The layout is a control column on the left and the guest's screen on the
right. Because the whole window is redrawn on every pass, state that a
native toolkit would keep inside its widgets lives in fields of `App`
instead: which tab is showing, which windows are open, the text being typed
into a prompt.

Two consequences are easy to trip over:

- **Window operations must happen on the event-loop thread.** Resizing,
  full screen and closing are sent as egui viewport commands from inside the
  pass, never called from another thread.
- **A pass must be cheap.** Anything slow freezes the whole window, since
  drawing and logic share the pass. Slow work is a `Job`, as everywhere
  else, and the pass only reads its progress.

## Packaging

`iris-gui/Cargo.toml` still carries `.deb` and `.rpm` metadata and
`iris-gui/iris-gui.desktop` a Linux launcher entry, for building a package of
the egui app by hand. The release scripts in `scripts/dist/` no longer do:
the Windows, Linux and macOS packages each contain that platform's native
app. `scripts/dist/macos-bundle.sh` still builds an egui `IRIS.app` from
source. `scripts/dist/README.md`
describes all of them.
