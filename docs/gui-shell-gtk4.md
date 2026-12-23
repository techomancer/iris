# The Linux app (GTK 4 shell)

`iris-gtk` is the native Linux front end. It is a shell in the sense of
[gui-architecture.md](gui-architecture.md): a thin GTK view over the
controllers in `iris-gui-core`. Read that page first; this one only covers
what is particular to GTK and the Linux desktop.

- Crate: `iris-gui-gtk`, in `iris-gui/frontends/gtk4`. Binary: `iris-gtk`.
- Toolkit: GTK 4 with libadwaita, through the `gtk4` and `libadwaita` Rust
  bindings. It needs GTK 4.12 and libadwaita 1.5 or newer.
- Run from a checkout: `cargo run -p iris-gui-gtk --release`.

On other systems the crate still builds, into a program that only prints that
it runs on Linux. That keeps `cargo build --workspace` working everywhere.

## How the app starts and runs

`src/main.rs` only declares the modules and calls `app::run()`. Everything
else begins in `src/app.rs`:

1. `run()` creates an `AdwApplication` with the id `io.techomancer.iris.gtk`
   and enters its main loop. GLib owns the event loop from here on.
2. On the first activation, `start()` loads the shell's bit of CSS, creates
   the wake, calls `AppController::launch`, gives the wake to both frame
   sinks, registers the menu actions, builds the main window, and runs a
   first `refresh()` and `tick()`.
3. Only one copy runs. `GApplication` itself hands a second launch over to
   the first, which presents its window. The shell also exits if the
   controller finds another IRIS front end already running.

As in the other shells, the controller and the windows live in one `Shell`
struct in a thread-local cell, and three functions are the whole loop:
`dispatch(action)`, `tick()` and `refresh()`.

### Waking

`src/wake.rs` is the shell's `Notify`. `GlibWake::wake` adds an idle callback
to the GLib main loop that runs `app::tick`, and a flag makes sure that many
wakes in a row queue only one. For things that are due at a time rather than
after an event, `refresh()` asks `AppController::wake_due_in` and keeps a
single GLib timeout for it.

### Carrying out effects

`src/effects.rs` matches every `Effect`:

| Effect | GTK |
|---|---|
| `PickFile`, `PickFolder` | `GtkFileDialog`, which goes through the desktop's file-chooser portal |
| `Confirm`, `Choose`, `Alert`, `AskText` | `AdwAlertDialog` (with an entry for `AskText`) |
| `OpenUrl` | `GtkUriLauncher` |
| `OpenPath`, `RevealPath` | `GtkFileLauncher` (open, or open the containing folder) |
| `CopyToClipboard` | the display's clipboard |
| `Toast` | an `AdwToast` over the main window |
| `OpenSettings`, `Quit` | handed back to `app.rs` |

There is one real difference from the macOS shell here. **GTK dialogs are
asynchronous**: showing one returns at once, and the user's choice arrives
later in a callback. So `effects::run` does not return answers. Each dialog's
callback calls `app::answer`, which dispatches
`AppAction::Answer` when the user has decided. The controllers do not notice
the difference, because an answer is just another action whenever it comes.

## Map of the source

All paths are under `iris-gui/frontends/gtk4/src/`.

| File | What it is |
|---|---|
| `main.rs` | Module list and entry point |
| `app.rs` | The application, the `Shell`, `dispatch` / `tick` / `refresh`, quitting |
| `wake.rs` | `GlibWake`, the shell's `Notify` |
| `effects.rs` | The effect runner |
| `window.rs` | The main window: sidebar, header bar, machine pane, toasts, full screen, the detached display window |
| `toolbar.rs` | The header bar's buttons |
| `menu.rs` | The primary menu, and one GTK action per command |
| `library.rs` | The machine list in the sidebar |
| `summary.rs` | A stopped machine's page: Details and Saved States |
| `status.rs` | The status bar and its lights |
| `display.rs` | The guest display widget: the picture, keyboard and pointer |
| `keys.rs` | Linux key codes to guest keys |
| `icons.rs` | The shared SVG icons as GTK paintables |
| `style.rs` | The little CSS the theme does not already provide |
| `settings.rs` | `Form`, which draws any list of fields, and the machine settings dialog |
| `new_machine.rs` | The New Machine wizard |
| `prefs.rs` | The preferences dialog |
| `create_disk.rs` | The blank disk image form |
| `browser.rs` | The disk browser window |
| `panels.rs` | Serial console, Check Networking, camera test, benchmark, help pages |

## Closer look: commands as GTK actions

GNOME apps have no menu bar. Everything the Mac app puts in its menu bar is
in the header bar's primary menu here, built by `menu::primary`.

GTK menus and buttons do not call functions directly; they activate named
*actions*. `menu::action_for` creates one `GSimpleAction` for each command
id the first time it is used, and the action's only job is to call
`app::command(id)`, which hands the id to `AppController::command` exactly
as a toolbar click does. Having one action per command, rather than one action
with a parameter, is what lets GTK grey out individual items: after every
refresh, `menu::refresh_enabled` sets each action's enabled state from
`AppController::command_enabled`.

Shortcuts come from the same place. When an action is created for a command
that has a chord in the shared `KeyMap`, `menu.rs` converts the chord to
GTK's accelerator syntax and registers it. Nothing in the shell says which
key does what.

The header bar's buttons (`toolbar.rs`) are driven by
`AppController::toolbar_layout`, as on the Mac. Where a graceful action
carries a forceful one in a menu (Shut Down with Power Off, Restart with
Reset), libadwaita already has the right widget, `AdwSplitButton`. Shut Down
pressed and held asks, then powers off (`commands::held`).

Widget ids are attached as GTK widget names (`set_widget_name`).

## Closer look: forms drawn from the controller's schema

The machine settings, the New Machine wizard, the preferences and the blank
disk image form look like ordinary libadwaita preference pages, but none of
them is laid out by hand. As the architecture page explains, a controller
describes each form as sections of fields, and `settings.rs` contains the one
routine that draws them, `Form`.

`Form::add_field` is a single `match` on `FieldKind`, and it reads almost
like a table of which libadwaita row suits which kind of field:

| Field kind | Row |
|---|---|
| `Choice`, `GroupedChoice`, `Memory` | `AdwComboRow` |
| `Toggle` | `AdwSwitchRow` |
| `Text` | `AdwEntryRow` |
| `Number` | `AdwSpinRow` |
| `Path` | `AdwActionRow` with a Choose button |
| `DiskTable`, `PortForwardTable` | one `AdwExpanderRow` per disk or forward |
| `BankGrid` | an `AdwExpanderRow` with one row per memory bank |
| `Toml` | a monospace text view |
| `Note` | an `AdwActionRow` with an info, warning or error icon |

A field that is disabled shows the controller's reason as its tooltip;
otherwise the tooltip is the field's help text. When the user changes a row,
the form reports the field's id and the new value, and the settings
controller's `action_for` turns that into a `SettingsAction`. Edits apply
immediately and are autosaved, so the dialogs have no OK or Apply button
(the complete-TOML editor is the one exception).

`SettingsDialog` wraps a `Form` in an `AdwPreferencesDialog` with one page
per section. `new_machine.rs` and `prefs.rs` reuse the same `Form`, which is
why they needed very little code of their own.

When a new field kind is added to the core, the `match` in `add_field` stops
compiling until this shell can draw it.

## Closer look: no pointer lock, so the pointer follows

An emulator normally *captures* the mouse: it hides the host's cursor, holds
it inside the window, and reads raw movement. GTK 4 gives applications no way
to do that. It has no call to lock or move the pointer, and although Wayland
has protocols for it, GTK does not expose them. A solution that worked only
under X11 would leave Wayland users with nothing.

So this shell never captures. It uses the core's **follow** mode instead
(`PointerMode::Follow`). In `display.rs`, the `GuestView` widget turns every
pointer movement over the picture into the guest pixel under it and sends
`DisplayAction::PointerAt`. The model then steers the guest's own mouse until
its cursor is on that pixel (`model/pointer_follow.rs` in the core). The
guest's pointer trails a fast movement slightly; that is how the mode works.
Clicks and the scroll wheel are sent the same way.

The keyboard needs no capture either. `keys.rs` maps the hardware key code
GDK reports to a guest key by physical position, and keys go to the guest
while the display widget has the keyboard focus.

Two things to know when working on this:

- The shell only *reports where the pointer is*. Working out how to move the
  guest's mouse is the core's job, shared with the Mac app's follow mode.
- The display controller acts on `PointerAt`, and on keys without capture,
  only while the app-wide pointer preference is set to follow
  (`controller/display.rs`). The shell itself does not change that
  preference; it is the Mouse choice in Preferences.

## Closer look: the picture and the icons

**The picture.** A frame from the sink holds only the rows that changed. GTK
draws from textures, and the GTK version this shell targets cannot update
part of a texture, so `Screen` in `display.rs` keeps the whole picture in
memory, copies each frame's changed rows into it, and gives GTK a fresh
texture. `GuestView` then draws that texture at the size the shared sizing
rule gives, sharp at whole multiples and smoothed otherwise. A machine with
two display heads gets two `Screen`s side by side.

**The icons.** The shared icons are SVG line drawings in
`iris-gui/assets/icons/`, compiled into the core. GTK can load SVG files, but
only through a separate loader package that is not installed on every
distribution, and a missing loader would mean an app with no icons. The shell
therefore renders the drawings itself with the `resvg` crate (`icons.rs`).

What it renders is used as a mask rather than a coloured image. `SvgArt`
implements GTK's symbolic-paintable interface, so GTK tells it which colour
the surrounding widget is being drawn in, and the icon is filled with that
colour. Icons therefore follow light and dark appearance, and dim with a
disabled button, without any code of ours reacting to the theme. A few
desktop-standard glyphs, such as the menu button, come from the system icon
theme instead.

## Packaging

The crate's `Cargo.toml` carries the metadata for a `.deb` and an `.rpm`
(`cargo-deb`, `cargo-generate-rpm`), and `iris-gtk.desktop` is its launcher
entry. `scripts/dist/lib.sh` has the function that builds the binary with the
release features (`build_gtk`). The Linux packages that releases publish
still contain the older egui app; see [gui-shell-egui.md](gui-shell-egui.md)
and `scripts/dist/package-linux.sh`.

## Driving the app without clicking

For testing, the shell can be scripted through environment variables read in
`app.rs` and `effects.rs`. `IRIS_GTK_SCRIPT` is a list of command ids (the
same widget ids the buttons carry) run one after another, with a few extra
steps such as `shot:PATH`, which saves a picture of the window.
`IRIS_GTK_ANSWERS` supplies answers to the prompts they raise. Because every
control goes through the same ids, a script exercises exactly the path a
click does.
