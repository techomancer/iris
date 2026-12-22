# The GUI: one core, several native apps

IRIS has more than one graphical front end: a native macOS app, a native
Linux app, a native Windows app, and an older cross-platform app. They look
different, because each uses its platform's own toolkit, but
they behave the same, because almost everything that is not drawing lives in
one shared crate, `iris-gui-core` (`iris-gui/core/`).

This page explains how that crate is organised and where a native app plugs
into it. It is written for someone about to change the GUI for the first
time. Each app then has a page of its own:

| App | Toolkit | Source | Page |
|---|---|---|---|
| macOS (`iris-appkit`, shipped as `IRIS.app`) | AppKit | `iris-gui/frontends/appkit` | [gui-shell-appkit.md](gui-shell-appkit.md) |
| Linux (`iris-gtk`) | GTK 4 and libadwaita | `iris-gui/frontends/gtk4` | [gui-shell-gtk4.md](gui-shell-gtk4.md) |
| Cross-platform (`iris-gui`), the older app | egui | `iris-gui/src` | [gui-shell-egui.md](gui-shell-egui.md) |
| Windows (`iris-win32`) | Win32 with Direct2D | `iris-gui/frontends/win32` | [gui-shell-win32.md](gui-shell-win32.md) |
| Android tablets, foldables, Chromebooks | Kotlin with Jetpack Compose | `iris-gui/frontends/android` | [gui-shell-android.md](gui-shell-android.md) |

For what the apps do from a user's point of view, see
[iris-gui-README.md](../iris-gui-README.md).

## The idea in one paragraph

The GUI is split the way the model-view-controller pattern suggests. The
**model** knows about machines, disks, settings and the running emulator.
The **controllers** decide what every button, menu item and key does. A
**view**, which this project calls a *shell*, is a thin native app: it draws
what the controllers tell it, reports what the user did, and performs the few
things only a real window system can do, such as showing a file chooser. A
shell contains no rules. If two apps should behave the same, the behaviour
belongs in a controller, and then they cannot drift apart.

```
  +--------------------------------------------------------------+
  |  shell (one per platform)        AppKit / GTK 4 / egui / ... |
  |  windows, widgets, native dialogs, the screen picture        |
  +--------------------------------------------------------------+
        |  Action            ^  Effect            ^  read accessors
        |  (what the user    |  (what only the    |  (what to draw)
        v   asked for)       |   shell can do)    |
  +--------------------------------------------------------------+
  |  controllers        iris-gui/core/src/controller/            |
  |  one per task: the app, the session, the display, settings.. |
  +--------------------------------------------------------------+
        |  calls                                   ^  events, jobs
        v                                          |
  +--------------------------------------------------------------+
  |  model              iris-gui/core/src/model/                 |
  |  machine folders, preferences, the emulator's worker thread, |
  |  background jobs, the frame hand-off, the text catalogs      |
  +--------------------------------------------------------------+
        |
        v
     the emulator itself (the `iris` crate, `src/`)
```

Dependencies only point down. The model never imports a controller, and a
controller never imports a toolkit.

## What each layer owns

### The model (`iris-gui/core/src/model/`)

The model is the part of the GUI that would still make sense with no window
at all. The modules a newcomer meets first:

- `handle.rs`: `EmulatorHandle`, a worker thread that owns the running
  machine. The rest of the GUI sends it commands (`Cmd`: start, stop, save a
  state, load a disc) and receives events back (`Evt`: started, stopped, an
  error, a status sample). The machine is never touched from the UI thread.
- `machines.rs` and `settings.rs`: where machines and preferences are stored.
  Each machine is a folder with a TOML file; preferences are `GuiSettings`,
  saved as `gui.json`.
- `job.rs`: `Job`, the one way to run slow work in the background (see
  [Background work](#background-work-jobs-wakes-and-ticks)).
- `framebuffer.rs`: `FrameSink`, the hand-off of the guest's screen picture
  from the emulator to the shell.
- `i18n.rs`: the text catalogs and the `t!` macro that looks a string up.
- Helpers with no state of their own: `hardware.rs` and `ram.rs` (facts about
  machine types), `summary.rs` (what a stopped machine's page lists),
  `safe_stop.rs` (whether stopping now could damage a disk), `netplan.rs` and
  `netfix.rs` (network checks), `disk_browser.rs`, `disk_image.rs`,
  `chd_convert.rs`, `pointer_follow.rs`, `macos_sandbox.rs`.

### The controllers (`iris-gui/core/src/controller/`)

There is one controller per task. They all have the same small shape, the
`Controller` trait in `controller/mod.rs`:

- `apply(action)` handles one thing the user asked for and returns a list of
  `Effect`s. It never blocks.
- `tick()` is called by the shell whenever it has been woken. It collects
  what happened in the background since the last call (finished jobs, events
  from the emulator) and also returns `Effect`s.
- Plain read methods say what to draw: the library's rows, the toolbar's
  items, the status bar's lights, whether a command is enabled and, if not,
  why (`Enabled::No(reason)`, which becomes the disabled control's tooltip).

The main one is `AppController` (`controller/app.rs`). Every shell creates
exactly one. It owns the machine library, the selected machine's settings,
the autosave, and quitting, and it owns the smaller controllers so that they
can be coordinated: `SessionController` (`session.rs`, the running machine:
power, saved states, discs, the status lights), `DisplayController`
(`display.rs`, input capture, full screen, scaling), `SettingsController`
(`settings.rs`), and the controllers behind the smaller windows: the serial
console (`serial.rs`), Check Networking (`network.rs`), the camera test
(`camera.rs`), the disk browser (`disk_browser.rs`) and the blank disk image
form (`create_disk.rs`). A shell reaches all of these through `AppAction`,
whose variants wrap the smaller controllers' actions
(`AppAction::Session(..)`, `AppAction::Display(..)`, and so on).

Two things sit beside the app controller rather than inside it: the benchmark
(`BenchController` in `bench.rs`, which each shell owns while its window is
open) and the New Machine form (`NewMachineSpec` in `new_machine.rs`, which
the shell holds until the user presses Create).

### A shell

A shell owns the event loop, the windows and the widgets, and nothing else.
In practice every shell has the same few parts:

- an entry point that creates the `AppController` and the main window;
- a *wake*: its implementation of the `Notify` trait;
- one `dispatch` function: apply an action, carry out the effects, redraw;
- an *effect runner* that turns each `Effect` into a native dialog or call;
- a `refresh` that redraws the windows from the controller's read methods;
- a display view for the guest's screen, which also collects keyboard and
  mouse input.

The shell pages describe each of these for their platform.

## The life of one user action

Take "delete this machine" as the example.

1. **The click.** The user clicks Delete in the toolbar. The button carries a
   widget id, `toolbar.delete`. The shell does not know what Delete means; it
   passes the id to `AppController::command`.
2. **The action.** The controller maps the id to `AppAction::Delete` and
   applies it. It first checks that the machine may be changed now (a running
   machine cannot be deleted).
3. **The effect.** Deleting needs a confirmation, and a controller cannot
   open a dialog. So it returns `Effect::Confirm(ConfirmSpec)` with the
   title, the message, the label of the confirming button, and a `purpose`
   string that names the question.
4. **The shell carries it out.** The effect runner shows the platform's own
   alert: an `NSAlert` on macOS, an `AdwAlertDialog` on Linux.
5. **The answer.** When the user chooses, the shell sends
   `AppAction::Answer(Answer::Confirmed { purpose, yes })`. The purpose tells
   the controller which question was answered.
6. **The result.** The controller removes the machine from the library. The
   shell redraws from the read methods, and the row is gone.

Every effect that asks something has a matching answer: `PickFile` and
`PickFolder` are answered with `Answer::Picked`, `AskText` with
`Answer::Text`, `Choose` with `Answer::Chose`. The rest (`Toast`, `Alert`,
`OpenUrl`, `OpenPath`, `RevealPath`, `CopyToClipboard`, `OpenSettings`,
`Quit`) just happen. The full list is the `Effect` enum in
`controller/mod.rs`, and it is deliberately short.

Two rules keep the shells honest:

- **Matches are exhaustive.** A shell matches on `Effect` with no catch-all
  arm. Adding a new effect therefore stops every shell from compiling until
  each one handles it.
- **The controller has the last word.** A shell may run a text prompt's
  validation as the user types, for feedback, but the controller checks the
  answer again when it arrives.

## Background work: jobs, wakes and ticks

Nothing slow runs on the UI thread, and controllers never start threads
themselves. Slow work, such as writing a blank disk image, exporting files
from a disk or converting a CHD, is a `Job` (`model/job.rs`). A job runs on a
worker thread, reports a phase and a progress figure, can be cancelled, and
always ends as done, failed or cancelled, even if its body panics.

The question is how the UI learns that something changed without polling.
The answer is one small trait:

```rust
pub trait Notify: Send + Sync {
    fn wake(&self);
}
```

Each shell implements it with its platform's way of running something on the
main thread soon: a block on the main dispatch queue (macOS), an idle
callback on the GLib main loop (Linux), a repaint request (egui). The shell
hands this object to `AppController::launch`, and from then on a job, the
emulator's worker thread, or a new screen frame calls `wake()` when it has
something. The wake does no work itself. It only schedules a call to the
controller's `tick()`, which collects everything that is ready and returns
the effects.

```
  worker thread / job / new frame
        |  notify.wake()                 (any thread)
        v
  the shell's main loop  -->  tick()  -->  run effects  -->  refresh
```

A sleeping shell gets no wake for things that are due at a time rather than
after an event, such as the autosave 600 ms after the last edit. For those,
`AppController::wake_due_in` says how long until the controller next needs a
tick, and the shell sets one timer for it.

## The guest's screen, keyboard and mouse

### Frames

The emulator's graphics board draws on its own thread. When a machine starts,
the model installs a capture renderer on the board (`CaptureRenderer` in
`model/framebuffer.rs`), which publishes each finished picture into a
`FrameSink`. The shell gets the sinks from
`SessionController::frame_sinks` (there are two, for machines with a second
display head), and on each tick takes the newest frame, uploads it to
whatever its toolkit draws with, and hands the buffer back with `recycle` so
it can be reused.

Two details matter to anyone writing a display view:

- A `Frame` carries only the band of rows that changed since the previous
  frame (`dirty_y`, `dirty_h`). The shell patches that band into the picture
  it already has. A screen that is not changing costs nothing.
- Publishing a frame calls the same wake as everything else
  (`FrameSink::set_wake`), so the display needs no timer of its own.

How large the picture is drawn (actual size, scaled to fit, stretched, and
whether it is smoothed) is also a shared rule: `picture_size` and `sizing` in
`controller/display.rs`. The shell only applies the result.

### Input

Input goes the other way, through `DisplayAction`s:

- The shell translates a native key event into a *physical* key
  (`GuestKey`), never a character. The guest applies its own keyboard layout,
  so a translated key would be translated twice.
- In **capture** mode a click on the display sends `DisplayAction::Capture`;
  after that the shell sends `Key` events and relative `Pointer` motion, and
  hides and locks the host cursor. `DisplayController` forwards them to the
  guest's keyboard and mouse, and it alone decides what the special chords do
  (the release chord, Ctrl+Alt+Esc, F11).
- In **follow** mode nothing is captured. The shell reports which guest pixel
  the host pointer is over (`DisplayAction::PointerAt`), and the model steers
  the guest's pointer there (`model/pointer_follow.rs`). This is for
  platforms and remote-desktop tools that cannot lock a pointer.

The shell never talks to the emulated keyboard or mouse directly.

## What every shell shares

- **Text.** Every string the user sees is a message in the Fluent catalogs
  under `iris-gui/locales/<language>/`, looked up with `t!("message-id")`.
  The catalogs are compiled into `iris-gui-core`, so all shells show the same
  words. See `iris-gui/locales/README.md`.
- **Icons.** A controller says what a control *means* (`Icon` in
  `controller/icons.rs`: `PowerOn`, `SaveState`, `Disk`, and so on), and the
  shell picks the glyph. The shared artwork is the SVG set in
  `iris-gui/assets/icons/`; `Icon::svg` returns it. The macOS app uses the
  system's SF Symbols for controls instead and the shared art for the machine
  pictures.
- **Shortcuts.** `controller/keys.rs` is a table from named commands
  (`Command`) to key chords, with "primary" standing for Command on macOS and
  Ctrl elsewhere. Shells ask `KeyMap` what a key means, or build their native
  menu shortcuts from it. No shell decides what a key does.
- **Commands.** `controller/commands.rs` gives every toolbar and menu item a
  single meaning: its icon and tooltip (`tip`), whether it can run now
  (`AppController::command_enabled`), and what it does
  (`AppController::command`). It also decides which toolbar items are shown
  for a stopped or a running machine (`toolbar_layout`) and builds the
  per-disk menus (`disk_menu`). A few commands only change the shell's own
  presentation, such as showing the library or opening the settings window;
  those come back as a `ShellCommand` for the shell to perform.
- **Widget ids.** `controller/ids.rs` names every control
  (`toolbar.power-on`, `library.list`, `status.network`, and so on). Each shell
  attaches the id to its native widget, which is how a click finds its
  command and how tests and accessibility tools find the control.
- **Forms.** The machine settings, the New Machine wizard, the preferences
  and the blank disk image form are not laid out by the shells. A controller
  builds them as data: `Section`s of `Field`s, each with a `FieldKind` such
  as `Choice`, `Toggle`, `Text`, `Number`, `Path` or `DiskTable`
  (`controller/settings.rs`). A shell implements each kind of field once.
  When a control changes, the shell reports its id and new value, and
  `settings::action_for` turns that into the right action. Supporting a new
  machine type therefore needs no shell code at all.

## The layer rules

The rules are short, and a script checks them:

1. `iris-gui/core` names no UI toolkit.
2. Controllers start no threads; slow work is a `Job`.
3. A shell under `iris-gui/frontends/` reaches the emulator and the model
   only through `iris_gui_core::controller`. If a shell needs a type from the
   model, the controller module re-exports it.
4. Shells start no threads either.

Run the check from the repository root before sending a change:

```sh
iris-gui/scripts/check-boundaries.sh        # add -v to list the files
```

It prints `boundaries: 0` and exits successfully when the rules hold. The
older egui app in `iris-gui/src` is exempt, because it predates the
controllers (see its page).

The reason for rule 3 is practical, not tidy-mindedness: a shell that reads
the emulator directly has behaviour the other shells do not, and that is
exactly what the shared core exists to prevent.

## Adding a feature

Suppose you want a new command, "Eject all discs".

1. **Decide where it belongs.** It acts on the running machine, so it is a
   `SessionAction`. Add the variant in `controller/session.rs` and handle it
   there. If it needs a confirmation, return an `Effect::Confirm` and handle
   the matching `Answer`.
2. **Give it an identity.** Add a widget id in `controller/ids.rs` and wire
   it up in `controller/commands.rs`: its tooltip, when it is enabled, and
   which action it runs. If it should have a shortcut, add a `Command` and a
   chord in `controller/keys.rs`. If it needs an icon, add an `Icon` variant
   and its SVG in `iris-gui/assets/icons/`.
3. **Add the words** to `iris-gui/locales/en/`.
4. **Test it in the core.** Controllers need no window, so their tests are
   ordinary unit tests (`cargo test -p iris-gui-core`).
5. **Place it in each shell.** Usually this is one line per shell: an entry
   in the menu or the toolbar's list with the new id. The compiler points out
   the places that must change if you added an `Effect` or an `Icon`.
6. **Run the boundary check.**

If you find yourself writing an `if` about machine state in a shell, stop:
that decision belongs in step 1 or 2.

## Adding a shell

A new shell is a new crate under `iris-gui/frontends/`, added to the
workspace in the root `Cargo.toml`. The existing shells are the best
reference, and their source files are named alike on purpose. In order:

1. **The wake.** Implement `Notify` so that `wake()` queues one call to your
   tick function on the main thread. Coalesce repeated wakes, and always
   queue rather than calling directly, because a wake can arrive while the
   controller is in use.
2. **Start-up.** Call `AppController::launch(wake)` once, pass the same wake
   to both frame sinks, build the main window, then refresh and tick.
3. **The loop.** Write `dispatch(action)`: borrow the controller, `apply`,
   release the borrow, run the effects, refresh. Write `tick()` the same way.
4. **The effect runner.** Match every `Effect` and return the `Answer`s.
5. **The main window.** The library from `AppController::library`, the
   toolbar from `toolbar_layout`, the stopped machine's page from `overview`,
   the status bar from `SessionController::status_bar`. Attach the widget ids.
6. **The display view.** Take frames from the sinks, draw them with
   `picture_size`, and send `DisplayAction`s for keys and the pointer. You
   will need a table from your platform's physical key codes to `GuestKey`.
7. **The forms.** One drawing routine per `FieldKind` gives you the machine
   settings, the New Machine wizard and the preferences together.
8. **The smaller windows**, each shown while its controller says it is open.
9. **Quitting.** Route every way of quitting to `AppAction::RequestQuit` and
   exit only when `Effect::Quit` arrives; the controller may need to save
   disks first. Call `AppController::shutdown` and `release_instance` on the
   way out.

Keep the boundary check at zero from the first commit; it is much easier than
cleaning up afterwards.
