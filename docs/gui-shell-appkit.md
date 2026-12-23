# The macOS app (AppKit shell)

`IRIS.app` is the native macOS front end. It is a shell in the sense of
[gui-architecture.md](gui-architecture.md): a thin AppKit view over the
controllers in `iris-gui-core`. Read that page first; this one only covers
what is particular to the Mac.

- Crate: `iris-gui-appkit`, in `iris-gui/frontends/appkit`. Binary:
  `iris-appkit`.
- Toolkit: AppKit, called from Rust through the `objc2` crates. The guest's
  screen is drawn with Metal.
- Needs macOS 11 or later.
- Run from a checkout: `cargo run -p iris-gui-appkit --release`.

On other systems the crate still builds, into a program that only prints that
it runs on macOS. That keeps `cargo build --workspace` working everywhere.

## How the app starts and runs

`src/main.rs` only declares the modules and calls `app::run()`. Everything
else begins in `src/app.rs`:

1. `run()` creates the `NSApplication`, installs the app delegate, builds the
   menu bar, and enters AppKit's run loop. AppKit owns the event loop from
   here on; the shell only reacts.
2. When AppKit reports that launching has finished, `start()` creates the
   wake, calls `AppController::launch`, gives the wake to both frame sinks,
   builds the main window, and runs a first `refresh()` and `tick()`. If the
   library is empty it opens the New Machine window.
3. Only one copy of IRIS runs. If another one is already running, the new
   process brings it to the front and exits.

The controller and all the windows live in one `Shell` struct in a
thread-local cell. Three functions in `app.rs` are the whole loop:

- `dispatch(action)` applies an `AppAction`, runs the effects, and
  refreshes.
- `tick()` is the same for background events, and also takes new screen
  frames.
- `refresh()` redraws every open window from the controller.

One detail explains several lines of that file. AppKit's alerts and file
panels are *modal*: they run their own event loop and do not return until the
user answers. If the controller were still borrowed while a panel was up, a
tick arriving underneath could not use it. So effects always run with the
controller released, and anything that finds the shell busy re-queues itself
with `later()` instead of being dropped.

### Waking

`src/wake.rs` is the shell's `Notify`. `MacWake::wake` queues `app::tick` on
the main dispatch queue, and a flag makes sure that many wakes in a row queue
only one tick. For things that are due at a time rather than after an event
(the autosave, releasing a captured mouse a moment after the window loses
focus), `refresh()` asks `AppController::wake_due_in` and schedules a single
delayed tick.

While a machine is running, or disks are being synchronized or converted, the
shell also tells macOS that it is busy (`keep_awake` in `app.rs`). Without
that, App Nap slows the emulator down as soon as the window is in the
background.

### Carrying out effects

`src/effects.rs` matches every `Effect`:

| Effect | AppKit |
|---|---|
| `PickFile`, `PickFolder` | `NSOpenPanel`, or `NSSavePanel` for a save |
| `Confirm`, `Choose`, `Alert` | `NSAlert` |
| `AskText` | an `NSAlert` with a text field; it stays open until the controller's rule accepts the text |
| `OpenUrl`, `OpenPath`, `RevealPath` | `NSWorkspace` (the last one selects the file in Finder) |
| `CopyToClipboard` | `NSPasteboard` |
| `Toast` | a line in the status bar that clears after a few seconds |
| `OpenSettings`, `Quit` | handed back to `app.rs` |

Because the panels are modal, the answers are known when `effects::run`
returns, and `app.rs` dispatches them straight away.

## Map of the source

All paths are under `iris-gui/frontends/appkit/src/`.

| File | What it is |
|---|---|
| `main.rs` | Module list and entry point |
| `app.rs` | The app delegate, the `Shell`, `dispatch` / `tick` / `refresh`, quitting |
| `wake.rs` | `MacWake`, the shell's `Notify` |
| `effects.rs` | The effect runner |
| `ui.rs` | Small helpers, and `Target`: the one object every control reports to |
| `window.rs` | The main window: sidebar, machine pane, status bar, full screen, the detached display window |
| `toolbar.rs` | The toolbar and the machine "capsule" (picture, name, model) |
| `menu.rs` | The menu bar, the Devices menu, pop-up menus |
| `library.rs` | The machine list in the sidebar |
| `summary.rs` | A stopped machine's page: Details and Saved States |
| `display.rs` | The guest display view: Metal drawing, keyboard and mouse |
| `keys.rs` | macOS key codes to guest keys |
| `glyphs.rs` | Icon meanings to SF Symbols; the machine pictures |
| `chrome.rs` | Hover zones that bring back a hidden sidebar or status bar |
| `settings.rs` | The machine settings window, drawn from the controller's fields |
| `new_machine.rs` | The New Machine wizard |
| `browser.rs` | The disk browser window |
| `panels.rs` | Preferences, Check Networking, serial console, camera test, benchmark, blank disk image, help pages |

Next to `src/` are `build.rs` (bakes the version into the binary) and
`scripts/bundle.sh` (makes the app bundle).

## Closer look: the menu bar and toolbar

On the Mac, the same command usually appears in three places: the menu bar,
the toolbar, and a keyboard shortcut. The shell makes all three out of one
thing, the command's widget id.

**One target.** `ui.rs` defines a small Objective-C class, `Target`. Every
menu item, toolbar item and button of ours has it as its target and carries a
widget id as its identifier. When the user picks one, `Target::act` reads the
id from the sender and calls `app::command(id)`, which asks
`AppController::command` to run it. The shell never has a per-item handler.

**Enabling.** AppKit asks a target whether each menu or toolbar item is
currently valid. `Target` answers both questions (`validateMenuItem:`,
`validateToolbarItem:`) the same way: by asking
`AppController::command_enabled(id)`. That is why a greyed-out item always
agrees between the menu and the toolbar.

**The menu bar.** `menu::build` lays out the menus (the app menu, File, Edit,
View, Machine, Devices, Tools, Window, Help). The order of the items is
written there, because it follows Mac conventions, but an item is nothing
more than a title from the text catalog and a command id. Its shortcut is not
written in `menu.rs`: the function `ours` looks the command up in the shared
`KeyMap` and sets the key equivalent from the chord it finds. Standard items
such as Copy, Paste and Minimize are the exception; they go to AppKit's
responder chain as in any Mac app.

**The Devices menu** is different because its contents depend on the machine.
It is rebuilt each time it opens from `AppController::disk_menu`, which
returns one group per disk and CD-ROM with the things that can be done to it
now. Clicking a disk's light in the status bar pops up the same group.

**The toolbar.** `toolbar.rs` knows how to make an item for every toolbar id,
but not which ones to show. `AppController::toolbar_layout` returns the ids
for the current state, so a stopped machine gets Duplicate, Delete, Browse
Files, Settings and Start, and a running one gets Save State, Screenshot, the
disc menu, the serial console, Shut Down and Restart. Each item's icon and
tooltip come from `commands::tip`; `glyphs.rs` turns the icon's meaning into
an SF Symbol. Shut Down and Restart carry their forceful versions (Power Off,
Reset) in a small menu, which the controller supplies through
`commands::toolbar_menu`; Shut Down pressed and held asks for Power Off in place
of showing it (`commands::held`). The Display Size button is all menu: it has no action
of its own, so a click anywhere on it opens the list of sizes.

Commands that only rearrange the window, such as showing the library or
opening Settings, come back from the controller as a `ShellCommand`, and
`shell_command` in `app.rs` performs them.

## Closer look: the display view and input capture

`display.rs` defines `DisplayView`, a view backed by a Metal layer.

**Drawing.** On each tick, `app::tick` calls `DisplayView::take` with the
frame sink. The view takes the newest frame, copies only its changed band of
rows into a Metal texture, hands the buffer back to the sink, and draws the
texture as one rectangle. A machine with two display heads has two textures
drawn side by side. How big the rectangle is, and whether it is drawn sharp
or smoothed, comes from the shared sizing rule in the display controller. At
Actual Size the view sits in a scroll view, so a guest screen larger than the
window can be scrolled.

**Sizing the window.** The window follows the picture: `MainWindow::fit_window`
asks the view how large the picture is and the shared
`controller::display::window_around` how large the window should then be, so
there is no black around it. It runs when a size is picked, when the guest's
resolution changes and when the window leaves full screen. While the user drags
an edge, `windowWillResize:toSize:` asks `MainWindow::drag_size`, which keeps
the window in the picture's shape when it is scaled to fit and stops it at the
picture's size at Actual Size.

**Capturing.** A click on the display sends `DisplayAction::Capture`. The
shell then follows the controller's state rather than its own:
`set_captured` hides the cursor and detaches it from the mouse, so that
motion arrives as movement rather than position, and makes the view the
keyboard's first responder. The controller releases the capture when the user
presses the release chord (left Option+Command), when the guest halts, or a
moment after the window loses focus.

**Keys.** `keys.rs` maps macOS virtual key codes to guest keys by physical
position. A few Mac habits need care, and they are handled in `display.rs`:

- Modifier keys do not produce key-down events on a Mac; the view watches
  `flagsChanged:` and works out which modifier went down or up.
- Caps Lock is reported as a single press, so it is sent to the guest as a
  quick press and release.
- While captured, Command chords must reach the guest instead of triggering
  menu items. The view claims them in `performKeyEquivalent:`.
- While not captured, a key press is offered to the shared `KeyMap` as a
  possible shortcut.

**Follow mode.** With Preferences set to follow the Mac pointer, nothing is
captured. The view works out which guest pixel the pointer is over and sends
`DisplayAction::PointerAt`. This exists for remote-desktop tools, which move
the Mac's pointer without reporting motion. In this mode Command shortcuts
stay with the Mac.

## Closer look: the sandbox and the Mac App Store build

The Mac App Store build runs inside the App Sandbox, where an app may only
touch files the user has explicitly handed to it. Very little of the handling
is in the shell. It is switched on by one Cargo feature, `appstore`, which
the shell forwards to `iris-gui-core`:

- **Where data lives.** `GuiSettings::data_dir` (`model/settings.rs`) asks
  macOS for the app's container, so machines and preferences are stored
  inside the sandbox.
- **Remembering access.** Access the user grants through a file panel lasts
  only until the app quits. `model/macos_sandbox.rs` therefore saves a
  *security-scoped bookmark* for each file a machine uses and restores them
  all at launch, before any machine can start.
- **Whole folders.** Folding a CHD disk's pending changes back into it needs
  write access to the folder, not just the file. The controller asks for the
  folder when it is needed, and the Devices menu gains a "grant folder" item.
  That one `if cfg!(feature = "appstore")` in `menu.rs` is the only App Store
  code in the shell.
- **No JIT.** The sandbox does not allow the kind of executable memory the
  emulator's JIT compilers use, so `AppController::launch` turns them off in
  this build.

The lesson for a contributor: sandbox rules are behaviour, so they live in
the model and the controllers, where the other shells cannot get them wrong.

## Packaging

`iris-gui/frontends/appkit/scripts/bundle.sh` builds `iris-appkit` and wraps
it into `IRIS.app`, optionally signing, notarizing and making a disk image.
Run it with `--help` for the options; `--appstore` makes the sandboxed bundle
and signs it with `installer/iris-gui.entitlements`. The release packager,
`scripts/dist/package-macos.sh`, calls the same script with a universal
binary, and `.github/workflows/appstore.yml` builds the App Store upload.

## Driving the app without clicking

For testing, the shell can be scripted through environment variables read in
`app.rs` and `effects.rs`. `IRIS_APPKIT_SCRIPT` is a list of command ids
(the same widget ids the buttons carry) run one after another, and
`IRIS_APPKIT_ANSWERS` supplies answers to the prompts they raise.
`IRIS_APPKIT_TRACE` logs ticks and effects. Because every control goes
through the same ids, a script exercises exactly the path a click does.
