# The Windows app (Win32 shell)

`iris-win32` is the native Windows front end. It is a shell in the sense of
[gui-architecture.md](gui-architecture.md): a thin view over the controllers
in `iris-gui-core`. Read that page first; this one only covers what is
particular to Windows.

- Crate: `iris-gui-win32`, in `iris-gui/frontends/win32`. Binary:
  `iris-win32`.
- Toolkit: plain Win32 through the `windows` crate. Windows, menus, dialogs
  and text fields are the system's own; everything else in a window is drawn
  with Direct2D and DirectWrite.
- Run from a checkout: `cargo run -p iris-gui-win32 --release`.

On other systems the crate still builds, into a program that only prints that
it runs on Windows. That keeps `cargo build --workspace` working everywhere.

## What it looks like

The layout is the one every shell has, in Windows' own terms:

- A real **menu bar** (File, View, Machine, Devices, Tools, Help). Settings
  and Exit are under File and About is under Help, where Windows programs
  keep them.
- A **command bar** under it, whose buttons change with what the machine is
  doing: a stopped machine offers Duplicate, Delete, Browse Files, Settings
  and Power On; a running one offers Save State, Screenshot, the disc menu,
  the serial console, Shut Down and Restart. Shut Down and Restart each have
  a small arrow beside them for the forced version (Power Off, Reset); Shut
  Down pressed and held asks for Power Off too.
- The **library** on the left, the **machine** on the right: its page while
  it is stopped, the guest's screen while it runs.
- A **status bar** with a light for each device. A disk's or CD-ROM's light
  opens that device's menu; the others run the command they stand for.

Colours follow the system: light or dark, and the accent colour chosen in
Windows Settings. Switching either while the app runs restyles every window.

Several choices came over from the Mac app, where testers asked for them:
the command bar that changes with the run state, the forced actions tucked
beside the graceful ones, the machine's name and model in the bar, a large
Start button on the machine page, titled Browse buttons, help shown as
tooltips rather than grey text, a memory slider that commits when released,
settings in a window of their own that apply at once, View > Size Window to
Display, and the New Machine wizard opening by itself on an empty library.

## How the app starts and runs

`src/main.rs` only declares the modules and calls `app::run()`. Everything
else begins in `src/app.rs`:

1. `run()` initialises COM (the file dialogs need it) and the common
   controls, then registers the four window classes the shell has.
2. It creates the wake, calls `AppController::launch`, and gives the wake to
   both frame sinks.
3. It builds the main window, stores the shell (the controller and every
   window) in a thread-local cell, and runs a first `refresh()` and `tick()`.
4. It enters an ordinary `GetMessage` loop. The loop looks at each key
   message first (`pretranslate`): a shortcut becomes its command, Esc closes
   the panel in front.

### Waking

`src/wake.rs` implements the controllers' `Notify`. A wake from any thread
posts one `WM_APP_WAKE` message to the main window, and the window procedure
calls `app::tick()`. Wakes are coalesced, and always posted rather than run
on the spot: a wake can arrive while the shell is in the middle of something.

A quiet shell is never woken, so `refresh()` also sets one timer for the next
thing that needs time to pass: the autosave pause, the end of a toast, the
camera test's next frame.

### Carrying out effects

`src/effects.rs` turns each `Effect` into what Windows has for it:

| Effect | Windows |
|---|---|
| Alert, Confirm, Choose | a task dialog, with the controller's own button labels |
| AskText | a small window with a text field; the controller's rule runs as you type |
| PickFile, PickFolder | the common Open, Save and folder dialogs |
| OpenUrl, OpenPath | the shell's "open" verb |
| RevealPath | File Explorer, with the item selected |
| CopyToClipboard | the clipboard |

These dialogs are modal and return an answer, so `run()` hands the answers
back together and `app::run_effects` routes each to whoever asked. They pump
messages while they are open, which is why the shell never holds the
controller borrowed around them: a tick that arrives meanwhile still runs.

## Map of the source

| File | What it is for |
|---|---|
| `main.rs` | Module list; the stub for other systems. |
| `app.rs` | The shell's state, the message loop, `dispatch`, `command`, `tick`, `refresh`, effect and answer routing, the test script. |
| `wake.rs` | `Notify` as a posted window message. |
| `window.rs` | The main window: its parts, their layout, full screen, the detached display, Size Window to Display. |
| `views.rs` | The command bar, library, machine page and status bar, each built from the controller. |
| `display.rs` | The guest's screen: frames, sizing, capture, keyboard and mouse. |
| `keys.rs` | Scan codes to guest keys; virtual keys to shortcut keys. |
| `menu.rs` | The menu bar, pop-up menus, and the dark appearance for both. |
| `effects.rs` | Dialogs, pickers, clipboard, opening things. |
| `forms.rs` | One renderer for every settings field kind, and the windows that use it: Machine Settings, Settings, New Machine, the blank-image form. |
| `panels.rs` | Serial console, Check Networking, camera test, benchmark, help pages. |
| `browser.rs` | The disk browser. |
| `ui.rs` | The shell's widgets: layout, drawing and input for a tree of nodes. |
| `gfx.rs` | Direct2D and DirectWrite: colours, fonts, the icon art, a canvas. |
| `win.rs` | Top-level panels, the dark title bar, modal loops. |
| `icons.rs` | PNG files and the application icon. |
| `shot.rs` | A window's picture as a PNG, for the test script. |

`app.manifest` and `app.rc` beside `Cargo.toml` give the program its icon,
the modern common controls and per-monitor DPI awareness.

## Closer look: views are rebuilt, not updated

AppKit and GTK give a shell a library of widgets to create and then keep in
step with the controller. Win32's own controls are plainer and do not follow
dark mode well, so this shell draws most of its content itself, and that
changes how a view is written.

A view here is a function from the controller to a tree of `Node`s
(`ui.rs`): rows, columns, labels, buttons, toggles, choices, sliders, text
fields. `views::toolbar(app)` returns the command bar; `forms::form(fields)`
returns a settings page. A `Surface` is a child window that shows one tree:
it lays the tree out, paints it, and turns the mouse and keyboard into
reports.

On every refresh each view is built again from scratch and handed to its
surface. The surface compares it with the tree it already shows and does
nothing when they are equal, so a refresh that changes nothing costs no
drawing. Nothing in a view is ever updated in place, which removes a whole
class of mistakes: a view cannot be stale, because it holds nothing.

What must outlive a rebuild is kept by the surface, by the node's id: the
text being typed in a field, the scroll position, which widget has the
keyboard. Those ids are the controllers' widget ids, so a report from a
widget is already in the controller's terms. A toolbar button reports the
command id it was built with and `app::command` runs it. A settings control
reports its control id and `forms::resolve` turns its value into the form
that field takes before the controller's own `action_for` decides what it
means.

Text entry is the one place a real control is used. Each text field in a
tree is a Windows edit control laid over the drawn field, so the caret,
selection, clipboard and input methods are the system's. It reports when the
text is committed (Enter, Tab or a click elsewhere), not on every key, so a
half-typed path is never sent to the controller.

## Closer look: a real menu bar, in the dark too

`menu::bar()` builds an ordinary Windows menu bar from the same command ids
the other shells use, with each shortcut taken from the controller's key map
and written beside its item. Because it is the system's menu, Alt, the arrow
keys, access by first letter and screen readers all work with no code here.

Nothing about an item's state is kept. When a menu is about to open
(`WM_INITMENUPOPUP`), `menu::opening` asks the controller whether each item
can run now and which display size is in use, and greys and ticks them to
match. The Devices menu is emptied and filled again at that moment from
`AppController::disk_menu`, so it always shows the discs that are in the
drives now.

Dark mode takes two steps, because Windows only does half of it for a Win32
program. Pop-up menus go dark once the process asks for it
(`allow_dark_menus`). The bar itself stays light unless the window draws it,
which `menu::bar_message` does by answering the messages Windows sends for
the bar's background and for each of its items. In light mode none of that
runs and the system draws everything.

## Closer look: the guest's screen and input

`display.rs` is one child window that keeps a picture for each head.

**Frames.** The frame sink publishes only the band of scanlines that
changed. The shell converts that band from the guest's RGBA to the BGRA
Direct2D wants, into a buffer it keeps, and copies just the band into the
bitmap on the graphics card. A machine with two heads shows them side by
side.

**Size.** The display works in physical pixels whatever the monitor's
scale. Actual Size is therefore one guest pixel to one screen pixel, and a
whole-number scale is exact on the glass; the picture is drawn sharp at
whole multiples and smoothed in between unless the preferences say
otherwise. The size itself comes from the controller's one sizing rule
(`display::picture_size`), as in every shell.

**Pointer.** Both of the controller's pointer modes work:

- *Capture.* A click on the display takes the pointer. The shell then
  confines the cursor to the window, hides it, and reads raw mouse motion,
  so the guest receives movement rather than positions and the pointer
  cannot run into the edge of the screen. Ctrl+Alt gives it back; so does
  switching to another window.
- *Follow.* The cursor stays free and the guest's pointer is steered to
  wherever it is over the picture.

**Keys** are sent by position, from the key message's scan code, so the
guest sees the key that was pressed whatever keyboard layout Windows has.
While the guest has the keyboard no shortcut is taken from it, and Alt does
not open the menu bar. F11 toggles full screen; Ctrl+Alt+F11 sends F11 to
the guest. Those rules live in the display controller, not here.

**Actual Size** shows one guest pixel to one screen pixel. A guest screen
larger than the window gets scroll bars, and the wheel scrolls it; the wheel
reaches the guest only when there is nothing to scroll, as on the Mac.

**Full screen** removes the window's frame and menu and covers the monitor
with the guest's screen. As on the Mac, what the window had stays within
reach: the status bar shows for a moment on entering and comes back when the
pointer nears the bottom edge, and the library slides in over the picture
when the pointer reaches the left edge, going again shortly after the
pointer leaves it. Neither comes up while the guest has the pointer.
**Detach** moves the display into a window of its own; closing that window
puts it back.

## Staying awake, staying single

While a machine runs, disks synchronize, a disk converts or the disk browser
writes, the app asks Windows not to put the system to sleep and not to slow
the process down as an idle program (efficiency mode). Both are given back
when the work stops. The display may still turn off.

Only one IRIS front end runs at a time. A second `iris-win32`, or this one
started while another IRIS app is open, brings the running one's window
forward and exits, so two never fight over the same library and ports.

The main window, the settings, the disk browser, the serial console, the
benchmark and the detached display open where they were last closed,
maximized if they were. Their places are kept in the registry, under
`HKEY_CURRENT_USER\Software\IRIS\win32\Windows`; delete that key to
start afresh.

## The disk browser

The file list is the system's list view, so column sizing, the keyboard, and
Ctrl and Shift selection behave as in File Explorer. Each row has a file or
folder icon from the shared set. Files dragged from Explorer onto a folder's
row are imported into that folder, and anywhere else into the open one. A
text file opens in an editor that takes the list's place until it is
closed.

## Packaging

`scripts/dist/package-windows.sh` builds `iris-win32` with the release
feature set and makes the installer (Inno Setup, `installer/iris-gui.iss`)
and the portable zip, for x64 and arm64. The file names and the installer's
identity are the ones the older app had, so installing a new version over an
old one upgrades it in place and removes `iris-gui.exe`.

## Driving the app without clicking

For testing, and for looking at the app from a script:

- `IRIS_WIN32_SCRIPT="step;step;..."` runs one step every
  `IRIS_WIN32_SCRIPT_DELAY` seconds (default 2). A step is a command id
  (`toolbar.power-on`, `menu.new-machine`), or one of `select:NAME`,
  `page:SECTION`, `tab:details`, `set:CONTROL=VALUE`, `shot:PATH` (the main
  window as a PNG), `shotw:PATH` (the window in front), `shotarea:PATH` (the
  screen over the main window, which catches an open pop-up menu),
  `endmenu`, `type:TEXT` and `answer:ok|cancel|N` (the question on screen),
  `key:SCANCODES` (keys on the display), `wheel:N`, `hover:X,Y` (where the
  full-screen chrome thinks the pointer is), `size:W,H`, `move:X,Y`,
  `view:ID`, `drop:PATHS`, `pick:ROWS`, `open:ROW`, `dump:library`,
  `dump:browser`, `dump:display`, `dump:window`, `dump:chrome`, `quit`.
- `IRIS_WIN32_THEME=light` or `dark` shows that appearance whatever Windows
  is set to.
- `IRIS_WIN32_ANSWERS="yes;text:name;choose:1;pick:C:\path"` answers the
  next prompts in order without showing them.
- `IRIS_GUI_DATA_DIR=C:\some\folder` uses that folder for the library and
  preferences instead of your own, so a test cannot touch real machines.

## Not there yet

- Accessibility: the drawn widgets are not yet exposed to screen readers
  (the menu bar, dialogs and text fields are, being the system's own).
- Machines cannot be dragged between library folders.
