# Drive the Win32 shell on a scratch library, and let it screenshot itself

Status: howto (2026-11-28), `iris-gui/frontends/win32`.

`iris-win32` has the same test hooks as the other shells
(`drive-the-gtk-shell-and-screenshot-it.md`), under its own names.

- **Use a scratch library.** `dirs::config_dir()` on Windows asks the shell
  for the Roaming AppData folder, so there is no `HOME` to redirect as on
  Linux and macOS. `IRIS_GUI_DATA_DIR=<folder>` (read by
  `GuiSettings::data_dir`, every platform) names another root for `gui.json`
  and `machines/`. Without it a test run edits the user's own library in
  `%APPDATA%\iris`.
- `IRIS_WIN32_SCRIPT="step;step;..."`, one step every
  `IRIS_WIN32_SCRIPT_DELAY` seconds (default 2). Steps: a command id,
  `select:NAME`, `page:SECTION`, `tab:details|states`, `set:ID=VALUE`
  (`i:N`, `b:0/1`, `t:TEXT`, `n:NUM`, `c:` for a click), `shot:PATH`,
  `shotw:PATH` (the foreground window: a panel), `dump:library`,
  `dump:browser`, `open:ROW`, `quit`.
- The wizard's buttons are `wizard.next`, `wizard.back`, `wizard.cancel`:
  `set:wizard.next=c:x` four times makes a default Indy.
- `IRIS_WIN32_ANSWERS="yes;text:foo;choose:1;pick:C:\path"` answers prompts
  without showing them. Task dialogs and the file dialogs are modal and run
  their own message loop, so a scripted step cannot click one.
- `shot:` is `PrintWindow` with `PW_RENDERFULLCONTENT` (flag 2). Without
  that flag the Direct2D surfaces come out black. It does not catch pop-up
  menus.

Gotchas:

- A debug build parks the guest CPU (`debug-builds-never-start-the-cpu.md`);
  use `--profile developer` or `--release` to see the display.
- A script step that finds the shell busy is queued, not dropped, but a
  step issued while a modal dialog is up runs inside that dialog's loop.
- The single-instance pidfile is Unix only, so two `iris-win32` processes
  can run at once on Windows and will fight over the monitor port.
