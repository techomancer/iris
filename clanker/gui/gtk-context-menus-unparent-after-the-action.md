# A GTK pop-up menu leaves its parent after the item has run, not on `closed`

Status: rule (2026-12-23; the order was read in GTK's `gtkmodelbutton.c` and
`gtklistbox.c`, the fixed menus have not been clicked on Linux yet).

**Symptom.** Issue #988: Delete in the Linux app's machine menu only showed
"Loaded <machine>". Every item of that menu did the same.

**Cause.** `gtk_model_button_clicked` closes the popover first and activates
the item's action after. `popover.connect_closed(|p| p.unparent())` therefore
took the menu out of the window before the action was looked up, and nothing
ran. The popover was also a child of the `GtkListBox`, whose own click gesture
took the click as one on the row behind the menu and selected it.

**Rule.** Use `menu::drop_when_closed` (unparents from an idle callback), and
never parent a popover to a `GtkListBox`: its `remove` of a non-row in a
rebuild loop is a second trap.
