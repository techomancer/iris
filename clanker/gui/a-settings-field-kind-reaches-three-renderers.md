# A new settings FieldKind reaches three renderers, and `Value` has no new variant

**Kind:** rule. Written 2026-12-02 (`iris-gui/core/src/controller/settings.rs`).

## The rule

The machine settings, the New Machine wizard and Preferences are all one
field list drawn by one renderer per shell. A new `FieldKind` therefore
needs an arm in exactly three places, and nowhere else:

| Shell | Where |
|---|---|
| AppKit | `field_view` in `frontends/appkit/src/settings.rs`, and `value_of` for what the control reports |
| GTK | `Form::add_field` in `frontends/gtk4/src/settings.rs` |
| Win32 | `field` in `frontends/win32/src/forms.rs`, and `resolve` for what the control reports |

The egui app (`iris-gui/src/config_ui.rs`) draws its own form and does
**not** go through `FieldKind`, so it is not affected — and not updated.
Nothing in `src/` (the emulator, the TUI) uses `FieldKind` at all.

## What a new kind should report

`Value` has four variants and wants no more. A moment in time goes back as
`Value::Number` (Unix seconds; an f64 holds every second of the RTC's range
exactly), the way `Memory` reports megabytes rather than a slider position.
Teach `value_of`/`resolve` the conversion, not the `Value` enum a new case.

## Buttons

`FieldKind::Action` is a plain button whose text is the field's `label`; it
reports `Value::Bool(true)`. Before it existed, the GTK and Win32 shells each
special-cased the clock section by id to add a Reset button of their own, with
a comment that a button kind "would break the AppKit shell's match". Adding
one broke nothing: the match is exhaustive, so the compiler names every arm
that needs writing. Reach for a field, not a special case keyed on a
section id.

## Reporting a change destroys the control that reported it

Both the GTK and the AppKit settings windows redraw when the section list
differs from the one they last drew (`SettingsDialog::refresh`,
`SettingsWindow::refresh`), and a field's value is part of that list. So a
control that reports on every nudge is rebuilt under the pointer.

The existing controls live with it because they report late: the text and
number boxes commit on Return or when focus leaves
(`setSendsActionOnEndEditing`), and the memory slider sets the amount when
it is let go. A new kind has to do the same:

- GTK's date popover applies with a button and pops itself down first.
  Reporting each spin as it happened closed the popover on the first click,
  because the page it hangs from was rebuilt.
- The Mac's date picker is `NSDatePickerStyle::TextField`, not
  `TextFieldAndStepper`: a stepper sends its action on every click, with the
  mouse still down on a view that is about to be replaced.

## The label column

A checkbox and a button carry their own text, so the label column is left
empty for `Toggle` and `Action` (AppKit `field_view`, Win32 `field`). GTK's
rows title themselves, so only the button row needs the empty title.

## Related

- [[gui-disks-and-cards-are-devices-by-slot]] — the other place where the core
  decides and the shells only draw.
- `iris-time` holds the calendar arithmetic behind `FieldKind::DateTime`, and
  the core re-exports `format_datetime`/`parse_datetime` for the shells, which
  may not name `iris::` (`check-boundaries.sh`).
