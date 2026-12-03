# An AdwDialog sizes itself from its content, unless an AdwPreferencesPage is in the way

**Kind:** rule. Confirmed 2026-12-02 against libadwaita 1.x
(`iris-gui/frontends/gtk4/src/new_machine.rs`).

## The rule

`AdwDialog:content-width` and `:content-height` default to **-1**, which means
"as big as the content asks for". The New Machine wizard set 620 by 560
instead, so it was that size whatever step it showed. Setting the height back
to -1 is what makes it fit.

Two things have to be true for -1 to give a useful number:

- **The scroller must propagate the natural size.** A `GtkScrolledWindow`'s
  own natural height is tiny, so the dialog would collapse.
  `propagate-natural-height` makes it ask for its child's height instead;
  `max-content-height` caps it so one tall step cannot fill the screen.
- **`AdwPreferencesPage` holds a scroller of its own.** Its natural height
  says nothing about the rows in it, so a dialog sized from it comes out
  wrong however the outer scroller is set. Put the `AdwPreferencesGroup` in
  an `AdwClamp` instead when the dialog is to size itself; the page type is
  for a window that scrolls its own content.

## The free part

`GtkStack` is homogeneous in both directions by default, so a stack holding
every step at once asks for the tallest one. The wizard already built all its
steps into the stack, so "the common smallest size that fits every step" came
out of `-1` with no measuring at all — unlike the Mac shell, which has to
measure each step by hand (see
[[split-view-controller-and-window-size-gotchas]], "A dialog sized to its
tallest step").

## Related

- [[gtk4-has-no-pointer-lock-capture-goes-below-it]] — the other place where
  GTK's defaults, not our code, decided the behaviour.
