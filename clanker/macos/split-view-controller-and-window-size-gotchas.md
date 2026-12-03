# NSSplitViewController: constraints reach the window, and autosave restores collapse

Status: rule (2026-11-25), the Mac app's main window (`iris-gui/frontends/appkit/src/window.rs`).

- **Constraints inside the split now size the window.** With a plain
  NSSplitView the pane's content constraints stayed inside it. Under an
  NSSplitViewController they reach the window: a required or high-priority
  constraint in the page (the machine page's "fit without scrolling",
  `page.height <= clip.height`) above the window's own size priority
  (`NSLayoutPriorityWindowSizeStayPut`, 500) made the window grow taller at
  launch. Keep such page constraints below 500 (the page uses 490 to fit).
- **...and they move the divider.** A sidebar holds its width at 260. The
  preview's "as wide as the page" at 480 outranked it, so AppKit widened the
  sidebar to its maximum to make the page narrower, and a dragged divider
  snapped back. Anything in the pane that prefers a size stays below 260
  (the preview's growth is 200).
- **Stack views hug at 750 horizontally.** A vertical NSStackView page in the
  content pane pulled the divider toward itself and gave the window's extra
  width to the sidebar. Set the page's (and wide rows') horizontal hugging to 1.
- **The split's autosave restores a collapsed sidebar the item does not know
  about.** After a run that ended with the library hidden, the next launch
  showed it but `NSSplitViewItem.isCollapsed()` was true, so the first toggle
  did nothing. Call `setCollapsed(false)` after setting up the split (the
  library always starts shown; the autosave keeps only its width).
- The sidebar's scroll view adjusts its content insets for a full-size
  content view the window does not have; the list sat under the toolbar.
  `setAutomaticallyAdjustsContentInsets(false)` and zero insets.

## The glass sidebar needs three things

On macOS 26 and later AppKit puts a sidebar item in an `NSGlassEffectView`
and floats it over the content only when:

1. the split view controller is the window's `contentViewController` (not a
   view inside another content view; the status bar, hover zones and floating
   library moved into the machine's column);
2. the window has `FullSizeContentView`, and the toolbar carries
   `NSToolbarSidebarTrackingSeparatorItemIdentifier` after the items that sit
   over the sidebar (the library button; it is no longer `navigational`);
3. the content item sets `automaticallyAdjustsSafeAreaInsets` (guard it with
   `respondsToSelector:`; older systems lack it). The content then runs under
   the sidebar, so everything in it keeps to its `safeAreaLayoutGuide`
   (left: the sidebar's width; top: the toolbar).

The sidebar's own table must be clear (`setBackgroundColor(clear)`) or it
covers the glass. Collapse and expand with the controller's `toggleSidebar:`:
an item's `animator().setCollapsed(false)` expands without animating.
`IRIS_APPKIT_SCRIPT` step `split:W` moves the divider and prints the width
it settles at.

Over a plain dark window that glass reads as no edge at all, and agent
captures (always of a background window) cannot show the front-window look.
The sidebar is drawn as Finder's instead: an `NSBox` (custom, no border)
filling it in `quaternaryLabelColor`, a 1 pt `tertiaryLabelColor` line down its
trailing edge, `titlebarAppearsTransparent`, and the sidebar's
`titlebarSeparatorStyle` none. Two AppKit layers fought that tone:

- a source-list table makes its scroll view add an `NSVisualEffectView` of
  its own behind the rows, darker than the fill, so only the strip under the
  window buttons showed the fill (a "band"). The window hides that subview
  on every refresh (AppKit adds it again when the table reloads);
- floating group rows draw their own strip: `setFloatsGroupRows(false)`.

The table uses `NSTableViewStyle::SourceList` (rounded, inset selections);
the deprecated source-list highlight only below macOS 11.
`find what draws a region`: walk the theme frame (`contentView().superview()`)
and print each view's class and window rect.

## Debug builds never start the CPU

`Machine::start` autostarts the CPU only without `debug_assertions` (and
without `developer`). A debug `iris-appkit` therefore shows a machine whose CPU
waits at the reset vector until the monitor's `start`
(`python3 tools/mon.py start`). The session controller counts a guest power-off
only on a running -> stopped change, so that waiting CPU is no longer stopped
two seconds later; drive tests with a monitor `start` after Power On.

## Full screen: the sidebar leaves the split

A tester (2026-11-28) saw two libraries in full screen: our floating panel
(no animation) at once, and after a longer hover a second, animated sidebar
that was empty and pushed the display aside, bringing up scroll bars. The
second is AppKit's own: in full screen a collapsed sidebar item slides in
when the pointer keeps pushing against the screen's left edge (a pointer
merely resting there does not trigger it; agent tests need repeated
mouse-moved events at x=0). It narrows the content column, so the display
moves whatever it is pinned to. It was empty because the panel had taken the
list out of the sidebar view.

So in full screen the window removes the sidebar item from the split view
controller (`removeSplitViewItem`) and inserts it again at index 0 on the way
out, collapsed or not as it was. The floating panel is the library at the
left edge there. The library button and menu item (bluu, 2026-11-29: they
must bring up the real sidebar, full screen only hides it) insert the item
again, expanded, and remove it again on the next toggle
(`MainWindow::toggle_library`, `full_sidebar`). With the item out of the
split the toolbar's sidebar-tracking separator shows as a line and a gap
after the library button, so the toolbar is laid out without it then
(`MainWindow::sync_toolbar`); written on Windows, not yet checked on a Mac.
The display's leading and top edges move from the safe area to
the pane's own edges (`MainWindow::full_chrome_edges`), so the panel and the
auto-hidden toolbar float over the picture. Checked by hand on macOS 27 with
the app in front.

The panel slides in under a pointer resting at the edge, so its tracking
area reports an enter and an exit as it passes: an exit closes it only once
the pointer is clear of the strip from the window's edge to the panel's far
side (`pointer_by_panel`), re-checked every 0.4 s while it rests there.

## The display refits from its clip view

`windowDidResize:` arrives before the scroll view has retiled, so a fit there
read the old clip size: scroll bars stayed away after a drag on an edge, and
stayed up after shrinking only the black border. The display's scroll view
has its own clip view (`display::DisplayClip`) that refits the display from
`setFrameSize:`, whatever changed it (a resize, the sidebar sliding, a
scroller showing). Set the clip view before the scroll view's background
colour: the colour lives on the clip view.

## A dialog sized to its tallest step

bluu, 2026-11-29: the New Machine window was 640 by 520 whatever step it
showed, so four fields sat in a mostly empty window, and Cancel/Back/Continue
followed the form down it instead of staying put.

The window now holds two stacks, not one: the form pinned to the top and the
buttons pinned to the bottom, with `content.bottom <= footer.top` so the form
hugs its own height and the buttons do not move between steps. Pinning one
stack to all four edges (what it did) hands the slack to whichever arranged
subview hugs least, which is why the buttons ended up under the fields.

The size comes from measuring, not from a constant: every step is built into
a scratch `NSView`, pinned on four edges, and `fittingSize` read from it; the
window takes the largest, clamped to 520-900 by 300-720 so a long translation
or a long path cannot make it a sliver or fill the screen
(`NewMachineWindow::fitting`). The scratch view needs
`setTranslatesAutoresizingMaskIntoConstraints(false)`: with the mask on, its
zero frame becomes a `width == 0` constraint that fights the content.
Written on Linux, not yet checked on a Mac.
