# The iPhone Duo is two sizes of one scene

Status: checked 2026-12-23 in the iOS 27.1 simulator (`iPhone Duo`), branch
`apple-wgpu-display`. No real Duo.

The Duo has no layout of its own in the UIKit shell and needs none: folding
resizes the one scene between the outer screen (a phone's width) and the
inner one (951 x 669 points, landscape), and the shell already shapes itself
from sizes it reads where it uses them (the split view's collapse, the
navigation bar's width, the summary page's width). A machine keeps running
through a fold: `DisplayView` gets a new size and the surface follows.

**Both screens keep a strip on the trailing side** (camera, clock, and the
navigation bar's buttons, which the system moves into it). It is a safe-area
inset on one side only. Everything in the shell is pinned to
`safeAreaLayoutGuide`, so nothing sits under it; do not centre anything on
the window's width.

The strip stays in full screen too, although the machine's controller hides
the status bar, and it takes the touches. The exit button was pinned to the
root view's corner, under the clock, and could not be tapped; it is in the
safe area's corner now. Expanding the split view (unfolding) also shows the
navigation bar that full screen had hidden; `refresh` hides it again.

**What the audit (Xcode's app-resizability skill) found:**
- `UIScreen.mainScreen` once, in `summary.rs` (icon-only Browse button under
  500 points). Now `summary::Width::of(the page's width)`, and the page is
  rebuilt when the width changes shape, as it already was for two columns.
- Scene lifecycle, no idiom or interface-orientation checks, safe-area
  guides throughout: nothing to change.
- Info.plist: `UILaunchScreen` present; the iPad declaration has all four
  orientations; `UIRequiresFullScreen` is present and `false` (left as it
  is: the app is resizable).

**The picture was the gap.** The preference's default, Actual Size, is one
guest pixel to a device pixel where a point does not fit: 427 x 341 points of
an Indy in the open Duo's 867 x 477. `DisplayMode`'s default is now `Fit` on
iOS (`cfg(target_os = "ios")` in `iris-gui/core/src/model/settings.rs`). A
`gui.json` written before keeps `actual`.

**Seen.** Closed: phone layout, PROM screen fitted to the width. Open and
half open (130 degrees): wide layout, full toolbar in the strip, the picture
the full height of its space. Closed again: back to the phone layout, the
machine still running. The stopped machine's summary page on the closed
screen.

**Not looked at:** the keyboard on the inner screen, sheets (settings, New
Machine) open across a fold, the picture straddling the hinge when half
open (it does; nothing avoids the fold), two apps side by side.

**Capturing the inner screen.** `simctl io screenshot` and the simulator
tool's screenshot show the outer screen, black while the Duo is open. Name
the display: `xcrun simctl io <udid> enumerate` lists two `Display class: 0`
ports (2007 x 2853 is the inner one), then
`xcrun simctl io <udid> screenshot --display=<port UUID> out.png`. With the
hinge half open the tool's own screenshot does show the inner screen.
