# UIKit refuses to present on a sheet that is still sliding in or out

Status: rule (2026-12-15), `iris-gui/frontends/uikit/src/ui.rs` (`present`, `present_now`, `dismiss`).

**Symptom.** On iPad, Machine Settings stopped opening, for every machine,
until the app was relaunched. Seen after closing the serial console (or the
New Machine wizard) and tapping Settings straight away. The system log has:

    [com.apple.UIKit:Presentation] Attempt to present <UINavigationController …>
    on <UINavigationController …> … whose view is not in the window hierarchy.

**Cause.** The shell presents a sheet on the front-most view controller,
found by walking `presentedViewController`. During a close animation that is
still the closing sheet, and UIKit drops a presentation on a controller that
is being dismissed (or still being presented) without an error the code sees.
The shell had already stored the sheet (`s.settings = Some(..)`), so every
later open only switched its page on a sheet that was never shown.

**Rule.** `ui::present` waits while any controller in the chain
`isBeingPresented()` or `isBeingDismissed()`, retrying every 50 ms (up to
2 s, then presents anyway). A sheet waiting to be shown is on a pending list;
`ui::dismiss` takes it off, so one closed before it appeared never appears.
Present every sheet through `ui::present` and close it through `ui::dismiss`.

**Reproduce** (simulator, no taps needed): launch with
`SIMCTL_CHILD_IRIS_UIKIT_SCRIPT_DELAY=0.15` and a script that runs
`menu.new-machine`, then `close:new-machine` and `toolbar.machine-settings`
one step apart, then `log`. Before the fix the log said `sheets ["settings"]`
with nothing on screen; the UIKit line above is in
`xcrun simctl spawn <udid> log show --predicate 'process == "iris-uikit"'`.
