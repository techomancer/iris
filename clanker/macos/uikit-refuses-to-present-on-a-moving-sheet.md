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
`isBeingPresented()` or `isBeingDismissed()`, or while there is no window
yet, retrying every 50 ms for up to 10 s; it also retries when UIKit still
refuses (`presentingViewController()` stays nil right after the call). A
sheet waiting to be shown is on a pending list: `ui::dismiss` takes it off,
so one closed before it appeared never appears, and a sheet closed some other
way calls `ui::withdraw` (the disk browser, which dismisses from below).
`ui::dismiss` also waits while the sheet is still sliding in, since UIKit
drops a dismissal during a presentation. As a last resort, opening Settings
re-presents a held sheet that is neither on screen nor pending
(`ui::shown_or_pending`). Present every sheet through `ui::present` and close
it through `ui::dismiss` or `ui::withdraw`.

**Reproduce** (simulator, no taps needed): launch with
`SIMCTL_CHILD_IRIS_UIKIT_SCRIPT_DELAY=0.15` and a script that runs
`menu.new-machine`, then `close:new-machine` and `toolbar.machine-settings`
one step apart, then `log`. Before the fix the log said `sheets ["settings"]`
with nothing on screen; the UIKit line above is in
`xcrun simctl spawn <udid> log show --predicate 'process == "iris-uikit"'`.
