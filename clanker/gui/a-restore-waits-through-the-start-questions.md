# A restore waits through the questions its start stops for

Status: rule, 2026-12-13.

Symptom: restoring a saved state of a stopped machine on a compressed CHD
that had not been converted asked whether to convert it, and then, whatever
the answer, booted the machine afresh. On the iPad a resume did the same.

Cause: `SessionAction::RestoreState` on a stopped machine calls `power_on`
and arms the restore only if the start was sent. `power_on` can stop to ask
(a slow CHD to convert, missing disks, a folder grant); the answer calls
`power_on` again, and nothing remembered the restore. Arming it for any later
start would be wrong too: a start that fails its checks must not leave a
restore for some later Power On.

Rule: `AppController::restore_at_start` holds (machine, state) while the
start waits for an answer. `power_on` arms it where it sends the start, if
that machine is still the selected one. A fresh Power On and a restart clear
it, and a restore whose start fails without a question drops it.

Test: `a_restore_survives_the_convert_question` (Cancel, then Power On,
forgets it; Start Without Converting restores).

A race behind it (2026-12-13): the convert answer checked "still the same
disk" with `chd_disk_with(key, false)`, the disk probe's cached header only.
The probe runs off the UI thread, so an answer before it finished found no
disk and did nothing, no start and no restore. CI's Windows runner lost that
race once in the test. The answer now uses `chd_disk_now`, which reads the
header itself when the probe has not; the test calls `probe.forget_all()`
before answering, so it meets that state every time.

