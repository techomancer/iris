# App Nap throttles a running machine and background work unless the program holds the right activity

**Symptom.** Two cases.

- A running machine, 2026-12-31 on macOS 27: half a minute after nothing of its
  window can be seen any more (measured under the screen saver), the guest runs
  at about half speed and its sound breaks up. `ps -M` shows the threads at
  `20T` in the Mac app and at `4T` in `iris` started from a terminal, where
  `46T` is right.
- Converting a 4.3 GB CHD to zlib took about 390 s in the Mac app with it in the
  background, against 86 to 116 s for the same work from a command-line tool.

**Cause.** App Nap. An activity (`NSProcessInfo.beginActivityWithOptions`) holds
it off only in part, and open audio output does not hold it off at all. Busy
threads of the class user-interactive, 40 s after the window was covered:

| Activity | priority |
|---|---|
| none | 4 |
| `UserInitiatedAllowingIdleSystemSleep` | 20 |
| `UserInitiated` | 20 |
| `UserInitiatedAllowingIdleSystemSleep` + `LatencyCritical` | 46 |

`/usr/bin/log show` has it under `runningboardd` ("Set AppNap state: ... cpu:Y").

**Fix.** With `[perf] full_speed_hidden` each guest processor's thread holds the
last kind while it runs (`iris_base::thread_affinity::Awake`), in every front
end and on every machine. It is off by default: held always, it kept a hidden or
idle machine at full priority on battery too. The Mac app holds the second kind
too (`keep_awake` in `iris-gui/frontends/appkit/src/app.rs`) while a machine
runs, disks synchronize, a disk converts or the disk browser writes: enough for
disk work, the conversion took 95 s. Both let the Mac sleep when idle.

**Rule.** Any new long-running job in the Mac app must count in `keep_awake`; one
that keeps a schedule takes an `Awake`, which the setting decides on.
Measure the app with its window covered for a minute, not only in front. A
bundle with `LSAppNapIsDisabled`, as the test machines use, does not show this.
