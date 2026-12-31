# CoreMIDI reports changes only through the first client's run loop

Status: rule, 2026-12-29 (macOS 27).

- Symptom: a `coremidi:NAME` device that appears after the machine starts is
  never found, and `MIDIGetNumberOfSources` keeps returning the old list.
- Cause: CoreMIDI delivers its notifications, and brings the process's own
  device list up to date, through the run loop of the thread that created the
  process's first client. `MIDIClientCreateWithBlock` does not change that,
  though it calls the block on another thread. Without a run loop there are
  neither notifications nor new devices, so polling the list does not help.
- Rule: `core_midi.rs` creates its first client on a thread that runs a run
  loop for good (`start()`), before any other CoreMIDI call. Code that uses
  CoreMIDI elsewhere in the process must call it first too.
- A read callback may still run while its client is being disposed of; its
  context is never freed.
