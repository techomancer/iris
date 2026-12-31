# Two machines of one build publish the same Syphon name, and a counter watches the wrong one

Status: rule, 2026-12-31.

**Symptom.** Two scratch machines side by side gave the same frame rates to the tenth, paused in the
same instant, and one's picture "stopped" in one of six runs although its program was running.

**Cause.** Syphon announces a picture as application and name. Two processes started from one binary
are the same application (`iris27`), and both call their picture `Screen`. A client that asks for
`iris27/Screen` gets whichever answers first, so both counters watched one machine, and the picture
"stopped" when that machine was shut down.

**Rule.** Give each machine a binary of its own name: a hard link costs nothing
(`ln iris27 iris27m5`), and the client asks for `iris27m5/Screen`. Remove the links when the binary is
built again under its old name: they keep the old file. A machine started from an app bundle
announces itself under the bundle's name instead.

A result that is identical on two machines is a reason to suspect the measurement first.
