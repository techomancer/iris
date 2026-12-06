# Superseded: GTK 4 has no pointer lock, so the Linux shell steers the guest's pointer

Status: history (superseded 2026-12-01). The premise still holds — GDK 4
exposes no grab, lock, confine or warp — but the conclusion does not: the
Linux shell now captures the mouse for real, below GTK, on both backends.

See [[gtk4-has-no-pointer-lock-capture-goes-below-it]] for what it does and
the gotchas in each path.

**Why this note was wrong in practice.** It read as a design decision, so the
shell was left sending only `DisplayAction::PointerAt` while
`PointerMode::Capture` stayed the default that the core branches on — and the
core drops `PointerAt` outside Follow mode. A fresh Linux install therefore
had no working mouse in the guest. The note's own closing rule anticipated the
fix ("if pointer lock is wanted later, it needs the Wayland protocols through
a backend-specific crate"); what it did not say is that Follow being the only
mode the shell could drive made Capture, the default, silently dead.

The one rule here that is still true has moved to the new note: a
`gtk::GestureClick` with `set_button(0)` reports every button, the held mask
comes from the event state, and the pressed or released button has to be added
to or removed from it by hand, because the state describes the moment *before*
the event.
