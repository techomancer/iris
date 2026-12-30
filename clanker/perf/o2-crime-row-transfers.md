# CRIME linear transfers move a row at a time

**Status: current (2026-12-30). Apple M2 Pro.**

A rectangle transfer between a tiled and a linear buffer (glReadPixels,
glDrawPixels, X pixmaps) did two TLB lookups, a clip test, a conversion and a
register read per pixel, all on the engine's thread, after draining the workers.
With an OpenGL video program drawing, that was about a quarter of that thread's time, while the CPU
waited for idle for about a fifth of its own.

`re/runs.rs` handles whole 32-bit words with no blend, logic op, plane mask or
byte lanes: one lookup and one clip decision per run (tile row or 4 KB page),
then a word copy. `transfer_speed` (ignored bench), ns a pixel:

| | per pixel | rows |
|---|---|---|
| tiled to linear | 8.4-9.6 | 0.34 |
| linear to tiled | 12.7-13.7 | 0.51 |

`row_transfers_match_the_per_pixel_code` compares memory after 1500 random
transfers. Everything else keeps the per-pixel code. Tiled-to-tiled copies
(`pipe.rs`) do too: they were not in the profile.
