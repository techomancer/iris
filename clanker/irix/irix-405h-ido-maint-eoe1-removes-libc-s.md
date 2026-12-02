# IDO 4.1.1's maint_eoe1 removes libc_s from IRIX 4.0.5H

Status: rule (2026-12-01), from the product descriptors; install not yet
re-run with the subsystem deselected.

Symptom: after installing IDO 4.1.1 with the default selection on IRIX 4.0.5H,
4Dwm (and every other program linked to the shared C library) no longer runs.

Cause: IDO 4.1.1's `maint_eoe1` product has one subsystem,
`maint_eoe1.eoe1_sw.lib`, that ships only `usr/lib/libI77_s` but declares that
it replaces `eoe1.sw.lib` up to version 0x3c00699f. 4.0.5H's `eoe1.sw.lib` is
version 0x3bf664a0 and holds `lib/libc_s` and `usr/lib/libI77_s`, so inst
removes it and `/lib/libc_s` is gone. 4Dwm names `/lib/libc_s`,
`/usr/lib/libX11_s` and `/usr/lib/libXt_s`.

Rule: install IDO 4.1.1 without `maint_eoe1` (or put `lib/libc_s` back from
the 4.0.5H `eoe1` image afterwards). Every other cross-product rule on both
IDO CDs names versions older than 4.0.5H's (motif_dev vs motif_eoe
0x3bf6577f < 0x3bf65a59; insight 0x3bf6585e < 0x3bf6585f; eoe2 spaceball,
G0libraries) or subsystems 4.0.5H does not have, so they do not fire. IDO
4.1's own `eoe1` (cpp and the lboot cc/ld, 0x3bf65a5f/60) is older than
4.0.5H's (0x3bf664a0): skip it.

Product descriptor format (`pd001V400P15` / `pd001V405P10`, the file named
after the product in `dist/`): big-endian, strings are u16 length + bytes.
Product name, description, u32 date; per image `00 58` name, description,
u16, u32 version; per subsystem flags, name, description, selection
expression, then a count and rules of (product, image, subsystem, u32 low,
u32 high) with `*` globs: replaces / prerequisite version ranges. A
throwaway tokenizer was enough to read them; `sgix.py --irix 4` extracts
the images.
