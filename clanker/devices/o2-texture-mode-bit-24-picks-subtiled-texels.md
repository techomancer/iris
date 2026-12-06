# O2: Texture.mode bit 24 says whether texels are subtiled

Status: rule, 2026-12-03 (issue 951).

**Symptom.** A map that is not subtiled came out scrambled into 32x64-texel
blocks (RGBA8), smeared sideways inside each block. Two cases do this:

- a DM pbuffer textured in place (`glXAssociateDMPbufferSGIX`);
- any map loaded with `GLCRMTEXUSEONCE` set in the environment.

**Cause.** `Texture::texel` always used `subtile_offset`. libGLcore sets
Texture.mode bit 24 only for subtiled maps (`crmComputeTexLevelSize` record
flag bit 2, copied by `crmSetTextureParam`). With the bit clear, the tiles
hold plain 512-byte rows, as frame-buffer tiles do. The tile grid
(`subtile_step`) is the same for both layouts.

**Repro without a pbuffer.** `GLCRMTEXUSEONCE=1 ./glprim -p none --scene tex
--texsize 128`. On the real O2 (192.168.86.5) the image is identical to the
subtiled run. `test/gltest/imgsweep.sh` runs every texture case both ways
(`_once`). Before the fix 105 of 123 pairs differed on the emulator; after it,
only the 5,5,5 visual's pair, then none.

**Open.** On real hardware the subtiled and `USEONCE` images of the
`texmod` scene differ, but only in the far, minified rows, which come from
the levels of 16 texels and below. So the unsubtiled layout of small levels
inside the shared tiles (entries 92/93, offsets `0xc000`...) is not simply
"rows from the level's offset". Not modelled.
