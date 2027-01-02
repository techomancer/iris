# The InfiniteReality's byte reads and texture loads go by rows: 17.6 to 1.7 ms and 7.4 to 0.4 ms

Status: measure, 2027-01-02 (M2 Pro; `pixel_path_speed` in `iris-kona/src/back/tests.rs`, and an
Onyx2 with an InfiniteReality2, two RMs, IRIX 6.5.30).

**Where the time was.** A `glReadPixels` went through `capture` (a clip and ownership test and
four floats a pixel), the transfer stages (a pixel at a time) and `pack`, which made a `Vec` of
the components of every pixel. A texel draw went a texel at a time through slices, `component`
and `TextureStore::set`, which finds the page for every word. A copy into a texture did both.

**What changed.**

- `pixels::read_bytes`: a colour read in unsigned bytes of RGBA, ABGR, RGB or one component,
  with the transfer stages at rest (`Pixels::at_rest`), takes the plane's words by rows
  (`capture_words`: the clip is a span, ownership still a test a pixel) and writes their bytes
  (`pack_words`). `b / 255` packed back is `b`, so the bytes are the same. Used by the bracketed
  read and the copy into a texture; the small read on the return page is as it was.
- `pack` keeps a pixel's components in an array.
- `TexContext::load_as`: a row of unsigned bytes the image holds whole becomes texels in one
  pass and is stored with `Exclusive::set_run`, a page at a time.

Two tests compare the new ways with the old over random cases (1,200 reads, 1,600 loads): 
`a_read_by_rows_gives_the_bytes_of_a_read_by_components`,
`a_load_by_rows_leaves_the_texels_of_a_load_by_texels`.

**On the host**, 1024 by 576, RGBA bytes, ms:

| | before | after |
|---|---|---|
| read | 17.6 | 1.7 |
| texture load (DMA rows) | 7.4 | 0.4 |
| copy into a texture | 17.6 | 2.3 |

**In the guest**, a program that loads an HD video texture, draws an effect into a pbuffer,
reads it back and copies it into a texture for its window, 22 effects, 11 s each, one run:

| Onyx2, IR2 | pictures a second, mean | slowest | input ms | read ms | window ms |
|---|---|---|---|---|---|
| before | 15.4 | 10.1 | 10.9 | 19.7 | 16.8 |
| after | 33.2 | 21.7 | 3.8 | 2.4 | 3.8 |

The probes pass as before (vertex arrays 7 of 7, copies 5 of 5, shared textures 2 of 2,
`readdraw -v 12,12,12` 32 of 32, `readdraw -p -s` 20 of 20, `pbprobe` 11 of 11).

**Left.** IRIX's library prints "texture manager calls kernel when it should not" about three
times a picture (31,087 lines in the run, 14,121 before at half the pictures): a texture
operation that goes to the kernel each time. Why it does is not looked at. `glDrawPixels` and
the other read types still go a pixel at a time.
