# HD video in is a host call, not a video board

**Why.** No emulated machine takes more than NTSC or PAL: VINO, the O2's AV1
and the Octane's EVO decode broadcast video, and SGI's HD boards are not
modelled. A 1080p virtual camera (mimoLive) lost most of its detail there.

**How.** `src/host_video.rs` answers host call 3001 (`iris_hostcall::VIDEO`)
with the machine's first `camera` source, in progressive RGBA frames of the
size asked for. The capture loops are the boards' own; `Shared::progressive`
makes `publish_frame`/`publish_argb` keep whole frames
(`camera_whole.rs`) instead of fields.

**Rules.**
- `GRAB` latches a frame, `ROWS` copies from it. Retries after a need-page
  answer, and strips, must all see one picture.
- The caller takes 32 rows of 1024 pixels at a time and touches those 32
  pages first. A whole 2.3 MB frame does not fit the R5000's TLB, and each
  missing page costs a full retry.
- `write_in_page` stores doublewords where aligned. Byte stores were 2.3
  million calls a frame, on the CPU thread.
- Opening and closing a camera waits for threads, so neither happens on the
  CPU thread. The source closes after 2 s without a `GRAB`.
- An Octane with `[graphics] syphon` draws on the CPU: `raster = "auto"` would
  otherwise be the GPU, whose frames the tap never sees.

**Client.** `tools/irix/o2fx` (`iriscall.s` is the stub).

**Out.** `PUT`/`SHOW` publish a picture the guest hands over. The screen tap
(`syphon_out::tap`) shows whatever lies over the window, the pointer too, and
the O2's 5-bit dithered colours; a covered GL window also loses those pixels,
so trails pick up the covering window. `o2fx` draws in a pbuffer and reads
that back.
MIPSpro `cc` runs `.s` files through cpp, so their comments are `/* */`, not `#`.

**Changing the source.** `src/video_switch.rs`: each user of the input holds a
`Switch`, `set` turns every live one, and the user reopens at its next field or
grab. The old source is dropped on a thread of its own because a camera's drop
joins its capture thread. The new camera may open before the old one is closed;
AVFoundation allows that. mimoLive's camera extension can hang on one picture
or send none, for every client: opening it again did not help, restarting
mimoLive did.
