# HD video in is a host call, not a video board

**Why.** No emulated machine takes more than NTSC or PAL: VINO, the O2's AV1
and the Octane's EVO decode broadcast video, and SGI's HD boards are not
modelled. A 1080p camera lost most of its detail there.

**How.** `src/host_video.rs` answers host call 3001 (`iris_hostcall::VIDEO`)
with the machine's first `camera` source, in progressive RGBA frames of the
size asked for. The capture loops are the boards' own; `Shared::whole` makes
`publish_frame`/`publish_argb` keep whole frames (`camera_whole.rs`) instead of
fields, in every size that was asked for in the last 2 s.

**Rules.**
- `GRAB` latches a frame, `ROWS` copies from it. Retries after a need-page
  answer, and strips, must all see one picture.
- The caller takes 32 rows of 1024 pixels at a time and touches those 32
  pages first. A whole 2.3 MB frame does not fit the R5000's TLB, and each
  missing page costs a full retry.
- `write_in_page` stores doublewords where aligned. Byte stores were 2.3
  million calls a frame, on the CPU thread.
- One open camera serves every size. When a change of size opened it again, two
  programs of different sizes got no frame at all in 1858 calls. Only a larger
  size does that now (the camera's mode goes by it), at most every 2 s.
- Closing a camera waits for its thread, and nokhwa's `frame()` blocks for good
  when a camera hangs. So nothing joins it: `CameraSource::let_go` hands out the
  thread, the next camera opens once that has finished (Linux and Windows may
  refuse the same one twice) or after 2 s. One thread, `iris-host-video`, looks
  for what is idle: a source after 2 s, a picture out after 10 s.
- No frame allocates: scaled frames go round in three buffers a size, the
  scaling weights are kept per pair of sizes.

**Out.** `PUT`/`SHOW` publish a picture the guest hands over. The screen tap
(`syphon_out::tap`) shows whatever lies over the window, the pointer too, and
the O2's 5-bit dithered colours; a covered GL window also loses those pixels,
so trails pick up the covering window. A program that draws in a pbuffer and
reads that back has neither problem.

**Changing the source.** `src/video_switch.rs`: each user of the input holds a
`Switch`, `set` turns every live one, and the user reopens at its next field or
grab, once the camera before has closed. A virtual camera can hang on one
picture or send none, for every client: opening it again did not help then,
restarting its application did.
