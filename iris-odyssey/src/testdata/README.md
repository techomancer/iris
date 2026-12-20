# VPro (Odyssey) regression nets

Three checks guard the VPro model's rendering against a change that moves
pixels, vertices, board state or speed without meaning to. Everything runs
headless. `scripts/vpro-goldens.sh` wraps the commands; the plain forms are
shown here. The tests live in `iris-odyssey/src/golden/`.

| Net | What it pins | Data | Runs |
|---|---|---|---|
| Frames | 75 scenes drawn through `Board::gl_draw`: flat, smooth and textured triangles, quads and polygons (modes, stipple, smoothing, culling, offset), lines (width, stipple, smoothing), points, lights of every kind, fog, depth, stencil, alpha test, blending (factors, equations, constant colour, logic op, colour mask), scissor, frustum and user-plane clipping, w at and behind the eye, projection and window-matrix modes, texture formats, environments, filters, wraps and detail | `golden/scenes.tsv`, `golden/frames/*.png` | `cargo test --release -p iris-odyssey --lib golden` |
| Vertices | Object-space points through six matrix and viewport setups (eye, clip and window positions) and six light setups (lit colour) | `golden/vertices.txt` | same |
| Replay | Recorded guest sessions (Smoke & Mirrors and perfly, from power-on): the bus stores replayed through a fresh board, its DMA reads answered from the recording, both colour buffers, depth, stencil and object memory hashed every 500,000 records | `replay/*.hashes`; the recordings are not in git | same, with the recordings in place |

## Frames and vertices

The default check is bit-exact: each scene's colour, depth and stencil
planes over its 128 x 128 window hash to the value in `scenes.tsv`. A
failure names the scene and shows how far the frame moved from the
reference PNGs (`IRIS_VPRO_GOLDEN_OUT=<dir>` writes the failing colour plane to look at).

A change that moves numbers on purpose (the vertex side moving to 32-bit
floats) is judged by `IRIS_VPRO_GOLDEN=tolerance` instead. A scene whose hash
changed then passes when, against its reference images, at most `colour_bad`
pixels differ by more than `colour_delta` in a channel, at most `depth_bad` by
more than `depth_delta` in the 24-bit depth word, and at most `stencil_bad`
stencil pixels differ. `scenes.tsv` holds those five limits per scene (new
scenes get 2 / 64 / 64 / 64 / 64); edit them by hand where a scene is
touchier. The vertex numbers are compared against the limits in the header of
`vertices.txt` the same way.

To re-take the goldens after a change that is meant to move the frames:

    IRIS_VPRO_GOLDEN_BLESS=1 cargo test --release -p iris-odyssey --lib golden::bless -- --ignored --nocapture

Look at what changed (`git diff --stat`, open the PNGs) before committing: the
hashes alone say nothing about whether the new frame is right. Blessing keeps
each scene's tolerance and drops goldens of scenes that are gone. A new scene
is a function in `golden/scenes.rs` and a line in its `scenes!` list.

## Replay

The recordings are large (tens of MB) and stay out of git, as IMPACT's `.rec`
files do. They are found in `ignore/vpro-golden/` (git-ignored) or in
`IRIS_VPRO_REPLAY_DIR`. Without them the replay test prints SKIPPED and passes;
`scripts/vpro-goldens.sh replay` fails instead.

Record from power-on with `iris --startup "vpro rec <file>.rec" ...` (the
recorder starts before the CPU runs; the file is gzip-compressed and stays
readable if the emulator is killed). Boot to the desktop, start the application for a few
seconds, stop. Name it for the scene, put it in the directory, then take its
checkpoints:

    IRIS_VPRO_REPLAY_BLESS=1 cargo test --release -p iris-odyssey --lib golden::replay::replay_bless -- --ignored --nocapture

The checkpoints (`replay/<name>.hashes`) are what is committed. `IRIS_VPRO_REPLAY=<file>`
replays one file; `IRIS_VPRO_REPLAY_THREADS=1` replays it with the raster thread and its worker pool
running, as a live machine draws (`IRIS_VPRO_BACKEND=inline` stores on the
raster thread with no pool; `IRIS_VPRO_REPLAY_POOL=<threads>,<tile>` sets the
pool's workers and tile size, default 2 and 32); `IRIS_VPRO_REPLAY_GPU=1` draws on the GPU raster unit (a build with the `wgpu` feature; `IRIS_VPRO_REPLAY_LAZY=1` skips the readbacks between checkpoints to time the GPU path alone); `IRIS_VPRO_REPLAY_LIMIT=<n>` stops after n records and checks the checkpoints reached;
`IRIS_VPRO_REPLAY_TRACE=<file>` writes the annotated trace of the replay, as `vpro trace` does on a
running machine (a build with the `gputrace` feature; a test that replays several sessions writes
the first to `<file>`, the next to `<file>.1` and so on, so name the test in full with `--exact`:
`dev::odyssey::golden::replay::recorded_sessions_replay_to_their_checkpoints`);
`IRIS_VPRO_REPLAY_OUT=<png>` saves the final colour buffer
(unmapped: no colour map, window ids or cursor, so it is the planes, not the
screen). `IRIS_VPRO_REPLAY_SHOTS=<dir>` saves the composed screen at each mark as
`mark-NNN.png`; with `IRIS_VPRO_REPLAY_EVERY=<n>` it also saves one every n
records as `rec-NNNNNNNNN.png`, to find where a replay starts to go wrong. The replay refuses to bless a recording whose DMA reads it cannot
follow. Re-take the checkpoints only for a change that is meant to move board
state, after the frames above say the change is right.

### Marks, and recording from the monitor

Every recording opens with a mark: the plane hash (`vpro hash`) of the board
it starts from, which at power-on is the board after its reset (the depth
plane at all ones). A replay of such a recording resets its board first, as
the machine does; the older recordings without marks replay on a bare board,
the state their checkpoints were taken on. `vpro rec mark` writes one where the session is at a point
worth pinning (the demo has drawn its first frame, the window was moved) and
`vpro rec off` closes with one. The replay checks each mark against the
planes it has reached and lists the marks as checkpoints beside the
every-500,000-records ones, so a recording with marks fails at the mark where
it diverged rather than half a million records later.

`vpro rec <file>` from the monitor records from the moment it is given. A
recording started mid-session cannot reproduce the live planes: its first
mark is not a fresh board's, the replay says so (`started mid-session`) and
treats its marks as information, not failures. The replay is still
deterministic, so its blessed checkpoints are a regression net for the model
under those stores, just not a comparison with what the guest saw. For a
recording that reproduces the screen, start at power-on with `--startup
"vpro rec <file>"` and mark from the monitor.
