# A drawing pool wakes a worker only when the ones awake fall behind

Status: 2026-12-31, current (`iris-base/src/worker_sleep.rs`, used by the
VPro's `pipe/ring.rs`).

**Keywords:** perf,threads,pool,wake,sleep,vpro,odyssey,small-primitives

## Symptom

On an Octane with a V12 drawn on the CPU and `threads = 6`, effects made of
many small points, lines or triangles ran at 5 to 8 pictures a second while
IRIX was 93% idle: the program sat in one ioctl for 175 ms a picture, waiting
for the board. The board's threads were not busy either. They waited for each
other: `odyssey-raster` 53% and the pool 85% of the time in
`__psynch_cvwait`. With `threads = 2` the same recording replayed four times
faster.

## Cause

Waking a thread is a system call, and the woken thread is at work only some
microseconds later. That is longer than a worker takes for a small
primitive's part of a tile. The raster thread woke one for every tile that
became ready. The woken worker found the tile taken, or drew its few pixels,
and slept again. More workers meant more of them asleep, so more waking.

## Rule

- A piece of work is left to the workers awake. Another is woken when more
  than `BACKLOG` (4) pieces are ready for each of them, or when none is awake.
- Whoever takes a piece looks as well, so a large primitive has every worker
  at it within a few pieces.
- Whoever wakes a worker takes it off the count of sleepers. Otherwise the
  producer signals the same one again until it runs.
- A worker with nothing to do looks for a few microseconds and sleeps. One
  that went on looking for 50 us brought nothing.

`worker_sleep::loom_tests` checks that no piece is left with every worker
asleep.

## Measurements (M2 Pro, 8 fast and 4 slow cores)

VPro, two seconds of guest drawing replayed (`IRIS_VPRO_REPLAY_THREADS=1
IRIS_VPRO_REPLAY_POOL=<threads>,32`), seconds, best of three, memory identical:

| recording | 2 workers | 6 workers, before | 6 workers |
|---|---|---|---|
| many points | 0.31 | 1.05 | 0.27 |
| a mesh of lines | 0.46 | 1.58 | 0.39 |
| many triangles | 0.36 | 0.82 | 0.28 |
| textured pictures | 1.91 | 1.89 | 1.44 |
| the start of a desktop | 0.86 | 1.16 | 0.81 |

Live, an OpenGL program that draws over 1024x576 pictures, two R12000s,
pictures a second: points 5.2 to 19, the mesh 6.0 to 21.6, triangles 8.6 to
23.8, a plain picture 37 both times. The guest's processor is the limit now.

KONA's tile pool (`iris-kona/src/back/tiles.rs`) still wakes a worker for
every ready tile. Not measured.
