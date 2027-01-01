# A drawing pool wakes a worker only when the ones awake fall behind

Status: 2027-01-01, current (`iris-base/src/worker_sleep.rs`; the VPro's
`pipe/ring.rs`, CRIME's `re/bins.rs`).

**Keywords:** perf,threads,pool,wake,sleep,vpro,odyssey,crime,small-primitives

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

CRIME's pool had the opposite fault. Its workers looked for a bin for 100 us
before they slept, and a guest that draws a small primitive every 2 us never
let them. With six threads two host cores did nothing but look, and nothing
was drawn sooner.

## Rule

- A piece of work is left to the threads awake. Another is woken when more
  than `BACKLOG` (4) pieces are ready for each of them, or when none is awake.
- Whoever takes a piece looks as well, so a large primitive has every worker
  at it within a few pieces.
- Whoever wakes a worker takes it off the count of sleepers. Otherwise the
  producer signals the same one again until it runs.
- A producer that runs what is left itself when it has nothing to queue
  counts as one awake (CRIME's raster thread). Small primitives then need no
  worker at all.
- Count the work, not the queues it is in. CRIME's ready queue holds bins, and
  each bin has a queue of its own. With only the bins counted, a stream of
  textured squares within 64x64 pixels, four bins, woke nobody: the raster
  thread has no time to help while the guest writes, and 32-pixel squares took
  1.9 times as long. `Pool::waiting` takes the ready bins times the length of
  one of their queues, and a queue that grows is looked at again.
- That second look is for a sleeper only, so it asks `asleep()` first. With the
  fence of `wake_another` in it every time, large triangles were 3% slower.
- A worker with nothing to do looks for a few microseconds and sleeps. One
  that went on looking for 50 to 100 us brought nothing on either board.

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

CRIME, six threads, 4000 lines or triangles of 10 pixels a picture. As fast as
the engine takes them: lines 1.95 to 1.55 ms, triangles 2.3 to 2.1. One every
2.5 us: 4.2-4.7 cores busy before, 2.0 after, which are the test's producer and
the raster thread. With three threads lines 2.0 to 1.8 ms, triangles 1.9 to
1.8, and 3.8-3.9 cores to 2.0. Larger ones, six threads: 40 pixels, lines 5.6
to 4.5-5.1 ms, triangles 4.5 to 4.4; 200 pixels, lines 16.7 to 17.3, triangles
92 to 91. With eight busy programs beside it 200-pixel lines took 11.8-12.1 ms
before and 13.2-13.9 after. Long thin lines are the one case that is slower.

Textured squares within four bins, 500 triangles, six threads, before and after
the same within 3%: 16 pixels 0.78 and 0.73 ms, 32 pixels 2.7, 64 pixels 9.3 and
9.4. Sixteen of 32 pixels at a time, with pauses in which the workers sleep:
129 and 131 us.

KONA's tile pool (`iris-kona/src/back/tiles.rs`) still wakes a worker for
every ready tile. Not measured.
