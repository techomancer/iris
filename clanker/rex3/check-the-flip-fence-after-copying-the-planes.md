# Check the XMAP fence again after copying the Newport planes

On a 24-bit emulated Indy running XiriBSD, the gold Inventor Maze board
occasionally showed a black lower half. Its Xorg driver clears and paints
the hidden RGB444 buffer from top to bottom and waits for REX3 before
switching the XMAP entry. A completed swap and a correct X11 readback
can coexist with a torn display snapshot.

The CPU raster copies the planes before reading the display controls.
An XMAP flip between those steps can pair the unfinished back buffer
with its new visibility. Even an empty GFIFO at the second check says
nothing about the pixels already copied.

Publish the mode and its fence number together under the XMAP lock.
Queue the marker after unlocking. Include damage arriving between the
refresh thread's change check and its fence sample. If the number changes
during refresh, decline capture and mark both planes for a fresh copy.
This also restores damage consumed by the optional tiled upload path.

The Rex3 tests `capture_retries_a_flip_during_the_plane_copy` and
`capture_includes_late_damage_across_a_wrapping_flip` force both cases
without a guest. The first holds VC2 between the plane and XMAP reads
while posting and consuming a real display marker.
