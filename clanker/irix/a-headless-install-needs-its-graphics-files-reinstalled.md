# An IRIX installed without graphics has no X server: reinstall the stale subsystems

Status: howto, done once 2027-01-02 (IRIX 6.5.30 installed on a headless
Fuel, the disk then run as an Onyx 3000 with an InfiniteReality3).

**Symptom.** The disk boots on the machine with a board, `hinv` lists the
board, and the screen stays as the PROM left it: no `/usr/bin/X11/Xsgi`, no
`/usr/gfx/gfxinit`, `windowsystem` off, `gfxinfo` says "Unmanaged". `inst`
warns that the hardware has changed.

**Cause.** inst installs the files that fit the machine it runs on. The X
server, `/usr/gfx` and parts of `eoe` and the desktop come in one version per
board.

**Steps**, on the running system as root:

1. Give it the CDs. The Onyx 3000 takes no CD-ROM, but a CD image is a disk
   with a volume header: attach a copy of each as an `hdd` on the loop and
   `mount -t efs -r /dev/dsk/dks0dNs7 /cdN`. Use copies: an `hdd` with
   `overlay = true` writes its overlay file beside the image.
2. `inst`, then `open /cdN/dist` for each. The first overlay CD asks for the
   stream; answer before typing the next command. `done` at "Install software
   from".
3. `keep *`, `install fresh` (selects what `list stale` shows: 18 subsystems
   here, 46 MB), `go`, `quit`.
4. `cp /var/X11/xdm/Xservers.N /var/X11/xdm/Xservers`: the file from the
   headless install is empty, and inst leaves it alone as changed.
5. `chkconfig windowsystem on`, and for a session `echo root > /etc/autologin;
   touch /etc/autologin.on`. Restart.

After that the 4Dwm desktop came up, with `Xsgi` on the pipe.

**From one board to another** (InfiniteReality to a V12, 2027-01-02): do it from the CD's
miniroot, not on the running system. Running, IRIX does not know a board it has no driver for,
so `inst` picks files for no board at all and removes the X server; and `set live_install on`
replaces `libc` under the running system, which is the end of it. The miniroot's kernel knows
every board: `admin hardware` shows `GFXBOARD=ODYSSEY`. `install fresh` selected two
subsystems there; name the eighteen of the first pass (`x_eoe.sw.Server`, `eoe.sw.gfx`,
`eoe.sw.base` and the rest of `list stale`'s) yourself.
