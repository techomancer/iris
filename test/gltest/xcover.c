/*
 * xcover: cover part of the screen with a grid of small solid windows, so
 * that windows underneath have a visible region of many rectangles (more
 * than a board's screen masks hold: the O2 then clips with its clip-ID
 * plane).
 *
 *   xcover HOLD_MS X Y W H SIZE PITCH
 * maps override-redirect windows of SIZE x SIZE pixels every PITCH pixels
 * across the rectangle (X, Y, W, H) of the screen, black, keeps them up for
 * HOLD_MS milliseconds and exits. Prints "covered N" once they are mapped.
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <X11/Xlib.h>

int main(int argc, char **argv)
{
    Display *dpy;
    XSetWindowAttributes a;
    int hold, x0, y0, w, h, size, pitch, x, y, n = 0;
    if (argc != 8) {
        fprintf(stderr, "usage: xcover HOLD_MS X Y W H SIZE PITCH\n");
        return 2;
    }
    hold = atoi(argv[1]); x0 = atoi(argv[2]); y0 = atoi(argv[3]);
    w = atoi(argv[4]); h = atoi(argv[5]); size = atoi(argv[6]); pitch = atoi(argv[7]);
    dpy = XOpenDisplay(0);
    if (!dpy) { fprintf(stderr, "xcover: no display\n"); return 1; }
    a.override_redirect = True;
    a.background_pixel = BlackPixel(dpy, DefaultScreen(dpy));
    for (y = y0; y + size <= y0 + h; y += pitch)
        for (x = x0; x + size <= x0 + w; x += pitch) {
            Window win = XCreateWindow(dpy, DefaultRootWindow(dpy), x, y, size, size, 0,
                                       CopyFromParent, InputOutput, CopyFromParent,
                                       CWOverrideRedirect | CWBackPixel, &a);
            XMapRaised(dpy, win);
            n++;
        }
    XSync(dpy, False);
    printf("covered %d\n", n);
    fflush(stdout);
    while (hold > 0) { usleep((hold > 100 ? 100 : hold) * 1000); hold -= 100; }
    return 0;
}
