/*
 * aatest: measure a board's antialiased-line coverage.
 *
 * Draws white GL_LINE_SMOOTH lines on black with blending
 * (SRC_ALPHA, ZERO) and dithering off, so each pixel's red value is the
 * coverage the board gave it. A 256x256 window holds 8 x 16 cells of 32x16
 * pixels: column c has slope (c + 0.5) / 8, row r starts r/16 + 1/32 of a
 * pixel above a pixel centre. Lines run 20 pixels along the major axis.
 *
 *   aatest OUT.ppm [--ymajor] [--neg] [--ends] [--width W]
 *     --ymajor  y-major lines (the cell's axes swapped)
 *     --neg     negative slopes
 *     --ends    slope 0.5/8, every row the same minor offset, the start's
 *               major coordinate moving by r/16 instead (endpoint coverage)
 *     --width W glLineWidth(W) (default 1)
 * Prints one "LINE cell x0 y0 x1 y1" line per line in window coordinates
 * (GL, origin bottom left), then writes the window as a binary PPM, top
 * row first.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <X11/Xlib.h>
#include <GL/gl.h>
#include <GL/glx.h>

static Bool mapped(Display *d, XEvent *e, char *arg)
{
    return e->type == MapNotify && e->xmap.window == (Window)arg;
}

int main(int argc, char **argv)
{
    static int attrs[] = { GLX_RGBA, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, None };
    enum { W = 256, H = 256 };
    static unsigned char px[W * H * 3];
    int ymajor = 0, neg = 0, ends = 0, i, c, r, y;
    float width = 1;
    const char *out = 0;
    Display *dpy;
    XVisualInfo *vi;
    GLXContext ctx;
    XSetWindowAttributes swa;
    Window win;
    XEvent ev;
    FILE *f;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ymajor")) ymajor = 1;
        else if (!strcmp(argv[i], "--neg")) neg = 1;
        else if (!strcmp(argv[i], "--ends")) ends = 1;
        else if (!strcmp(argv[i], "--width") && i + 1 < argc) width = (float)atof(argv[++i]);
        else if (!out) out = argv[i];
        else { fprintf(stderr, "usage: aatest OUT.ppm [--ymajor] [--neg] [--ends] [--width W]\n"); return 2; }
    }
    if (!out) { fprintf(stderr, "usage: aatest OUT.ppm [--ymajor] [--neg] [--ends] [--width W]\n"); return 2; }
    dpy = XOpenDisplay(0);
    if (!dpy) { fprintf(stderr, "aatest: no display\n"); return 1; }
    vi = glXChooseVisual(dpy, DefaultScreen(dpy), attrs);
    if (!vi) { fprintf(stderr, "aatest: no RGB8 visual\n"); return 1; }
    ctx = glXCreateContext(dpy, vi, 0, True);
    swa.colormap = XCreateColormap(dpy, RootWindow(dpy, vi->screen), vi->visual, AllocNone);
    swa.border_pixel = 0;
    swa.event_mask = StructureNotifyMask;
    win = XCreateWindow(dpy, RootWindow(dpy, vi->screen), 0, 0, W, H, 0, vi->depth, InputOutput,
                        vi->visual, CWBorderPixel | CWColormap | CWEventMask, &swa);
    XMapWindow(dpy, win);
    XIfEvent(dpy, &ev, mapped, (char *)win);
    glXMakeCurrent(dpy, win, ctx);

    glViewport(0, 0, W, H);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, W, 0, H, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glDisable(GL_DITHER);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_LINE_SMOOTH);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ZERO);
    glLineWidth(width);
    glColor4f(1, 1, 1, 1);

    for (c = 0; c < 8; c++) {
        for (r = 0; r < 16; r++) {
            /* Major axis a, minor axis b, in the cell's own frame. */
            double slope = ends ? 0.5 / 8 : (c + 0.5) / 8;
            double a0 = 4.5 + (ends ? r / 16.0 : 0), a1 = a0 + 20;
            double b0 = 3.5 + (ends ? 1 / 32.0 : r / 16.0 + 1 / 32.0), b1;
            double x0, y0, x1, y1;
            if (neg) { b0 += 10; slope = -slope; }
            b1 = b0 + slope * 20;
            if (ymajor) {
                /* Cells are 16 wide and 32 tall: 16 columns, 8 rows. */
                x0 = r * 16 + b0; y0 = c * 32 + a0; x1 = r * 16 + b1; y1 = c * 32 + a1;
            } else {
                x0 = c * 32 + a0; y0 = r * 16 + b0; x1 = c * 32 + a1; y1 = r * 16 + b1;
            }
            glBegin(GL_LINES);
            glVertex2d(x0, y0);
            glVertex2d(x1, y1);
            glEnd();
            printf("LINE %d %d %.6f %.6f %.6f %.6f\n", c, r, x0, y0, x1, y1);
        }
    }
    glFinish();
    glReadPixels(0, 0, W, H, GL_RGB, GL_UNSIGNED_BYTE, px);
    f = fopen(out, "wb");
    if (!f) { perror(out); return 1; }
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (y = H - 1; y >= 0; y--)
        fwrite(px + y * W * 3, 1, W * 3, f);
    fclose(f);
    return 0;
}
