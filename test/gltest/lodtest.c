/*
 * lodtest: measure how a board chooses and blends mip levels.
 *
 * A 64x64 RGBA texture whose level n is solid grey (255 >> n) is drawn
 * with orthographic projection on a quad sized so the texel-per-pixel ratio
 * along x and along y is known exactly. The centre pixel is read back and
 * printed with the ratios, so the level chosen (NEAREST filters) or the
 * blend between two levels (MIPMAP_LINEAR) can be read off as a function of
 * rho. Ratios run from 1/4 to 64 in steps of 2^(1/16) on each axis alone
 * and on both together.
 *
 *   lodtest [--min FILTER] [--mag FILTER] [--steps N] [--other R]
 *     FILTER: nearest linear nearest_mipmap_nearest linear_mipmap_nearest
 *             nearest_mipmap_linear linear_mipmap_linear
 *             (defaults nearest_mipmap_nearest, nearest)
 * --other R holds the axis not being swept at R texels per pixel instead
 * of 1 (axes 0 and 1 only), to see how a magnified or minified second
 * axis moves the level of detail. --offset D adds D to s and t (the map
 * repeats, so the picture is the same), to see whether the coordinates'
 * size moves it. --dither leaves dithering on (GL's default), to see
 * whether it moves the mip blend.
 * Output: "axis sx sy grey" per line, sx/sy the texels per pixel on each
 * axis.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <X11/Xlib.h>
#include <GL/gl.h>
#include <GL/glx.h>

static GLenum filter(const char *s)
{
    static const struct { const char *n; GLenum e; } t[] = {
        { "nearest", GL_NEAREST }, { "linear", GL_LINEAR },
        { "nearest_mipmap_nearest", GL_NEAREST_MIPMAP_NEAREST },
        { "linear_mipmap_nearest", GL_LINEAR_MIPMAP_NEAREST },
        { "nearest_mipmap_linear", GL_NEAREST_MIPMAP_LINEAR },
        { "linear_mipmap_linear", GL_LINEAR_MIPMAP_LINEAR },
    };
    int i;
    for (i = 0; i < (int)(sizeof t / sizeof t[0]); i++)
        if (!strcmp(s, t[i].n))
            return t[i].e;
    fprintf(stderr, "lodtest: unknown filter %s\n", s);
    exit(2);
}

static Bool mapped(Display *d, XEvent *e, char *arg)
{
    return e->type == MapNotify && e->xmap.window == (Window)arg;
}

int main(int argc, char **argv)
{
    static int attrs[] = { GLX_RGBA, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, None };
    GLenum minf = GL_NEAREST_MIPMAP_NEAREST, magf = GL_NEAREST;
    int steps = 16, W = 512, H = 512, i, lvl, axis;
    double other = 1.0, off = 0.0;
    int dither = 0;
    static unsigned char img[64 * 64 * 4];
    Display *dpy;
    XVisualInfo *vi;
    GLXContext ctx;
    XSetWindowAttributes swa;
    Window win;
    XEvent ev;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--min") && i + 1 < argc) minf = filter(argv[++i]);
        else if (!strcmp(argv[i], "--mag") && i + 1 < argc) magf = filter(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--other") && i + 1 < argc) other = atof(argv[++i]);
        else if (!strcmp(argv[i], "--offset") && i + 1 < argc) off = atof(argv[++i]);
        else if (!strcmp(argv[i], "--dither")) dither = 1;
        else { fprintf(stderr, "usage: lodtest [--min F] [--mag F] [--steps N] [--other R] [--offset D] [--dither]\n"); return 2; }
    }
    dpy = XOpenDisplay(0);
    if (!dpy) { fprintf(stderr, "lodtest: no display\n"); return 1; }
    vi = glXChooseVisual(dpy, DefaultScreen(dpy), attrs);
    if (!vi) { fprintf(stderr, "lodtest: no RGB8 visual\n"); return 1; }
    ctx = glXCreateContext(dpy, vi, 0, True);
    swa.colormap = XCreateColormap(dpy, RootWindow(dpy, vi->screen), vi->visual, AllocNone);
    swa.border_pixel = 0;
    swa.event_mask = StructureNotifyMask;
    win = XCreateWindow(dpy, RootWindow(dpy, vi->screen), 0, 0, W, H, 0, vi->depth, InputOutput,
                        vi->visual, CWBorderPixel | CWColormap | CWEventMask, &swa);
    XMapWindow(dpy, win);
    XIfEvent(dpy, &ev, mapped, (char *)win);
    glXMakeCurrent(dpy, win, ctx);

    for (lvl = 0; lvl <= 6; lvl++) {
        int n = 64 >> lvl, k;
        for (k = 0; k < n * n; k++) {
            img[4 * k] = img[4 * k + 1] = img[4 * k + 2] = (unsigned char)(255 >> lvl);
            img[4 * k + 3] = 255;
        }
        glTexImage2D(GL_TEXTURE_2D, lvl, GL_RGBA8_EXT, n, n, 0, GL_RGBA, GL_UNSIGNED_BYTE, img);
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, minf);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, magf);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glEnable(GL_TEXTURE_2D);
    if (!dither)
        glDisable(GL_DITHER);
    glViewport(0, 0, W, H);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, W, 0, H, -1, 1);
    glMatrixMode(GL_MODELVIEW);

    /* axis 0: x only (y at 1 texel a pixel), 1: y only, 2: both. */
    for (axis = 0; axis < 3; axis++) {
        for (i = -2 * steps; i <= 6 * steps; i++) {
            double r = pow(2.0, (double)i / steps);
            double sx = axis != 1 ? r : other, sy = axis != 0 ? r : other;
            /* A 32x32-pixel quad centred in the window; s and t span
             * 32 * ratio / 64 of the map around its middle. */
            double hs = 16.0 * sx / 64.0, ht = 16.0 * sy / 64.0;
            unsigned char px[4];
            glClearColor(1, 0, 1, 1);
            glClear(GL_COLOR_BUFFER_BIT);
            glBegin(GL_QUADS);
            glTexCoord2d(off + 0.5 - hs, off + 0.5 - ht); glVertex2i(W / 2 - 16, H / 2 - 16);
            glTexCoord2d(off + 0.5 + hs, off + 0.5 - ht); glVertex2i(W / 2 + 16, H / 2 - 16);
            glTexCoord2d(off + 0.5 + hs, off + 0.5 + ht); glVertex2i(W / 2 + 16, H / 2 + 16);
            glTexCoord2d(off + 0.5 - hs, off + 0.5 + ht); glVertex2i(W / 2 - 16, H / 2 + 16);
            glEnd();
            glFinish();
            glReadPixels(W / 2, H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
            printf("%d %.6f %.6f %d\n", axis, sx, sy, px[0]);
        }
    }
    return 0;
}
