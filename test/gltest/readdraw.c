/*
 * readdraw: directed, self-checking tests of reading from a drawable other
 * than the one drawn into (GLX_SGI_make_current_read).
 *
 * Two double-buffered windows, W (drawn into) and R (read from), side by
 * side so their origins differ, both with the same visual. Each case paints
 * known saturated colours into both buffers of each window (clear, swap,
 * clear), so every buffer's content is known, and swaps the windows a
 * different number of times so that R's front buffer sits sometimes in the
 * same bank as W's and sometimes in the other. Then, with W current for
 * drawing and R for reading:
 *
 *   glReadBuffer(GL_FRONT / GL_BACK) + glReadPixels must return R's front /
 *   back colour (never W's, never the other buffer);
 *   glCopyPixels from R's back buffer into W's back buffer must copy R's
 *   colour into W, and leave the rest of W alone.
 *
 * With -p, a pbuffer (GLX_SGIX_pbuffer) takes R's place, on the first
 * fbconfig that allows both windows and pbuffers (-v is ignored). With -s
 * the visual is single-buffered (front only). A double-buffered pbuffer
 * does not swap like a window on a real High IMPACT: GL_FRONT then reads
 * what was last cleared into GL_BACK, GL_BACK the round before's, so its
 * checks fail there by design; they record the board's behaviour.
 *
 * Output: one line per check, "PASS name" or "FAIL name: detail". Exit
 * status: the number of failed checks (capped at 255).
 *
 * Usage: readdraw [-v R,G,B] [-s] [-p] [-n ROUNDS] [--hold MS]
 *   -v R,G,B   colour bits to ask for (default 8,8,8; 4,4,4 is IMPACT's
 *              12-bit double-buffered visual)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <X11/X.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#define GLX_GLXEXT_PROTOTYPES
#include <GL/gl.h>
#include <GL/glx.h>

#define SZ 64

static Display *dpy;
static GLXContext ctx;
static int npass = 0, nfail = 0;
static int dbl = 1;

/* Saturated colours only: exact in every visual depth, untouched by
   dithering and by the DAC gamma (reads come from the framebuffer). */
static const unsigned char pal[8][3] = {
    { 255, 0, 0 }, { 0, 255, 0 }, { 0, 0, 255 }, { 255, 255, 0 },
    { 0, 255, 255 }, { 255, 0, 255 }, { 255, 255, 255 }, { 0, 0, 0 },
};

static void check(const char *name, const unsigned char *got, const unsigned char *want)
{
    if (got[0] == want[0] && got[1] == want[1] && got[2] == want[2]) {
        printf("PASS %s\n", name);
        npass++;
    } else {
        printf("FAIL %s: got %02x%02x%02x want %02x%02x%02x\n", name,
               got[0], got[1], got[2], want[0], want[1], want[2]);
        nfail++;
    }
    fflush(stdout);
}

static void clear_to(int c)
{
    glClearColor(pal[c][0] / 255.0f, pal[c][1] / 255.0f, pal[c][2] / 255.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
}

/* Paint a drawable: front colour f, back colour b (one swap). */
static void paint(GLXDrawable d, int f, int b)
{
    if (!glXMakeCurrent(dpy, d, ctx)) {
        fprintf(stderr, "glXMakeCurrent failed\n");
        exit(255);
    }
    if (dbl) {
        glDrawBuffer(GL_BACK);
        clear_to(f);
        glXSwapBuffers(dpy, d);
        clear_to(b);
    } else {
        glDrawBuffer(GL_FRONT);
        clear_to(f);
    }
    glFinish();
}

static void read_px(GLenum buf, int x, int y, unsigned char *out)
{
    unsigned char px[4];
    px[0] = px[1] = px[2] = 0x5A;
    glReadBuffer(buf);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(x, y, 1, 1, GL_RGB, GL_UNSIGNED_BYTE, px);
    out[0] = px[0]; out[1] = px[1]; out[2] = px[2];
}

static Bool wait_map(Display *d, XEvent *e, char *arg)
{
    (void)d;
    return e->type == MapNotify && e->xmap.window == *(Window *)arg;
}

/* The first RGBA visual with exactly these colour sizes and buffering
   (glXChooseVisual would take the deepest one at least as large). */
static XVisualInfo *exact_visual(const int *bits)
{
    XVisualInfo tmpl, *all, *vi = NULL;
    int n, i, v;
    tmpl.screen = DefaultScreen(dpy);
    all = XGetVisualInfo(dpy, VisualScreenMask, &tmpl, &n);
    for (i = 0; all && i < n && !vi; i++) {
        int ok = 1;
        glXGetConfig(dpy, &all[i], GLX_USE_GL, &v); ok = ok && v;
        glXGetConfig(dpy, &all[i], GLX_RGBA, &v); ok = ok && v;
        glXGetConfig(dpy, &all[i], GLX_STEREO, &v); ok = ok && !v;
        glXGetConfig(dpy, &all[i], GLX_LEVEL, &v); ok = ok && v == 0;
        glXGetConfig(dpy, &all[i], GLX_DOUBLEBUFFER, &v); ok = ok && !v == !dbl;
        glXGetConfig(dpy, &all[i], GLX_RED_SIZE, &v); ok = ok && v == bits[0];
        glXGetConfig(dpy, &all[i], GLX_GREEN_SIZE, &v); ok = ok && v == bits[1];
        glXGetConfig(dpy, &all[i], GLX_BLUE_SIZE, &v); ok = ok && v == bits[2];
        if (ok) {
            vi = (XVisualInfo *)malloc(sizeof *vi);
            *vi = all[i];
        }
    }
    if (all)
        XFree(all);
    return vi;
}

static Window make_window(XVisualInfo *vi, int x, int y)
{
    XSetWindowAttributes swa;
    Window w;
    XEvent ev;
    swa.colormap = XCreateColormap(dpy, RootWindow(dpy, vi->screen), vi->visual, AllocNone);
    swa.border_pixel = 0;
    swa.override_redirect = True;
    swa.event_mask = StructureNotifyMask;
    w = XCreateWindow(dpy, RootWindow(dpy, vi->screen), x, y, SZ, SZ, 0, vi->depth,
                      InputOutput, vi->visual,
                      CWColormap | CWBorderPixel | CWOverrideRedirect | CWEventMask, &swa);
    XMapRaised(dpy, w);
    XIfEvent(dpy, &ev, wait_map, (char *)&w);
    return w;
}

int main(int argc, char **argv)
{
    int bits[3] = { 8, 8, 8 };
    int use_pbuffer = 0, rounds = 4, hold = 0, i;
    int attr[32], n = 0;
    XVisualInfo *vi = NULL;
    GLXDrawable wdraw, rdraw;
    Window wwin;
    char name[128];
    unsigned char got[3];
#ifdef GLX_SGIX_pbuffer
    GLXFBConfigSGIX *cfgs = NULL;
    int ncfg = 0;
#endif

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-v") && i + 1 < argc) {
            if (sscanf(argv[++i], "%d,%d,%d", &bits[0], &bits[1], &bits[2]) != 3) {
                fprintf(stderr, "-v wants R,G,B\n");
                return 255;
            }
        } else if (!strcmp(argv[i], "-s")) {
            dbl = 0;
        } else if (!strcmp(argv[i], "-p")) {
            use_pbuffer = 1;
        } else if (!strcmp(argv[i], "-n") && i + 1 < argc) {
            rounds = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--hold") && i + 1 < argc) {
            hold = atoi(argv[++i]);
        } else {
            fprintf(stderr, "usage: readdraw [-v R,G,B] [-s] [-p] [-n ROUNDS] [--hold MS]\n");
            return 255;
        }
    }

    dpy = XOpenDisplay(NULL);
    if (!dpy) {
        fprintf(stderr, "cannot open display\n");
        return 255;
    }

    if (use_pbuffer) {
#ifdef GLX_SGIX_pbuffer
        /* The pbuffer-capable configs (on IMPACT: 12-bit ones only), the
           first with this buffering and no depth buffer. */
        int k, best = -1;
        attr[n++] = GLX_DRAWABLE_TYPE_SGIX; attr[n++] = GLX_PBUFFER_BIT_SGIX;
        attr[n++] = None;
        cfgs = glXChooseFBConfigSGIX(dpy, DefaultScreen(dpy), attr, &ncfg);
        for (k = 0; cfgs && k < ncfg; k++) {
            int dt = 0, rt = 0, db = 0, z = 0;
            glXGetFBConfigAttribSGIX(dpy, cfgs[k], GLX_DRAWABLE_TYPE_SGIX, &dt);
            glXGetFBConfigAttribSGIX(dpy, cfgs[k], GLX_RENDER_TYPE_SGIX, &rt);
            glXGetFBConfigAttribSGIX(dpy, cfgs[k], GLX_DOUBLEBUFFER, &db);
            glXGetFBConfigAttribSGIX(dpy, cfgs[k], GLX_DEPTH_SIZE, &z);
            if ((dt & GLX_WINDOW_BIT_SGIX) && (dt & GLX_PBUFFER_BIT_SGIX) && (rt & GLX_RGBA_BIT_SGIX)
                && !db == !dbl && (best < 0 || z == 0))
                best = k;
        }
        if (best < 0) {
            fprintf(stderr, "no RGBA fbconfig for windows and pbuffers, %s\n", dbl ? "double" : "single");
            return 255;
        }
        if (best) {
            GLXFBConfigSGIX t = cfgs[0];
            cfgs[0] = cfgs[best];
            cfgs[best] = t;
        }
        {
            int id = 0;
            glXGetFBConfigAttribSGIX(dpy, cfgs[0], GLX_FBCONFIG_ID_SGIX, &id);
            printf("fbconfig 0x%x\n", id);
        }
        vi = glXGetVisualFromFBConfigSGIX(dpy, cfgs[0]);
        ctx = glXCreateContextWithConfigSGIX(dpy, cfgs[0], GLX_RGBA_TYPE_SGIX, NULL, True);
#else
        fprintf(stderr, "built without GLX_SGIX_pbuffer\n");
        return 255;
#endif
    } else {
        vi = exact_visual(bits);
        if (vi)
            ctx = glXCreateContext(dpy, vi, NULL, True);
    }
    if (!vi || !ctx) {
        fprintf(stderr, "no visual or context for %d,%d,%d%s\n", bits[0], bits[1], bits[2],
                dbl ? " double" : " single");
        return 255;
    }
    {
        int r, g, b, a, aux;
        glXGetConfig(dpy, vi, GLX_RED_SIZE, &r);
        glXGetConfig(dpy, vi, GLX_GREEN_SIZE, &g);
        glXGetConfig(dpy, vi, GLX_BLUE_SIZE, &b);
        glXGetConfig(dpy, vi, GLX_ALPHA_SIZE, &a);
        glXGetConfig(dpy, vi, GLX_AUX_BUFFERS, &aux);
        printf("visual 0x%lx depth %d, rgba %d,%d,%d,%d aux %d, %s%s\n", (unsigned long)vi->visualid,
               vi->depth, r, g, b, a, aux, dbl ? "double-buffered" : "single-buffered",
               use_pbuffer ? ", pbuffer read drawable" : "");
        fflush(stdout);
    }

    wwin = make_window(vi, 100, 100);
    wdraw = wwin;
    if (use_pbuffer) {
#ifdef GLX_SGIX_pbuffer
        int pattr[3];
        pattr[0] = GLX_PRESERVED_CONTENTS_SGIX; pattr[1] = True; pattr[2] = None;
        rdraw = glXCreateGLXPbufferSGIX(dpy, cfgs[0], SZ, SZ, pattr);
        if (!rdraw) {
            fprintf(stderr, "glXCreateGLXPbufferSGIX failed\n");
            return 255;
        }
#endif
    } else {
        rdraw = make_window(vi, 100 + SZ + 37, 100 + 21);
    }
    XSync(dpy, False);
    sleep(1);

    for (i = 0; i < rounds; i++) {
        /* Colours differ per round so a stale buffer cannot pass. */
        int rf = i % 8, rb = (i + 3) % 8, wf = (i + 5) % 8, wb = (i + 6) % 8;
        int swaps_w = i & 1;
        GLenum bufs[2];
        int nb = dbl ? 2 : 1, k;
        bufs[0] = GL_FRONT; bufs[1] = GL_BACK;

        paint(rdraw, rf, rb);
        /* W gets one paint every round and an extra one on odd rounds, so
           its bank phase against R's changes from round to round. */
        paint(wdraw, wf, wb);
        if (swaps_w)
            paint(wdraw, wf, wb);

        if (!glXMakeCurrentReadSGI(dpy, wdraw, rdraw, ctx)) {
            printf("FAIL round %d: glXMakeCurrentReadSGI refused\n", i);
            nfail++;
            continue;
        }
        if (glXGetCurrentReadDrawableSGI() != rdraw) {
            printf("FAIL round %d: current read drawable is not R\n", i);
            nfail++;
        }
        for (k = 0; k < nb; k++) {
            int want = k == 0 ? rf : rb;
            sprintf(name, "round%d/read/%s/centre", i, k == 0 ? "front" : "back");
            read_px(bufs[k], SZ / 2, SZ / 2, got);
            check(name, got, pal[want]);
            sprintf(name, "round%d/read/%s/corner", i, k == 0 ? "front" : "back");
            read_px(bufs[k], SZ - 1, 0, got);
            check(name, got, pal[want]);
        }

        /* Copy R's last buffer (back, or front when single-buffered) into
           W's drawn buffer at (8, 8), 16x16. */
        glReadBuffer(bufs[nb - 1]);
        glDrawBuffer(bufs[nb - 1]);
        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        glOrtho(0, SZ, 0, SZ, -1, 1);
        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();
        glDisable(GL_DITHER);
        glRasterPos2i(8, 8);
        glCopyPixels(40, 40, 16, 16, GL_COLOR);
        glFinish();

        /* Look at W alone: the copy landed, and the rest is untouched. */
        glXMakeCurrent(dpy, wdraw, ctx);
        sprintf(name, "round%d/copy/inside", i);
        read_px(bufs[nb - 1], 16, 16, got);
        check(name, got, pal[nb == 2 ? rb : rf]);
        sprintf(name, "round%d/copy/outside", i);
        read_px(bufs[nb - 1], 40, 40, got);
        check(name, got, pal[nb == 2 ? wb : wf]);
        if (nb == 2) {
            sprintf(name, "round%d/copy/other-buffer", i);
            read_px(GL_FRONT, 16, 16, got);
            check(name, got, pal[wf]);
        }
        /* And W itself is still readable with no read drawable named. */
        sprintf(name, "round%d/self/front", i);
        read_px(GL_FRONT, SZ / 2, SZ / 2, got);
        check(name, got, pal[wf]);
    }

    if (hold > 0)
        usleep(hold * 1000);
    printf("%d passed, %d failed\n", npass, nfail);
    glXMakeCurrent(dpy, None, NULL);
    glXDestroyContext(dpy, ctx);
    XCloseDisplay(dpy);
    return nfail > 255 ? 255 : nfail;
}
