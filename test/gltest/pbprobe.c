/*
 * pbprobe: the pbuffer path of a program that draws hidden and shows the result
 * in a window: a pbuffer chosen by 8-bit colour and depth, a context for it that
 * shares the window's, drawing and reading in the pbuffer, a copy of it into a
 * texture, and that texture drawn in the window by the window's context.
 * Usage: pbprobe [W H]   (default 1024 576)
 * Output: "PASS name" or "FAIL name: detail"; exit = failures.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <GL/gl.h>
#include <GL/glx.h>

static int fails = 0, x_error = 0;

static int note_x_error(Display *d, XErrorEvent *e)
{
    (void)d;
    x_error = e->error_code;
    return 0;
}

static void check(const char *name, GLenum buffer, int x, int y, int r, int g, int b)
{
    unsigned char p[4];
    GLenum e;

    glFinish();
    glReadBuffer(buffer);
    p[0] = p[1] = p[2] = p[3] = 77;
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p);
    e = glGetError();
    if (abs(p[0] - r) <= 8 && abs(p[1] - g) <= 8 && abs(p[2] - b) <= 8 && e == 0) printf("PASS %s\n", name);
    else {
        printf("FAIL %s: at %d,%d got %d,%d,%d want %d,%d,%d, GL error 0x%x\n", name, x, y, p[0], p[1], p[2], r, g, b, (unsigned)e);
        fails++;
    }
    fflush(stdout);
}

static void view(int w, int h)
{
    glViewport(0, 0, w, h);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, w, 0, h, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glDisable(GL_DEPTH_TEST);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
}

int main(int argc, char **argv)
{
    static int wattr[] = { GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, GLX_DEPTH_SIZE, 1, None };
    static int pattr[] = { GLX_RENDER_TYPE_SGIX, GLX_RGBA_BIT_SGIX, GLX_DRAWABLE_TYPE_SGIX, GLX_PBUFFER_BIT_SGIX,
                           GLX_X_RENDERABLE_SGIX, False, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8,
                           GLX_DEPTH_SIZE, 1, None };
    static int battr[] = { GLX_PRESERVED_CONTENTS_SGIX, True, None };
    Display *dpy = XOpenDisplay(NULL);
    XVisualInfo *vi;
    XSetWindowAttributes swa;
    Window win;
    GLXContext ctx, pctx;
    GLXFBConfigSGIX *c;
    GLXPbufferSGIX pbuf;
    GLenum target;
    GLuint tex;
    int n = 0, twice = 0, id = 0, depth = 0, w = 1024, h = 576, tw = 1024, th = 1024, round, k;

    if (argc > 2) { w = atoi(argv[1]); h = atoi(argv[2]); }
    if (dpy == NULL) return 200;
    vi = glXChooseVisual(dpy, DefaultScreen(dpy), wattr);
    if (vi == NULL) { printf("FAIL no window visual\n"); return 201; }
    swa.colormap = XCreateColormap(dpy, RootWindow(dpy, vi->screen), vi->visual, AllocNone);
    swa.border_pixel = 0;
    swa.override_redirect = True;
    win = XCreateWindow(dpy, RootWindow(dpy, vi->screen), 100, 100, 320, 180, 0, vi->depth, InputOutput, vi->visual,
                        CWColormap | CWBorderPixel | CWOverrideRedirect, &swa);
    XMapRaised(dpy, win);
    XSync(dpy, False);
    sleep(2);
    ctx = glXCreateContext(dpy, vi, NULL, True);
    if (ctx == NULL || !glXMakeCurrent(dpy, win, ctx)) { printf("FAIL no window context\n"); return 202; }
    printf("renderer %s\n", (const char *)glGetString(GL_RENDERER));
    c = glXChooseFBConfigSGIX(dpy, DefaultScreen(dpy), pattr, &n);
    if (c == NULL || n < 1) { printf("FAIL no pbuffer config with 8-bit colours and depth\n"); return 1; }
    /* The first config a pbuffer of this size can be made of: a board may offer some it has no room for. */
    XSetErrorHandler(note_x_error);
    pbuf = None;
    for (k = 0; k < n && pbuf == None; k++) {
        x_error = 0;
        pbuf = glXCreateGLXPbufferSGIX(dpy, c[k], w, h, battr);
        XSync(dpy, False);
        if (x_error != 0) pbuf = None;
        if (pbuf == None) printf("config %d of %d refused (X error %d)\n", k + 1, n, x_error);
    }
    if (pbuf == None) { printf("FAIL pbuffer %dx%d: no config of %d\n", w, h, n); return 1; }
    k--;
    glXGetFBConfigAttribSGIX(dpy, c[k], GLX_DOUBLEBUFFER, &twice);
    glXGetFBConfigAttribSGIX(dpy, c[k], GLX_FBCONFIG_ID_SGIX, &id);
    glXGetFBConfigAttribSGIX(dpy, c[k], GLX_DEPTH_SIZE, &depth);
    printf("%d configs; using number %d, 0x%x, %s, depth %d\n", n, k + 1, id, twice ? "double" : "single", depth);
    pctx = glXCreateContextWithConfigSGIX(dpy, c[k], GLX_RGBA_TYPE_SGIX, ctx, True);
    if (pctx == NULL) { printf("FAIL no context for the pbuffer\n"); return 1; }
    if (!glXMakeCurrent(dpy, pbuf, pctx)) { printf("FAIL pbuffer not made current\n"); return 1; }
    XSync(dpy, False);
    printf("PASS pbuffer %dx%d made and current (X error %d)\n", w, h, x_error);
    target = twice ? GL_BACK : GL_FRONT;
    while (tw / 2 >= w) tw /= 2;
    while (th / 2 >= h) th /= 2;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8_EXT, tw, th, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

    for (round = 0; round < 2; round++) {
        float g = round ? 0.0f : 1.0f, b = round ? 1.0f : 0.0f;
        int gi = round ? 0 : 255, bi = round ? 255 : 0;

        /* Draw in the pbuffer: red all over, a quad of this round's colour in the middle. */
        if (!glXMakeCurrent(dpy, pbuf, pctx)) { printf("FAIL pbuffer not made current, round %d\n", round); return 1; }
        glDrawBuffer(target);
        view(w, h);
        glClearColor(1, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glColor3f(0, g, b);
        glBegin(GL_QUADS);
        glVertex2f(w / 4.0f, h / 4.0f); glVertex2f(3 * w / 4.0f, h / 4.0f); glVertex2f(3 * w / 4.0f, 3 * h / 4.0f); glVertex2f(w / 4.0f, 3 * h / 4.0f);
        glEnd();
        check(round ? "pbuffer, second picture, middle" : "pbuffer, middle", target, w / 2, h / 2, 0, gi, bi);
        check(round ? "pbuffer, second picture, corner" : "pbuffer, corner", target, 5, 5, 255, 0, 0);
        check("pbuffer, far corner", target, w - 3, h - 3, 255, 0, 0);
        /* Keep it as a texture. */
        glReadBuffer(target);
        glBindTexture(GL_TEXTURE_2D, tex);
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
        glFinish();
        /* Show it in the window, with the window's own context. */
        if (!glXMakeCurrent(dpy, win, ctx)) { printf("FAIL window not made current\n"); return 1; }
        view(320, 180);
        glDrawBuffer(GL_BACK);
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glEnable(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
        glBegin(GL_QUADS);
        glTexCoord2f(0, 0); glVertex2f(0, 0);
        glTexCoord2f((float)w / tw, 0); glVertex2f(320, 0);
        glTexCoord2f((float)w / tw, (float)h / th); glVertex2f(320, 180);
        glTexCoord2f(0, (float)h / th); glVertex2f(0, 180);
        glEnd();
        glDisable(GL_TEXTURE_2D);
        check(round ? "window shows the second picture, middle" : "window shows the pbuffer's picture, middle", GL_BACK, 160, 90, 0, gi, bi);
        check("window shows the pbuffer's picture, corner", GL_BACK, 4, 4, 255, 0, 0);
        glXSwapBuffers(dpy, win);
    }
    glXMakeCurrent(dpy, win, ctx);
    glXDestroyGLXPbufferSGIX(dpy, pbuf);
    XSync(dpy, False);
    printf("%d failed\n", fails);
    return fails > 255 ? 255 : fails;
}
