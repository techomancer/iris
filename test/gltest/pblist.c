/* pblist: every pbuffer fbconfig with 8-bit colour and depth, its planes, and whether a pbuffer of W x H can be made of it. */
#include <stdio.h>
#include <stdlib.h>
#include <X11/Xlib.h>
#include <GL/gl.h>
#include <GL/glx.h>
#ifndef GLX_SAMPLES_SGIS
#define GLX_SAMPLES_SGIS 100001
#endif
static int x_error = 0;
static int note(Display *d, XErrorEvent *e) { (void)d; x_error = e->error_code; return 0; }
int main(int argc, char **argv)
{
    static int pattr[] = { GLX_RENDER_TYPE_SGIX, GLX_RGBA_BIT_SGIX, GLX_DRAWABLE_TYPE_SGIX, GLX_PBUFFER_BIT_SGIX,
                           GLX_X_RENDERABLE_SGIX, False, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, GLX_DEPTH_SIZE, 1, None };
    static int battr[] = { GLX_PRESERVED_CONTENTS_SGIX, True, None };
    static int names[] = { GLX_FBCONFIG_ID_SGIX, GLX_DOUBLEBUFFER, GLX_RED_SIZE, GLX_ALPHA_SIZE, GLX_DEPTH_SIZE, GLX_STENCIL_SIZE, GLX_ACCUM_RED_SIZE, GLX_SAMPLES_SGIS, GLX_AUX_BUFFERS, GLX_X_RENDERABLE_SGIX };
    Display *dpy = XOpenDisplay(NULL);
    GLXFBConfigSGIX *c;
    int n = 0, i, k, w = argc > 2 ? atoi(argv[1]) : 1024, h = argc > 2 ? atoi(argv[2]) : 576;
    if (dpy == NULL) return 200;
    c = glXChooseFBConfigSGIX(dpy, DefaultScreen(dpy), pattr, &n);
    XSetErrorHandler(note);
    printf("%d configs; id double red alpha depth stencil accum samples aux xrenderable -> pbuffer %dx%d\n", n, w, h);
    for (i = 0; i < n; i++) {
        GLXPbufferSGIX p;
        for (k = 0; k < 10; k++) { int v = -1; glXGetFBConfigAttribSGIX(dpy, c[i], names[k], &v); printf(k == 0 ? "0x%x" : " %d", v); }
        x_error = 0;
        p = glXCreateGLXPbufferSGIX(dpy, c[i], w, h, battr);
        XSync(dpy, False);
        printf(" -> %s (X error %d)\n", p != None && x_error == 0 ? "made" : "refused", x_error);
        if (p != None && x_error == 0) { glXDestroyGLXPbufferSGIX(dpy, p); XSync(dpy, False); }
    }
    return 0;
}
