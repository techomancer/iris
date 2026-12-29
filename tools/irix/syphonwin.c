/*
 * syphonwin: has IRIS publish one window as a Syphon source, for other
 * applications on the Mac to take.
 *
 *   syphonwin [-name NAME] [-id WINDOW] [-gateway ADDRESS] [-v]
 *
 * Without -id, click on the window. Runs until the window goes or it is
 * interrupted. IRIS needs `syphon = true` under [graphics]. What is
 * published is what the screen shows there, so keep the window uncovered.
 *
 *   cc -n32 -o syphonwin syphonwin.c -lX11
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/time.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/cursorfont.h>

#define PORT 5797
#define LOOKS 30        /* a second */

static volatile int stop = 0;
static int lost = 0;

static void on_signal(int sig)
{
    (void)sig;
    stop = 1;
}

/* The window went between two questions about it. */
static int on_error(Display *d, XErrorEvent *e)
{
    (void)d;
    (void)e;
    lost = 1;
    return 0;
}

/* The program's own window at or under `w`, which may be the window
   manager's frame around it: the one with WM_STATE. */
static Window client_of(Display *d, Window w)
{
    Atom state = XInternAtom(d, "WM_STATE", True), type = None;
    int format;
    unsigned long n, after;
    unsigned char *data = NULL;
    Window root, parent, *kids = NULL, found = None;
    unsigned int nkids = 0, i;

    if (state == None)
        return None;
    if (XGetWindowProperty(d, w, state, 0, 0, False, AnyPropertyType,
                           &type, &format, &n, &after, &data) == Success) {
        if (data)
            XFree((char *)data);
        if (type != None)
            return w;
    }
    if (XQueryTree(d, w, &root, &parent, &kids, &nkids)) {
        for (i = 0; i < nkids && found == None; i++)
            found = client_of(d, kids[i]);
        if (kids)
            XFree((char *)kids);
    }
    return found;
}

static Window click(Display *d)
{
    Window root = DefaultRootWindow(d), w = None, c;
    Cursor cross = XCreateFontCursor(d, XC_crosshair);
    XEvent e;

    if (XGrabPointer(d, root, False, ButtonPressMask | ButtonReleaseMask, GrabModeSync,
                     GrabModeAsync, root, cross, CurrentTime) != GrabSuccess)
        return None;
    printf("Click on the window to publish.\n");
    fflush(stdout);
    do {
        XAllowEvents(d, SyncPointer, CurrentTime);
        XWindowEvent(d, root, ButtonPressMask | ButtonReleaseMask, &e);
        if (e.type == ButtonPress && w == None)
            w = e.xbutton.subwindow;
    } while (e.type != ButtonRelease || w == None);
    XUngrabPointer(d, CurrentTime);
    XFreeCursor(d, cross);
    XSync(d, False);
    c = client_of(d, w);
    return c != None ? c : w;
}

static void usage(void)
{
    fprintf(stderr, "usage: syphonwin [-name name] [-id window] [-gateway address] [-v]\n");
    exit(2);
}

int main(int argc, char **argv)
{
    Display *d;
    Window w = None, child, root;
    XWindowAttributes a;
    struct sockaddr_in to;
    struct timeval tv;
    fd_set in;
    const char *gateway = "192.168.0.1";
    char *name = NULL, title[101], now[64], was[64], msg[256], answer[256];
    int i, s, n, x, y, since = 0, silent = 0, heard = 0, verbose = 0, shown = 0;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-v"))
            verbose = 1;
        else if (i + 1 == argc)
            usage();
        else if (!strcmp(argv[i], "-name"))
            name = argv[++i];
        else if (!strcmp(argv[i], "-id"))
            w = (Window)strtoul(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "-gateway"))
            gateway = argv[++i];
        else
            usage();
    }
    d = XOpenDisplay(NULL);
    if (!d) {
        fprintf(stderr, "syphonwin: cannot open the display\n");
        return 1;
    }
    XSetErrorHandler(on_error);
    if (w == None)
        w = click(d);
    root = DefaultRootWindow(d);
    if (w == None || w == root) {
        fprintf(stderr, "syphonwin: no window there (the whole screen is the source \"Screen\")\n");
        return 1;
    }

    title[0] = 0;
    if (!name && XFetchName(d, w, &name) && !name)
        name = NULL;
    if (name)
        strncpy(title, name, sizeof title - 1);
    title[sizeof title - 1] = 0;

    memset(&to, 0, sizeof to);
    to.sin_family = AF_INET;
    to.sin_port = htons(PORT);
    to.sin_addr.s_addr = inet_addr(gateway);
    s = socket(AF_INET, SOCK_DGRAM, 0);
    if (s < 0) {
        perror("syphonwin: socket");
        return 1;
    }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGHUP, on_signal);

    was[0] = 0;
    while (!stop) {
        /* A window that is iconified has no place on the screen. */
        if (!XGetWindowAttributes(d, w, &a) || lost ||
            !XTranslateCoordinates(d, w, root, 0, 0, &x, &y, &child) || lost) {
            printf("syphonwin: the window is gone\n");
            break;
        }
        if (a.map_state == IsViewable) {
            sprintf(now, "%d %d %d %d", x, y, a.width, a.height);
            if (strcmp(now, was) || since >= LOOKS) {
                sprintf(msg, "window %lu %s %s", (unsigned long)w, now, title);
                sendto(s, msg, strlen(msg), 0, (struct sockaddr *)&to, sizeof to);
                if (verbose && strcmp(now, was))
                    printf("syphonwin: %s\n", msg);
                strcpy(was, now);
                since = 0;
                silent++;
            }
            shown = 1;
        } else if (shown) {
            sprintf(msg, "end %lu", (unsigned long)w);
            sendto(s, msg, strlen(msg), 0, (struct sockaddr *)&to, sizeof to);
            shown = 0;
            was[0] = 0;
        }
        since++;

        FD_ZERO(&in);
        FD_SET(s, &in);
        tv.tv_sec = 0;
        tv.tv_usec = 1000000 / LOOKS;
        if (select(s + 1, &in, NULL, NULL, &tv) > 0) {
            n = (int)recv(s, answer, sizeof answer - 1, 0);
            if (n > 0) {
                answer[n] = 0;
                silent = 0;
                if (strncmp(answer, "ok", 2)) {
                    fprintf(stderr, "syphonwin: IRIS says %s", answer);
                    break;
                }
                if (!heard)
                    printf("syphonwin: publishing \"%s\"; interrupt to stop\n", title[0] ? title : "the window");
                heard = 1;
                fflush(stdout);
            }
        }
        if (silent > 3) {
            fprintf(stderr, "syphonwin: no answer from IRIS at %s: is syphon = true under [graphics]?\n", gateway);
            silent = -30;
        }
    }
    sprintf(msg, "end %lu", (unsigned long)w);
    sendto(s, msg, strlen(msg), 0, (struct sockaddr *)&to, sizeof to);
    return 0;
}
