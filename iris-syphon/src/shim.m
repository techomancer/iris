// The C interface iris-syphon's Rust side uses. A surface's first row is the
// picture's bottom one, as Syphon's OpenGL applications have it; the pictures
// passed here are top row first.

#import "SyphonServerBase.h"
#import "SyphonClientBase.h"
#import "SyphonServerDirectory.h"
#import "SyphonSubclassing.h"
#import <IOSurface/IOSurface.h>
#import <objc/runtime.h>

void *iris_syphon_server_new(const char *name)
{
    @autoreleasepool {
        SyphonServerBase *s = [[SyphonServerBase alloc] initWithName:@(name) options:nil];
        return s ? (void *)CFBridgingRetain(s) : NULL;
    }
}

void iris_syphon_server_free(void *p)
{
    @autoreleasepool {
        SyphonServerBase *s = CFBridgingRelease(p);
        [s stop];
    }
}

bool iris_syphon_server_has_clients(void *p)
{
    @autoreleasepool {
        return ((__bridge SyphonServerBase *)p).hasClients;
    }
}

// `pixels` are 0xAABBGGRR words, rows of `stride` of them. They are put in the
// surface's order first and copied in at one go: a client may read the
// surface at any moment, and sees two frames if it does so during the copy.
bool iris_syphon_server_publish(void *p, const uint32_t *pixels, size_t stride, size_t width, size_t height)
{
    @autoreleasepool {
        SyphonServerBase *s = (__bridge SyphonServerBase *)p;
        IOSurfaceRef surface = [s newSurfaceForWidth:width height:height options:nil];
        if (!surface) return false;
        static const char key;
        size_t row = IOSurfaceGetBytesPerRow(surface);
        NSMutableData *ready = objc_getAssociatedObject(s, &key);
        if (!ready) {
            ready = [NSMutableData data];
            objc_setAssociatedObject(s, &key, ready, OBJC_ASSOCIATION_RETAIN);
        }
        if (ready.length != row * height) ready.length = row * height;
        uint8_t *base = ready.mutableBytes;
        for (size_t y = 0; y < height; y++) {
            const uint32_t *from = pixels + y * stride;
            uint32_t *to = (uint32_t *)(base + (height - 1 - y) * row);
            for (size_t x = 0; x < width; x++) {
                uint32_t c = from[x];
                to[x] = 0xff000000 | (c & 0xff) << 16 | (c & 0xff00) | (c >> 16 & 0xff);
            }
        }
        bool ok = IOSurfaceLock(surface, 0, NULL) == kIOReturnSuccess;
        if (ok) {
            memcpy(IOSurfaceGetBaseAddress(surface), base, row * height);
            IOSurfaceUnlock(surface, 0, NULL);
            [s publish];
        }
        CFRelease(surface);
        return ok;
    }
}

static NSString *text(NSDictionary *d, NSString *key)
{
    id v = d[key];
    return [v isKindOfClass:[NSString class]] ? v : @"";
}

// The servers there are, a line each of "application/server".
char *iris_syphon_servers(void)
{
    @autoreleasepool {
        NSMutableArray *lines = [NSMutableArray array];
        for (NSDictionary *d in [SyphonServerDirectory sharedDirectory].servers)
            [lines addObject:[NSString stringWithFormat:@"%@/%@", text(d, SyphonServerDescriptionAppNameKey), text(d, SyphonServerDescriptionNameKey)]];
        return strdup([lines componentsJoinedByString:@"\n"].UTF8String ?: "");
    }
}

// The first server of `app` and `name`; an empty one is any.
void *iris_syphon_client_new(const char *app, const char *name)
{
    @autoreleasepool {
        NSDictionary *d = [[SyphonServerDirectory sharedDirectory] serversMatchingName:@(name) appName:@(app)].firstObject;
        if (!d) return NULL;
        SyphonClientBase *c = [[SyphonClientBase alloc] initWithServerDescription:d options:nil newFrameHandler:^(id client) {}];
        return c ? (void *)CFBridgingRetain(c) : NULL;
    }
}

void iris_syphon_client_free(void *p)
{
    @autoreleasepool {
        SyphonClientBase *c = CFBridgingRelease(p);
        [c stop];
    }
}

bool iris_syphon_client_valid(void *p)
{
    @autoreleasepool {
        return ((__bridge SyphonClientBase *)p).isValid;
    }
}

// The newest frame if it has not been taken: 0xAARRGGBB words in rows of
// `*width`. 0: none; 1: written; 2: `room` words are too few for the size
// now in `*width` and `*height`. Asking takes the frame, so the call after a
// 2 says `again`: a still picture has no newer one.
int iris_syphon_client_frame(void *p, uint32_t *out, size_t room, bool again, uint32_t *width, uint32_t *height)
{
    @autoreleasepool {
        SyphonClientBase *c = (__bridge SyphonClientBase *)p;
        if (!again && !c.hasNewFrame) return 0;
        IOSurfaceRef surface = [c newSurface];
        if (!surface) return 0;
        size_t w = IOSurfaceGetWidth(surface), h = IOSurfaceGetHeight(surface);
        *width = (uint32_t)w;
        *height = (uint32_t)h;
        int r = 0;
        if (IOSurfaceGetBytesPerElement(surface) != 4) {
            r = 0;
        } else if (w * h > room) {
            r = 2;
        } else if (IOSurfaceLock(surface, kIOSurfaceLockReadOnly, NULL) == kIOReturnSuccess) {
            const uint8_t *base = IOSurfaceGetBaseAddress(surface);
            size_t row = IOSurfaceGetBytesPerRow(surface);
            for (size_t y = 0; y < h; y++)
                memcpy(out + y * w, base + (h - 1 - y) * row, w * 4);
            IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, NULL);
            r = 1;
        }
        CFRelease(surface);
        return r;
    }
}
