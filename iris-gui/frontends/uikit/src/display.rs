//! The guest's screen: a `CAMetalLayer`-backed view fed by the frame sink's
//! damaged bands, drawn as one textured quad fitted to the view, and the
//! view's input.
//!
//! The pointer works as Follow mode does on the Mac: wherever a finger, the
//! trackpad or a mouse is, the guest's pointer is steered there. A finger
//! moves the pointer when it lands and holds the left button only once it
//! moves, so a tap is a click and a drag is a drag, and the two- and
//! three-finger taps (right and middle button) do not press the left one
//! first. A trackpad or mouse click presses its own button at once.
//!
//! Two fingers pinching zoom the picture in, up to two points a guest pixel,
//! which is what makes an Indy's 1280 x 1024 readable on an iPhone. While it
//! is zoomed in, two fingers dragged (or a trackpad's scrolling) move it
//! about and do not turn the guest's wheel; pinching back out fits it again.
//!
//! The view is the first responder while the screen shows, so a hardware
//! keyboard's keys arrive here as presses and go to the guest as physical
//! keys. [`KeyInputView`] is the on-screen keyboard's way in.

use std::cell::{Cell, RefCell};
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, NSObject, NSObjectProtocol, ProtocolObject};
use objc2_ui_kit::{UIPointerInteraction, UIPointerInteractionDelegate, UIPointerRegion, UIPointerStyle};
use objc2::{define_class, msg_send, ClassType, DefinedClass, MainThreadMarker, MainThreadOnly};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::{NSSet, NSString};
use objc2_metal::{
    MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLDrawable, MTLLibrary, MTLLoadAction, MTLOrigin, MTLPixelFormat, MTLPrimitiveType, MTLRegion,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
    MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerState, MTLSize, MTLStoreAction, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage, MTLViewport,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use objc2_ui_kit::{
    UIColor, UIEvent, UIEventButtonMask, UIGestureRecognizer, UIGestureRecognizerDelegate, UIGestureRecognizerState, UIHoverGestureRecognizer,
    UIKeyInput, UIPress, UIPressesEvent, UIResponder, UITapGestureRecognizer, UITextAutocapitalizationType,
    UITextAutocorrectionType, UITextInputTraits, UITextSpellCheckingType, UITouch, UITouchType, UIView,
};
use iris_gui_core::controller::display::{DisplayAction, FrameSink, GuestKey, Sizing};

use crate::keys;

const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; float2 uv; };
vertex V vs(uint id [[vertex_id]]) {
    float2 p = float2((id & 1) ? 1.0 : -1.0, (id & 2) ? -1.0 : 1.0);
    V v; v.pos = float4(p, 0.0, 1.0); v.uv = float2((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5); return v;
}
fragment float4 fs(V v [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    return float4(t.sample(s, v.uv).rgb, 1.0);
}
"#;

/// Guest mouse buttons, as `DisplayAction::PointerAt` takes them.
const LEFT: u8 = 0x01;
const RIGHT: u8 = 0x02;
const MIDDLE: u8 = 0x04;

/// The Metal objects the view draws with.
struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    nearest: Retained<ProtocolObject<dyn MTLSamplerState>>,
    linear: Retained<ProtocolObject<dyn MTLSamplerState>>,
}

fn gpu() -> Option<Gpu> {
    let device = MTLCreateSystemDefaultDevice()?;
    let queue = device.newCommandQueue()?;
    let lib = device.newLibraryWithSource_options_error(&NSString::from_str(SHADER), None).ok()?;
    let vs = lib.newFunctionWithName(&NSString::from_str("vs"))?;
    let fs = lib.newFunctionWithName(&NSString::from_str("fs"))?;
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&vs));
    desc.setFragmentFunction(Some(&fs));
    // SAFETY: index 0 always exists on a pipeline descriptor.
    unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    let pipeline = device.newRenderPipelineStateWithDescriptor_error(&desc).ok()?;
    let sampler = |f: MTLSamplerMinMagFilter| {
        let d = MTLSamplerDescriptor::new();
        d.setMinFilter(f);
        d.setMagFilter(f);
        device.newSamplerStateWithDescriptor(&d)
    };
    let nearest = sampler(MTLSamplerMinMagFilter::Nearest)?;
    let linear = sampler(MTLSamplerMinMagFilter::Linear)?;
    Some(Gpu { device, queue, pipeline, nearest, linear })
}

/// What one finger, or one press of a trackpad or mouse, is doing.
#[derive(Clone, Copy)]
struct Touch {
    /// The guest button it holds or will hold.
    button: u8,
    /// Whether that button is down in the guest yet.
    pressed: bool,
}

type Texture = (Retained<ProtocolObject<dyn MTLTexture>>, usize, usize);

/// The gap between two heads, in points.
const HEAD_GAP: f32 = 8.0;

/// How far a pinch zooms in: this many points to a guest pixel.
const ZOOM_POINTS_PER_PIXEL: f32 = 2.0;

/// Where a picture of length `len` starting at `start`, zoomed by `z` and
/// moved by `o`, may sit along a view of length `view`: centred when it is
/// shorter than the view, and otherwise covering it from end to end.
/// Returns the `o` that puts it there.
fn clamp_axis(o: f32, z: f32, start: f32, len: f32, view: f32) -> f32 {
    let shown = z * len;
    if shown <= view {
        (view - shown) / 2.0 - z * start
    } else {
        o.clamp(view - z * (start + len), -z * start)
    }
}

pub struct State {
    gpu: Option<Gpu>,
    /// Each head's picture: head 0, and head 1 with a second Newport.
    textures: [RefCell<Option<Texture>>; 2],
    /// How many heads to draw, side by side.
    heads: Cell<usize>,
    /// How the picture is sized, and a forced filter (`None`: sharp at whole
    /// multiples, smooth between).
    sizing: Cell<(Sizing, Option<bool>)>,
    /// Text shown while there is no picture (powered off, starting).
    overlay: RefCell<Option<Retained<objc2_ui_kit::UILabel>>>,
    /// The pointer interaction's delegate, which it holds weakly.
    hider: RefCell<Option<Retained<PointerHider>>>,
    /// The guest pixel the pointer was last put on, for the wheel.
    at: Cell<(i32, i32)>,
    touch: Cell<Option<Touch>>,
    /// The pinch zoom (1.0: as `picture_rect` lays it out) and, when zoomed
    /// in, how far the zoomed layout is moved, in points: a layout point `p`
    /// is drawn at `zoom * p + pan`.
    zoom: Cell<f32>,
    pan: Cell<(f32, f32)>,
    /// Frames taken, and the lit (not black) pixels in the last band, for
    /// the test script's `log`.
    frames: Cell<(u64, usize)>,
}

define_class!(
    #[unsafe(super(UIView, UIResponder))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISDisplayView"]
    #[ivars = State]
    pub struct DisplayView;

    unsafe impl NSObjectProtocol for DisplayView {}

    impl DisplayView {
        #[unsafe(method(layerClass))]
        fn layer_class() -> &'static AnyClass {
            CAMetalLayer::class()
        }

        #[unsafe(method(canBecomeFirstResponder))]
        fn can_become_first_responder(&self) -> bool {
            true
        }

        #[unsafe(method(layoutSubviews))]
        fn layout_subviews(&self) {
            // SAFETY: UIView's own method.
            let _: () = unsafe { msg_send![super(self), layoutSubviews] };
            // A view that draws through its own layer is at 1x unless told:
            // match the screen, or the picture is drawn at half its pixels
            // and stretched.
            let view: &UIView = self;
            // SAFETY: a plain getter on the view's own traits.
            let screen = unsafe { objc2_ui_kit::UITraitEnvironment::traitCollection(view).displayScale() };
            if screen > 0.0 && self.contentScaleFactor() != screen {
                self.setContentScaleFactor(screen);
            }
            let scale = self.contentScaleFactor();
            let b = self.bounds().size;
            let layer = self.metal();
            layer.setContentsScale(scale);
            layer.setDrawableSize(CGSize::new((b.width * scale).max(1.0), (b.height * scale).max(1.0)));
            // A turned or resized view: keep the zoomed picture inside it.
            self.set_zoom(self.ivars().zoom.get(), self.ivars().pan.get());
            self.draw();
        }

        #[unsafe(method(touchesBegan:withEvent:))]
        fn touches_began(&self, touches: &NSSet<UITouch>, event: Option<&UIEvent>) {
            let Some(t) = touches.anyObject() else { return };
            let Some((x, y)) = self.guest_at(&t) else { return };
            let indirect = t.r#type() == UITouchType::IndirectPointer;
            let mask = event.map(|e| e.buttonMask()).unwrap_or(UIEventButtonMask::empty());
            let button = if mask.contains(UIEventButtonMask::Secondary) { RIGHT } else { LEFT };
            // Put the pointer there first, so the press lands where it was made.
            send_at(x, y, 0);
            if indirect {
                send_at(x, y, button);
            }
            self.ivars().touch.set(Some(Touch { button, pressed: indirect }));
            self.becomeFirstResponder();
        }

        #[unsafe(method(touchesMoved:withEvent:))]
        fn touches_moved(&self, touches: &NSSet<UITouch>, _event: Option<&UIEvent>) {
            let (Some(t), Some(mut touch)) = (touches.anyObject(), self.ivars().touch.get()) else { return };
            let Some((x, y)) = self.guest_at(&t) else { return };
            touch.pressed = true;
            self.ivars().touch.set(Some(touch));
            send_at(x, y, touch.button);
        }

        #[unsafe(method(touchesEnded:withEvent:))]
        fn touches_ended(&self, touches: &NSSet<UITouch>, _event: Option<&UIEvent>) {
            let (Some(t), Some(touch)) = (touches.anyObject(), self.ivars().touch.take()) else { return };
            let Some((x, y)) = self.guest_at(&t) else { return };
            // A finger that never moved was a tap: click now.
            if !touch.pressed {
                send_at(x, y, touch.button);
            }
            send_at(x, y, 0);
        }

        /// A gesture (a two- or three-finger tap) took the finger: let go of
        /// what it held, and click nothing.
        #[unsafe(method(touchesCancelled:withEvent:))]
        fn touches_cancelled(&self, touches: &NSSet<UITouch>, _event: Option<&UIEvent>) {
            let (Some(t), Some(touch)) = (touches.anyObject(), self.ivars().touch.take()) else { return };
            if touch.pressed {
                if let Some((x, y)) = self.guest_at(&t) {
                    send_at(x, y, 0);
                }
            }
        }

        #[unsafe(method(pressesBegan:withEvent:))]
        fn presses_began(&self, presses: &NSSet<UIPress>, event: Option<&UIPressesEvent>) {
            if !self.presses(presses, true) {
                // SAFETY: UIResponder's own method, with what it was given.
                let _: () = unsafe { msg_send![super(self), pressesBegan: presses, withEvent: event] };
            }
        }

        #[unsafe(method(pressesEnded:withEvent:))]
        fn presses_ended(&self, presses: &NSSet<UIPress>, event: Option<&UIPressesEvent>) {
            if !self.presses(presses, false) {
                // SAFETY: as above.
                let _: () = unsafe { msg_send![super(self), pressesEnded: presses, withEvent: event] };
            }
        }

        #[unsafe(method(pressesCancelled:withEvent:))]
        fn presses_cancelled(&self, presses: &NSSet<UIPress>, event: Option<&UIPressesEvent>) {
            if !self.presses(presses, false) {
                // SAFETY: as above.
                let _: () = unsafe { msg_send![super(self), pressesCancelled: presses, withEvent: event] };
            }
        }

        #[unsafe(method(rightClick:))]
        fn right_click(&self, g: &UIGestureRecognizer) {
            self.click(g, RIGHT);
        }

        #[unsafe(method(middleClick:))]
        fn middle_click(&self, g: &UIGestureRecognizer) {
            self.click(g, MIDDLE);
        }

        /// Scrolling: the guest's wheel, where its pointer is; or, zoomed
        /// in, moving the picture about.
        #[unsafe(method(scroll:))]
        fn scroll(&self, g: &objc2_ui_kit::UIPanGestureRecognizer) {
            if !matches!(g.state(), UIGestureRecognizerState::Began | UIGestureRecognizerState::Changed) {
                return;
            }
            let t = g.translationInView(Some(self));
            g.setTranslation_inView(CGPoint::new(0.0, 0.0), Some(self));
            let zoom = self.ivars().zoom.get();
            if zoom > 1.0 {
                let (ox, oy) = self.ivars().pan.get();
                self.set_zoom(zoom, (ox + t.x as f32, oy + t.y as f32));
                self.draw();
                return;
            }
            let (x, y) = self.ivars().at.get();
            crate::app::display(DisplayAction::PointerAt { x, y, buttons: 0, wheel_lines: 0.0, wheel_points: -t.y as f32 });
        }

        /// Two fingers pinching: zoom about the point between them.
        #[unsafe(method(pinch:))]
        fn pinch(&self, g: &objc2_ui_kit::UIPinchGestureRecognizer) {
            if !matches!(g.state(), UIGestureRecognizerState::Began | UIGestureRecognizerState::Changed) {
                return;
            }
            let by = g.scale() as f32;
            g.setScale(1.0);
            let c = g.locationInView(Some(self));
            let old = self.ivars().zoom.get();
            let new = (old * by).clamp(1.0, self.max_zoom());
            // What was under the fingers stays under them.
            let (ox, oy) = self.ivars().pan.get();
            let k = new / old;
            self.set_zoom(new, (c.x as f32 - (c.x as f32 - ox) * k, c.y as f32 - (c.y as f32 - oy) * k));
            self.draw();
        }

        /// A trackpad or mouse moving with no button held.
        #[unsafe(method(hover:))]
        fn hover(&self, g: &UIGestureRecognizer) {
            if matches!(g.state(), UIGestureRecognizerState::Began | UIGestureRecognizerState::Changed) {
                if let Some((x, y)) = self.to_guest(g.locationInView(Some(self))) {
                    send_at(x, y, 0);
                }
            }
        }
    }

    /// The pinch and the two-finger drag work together: fingers that zoom
    /// also move the picture.
    unsafe impl UIGestureRecognizerDelegate for DisplayView {
        #[unsafe(method(gestureRecognizer:shouldRecognizeSimultaneouslyWithGestureRecognizer:))]
        fn simultaneously(&self, a: &UIGestureRecognizer, b: &UIGestureRecognizer) -> bool {
            let two_finger = |g: &UIGestureRecognizer| {
                g.downcast_ref::<objc2_ui_kit::UIPinchGestureRecognizer>().is_some()
                    || g.downcast_ref::<objc2_ui_kit::UIPanGestureRecognizer>().is_some()
            };
            two_finger(a) && two_finger(b)
        }
    }
);

/// Steer the guest's pointer to pixel `(x, y)` with `buttons` held.
fn send_at(x: i32, y: i32, buttons: u8) {
    crate::app::display(DisplayAction::PointerAt { x, y, buttons, wheel_lines: 0.0, wheel_points: 0.0 });
}

/// Send `key` down or up.
fn send_key(key: GuestKey, down: bool) {
    crate::app::display(DisplayAction::Key { key, down, repeat: false });
}

impl DisplayView {
    pub fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let state = State {
            gpu: gpu(),
            textures: [RefCell::new(None), RefCell::new(None)],
            heads: Cell::new(1),
            sizing: Cell::new((Sizing::Fit { integer_only: false }, None)),
            overlay: RefCell::new(None),
            at: Cell::new((0, 0)),
            hider: RefCell::new(None),
            touch: Cell::new(None),
            zoom: Cell::new(1.0),
            pan: Cell::new((0.0, 0.0)),
            frames: Cell::new((0, 0)),
        };
        let this = mtm.alloc::<DisplayView>().set_ivars(state);
        let frame = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(640.0, 512.0));
        // SAFETY: UIView's designated initialiser.
        let v: Retained<DisplayView> = unsafe { msg_send![super(this), initWithFrame: frame] };
        let layer = v.metal();
        if let Some(g) = &v.ivars().gpu {
            layer.setDevice(Some(&g.device));
        }
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        layer.setFramebufferOnly(true);
        v.setBackgroundColor(Some(&UIColor::blackColor()));
        v.setMultipleTouchEnabled(false);
        // SAFETY: each recognizer reports to the view, which outlives it.
        unsafe {
            for (fingers, action) in [(2, objc2::sel!(rightClick:)), (3, objc2::sel!(middleClick:))] {
                let tap = UITapGestureRecognizer::initWithTarget_action(mtm.alloc(), Some(&v), Some(action));
                tap.setNumberOfTouchesRequired(fingers);
                v.addGestureRecognizer(&tap);
            }
            let hover = UIHoverGestureRecognizer::initWithTarget_action(mtm.alloc(), Some(&v), Some(objc2::sel!(hover:)));
            v.addGestureRecognizer(&hover);
            // The wheel: a trackpad's or mouse's scrolling, or two fingers
            // dragged on the screen.
            let pan = objc2_ui_kit::UIPanGestureRecognizer::initWithTarget_action(mtm.alloc(), Some(&v), Some(objc2::sel!(scroll:)));
            pan.setAllowedScrollTypesMask(objc2_ui_kit::UIScrollTypeMask::All);
            pan.setMinimumNumberOfTouches(2);
            pan.setMaximumNumberOfTouches(2);
            pan.setDelegate(Some(ProtocolObject::from_ref(&*v)));
            v.addGestureRecognizer(&pan);
            let pinch = objc2_ui_kit::UIPinchGestureRecognizer::initWithTarget_action(mtm.alloc(), Some(&v), Some(objc2::sel!(pinch:)));
            pinch.setDelegate(Some(ProtocolObject::from_ref(&*v)));
            v.addGestureRecognizer(&pinch);
            let hider: Retained<PointerHider> = msg_send![super(mtm.alloc::<PointerHider>().set_ivars(())), init];
            let interaction = objc2_ui_kit::UIPointerInteraction::initWithDelegate(mtm.alloc(), Some(ProtocolObject::from_ref(&*hider)));
            v.addInteraction(ProtocolObject::from_ref(&*interaction));
            *v.ivars().hider.borrow_mut() = Some(hider);
        }
        v
    }

    fn metal(&self) -> Retained<CAMetalLayer> {
        // SAFETY: `layerClass` makes every layer of this view a CAMetalLayer.
        unsafe { Retained::cast_unchecked(self.layer()) }
    }

    fn click(&self, g: &UIGestureRecognizer, button: u8) {
        if g.state() != UIGestureRecognizerState::Ended {
            return;
        }
        if let Some((x, y)) = self.to_guest(g.locationInView(Some(self))) {
            send_at(x, y, 0);
            send_at(x, y, button);
            send_at(x, y, 0);
        }
    }

    /// Send hardware key presses to the guest; whether every one was a key
    /// it knows (the rest go up the responder chain).
    fn presses(&self, presses: &NSSet<UIPress>, down: bool) -> bool {
        let mtm = self.mtm();
        let mut all = true;
        for p in presses.iter() {
            match p.key(mtm).and_then(|k| keys::guest_key(k.keyCode().0 as isize)) {
                Some(k) => send_key(k, down),
                None => all = false,
            }
        }
        all
    }

    fn guest_at(&self, t: &UITouch) -> Option<(i32, i32)> {
        self.to_guest(t.locationInView(Some(self)))
    }

    /// The guest pixel under `p` (in the view's points), clamped to head
    /// 0's picture, which takes the pointer.
    fn to_guest(&self, p: CGPoint) -> Option<(i32, i32)> {
        let tex = self.ivars().textures[0].borrow();
        let (_, w, h) = tex.as_ref()?;
        let ((x, y), (dw, dh), _) = self.shown_rect(0, *w as f32, *h as f32);
        if dw <= 0.0 || dh <= 0.0 {
            return None;
        }
        let gx = ((p.x as f32 - x) / dw * *w as f32).clamp(0.0, *w as f32 - 1.0);
        let gy = ((p.y as f32 - y) / dh * *h as f32).clamp(0.0, *h as f32 - 1.0);
        let at = (gx as i32, gy as i32);
        self.ivars().at.set(at);
        Some(at)
    }

    /// Where each head is drawn, as (origin, size) from the top left: one
    /// head fills the view; two sit side by side in equal columns.
    fn head_areas(&self) -> Vec<((f32, f32), (f32, f32))> {
        let b = self.bounds().size;
        let avail = (b.width as f32, b.height as f32);
        if self.ivars().heads.get() < 2 {
            return vec![((0.0, 0.0), avail)];
        }
        let w = ((avail.0 - HEAD_GAP) / 2.0).max(0.0);
        vec![((0.0, 0.0), (w, avail.1)), ((w + HEAD_GAP, 0.0), (w, avail.1))]
    }

    /// Head `head`'s `w` x `h` picture in the view: its origin and size,
    /// centred in its area, and whether it is a whole multiple (drawn
    /// sharp).
    ///
    /// Actual Size is one guest pixel to a point, as on the Mac, when that
    /// fits. An Indy's 1280 x 1024 never does on an iPad, whose window is
    /// smaller than that in points either way round, and an iPad window has
    /// no scroll bars to reach the rest; it is then one guest pixel to one
    /// screen pixel (640 x 512 points on a 2x screen), which is exact and
    /// sharp. Anything still too big is fitted.
    fn picture_rect(&self, head: usize, w: f32, h: f32) -> ((f32, f32), (f32, f32), bool) {
        use iris_gui_core::controller::display::picture_size;
        let areas = self.head_areas();
        let ((ax, ay), (aw, ah)) = areas.get(head).copied().unwrap_or(areas[0]);
        let scale = self.contentScaleFactor() as f32;
        let (sizing, _) = self.ivars().sizing.get();
        let fits = |(dw, dh): (f32, f32)| dw <= aw + 0.5 && dh <= ah + 0.5;
        let ((mut dw, mut dh), mut integer) = picture_size(sizing, (aw, ah), (w, h), scale);
        if !fits((dw, dh)) && sizing == Sizing::Actual && fits((w / scale, h / scale)) {
            ((dw, dh), integer) = ((w / scale, h / scale), true);
        }
        if !fits((dw, dh)) {
            ((dw, dh), integer) = picture_size(Sizing::Fit { integer_only: false }, (aw, ah), (w, h), scale);
        }
        ((ax + (aw - dw) / 2.0, ay + (ah - dh) / 2.0), (dw, dh), integer)
    }

    /// `picture_rect` as it is drawn: zoomed and moved by the pinch. A
    /// zoomed picture is never at a whole multiple.
    fn shown_rect(&self, head: usize, w: f32, h: f32) -> ((f32, f32), (f32, f32), bool) {
        let ((x, y), (dw, dh), integer) = self.picture_rect(head, w, h);
        let z = self.ivars().zoom.get();
        if z <= 1.0 {
            return ((x, y), (dw, dh), integer);
        }
        let (ox, oy) = self.ivars().pan.get();
        ((z * x + ox, z * y + oy), (z * dw, z * dh), false)
    }

    /// The pictures' bounding box as laid out without zoom, and head 0's
    /// points per guest pixel there. `None` with no picture yet.
    fn layout_box(&self) -> Option<((f32, f32), (f32, f32), f32)> {
        let mut found: Option<((f32, f32), (f32, f32), f32)> = None;
        for head in 0..self.ivars().heads.get() {
            let Some((w, h)) = self.ivars().textures[head].borrow().as_ref().map(|(_, w, h)| (*w as f32, *h as f32)) else { continue };
            let ((x, y), (dw, dh), _) = self.picture_rect(head, w, h);
            found = Some(match found {
                None => ((x, y), (dw, dh), dw / w),
                Some(((fx, fy), (fw, fh), per)) => {
                    let (x0, y0) = (fx.min(x), fy.min(y));
                    ((x0, y0), ((fx + fw).max(x + dw) - x0, (fy + fh).max(y + dh) - y0), per)
                }
            });
        }
        found
    }

    /// The most a pinch zooms in: to `ZOOM_POINTS_PER_PIXEL`, and not at
    /// all where the picture is already drawn that large.
    fn max_zoom(&self) -> f32 {
        match self.layout_box() {
            Some((_, _, per)) if per > 0.0 => (ZOOM_POINTS_PER_PIXEL / per).max(1.0),
            _ => 1.0,
        }
    }

    /// Set the zoom and where the zoomed picture sits, kept inside the view:
    /// no edge of the picture is pulled away from the view's edge.
    fn set_zoom(&self, zoom: f32, pan: (f32, f32)) {
        let st = self.ivars();
        let zoom = zoom.clamp(1.0, self.max_zoom());
        let Some(((x, y), (w, h), _)) = self.layout_box().filter(|_| zoom > 1.0) else {
            st.zoom.set(1.0);
            st.pan.set((0.0, 0.0));
            return;
        };
        let b = self.bounds().size;
        st.zoom.set(zoom);
        st.pan.set((clamp_axis(pan.0, zoom, x, w, b.width as f32), clamp_axis(pan.1, zoom, y, h, b.height as f32)));
    }

    /// The zoom, for the test script's `zoom` step: about the view's middle.
    pub fn zoom_to(&self, zoom: f32) {
        let b = self.bounds().size;
        let (cx, cy) = (b.width as f32 / 2.0, b.height as f32 / 2.0);
        self.set_zoom(zoom, (cx - cx * zoom, cy - cy * zoom));
        self.draw();
    }

    /// How many heads to draw, side by side.
    pub fn set_heads(&self, n: usize) {
        let n = n.clamp(1, 2);
        if self.ivars().heads.replace(n) != n {
            if n == 1 {
                *self.ivars().textures[1].borrow_mut() = None;
            }
            self.set_zoom(1.0, (0.0, 0.0));
            self.draw();
        }
    }

    pub fn set_sizing(&self, sizing: Sizing, nearest: Option<bool>) {
        if self.ivars().sizing.replace((sizing, nearest)) != (sizing, nearest) {
            self.draw();
        }
    }

    /// Show `text` over the screen, or take it away.
    pub fn set_overlay(&self, text: Option<&str>) {
        let mut slot = self.ivars().overlay.borrow_mut();
        match (text, slot.as_ref()) {
            (Some(t), Some(l)) => l.setText(Some(&NSString::from_str(t))),
            (Some(t), None) => {
                let l = objc2_ui_kit::UILabel::new(self.mtm());
                l.setText(Some(&NSString::from_str(t)));
                // SAFETY: a plain setter with a system colour.
                unsafe { l.setTextColor(Some(&UIColor::lightGrayColor())) };
                l.setTranslatesAutoresizingMaskIntoConstraints(false);
                self.addSubview(&l);
                l.centerXAnchor().constraintEqualToAnchor(&self.centerXAnchor()).setActive(true);
                l.centerYAnchor().constraintEqualToAnchor(&self.centerYAnchor()).setActive(true);
                *slot = Some(l);
            }
            (None, Some(l)) => {
                l.removeFromSuperview();
                *slot = None;
            }
            (None, None) => {}
        }
    }

    /// Take the newest frame of head `head` from `sink` and upload its
    /// damaged band. Returns whether there was one.
    pub fn take_head(&self, head: usize, sink: &FrameSink) -> bool {
        let Some(frame) = sink.take() else { return false };
        let st = self.ivars();
        let (w, h) = (frame.width, frame.height);
        let Some(g) = st.gpu.as_ref().filter(|_| w > 0 && h > 0) else {
            sink.recycle(frame);
            return false;
        };
        let mut tex = st.textures[head.min(1)].borrow_mut();
        let full = tex.as_ref().is_none_or(|(_, tw, th)| (*tw, *th) != (w, h));
        if full {
            // SAFETY: plain texture descriptor values.
            let d = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(MTLPixelFormat::RGBA8Unorm, w, h, false)
            };
            d.setUsage(MTLTextureUsage::ShaderRead);
            match g.device.newTextureWithDescriptor(&d) {
                Some(t) => {
                    *tex = Some((t, w, h));
                    // Another resolution: the zoom was for the old one.
                    st.zoom.set(1.0);
                    st.pan.set((0.0, 0.0));
                }
                None => {
                    sink.recycle(frame);
                    return false;
                }
            }
        }
        let (y, rows) = if full || frame.dirty_h == 0 || frame.dirty_h as usize >= h {
            (0usize, h)
        } else {
            (frame.dirty_y as usize, frame.dirty_h as usize)
        };
        if let Some((t, _, _)) = tex.as_ref() {
            let region = MTLRegion { origin: MTLOrigin { x: 0, y, z: 0 }, size: MTLSize { width: w, height: rows, depth: 1 } };
            let start = y * w * 4;
            if let Some(bytes) = frame.rgba.get(start..start + rows * w * 4) {
                let lit = bytes.chunks_exact(4).filter(|p| p[..3] != [0, 0, 0]).count();
                st.frames.set((st.frames.get().0 + 1, lit));
                // SAFETY: `bytes` holds `rows` rows of `w` RGBA pixels, as the region says.
                unsafe {
                    t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, NonNull::new(bytes.as_ptr() as *mut _).unwrap(), w * 4)
                };
            }
        }
        drop(tex);
        sink.recycle(frame);
        true
    }

    /// What the view has been given, for the test script's `log`.
    pub fn describe(&self) -> String {
        let (frames, lit) = self.ivars().frames.get();
        let size = self.ivars().textures[0].borrow().as_ref().map(|(_, w, h)| (*w, *h));
        let b = self.bounds().size;
        format!(
            "display {:.0}x{:.0} pt: {frames} frames, picture {size:?}, zoom {:.2} of {:.2}, last band {lit} lit pixels",
            b.width,
            b.height,
            self.ivars().zoom.get(),
            self.max_zoom()
        )
    }

    /// Forget the picture (a new run starts black).
    pub fn clear(&self) {
        for t in &self.ivars().textures {
            *t.borrow_mut() = None;
        }
        self.set_zoom(1.0, (0.0, 0.0));
        self.draw();
    }

    /// Draw the picture into the layer's next drawable.
    pub fn draw(&self) {
        let st = self.ivars();
        let Some(g) = &st.gpu else { return };
        if self.window().is_none() {
            return;
        }
        let layer = self.metal();
        let Some(drawable) = layer.nextDrawable() else { return };
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: index 0 always exists on a render pass descriptor.
        let ca = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        ca.setTexture(Some(&drawable.texture()));
        ca.setLoadAction(MTLLoadAction::Clear);
        ca.setStoreAction(MTLStoreAction::Store);
        ca.setClearColor(MTLClearColor { red: 0.0, green: 0.0, blue: 0.0, alpha: 1.0 });
        let Some(cmd) = g.queue.commandBuffer() else { return };
        let Some(enc) = cmd.renderCommandEncoderWithDescriptor(&pass) else { return };
        for head in 0..st.heads.get() {
            let slot = st.textures[head].borrow();
            let Some((tex, w, h)) = slot.as_ref() else { continue };
            let scale = self.contentScaleFactor();
            let ((x, y), (dw, dh), integer) = self.shown_rect(head, *w as f32, *h as f32);
            let nearest = st.sizing.get().1.unwrap_or(integer);
            enc.setViewport(MTLViewport {
                originX: (x as f64 * scale).round(),
                originY: (y as f64 * scale).round(),
                width: (dw as f64 * scale).round(),
                height: (dh as f64 * scale).round(),
                znear: 0.0,
                zfar: 1.0,
            });
            enc.setRenderPipelineState(&g.pipeline);
            // SAFETY: slot 0 is what the fragment shader reads.
            unsafe {
                enc.setFragmentTexture_atIndex(Some(tex), 0);
                enc.setFragmentSamplerState_atIndex(Some(if nearest { &g.nearest } else { &g.linear }), 0);
                enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::TriangleStrip, 0, 4);
            }
        }
        enc.endEncoding();
        let d: &ProtocolObject<dyn MTLDrawable> = ProtocolObject::from_ref(&*drawable);
        cmd.presentDrawable(d);
        cmd.commit();
    }
}

define_class!(
    /// Hides the iPad's own pointer over the guest's screen: the guest draws
    /// its own, and two pointers, one trailing the other, confuse.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISPointerHider"]
    pub struct PointerHider;

    unsafe impl NSObjectProtocol for PointerHider {}

    unsafe impl UIPointerInteractionDelegate for PointerHider {
        #[unsafe(method(pointerInteraction:styleForRegion:))]
        fn style(&self, _i: &UIPointerInteraction, _r: &UIPointerRegion) -> *mut UIPointerStyle {
            Retained::autorelease_return(objc2_ui_kit::UIPointerStyle::hiddenPointerStyle(self.mtm()))
        }
    }
);

define_class!(
    /// An invisible view that takes the on-screen keyboard's typing. While it
    /// is the first responder iPadOS shows its keyboard (when no hardware
    /// keyboard is attached); the display view takes the keys back when it
    /// is touched.
    #[unsafe(super(UIView, UIResponder))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISKeyInputView"]
    pub struct KeyInputView;

    unsafe impl NSObjectProtocol for KeyInputView {}

    unsafe impl UITextInputTraits for KeyInputView {
        #[unsafe(method(autocorrectionType))]
        fn autocorrection_type(&self) -> UITextAutocorrectionType {
            UITextAutocorrectionType::No
        }

        #[unsafe(method(autocapitalizationType))]
        fn autocapitalization_type(&self) -> UITextAutocapitalizationType {
            UITextAutocapitalizationType::None
        }

        #[unsafe(method(spellCheckingType))]
        fn spell_checking_type(&self) -> UITextSpellCheckingType {
            UITextSpellCheckingType::No
        }
    }

    unsafe impl UIKeyInput for KeyInputView {
        /// Always: so Delete is never greyed out.
        #[unsafe(method(hasText))]
        fn has_text(&self) -> bool {
            true
        }

        #[unsafe(method(insertText:))]
        fn insert_text(&self, text: &NSString) {
            type_text(&text.to_string());
        }

        #[unsafe(method(deleteBackward))]
        fn delete_backward(&self) {
            send_key(GuestKey::Backspace, true);
            send_key(GuestKey::Backspace, false);
        }
    }

    impl KeyInputView {
        #[unsafe(method(canBecomeFirstResponder))]
        fn can_become_first_responder(&self) -> bool {
            true
        }
    }
);

/// Type `text` as the US keys that make it.
pub fn type_text(text: &str) {
    for c in text.chars() {
        let Some((key, shift)) = keys::for_char(c) else { continue };
        if shift {
            send_key(GuestKey::ShiftLeft, true);
        }
        send_key(key, true);
        send_key(key, false);
        if shift {
            send_key(GuestKey::ShiftLeft, false);
        }
    }
}

impl KeyInputView {
    pub fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this = mtm.alloc::<KeyInputView>().set_ivars(());
        // SAFETY: UIView's designated initialiser.
        unsafe { msg_send![super(this), initWithFrame: CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(1.0, 1.0))] }
    }
}
