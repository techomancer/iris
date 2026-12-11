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
//! The view is the first responder while the screen shows, so a hardware
//! keyboard's keys arrive here as presses and go to the guest as physical
//! keys. [`KeyInputView`] is the on-screen keyboard's way in.

use std::cell::{Cell, RefCell};
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, NSObjectProtocol, ProtocolObject};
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
    UIColor, UIEvent, UIEventButtonMask, UIGestureRecognizer, UIGestureRecognizerState, UIHoverGestureRecognizer,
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

pub struct State {
    gpu: Option<Gpu>,
    texture: RefCell<Option<(Retained<ProtocolObject<dyn MTLTexture>>, usize, usize)>>,
    touch: Cell<Option<Touch>>,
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
            let scale = self.contentScaleFactor();
            let b = self.bounds().size;
            let layer = self.metal();
            layer.setContentsScale(scale);
            layer.setDrawableSize(CGSize::new((b.width * scale).max(1.0), (b.height * scale).max(1.0)));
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
        let state = State { gpu: gpu(), texture: RefCell::new(None), touch: Cell::new(None), frames: Cell::new((0, 0)) };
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

    /// The guest pixel under `p` (in the view's points), clamped to the picture.
    fn to_guest(&self, p: CGPoint) -> Option<(i32, i32)> {
        let tex = self.ivars().texture.borrow();
        let (_, w, h) = tex.as_ref()?;
        let ((x, y), (dw, dh)) = self.picture_rect(*w as f32, *h as f32);
        if dw <= 0.0 || dh <= 0.0 {
            return None;
        }
        let gx = ((p.x as f32 - x) / dw * *w as f32).clamp(0.0, *w as f32 - 1.0);
        let gy = ((p.y as f32 - y) / dh * *h as f32).clamp(0.0, *h as f32 - 1.0);
        Some((gx as i32, gy as i32))
    }

    /// Where a `w` x `h` picture is drawn: fitted to the view, centred.
    fn picture_rect(&self, w: f32, h: f32) -> ((f32, f32), (f32, f32)) {
        let b = self.bounds().size;
        let avail = (b.width as f32, b.height as f32);
        let scale = self.contentScaleFactor() as f32;
        let ((dw, dh), _) =
            iris_gui_core::controller::display::picture_size(Sizing::Fit { integer_only: false }, avail, (w, h), scale);
        (((avail.0 - dw) / 2.0, (avail.1 - dh) / 2.0), (dw, dh))
    }

    /// Take the newest frame from `sink` and upload its damaged band. Returns
    /// whether there was one.
    pub fn take(&self, sink: &FrameSink) -> bool {
        let Some(frame) = sink.take() else { return false };
        let st = self.ivars();
        let (w, h) = (frame.width, frame.height);
        let Some(g) = st.gpu.as_ref().filter(|_| w > 0 && h > 0) else {
            sink.recycle(frame);
            return false;
        };
        let mut tex = st.texture.borrow_mut();
        let full = tex.as_ref().is_none_or(|(_, tw, th)| (*tw, *th) != (w, h));
        if full {
            // SAFETY: plain texture descriptor values.
            let d = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(MTLPixelFormat::RGBA8Unorm, w, h, false)
            };
            d.setUsage(MTLTextureUsage::ShaderRead);
            match g.device.newTextureWithDescriptor(&d) {
                Some(t) => *tex = Some((t, w, h)),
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
        let size = self.ivars().texture.borrow().as_ref().map(|(_, w, h)| (*w, *h));
        let b = self.bounds().size;
        format!("display {:.0}x{:.0} pt: {frames} frames, picture {size:?}, last band {lit} lit pixels", b.width, b.height)
    }

    /// Forget the picture (a new run starts black).
    pub fn clear(&self) {
        *self.ivars().texture.borrow_mut() = None;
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
        if let Some((tex, w, h)) = st.texture.borrow().as_ref() {
            let scale = self.contentScaleFactor();
            let ((x, y), (dw, dh)) = self.picture_rect(*w as f32, *h as f32);
            // Sharp at a whole number of device pixels per guest pixel.
            let ratio = dw as f64 * scale / *w as f64;
            let nearest = (ratio - ratio.round()).abs() < 0.01;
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
