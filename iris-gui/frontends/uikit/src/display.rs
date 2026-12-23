//! One head of the guest's screen: a `CAMetalLayer`-backed view whose layer
//! wgpu draws into on the board's own device ([`DirectHead`]), so a frame a
//! board made on the GPU never leaves it, and the view's input. The core's
//! [`Layout`] says where the picture goes, for the drawing and for touches
//! alike.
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
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, NSObject, NSObjectProtocol, ProtocolObject};
use raw_window_handle as rwh;
use objc2_ui_kit::{UIPointerInteraction, UIPointerInteractionDelegate, UIPointerRegion, UIPointerStyle};
use objc2::{define_class, msg_send, ClassType, DefinedClass, MainThreadMarker, MainThreadOnly};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::{NSSet, NSString};
use objc2_quartz_core::CAMetalLayer;
use objc2_ui_kit::{
    UIColor, UIEvent, UIEventButtonMask, UIGestureRecognizer, UIGestureRecognizerDelegate, UIGestureRecognizerState, UIHoverGestureRecognizer,
    UIKeyInput, UIPress, UIPressesEvent, UIResponder, UITapGestureRecognizer, UITextAutocapitalizationType,
    UITextAutocorrectionType, UITextInputTraits, UITextSpellCheckingType, UITouch, UITouchType, UIView,
};
use iris_gui_core::controller::display::{DirectHead, DisplayAction, DisplayFilter, GuestKey, HostWindow, Layout, Sizing};

use crate::keys;

/// Guest mouse buttons, as `DisplayAction::PointerAt` takes them.
const LEFT: u8 = 0x01;
const RIGHT: u8 = 0x02;
const MIDDLE: u8 = 0x04;

/// The view as wgpu takes a window: it makes its surface on the view's own
/// layer.
struct Handle(std::ptr::NonNull<std::ffi::c_void>);

// SAFETY: the pointer is only handed to wgpu, which reads the view's layer
// from it on the main thread (`DirectHead::attach`, `set_window`); the view
// lives as long as the shell's window, which outlives every machine.
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

impl rwh::HasWindowHandle for Handle {
    fn window_handle(&self) -> Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        let h = rwh::UiKitWindowHandle::new(self.0);
        // SAFETY: the view outlives the handle (see above).
        Ok(unsafe { rwh::WindowHandle::borrow_raw(rwh::RawWindowHandle::UiKit(h)) })
    }
}

impl rwh::HasDisplayHandle for Handle {
    fn display_handle(&self) -> Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        Ok(rwh::DisplayHandle::uikit())
    }
}

/// What one finger, or one press of a trackpad or mouse, is doing.
#[derive(Clone, Copy)]
struct Touch {
    /// The guest button it holds or will hold.
    button: u8,
    /// Whether that button is down in the guest yet.
    pressed: bool,
}

/// How far a pinch zooms in: this many points to a guest pixel.
const ZOOM_POINTS_PER_PIXEL: f32 = 2.0;

/// How far two fingers travel, in points, before they turn the guest's
/// wheel: by then a pinch has been recognised as one.
const WHEEL_SLACK: f32 = 24.0;

pub struct State {
    /// Which head this is. Head 0 takes the pointer and the keys.
    head: usize,
    /// Where wgpu draws this head.
    direct: Arc<DirectHead>,
    /// Where the picture goes in the view.
    layout: Cell<Layout>,
    /// The layer's size in pixels, once laid out and given to `direct`.
    size: Cell<Option<(u32, u32)>>,
    /// Text shown while there is no picture (powered off, starting).
    overlay: RefCell<Option<Retained<objc2_ui_kit::UILabel>>>,
    /// The pointer interaction's delegate, which it holds weakly.
    hider: RefCell<Option<Retained<PointerHider>>>,
    /// The guest pixel the pointer was last put on, for the wheel.
    at: Cell<(i32, i32)>,
    touch: Cell<Option<Touch>>,
    /// The pinch, to keep its fingers' drift from turning the guest's wheel.
    pinch: RefCell<Option<Retained<objc2_ui_kit::UIPinchGestureRecognizer>>>,
    /// What is left of `WHEEL_SLACK` in the two-finger drag under way.
    wheel_slack: Cell<f32>,
    /// The picture's size when last looked at (`attach`): a new one starts
    /// from the whole picture.
    picture: Cell<Option<(u32, u32)>>,
    /// Black over the layer from a start until its first frame: the layer
    /// keeps the last run's final frame, which would show under "starting".
    cover: Retained<UIView>,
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
            self.metal().setContentsScale(scale);
            let mut l = self.ivars().layout.get();
            if l.ppp != scale as f32 {
                l.ppp = scale as f32;
                self.set(l);
            }
            // The layer's pixels: wgpu sizes its drawable to them.
            let b = self.bounds().size;
            let size = (((b.width * scale).round() as u32).max(1), ((b.height * scale).round() as u32).max(1));
            let st = self.ivars();
            // Only while the view is in a window: see `didMoveToWindow`.
            if self.window().is_none() {
                return;
            }
            match st.size.replace(Some(size)) {
                None => st.direct.set_window(Some((Arc::new(Handle(std::ptr::NonNull::from(self).cast())) as HostWindow, size.0, size.1))),
                Some(old) if old != size => st.direct.resize(size.0, size.1),
                _ => {}
            }
            // A turned or resized view may allow less zoom than it has.
            let max = self.max_zoom();
            let mut l = st.layout.get();
            if l.zoom > max {
                l.zoom = max;
                self.set(l);
            }
        }

        /// Out of its window (on an iPhone, back at the library while the
        /// machine runs) the view gives its window up: frames presented to a
        /// layer nobody shows may never get a drawable, and the machine's
        /// display thread would wait on one. Back in a window, the next
        /// layout gives it again, and the last frame is shown at once.
        #[unsafe(method(didMoveToWindow))]
        fn did_move_to_window(&self) {
            // SAFETY: UIView's own method.
            let _: () = unsafe { msg_send![super(self), didMoveToWindow] };
            if self.window().is_none() {
                if self.ivars().size.take().is_some() {
                    self.ivars().direct.set_window(None);
                }
            } else {
                self.setNeedsLayout();
            }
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
            if g.state() == UIGestureRecognizerState::Began {
                self.ivars().wheel_slack.set(WHEEL_SLACK);
            }
            let t = g.translationInView(Some(self));
            g.setTranslation_inView(CGPoint::new(0.0, 0.0), Some(self));
            if let Some((px, win)) = self.sizes() {
                let mut l = self.ivars().layout.get();
                let ppp = l.ppp;
                if l.pan(px, win, (t.x as f32 * ppp, t.y as f32 * ppp)) {
                    self.set(l);
                    return;
                }
            }
            // Fingers pinching also drift: that is no turn of the wheel.
            let pinching = self.ivars().pinch.borrow().as_ref().is_some_and(|p| {
                matches!(p.state(), UIGestureRecognizerState::Began | UIGestureRecognizerState::Changed)
            });
            if pinching {
                return;
            }
            // Two fingers on the screen may yet turn out to be a pinch, which
            // is recognised a little after the drag: their first points of
            // travel turn nothing. A trackpad's or mouse's scrolling has no
            // fingers on the screen and goes straight through.
            if g.numberOfTouches() > 0 {
                let slack = self.ivars().wheel_slack.get() - (t.y.abs() + t.x.abs()) as f32;
                self.ivars().wheel_slack.set(slack);
                if slack > 0.0 {
                    return;
                }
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
            let Some((px, win)) = self.sizes() else { return };
            let mut l = self.ivars().layout.get();
            // What was under the fingers stays under them.
            l.zoom_at(px, win, (c.x as f32 * l.ppp, c.y as f32 * l.ppp), by, self.max_zoom());
            self.set(l);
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
    /// The view for head `head`, drawn through `direct`.
    pub fn new(mtm: MainThreadMarker, head: usize, direct: Arc<DirectHead>) -> Retained<Self> {
        let layout = Layout { sizing: Sizing::Fit { integer_only: false }, filter: DisplayFilter::Auto, ppp: 1.0, zoom: 1.0, centre: (0.5, 0.5) };
        direct.set_placer(layout.placer());
        // Whatever view had this head before (a scene that reconnected) is
        // gone or going: nothing may draw into it from here on.
        direct.set_window(None);
        let cover = UIView::new(mtm);
        cover.setBackgroundColor(Some(&UIColor::blackColor()));
        cover.setUserInteractionEnabled(false);
        let state = State {
            head,
            direct,
            layout: Cell::new(layout),
            size: Cell::new(None),
            overlay: RefCell::new(None),
            at: Cell::new((0, 0)),
            hider: RefCell::new(None),
            touch: Cell::new(None),
            pinch: RefCell::new(None),
            wheel_slack: Cell::new(0.0),
            picture: Cell::new(None),
            cover: cover.clone(),
        };
        let this = mtm.alloc::<DisplayView>().set_ivars(state);
        let frame = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(640.0, 512.0));
        // SAFETY: UIView's designated initialiser.
        let v: Retained<DisplayView> = unsafe { msg_send![super(this), initWithFrame: frame] };
        v.setBackgroundColor(Some(&UIColor::blackColor()));
        v.setMultipleTouchEnabled(false);
        // The cover fills the view, under the overlay's text (added later).
        cover.setFrame(v.bounds());
        cover.setAutoresizingMask(objc2_ui_kit::UIViewAutoresizing::FlexibleWidth | objc2_ui_kit::UIViewAutoresizing::FlexibleHeight);
        v.addSubview(&cover);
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
            *v.ivars().pinch.borrow_mut() = Some(pinch);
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

    /// The picture's and the view's sizes in pixels, once there is a picture.
    fn sizes(&self) -> Option<((f32, f32), (f32, f32))> {
        let (pw, ph) = self.ivars().direct.size()?;
        let (w, h) = self.ivars().size.get()?;
        Some(((pw as f32, ph as f32), (w as f32, h as f32)))
    }

    /// The guest pixel under `p` (in the view's points), the nearest one
    /// when that is beside the picture. Head 0 takes the pointer.
    fn to_guest(&self, p: CGPoint) -> Option<(i32, i32)> {
        if self.ivars().head != 0 {
            return None;
        }
        let (px, win) = self.sizes()?;
        let l = self.ivars().layout.get();
        let at = l.guest_at(px, win, (p.x as f32 * l.ppp, p.y as f32 * l.ppp))?;
        self.ivars().at.set(at);
        Some(at)
    }

    /// Lay the picture out as `l` from now on.
    fn set(&self, l: Layout) {
        if self.ivars().layout.replace(l) != l {
            self.ivars().direct.set_placer(l.placer());
        }
    }

    /// The most a pinch zooms in: to `ZOOM_POINTS_PER_PIXEL`, and not at
    /// all where the picture is already drawn that large.
    fn max_zoom(&self) -> f32 {
        let Some((px, win)) = self.sizes() else { return 1.0 };
        let mut l = self.ivars().layout.get();
        l.zoom = 1.0;
        let ([x0, _, x1, _], _) = l.place(px, win);
        let points_per_pixel = (x1 - x0) / px.0 / l.ppp;
        if points_per_pixel > 0.0 { (ZOOM_POINTS_PER_PIXEL / points_per_pixel).max(1.0) } else { 1.0 }
    }

    /// The zoom, for the test script's `zoom` step: about the view's middle.
    pub fn zoom_to(&self, zoom: f32) {
        let Some((px, win)) = self.sizes() else { return };
        let mut l = self.ivars().layout.get();
        (l.zoom, l.centre) = (1.0, (0.5, 0.5));
        l.zoom_at(px, win, (win.0 / 2.0, win.1 / 2.0), zoom, self.max_zoom());
        self.set(l);
    }

    /// Follow the display preferences. The zoom stays.
    pub fn set_sizing(&self, sizing: Sizing, filter: DisplayFilter) {
        let mut l = self.ivars().layout.get();
        (l.sizing, l.filter) = (sizing, filter);
        self.set(l);
    }

    /// Follow the running machine, on every tick: give one that has started
    /// this view to draw into (a surface is the main thread's to make), and
    /// take up its picture's size. An error is the surface that could not be
    /// made, to tell the user: the view stays black.
    pub fn attach(&self) -> Result<(), String> {
        let st = self.ivars();
        let r = st.direct.attach();
        let picture = st.direct.size();
        if st.picture.replace(picture) != picture {
            // The first frame of a run, or another resolution: the whole
            // picture, and nothing over it.
            let mut l = st.layout.get();
            (l.zoom, l.centre) = (1.0, (0.5, 0.5));
            self.set(l);
            st.cover.setHidden(picture.is_some());
        }
        r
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

    /// What the view shows, for the test script's `log`.
    pub fn describe(&self) -> String {
        let b = self.bounds().size;
        format!(
            "display {:.0}x{:.0} pt: picture {:?}, zoom {:.2} of {:.2}, {}",
            b.width,
            b.height,
            self.ivars().direct.size(),
            self.ivars().layout.get().zoom,
            self.max_zoom(),
            self.ivars().direct.describe().unwrap_or_else(|| "nothing drawing".into())
        )
    }

    /// A new run: the whole picture again, and black until its first frame.
    pub fn clear(&self) {
        let st = self.ivars();
        if st.picture.get().is_none() && !st.cover.isHidden() {
            return;
        }
        let mut l = st.layout.get();
        (l.zoom, l.centre) = (1.0, (0.5, 0.5));
        self.set(l);
        st.picture.set(None);
        st.cover.setHidden(false);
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
