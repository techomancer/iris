//! Small UIKit helpers shared by every view: strings, SF Symbols for the
//! controllers' icon meanings, the machine pictures, menus built from the
//! controllers' entries, and controls whose actions are closures.
//!
//! Every actionable view gets its controller id as its accessibility
//! identifier ([`set_id`]), as the AppKit shell does.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ptr::NonNull;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::{define_class, msg_send, sel, DefinedClass, MainThreadMarker, MainThreadOnly, Message};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::{NSArray, NSData, NSString};
use objc2_ui_kit::{
    NSObjectUIAccessibility, UIAccessibilityIdentification, UIAction, UIButton, UIButtonConfiguration, UIColor, UIControl, UIControlEvents, UIControlState, UIFont, UIGestureRecognizerState,
    UIImage, UILongPressGestureRecognizer,
    UIImageRenderingMode, UIImageSymbolConfiguration, UILabel, UILayoutConstraintAxis, UIMenu, UIMenuElement,
    UIMenuElementAttributes, UIMenuElementState, UIMenuOptions, UIStackView, UIStackViewAlignment, UIView,
    UIViewController,
};
use iris_gui_core::controller::commands::{MenuEntry, MenuGroup};
use iris_gui_core::controller::icons::Icon;
use iris_gui_core::controller::profile::MachineIcon;

pub fn ns(s: &str) -> Retained<NSString> {
    NSString::from_str(&s.replace('\0', ""))
}

pub fn mtm() -> MainThreadMarker {
    MainThreadMarker::new().expect("UIKit runs on the main thread")
}

/// The SF Symbol for an icon meaning (D11).
pub fn symbol_name(icon: Icon) -> &'static str {
    match icon {
        Icon::ShowLibrary => "sidebar.left",
        Icon::PowerOn => "play.fill",
        Icon::ShutDownGuest => "power",
        Icon::PowerOff => "stop.fill",
        Icon::Restart => "arrow.clockwise",
        Icon::Reset => "exclamationmark.arrow.circlepath",
        Icon::SaveState => "externaldrive.badge.timemachine",
        Icon::SavedStates => "square.stack.3d.up",
        Icon::Screenshot => "camera",
        Icon::InsertDisc => "opticaldisc",
        Icon::BrowseFiles => "folder",
        Icon::DetachDisplay => "rectangle.on.rectangle",
        Icon::FullScreen => "arrow.up.left.and.arrow.down.right",
        Icon::SerialConsole => "terminal",
        Icon::MachineSettings => "slider.horizontal.3",
        Icon::NewMachine => "plus",
        Icon::NewFolder => "folder.badge.plus",
        Icon::Folder => "folder",
        Icon::Disk => "internaldrive",
        Icon::CdRom => "opticaldisc",
        Icon::Network => "network",
        Icon::Audio => "speaker.wave.2",
        Icon::Microphone => "mic",
        Icon::Midi => "pianokeys",
        Icon::Camera => "video",
        Icon::InputCapture => "keyboard",
        Icon::DisplayScale => "display",
        Icon::Warning => "exclamationmark.triangle",
        Icon::Error => "xmark.octagon",
        Icon::Info => "info.circle",
        Icon::Delete => "trash",
        Icon::Rename => "pencil",
        Icon::Restore => "clock.arrow.circlepath",
        Icon::Export => "square.and.arrow.up",
        Icon::Import => "square.and.arrow.down",
        Icon::Edit => "doc.text",
        Icon::Permissions => "lock",
        Icon::Check => "checkmark.seal",
        Icon::Up => "arrow.up",
        Icon::Refresh => "arrow.clockwise",
        Icon::Cancel => "xmark",
        Icon::Duplicate => "plus.square.on.square",
    }
}

/// An SF Symbol by name.
pub fn symbol(name: &str) -> Option<Retained<UIImage>> {
    UIImage::systemImageNamed(&ns(name))
}

/// An SF Symbol drawn at `points`.
pub fn symbol_at(name: &str, points: f64) -> Option<Retained<UIImage>> {
    let config = UIImageSymbolConfiguration::configurationWithPointSize(points);
    UIImage::systemImageNamed_withConfiguration(&ns(name), Some(&config))
}

pub fn icon(icon: Icon) -> Option<Retained<UIImage>> {
    symbol(symbol_name(icon))
}

thread_local! {
    static MACHINES: RefCell<HashMap<(&'static str, u32), Retained<UIImage>>> = RefCell::default();
}

/// A machine's front-view line drawing at `points`, as a template image the
/// view tints.
pub fn machine_image(icon: MachineIcon, points: f64) -> Option<Retained<UIImage>> {
    let key = (icon.svg_name(), points.round() as u32);
    if let Some(img) = MACHINES.with(|m| m.borrow().get(&key).cloned()) {
        return Some(img);
    }
    use resvg::{tiny_skia, usvg};
    let tree = usvg::Tree::from_str(icon.svg(), &usvg::Options::default()).ok()?;
    // Drawn at 3x, the densest iPad screen.
    let px = (points * 3.0).round().max(1.0) as u32;
    let mut pixmap = tiny_skia::Pixmap::new(px, px)?;
    let s = px as f32 / tree.size().width().max(tree.size().height());
    resvg::render(&tree, tiny_skia::Transform::from_scale(s, s), &mut pixmap.as_mut());
    let png = pixmap.encode_png().ok()?;
    let data = NSData::with_bytes(&png);
    let img = UIImage::imageWithData_scale(&data, 3.0)?;
    let img = img.imageWithRenderingMode(UIImageRenderingMode::AlwaysTemplate);
    MACHINES.with(|m| m.borrow_mut().insert(key, img.clone()));
    Some(img)
}

/// Give `view` its controller id as its accessibility identifier.
pub fn set_id(view: &UIView, id: &str) {
    view.setAccessibilityIdentifier(Some(&ns(id)));
}

/// A menu action that runs `f`.
pub fn action(title: &str, image: Option<Retained<UIImage>>, f: impl Fn() + 'static) -> Retained<UIAction> {
    let handler = RcBlock::new(move |_: NonNull<UIAction>| f());
    // SAFETY: a plain handler block; UIKit keeps it with the action.
    unsafe { UIAction::actionWithTitle_image_identifier_handler(&ns(title), image.as_deref(), None, RcBlock::as_ptr(&handler), mtm()) }
}

/// A menu action that runs the command `id` (`app::command`).
pub fn command_action(title: &str, image: Option<Retained<UIImage>>, id: &str) -> Retained<UIAction> {
    let id = id.to_string();
    action(title, image, move || crate::app::command(&id))
}

/// A menu entry from a controller, greyed out with its reason when it
/// cannot run now.
pub fn entry_action(e: &MenuEntry) -> Retained<UIAction> {
    let a = command_action(&e.label, None, &e.id);
    if let Some(reason) = e.enabled.reason() {
        a.setAttributes(UIMenuElementAttributes::Disabled);
        a.setSubtitle(Some(&ns(reason)));
    } else if let Some(t) = &e.tooltip {
        a.setSubtitle(Some(&ns(t)));
    }
    a
}

/// Mark an action as chosen (a check mark).
pub fn checked(a: &UIAction, on: bool) {
    a.setState(if on { UIMenuElementState::On } else { UIMenuElementState::Off });
}

pub fn element(a: Retained<UIAction>) -> Retained<UIMenuElement> {
    Retained::into_super(a)
}

/// A menu titled `title` holding `items`.
pub fn menu(title: &str, image: Option<Retained<UIImage>>, items: Vec<Retained<UIMenuElement>>) -> Retained<UIMenu> {
    UIMenu::menuWithTitle_image_identifier_options_children(
        &ns(title),
        image.as_deref(),
        None,
        UIMenuOptions::empty(),
        &NSArray::from_retained_slice(&items),
        mtm(),
    )
}

/// A section of a menu: its items drawn inline, set off by separators.
pub fn section(items: Vec<Retained<UIMenuElement>>) -> Retained<UIMenuElement> {
    let m = UIMenu::menuWithTitle_image_identifier_options_children(
        &ns(""),
        None,
        None,
        UIMenuOptions::DisplayInline,
        &NSArray::from_retained_slice(&items),
        mtm(),
    );
    Retained::into_super(m)
}

/// Menu items built when the menu opens, as AppKit's menu delegates do, so
/// what they show and whether they can run is never stale.
pub fn deferred(f: impl Fn() -> Vec<Retained<UIMenuElement>> + 'static) -> Retained<UIMenuElement> {
    type Done = block2::DynBlock<dyn Fn(NonNull<NSArray<UIMenuElement>>)>;
    let provider = RcBlock::new(move |done: NonNull<Done>| {
        let items = NSArray::from_retained_slice(&f());
        // SAFETY: UIKit's completion block, called once with the items.
        unsafe { done.as_ref().call((NonNull::from(&*items),)) };
    });
    // SAFETY: a plain provider block; UIKit keeps it with the element.
    let d = unsafe { objc2_ui_kit::UIDeferredMenuElement::elementWithUncachedProvider(&provider, mtm()) };
    Retained::into_super(d)
}

/// A controller's group (a disk's or CD-ROM's commands) as a submenu.
pub fn group_menu(g: &MenuGroup) -> Retained<UIMenuElement> {
    let items: Vec<_> = g.entries.iter().map(|e| element(entry_action(e))).collect();
    Retained::into_super(menu(&g.title, icon(g.icon), items))
}

define_class!(
    /// A bar button with a second command for a long press.
    #[unsafe(super(UIButton))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISHeldButton"]
    #[ivars = std::cell::Cell<&'static str>]
    pub struct HeldButton;

    impl HeldButton {
        #[unsafe(method(held:))]
        fn held(&self, g: &UILongPressGestureRecognizer) {
            if g.state() == UIGestureRecognizerState::Began {
                crate::app::command(self.ivars().get());
            }
        }
    }
);

/// A button that runs command `id` on a tap and `held` on a long press.
pub fn held_button(mtm: MainThreadMarker, image: Option<Retained<UIImage>>, label: &str, id: &str, held: &'static str) -> Retained<HeldButton> {
    let this = mtm.alloc::<HeldButton>().set_ivars(std::cell::Cell::new(held));
    let frame = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(44.0, 44.0));
    // SAFETY: UIView's designated initialiser.
    let b: Retained<HeldButton> = unsafe { msg_send![super(this), initWithFrame: frame] };
    b.setImage_forState(image.as_deref(), UIControlState::Normal);
    // As the bar's own buttons are drawn.
    // SAFETY: a plain setter, on the main thread.
    unsafe { b.setTintColor(Some(&UIColor::labelColor())) };
    b.setAccessibilityLabel(Some(&ns(label)), mtm);
    b.setAccessibilityIdentifier(Some(&ns(id)));
    let id = id.to_string();
    on(&b, UIControlEvents::TouchUpInside, move |_| crate::app::command(&id));
    // SAFETY: the target is the view the recogniser belongs to, which outlives it.
    let press = unsafe { UILongPressGestureRecognizer::initWithTarget_action(mtm.alloc(), Some(&b), Some(sel!(held:))) };
    b.addGestureRecognizer(&press);
    b
}

/// Run `f` when `control` sends `events`.
pub fn on(control: &UIControl, events: UIControlEvents, f: impl Fn(&UIControl) + 'static) {
    let weak = objc2::rc::Weak::from_retained(&control.retain());
    let handler = RcBlock::new(move |_: NonNull<UIAction>| {
        if let Some(c) = weak.load() {
            f(&c);
        }
    });
    // SAFETY: a plain handler block; UIKit keeps it with the action.
    let a = unsafe { UIAction::actionWithHandler(RcBlock::as_ptr(&handler), mtm()) };
    control.addAction_forControlEvents(&a, events);
}

/// A button showing `title` and/or `image` that runs the command `id`.
pub fn command_button(title: &str, image: Option<Retained<UIImage>>, id: &str) -> Retained<UIButton> {
    let config = UIButtonConfiguration::plainButtonConfiguration(mtm());
    if !title.is_empty() {
        config.setTitle(Some(&ns(title)));
    }
    config.setImage(image.as_deref());
    config.setImagePadding(6.0);
    let b = UIButton::buttonWithConfiguration_primaryAction(&config, None);
    set_id(&b, id);
    let id = id.to_string();
    on(&b, UIControlEvents::PrimaryActionTriggered, move |_| crate::app::command(&id));
    b
}

/// A tinted, filled button (a form's default action).
pub fn filled_button(title: &str, f: impl Fn() + 'static) -> Retained<UIButton> {
    let config = UIButtonConfiguration::filledButtonConfiguration(mtm());
    config.setTitle(Some(&ns(title)));
    let b = UIButton::buttonWithConfiguration_primaryAction(&config, None);
    on(&b, UIControlEvents::PrimaryActionTriggered, move |_| f());
    b
}

/// A plain button that runs `f`.
pub fn plain_button(title: &str, image: Option<Retained<UIImage>>, f: impl Fn() + 'static) -> Retained<UIButton> {
    let config = UIButtonConfiguration::plainButtonConfiguration(mtm());
    if !title.is_empty() {
        config.setTitle(Some(&ns(title)));
    }
    config.setImage(image.as_deref());
    config.setImagePadding(6.0);
    let b = UIButton::buttonWithConfiguration_primaryAction(&config, None);
    on(&b, UIControlEvents::PrimaryActionTriggered, move |_| f());
    b
}

/// A label of `text`, wrapping.
pub fn label(text: &str) -> Retained<UILabel> {
    let l = UILabel::new(mtm());
    l.setText(Some(&ns(text)));
    l.setNumberOfLines(0);
    l
}

/// A label in the secondary colour, smaller.
pub fn secondary(text: &str) -> Retained<UILabel> {
    let l = label(text);
    // SAFETY: plain setters with system colours and fonts.
    unsafe {
        l.setTextColor(Some(&UIColor::secondaryLabelColor()));
        l.setFont(Some(&UIFont::systemFontOfSize(13.0)));
    }
    l
}

/// A bold label of `size` points.
pub fn heading(text: &str, size: f64) -> Retained<UILabel> {
    let l = label(text);
    // SAFETY: a plain setter with a system font.
    unsafe { l.setFont(Some(&UIFont::boldSystemFontOfSize(size))) };
    l
}

/// Up-cast any view.
pub fn view<T: Message + AsRef<UIView>>(v: &Retained<T>) -> Retained<UIView> {
    let v: &UIView = (**v).as_ref();
    v.retain()
}

/// A stack of `views`, vertical or horizontal.
pub fn stack(views: &[Retained<UIView>], vertical: bool, spacing: f64) -> Retained<UIStackView> {
    let s = UIStackView::initWithArrangedSubviews(mtm().alloc(), &NSArray::from_retained_slice(views));
    s.setAxis(if vertical { UILayoutConstraintAxis::Vertical } else { UILayoutConstraintAxis::Horizontal });
    s.setSpacing(spacing);
    if !vertical {
        s.setAlignment(UIStackViewAlignment::Center);
    }
    s
}

/// Present `vc` from the front-most view controller, from a block of its
/// own: a sheet a refresh opens is asked for while the shell is borrowed,
/// and the presenter can only be found once that borrow ends.
pub fn present(vc: &UIViewController) {
    let vc = vc.retain();
    let key = Retained::as_ptr(&vc) as usize;
    PENDING.with(|p| {
        let mut p = p.borrow_mut();
        if !p.contains(&key) {
            p.push(key);
        }
    });
    crate::app::later(move || present_now(vc, 0));
}

thread_local! {
    /// Sheets whose presentation is waiting (`present_now`). Each is held by
    /// that waiting block, so its address cannot be reused meanwhile; one
    /// that `dismiss` takes off the list is not shown after all.
    static PENDING: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// How long a presentation or dismissal waits between tries for a sheet to
/// finish sliding in or out, and for the window to be ready.
const SHEET_RETRY: std::time::Duration = std::time::Duration::from_millis(50);
/// Tries before giving up (10 s): no transition lasts that long, but a sheet
/// must not be retried for ever.
const SHEET_TRIES: u32 = 200;

/// Present `vc` on the front-most view controller. UIKit refuses to present
/// on a sheet that is still being dismissed ("not in the window hierarchy")
/// or still being presented, and a refused sheet never shows while the shell
/// holds it as open. Closing one sheet and opening another at once (Close,
/// then Settings) does exactly that. So wait while a sheet is moving or the
/// window is not up yet, and try again if UIKit still refuses.
fn present_now(vc: Retained<UIViewController>, tries: u32) {
    let key = Retained::as_ptr(&vc) as usize;
    if !PENDING.with(|p| p.borrow().contains(&key)) {
        return; // dismissed while it waited
    }
    let retry = |vc: Retained<UIViewController>| {
        if tries < SHEET_TRIES {
            crate::app::after(SHEET_RETRY, move || present_now(vc, tries + 1));
        } else {
            PENDING.with(|p| p.borrow_mut().retain(|k| *k != key));
            eprintln!("iris-uikit: gave up presenting a sheet: something stayed in the way");
        }
    };
    let Some(mut front) = crate::app::presenter() else { return retry(vc) };
    let mut moving = front.isBeingPresented() || front.isBeingDismissed();
    while let Some(next) = front.presentedViewController() {
        moving |= next.isBeingPresented() || next.isBeingDismissed();
        front = next;
    }
    if moving {
        return retry(vc);
    }
    if vc.presentingViewController().is_none() {
        front.presentViewController_animated_completion(&vc, true, None);
    }
    // UIKit sets this at once when it takes the presentation.
    if vc.presentingViewController().is_none() {
        return retry(vc);
    }
    PENDING.with(|p| p.borrow_mut().retain(|k| *k != key));
}

/// Whether `vc` is on screen or waiting to be.
pub fn shown_or_pending(vc: &UIViewController) -> bool {
    let key = vc as *const UIViewController as usize;
    vc.presentingViewController().is_some() || PENDING.with(|p| p.borrow().contains(&key))
}

/// Call off `vc`'s waiting presentation, if it has one, for a sheet that is
/// closed some other way (the disk browser dismisses from below).
pub fn withdraw(vc: &UIViewController) {
    let key = vc as *const UIViewController as usize;
    PENDING.with(|p| p.borrow_mut().retain(|k| *k != key));
}

/// Dismiss `vc` if it is on screen; if its presentation is still waiting,
/// call that off. A sheet still sliding in is waited for: UIKit drops a
/// dismissal while a presentation is in progress, which would leave on
/// screen a sheet the shell thinks closed.
pub fn dismiss(vc: &UIViewController) {
    withdraw(vc);
    dismiss_now(vc.retain(), 0);
}

fn dismiss_now(vc: Retained<UIViewController>, tries: u32) {
    if vc.presentingViewController().is_none() {
        return;
    }
    if vc.isBeingPresented() && tries < SHEET_TRIES {
        crate::app::after(SHEET_RETRY, move || dismiss_now(vc, tries + 1));
        return;
    }
    vc.dismissViewControllerAnimated_completion(true, None);
}

/// The sender of a UIKit action, for routing by its identifier.
#[allow(dead_code)]
pub fn sender_id(sender: &AnyObject) -> Option<String> {
    let v = sender.downcast_ref::<UIView>()?;
    v.accessibilityIdentifier().map(|s| s.to_string())
}
