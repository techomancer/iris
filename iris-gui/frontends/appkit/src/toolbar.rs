//! The main window's toolbar (plan, "The window"): icon buttons with
//! tooltips, enabled from the controller through `validateToolbarItem:`.

use objc2::rc::Retained;
use objc2::runtime::{NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{define_class, msg_send, sel, ClassType, DefinedClass, MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{NSApplication, NSEvent, NSEventType, NSMenu, NSMenuDelegate, NSMenuItem, NSToolbar, NSToolbarDelegate, NSToolbarDisplayMode, NSToolbarFlexibleSpaceItemIdentifier, NSToolbarItem};
use objc2_foundation::{NSArray, NSCopying, NSProcessInfo, NSString};
use iris_gui_core::controller::commands;
use iris_gui_core::controller::keys::KeyMap;
use iris_gui_core::controller::ids::toolbar as tb;

use crate::glyphs;
use crate::ui::{ns, target};

/// Every item the toolbar can show; the controller picks which, by state
/// (`AppController::toolbar_layout`).
const ITEMS: &[&str] = &[
    tb::SHOW_LIBRARY,
    tb::POWER_ON,
    tb::SHUT_DOWN_GUEST,
    tb::POWER_OFF,
    tb::RESTART,
    tb::RESET,
    tb::SAVE_STATE,
    tb::SAVED_STATES,
    tb::SCREENSHOT,
    tb::INSERT_DISC,
    tb::DISC,
    tb::CAPTURE,
    tb::VIDEO_SOURCE,
    tb::AUDIO_SOURCE,
    tb::MIDI,
    tb::BROWSE_FILES,
    tb::DUPLICATE,
    tb::DELETE,
    tb::DETACH_DISPLAY,
    tb::DISPLAY_SIZE,
    tb::FULL_SCREEN,
    tb::SERIAL_CONSOLE,
    tb::MACHINE_SETTINGS,
    tb::GAP,
    tb::TITLE,
];

/// The machine capsule's parts: the name, the model and the picture.
struct Title {
    name: Retained<objc2_app_kit::NSTextField>,
    model: Retained<objc2_app_kit::NSTextField>,
    picture: Retained<objc2_app_kit::NSImageView>,
    icon: std::cell::Cell<Option<iris_gui_core::controller::profile::MachineIcon>>,
}

type Shown = (String, String, Option<iris_gui_core::controller::profile::MachineIcon>);

thread_local! {
    static TITLE: std::cell::RefCell<Option<Title>> = const { std::cell::RefCell::new(None) };
    /// What the capsule last showed, for a capsule built by a new layout.
    static SHOWN: std::cell::RefCell<Option<Shown>> = const { std::cell::RefCell::new(None) };
}

/// Show `name`, `model` and the machine's picture in the capsule.
pub fn set_title(name: &str, model: &str, icon: Option<iris_gui_core::controller::profile::MachineIcon>) {
    SHOWN.with(|s| *s.borrow_mut() = Some((name.to_string(), model.to_string(), icon)));
    TITLE.with(|t| {
        if let Some(t) = &*t.borrow() {
            if t.name.stringValue().to_string() != name {
                t.name.setStringValue(&ns(name));
            }
            if t.model.stringValue().to_string() != model {
                t.model.setStringValue(&ns(model));
            }
            if t.icon.get() != icon {
                t.icon.set(icon);
                t.picture.setImage(icon.and_then(|i| glyphs::machine_image(i, 22.0, model)).as_deref());
            }
        }
    });
}

fn identifier(id: &str) -> Retained<NSString> {
    if id == tb::GAP {
        // SAFETY: a constant AppKit defines.
        unsafe { NSToolbarFlexibleSpaceItemIdentifier }.copy()
    } else {
        ns(id)
    }
}

/// AppKit's separator that follows the sidebar's edge: what is left of it
/// sits over the sidebar (the library button), the rest over the machine's
/// pane, and the sidebar gets its own section of glass, as in Finder.
fn sidebar_separator() -> Retained<NSString> {
    // SAFETY: a constant AppKit defines.
    unsafe { objc2_app_kit::NSToolbarSidebarTrackingSeparatorItemIdentifier }.copy()
}

/// The ids left to right, with the sidebar separator after the library
/// button when `separator`.
fn with_separator(layout: &[&str], separator: bool) -> Vec<Retained<NSString>> {
    let mut v = Vec::new();
    for id in layout {
        v.push(identifier(id));
        if separator && *id == tb::SHOW_LIBRARY {
            v.push(sidebar_separator());
        }
    }
    v
}

/// Show `layout` (ids left to right), replacing what the toolbar shows.
/// `separator`: the split has a sidebar for the separator to follow. Full
/// screen takes the sidebar out of the split, and the separator then shows
/// as a line and a gap between the library button and the machine.
pub fn set_layout(toolbar: &NSToolbar, layout: &[&str], separator: bool) {
    for i in (0..toolbar.items().len()).rev() {
        toolbar.removeItemAtIndex(i as isize);
    }
    for (i, id) in with_separator(layout, separator).iter().enumerate() {
        toolbar.insertItemWithItemIdentifier_atIndex(id, i as isize);
    }
}

/// Check the ids in `on`, and uncheck the rest of `off`, in the toolbar buttons' menus.
pub fn check(toolbar: &NSToolbar, on: &[&str], off: &[&str]) {
    for item in toolbar.items().iter() {
        if let Some(m) = item.downcast_ref::<objc2_app_kit::NSMenuToolbarItem>() {
            crate::menu::check_in(&m.menu(), on, off);
        }
    }
}

/// For the script hook (`dump:menu:ID`): fill the menu of button `id` as a
/// click on it does, and print it.
pub fn dump_menu(toolbar: &NSToolbar, id: &str) {
    for item in toolbar.items().iter().filter(|i| i.itemIdentifier().to_string() == id) {
        let Some(m) = item.downcast_ref::<objc2_app_kit::NSMenuToolbarItem>() else { continue };
        let menu = m.menu();
        if let Some(d) = menu.delegate().filter(|d| d.respondsToSelector(sel!(menuNeedsUpdate:))) {
            d.menuNeedsUpdate(&menu);
        }
        eprintln!("{}:", item.label());
        crate::menu::dump(&menu, 1);
    }
}

fn make_item(mtm: MainThreadMarker, id: &NSString) -> Option<Retained<NSToolbarItem>> {
    let key = id.to_string();
    if key == tb::TITLE {
        // The machine capsule, where Finder has back and forward: the
        // machine's picture and its name over its model. It only shows which
        // machine this is; the library switches machines.
        use objc2_app_kit::{NSFont, NSImageView, NSLayoutAttribute, NSStackView, NSUserInterfaceLayoutOrientation as O};
        let view = |v: &objc2_app_kit::NSView| -> Retained<objc2_app_kit::NSView> { objc2::Message::retain(v) };
        let name = crate::ui::label(mtm, "");
        name.setFont(Some(&NSFont::boldSystemFontOfSize(12.0)));
        let model = crate::ui::secondary(mtm, "");
        model.setFont(Some(&NSFont::systemFontOfSize(10.5)));
        let lines = NSStackView::stackViewWithViews(&NSArray::from_retained_slice(&[view(&name), view(&model)]), mtm);
        lines.setOrientation(O::Vertical);
        lines.setAlignment(NSLayoutAttribute::Leading);
        lines.setSpacing(0.0);
        let picture = NSImageView::new(mtm);
        picture.setContentTintColor(Some(&objc2_app_kit::NSColor::secondaryLabelColor()));
        picture.widthAnchor().constraintEqualToConstant(26.0).setActive(true);
        let row = NSStackView::stackViewWithViews(&NSArray::from_retained_slice(&[view(&picture), view(&lines)]), mtm);
        row.setOrientation(O::Horizontal);
        row.setAlignment(NSLayoutAttribute::CenterY);
        row.setSpacing(7.0);
        // As much room after the text as before the picture: the capsule is
        // as wide as what it says.
        row.setEdgeInsets(objc2_foundation::NSEdgeInsets { top: 0.0, left: 10.0, bottom: 0.0, right: 12.0 });
        row.heightAnchor().constraintEqualToConstant(36.0).setActive(true);
        let item = NSToolbarItem::initWithItemIdentifier(mtm.alloc(), id);
        item.setView(Some(&row));
        // In the toolbar's own glass, as the buttons on the right are.
        item.setBordered(true);
        item.setAutovalidates(false);
        item.setLabel(&ns(&t!("tb-machine")));
        TITLE.with(|t| {
            *t.borrow_mut() = Some(Title { name, model, picture, icon: std::cell::Cell::new(None) })
        });
        if let Some((name, model, icon)) = SHOWN.with(|s| s.borrow().clone()) {
            set_title(&name, &model, icon);
        }
        return Some(item);
    }
    let tip = commands::tip(&key, &KeyMap::default())?;
    let (icon, tooltip) = (tip.icon, tip.hover_text());
    // A graceful power action with its forced version in a menu beside it
    // (Shut Down / Power Off, Restart / Reset), as VMware has them.
    let forced = commands::toolbar_menu(&key);
    let item: Retained<NSToolbarItem> = if forced.is_empty() && source_key(&key).is_none() {
        NSToolbarItem::initWithItemIdentifier(mtm.alloc(), id)
    } else {
        let m = objc2_app_kit::NSMenuToolbarItem::initWithItemIdentifier(mtm.alloc(), id);
        let menu = objc2_app_kit::NSMenu::new(mtm);
        if let Some(source) = source_key(&key) {
            menu.setDelegate(Some(ProtocolObject::from_ref(&*source_delegate(mtm, source))));
        }
        if let Some(held) = commands::held(&key) {
            menu.setDelegate(Some(ProtocolObject::from_ref(&*hold_delegate(mtm, held))));
        }
        for e in &forced {
            let it = crate::menu::command_item(mtm, &e.label, &e.id);
            if let Some(tip) = &e.tooltip {
                it.setToolTip(Some(&ns(tip)));
            }
            menu.addItem(&it);
        }
        m.setMenu(&menu);
        m.setShowsIndicator(true);
        Retained::into_super(m)
    };
    // The library button needs no placement of its own: the sidebar
    // separator after it keeps it over the sidebar, beside the window buttons.
    item.setLabel(&ns(&tooltip));
    item.setPaletteLabel(&ns(&tooltip));
    item.setToolTip(Some(&ns(&tooltip)));
    match glyphs::icon(icon, &tooltip) {
        Some(image) => item.setImage(Some(&image)),
        None => item.setLabel(&ns(&tooltip)),
    }
    let t = target(mtm);
    // SAFETY: the target is never dropped.
    unsafe {
        item.setTarget(Some(&t));
        // With no action of its own, a click anywhere on it opens the menu.
        if key != tb::DISPLAY_SIZE && source_key(&key).is_none() {
            item.setAction(Some(sel!(act:)));
        }
    }
    Some(item)
}

define_class!(
    /// AppKit opens a toolbar button's menu at once from its arrow, and when
    /// the button itself is held down. Held down, it runs a command instead.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISHoldDelegate"]
    #[ivars = &'static str]
    pub struct HoldDelegate;

    unsafe impl NSObjectProtocol for HoldDelegate {}

    unsafe impl NSMenuDelegate for HoldDelegate {
        #[unsafe(method(menuWillOpen:))]
        fn will_open(&self, menu: &NSMenu) {
            let Some(event) = NSApplication::sharedApplication(self.mtm()).currentEvent() else { return };
            let pressed = NSProcessInfo::processInfo().systemUptime() - event.timestamp();
            if event.r#type() == NSEventType::LeftMouseDown && NSEvent::pressedMouseButtons() & 1 != 0 && pressed > 0.2 {
                menu.cancelTrackingWithoutAnimation();
                let held = *self.ivars();
                crate::app::later(Box::new(move || crate::app::command(held)));
            }
        }
    }
);

define_class!(
    /// The video, audio or MIDI menu, filled as it opens: applications,
    /// cameras and devices come and go.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISSourceDelegate"]
    #[ivars = &'static str]
    pub struct SourceDelegate;

    unsafe impl NSObjectProtocol for SourceDelegate {}

    unsafe impl NSMenuDelegate for SourceDelegate {
        #[unsafe(method(menuNeedsUpdate:))]
        fn needs_update(&self, menu: &NSMenu) {
            menu.removeAllItems();
            let parts = match *self.ivars() {
                tb::AUDIO_SOURCE => commands::digital_audio_menus(),
                tb::MIDI => commands::midi_menu(),
                _ => Vec::new(),
            };
            if !parts.is_empty() || *self.ivars() == tb::MIDI {
                fill_lines(self.mtm(), menu, parts);
                return;
            }
            let (filled, tip) = if *self.ivars() == tb::AUDIO_SOURCE {
                (commands::audio_menu(), t!("tb-audio-reconnect-tip"))
            } else {
                (commands::video_menu(), t!("tb-video-reconnect-tip"))
            };
            let Some((entries, on)) = filled else { return };
            for (i, e) in entries.iter().enumerate() {
                let it = crate::menu::command_item(self.mtm(), &e.label, &e.id);
                if i == on {
                    it.setState(objc2_app_kit::NSControlStateValueOn);
                }
                menu.addItem(&it);
            }
            // Choosing what is on opens it again; say so.
            menu.addItem(&objc2_app_kit::NSMenuItem::separatorItem(self.mtm()));
            let again = crate::menu::command_item(self.mtm(), &t!("tb-video-reconnect"), &entries[on].id);
            again.setToolTip(Some(&ns(&tip)));
            menu.addItem(&again);
            // The button takes the first entry of a menu that was empty for its
            // own title, and hides it.
            for it in menu.itemArray().iter() {
                it.setHidden(false);
            }
        }
    }
);

/// A heading in a menu: the system's own kind on macOS 14 and later, a line
/// that cannot be chosen on 11 to 13.
fn heading(mtm: MainThreadMarker, title: &str) -> Retained<NSMenuItem> {
    // SAFETY: a plain check that the class knows the selector.
    let modern: bool = unsafe { msg_send![NSMenuItem::class(), respondsToSelector: sel!(sectionHeaderWithTitle:)] };
    if modern {
        return NSMenuItem::sectionHeaderWithTitle(&ns(title), mtm);
    }
    let it = NSMenuItem::new(mtm);
    it.setTitle(&ns(title));
    it.setEnabled(false);
    it
}

/// A sound card's or serial port's connections, each under its own heading: a
/// line for its input and its output, whose submenus have the devices.
fn fill_lines(mtm: MainThreadMarker, menu: &NSMenu, parts: Vec<(String, Vec<commands::AudioLine>)>) {
    use objc2_app_kit::{NSControlStateValueMixed, NSControlStateValueOn};
    let item = |e: &commands::MenuEntry, on: bool| {
        let it = crate::menu::command_item(mtm, &e.label, &e.id);
        if on {
            it.setState(NSControlStateValueOn);
        }
        it
    };
    let under = |title: &str, sub: &NSMenu| {
        let host = NSMenuItem::new(mtm);
        host.setTitle(&ns(title));
        host.setSubmenu(Some(sub));
        host
    };
    for (i, (title, lines)) in parts.into_iter().enumerate() {
        if i > 0 {
            menu.addItem(&NSMenuItem::separatorItem(mtm));
        }
        menu.addItem(&heading(mtm, &title));
        for line in lines {
            let choices = NSMenu::new(mtm);
            for row in line.rows {
                match row {
                    commands::SourceRow::One(e, on) => choices.addItem(&item(&e, on)),
                    commands::SourceRow::Channels(device, groups) => {
                        let sub = NSMenu::new(mtm);
                        groups.iter().for_each(|(e, on)| sub.addItem(&item(e, *on)));
                        let host = under(&device, &sub);
                        if groups.iter().any(|g| g.1) {
                            host.setState(NSControlStateValueMixed);
                        }
                        choices.addItem(&host);
                    }
                }
            }
            menu.addItem(&under(&line.label, &choices));
        }
    }
    for it in menu.itemArray().iter() {
        it.setHidden(false);
        // The button gives every line an action, and with one a heading
        // could be chosen.
        if !it.isEnabled() {
            // SAFETY: no action is always allowed.
            unsafe { it.setAction(None) };
        }
    }
}

/// `key`, if its button is a source menu.
fn source_key(key: &str) -> Option<&'static str> {
    [tb::VIDEO_SOURCE, tb::AUDIO_SOURCE, tb::MIDI].into_iter().find(|k| *k == key)
}

/// The delegate of a source menu, kept: a menu does not retain its own.
fn source_delegate(mtm: MainThreadMarker, key: &'static str) -> Retained<SourceDelegate> {
    type Kept = std::cell::RefCell<Vec<(&'static str, Retained<SourceDelegate>)>>;
    thread_local!(static KEPT: Kept = const { std::cell::RefCell::new(Vec::new()) });
    KEPT.with_borrow_mut(|kept| {
        if let Some((_, d)) = kept.iter().find(|(k, _)| *k == key) {
            return d.clone();
        }
        let this = mtm.alloc::<SourceDelegate>().set_ivars(key);
        // SAFETY: NSObject's plain init.
        let d: Retained<SourceDelegate> = unsafe { msg_send![super(this), init] };
        kept.push((key, d.clone()));
        d
    })
}

/// The delegate of a held button's menu, kept: a menu does not retain its own.
fn hold_delegate(mtm: MainThreadMarker, held: &'static str) -> Retained<HoldDelegate> {
    thread_local!(static KEPT: std::cell::OnceCell<Retained<HoldDelegate>> = const { std::cell::OnceCell::new() });
    KEPT.with(|k| {
        k.get_or_init(|| {
            let this = mtm.alloc::<HoldDelegate>().set_ivars(held);
            // SAFETY: NSObject's plain init.
            unsafe { msg_send![super(this), init] }
        })
        .clone()
    })
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISToolbarDelegate"]
    pub struct Delegate;

    unsafe impl NSObjectProtocol for Delegate {}

    unsafe impl NSToolbarDelegate for Delegate {
        #[unsafe(method_id(toolbar:itemForItemIdentifier:willBeInsertedIntoToolbar:))]
        fn item(&self, _toolbar: &NSToolbar, id: &NSString, _insert: bool) -> Option<Retained<NSToolbarItem>> {
            make_item(self.mtm(), id)
        }

        #[unsafe(method_id(toolbarDefaultItemIdentifiers:))]
        fn defaults(&self, _toolbar: &NSToolbar) -> Retained<NSArray<NSString>> {
            default_ids()
        }

        #[unsafe(method_id(toolbarAllowedItemIdentifiers:))]
        fn allowed(&self, _toolbar: &NSToolbar) -> Retained<NSArray<NSString>> {
            all_ids()
        }
    }
);

fn all_ids() -> Retained<NSArray<NSString>> {
    let mut v: Vec<_> = ITEMS.iter().map(|id| identifier(id)).collect();
    v.push(sidebar_separator());
    NSArray::from_retained_slice(&v)
}

/// What the toolbar starts with: the stopped layout (the window sets the
/// real one on its first refresh).
fn default_ids() -> Retained<NSArray<NSString>> {
    let v = with_separator(&[tb::SHOW_LIBRARY, tb::TITLE, tb::GAP, tb::POWER_ON], true);
    NSArray::from_retained_slice(&v)
}

/// The toolbar and its delegate, which the caller keeps (the toolbar holds it weakly).
pub fn build(mtm: MainThreadMarker) -> (Retained<NSToolbar>, Retained<Delegate>) {
    let delegate: Retained<Delegate> = {
        let this = mtm.alloc::<Delegate>().set_ivars(());
        // SAFETY: NSObject's plain init.
        unsafe { msg_send![super(this), init] }
    };
    let toolbar = NSToolbar::initWithIdentifier(mtm.alloc(), &ns("iris.main"));
    toolbar.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
    toolbar.setDisplayMode(NSToolbarDisplayMode::IconOnly);
    toolbar.setAllowsUserCustomization(false);
    (toolbar, delegate)
}
