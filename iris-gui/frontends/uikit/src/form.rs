//! The form renderer shared by the machine settings, the New Machine wizard,
//! the blank-image form and Preferences: each `Field` drawn with UIKit's own
//! controls, as the AppKit shell's `field_view` draws it with AppKit's.
//!
//! A control reports its new value to `app::setting` under its controller id
//! (`settings::control_id(..)`, or the field's id), which routes it by prefix.
//! Text commits when editing ends, so a value half typed is never applied.
//!
//! A [`Form`] keeps the rows it drew and redraws only those whose field
//! changed, and never one being edited: a focused text field rebuilt under
//! the user would lose what they type and the keyboard with it.

use std::cell::Cell;
use std::rc::Rc;
use std::time::Duration;

use objc2::rc::Retained;
use objc2_foundation::{NSArray, NSDate, NSTimeZone};
use objc2_ui_kit::{
    NSDirectionalEdgeInsets, NSLineBreakMode, NSTextAlignment, UIButton, UIButtonConfiguration, UIButtonConfigurationSize,
    UIColor, UIControl, UIControlContentHorizontalAlignment, UIControlEvents, UIDatePicker, UIDatePickerMode,
    UIDatePickerStyle, UIFont, UIImageView, UIKeyboardType, UILabel, UILayoutConstraintAxis, UIMenu,
    UIMenuElementAttributes, UIMenuOptions, UIScrollView,
    UISegmentedControl, UISlider, UIStackView, UIStackViewAlignment, UIStackViewDistribution, UIStepper, UISwitch,
    UITextAutocapitalizationType, UITextAutocorrectionType, UITextBorderStyle, UITextField, UITextInputTraits,
    UITextSmartDashesType, UITextSmartQuotesType, UITextSpellCheckingType, UITextView, UIView, UIViewContentMode, UIWindow,
};
use iris_gui_core::controller::icons::Icon;
use iris_gui_core::controller::settings::{
    control_id, disk_kind_index, disk_kind_labels, forward_menu, part, DiskRow, Field, FieldKind, ForwardRow, Value,
};
use iris_gui_core::controller::suspend::picked_name;
use iris_gui_core::controller::{Enabled, Severity};

use crate::ui::{self, ns, view};

/// A changer disc's Remove button: its slot's id with this suffix, which
/// `SettingsSheet::action` turns into an empty path (out of the changer).
pub const CLEAR_DISC: &str = "#clear";

/// The memory slider's part id (its value is an index into the stops, not
/// megabytes, so it is never reported under it).
const MEMORY_SLIDER: &str = "slider";

const H: UILayoutConstraintAxis = UILayoutConstraintAxis::Horizontal;

/// Report a control's new value to the shell.
pub fn report(id: &str, value: Value) {
    crate::app::setting(id.to_string(), value);
}

thread_local! {
    /// Whether a refresh is already queued by [`refresh_soon`].
    static SOON: Cell<bool> = const { Cell::new(false) };
}

/// Refresh the views shortly: a form left a row alone because it was being
/// edited, and nothing else may ask for a refresh once editing ends (a
/// stopped machine does not tick). One request at a time.
pub fn refresh_soon() {
    if SOON.with(|s| s.replace(true)) {
        return;
    }
    crate::app::after(Duration::from_millis(400), || {
        SOON.with(|s| s.set(false));
        crate::app::refresh();
    });
}

/// Whether `v` or anything in it has the keyboard.
pub fn editing(v: &UIView) -> bool {
    v.isFirstResponder() || v.subviews().iter().any(|s| editing(&s))
}

/// A view that takes up the free room in a row.
pub fn spacer() -> Retained<UIView> {
    let s = UIView::new(ui::mtm());
    s.setContentHuggingPriority_forAxis(1.0, H);
    s
}

/// A horizontal row of `views`.
pub fn line(views: &[Retained<UIView>]) -> Retained<UIView> {
    view(&ui::stack(views, false, 8.0))
}

/// `views` on a rounded card, as a grouped table's cells look.
pub fn card(views: &[Retained<UIView>]) -> Retained<UIView> {
    let s = ui::stack(views, true, 10.0);
    s.setLayoutMarginsRelativeArrangement(true);
    s.setDirectionalLayoutMargins(NSDirectionalEdgeInsets { top: 12.0, leading: 14.0, bottom: 12.0, trailing: 14.0 });
    s.setBackgroundColor(Some(&UIColor::secondarySystemGroupedBackgroundColor()));
    s.layer().setCornerRadius(10.0);
    view(&s)
}

/// A field's name on the left and its control on the right, the name
/// wrapping onto more lines rather than squeezing the control.
pub fn beside(name: &str, control: Retained<UIView>) -> Retained<UIView> {
    let l = ui::label(name);
    l.setContentHuggingPriority_forAxis(1.0, H);
    l.setContentCompressionResistancePriority_forAxis(250.0, H);
    control.setContentCompressionResistancePriority_forAxis(760.0, H);
    let s = ui::stack(&[view(&l), control], false, 12.0);
    view(&s)
}

/// Put `content` in a scroll view filling `root`, with margins. `footer`,
/// if given, stays under it; whichever is lowest sits on the keyboard when
/// it shows, so the field being edited can be scrolled into view.
pub fn scrolling(root: &UIView, content: &UIView, footer: Option<&UIView>) -> Retained<UIScrollView> {
    let scroll = UIScrollView::new(ui::mtm());
    scroll.setTranslatesAutoresizingMaskIntoConstraints(false);
    root.addSubview(&scroll);
    let safe = root.safeAreaLayoutGuide();
    let keyboard = root.keyboardLayoutGuide();
    scroll.leadingAnchor().constraintEqualToAnchor(&safe.leadingAnchor()).setActive(true);
    scroll.trailingAnchor().constraintEqualToAnchor(&safe.trailingAnchor()).setActive(true);
    scroll.topAnchor().constraintEqualToAnchor(&safe.topAnchor()).setActive(true);
    match footer {
        Some(f) => {
            f.setTranslatesAutoresizingMaskIntoConstraints(false);
            root.addSubview(f);
            f.leadingAnchor().constraintEqualToAnchor(&safe.leadingAnchor()).setActive(true);
            f.trailingAnchor().constraintEqualToAnchor(&safe.trailingAnchor()).setActive(true);
            f.bottomAnchor().constraintEqualToAnchor(&keyboard.topAnchor()).setActive(true);
            scroll.bottomAnchor().constraintEqualToAnchor(&f.topAnchor()).setActive(true);
        }
        None => scroll.bottomAnchor().constraintEqualToAnchor(&keyboard.topAnchor()).setActive(true),
    }
    content.setTranslatesAutoresizingMaskIntoConstraints(false);
    scroll.addSubview(content);
    let guide = scroll.contentLayoutGuide();
    let frame = scroll.frameLayoutGuide();
    content.topAnchor().constraintEqualToAnchor_constant(&guide.topAnchor(), 20.0).setActive(true);
    content.bottomAnchor().constraintEqualToAnchor_constant(&guide.bottomAnchor(), -20.0).setActive(true);
    content.leadingAnchor().constraintEqualToAnchor_constant(&frame.leadingAnchor(), 20.0).setActive(true);
    content.trailingAnchor().constraintEqualToAnchor_constant(&frame.trailingAnchor(), -20.0).setActive(true);
    scroll
}

/// Remove every arranged view from `s`.
pub fn clear(s: &UIStackView) {
    for v in s.arrangedSubviews().iter() {
        v.removeFromSuperview();
    }
}

/// A bordered button that reports `Value::Bool(true)` under `id`.
pub fn push(id: &str, title: &str) -> Retained<UIButton> {
    let config = UIButtonConfiguration::grayButtonConfiguration(ui::mtm());
    config.setTitle(Some(&ns(title)));
    config.setButtonSize(UIButtonConfigurationSize::Small);
    let b = UIButton::buttonWithConfiguration_primaryAction(&config, None);
    b.setContentHuggingPriority_forAxis(750.0, H);
    ui::set_id(&b, id);
    let id = id.to_string();
    ui::on(&b, UIControlEvents::PrimaryActionTriggered, move |c| {
        end_editing(c);
        report(&id, Value::Bool(true));
    });
    b
}

/// End any edit in the sheet holding `v`, so what was typed is reported
/// before a button's own report acts on it (Continue, Create, Apply). Only
/// the sheet: the guest's screen beside it may hold the keyboard.
pub fn end_editing(v: &UIView) {
    let mut top = objc2::Message::retain(v);
    while let Some(up) = top.superview() {
        if up.downcast_ref::<UIWindow>().is_some() {
            break;
        }
        top = up;
    }
    top.endEditing(true);
}

/// A switch that reports `Value::Bool` under `id`.
pub fn switch(id: &str, on: bool) -> Retained<UISwitch> {
    let s = UISwitch::new(ui::mtm());
    s.setOn(on);
    ui::set_id(&s, id);
    let id = id.to_string();
    ui::on(&s, UIControlEvents::ValueChanged, move |c| {
        if let Some(s) = c.downcast_ref::<UISwitch>() {
            report(&id, Value::Bool(s.isOn()));
        }
    });
    s
}

/// A switch with its title on the left, as iPadOS's settings draw one, and
/// what the Mac's tooltip says as its spoken hint.
pub fn checkbox(id: &str, title: &str, on: bool, tip: Option<&str>) -> Retained<UIView> {
    let s = switch(id, on);
    named(&s, title);
    if let Some(t) = tip {
        hint(&s, t);
    }
    beside(title, view(&s))
}

/// The name VoiceOver reads for a control whose title is a label beside it.
fn named(v: &UIView, name: &str) {
    use objc2_ui_kit::NSObjectUIAccessibility;
    v.setAccessibilityLabel(Some(&ns(name)), ui::mtm());
}

/// A pop-up button over `options` that reports the chosen index.
pub fn popup(id: &str, options: &[String], selected: usize) -> Retained<UIButton> {
    grouped_popup(id, &[(String::new(), options.to_vec())], selected)
}

/// A pop-up button whose options come in titled groups (an empty title:
/// none). The index it reports counts the options alone, group after group,
/// as `FieldKind::GroupedChoice` says.
fn grouped_popup(id: &str, groups: &[(String, Vec<String>)], selected: usize) -> Retained<UIButton> {
    let mtm = ui::mtm();
    let mut items = Vec::new();
    let mut index = 0usize;
    for (title, options) in groups {
        let mut group = Vec::new();
        for o in options {
            let (id, i) = (id.to_string(), index);
            let a = ui::action(o, None, move || report(&id, Value::Index(i)));
            ui::checked(&a, i == selected);
            group.push(ui::element(a));
            index += 1;
        }
        if title.is_empty() {
            items.extend(group);
        } else {
            let m = UIMenu::menuWithTitle_image_identifier_options_children(
                &ns(title),
                None,
                None,
                UIMenuOptions::DisplayInline,
                &NSArray::from_retained_slice(&group),
                mtm,
            );
            items.push(Retained::into_super(m));
        }
    }
    let config = UIButtonConfiguration::grayButtonConfiguration(mtm);
    config.setButtonSize(UIButtonConfigurationSize::Small);
    let b = UIButton::buttonWithConfiguration_primaryAction(&config, None);
    b.setMenu(Some(&ui::menu("", None, items)));
    b.setShowsMenuAsPrimaryAction(true);
    // The button shows the chosen option, and choosing one moves the check.
    b.setChangesSelectionAsPrimaryAction(true);
    b.setContentHuggingPriority_forAxis(750.0, H);
    ui::set_id(&b, id);
    b
}

/// A segmented control over a few short `options`, reporting the index.
fn segmented(id: &str, options: &[String], selected: usize) -> Retained<UISegmentedControl> {
    let seg = UISegmentedControl::new(ui::mtm());
    for (i, o) in options.iter().enumerate() {
        seg.insertSegmentWithTitle_atIndex_animated(Some(&ns(o)), i, false);
    }
    seg.setSelectedSegmentIndex(selected as isize);
    ui::set_id(&seg, id);
    let id = id.to_string();
    ui::on(&seg, UIControlEvents::ValueChanged, move |c| {
        if let Some(s) = c.downcast_ref::<UISegmentedControl>() {
            report(&id, Value::Index(s.selectedSegmentIndex().max(0) as usize));
        }
    });
    seg
}

/// A text box for names, paths and addresses: nothing corrected or
/// capitalised behind the user's back.
fn plain_text_field(id: &str, value: &str, placeholder: &str, keyboard: UIKeyboardType) -> Retained<UITextField> {
    let f = UITextField::new(ui::mtm());
    f.setBorderStyle(UITextBorderStyle::RoundedRect);
    f.setText(Some(&ns(value)));
    f.setPlaceholder(Some(&ns(placeholder)));
    f.setAutocorrectionType(UITextAutocorrectionType::No);
    f.setAutocapitalizationType(UITextAutocapitalizationType::None);
    f.setSpellCheckingType(UITextSpellCheckingType::No);
    f.setSmartQuotesType(UITextSmartQuotesType::No);
    f.setSmartDashesType(UITextSmartDashesType::No);
    f.setKeyboardType(keyboard);
    f.setContentHuggingPriority_forAxis(1.0, H);
    ui::set_id(&f, id);
    // An action for this event makes Return end editing, which commits.
    ui::on(&f, UIControlEvents::EditingDidEndOnExit, |_| {});
    f
}

fn field_text(c: &UIControl) -> Option<(Retained<UITextField>, String)> {
    let t = c.downcast_ref::<UITextField>()?;
    let text = t.text().map(|s| s.to_string()).unwrap_or_default();
    Some((objc2::Message::retain(t), text))
}

/// A text box that reports `Value::Text` when editing ends with a change.
pub fn text_field(id: &str, value: &str, placeholder: &str, keyboard: UIKeyboardType) -> Retained<UITextField> {
    let f = plain_text_field(id, value, placeholder, keyboard);
    let (id, was) = (id.to_string(), value.to_string());
    ui::on(&f, UIControlEvents::EditingDidEnd, move |c| {
        let Some((_, now)) = field_text(c) else { return };
        if now != was {
            report(&id, Value::Text(now));
        } else {
            // Rows left alone while this was edited can be drawn now.
            refresh_soon();
        }
    });
    f
}

/// A file's path: a text box, or for a file picked elsewhere its name alone
/// (the folders above it are the system's and say nothing), with a button to
/// take it out if `clears`. An empty text is reported then.
fn path_field(id: &str, path: &str, clears: bool) -> Vec<Retained<UIView>> {
    use objc2_ui_kit::NSObjectUIAccessibility;
    let Some(name) = picked_name(path) else {
        return vec![view(&text_field(id, path, "", UIKeyboardType::URL))];
    };
    let l = one_line(&name);
    // It takes the room the buttons leave, and gives way before they do.
    l.setContentHuggingPriority_forAxis(1.0, H);
    l.setContentCompressionResistancePriority_forAxis(250.0, H);
    ui::set_id(&l, id);
    let mut parts = vec![view(&l)];
    if clears {
        let config = UIButtonConfiguration::plainButtonConfiguration(ui::mtm());
        config.setImage(ui::symbol("xmark.circle.fill").as_deref());
        let b = UIButton::buttonWithConfiguration_primaryAction(&config, None);
        b.setContentHuggingPriority_forAxis(750.0, H);
        b.setAccessibilityLabel(Some(&ns(&t!("ipad-clear-file", name = name.as_str()))), ui::mtm());
        ui::set_id(&b, &format!("{id}{CLEAR_DISC}"));
        let id = id.to_string();
        ui::on(&b, UIControlEvents::PrimaryActionTriggered, move |c| {
            end_editing(c);
            report(&id, Value::Text(String::new()));
        });
        parts.push(view(&b));
    }
    parts
}

/// A text box for a number, reported as `Value::Number` when editing ends.
/// No range check here: the controller clamps what is typed. Text that is
/// no number puts the old value back.
fn number_field(id: &str, value: f64, fraction: bool) -> Retained<UITextField> {
    let was = if fraction { format!("{value}") } else { format!("{}", value.round() as i64) };
    let keyboard = if fraction { UIKeyboardType::DecimalPad } else { UIKeyboardType::NumberPad };
    let f = plain_text_field(id, &was, "", keyboard);
    f.setTextAlignment(NSTextAlignment::Right);
    f.setContentHuggingPriority_forAxis(750.0, H);
    f.widthAnchor().constraintEqualToConstant(96.0).setActive(true);
    let id = id.to_string();
    ui::on(&f, UIControlEvents::EditingDidEnd, move |c| {
        let Some((t, now)) = field_text(c) else { return };
        // A decimal pad types the locale's separator.
        match now.trim().replace(',', ".").parse::<f64>() {
            Ok(n) if now.trim() != was => report(&id, Value::Number(n)),
            Ok(_) => refresh_soon(),
            Err(_) => {
                t.setText(Some(&ns(&was)));
                refresh_soon();
            }
        }
    });
    f
}

/// Arrows beside a number box, for ranges small enough to step through.
fn stepper(id: &str, value: f64, min: f64, max: f64, step: f64) -> Retained<UIStepper> {
    let s = UIStepper::new(ui::mtm());
    s.setMinimumValue(min);
    s.setMaximumValue(max);
    s.setStepValue(step);
    s.setValue(value);
    // Each step redraws the form, which would cut a held repeat short.
    s.setAutorepeat(false);
    ui::set_id(&s, &control_id(id, None, Some("stepper")));
    let id = id.to_string();
    ui::on(&s, UIControlEvents::ValueChanged, move |c| {
        if let Some(s) = c.downcast_ref::<UIStepper>() {
            report(&id, Value::Number(s.value()));
        }
    });
    s
}

/// An amount of memory: a slider with a stop at each amount
/// (`settings::memory_stops`), and a box to type any amount the machine can
/// hold. The box follows the slider as it moves; the amount is reported
/// once the slider is let go, since every report redraws the form.
fn memory(id: &str, mb: u32, stops: &[u32]) -> Retained<UIView> {
    let at = stops.iter().position(|t| *t >= mb).unwrap_or(stops.len().saturating_sub(1));
    let last = stops.len().saturating_sub(1).max(1);
    let slider = UISlider::new(ui::mtm());
    slider.setMinimumValue(0.0);
    slider.setMaximumValue(last as f32);
    slider.setValue(at as f32);
    slider.setContinuous(true);
    slider.setContentHuggingPriority_forAxis(1.0, H);
    ui::set_id(&slider, &control_id(id, None, Some(MEMORY_SLIDER)));
    let field = number_field(id, mb as f64, false);
    let stops: Rc<Vec<u32>> = Rc::new(stops.to_vec());
    let sent = Rc::new(Cell::new(mb));
    let send = {
        let id = id.to_string();
        move |sent: &Cell<u32>, mb: u32| {
            if sent.replace(mb) != mb {
                report(&id, Value::Number(mb as f64));
            }
        }
    };
    let stop_of = {
        let stops = stops.clone();
        move |s: &UISlider| {
            let i = (s.value().round().max(0.0) as usize).min(stops.len().saturating_sub(1));
            stops.get(i).map(|mb| (i, *mb))
        }
    };
    {
        let (field, sent, send, stop_of) = (field.clone(), sent.clone(), send.clone(), stop_of.clone());
        ui::on(&slider, UIControlEvents::ValueChanged, move |c| {
            let Some(s) = c.downcast_ref::<UISlider>() else { return };
            let Some((_, mb)) = stop_of(s) else { return };
            field.setText(Some(&ns(&mb.to_string())));
            // Moved without a finger (VoiceOver, a keyboard): set it now.
            if !s.isTracking() {
                send(&sent, mb);
            }
        });
    }
    ui::on(
        &slider,
        UIControlEvents::TouchUpInside | UIControlEvents::TouchUpOutside | UIControlEvents::TouchCancel,
        move |c| {
            let Some(s) = c.downcast_ref::<UISlider>() else { return };
            let Some((i, mb)) = stop_of(s) else { return };
            s.setValue(i as f32);
            send(&sent, mb);
        },
    );
    line(&[view(&slider), view(&field), view(&ui::secondary("MB"))])
}

/// A moment in UTC: that is what the machine's clock chip keeps, so no host
/// time zone comes into it. The compact picker edits in a popover; the
/// moment is reported when it closes, not at every turn of a wheel.
fn date_time(id: &str, value: i64, min: i64, max: i64) -> Retained<UIView> {
    let d = UIDatePicker::new(ui::mtm());
    d.setDatePickerMode(UIDatePickerMode::DateAndTime);
    d.setPreferredDatePickerStyle(UIDatePickerStyle::Compact);
    d.setTimeZone(NSTimeZone::timeZoneWithAbbreviation(&ns("UTC")).as_deref());
    let date = |secs: i64| NSDate::dateWithTimeIntervalSince1970(secs as f64);
    d.setMinimumDate(Some(&date(min)));
    d.setMaximumDate(Some(&date(max)));
    d.setDate(&date(value));
    ui::set_id(&d, id);
    let open = Rc::new(Cell::new(false));
    let send = {
        let id = id.to_string();
        move |c: &UIControl| {
            let Some(p) = c.downcast_ref::<UIDatePicker>() else { return };
            let secs = p.date().timeIntervalSince1970().round() as i64;
            if secs != value {
                report(&id, Value::Number(secs as f64));
            }
        }
    };
    {
        let open = open.clone();
        ui::on(&d, UIControlEvents::EditingDidBegin, move |_| open.set(true));
    }
    {
        let (open, send) = (open.clone(), send.clone());
        // A picker that edits in place (no popover) reports as it changes.
        ui::on(&d, UIControlEvents::ValueChanged, move |c| {
            if !open.get() {
                send(c);
            }
        });
    }
    ui::on(&d, UIControlEvents::EditingDidEnd, move |c| {
        open.set(false);
        send(c);
    });
    // The date and the time need most of an iPhone's width: the zone may
    // not squeeze them.
    d.setContentCompressionResistancePriority_forAxis(760.0, H);
    // The picker's frame fills a wide sheet whatever its hugging priority,
    // so its buttons go at the near end and the zone before them: after
    // them it would sit at the far end of the line.
    d.setContentHorizontalAlignment(UIControlContentHorizontalAlignment::Leading);
    let zone = ui::secondary(&t!("config-rtc-utc"));
    zone.setContentHuggingPriority_forAxis(750.0, H);
    line(&[view(&zone), view(&d)])
}

/// A note: an icon for its severity and the text beside it.
fn note(sev: &Severity, text: &str) -> Retained<UIView> {
    let (icon, color) = match sev {
        Severity::Info => (Icon::Info, UIColor::secondaryLabelColor()),
        Severity::Warning => (Icon::Warning, UIColor::systemOrangeColor()),
        Severity::Error => (Icon::Error, UIColor::systemRedColor()),
    };
    let iv = UIImageView::new(ui::mtm());
    iv.setImage(ui::icon(icon).as_deref());
    iv.setContentMode(UIViewContentMode::ScaleAspectFit);
    // SAFETY: a plain setter with a system colour.
    unsafe { iv.setTintColor(Some(&color)) };
    iv.setContentHuggingPriority_forAxis(750.0, H);
    let l = ui::label(text);
    l.setContentHuggingPriority_forAxis(1.0, H);
    l.setContentCompressionResistancePriority_forAxis(250.0, H);
    let s = ui::stack(&[view(&iv), view(&l)], false, 8.0);
    s.setAlignment(UIStackViewAlignment::Top);
    view(&s)
}

/// A label in `color`.
fn colored(text: &str, color: &UIColor) -> Retained<UILabel> {
    let l = ui::label(text);
    // SAFETY: plain setters with a system colour and font.
    unsafe {
        l.setTextColor(Some(color));
        l.setFont(Some(&UIFont::systemFontOfSize(13.0)));
    }
    l
}

/// A small grey label of a fixed width, naming what follows it on a line.
fn caption(text: &str, width: f64) -> Retained<UIView> {
    let l = ui::secondary(text);
    l.widthAnchor().constraintEqualToConstant(width).setActive(true);
    view(&l)
}

/// Give `v` a spoken hint: the Mac's tooltip, which a touch screen cannot show.
fn hint(v: &UIView, text: &str) {
    use objc2_ui_kit::NSObjectUIAccessibility;
    v.setAccessibilityHint(Some(&ns(text)), ui::mtm());
}

/// Disable every control under `v`.
fn disable(v: &UIView) {
    if let Some(c) = v.downcast_ref::<UIControl>() {
        c.setEnabled(false);
    }
    if let Some(t) = v.downcast_ref::<UITextView>() {
        t.setEditable(false);
    }
    if let Some(l) = v.downcast_ref::<UILabel>() {
        l.setEnabled(false);
    }
    for s in v.subviews().iter() {
        disable(&s);
    }
}

/// Where a field's name goes.
enum Place {
    /// On the left, the control on the right.
    Beside,
    /// Above the control, which takes the whole width.
    Above,
    /// Above, as a heading: the wide tables and the TOML editor.
    Heading,
    /// Nowhere: the control carries it (a button), or there is none.
    Alone,
}

/// One field, drawn by kind: its name, its control, then a line saying why
/// it is disabled or, failing that, its help (no tooltips on a touch screen).
/// The TOML editor's text view lands in `toml`, for Apply.
pub fn field_view(f: &Field, toml: &mut Option<Retained<UITextView>>) -> Retained<UIView> {
    let id = f.id;
    let (control, place): (Retained<UIView>, Place) = match &f.kind {
        FieldKind::Choice { options, selected } => (view(&popup(id, options, *selected)), Place::Beside),
        FieldKind::GroupedChoice { groups, selected } => (view(&grouped_popup(id, groups, *selected)), Place::Beside),
        FieldKind::Toggle(on) => {
            let s = switch(id, *on);
            named(&s, &f.label);
            (view(&s), Place::Beside)
        }
        FieldKind::Text { value, placeholder, .. } => {
            (view(&text_field(id, value, placeholder, UIKeyboardType::Default)), Place::Above)
        }
        FieldKind::Number { value, min, max, step, unit } => {
            let mut parts = vec![view(&number_field(id, *value, *step < 1.0))];
            if !unit.is_empty() {
                parts.push(view(&ui::secondary(unit)));
            }
            // Arrows only where a few taps cover the range; a box suits the rest.
            if *step >= 1.0 && max > min && (max - min) / step <= 64.0 {
                parts.push(view(&stepper(id, *value, *min, *max, *step)));
            }
            (line(&parts), Place::Beside)
        }
        FieldKind::DateTime { value, min, max } => (date_time(id, *value, *min, *max), Place::Above),
        FieldKind::Action => (line(&[view(&push(id, &f.label)), spacer()]), Place::Alone),
        FieldKind::Memory { mb, stops, .. } => (memory(id, *mb, stops), Place::Above),
        FieldKind::Path { value, .. } => {
            let mut parts = path_field(id, value, true);
            parts.push(view(&push(&control_id(id, None, Some(part::BROWSE)), &t!("common-browse"))));
            (line(&parts), Place::Above)
        }
        FieldKind::BankGrid { banks, sizes, summary } => {
            let labels: Vec<String> =
                sizes.iter().map(|mb| if *mb == 0 { t!("common-none") } else { format!("{mb} MB") }).collect();
            let cells: Vec<Retained<UIView>> = banks
                .iter()
                .enumerate()
                .map(|(i, mb)| {
                    let sel = sizes.iter().position(|s| s == mb).unwrap_or(0);
                    view(&popup(&control_id(id, Some(i), None), &labels, sel))
                })
                .collect();
            // Two banks to a line keeps eight banks readable.
            let mut lines: Vec<Retained<UIView>> = cells
                .chunks(2)
                .map(|c| {
                    let s = ui::stack(c, false, 8.0);
                    s.setDistribution(UIStackViewDistribution::FillEqually);
                    view(&s)
                })
                .collect();
            lines.push(view(&ui::secondary(summary)));
            (view(&ui::stack(&lines, true, 6.0)), Place::Above)
        }
        FieldKind::DiskTable(rows) => (disk_table(id, rows), Place::Heading),
        FieldKind::PortForwardTable(rows) => (forward_table(id, rows), Place::Heading),
        FieldKind::Toml { text } => (toml_editor(id, text, toml), Place::Heading),
        FieldKind::Note(sev, text) => {
            (note(sev, text), if f.label.is_empty() { Place::Alone } else { Place::Above })
        }
    };
    if !f.enabled.is_yes() {
        disable(&control);
    }
    let mut parts: Vec<Retained<UIView>> = Vec::new();
    match place {
        Place::Beside => parts.push(beside(&f.label, control)),
        Place::Above => {
            if !f.label.is_empty() {
                parts.push(view(&ui::label(&f.label)));
            }
            parts.push(control);
        }
        Place::Heading => {
            parts.push(view(&ui::heading(&f.label, 15.0)));
            parts.push(control);
        }
        Place::Alone => parts.push(control),
    }
    if let FieldKind::Text { error: Some(e), .. } = &f.kind {
        parts.push(view(&colored(e, &UIColor::systemRedColor())));
    }
    match (&f.enabled, &f.help) {
        (Enabled::No(reason), _) => parts.push(view(&colored(reason, &UIColor::secondaryLabelColor()))),
        (Enabled::Yes, Some(h)) => parts.push(view(&ui::secondary(h))),
        _ => {}
    }
    let s = ui::stack(&parts, true, 6.0);
    view(&s)
}

/// The whole config as TOML in a monospaced editor, with Apply.
fn toml_editor(id: &str, text: &str, toml: &mut Option<Retained<UITextView>>) -> Retained<UIView> {
    let tv = UITextView::new(ui::mtm());
    tv.setText(Some(&ns(text)));
    // SAFETY: plain setters with a system font.
    unsafe {
        tv.setFont(Some(&UIFont::monospacedSystemFontOfSize_weight(12.0, objc2_ui_kit::UIFontWeightRegular)));
    }
    tv.setAutocorrectionType(UITextAutocorrectionType::No);
    tv.setAutocapitalizationType(UITextAutocapitalizationType::None);
    tv.setSpellCheckingType(UITextSpellCheckingType::No);
    tv.setSmartQuotesType(UITextSmartQuotesType::No);
    tv.setSmartDashesType(UITextSmartDashesType::No);
    tv.setBackgroundColor(Some(&UIColor::secondarySystemGroupedBackgroundColor()));
    tv.layer().setCornerRadius(8.0);
    tv.heightAnchor().constraintEqualToConstant(320.0).setActive(true);
    ui::set_id(&tv, id);
    *toml = Some(tv.clone());
    // Apply ends the edit first (`push`), so the form then redraws the
    // editor with what the controller made of it.
    let apply = push(&control_id(id, None, Some(part::APPLY)), &t!("common-apply"));
    view(&ui::stack(&[view(&tv), line(&[spacer(), view(&apply)])], true, 8.0))
}

fn disk_table(id: &'static str, rows: &[DiskRow]) -> Retained<UIView> {
    let kinds = disk_kind_labels();
    let mut cards: Vec<Retained<UIView>> = Vec::new();
    for (r, d) in rows.iter().enumerate() {
        let at = |p: &str| control_id(id, Some(r), Some(p));
        let name = ui::heading(&format!("SCSI {}", d.name), 15.0);
        // The first line: what the target is, and Remove.
        let mut first = vec![view(&name), view(&popup(&at(part::KIND), &kinds, disk_kind_index(d)))];
        if d.scratch {
            first.push(view(&ui::secondary(&t!("settings-scratch"))));
        }
        first.push(spacer());
        first.push(view(&push(&at(part::REMOVE), &t!("config-remove"))));
        let mut lines = vec![line(&first)];
        if d.is_daynaport() {
            // An Ethernet card on the bus: its address and its own NAT
            // network, both optional.
            let mac = text_field(&at(part::MAC), &d.mac, "", UIKeyboardType::ASCIICapable);
            hint(&mac, &t!("config-scsi-mac-tip"));
            let subnet = text_field(&at(part::SUBNET), &d.subnet, "192.168.10.0/24", UIKeyboardType::NumbersAndPunctuation);
            hint(&subnet, &t!("config-scsi-subnet-tip"));
            lines.push(line(&[caption(&t!("config-scsi-mac"), 90.0), view(&mac)]));
            lines.push(line(&[caption(&t!("config-scsi-subnet"), 90.0), view(&subnet)]));
        } else {
            // The image's name has a line to itself: beside the buttons an
            // iPhone leaves it room for a few letters.
            lines.push(line(&path_field(&at(part::PATH), &d.path, true)));
            let mut buttons = vec![view(&push(&at(part::PICK), &t!("settings-choose")))];
            if d.is_disk() {
                let blank = push(&at(part::NEW_DISK), &t!("scsi-create-blank"));
                // Left to itself the title wraps, though the line has room.
                if let Some(config) = blank.configuration() {
                    config.setTitleLineBreakMode(NSLineBreakMode::ByTruncatingTail);
                    blank.setConfiguration(Some(&config));
                }
                buttons.push(view(&blank));
            }
            buttons.push(spacer());
            lines.push(line(&buttons));
        }
        // Copy-on-write only for what IRIX writes to an image: not a CD-ROM,
        // not a DaynaPort.
        if d.can_overlay() && !d.is_daynaport() {
            lines.push(checkbox(&at(part::OVERLAY), &t!("settings-overlay"), d.overlay, Some(&t!("settings-overlay-tip"))));
        }
        if d.is_disk() {
            // A scratch volume is made empty at every start, so it has a
            // size instead of an image.
            lines.push(checkbox(&at(part::SCRATCH), &t!("config-scsi-scratch"), d.scratch, None));
            if d.scratch {
                let size = number_field(&at(part::SCRATCH_MB), d.scratch_mb as f64, false);
                let unit = ui::secondary(&t!("create-disk-size-unit"));
                lines.push(beside(&t!("create-disk-size"), line(&[view(&size), view(&unit)])));
            }
            let tip = t!("config-scsi-write-cache-tip");
            lines.push(checkbox(&at(part::WRITE_CACHE), &t!("config-scsi-write-cache"), d.write_cache, Some(&tip)));
        }
        if d.is_cdrom() {
            // The changer: the discs behind the one loaded now, each a slot
            // that reports `disc:<n>` (a path, or Choose for a picker).
            for (n, disc) in d.discs.iter().enumerate() {
                let slot = format!("{}{n}", part::DISC);
                let pick = push(&at(&slot), &t!("settings-choose"));
                let drop = push(&format!("{}{CLEAR_DISC}", at(&slot)), &t!("config-remove"));
                hint(&drop, &t!("config-scsi-disc-remove-tip"));
                let mut parts = vec![caption(&t!("config-scsi-changer-slot", n = n + 1), 70.0)];
                parts.extend(path_field(&at(&slot), disc, false));
                lines.push(line(&parts));
                // Under the slot's name, not its number: they are this slot's.
                lines.push(line(&[caption("", 70.0), view(&pick), view(&drop), spacer()]));
            }
            let add = push(&at(part::ADD_DISC), &t!("config-scsi-add-disc"));
            hint(&add, &t!("config-scsi-changer"));
            lines.push(line(&[view(&add), spacer()]));
        }
        if let Some(p) = &d.problem {
            lines.push(view(&colored(p, &UIColor::systemOrangeColor())));
        }
        cards.push(card(&lines));
    }
    cards.push(line(&[
        view(&push(&control_id(id, None, Some(part::ADD_DISK)), &t!("settings-add-disk"))),
        view(&push(&control_id(id, None, Some(part::ADD_CDROM)), &t!("settings-add-cdrom"))),
        spacer(),
    ]));
    view(&ui::stack(&cards, true, 10.0))
}

fn forward_table(id: &'static str, rows: &[ForwardRow]) -> Retained<UIView> {
    let protos = [t!("config-forward-tcp"), t!("config-forward-udp")];
    let mut cards: Vec<Retained<UIView>> = Vec::new();
    for (r, f) in rows.iter().enumerate() {
        let at = |p: &str| control_id(id, Some(r), Some(p));
        let proto = segmented(&at(part::TCP), &protos, if f.tcp { 0 } else { 1 });
        let remove = push(&at(part::REMOVE), &t!("config-remove"));
        let port = |p: &str, n: u16| {
            let t = text_field(&at(p), &n.to_string(), "", UIKeyboardType::NumberPad);
            t.setTextAlignment(NSTextAlignment::Right);
            t.widthAnchor().constraintEqualToConstant(80.0).setActive(true);
            t.setContentHuggingPriority_forAxis(750.0, H);
            view(&t)
        };
        let ports = line(&[
            view(&ui::secondary(&t!("config-forward-host"))),
            port(part::HOST, f.host_port),
            view(&ui::secondary(&t!("config-forward-guest"))),
            port(part::GUEST, f.guest_port),
            spacer(),
        ]);
        cards.push(card(&[
            line(&[view(&proto), spacer(), view(&remove)]),
            ports,
            checkbox(&at(part::ANY), &t!("config-forward-bind-any"), f.any_interface, None),
        ]));
    }
    cards.push(line(&[view(&forward_add_menu(id, rows)), spacer()]));
    view(&ui::stack(&cards, true, 10.0))
}

/// "Add Forward": a menu of the suggested forwards (a service already
/// forwarded is greyed out, saying so), then Custom. Each reports its index
/// in `forward_presets`, Custom the one past them.
fn forward_add_menu(id: &'static str, rows: &[ForwardRow]) -> Retained<UIButton> {
    let add = control_id(id, None, Some(part::ADD));
    let presets = forward_menu(rows);
    let mut items = Vec::new();
    for (i, (preset, enabled)) in presets.iter().enumerate() {
        let to = add.clone();
        let a = ui::action(&preset.label, None, move || report(&to, Value::Index(i)));
        match enabled {
            Enabled::Yes => a.setSubtitle(Some(&ns(&preset.tip))),
            Enabled::No(why) => {
                a.setAttributes(UIMenuElementAttributes::Disabled);
                a.setSubtitle(Some(&ns(why)));
            }
        }
        items.push(ui::element(a));
    }
    let custom = {
        let (to, n) = (add.clone(), presets.len());
        ui::action(&t!("config-forward-custom"), None, move || report(&to, Value::Index(n)))
    };
    let config = UIButtonConfiguration::grayButtonConfiguration(ui::mtm());
    config.setTitle(Some(&ns(&t!("config-forward-add"))));
    config.setImage(ui::symbol("plus").as_deref());
    config.setImagePadding(6.0);
    config.setButtonSize(UIButtonConfigurationSize::Small);
    let b = UIButton::buttonWithConfiguration_primaryAction(&config, None);
    b.setMenu(Some(&ui::menu("", None, vec![ui::section(items), ui::element(custom)])));
    b.setShowsMenuAsPrimaryAction(true);
    ui::set_id(&b, &add);
    b
}

/// A drawn field and its view.
struct Row {
    field: Field,
    view: Retained<UIView>,
}

/// A vertical form over a list of fields that redraws only what changed.
pub struct Form {
    pub stack: Retained<UIStackView>,
    rows: Vec<Row>,
    /// The TOML editor, while the form shows one.
    pub toml: Option<Retained<UITextView>>,
}

impl Form {
    pub fn new() -> Self {
        let stack = ui::stack(&[], true, 20.0);
        Self { stack, rows: Vec::new(), toml: None }
    }

    /// Show `fields`. A row whose field is unchanged stays as it is; a row
    /// being edited stays too, until editing ends. `false` while such a row
    /// waits: show the fields again later (see [`refresh_soon`]).
    pub fn show(&mut self, fields: &[Field]) -> bool {
        let mut old: Vec<Option<Row>> = self.rows.drain(..).map(Some).collect();
        let mut toml = self.toml.take();
        let mut rows = Vec::with_capacity(fields.len());
        let mut waiting = false;
        for f in fields {
            // The row drawn for this field before: the first unused one
            // with its id (notes share theirs).
            let prev = old.iter_mut().find(|r| r.as_ref().is_some_and(|r| r.field.id == f.id)).and_then(Option::take);
            match prev {
                Some(r) if r.field == *f => rows.push(r),
                Some(r) if editing(&r.view) => {
                    waiting = true;
                    rows.push(r);
                }
                stale => {
                    if let Some(r) = stale {
                        r.view.removeFromSuperview();
                    }
                    rows.push(Row { field: f.clone(), view: field_view(f, &mut toml) });
                }
            }
        }
        for r in old.into_iter().flatten() {
            r.view.removeFromSuperview();
        }
        // Put each row in its place; the rows kept are already in order.
        for (i, r) in rows.iter().enumerate() {
            let here = self.stack.arrangedSubviews();
            let placed = i < here.count() && std::ptr::eq(&*here.objectAtIndex(i), &*r.view);
            if !placed {
                self.stack.insertArrangedSubview_atIndex(&r.view, i);
            }
        }
        self.toml = if fields.iter().any(|f| matches!(f.kind, FieldKind::Toml { .. })) { toml } else { None };
        self.rows = rows;
        !waiting
    }
}

/// A label that keeps to one line, cutting a long value in the middle (a
/// path's start and its file name both matter).
pub fn one_line(text: &str) -> Retained<UILabel> {
    let l = ui::label(text);
    l.setNumberOfLines(1);
    l.setLineBreakMode(NSLineBreakMode::ByTruncatingMiddle);
    l
}
