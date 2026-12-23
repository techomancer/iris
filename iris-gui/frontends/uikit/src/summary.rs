//! The selected machine's page while it is stopped: its last screen with a
//! play button, then Details (the hardware, and what is wrong) or Saved
//! States (a timeline with restore, rename and delete). Built from
//! `AppController::overview`, as the AppKit page is.

use objc2::rc::Retained;
use objc2_foundation::NSData;
use objc2_ui_kit::{
    NSObjectUIAccessibility, UIColor, UIControlEvents, UIImage, UIImageView, UILabel, UISegmentedControl, UIStackView, UIStackViewAlignment, UIView,
    UIViewContentMode,
};
use iris_gui_core::controller::commands::menu as m;
use iris_gui_core::controller::icons::Icon;
use iris_gui_core::controller::ids::{item, toolbar as tb};
use iris_gui_core::controller::overview::Overview;
use iris_gui_core::controller::session::{LightTarget, Picture};
use iris_gui_core::controller::suspend::{state_title, SUSPENDED};
use iris_gui_core::controller::Severity;

use crate::ui::{self, heading, label, mtm, ns, secondary, stack, view};

/// The widest the page's text runs.
const WIDTH: f64 = 720.0;

fn load(p: &Picture) -> Option<Retained<UIImage>> {
    let bytes = std::fs::read(&p.path).ok()?;
    UIImage::imageWithData(&NSData::with_bytes(&bytes))
}

fn picture(p: Option<&Picture>, w: f64, h: f64, fallback: Option<Retained<UIImage>>) -> Retained<UIImageView> {
    let iv = UIImageView::new(mtm());
    iv.setContentMode(UIViewContentMode::ScaleAspectFit);
    iv.setImage(p.and_then(load).or(fallback).as_deref());
    // SAFETY: a plain setter with a system colour.
    unsafe { iv.setTintColor(Some(&UIColor::secondaryLabelColor())) };
    iv.setTranslatesAutoresizingMaskIntoConstraints(false);
    iv.widthAnchor().constraintEqualToConstant(w).setActive(true);
    iv.heightAnchor().constraintEqualToConstant(h).setActive(true);
    iv
}

/// The last screen in a dark frame, with the start button over it.
fn preview(o: &Overview) -> Retained<UIView> {
    let holder = UIView::new(mtm());
    holder.setBackgroundColor(Some(&UIColor::colorWithWhite_alpha(0.0, 0.85)));
    holder.layer().setCornerRadius(10.0);
    holder.setClipsToBounds(true);
    holder.setTranslatesAutoresizingMaskIntoConstraints(false);
    let pic = UIImageView::new(mtm());
    pic.setContentMode(UIViewContentMode::ScaleAspectFit);
    let mut ratio = 3.0 / 4.0;
    if let Some(img) = o.preview.as_ref().and_then(load) {
        // SAFETY: a plain getter.
        let size = unsafe { img.size() };
        if size.width > 0.0 && size.height > 0.0 {
            ratio = size.height / size.width;
        }
        pic.setImage(Some(&img));
    }
    pic.setTranslatesAutoresizingMaskIntoConstraints(false);
    holder.addSubview(&pic);
    pin(&pic, &holder);
    holder.heightAnchor().constraintEqualToAnchor_multiplier(&holder.widthAnchor(), ratio).setActive(true);
    let w = holder.widthAnchor().constraintLessThanOrEqualToConstant(WIDTH);
    w.setPriority(750.0);
    w.setActive(true);
    let play = ui::command_button("", ui::symbol_at("play.circle.fill", 72.0), tb::POWER_ON);
    // SAFETY: a plain setter.
    unsafe { play.setTintColor(Some(&UIColor::colorWithWhite_alpha(1.0, 0.9))) };
    let start = if o.resumes { t!("tb-resume") } else { t!("tb-power-on") };
    play.setAccessibilityLabel(Some(&ns(&start)), mtm());
    play.setTranslatesAutoresizingMaskIntoConstraints(false);
    holder.addSubview(&play);
    play.centerXAnchor().constraintEqualToAnchor(&holder.centerXAnchor()).setActive(true);
    play.centerYAnchor().constraintEqualToAnchor(&holder.centerYAnchor()).setActive(true);
    // A suspended machine carries on rather than starts: in words, under the
    // button, on a ground of its own over whatever the last screen was.
    if o.resumes {
        let word = ui::command_button(&start, None, tb::POWER_ON);
        // SAFETY: plain setters with system colours.
        unsafe { word.setTintColor(Some(&UIColor::whiteColor())) };
        word.setBackgroundColor(Some(&UIColor::colorWithWhite_alpha(0.0, 0.6)));
        word.layer().setCornerRadius(12.0);
        word.setTranslatesAutoresizingMaskIntoConstraints(false);
        holder.addSubview(&word);
        word.centerXAnchor().constraintEqualToAnchor(&holder.centerXAnchor()).setActive(true);
        word.topAnchor().constraintEqualToAnchor(&play.bottomAnchor()).setActive(true);
    }
    holder
}

pub fn pin(v: &UIView, to: &UIView) {
    v.leadingAnchor().constraintEqualToAnchor(&to.leadingAnchor()).setActive(true);
    v.trailingAnchor().constraintEqualToAnchor(&to.trailingAnchor()).setActive(true);
    v.topAnchor().constraintEqualToAnchor(&to.topAnchor()).setActive(true);
    v.bottomAnchor().constraintEqualToAnchor(&to.bottomAnchor()).setActive(true);
}

fn rule() -> Retained<UIView> {
    let v = UIView::new(mtm());
    v.setBackgroundColor(Some(&UIColor::separatorColor()));
    v.setTranslatesAutoresizingMaskIntoConstraints(false);
    v.heightAnchor().constraintEqualToConstant(1.0).setActive(true);
    v
}

fn icon_view(icon: Icon, tint: Retained<UIColor>) -> Option<Retained<UIView>> {
    let img = ui::icon(icon)?;
    let iv = UIImageView::initWithImage(mtm().alloc(), Some(&img));
    // SAFETY: a plain setter.
    unsafe { iv.setTintColor(Some(&tint)) };
    iv.setTranslatesAutoresizingMaskIntoConstraints(false);
    iv.widthAnchor().constraintEqualToConstant(22.0).setActive(true);
    iv.setContentMode(UIViewContentMode::ScaleAspectFit);
    Some(view(&iv))
}

fn details(o: &Overview, slim: bool) -> Vec<Retained<UIView>> {
    let mut rows: Vec<Retained<UIView>> = Vec::new();
    for (sev, text) in &o.warnings {
        let (icon, tint) = match sev {
            Severity::Error => (Icon::Error, UIColor::systemOrangeColor()),
            Severity::Warning => (Icon::Warning, UIColor::systemOrangeColor()),
            Severity::Info => (Icon::Info, UIColor::tintColor()),
        };
        let mut parts: Vec<Retained<UIView>> = Vec::new();
        parts.extend(icon_view(icon, tint));
        parts.push(view(&label(text)));
        rows.push(view(&stack(&parts, false, 8.0)));
    }
    for r in &o.rows {
        let mut parts: Vec<Retained<UIView>> = Vec::new();
        parts.extend(icon_view(r.icon, UIColor::secondaryLabelColor()));
        let name: Retained<UILabel> = secondary(&r.label);
        name.setTranslatesAutoresizingMaskIntoConstraints(false);
        name.widthAnchor().constraintEqualToConstant(120.0).setActive(true);
        parts.push(view(&name));
        let value = label(&r.value);
        value.setNumberOfLines(2);
        value.setLineBreakMode(objc2_ui_kit::NSLineBreakMode::ByTruncatingMiddle);
        parts.push(view(&value));
        if !r.note.is_empty() {
            parts.push(view(&secondary(&r.note)));
        }
        if let Some(LightTarget::Disk { key } | LightTarget::CdRom { key }) = &r.target {
            if r.browsable {
                // Keeps its width: the path beside it gives way (it truncates
                // in the middle), not the button's title, which would wrap
                // inside a word.
                // On a slim page the picture alone: with its title there is
                // room for three letters of the path.
                let title = t!("ov-browse");
                let browse = ui::command_button(if slim { "" } else { &title }, ui::icon(Icon::BrowseFiles), &item::id(item::BROWSE_DISK, key));
                {
                    use objc2_ui_kit::NSObjectUIAccessibility;
                    browse.setAccessibilityLabel(Some(&ui::ns(&title)), ui::mtm());
                }
                browse.setContentCompressionResistancePriority_forAxis(1000.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
                parts.push(view(&browse));
            }
        }
        if r.convertible {
            if let Some(LightTarget::Disk { key }) = &r.target {
                parts.push(view(&ui::command_button(&t!("ov-convert"), None, &item::id(item::CONVERT_DISK, key))));
                parts.push(view(&ui::command_button(&t!("convert-keep"), None, &item::id(item::DECLINE_CONVERT, key))));
            }
        }
        rows.push(view(&stack(&parts, false, 10.0)));
    }
    rows.push(view(&ui::command_button(&t!("ov-edit-settings"), ui::icon(Icon::MachineSettings), tb::MACHINE_SETTINGS)));
    rows
}

/// One timeline row: a dot on the line, the picture, the words, the buttons.
fn timeline_row(dot: &str, pic: Retained<UIImageView>, title: &str, lines: &[String], buttons: Vec<Retained<UIView>>) -> Retained<UIView> {
    let mut parts: Vec<Retained<UIView>> = Vec::new();
    if let Some(img) = ui::symbol(dot) {
        let mark = UIImageView::initWithImage(mtm().alloc(), Some(&img));
        parts.push(view(&mark));
    }
    parts.push(view(&pic));
    let mut text: Vec<Retained<UIView>> = vec![view(&heading(title, 16.0))];
    for l in lines {
        text.push(view(&secondary(l)));
    }
    parts.push(view(&stack(&text, true, 2.0)));
    let spacer = UIView::new(mtm());
    spacer.setContentHuggingPriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
    parts.push(spacer);
    parts.extend(buttons);
    view(&stack(&parts, false, 14.0))
}

fn saved_states(o: &Overview) -> Vec<Retained<UIView>> {
    let (tw, th) = (120.0, 90.0);
    let mut rows: Vec<Retained<UIView>> = Vec::new();
    rows.push(timeline_row(
        "circle.circle",
        picture(o.preview.as_ref(), tw, th, ui::machine_image(o.icon, th * 0.8)),
        &t!("ov-current-state"),
        &if o.holds_states { vec![t!("ov-not-running"), t!("ov-save-while-running")] } else { vec![t!("ov-not-running")] },
        Vec::new(),
    ));
    if o.states.is_empty() {
        rows.push(rule());
        rows.push(view(&secondary(&t!("ov-no-states"))));
    }
    for s in &o.states {
        rows.push(rule());
        let when = s.saved.map(format_time).unwrap_or_default();
        let mut buttons = Vec::new();
        // The play button resumes a suspended machine; its state can only
        // be discarded here.
        if s.name != SUSPENDED {
            buttons.push(view(&ui::command_button("", ui::icon(Icon::Restore), &item::id(item::RESTORE_STATE, &s.name))));
            buttons.push(view(&ui::command_button("", ui::icon(Icon::Rename), &item::id(item::RENAME_STATE, &s.name))));
        }
        buttons.push(view(&ui::command_button("", ui::icon(Icon::Delete), &item::id(item::DELETE_STATE, &s.name))));
        rows.push(timeline_row(
            "circle",
            picture(s.picture.as_ref(), tw, th, ui::symbol_at("square.stack.3d.up", th / 3.0)),
            &state_title(&s.name),
            &[t!("ov-saved-at", when = when.as_str()), human(s.bytes)],
            buttons,
        ));
    }
    rows
}

/// The page for `o`, or the empty state; `tab` 0 is Details, 1 Saved States.
/// How wide the page is, which decides its shape. The page's own width, not
/// the screen's: it changes as the window is resized, the library is shown
/// beside it, or a foldable phone opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Width {
    /// A phone held upright: a button beside a path is its picture alone.
    Slim,
    #[default]
    Medium,
    /// The last screen on the left and the tab beside it, rather than one
    /// column.
    Wide,
}

impl Width {
    /// The shape for a page `points` wide.
    pub fn of(points: f64) -> Self {
        if points >= 980.0 {
            Width::Wide
        } else if points < 500.0 {
            Width::Slim
        } else {
            Width::Medium
        }
    }
}

pub fn build(o: Option<&Overview>, tab: usize, width: Width) -> Retained<UIStackView> {
    let wide = width == Width::Wide;
    let Some(o) = o else {
        let empty = stack(
            &[
                view(&secondary(&t!("ov-no-machine"))),
                view(&ui::command_button(&t!("tb-new-machine"), ui::icon(Icon::NewMachine), m::NEW_MACHINE)),
            ],
            true,
            12.0,
        );
        empty.setAlignment(UIStackViewAlignment::Center);
        return empty;
    };
    let mut rows: Vec<Retained<UIView>> = Vec::new();
    let title = stack(
        &[view(&heading(&o.name, 26.0)), view(&secondary(&o.spec))],
        true,
        2.0,
    );
    rows.push(view(&title));
    if let Some(s) = &o.state {
        rows.push(view(&secondary(s)));
    }
    let shown = preview(o);
    let states = if o.states.is_empty() { t!("ov-saved-states") } else { format!("{} ({})", t!("ov-saved-states"), o.states.len()) };
    let seg = UISegmentedControl::new(mtm());
    seg.insertSegmentWithTitle_atIndex_animated(Some(&ns(&t!("ov-details"))), 0, false);
    seg.insertSegmentWithTitle_atIndex_animated(Some(&ns(&states)), 1, false);
    seg.setSelectedSegmentIndex(tab.min(1) as isize);
    ui::on(&seg, UIControlEvents::ValueChanged, |c| {
        if let Some(s) = c.downcast_ref::<UISegmentedControl>() {
            crate::app::set_summary_tab(s.selectedSegmentIndex().max(0) as usize);
        }
    });
    let mut side: Vec<Retained<UIView>> = vec![view(&seg)];
    side.extend(if tab == 1 { saved_states(o) } else { details(o, width == Width::Slim) });
    if wide {
        // The picture takes what the tab column leaves.
        let column = stack(&side, true, 16.0);
        column.setAlignment(UIStackViewAlignment::Fill);
        column.setTranslatesAutoresizingMaskIntoConstraints(false);
        column.widthAnchor().constraintEqualToConstant(420.0).setActive(true);
        let left = stack(&[shown], true, 0.0);
        left.setAlignment(UIStackViewAlignment::Fill);
        let both = stack(&[view(&left), view(&column)], false, 28.0);
        both.setAlignment(UIStackViewAlignment::Top);
        rows.push(view(&both));
    } else {
        rows.push(shown);
        rows.extend(side);
    }
    let page = stack(&rows, true, 16.0);
    page.setAlignment(UIStackViewAlignment::Fill);
    ui::set_id(&page, "summary.page");
    page
}

fn human(n: u64) -> String {
    if n >= 1 << 30 {
        format!("{:.1} GB", n as f64 / (1u64 << 30) as f64)
    } else if n >= 1 << 20 {
        format!("{:.1} MB", n as f64 / (1u64 << 20) as f64)
    } else {
        format!("{} KB", n >> 10)
    }
}

/// A date in the user's locale.
fn format_time(secs: u64) -> String {
    let date = objc2_foundation::NSDate::dateWithTimeIntervalSince1970(secs as f64);
    objc2_foundation::NSDateFormatter::localizedStringFromDate_dateStyle_timeStyle(
        &date,
        objc2_foundation::NSDateFormatterStyle::MediumStyle,
        objc2_foundation::NSDateFormatterStyle::ShortStyle,
    )
    .to_string()
}
