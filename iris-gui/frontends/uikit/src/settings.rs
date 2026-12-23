//! The machine settings sheet, drawn from `AppController::settings_sections`.
//! Its first page lists the sections; choosing one pushes that section's
//! form on the sheet's navigation stack, as iPadOS's own settings do, where
//! the Mac window has the list down its left side.
//!
//! Each control's identifier is `settings::control_id(..)`. A control reports
//! to `app::setting` with its value; the sheet turns that into a
//! `SettingsAction` with `settings::action_for` and the shell dispatches it.
//! Edits apply at once (the app autosaves), so there is no OK or Cancel.

use objc2::rc::Retained;
use objc2::MainThreadMarker;
use objc2_core_foundation::CGSize;
use objc2_foundation::NSArray;
use objc2_ui_kit::{
    UIBarButtonItem, UIBarButtonSystemItem, UIButton, UIButtonConfiguration, UIColor, UIControlContentHorizontalAlignment,
    UIControlEvents, UIImageView, UIStackView, UIViewController,
};
use iris_gui_core::controller::app::AppController;
use iris_gui_core::controller::icons::Icon;
use iris_gui_core::controller::settings::{
    action_for, control_id, field as fid, part, FieldKind, ForwardRow, Section, SettingsAction, Value,
};

use crate::form::{self, Form};
use crate::panels::Which;
use crate::sheet::Sheet;
use crate::ui::{self, ns, view};

/// The id prefix of the section list's rows.
const PAGE: &str = "settings-page:";

/// One section's page, pushed over the list.
struct Detail {
    id: &'static str,
    vc: Retained<UIViewController>,
    form: Form,
    /// The section as drawn; `None` until every row is (one being edited
    /// waits for the edit to end).
    drawn: Option<Section>,
}

/// What the section list shows: rebuilt only when this changes.
type Listed = (Option<String>, Vec<(&'static str, String, String, Icon)>);

pub struct SettingsSheet {
    pub vc: Retained<UIViewController>,
    sheet: Sheet,
    list: Retained<UIStackView>,
    /// A section to show, asked for and not shown yet.
    want: Option<&'static str>,
    detail: Option<Detail>,
    listed: Option<Listed>,
    /// The sections as last read, for turning reports into actions.
    sections: Vec<Section>,
}

/// A Close button for a section's page (`page`): it ends any edit there
/// first, so what was typed is applied rather than lost with the sheet.
fn close_item(mtm: MainThreadMarker, page: &objc2_ui_kit::UIView) -> Retained<UIBarButtonItem> {
    let page = objc2::rc::Weak::from_retained(&objc2::Message::retain(page));
    let close = ui::action(&t!("common-close"), None, move || {
        if let Some(p) = page.load() {
            form::end_editing(&p);
        }
        crate::app::panel_closed(Which::Settings);
    });
    UIBarButtonItem::initWithBarButtonSystemItem_primaryAction(mtm.alloc(), UIBarButtonSystemItem::Close, Some(&close))
}

/// A row of the section list: its icon, title and summary, and a chevron.
fn section_row(mtm: MainThreadMarker, s: &Section) -> Retained<objc2_ui_kit::UIView> {
    let config = UIButtonConfiguration::plainButtonConfiguration(mtm);
    config.setTitle(Some(&ns(&s.title)));
    if !s.summary.is_empty() {
        config.setSubtitle(Some(&ns(&s.summary)));
    }
    config.setImage(ui::icon(s.icon).as_deref());
    config.setImagePadding(12.0);
    config.setBaseForegroundColor(Some(&UIColor::labelColor()));
    let b = UIButton::buttonWithConfiguration_primaryAction(&config, None);
    b.setContentHorizontalAlignment(UIControlContentHorizontalAlignment::Leading);
    b.setContentHuggingPriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
    let id = format!("{PAGE}{}", s.id);
    ui::set_id(&b, &id);
    ui::on(&b, UIControlEvents::PrimaryActionTriggered, move |_| form::report(&id, Value::Bool(true)));
    let chevron = UIImageView::new(mtm);
    chevron.setImage(ui::symbol_at("chevron.right", 13.0).as_deref());
    // SAFETY: a plain setter with a system colour.
    unsafe { chevron.setTintColor(Some(&UIColor::tertiaryLabelColor())) };
    form::line(&[view(&b), view(&chevron)])
}

impl SettingsSheet {
    /// `page` is a section to open at; without one the sheet shows the list
    /// of them, so that all are seen.
    pub fn new(mtm: MainThreadMarker, page: Option<&'static str>) -> Self {
        let sheet = Sheet::new(mtm, &t!("tb-settings"), Which::Settings);
        // Disk rows and the TOML editor want more room than a form sheet's.
        sheet.vc.setPreferredContentSize(CGSize::new(720.0, 780.0));
        let list = ui::stack(&[], true, 2.0);
        ui::set_id(&list, "settings.window");
        form::scrolling(&sheet.view(), &list, None);
        Self { vc: sheet.vc.clone(), sheet, list, want: page, detail: None, listed: None, sections: Vec::new() }
    }

    /// Show `page` (a section id); the next refresh pushes it.
    pub fn show_page(&mut self, page: &'static str) {
        self.want = Some(page);
    }

    /// The section-list row `id` was used: `Some(page)` when it named one.
    pub fn page_for(&self, id: &str) -> Option<&'static str> {
        let want = id.strip_prefix(PAGE)?;
        self.sections.iter().find(|s| s.id == want).map(|s| s.id)
    }

    /// The action a control's report means, from what the sheet shows.
    pub fn action(&self, id: &str, value: Value) -> Option<SettingsAction> {
        let mut disk_keys: Vec<u8> = Vec::new();
        let mut forwards: Vec<ForwardRow> = Vec::new();
        let mut sizes: Vec<u32> = Vec::new();
        for f in self.sections.iter().flat_map(|s| s.fields.iter()) {
            match &f.kind {
                FieldKind::DiskTable(rows) => disk_keys = rows.iter().map(|r| r.key).collect(),
                FieldKind::PortForwardTable(rows) => forwards = rows.clone(),
                FieldKind::BankGrid { sizes: s, .. } => sizes = s.clone(),
                _ => {}
            }
        }
        // A changer disc's Remove: an empty path takes it out.
        if let Some(slot) = id.strip_suffix(form::CLEAR_DISC) {
            return action_for(slot, Value::Text(String::new()), &disk_keys, &forwards);
        }
        let value = match value {
            // A bank's pop-up lists the sizes; the action takes megabytes.
            Value::Index(i) if id.starts_with(&format!("{}/", fid::BANKS)) => Value::Number(*sizes.get(i)? as f64),
            // Apply sends the editor's text.
            _ if id == control_id(fid::TOML, None, Some(part::APPLY)) => {
                let tv = self.detail.as_ref()?.form.toml.as_ref()?;
                Value::Text(tv.text().to_string())
            }
            v => v,
        };
        action_for(id, value, &disk_keys, &forwards)
    }

    /// Bring the sheet in line with the controller. Cheap when nothing
    /// changed: called on every tick while a machine runs.
    pub fn refresh(&mut self, mtm: MainThreadMarker, app: &AppController) {
        let name = app.selected().map(str::to_string);
        let sections = if name.is_some() { app.settings_sections() } else { Vec::new() };
        let nav = self.sheet.page.navigationController();
        // The user went back to the list with the navigation bar.
        if let (Some(d), Some(nav)) = (&self.detail, &nav) {
            if !nav.viewControllers().iter().any(|v| std::ptr::eq(&*v, &*d.vc)) {
                self.detail = None;
            }
        }
        if let Some(want) = self.want {
            if let Some(s) = sections.iter().find(|s| s.id == want) {
                self.want = None;
                self.open(mtm, s.id);
            } else if !sections.is_empty() {
                // Not a section this machine has.
                self.want = None;
            }
        }
        self.draw_list(mtm, &name, &sections);
        if let Some(d) = &mut self.detail {
            match sections.iter().find(|s| s.id == d.id) {
                Some(s) if d.drawn.as_ref() != Some(s) => {
                    d.vc.navigationItem().setTitle(Some(&ns(&s.title)));
                    if d.form.show(&s.fields) {
                        d.drawn = Some(s.clone());
                    } else {
                        form::refresh_soon();
                    }
                }
                Some(_) => {}
                // The machine has no such section any more (another machine,
                // or none): back to the list.
                None => {
                    if let Some(nav) = &nav {
                        nav.popToRootViewControllerAnimated(false);
                    }
                    self.detail = None;
                }
            }
        }
        self.sections = sections;
    }

    /// Push the page of section `id`, in place of any shown now.
    fn open(&mut self, mtm: MainThreadMarker, id: &'static str) {
        let Some(nav) = self.sheet.page.navigationController() else { return };
        if self.detail.as_ref().is_some_and(|d| d.id == id) {
            return;
        }
        let vc = UIViewController::new(mtm);
        let root = vc.view().expect("a view controller's view");
        root.setBackgroundColor(Some(&UIColor::systemGroupedBackgroundColor()));
        vc.navigationItem().setRightBarButtonItems(Some(&NSArray::from_retained_slice(&[close_item(mtm, &root)])));
        let form = Form::new();
        ui::set_id(&form.stack, "settings.page");
        form::scrolling(&root, &form.stack, None);
        // Animated only once the sheet is on screen; the first page is in
        // place when it appears.
        let shown = nav.presentingViewController().is_some();
        let stack = NSArray::from_retained_slice(&[self.sheet.page.clone(), vc.clone()]);
        nav.setViewControllers_animated(&stack, shown);
        self.detail = Some(Detail { id, vc, form, drawn: None });
    }

    fn draw_list(&mut self, mtm: MainThreadMarker, name: &Option<String>, sections: &[Section]) {
        let now: Listed =
            (name.clone(), sections.iter().map(|s| (s.id, s.title.clone(), s.summary.clone(), s.icon)).collect());
        if self.listed.as_ref() == Some(&now) {
            return;
        }
        let title = match name {
            Some(n) => t!("settings-window-title", name = n.as_str()),
            None => t!("tb-settings"),
        };
        self.sheet.page.navigationItem().setTitle(Some(&ns(&title)));
        form::clear(&self.list);
        if sections.is_empty() {
            self.list.addArrangedSubview(&ui::secondary(&t!("settings-no-machine")));
        } else {
            let rows: Vec<_> = sections.iter().map(|s| section_row(mtm, s)).collect();
            self.list.addArrangedSubview(&form::card(&rows));
        }
        self.listed = Some(now);
    }
}
