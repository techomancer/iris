//! Preferences: the app-wide settings of `controller::preferences`. The Mac
//! window has a tab per group; the sheet shows the groups one under another,
//! each under its title, as iPadOS's settings pages do.

use objc2::rc::Retained;
use objc2::MainThreadMarker;
use objc2_core_foundation::CGSize;
use objc2_ui_kit::{UIStackView, UIViewController};
use iris_gui_core::controller::app::AppController;
use iris_gui_core::controller::preferences::{tabs, Tab};

use crate::form::{self, Form};
use crate::panels::Which;
use crate::sheet::Sheet;
use crate::ui::{self, view};

pub struct PrefsSheet {
    pub vc: Retained<UIViewController>,
    #[allow(dead_code)]
    sheet: Sheet,
    body: Retained<UIStackView>,
    /// Each group's id and form, in order.
    groups: Vec<(&'static str, Form)>,
    /// The groups as drawn; `None` until every row is.
    last: Option<Vec<Tab>>,
}

impl PrefsSheet {
    pub fn new(mtm: MainThreadMarker) -> Self {
        let sheet = Sheet::new(mtm, &t!("prefs-window-title"), Which::Prefs);
        sheet.vc.setPreferredContentSize(CGSize::new(560.0, 520.0));
        let body = ui::stack(&[], true, 28.0);
        ui::set_id(&body, "prefs.window");
        form::scrolling(&sheet.view(), &body, None);
        Self { vc: sheet.vc.clone(), sheet, body, groups: Vec::new(), last: None }
    }

    /// Bring the sheet in line with the preferences. Cheap when nothing
    /// changed: called on every tick.
    pub fn refresh(&mut self, _mtm: MainThreadMarker, app: &AppController) {
        let now = tabs(app.prefs());
        if self.last.as_ref() == Some(&now) {
            return;
        }
        let same_groups = self.groups.len() == now.len() && self.groups.iter().zip(&now).all(|((id, _), t)| *id == t.id);
        if !same_groups {
            // A different set of groups: start again rather than add to the old.
            form::clear(&self.body);
            self.groups.clear();
            for tab in &now {
                let form = Form::new();
                let title = ui::heading(&tab.title, 15.0);
                let group = ui::stack(&[view(&title), form::card(&[view(&form.stack)])], true, 8.0);
                self.body.addArrangedSubview(&group);
                self.groups.push((tab.id, form));
            }
        }
        let mut done = true;
        for (tab, (_, form)) in now.iter().zip(&mut self.groups) {
            done &= form.show(&tab.fields);
        }
        if done {
            self.last = Some(now);
        } else {
            self.last = None;
            form::refresh_soon();
        }
    }
}
