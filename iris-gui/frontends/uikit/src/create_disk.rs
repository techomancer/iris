//! The blank-image form over `app.create_disk()`: the controller's fields
//! (drawn by the form renderer, reporting `create-disk.*` ids), a progress
//! bar with Cancel while the image is written, and Create. The sheet's
//! Close button asks the controller, which closes it.

use objc2::rc::Retained;
use objc2::MainThreadMarker;
use objc2_core_foundation::CGSize;
use objc2_ui_kit::{
    UIActivityIndicatorView, UIActivityIndicatorViewStyle, UIButton, UIButtonConfiguration, UIControlEvents, UILabel,
    UIProgressView, UIViewController,
};
use iris_gui_core::controller::create_disk::CreateDiskController;
use iris_gui_core::controller::settings::Value;

use crate::form::{self, Form};
use crate::panels::{id, Which};
use crate::sheet::Sheet;
use crate::ui::{self, ns, view};

pub struct CreateDiskSheet {
    pub vc: Retained<UIViewController>,
    #[allow(dead_code)]
    sheet: Sheet,
    form: Form,
    /// The fields as drawn; empty until every row is.
    shown: Vec<iris_gui_core::controller::settings::Field>,
    create: Retained<UIButton>,
    cancel: Retained<UIButton>,
    progress: Retained<UIProgressView>,
    spinner: Retained<UIActivityIndicatorView>,
    line: Retained<UILabel>,
    /// The job's line and fraction as drawn (`None`: no job).
    job: Option<(String, Option<f32>)>,
}

/// A button for one of the panel's ids, ending any edit first so a size
/// still being typed counts.
fn button(title: &str, id: &'static str, filled: bool) -> Retained<UIButton> {
    let mtm = ui::mtm();
    let config = if filled {
        UIButtonConfiguration::filledButtonConfiguration(mtm)
    } else {
        UIButtonConfiguration::grayButtonConfiguration(mtm)
    };
    config.setTitle(Some(&ns(title)));
    let b = UIButton::buttonWithConfiguration_primaryAction(&config, None);
    ui::set_id(&b, id);
    ui::on(&b, UIControlEvents::PrimaryActionTriggered, move |c| {
        form::end_editing(c);
        form::report(id, Value::Bool(true));
    });
    b
}

impl CreateDiskSheet {
    pub fn new(mtm: MainThreadMarker, name: &str) -> Self {
        let title = format!("{} \u{2014} {name}", t!("create-disk-title"));
        let sheet = Sheet::new(mtm, &title, Which::CreateDisk);
        sheet.vc.setPreferredContentSize(CGSize::new(600.0, 420.0));
        let form = Form::new();
        let progress = UIProgressView::new(mtm);
        progress.widthAnchor().constraintEqualToConstant(180.0).setActive(true);
        progress.setHidden(true);
        let spinner =
            UIActivityIndicatorView::initWithActivityIndicatorStyle(mtm.alloc(), UIActivityIndicatorViewStyle::Medium);
        spinner.setHidesWhenStopped(true);
        let line = ui::secondary("");
        let cancel = button(&t!("common-cancel"), id::CREATE_DISK_CANCEL, false);
        cancel.setHidden(true);
        let create = button(&t!("create-disk-create"), id::CREATE_DISK_CREATE, true);
        let bottom = form::line(&[view(&progress), view(&spinner), view(&line), form::spacer(), view(&cancel), view(&create)]);
        let content = ui::stack(&[view(&form.stack), bottom], true, 24.0);
        ui::set_id(&content, "create-disk.window");
        form::scrolling(&sheet.view(), &content, None);
        Self { vc: sheet.vc.clone(), sheet, form, shown: Vec::new(), create, cancel, progress, spinner, line, job: None }
    }

    /// Bring the form in line with the controller. Cheap when nothing
    /// changed: called on every tick.
    pub fn refresh(&mut self, _mtm: MainThreadMarker, c: &CreateDiskController) {
        let fields = c.fields();
        if fields != self.shown {
            if self.form.show(&fields) {
                self.shown = fields;
            } else {
                form::refresh_soon();
            }
        }
        let can = c.can_create().is_yes();
        if self.create.isEnabled() != can {
            self.create.setEnabled(can);
        }
        let job = c.job().map(|j| (j.label.clone(), j.progress.fraction()));
        if job == self.job {
            return;
        }
        match &job {
            Some((label, fraction)) => {
                self.cancel.setHidden(false);
                match fraction {
                    Some(f) => {
                        self.spinner.stopAnimating();
                        self.progress.setHidden(false);
                        self.progress.setProgress(*f);
                    }
                    None => {
                        self.progress.setHidden(true);
                        self.spinner.startAnimating();
                    }
                }
                self.line.setText(Some(&ns(label)));
            }
            None => {
                self.progress.setHidden(true);
                self.spinner.stopAnimating();
                self.cancel.setHidden(true);
                self.line.setText(None);
            }
        }
        self.job = job;
    }
}
