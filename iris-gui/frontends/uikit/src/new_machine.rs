//! The New Machine sheet: a wizard over the spec's steps
//! (`NewMachineSpec::steps`: the machine type, name and hardware, disks, a
//! summary), each drawn with the settings' form renderer, with Back,
//! Continue and at the end Create under it. The spec lives here until Create
//! hands `NewMachineSpec::create()` to the app controller. The sheet's Close
//! button cancels.

use objc2::rc::Retained;
use objc2::MainThreadMarker;
use objc2_core_foundation::CGSize;
use objc2_ui_kit::{
    NSDirectionalEdgeInsets, NSTextAlignment, UIButton, UIButtonConfiguration, UIColor, UIControlEvents, UIImageView,
    UIStackView, UIView, UIViewContentMode, UIViewController,
};
use iris_gui_core::controller::app::AppAction;
use iris_gui_core::controller::new_machine::{field, NewMachineSpec};
use iris_gui_core::controller::settings::{control_id, part, Value};
use iris_gui_core::controller::{Effect, Enabled};

use crate::form::{self, Form};
use crate::panels::Which;
use crate::sheet::Sheet;
use crate::ui::{self, ns, view};

/// The ids of the Cancel, Back and Continue controls. Cancel is the sheet's
/// Close button here; the id stays for the script hook.
const CANCEL: &str = "new-machine.cancel";
const BACK: &str = "new-machine.back";
const NEXT: &str = "new-machine.next";

/// What a control in the sheet asks the shell to do.
pub enum Next {
    Redraw,
    Pick(Effect),
    Create(AppAction),
    Close,
    Nothing,
}

pub struct NewMachineSheet {
    pub vc: Retained<UIViewController>,
    pub spec: NewMachineSpec,
    #[allow(dead_code)]
    sheet: Sheet,
    /// The step's title, the machine's picture and the summary: what is
    /// not a field.
    head: Retained<UIStackView>,
    form: Form,
    footer: Retained<UIStackView>,
    /// The wizard's step being shown.
    step: usize,
}

/// A button that reports `id`, filled when it is the step's way on.
fn button(title: &str, id: &str, filled: bool) -> Retained<UIButton> {
    let mtm = ui::mtm();
    let config = if filled {
        UIButtonConfiguration::filledButtonConfiguration(mtm)
    } else {
        UIButtonConfiguration::grayButtonConfiguration(mtm)
    };
    config.setTitle(Some(&ns(title)));
    let b = UIButton::buttonWithConfiguration_primaryAction(&config, None);
    ui::set_id(&b, id);
    let id = id.to_string();
    ui::on(&b, UIControlEvents::PrimaryActionTriggered, move |c| {
        // The name being typed counts before Continue or Create checks it.
        form::end_editing(c);
        form::report(&id, Value::Bool(true));
    });
    b
}

impl NewMachineSheet {
    pub fn new(mtm: MainThreadMarker) -> Self {
        let sheet = Sheet::new(mtm, &t!("dialog-new-machine-title"), Which::NewMachine);
        sheet.vc.setPreferredContentSize(CGSize::new(620.0, 640.0));
        let head = ui::stack(&[], true, 12.0);
        let form = Form::new();
        let content = ui::stack(&[view(&head), view(&form.stack)], true, 20.0);
        ui::set_id(&content, "new-machine.window");
        let footer = ui::stack(&[], false, 10.0);
        footer.setLayoutMarginsRelativeArrangement(true);
        footer.setDirectionalLayoutMargins(NSDirectionalEdgeInsets { top: 12.0, leading: 20.0, bottom: 16.0, trailing: 20.0 });
        form::scrolling(&sheet.view(), &content, Some(&footer));
        let mut w = Self { vc: sheet.vc.clone(), spec: NewMachineSpec::default(), sheet, head, form, footer, step: 0 };
        w.redraw(mtm);
        w
    }

    /// Draw the step from the spec. Rows whose field is unchanged, and the
    /// one being typed in, stay as they are.
    pub fn redraw(&mut self, mtm: MainThreadMarker) {
        let steps = self.spec.steps();
        let last = steps.len().saturating_sub(1);
        self.step = self.step.min(last);
        let Some((title, fields)) = steps.get(self.step) else { return };

        form::clear(&self.head);
        let line = format!("{} \u{2014} {title}", t!("wizard-step-of", n = self.step + 1, total = steps.len()));
        self.head.addArrangedSubview(&ui::secondary(&line));
        if self.step == 0 {
            // The machine as it looks, for the type chosen.
            let icon = iris_gui_core::controller::profile::traits(self.spec.profile).icon;
            let pic = UIImageView::new(mtm);
            pic.setImage(ui::machine_image(icon, 96.0).as_deref());
            pic.setContentMode(UIViewContentMode::ScaleAspectFit);
            // SAFETY: a plain setter with a system colour.
            unsafe { pic.setTintColor(Some(&UIColor::secondaryLabelColor())) };
            pic.heightAnchor().constraintEqualToConstant(96.0).setActive(true);
            self.head.addArrangedSubview(&pic);
        }
        if self.step == last {
            // What will be made, line by line.
            for (label, value) in self.spec.summary() {
                let l = ui::secondary(&label);
                l.setTextAlignment(NSTextAlignment::Right);
                l.widthAnchor().constraintEqualToConstant(150.0).setActive(true);
                let v = form::one_line(&value);
                v.setContentHuggingPriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
                v.setContentCompressionResistancePriority_forAxis(250.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
                self.head.addArrangedSubview(&form::line(&[view(&l), view(&v)]));
            }
            self.form.show(&[]);
        } else {
            self.form.show(fields);
        }

        form::clear(&self.footer);
        let mut buttons: Vec<Retained<UIView>> = Vec::new();
        if self.step > 0 {
            buttons.push(view(&button(&t!("wizard-back"), BACK, false)));
        }
        buttons.push(form::spacer());
        let (next, allowed) = if self.step == last {
            (button(&t!("dialog-new-machine-create"), field::CREATE, true), self.spec.can_create())
        } else {
            (button(&t!("wizard-continue"), NEXT, true), self.spec.can_continue(self.step))
        };
        if let Enabled::No(why) = allowed {
            next.setEnabled(false);
            // No tooltip to hold the reason: it goes beside the button.
            let l = ui::secondary(&why);
            l.setTextAlignment(NSTextAlignment::Right);
            buttons.push(view(&l));
        }
        buttons.push(view(&next));
        for b in buttons {
            self.footer.addArrangedSubview(&b);
        }
    }

    /// A control in the sheet reported `value`.
    pub fn control(&mut self, id: &str, value: Value) -> Next {
        if id == CANCEL {
            return Next::Close;
        }
        if id == BACK {
            self.step = self.step.saturating_sub(1);
            return Next::Redraw;
        }
        if id == NEXT {
            if let Enabled::Yes = self.spec.can_continue(self.step) {
                self.step += 1;
                return Next::Redraw;
            }
            return Next::Nothing;
        }
        if id == field::CREATE {
            return match self.spec.can_create() {
                Enabled::Yes => Next::Create(self.spec.create()),
                Enabled::No(_) => Next::Nothing,
            };
        }
        for f in [field::DISK, field::CDROM] {
            if id == control_id(f, None, Some(part::BROWSE)) {
                return self.spec.pick(f).map_or(Next::Nothing, Next::Pick);
            }
        }
        if self.spec.apply(id, value) {
            Next::Redraw
        } else {
            Next::Nothing
        }
    }
}
