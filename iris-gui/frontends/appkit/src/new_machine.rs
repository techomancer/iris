//! The New Machine window: a wizard over the spec's steps
//! (`NewMachineSpec::steps`: the machine type, name and hardware, disks, a
//! summary), each drawn with the settings renderer, with Back, Continue and
//! at the end Create. The spec lives here until Create hands
//! `NewMachineSpec::create()` to the app controller.

use objc2::rc::Retained;
use objc2::MainThreadMarker;
use objc2_app_kit::{NSBackingStoreType, NSView, NSWindow, NSWindowStyleMask};
use objc2_foundation::{NSPoint, NSRect, NSSize};
use iris_gui_core::controller::app::AppAction;
use iris_gui_core::controller::new_machine::{field, NewMachineSpec};
use iris_gui_core::controller::settings::{control_id, part, Value};
use iris_gui_core::controller::{Effect, Enabled};

use crate::settings::{field_view, push, stack, view};
use crate::ui::{heading, ns, secondary, set_id};

/// The ids of the Cancel, Back and Continue buttons.
const CANCEL: &str = "new-machine.cancel";
const BACK: &str = "new-machine.back";
const NEXT: &str = "new-machine.next";

pub struct NewMachineWindow {
    pub window: Retained<NSWindow>,
    pub spec: NewMachineSpec,
    holder: Retained<NSView>,
    /// The wizard's step being shown.
    step: usize,
}

/// What a control in the window asks the shell to do.
pub enum Next {
    Redraw,
    Pick(Effect),
    Create(AppAction),
    Close,
    Nothing,
}

impl NewMachineWindow {
    pub fn new(mtm: MainThreadMarker) -> Self {
        let style = NSWindowStyleMask::Titled | NSWindowStyleMask::Closable;
        // SAFETY: a standard window, kept by the shell while it is open.
        let window = unsafe {
            NSWindow::initWithContentRect_styleMask_backing_defer(
                mtm.alloc(),
                NSRect::new(NSPoint::new(240.0, 240.0), NSSize::new(640.0, 520.0)),
                style,
                NSBackingStoreType::Buffered,
                false,
            )
        };
        // SAFETY: the shell keeps the window.
        unsafe { window.setReleasedWhenClosed(false) };
        window.setTitle(&ns(&t!("dialog-new-machine-title")));
        let holder = NSView::new(mtm);
        window.setContentView(Some(&holder));
        set_id(&holder, "new-machine.window");
        let mut w = Self { window, spec: NewMachineSpec::default(), holder, step: 0 };
        w.redraw(mtm);
        w.window.center();
        w
    }

    /// Rebuild the form from the spec.
    pub fn redraw(&mut self, mtm: MainThreadMarker) {
        self.window.makeFirstResponder(None);
        for v in self.holder.subviews().iter() {
            v.removeFromSuperview();
        }
        let steps = self.spec.steps();
        let last = steps.len().saturating_sub(1);
        self.step = self.step.min(last);
        // One size for every step, so the window never changes as the wizard
        // goes on and the buttons stay where they were put.
        self.window.setContentSize(self.fitting(mtm, &steps));
        let (content, footer) = self.page(mtm, &steps, self.step);
        for v in [&content, &footer] {
            v.setTranslatesAutoresizingMaskIntoConstraints(false);
            self.holder.addSubview(v);
            v.leadingAnchor().constraintEqualToAnchor(&self.holder.leadingAnchor()).setActive(true);
            v.trailingAnchor().constraintEqualToAnchor(&self.holder.trailingAnchor()).setActive(true);
        }
        // The form hugs the top; the buttons are pinned to the bottom edge,
        // one step's worth of room or four.
        content.topAnchor().constraintEqualToAnchor(&self.holder.topAnchor()).setActive(true);
        content.bottomAnchor().constraintLessThanOrEqualToAnchor(&footer.topAnchor()).setActive(true);
        footer.bottomAnchor().constraintEqualToAnchor(&self.holder.bottomAnchor()).setActive(true);
    }

    /// The smallest content size that holds every step: what the window is
    /// set to, whichever step it shows.
    fn fitting(&self, mtm: MainThreadMarker, steps: &[(String, Vec<iris_gui_core::controller::settings::Field>)]) -> NSSize {
        let mut size = NSSize::new(0.0, 0.0);
        for i in 0..steps.len() {
            let (content, footer) = self.page(mtm, steps, i);
            let whole = stack(mtm, &[view(&content), view(&footer)], true, 0.0);
            whole.setTranslatesAutoresizingMaskIntoConstraints(false);
            // Its own size is not pinned by an autoresizing mask, so the
            // constraints alone say how small it can be.
            let scratch = NSView::new(mtm);
            scratch.setTranslatesAutoresizingMaskIntoConstraints(false);
            scratch.addSubview(&whole);
            whole.topAnchor().constraintEqualToAnchor(&scratch.topAnchor()).setActive(true);
            whole.bottomAnchor().constraintEqualToAnchor(&scratch.bottomAnchor()).setActive(true);
            whole.leadingAnchor().constraintEqualToAnchor(&scratch.leadingAnchor()).setActive(true);
            whole.trailingAnchor().constraintEqualToAnchor(&scratch.trailingAnchor()).setActive(true);
            let fit = scratch.fittingSize();
            size.width = size.width.max(fit.width);
            size.height = size.height.max(fit.height);
        }
        // Never a sliver, never taller than a small screen, whatever a
        // translation or a long path asks for.
        NSSize::new(size.width.clamp(520.0, 900.0), size.height.clamp(300.0, 720.0))
    }

    /// One step as two stacks: the form, and the buttons under it.
    fn page(
        &self,
        mtm: MainThreadMarker,
        steps: &[(String, Vec<iris_gui_core::controller::settings::Field>)],
        step: usize,
    ) -> (Retained<objc2_app_kit::NSStackView>, Retained<objc2_app_kit::NSStackView>) {
        let last = steps.len().saturating_sub(1);
        let (title, fields) = &steps[step];
        let mut rows: Vec<Retained<NSView>> = vec![view(&heading(mtm, &t!("dialog-new-machine-title"), 20.0))];
        rows.push(view(&secondary(mtm, &format!("{} \u{2014} {}", t!("wizard-step-of", n = step + 1, total = steps.len()), title))));
        if step == 0 {
            // The machine as it looks, for the type chosen.
            let icon = iris_gui_core::controller::profile::traits(self.spec.profile).icon;
            let pic = objc2_app_kit::NSImageView::new(mtm);
            if let Some(img) = crate::glyphs::machine_image(icon, 96.0, self.spec.profile.label()) {
                pic.setImage(Some(&img));
            }
            pic.setContentTintColor(Some(&objc2_app_kit::NSColor::secondaryLabelColor()));
            rows.push(view(&pic));
        }
        if step == last {
            // What will be made, line by line.
            for (label, value) in self.spec.summary() {
                let l = secondary(mtm, &label);
                l.setAlignment(objc2_app_kit::NSTextAlignment::Right);
                l.widthAnchor().constraintEqualToConstant(150.0).setActive(true);
                let v = crate::ui::label(mtm, &value);
                v.setLineBreakMode(objc2_app_kit::NSLineBreakMode::ByTruncatingMiddle);
                rows.push(view(&stack(mtm, &[view(&l), view(&v)], false, 12.0)));
            }
        } else {
            let mut toml = None;
            for f in fields {
                rows.push(field_view(mtm, f, &mut toml));
            }
        }
        let content = stack(mtm, &rows, true, 14.0);
        content.setEdgeInsets(objc2_foundation::NSEdgeInsets { top: 20.0, left: 24.0, bottom: 0.0, right: 24.0 });

        let cancel = push(mtm, CANCEL, &t!("common-cancel"));
        cancel.setKeyEquivalent(&ns("\u{1b}"));
        let spacer = NSView::new(mtm);
        spacer.widthAnchor().constraintGreaterThanOrEqualToConstant(200.0).setActive(true);
        let mut buttons = vec![spacer, view(&cancel)];
        if step > 0 {
            buttons.push(view(&push(mtm, BACK, &t!("wizard-back"))));
        }
        let (next, allowed) = if step == last {
            (push(mtm, field::CREATE, &t!("dialog-new-machine-create")), self.spec.can_create())
        } else {
            (push(mtm, NEXT, &t!("wizard-continue")), self.spec.can_continue(step))
        };
        next.setKeyEquivalent(&ns("\r"));
        if let Enabled::No(why) = allowed {
            next.setEnabled(false);
            next.setToolTip(Some(&ns(&why)));
        }
        buttons.push(view(&next));
        let footer = stack(mtm, &buttons, false, 8.0);
        footer.setEdgeInsets(objc2_foundation::NSEdgeInsets { top: 14.0, left: 24.0, bottom: 20.0, right: 24.0 });
        (content, footer)
    }

    /// A control in the window reported `value`.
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
