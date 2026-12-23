//! The smaller sheets, each a view of a controller as the AppKit shell's
//! windows are: Check Networking (`app.network()`), the serial console
//! (`app.serial()`), the benchmark (a `BenchController` the shell owns), the
//! help pages and About. Preferences and the blank-image form live in their
//! own modules and are re-exported here.
//!
//! Every sheet's `refresh` runs on each tick while a machine runs, so each
//! compares what it shows with what its controller says and touches UIKit
//! only for what changed. Consoles append new output rather than setting
//! their whole text again: the serial console can be long, and resetting it
//! would also lose the reader's place and selection.

use std::sync::Arc;

use objc2::rc::{Retained, Weak};
use objc2::runtime::{NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{define_class, msg_send, MainThreadMarker, MainThreadOnly};
use objc2_foundation::{NSArray, NSRange};
use objc2_ui_kit::{
    NSObjectUIAccessibility, NSTextAlignment, UIBarButtonItem, UIBarButtonSystemItem, UIButton, UIButtonConfiguration,
    UIColor, UIControlContentHorizontalAlignment, UIControlEvents, UIFont, UIFontWeightRegular, UIImage, UIImageView, UILabel,
    UIProgressView, UIProgressViewStyle, UIStackView, UIStackViewAlignment, UISwitch, UITextAutocapitalizationType,
    UITextAutocorrectionType, UITextBorderStyle, UITextField, UITextFieldDelegate, UITextInputTraits,
    UITextSmartDashesType, UITextSmartQuotesType, UITextSpellCheckingType, UITextView, UIView, UIViewContentMode,
    UIViewController,
};
use iris_gui_core::controller::app::AppController;
use iris_gui_core::controller::bench::{BenchAction, BenchController, ResultRow, Results};
use iris_gui_core::controller::help::{HelpDoc, Line};
use iris_gui_core::controller::network::{CheckLine, NetCheck};
use iris_gui_core::controller::settings::Value;
use iris_gui_core::controller::{Enabled, Notify};

use crate::sheet::Sheet;
use crate::ui::{self, ns, view};

/// Ids of the panels' controls (all reported through `app::setting`).
pub mod id {
    pub const NET_ADOPT: &str = "panel.net-adopt";
    pub const NET_CLOSE: &str = "panel.net-close";
    pub const SERIAL_INPUT: &str = "panel.serial-input";
    pub const SERIAL_CLEAR: &str = "panel.serial-clear";
    pub const SERIAL_CTRL_C: &str = "panel.serial-ctrl-c";
    pub const BENCH_CPU: &str = "panel.bench-cpu";
    pub const BENCH_QUICK: &str = "panel.bench-quick";
    pub const BENCH_START: &str = "panel.bench-start";
    pub const BENCH_SAVE: &str = "panel.bench-save";
    pub const CREATE_DISK_CREATE: &str = "panel.create-disk-create";
    pub const CREATE_DISK_CANCEL: &str = "panel.create-disk-cancel";
}

pub use crate::create_disk::CreateDiskSheet;
pub use crate::prefs::PrefsSheet;

/// A command id that opens a link (help pages' links).
pub const LINK: &str = "link:";

/// Which sheet a Close button belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Which {
    Prefs,
    Network,
    Serial,
    Bench,
    CreateDisk,
    Camera,
    Help,
    Settings,
    NewMachine,
    Browser,
}

// ---- Shared pieces -------------------------------------------------------------

/// Report a control's value to the shell, as every panel control does.
fn report(id: &str, value: Value) {
    crate::app::setting(id.to_string(), value);
}

/// The system's monospaced font at `size` points, for consoles and commands.
fn mono(size: f64) -> Retained<UIFont> {
    // SAFETY: a constant UIKit exports.
    UIFont::monospacedSystemFontOfSize_weight(size, unsafe { UIFontWeightRegular })
}

fn set_color(l: &UILabel, color: &UIColor) {
    // SAFETY: a plain setter with a system colour.
    unsafe { l.setTextColor(Some(color)) };
}

/// A read-only, selectable, monospaced text view that scrolls: a console.
fn console(mtm: MainThreadMarker, id: &str) -> Retained<UITextView> {
    let tv = UITextView::new(mtm);
    tv.setEditable(false);
    tv.setSelectable(true);
    tv.setFont(Some(&mono(12.0)));
    tv.setBackgroundColor(Some(&UIColor::secondarySystemGroupedBackgroundColor()));
    ui::set_id(&tv, id);
    tv
}

/// A command to type, monospaced and selectable so it can be copied (a
/// label cannot be), sized to its text rather than scrolling.
fn code_view(mtm: MainThreadMarker, text: &str, centred: bool) -> Retained<UITextView> {
    let tv = UITextView::new(mtm);
    tv.setEditable(false);
    tv.setSelectable(true);
    tv.setScrollEnabled(false);
    tv.setFont(Some(&mono(13.0)));
    tv.setBackgroundColor(Some(&UIColor::clearColor()));
    tv.setTextContainerInset(objc2_ui_kit::UIEdgeInsets { top: 0.0, left: 0.0, bottom: 0.0, right: 0.0 });
    tv.textContainer().setLineFragmentPadding(0.0);
    if centred {
        tv.setTextAlignment(NSTextAlignment::Center);
    }
    tv.setText(Some(&ns(text)));
    tv
}

/// Whether `tv` is scrolled to its end, or has nothing to scroll.
fn at_end(tv: &UITextView) -> bool {
    let bottom = tv.contentOffset().y + tv.bounds().size.height;
    bottom >= tv.contentSize().height - 4.0
}

/// Bring `tv` up to `text`, appending what is new when `shown` is the start
/// of it and setting it whole otherwise (a trimmed or cleared buffer). The
/// view follows new output only when `follow`, or when it was at the end
/// already, so a reader scrolled back to read stays where they are.
fn append(tv: &UITextView, shown: &mut String, text: &str, follow: bool) {
    if shown == text {
        return;
    }
    let follow = follow || at_end(tv);
    match text.strip_prefix(shown.as_str()) {
        Some(more) if !shown.is_empty() => {
            // Appended text takes the attributes of what precedes it, so it
            // keeps the console's font.
            let store = tv.textStorage();
            let end = store.length();
            store.replaceCharactersInRange_withString(NSRange::new(end, 0), &ns(more));
        }
        _ => tv.setText(Some(&ns(text))),
    }
    if follow {
        let len = tv.textStorage().length();
        tv.scrollRangeToVisible(NSRange::new(len, 0));
    }
    shown.clear();
    shown.push_str(text);
}

/// Remove every arranged view from `s`.
fn clear(s: &UIStackView) {
    for v in s.arrangedSubviews().iter() {
        s.removeArrangedSubview(&v);
        v.removeFromSuperview();
    }
}

/// A button's title, set only when it changes: a configured button copies
/// its configuration to change it.
fn set_title(b: &UIButton, title: &str) {
    if let Some(c) = b.configuration() {
        if c.title().map(|t| t.to_string()).as_deref() != Some(title) {
            c.setTitle(Some(&ns(title)));
            b.setConfiguration(Some(&c));
        }
    }
}

/// An empty view that takes a row's spare width, so the controls before it
/// keep their natural sizes and sit at the leading edge.
fn spacer(mtm: MainThreadMarker) -> Retained<UIView> {
    let v = UIView::new(mtm);
    v.setContentHuggingPriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
    v
}

/// A plain button that reports `id` to the panels.
fn panel_button(title: &str, id: &'static str) -> Retained<UIButton> {
    let b = ui::plain_button(title, None, move || report(id, Value::Bool(true)));
    ui::set_id(&b, id);
    b
}

// ---- Check Networking --------------------------------------------------------

/// Check Networking: the controller's findings, redrawn when they change, and
/// a button to adopt the guest's subnet when it offers one. The sheet's own
/// Close button closes the check, so there is no second one at the bottom
/// as the Mac window has.
pub struct NetSheet {
    pub vc: Retained<UIViewController>,
    body: Retained<UIStackView>,
    last: Option<NetCheck>,
}

impl NetSheet {
    pub fn new(mtm: MainThreadMarker) -> Self {
        let sheet = Sheet::new(mtm, &t!("window-net-title"), Which::Network);
        let body = ui::stack(&[], true, 12.0);
        sheet.scrolling(&body);
        Self { vc: sheet.vc, body, last: None }
    }

    pub fn refresh(&mut self, mtm: MainThreadMarker, check: NetCheck) {
        if self.last.as_ref() == Some(&check) {
            return;
        }
        clear(&self.body);
        for line in &check.lines {
            let v: Retained<UIView> = match line {
                CheckLine::Good(t) => {
                    let l = ui::heading(t, 17.0);
                    set_color(&l, &UIColor::systemGreenColor());
                    view(&l)
                }
                CheckLine::Bad(t) => {
                    let l = ui::heading(t, 17.0);
                    set_color(&l, &UIColor::systemRedColor());
                    view(&l)
                }
                CheckLine::Text(t) => view(&ui::label(t)),
                CheckLine::Weak(t) => view(&ui::secondary(t)),
                CheckLine::Strong(t) => view(&ui::heading(t, 15.0)),
                CheckLine::Code(t) => view(&code_view(mtm, t, false)),
            };
            self.body.addArrangedSubview(&v);
        }
        if let Some(cidr) = &check.adopt {
            let b = ui::filled_button(&t!("window-net-use-guest-subnet", network = cidr.as_str()), || {
                report(id::NET_ADOPT, Value::Bool(true))
            });
            ui::set_id(&b, id::NET_ADOPT);
            // A row of its own, so the button keeps its natural width.
            self.body.addArrangedSubview(&ui::stack(&[view(&b), spacer(mtm)], false, 0.0));
        }
        self.last = Some(check);
    }

    /// The subnet the Use button offers.
    pub fn adopt(&self) -> Option<String> {
        self.last.as_ref().and_then(|c| c.adopt.clone())
    }
}

// ---- Camera test -------------------------------------------------------------

/// The camera the selected machine would use, live, with the capture's
/// status under it. Opening it is also what makes the system ask for the
/// camera the first time.
pub struct CameraSheet {
    pub vc: Retained<UIViewController>,
    image: Retained<UIImageView>,
    status: Retained<UILabel>,
    shown: String,
    seq: u64,
}

impl CameraSheet {
    pub fn new(mtm: MainThreadMarker) -> Self {
        let sheet = Sheet::new(mtm, &t!("window-camera-title"), Which::Camera);
        let image = UIImageView::new(mtm);
        image.setContentMode(UIViewContentMode::ScaleAspectFit);
        image.setBackgroundColor(Some(&UIColor::blackColor()));
        // VINO's picture is 4:3.
        image.heightAnchor().constraintEqualToAnchor_multiplier(&image.widthAnchor(), 0.75).setActive(true);
        ui::set_id(&image, "camera.preview");
        let status = ui::secondary(&t!("window-camera-starting"));
        ui::set_id(&status, "camera.status");
        // The other camera, for this preview: the machine keeps its setting.
        let flip = ui::plain_button(&t!("window-camera-flip"), ui::symbol("arrow.triangle.2.circlepath.camera"), || {
            crate::app::dispatch(iris_gui_core::controller::app::AppAction::Camera(iris_gui_core::controller::camera::CameraAction::Flip))
        });
        ui::set_id(&flip, "camera.flip");
        let body = ui::stack(&[view(&image), view(&flip), view(&status)], true, 12.0);
        sheet.scrolling(&body);
        Self { vc: sheet.vc, image, status, shown: String::new(), seq: 0 }
    }

    pub fn refresh(&mut self, app: &AppController) {
        if let Some((text, error)) = app.camera().status() {
            if self.shown != text {
                self.status.setText(Some(&ns(&text)));
                let colour = if error { UIColor::systemRedColor() } else { UIColor::secondaryLabelColor() };
                set_color(&self.status, &colour);
                self.shown = text;
            }
        }
        if let Some((w, h, rgba)) = app.camera().take_new_frame(&mut self.seq) {
            if let Some(img) = rgba_image(w, h, &rgba) {
                self.image.setImage(Some(&img));
            }
        }
    }
}

/// A UIImage holding a copy of `rgba` (`w` x `h`, 8 bits a channel, the
/// fourth unused).
fn rgba_image(w: u32, h: u32, rgba: &[u8]) -> Option<Retained<UIImage>> {
    use objc2_core_graphics::{CGBitmapInfo, CGColorRenderingIntent, CGColorSpace, CGDataProvider, CGImage, CGImageAlphaInfo};
    let (w, h) = (w as usize, h as usize);
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return None;
    }
    let data = objc2_core_foundation::CFData::from_bytes(&rgba[..w * h * 4]);
    let provider = CGDataProvider::with_cf_data(Some(&data))?;
    let space = CGColorSpace::new_device_rgb()?;
    // SAFETY: the provider holds w*h*4 bytes, which is what the size, the
    // 32 bits a pixel and the row length describe.
    let image = unsafe {
        CGImage::new(w, h, 8, 32, w * 4, Some(&space), CGBitmapInfo(CGImageAlphaInfo::NoneSkipLast.0), Some(&provider),
                     std::ptr::null(), true, CGColorRenderingIntent::RenderingIntentDefault)
    }?;
    Some(UIImage::imageWithCGImage(&image))
}

// ---- Serial console ----------------------------------------------------------

define_class!(
    /// The serial input line's delegate: Return sends the line and keeps
    /// the keyboard up for the next one, as a terminal does.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISSerialInput"]
    pub struct SerialInput;

    unsafe impl NSObjectProtocol for SerialInput {}

    unsafe impl UITextFieldDelegate for SerialInput {
        #[unsafe(method(textFieldShouldReturn:))]
        fn should_return(&self, field: &UITextField) -> bool {
            let line = field.text().map(|t| t.to_string()).unwrap_or_default();
            report(id::SERIAL_INPUT, Value::Text(line));
            false
        }
    }
);

/// The serial console: the guest's output in a scrolling monospaced view,
/// an input line, Ctrl-C and Clear, and the connection's status.
pub struct SerialSheet {
    pub vc: Retained<UIViewController>,
    text: Retained<UITextView>,
    status: Retained<UILabel>,
    input: Retained<UITextField>,
    /// The field's delegate; the field holds it weakly.
    _delegate: Retained<SerialInput>,
    seq: Option<u64>,
    /// The text the view holds now, so new output is appended to it.
    shown: String,
}

impl SerialSheet {
    pub fn new(mtm: MainThreadMarker) -> Self {
        let sheet = Sheet::new(mtm, &t!("window-serial-title"), Which::Serial);
        let text = console(mtm, "serial.text");
        let status = ui::secondary("");
        let input = UITextField::new(mtm);
        input.setPlaceholder(Some(&ns(&t!("window-serial-input-hint"))));
        input.setFont(Some(&mono(14.0)));
        input.setBorderStyle(UITextBorderStyle::RoundedRect);
        // A shell line: what is typed is sent as it is, with no corrections.
        input.setAutocorrectionType(UITextAutocorrectionType::No);
        input.setAutocapitalizationType(UITextAutocapitalizationType::None);
        input.setSpellCheckingType(UITextSpellCheckingType::No);
        input.setSmartQuotesType(UITextSmartQuotesType::No);
        input.setSmartDashesType(UITextSmartDashesType::No);
        input.setContentHuggingPriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
        ui::set_id(&input, id::SERIAL_INPUT);
        let delegate: Retained<SerialInput> = {
            let this = mtm.alloc::<SerialInput>().set_ivars(());
            // SAFETY: NSObject's plain init.
            unsafe { msg_send![super(this), init] }
        };
        // The field holds its delegate weakly; the sheet keeps it.
        input.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        let ctrl_c = panel_button("Ctrl-C", id::SERIAL_CTRL_C);
        let clear = panel_button(&t!("window-serial-clear"), id::SERIAL_CLEAR);
        // The input line gives way, not the buttons' titles.
        for b in [&ctrl_c, &clear] {
            b.setContentCompressionResistancePriority_forAxis(1000.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
        }
        let bar = ui::stack(&[view(&input), view(&ctrl_c), view(&clear)], false, 8.0);
        let page = ui::stack(&[view(&text), view(&bar), view(&status)], true, 8.0);
        // The console takes the height the bar and status leave.
        text.setContentHuggingPriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Vertical);
        text.setContentCompressionResistancePriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Vertical);
        let root = sheet.view();
        page.setTranslatesAutoresizingMaskIntoConstraints(false);
        root.addSubview(&page);
        let safe = root.safeAreaLayoutGuide();
        page.leadingAnchor().constraintEqualToAnchor_constant(&safe.leadingAnchor(), 12.0).setActive(true);
        page.trailingAnchor().constraintEqualToAnchor_constant(&safe.trailingAnchor(), -12.0).setActive(true);
        page.topAnchor().constraintEqualToAnchor_constant(&safe.topAnchor(), 12.0).setActive(true);
        // Above the keyboard while it is up, so the line being typed shows.
        page.bottomAnchor().constraintEqualToAnchor_constant(&root.keyboardLayoutGuide().topAnchor(), -12.0).setActive(true);
        Self { vc: sheet.vc, text, status, input, _delegate: delegate, seq: None, shown: String::new() }
    }

    pub fn refresh(&mut self, app: &AppController) {
        let Some(v) = app.serial().view() else { return };
        if self.seq == Some(v.seq) {
            return;
        }
        append(&self.text, &mut self.shown, &v.text, false);
        self.status.setText(Some(&ns(&v.status)));
        let color = if v.error { UIColor::systemRedColor() } else { UIColor::secondaryLabelColor() };
        set_color(&self.status, &color);
        self.seq = Some(v.seq);
    }

    /// Empty the input line once its text has been sent.
    pub fn clear_input(&self) {
        self.input.setText(Some(&ns("")));
    }
}

// ---- Benchmark ---------------------------------------------------------------

/// A label column's width in the results' tables.
const RESULT_LABEL: f64 = 140.0;

/// iPadOS has no tooltips: a controller's tip is read out by VoiceOver.
fn hint(v: &UIView, tip: &str) {
    v.setAccessibilityHint(Some(&ns(tip)), ui::mtm());
}

/// Rows of the results as a two-column table: the label, then the value
/// with its note (a reference ratio) in secondary text beside it.
fn result_rows(rows: &[ResultRow]) -> Retained<UIView> {
    let lines: Vec<Retained<UIView>> = rows
        .iter()
        .map(|r| {
            let name = ui::secondary(&r.label);
            name.setTextAlignment(NSTextAlignment::Right);
            name.widthAnchor().constraintEqualToConstant(RESULT_LABEL).setActive(true);
            let mut parts = vec![view(&name), view(&ui::label(&r.value))];
            if !r.note.is_empty() {
                parts.push(view(&ui::secondary(&r.note)));
            }
            let line = ui::stack(&parts, false, 10.0);
            line.setAlignment(UIStackViewAlignment::FirstBaseline);
            if let Some(tip) = &r.tip {
                hint(&line, tip);
            }
            view(&line)
        })
        .collect();
    view(&ui::stack(&lines, true, 4.0))
}

/// A finished run: the headline figures large, then the categories, the
/// caveats and the machine it ran on.
fn results_view(r: &Results) -> Vec<Retained<UIView>> {
    let mut out = Vec::new();
    let figures: Vec<Retained<UIView>> = r
        .headline
        .iter()
        .map(|f| {
            let cell = ui::stack(&[view(&ui::secondary(&f.label)), view(&ui::heading(&f.value, 22.0))], true, 2.0);
            cell.setAlignment(UIStackViewAlignment::Leading);
            if let Some(tip) = &f.tip {
                hint(&cell, tip);
            }
            ui::set_id(&cell, &format!("bench.figure.{}", f.label));
            view(&cell)
        })
        .collect();
    let row = ui::stack(&figures, false, 28.0);
    row.setAlignment(UIStackViewAlignment::Top);
    out.push(view(&row));
    if !r.categories.is_empty() {
        out.push(view(&ui::heading(&t!("bench-results"), 15.0)));
        out.push(result_rows(&r.categories));
    }
    for c in &r.caveats {
        let l = ui::label(c);
        set_color(&l, &UIColor::systemOrangeColor());
        out.push(view(&l));
    }
    if !r.machine.is_empty() {
        out.push(view(&ui::heading(&t!("bench-machine"), 15.0)));
        out.push(result_rows(&r.machine));
    }
    out
}

/// The benchmark: the CPU and quick-run choices, Start (Stop while running)
/// and Save, the progress of a run, the last run's results and its console.
pub struct BenchSheet {
    pub vc: Retained<UIViewController>,
    pub ctl: BenchController,
    cpu: Retained<UIButton>,
    quick: Retained<UISwitch>,
    start: Retained<UIButton>,
    save: Retained<UIButton>,
    progress: Retained<UIProgressView>,
    line: Retained<UILabel>,
    shown_line: String,
    results: Retained<UIStackView>,
    shown_results: Option<Results>,
    text: Retained<UITextView>,
    shown: String,
}

impl BenchSheet {
    pub fn new(mtm: MainThreadMarker, notify: Arc<dyn Notify>) -> Self {
        let sheet = Sheet::new(mtm, &t!("bench-heading"), Which::Bench);
        let ctl = BenchController::new(notify);

        // The CPU: a pop-up menu whose items carry the indexes the controller
        // takes; the button shows the chosen one.
        let (names, sel) = ctl.cpus();
        let items: Vec<_> = names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let a = ui::action(name, None, move || report(id::BENCH_CPU, Value::Index(i)));
                ui::checked(&a, i == sel);
                ui::element(a)
            })
            .collect();
        let config = UIButtonConfiguration::borderedButtonConfiguration(mtm);
        let cpu = UIButton::buttonWithConfiguration_primaryAction(&config, None);
        cpu.setMenu(Some(&ui::menu("", None, items)));
        cpu.setShowsMenuAsPrimaryAction(true);
        cpu.setChangesSelectionAsPrimaryAction(true);
        ui::set_id(&cpu, id::BENCH_CPU);
        hint(&cpu, &t!("bench-cpu-tip"));

        let quick = UISwitch::new(mtm);
        quick.setOn(ctl.quick());
        ui::set_id(&quick, id::BENCH_QUICK);
        ui::on(&quick, UIControlEvents::ValueChanged, |c| {
            if let Some(s) = c.downcast_ref::<UISwitch>() {
                report(id::BENCH_QUICK, Value::Bool(s.isOn()));
            }
        });
        let quick_label = ui::label(&t!("bench-quick"));
        hint(&quick, &t!("bench-quick-tip"));
        let choices = ui::stack(&[view(&cpu), view(&quick), view(&quick_label), spacer(mtm)], false, 10.0);

        let start = ui::filled_button(&t!("ipad-bench-run"), || report(id::BENCH_START, Value::Bool(true)));
        ui::set_id(&start, id::BENCH_START);
        let save = panel_button(&t!("bench-save-report"), id::BENCH_SAVE);
        let buttons = ui::stack(&[view(&start), view(&save), spacer(mtm)], false, 10.0);

        // The CPU's caution is shown, not hidden in a tooltip: scores are
        // compared across runs, and only runs on the same CPU compare.
        let caution = ui::secondary(&t!("bench-cpu-tip"));

        let progress = UIProgressView::initWithProgressViewStyle(mtm.alloc(), UIProgressViewStyle::Default);
        progress.setHidden(true);
        let line = ui::secondary("");

        let results = ui::stack(&[], true, 10.0);
        results.setHidden(true);
        ui::set_id(&results, "bench.results");

        let text = console(mtm, "bench.text");
        text.heightAnchor().constraintEqualToConstant(260.0).setActive(true);

        let page = ui::stack(
            &[
                view(&choices),
                view(&caution),
                view(&buttons),
                view(&progress),
                view(&line),
                view(&results),
                view(&ui::heading(&t!("bench-details"), 15.0)),
                view(&text),
            ],
            true,
            12.0,
        );
        sheet.scrolling(&page);
        Self {
            vc: sheet.vc,
            ctl,
            cpu,
            quick,
            start,
            save,
            progress,
            line,
            shown_line: String::new(),
            results,
            shown_results: None,
            text,
            shown: String::new(),
        }
    }

    pub fn refresh(&mut self, machine_running: bool) {
        self.ctl.tick();
        let running = self.ctl.is_running();
        set_title(&self.start, &if running { t!("bench-stop") } else { t!("ipad-bench-run") });
        let can = self.ctl.can_start(machine_running);
        self.start.setEnabled(running || can == Enabled::Yes);
        self.cpu.setEnabled(!running);
        self.quick.setEnabled(!running);
        self.save.setEnabled(!running && matches!(self.ctl.last(), Some(Ok(_))));
        let line = match self.ctl.progress() {
            Some(p) => {
                self.progress.setHidden(false);
                self.progress.setProgress(p.fraction);
                format!("{}   {}", p.line, p.time)
            }
            None => {
                self.progress.setHidden(true);
                match (self.ctl.last(), can) {
                    // Why Start is greyed out, where a tooltip would say it.
                    (_, Enabled::No(why)) if !running => why,
                    (Some(Ok(_)), _) => String::new(),
                    (Some(Err(e)), _) => t!("bench-failed", error = e.as_str()),
                    (None, _) => t!("bench-run-tip", secs = if self.ctl.quick() { 35 } else { 60 }),
                }
            }
        };
        if line != self.shown_line {
            self.line.setText(Some(&ns(&line)));
            self.shown_line = line;
        }
        // The figures of the last finished run, drawn again only when they change.
        let results = if running { None } else { self.ctl.results() };
        if results != self.shown_results {
            clear(&self.results);
            if let Some(r) = &results {
                for v in results_view(r) {
                    self.results.addArrangedSubview(&v);
                }
            }
            self.results.setHidden(results.is_none());
            self.shown_results = results;
        }
        // The console: the run's own lines, followed while it runs.
        let text = self.ctl.lines().join("\n");
        append(&self.text, &mut self.shown, &text, running);
    }

    pub fn is_running(&self) -> bool {
        self.ctl.is_running()
    }

    /// The action a bench control means.
    pub fn action(&self, which: &str, value: Value) -> Option<BenchAction> {
        Some(match (which, value) {
            (id::BENCH_CPU, Value::Index(i)) => BenchAction::SetCpu(i),
            (id::BENCH_QUICK, Value::Bool(b)) => BenchAction::SetQuick(b),
            (id::BENCH_START, _) => {
                if self.ctl.is_running() {
                    BenchAction::Stop
                } else {
                    BenchAction::Start
                }
            }
            (id::BENCH_SAVE, _) => BenchAction::SaveReport,
            _ => return None,
        })
    }
}

// ---- Help pages ----------------------------------------------------------------

/// One line of a help page; `centred` for the About sheet.
fn help_line(mtm: MainThreadMarker, line: &Line, centred: bool) -> Retained<UIView> {
    let text = |l: Retained<UILabel>| {
        if centred {
            l.setTextAlignment(NSTextAlignment::Center);
        }
        view(&l)
    };
    let coloured = |t: &str, c: Retained<UIColor>| {
        let l = ui::label(t);
        set_color(&l, &c);
        text(l)
    };
    match line {
        Line::Heading(t) => text(ui::heading(t, 20.0)),
        Line::Strong(t) => text(ui::heading(t, 15.0)),
        Line::Text(t) => text(ui::label(t)),
        Line::Weak(t) => text(ui::secondary(t)),
        Line::Warn(t) => coloured(t, UIColor::systemOrangeColor()),
        Line::Error(t) => coloured(t, UIColor::systemRedColor()),
        Line::Code(t) => view(&code_view(mtm, t, centred)),
        Line::Link { label, url } => {
            let config = UIButtonConfiguration::plainButtonConfiguration(mtm);
            config.setTitle(Some(&ns(label)));
            config.setBaseForegroundColor(Some(&UIColor::linkColor()));
            let b = UIButton::buttonWithConfiguration_primaryAction(&config, None);
            if !centred {
                b.setContentHorizontalAlignment(UIControlContentHorizontalAlignment::Leading);
            }
            let cmd = format!("{LINK}{url}");
            ui::set_id(&b, &cmd);
            hint(&b, url);
            ui::on(&b, UIControlEvents::PrimaryActionTriggered, move |_| crate::app::command(&cmd));
            view(&b)
        }
        Line::Rule => {
            let r = UIView::new(mtm);
            r.setBackgroundColor(Some(&UIColor::separatorColor()));
            r.heightAnchor().constraintEqualToConstant(1.0).setActive(true);
            r
        }
    }
}

/// A help page, scrolling.
pub struct HelpSheet {
    pub vc: Retained<UIViewController>,
}

impl HelpSheet {
    pub fn new(mtm: MainThreadMarker, doc: &HelpDoc) -> Self {
        let sheet = Sheet::new(mtm, &doc.title, Which::Help);
        let rows: Vec<_> = doc.lines.iter().map(|l| help_line(mtm, l, false)).collect();
        sheet.scrolling(&ui::stack(&rows, true, 10.0));
        Self { vc: sheet.vc }
    }
}

// ---- About -----------------------------------------------------------------------

/// The About sheet: the app's name and version, then the rest of the About
/// page (authors, source, build features), centred as the Mac's About panel
/// is. The shell keeps no state for it, so it closes itself, and a swipe
/// down closes it too.
pub fn show_about(mtm: MainThreadMarker, doc: &HelpDoc) {
    let sheet = Sheet::new(mtm, &doc.title, Which::Help);
    let weak = Weak::from_retained(&sheet.vc);
    let close = ui::action(&t!("common-close"), None, move || {
        if let Some(vc) = weak.load() {
            ui::dismiss(&vc);
        }
    });
    let item = UIBarButtonItem::initWithBarButtonSystemItem_primaryAction(mtm.alloc(), UIBarButtonSystemItem::Close, Some(&close));
    sheet.page.navigationItem().setRightBarButtonItems(Some(&NSArray::from_retained_slice(&[item])));
    sheet.vc.setModalInPresentation(false);

    let name = ui::heading(&t!("app-name"), 30.0);
    name.setTextAlignment(NSTextAlignment::Center);
    let mut rows = vec![view(&name)];
    // The page's heading is the sheet's name above; its version line goes
    // under it, quieter, as on the Mac.
    if let Some(Line::Text(version)) = doc.lines.get(1) {
        let l = ui::secondary(version);
        l.setTextAlignment(NSTextAlignment::Center);
        rows.push(view(&l));
    }
    rows.extend(doc.lines.iter().skip(2).map(|l| help_line(mtm, l, true)));
    sheet.scrolling(&ui::stack(&rows, true, 10.0));
    ui::present(&sheet.vc);
}
