//! The disk browser sheet, a view of `AppController::browser()`: the
//! partition menu and the path above the file table, the read-only reason,
//! the running job with its progress and Cancel, the tools in the bars, and
//! a text editor sheet over it. It is shown exactly while the controller has
//! a browser; its Close asks the controller to close the browser.
//!
//! Every control carries a `disk_browser::ids` id; `app::browser_control`
//! turns it into a `BrowserAction` with `disk_browser::action_for`. The
//! file table itself is in `browser_table`.
//!
//! `refresh` runs on every tick, so it changes a view only when what the
//! controller says differs from what was drawn last: a needless reload
//! would lose the selection, and a needless editor update the typed text.

use std::rc::Rc;

use objc2::rc::Retained;
use objc2::MainThreadMarker;
use objc2_core_foundation::{CGPoint, CGRect};
use objc2_foundation::{NSArray, NSIndexPath, NSInteger};
use objc2_ui_kit::{
    NSDirectionalEdgeInsets, NSDirectionalRectEdge, NSIndexPathUIKitAdditions, NSObjectUIAccessibility, NSTextAlignment, UIAccessibilityIdentification,
    UIActivityIndicatorView, UIActivityIndicatorViewStyle, UIBarButtonItem, UIBarButtonItemStyle, UIButton, UIButtonConfiguration,
    UIColor, UIControlEvents, UIFont, UILabel, UIModalPresentationStyle, UINavigationController, UIProgressView,
    UIProgressViewStyle, UIScrollView, UIStackView, UISwitch, UITableView, UITableViewScrollPosition, UITableViewStyle,
    UITextAutocapitalizationType, UITextAutocorrectionType, UITextInputTraits, UITextSmartDashesType, UITextSmartQuotesType,
    UITextSpellCheckingType, UITextView, UIView, UIViewController,
};
use iris_gui_core::controller::disk_browser::{ids, tools, BrowserAction, DiskBrowserController, Editor, PartRow, Tool};
use iris_gui_core::controller::settings::Value;
use iris_gui_core::controller::Enabled;

use crate::browser_table::{self, selected_rows, State, TableData};
use crate::panels::Which;
use crate::sheet::Sheet;
use crate::ui::{self, ns, view};

/// A bar item for one tool, or for a run of tools with the same icon (the
/// three exports, the two imports) as a menu.
struct BarTool {
    item: Retained<UIBarButtonItem>,
    /// Positions in `BrowserSheet::tools`.
    tools: Vec<usize>,
}

/// The text editor: a sheet of its own over the browser.
struct EditorPage {
    nav: Retained<UINavigationController>,
    page: Retained<UIViewController>,
    text: Retained<UITextView>,
    save: Retained<UIBarButtonItem>,
    info: Retained<UILabel>,
    /// The title, info line, read-only state and Save state as drawn.
    shown: Option<(String, String, bool, bool)>,
}

pub struct BrowserSheet {
    pub vc: Retained<UIViewController>,
    sheet: Sheet,
    state: Rc<State>,
    /// The table keeps its data source and delegates weakly.
    data: Retained<TableData>,
    table: Retained<UITableView>,
    select: Retained<UIBarButtonItem>,
    /// The tools, built once; their enabled states are what changes.
    tools: Vec<Tool>,
    bar: Vec<BarTool>,
    parts: Retained<UIButton>,
    path: Retained<UIStackView>,
    path_scroll: Retained<UIScrollView>,
    endings: Retained<UISwitch>,
    error: Retained<UILabel>,
    notice_row: Retained<UIStackView>,
    notice: Retained<UILabel>,
    edit_anyway: Retained<UIButton>,
    replay: Retained<UIButton>,
    empty: Retained<UILabel>,
    job: Retained<UIStackView>,
    job_label: Retained<UILabel>,
    spinner: Retained<UIActivityIndicatorView>,
    progress: Retained<UIProgressView>,
    cancel: Retained<UIButton>,
    editor: Option<EditorPage>,
    last_title: String,
    last_parts: Option<(Vec<PartRow>, Option<usize>, Option<String>)>,
    last_path: Vec<String>,
    last_enabled: Vec<Enabled>,
    last_editing: Option<bool>,
    /// The controller's selection as last put on the table: it is written
    /// again only when the controller changes it, so a tick between a tap
    /// and its report cannot undo the tap.
    last_selection: Vec<usize>,
    last_job: Option<(String, Option<f32>, bool)>,
}

/// Show or hide `v`, touching it only on a change (a stack view animates
/// every change of its arranged views' visibility).
fn show(v: &UIView, on: bool) {
    if v.isHidden() == on {
        v.setHidden(!on);
    }
}

/// A horizontal row of `views` inset from the sheet's edges.
fn row(views: &[Retained<UIView>]) -> Retained<UIStackView> {
    let s = ui::stack(views, false, 10.0);
    s.setLayoutMarginsRelativeArrangement(true);
    s.setDirectionalLayoutMargins(NSDirectionalEdgeInsets { top: 0.0, leading: 16.0, bottom: 0.0, trailing: 16.0 });
    s
}

fn bar_item(action: &objc2_ui_kit::UIAction) -> Retained<UIBarButtonItem> {
    UIBarButtonItem::initWithPrimaryAction(ui::mtm().alloc(), Some(action))
}

/// The Select / Done item's action: Select chooses several rows at once.
fn select_action(table: &Retained<UITableView>, editing: bool) -> Retained<objc2_ui_kit::UIAction> {
    let table = table.clone();
    let title = if editing { t!("ipad-browser-done") } else { t!("ipad-browser-select") };
    ui::action(&title, None, move || {
        let editing = !table.isEditing();
        if !editing {
            // Done ends choosing, as in the Files app: one tap selects one
            // row again, so the rows chosen are let go.
            for r in selected_rows(&table) {
                table.deselectRowAtIndexPath_animated(&index_path(r), false);
            }
        }
        table.setEditing_animated(editing, true);
        browser_table::report_selection(&table);
    })
}

/// A run of tools' menu, greyed out where the controller says they cannot run.
fn tools_menu(tools: &[&Tool], enabled: &[&Enabled]) -> Retained<objc2_ui_kit::UIMenu> {
    let items = tools
        .iter()
        .zip(enabled)
        .map(|(t, e)| {
            let a = ui::command_action(&t.label, ui::icon(t.icon), t.id);
            a.setAccessibilityIdentifier(Some(&ns(t.id)));
            browser_table::disable(&a, e);
            ui::element(a)
        })
        .collect();
    ui::menu("", None, items)
}

impl BrowserSheet {
    pub fn new(mtm: MainThreadMarker) -> Self {
        let sheet = Sheet::new(mtm, &t!("tb-browse-files"), Which::Browser);
        // A file list wants more room than a form sheet gives.
        sheet.vc.setModalPresentationStyle(UIModalPresentationStyle::PageSheet);
        let root = sheet.view();
        root.setBackgroundColor(Some(&UIColor::systemBackgroundColor()));
        ui::set_id(&root, ids::WINDOW);

        // The table.
        let state = Rc::new(State::default());
        let data = TableData::new(mtm, state.clone());
        let table = UITableView::initWithFrame_style(mtm.alloc(), CGRect::default(), UITableViewStyle::Plain);
        table.setAllowsMultipleSelectionDuringEditing(true);
        // SAFETY: `data` lives as long as the table is shown (both are kept
        // here), and `close` clears these weak references.
        unsafe {
            table.setDataSource(Some(objc2::runtime::ProtocolObject::from_ref(&*data)));
            table.setDelegate(Some(objc2::runtime::ProtocolObject::from_ref(&*data)));
        }
        table.setDropDelegate(Some(objc2::runtime::ProtocolObject::from_ref(&*data)));
        ui::set_id(&table, ids::TABLE);
        let empty = ui::secondary(&t!("browser-empty"));
        empty.setTextAlignment(NSTextAlignment::Center);
        empty.setHidden(true);
        table.setBackgroundView(Some(&empty));

        // The tools: the first group (Up, Refresh) beside the title, the
        // rest in the bottom bar, a run of tools with one icon as a menu.
        let list: Vec<Option<Tool>> = tools();
        let mut groups: Vec<Vec<usize>> = vec![Vec::new()];
        let mut all: Vec<Tool> = Vec::new();
        for t in list {
            match t {
                Some(t) => {
                    groups.last_mut().expect("a group").push(all.len());
                    all.push(t);
                }
                None => groups.push(Vec::new()),
            }
        }
        let mut bar = Vec::new();
        let mut group_items: Vec<Vec<Retained<UIBarButtonItem>>> = Vec::new();
        for g in &groups {
            let mut items = Vec::new();
            let mut i = 0;
            while i < g.len() {
                let first = &all[g[i]];
                let run: Vec<usize> = g[i..].iter().copied().take_while(|j| all[*j].icon == first.icon).collect();
                i += run.len();
                let item = if run.len() == 1 {
                    let item = bar_item(&ui::command_action(&first.label, ui::icon(first.icon), first.id));
                    item.setAccessibilityIdentifier(Some(&ns(first.id)));
                    item
                } else {
                    let tools: Vec<&Tool> = run.iter().map(|j| &all[*j]).collect();
                    let yes = vec![&Enabled::Yes; tools.len()];
                    let item = UIBarButtonItem::initWithImage_menu(mtm.alloc(), ui::icon(first.icon).as_deref(), Some(&tools_menu(&tools, &yes)));
                    item.setAccessibilityLabel(Some(&ns(&first.label)), mtm);
                    item
                };
                items.push(item.clone());
                bar.push(BarTool { item, tools: run });
            }
            group_items.push(items);
        }
        let page = &sheet.page;
        let nav_item = page.navigationItem();
        nav_item.setLeftBarButtonItems(Some(&NSArray::from_retained_slice(&group_items[0])));
        let mut bottom: Vec<Retained<UIBarButtonItem>> = Vec::new();
        for (n, items) in group_items.into_iter().enumerate().skip(1) {
            if n > 1 {
                bottom.push(UIBarButtonItem::flexibleSpaceItem(mtm));
            }
            bottom.extend(items);
        }
        page.setToolbarItems(Some(&NSArray::from_retained_slice(&bottom)));
        if let Some(nav) = page.navigationController() {
            nav.setToolbarHidden(false);
        }
        let select = bar_item(&select_action(&table, false));
        let mut right: Vec<Retained<UIBarButtonItem>> = nav_item.rightBarButtonItems().map(|a| a.to_vec()).unwrap_or_default();
        right.push(select.clone());
        nav_item.setRightBarButtonItems(Some(&NSArray::from_retained_slice(&right)));

        // The first row: the partition menu, the path, the line-endings option.
        let parts = UIButton::buttonWithConfiguration_primaryAction(&UIButtonConfiguration::plainButtonConfiguration(mtm), None);
        parts.setShowsMenuAsPrimaryAction(true);
        let path = ui::stack(&[], false, 2.0);
        let path_scroll = UIScrollView::new(mtm);
        path_scroll.setShowsHorizontalScrollIndicator(false);
        path.setTranslatesAutoresizingMaskIntoConstraints(false);
        path_scroll.addSubview(&path);
        let content = path_scroll.contentLayoutGuide();
        let frame = path_scroll.frameLayoutGuide();
        path.leadingAnchor().constraintEqualToAnchor(&content.leadingAnchor()).setActive(true);
        path.trailingAnchor().constraintEqualToAnchor(&content.trailingAnchor()).setActive(true);
        path.topAnchor().constraintEqualToAnchor(&content.topAnchor()).setActive(true);
        path.bottomAnchor().constraintEqualToAnchor(&content.bottomAnchor()).setActive(true);
        path.heightAnchor().constraintEqualToAnchor(&frame.heightAnchor()).setActive(true);
        path_scroll.heightAnchor().constraintEqualToConstant(36.0).setActive(true);
        path_scroll.setContentHuggingPriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
        path_scroll.setContentCompressionResistancePriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
        let endings_label = ui::secondary(&t!("browser-unix-line-endings"));
        endings_label.setNumberOfLines(1);
        let endings = UISwitch::new(mtm);
        ui::set_id(&endings, ids::UNIX_LINE_ENDINGS);
        endings.setAccessibilityLabel(Some(&ns(&t!("browser-unix-line-endings"))), mtm);
        ui::on(&endings, UIControlEvents::ValueChanged, |c| {
            let on = c.downcast_ref::<UISwitch>().is_some_and(|s| s.isOn());
            crate::app::setting(ids::UNIX_LINE_ENDINGS.to_string(), Value::Bool(on));
        });
        let top = row(&[view(&parts), view(&path_scroll), view(&endings_label), view(&endings)]);

        // The read-only reason, with Edit Anyway and Replay Log when the
        // controller offers them.
        let notice = ui::secondary("");
        notice.setContentHuggingPriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
        let edit_anyway = ui::command_button(&t!("browser-edit-anyway"), None, ids::EDIT_ANYWAY);
        let replay = ui::command_button(&t!("browser-replay"), None, ids::REPLAY_LOG);
        let notice_row = row(&[view(&notice), view(&edit_anyway), view(&replay)]);
        notice_row.setHidden(true);
        // A problem with the whole device.
        let error = ui::label("");
        // SAFETY: a plain setter with a system colour.
        unsafe { error.setTextColor(Some(&UIColor::systemRedColor())) };
        let error_row = row(&[view(&error)]);
        error.setHidden(true);

        // The job: what it does, its progress, Cancel.
        let spinner = UIActivityIndicatorView::initWithActivityIndicatorStyle(mtm.alloc(), UIActivityIndicatorViewStyle::Medium);
        spinner.setHidesWhenStopped(true);
        let job_label = ui::label("");
        job_label.setNumberOfLines(1);
        job_label.setContentHuggingPriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
        let progress = UIProgressView::initWithProgressViewStyle(mtm.alloc(), UIProgressViewStyle::Default);
        progress.widthAnchor().constraintEqualToConstant(200.0).setActive(true);
        let cancel = ui::command_button(&t!("common-cancel"), None, ids::CANCEL);
        let job = row(&[view(&spinner), view(&job_label), view(&progress), view(&cancel)]);
        job.setHidden(true);

        let page_stack = ui::stack(&[view(&top), view(&notice_row), view(&error_row), view(&table), view(&job)], true, 8.0);
        page_stack.setTranslatesAutoresizingMaskIntoConstraints(false);
        root.addSubview(&page_stack);
        let safe = root.safeAreaLayoutGuide();
        page_stack.leadingAnchor().constraintEqualToAnchor(&safe.leadingAnchor()).setActive(true);
        page_stack.trailingAnchor().constraintEqualToAnchor(&safe.trailingAnchor()).setActive(true);
        page_stack.topAnchor().constraintEqualToAnchor_constant(&safe.topAnchor(), 8.0).setActive(true);
        page_stack.bottomAnchor().constraintEqualToAnchor_constant(&safe.bottomAnchor(), -8.0).setActive(true);
        table.setContentHuggingPriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Vertical);

        Self {
            vc: sheet.vc.clone(),
            sheet,
            state,
            data,
            table,
            select,
            tools: all,
            bar,
            parts,
            path,
            path_scroll,
            endings,
            error,
            notice_row,
            notice,
            edit_anyway,
            replay,
            empty,
            job,
            job_label,
            spinner,
            progress,
            cancel,
            editor: None,
            last_title: String::new(),
            last_parts: None,
            last_path: Vec::new(),
            last_enabled: Vec::new(),
            last_editing: None,
            last_selection: Vec::new(),
            last_job: None,
        }
    }

    /// The editor's text, for Save and Close.
    pub fn editor_text(&self) -> Option<String> {
        self.editor.as_ref().map(|e| e.text.text().to_string())
    }

    /// Take the sheet (and the editor over it) off screen: the controller
    /// has no browser.
    pub fn close(&mut self) {
        // Not yet on screen: it must not appear after all.
        crate::ui::withdraw(&self.vc);
        // Dismissed from below, so the editor and any question over the
        // browser go too: dismissing a sheet that presents another would
        // only take the top one away.
        if let Some(presenter) = self.vc.presentingViewController() {
            presenter.dismissViewControllerAnimated_completion(true, None);
        }
        self.editor = None;
        // UIKit holds these weakly and the table can outlive the sheet while
        // it animates away: it must not ask a freed object for rows.
        // SAFETY: clearing weak references.
        unsafe {
            self.table.setDataSource(None);
            self.table.setDelegate(None);
        }
        self.table.setDropDelegate(None);
        let _ = &self.data;
    }

    /// Bring the sheet in line with the browser.
    pub fn refresh(&mut self, mtm: MainThreadMarker, b: &DiskBrowserController) {
        let title = b.title();
        if title != self.last_title {
            self.sheet.page.navigationItem().setTitle(Some(&ns(&title)));
            self.last_title = title;
        }
        self.refresh_parts(b);
        self.refresh_path(b);
        self.refresh_tools(mtm, b);
        if self.endings.isOn() != b.unix_line_endings() {
            self.endings.setOn(b.unix_line_endings());
        }
        // The read-only reason.
        let reason = b.read_only_reason().unwrap_or_default();
        if self.notice.text().map(|t| t.to_string()).unwrap_or_default() != reason {
            self.notice.setText(Some(&ns(&reason)));
        }
        show(&self.notice, !reason.is_empty());
        let anyway = b.enabled(&BrowserAction::EditAnyway) == Enabled::Yes;
        show(&self.edit_anyway, anyway);
        let replay = b.enabled(&BrowserAction::ReplayLog) == Enabled::Yes;
        show(&self.replay, replay);
        show(&self.notice_row, !reason.is_empty() || anyway || replay);
        self.refresh_rows(b);
        self.refresh_job(b);
        self.refresh_editor(mtm, b);
    }

    fn refresh_parts(&mut self, b: &DiskBrowserController) {
        let parts = (b.partitions(), b.selected_partition(), b.error().map(str::to_string));
        if self.last_parts.as_ref() == Some(&parts) {
            return;
        }
        let items = parts
            .0
            .iter()
            .enumerate()
            .map(|(pos, p)| {
                let id = format!("{}{pos}", ids::PART);
                let a = ui::command_action(&p.name, None, &id);
                a.setAccessibilityIdentifier(Some(&ns(&id)));
                a.setSubtitle(Some(&ns(&p.detail)));
                if !p.browsable {
                    a.setAttributes(objc2_ui_kit::UIMenuElementAttributes::Disabled);
                }
                ui::checked(&a, parts.1 == Some(pos));
                ui::element(a)
            })
            .collect();
        self.parts.setMenu(Some(&ui::menu("", None, items)));
        let title = match parts.1.and_then(|i| parts.0.get(i)) {
            Some(p) => p.name.clone(),
            None => t!("ipad-browser-choose-partition"),
        };
        let config = UIButtonConfiguration::plainButtonConfiguration(ui::mtm());
        config.setTitle(Some(&ns(&title)));
        config.setImage(ui::symbol_at("chevron.up.chevron.down", 11.0).as_deref());
        config.setImagePlacement(NSDirectionalRectEdge::Trailing);
        config.setImagePadding(4.0);
        self.parts.setConfiguration(Some(&config));
        self.parts.setEnabled(!parts.0.is_empty());
        let error = parts.2.clone().unwrap_or_default();
        self.error.setText(Some(&ns(&error)));
        show(&self.error, !error.is_empty());
        self.last_parts = Some(parts);
    }

    fn refresh_path(&mut self, b: &DiskBrowserController) {
        let path = b.path();
        if path == self.last_path {
            return;
        }
        for v in self.path.arrangedSubviews().iter() {
            self.path.removeArrangedSubview(&v);
            v.removeFromSuperview();
        }
        for (depth, name) in path.iter().enumerate() {
            if name.is_empty() {
                continue;
            }
            if depth > 0 {
                self.path.addArrangedSubview(&ui::secondary("\u{203a}"));
            }
            let bt = ui::command_button(name, None, &format!("{}{depth}", ids::PATH));
            self.path.addArrangedSubview(&bt);
        }
        // Keep the open folder in view when the path is wider than its row.
        self.path_scroll.layoutIfNeeded();
        let (content, width) = (self.path_scroll.contentSize().width, self.path_scroll.bounds().size.width);
        self.path_scroll.setContentOffset(CGPoint { x: (content - width).max(0.0), y: 0.0 });
        self.last_path = path;
    }

    fn refresh_tools(&mut self, mtm: MainThreadMarker, b: &DiskBrowserController) {
        let enabled: Vec<Enabled> = self.tools.iter().map(|t| b.enabled(&t.action)).collect();
        if enabled != self.last_enabled {
            for bt in &self.bar {
                let changed = self.last_enabled.is_empty() || bt.tools.iter().any(|i| self.last_enabled[*i] != enabled[*i]);
                if !changed {
                    continue;
                }
                bt.item.setEnabled(bt.tools.iter().any(|i| enabled[*i].is_yes()));
                if bt.tools.len() == 1 {
                    // A bar item has no tooltip: VoiceOver says why it is dimmed.
                    let why = enabled[bt.tools[0]].reason().filter(|r| !r.is_empty()).map(ns);
                    bt.item.setAccessibilityHint(why.as_deref(), mtm);
                } else {
                    let tools: Vec<&Tool> = bt.tools.iter().map(|i| &self.tools[*i]).collect();
                    let states: Vec<&Enabled> = bt.tools.iter().map(|i| &enabled[*i]).collect();
                    bt.item.setMenu(Some(&tools_menu(&tools, &states)));
                }
            }
            *self.state.tools.borrow_mut() = self.tools.iter().cloned().zip(enabled.iter().cloned()).collect();
            self.last_enabled = enabled;
        }
        let open = b.enabled(&BrowserAction::Activate(0));
        if *self.state.open.borrow() != open {
            *self.state.open.borrow_mut() = open;
        }
    }

    fn refresh_rows(&mut self, b: &DiskBrowserController) {
        let rows = b.rows();
        let reloaded = *self.state.rows.borrow() != rows;
        if reloaded {
            *self.state.rows.borrow_mut() = rows;
            self.table.reloadData();
        }
        show(&self.empty, self.state.rows.borrow().is_empty() && b.selected_partition().is_some());
        let want = b.selection().to_vec();
        // Several rows chosen (a script, or Select before a reload) need
        // the table's multiple selection.
        if want.len() > 1 && !self.table.isEditing() {
            self.table.setEditing_animated(true, false);
        }
        if (reloaded || want != self.last_selection) && selected_rows(&self.table) != want {
            for r in selected_rows(&self.table) {
                if !want.contains(&r) {
                    self.table.deselectRowAtIndexPath_animated(&index_path(r), false);
                }
            }
            for r in &want {
                self.table.selectRowAtIndexPath_animated_scrollPosition(Some(&index_path(*r)), false, UITableViewScrollPosition::None);
            }
        }
        self.last_selection = want;
        let editing = self.table.isEditing();
        if self.last_editing != Some(editing) {
            self.select.setPrimaryAction(Some(&select_action(&self.table, editing)));
            self.last_editing = Some(editing);
        }
    }

    fn refresh_job(&mut self, b: &DiskBrowserController) {
        let now = b.job().filter(|j| j.is_running()).map(|j| {
            let text = if j.phase.is_empty() { j.label.clone() } else { format!("{}: {}", j.label, j.phase) };
            (text, j.progress.fraction(), j.can_cancel && !j.cancel_requested)
        });
        if now == self.last_job {
            return;
        }
        match &now {
            Some((text, fraction, can_cancel)) => {
                self.job_label.setText(Some(&ns(text)));
                match fraction {
                    Some(f) => {
                        self.spinner.stopAnimating();
                        show(&self.progress, true);
                        self.progress.setProgress(*f);
                    }
                    None => {
                        show(&self.progress, false);
                        if !self.spinner.isAnimating() {
                            self.spinner.startAnimating();
                        }
                    }
                }
                self.cancel.setEnabled(*can_cancel);
                show(&self.job, true);
            }
            None => {
                self.spinner.stopAnimating();
                show(&self.job, false);
            }
        }
        self.last_job = now;
    }

    fn refresh_editor(&mut self, mtm: MainThreadMarker, b: &DiskBrowserController) {
        match (b.editor(), &mut self.editor) {
            (None, Some(_)) => {
                if let Some(e) = self.editor.take() {
                    // From below, so a question over the editor goes with it.
                    if let Some(p) = e.nav.presentingViewController() {
                        p.dismissViewControllerAnimated_completion(true, None);
                    }
                }
            }
            (Some(ed), None) => {
                // Wait while the browser is not on screen yet or shows a
                // question: a sheet presents one thing at a time.
                if self.vc.presentingViewController().is_none() || self.vc.presentedViewController().is_some() {
                    return;
                }
                let e = editor_page(mtm, ed);
                self.vc.presentViewController_animated_completion(&e.nav, true, None);
                self.editor = Some(e);
                self.refresh_editor(mtm, b);
            }
            (Some(ed), Some(e)) => {
                let title = if ed.dirty { format!("{} \u{2022}", ed.name) } else { ed.name.clone() };
                let mut info = ed.line_endings.to_string();
                if ed.read_only {
                    info.push_str(&format!("   {}", t!("browser-editor-read-only")));
                }
                let save = b.enabled(&BrowserAction::EditorSave) == Enabled::Yes && !ed.read_only;
                let now = (title, info, ed.read_only, save);
                if e.shown.as_ref() == Some(&now) {
                    return;
                }
                e.page.navigationItem().setTitle(Some(&ns(&now.0)));
                e.info.setText(Some(&ns(&now.1)));
                e.info.sizeToFit();
                e.text.setEditable(!now.2);
                e.save.setEnabled(now.3);
                e.shown = Some(now);
            }
            (None, None) => {}
        }
    }
}

fn index_path(row: usize) -> Retained<NSIndexPath> {
    NSIndexPath::indexPathForRow_inSection(row as NSInteger, 0)
}

/// The editor's sheet: the text, Close and Save, and the line endings below.
fn editor_page(mtm: MainThreadMarker, ed: &Editor) -> EditorPage {
    let page = UIViewController::new(mtm);
    let root = page.view().expect("a view controller's view");
    root.setBackgroundColor(Some(&UIColor::systemBackgroundColor()));
    let text = UITextView::new(mtm);
    text.setText(Some(&ns(&ed.text)));
    // SAFETY: UIKit's own font weight constant.
    let weight = unsafe { objc2_ui_kit::UIFontWeightRegular };
    text.setFont(Some(&UIFont::monospacedSystemFontOfSize_weight(13.0, weight)));
    // Configuration files and scripts: nothing may be "corrected".
    text.setAutocorrectionType(UITextAutocorrectionType::No);
    text.setAutocapitalizationType(UITextAutocapitalizationType::None);
    text.setSpellCheckingType(UITextSpellCheckingType::No);
    text.setSmartQuotesType(UITextSmartQuotesType::No);
    text.setSmartDashesType(UITextSmartDashesType::No);
    ui::set_id(&text, ids::EDITOR_TEXT);
    text.setTranslatesAutoresizingMaskIntoConstraints(false);
    root.addSubview(&text);
    let safe = root.safeAreaLayoutGuide();
    text.leadingAnchor().constraintEqualToAnchor(&safe.leadingAnchor()).setActive(true);
    text.trailingAnchor().constraintEqualToAnchor(&safe.trailingAnchor()).setActive(true);
    text.topAnchor().constraintEqualToAnchor(&safe.topAnchor()).setActive(true);
    // Above the on-screen keyboard while it shows.
    text.bottomAnchor().constraintEqualToAnchor(&root.keyboardLayoutGuide().topAnchor()).setActive(true);

    let item = page.navigationItem();
    let close = bar_item(&ui::command_action(&t!("browser-editor-close"), None, ids::EDITOR_CLOSE));
    close.setAccessibilityIdentifier(Some(&ns(ids::EDITOR_CLOSE)));
    let save = bar_item(&ui::command_action(&t!("browser-editor-save"), None, ids::EDITOR_SAVE));
    // Prominent is the value Done always had, under its newer name.
    save.setStyle(UIBarButtonItemStyle::Prominent);
    save.setAccessibilityIdentifier(Some(&ns(ids::EDITOR_SAVE)));
    item.setLeftBarButtonItems(Some(&NSArray::from_retained_slice(&[close])));
    item.setRightBarButtonItems(Some(&NSArray::from_retained_slice(&[save.clone()])));
    let info = ui::secondary("");
    info.setNumberOfLines(1);
    let info_item = UIBarButtonItem::initWithCustomView(mtm.alloc(), &info);
    page.setToolbarItems(Some(&NSArray::from_retained_slice(&[info_item, UIBarButtonItem::flexibleSpaceItem(mtm)])));

    let nav = UINavigationController::initWithRootViewController(mtm.alloc(), &page);
    nav.setToolbarHidden(false);
    nav.setModalPresentationStyle(UIModalPresentationStyle::PageSheet);
    // Closing goes through Close, which hands the text to the controller.
    nav.setModalInPresentation(true);
    EditorPage { nav, page, text, save, info, shown: None }
}
