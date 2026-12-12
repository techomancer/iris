//! The disk browser's file table: its data source, its delegate (taps,
//! multiple selection, the long-press menu) and its drop delegate (files
//! dragged in from the Files app).
//!
//! A tap on a folder opens it and a tap on a file selects it, as in the
//! Files app; Select (or a two-finger swipe) switches to choosing several.
//! The row commands act on the selection, so a long press on a row outside
//! it selects that row first, as a right click does on the Mac.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{Bool, NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{define_class, msg_send, DefinedClass, MainThreadMarker, MainThreadOnly, Message};
use objc2_core_foundation::CGPoint;
use objc2_foundation::{NSArray, NSError, NSIndexPath, NSInteger, NSURL};
use objc2_ui_kit::{
    NSIndexPathUIKitAdditions, UIAccessibilityIdentification, UIContextMenuConfiguration, UIDragDropSession, UIDropOperation, UIDropSession, UIFont,
    UIListContentConfiguration, UIMenu, UIMenuElement, UIMenuElementAttributes, UIScrollViewDelegate, UITableView,
    UITableViewCell, UITableViewCellAccessoryType, UITableViewDataSource, UITableViewDelegate, UITableViewDropCoordinator,
    UITableViewDropDelegate, UITableViewDropIntent, UITableViewDropProposal,
};
use iris_gui_core::controller::disk_browser::{ids, Row, Tool};
use iris_gui_core::controller::Enabled;

use crate::ui::{self, ns};

/// The row commands of the long-press menu, in sections. They act on the
/// selection; the rest of the tools act on the open folder.
const ROW_TOOLS: &[&[&str]] = &[
    &[ids::EDIT],
    &[ids::EXPORT, ids::EXPORT_TGZ, ids::EXPORT_TAR],
    &[ids::RENAME, ids::MOVE, ids::PERMISSIONS, ids::OWNER],
    &[ids::DELETE],
];

/// What the table shows, shared by the sheet (which writes it on refresh)
/// and the table's callbacks (which read it while UIKit asks).
pub struct State {
    pub rows: RefCell<Vec<Row>>,
    /// Every tool with whether it can run, as last drawn: the long-press
    /// menu is built from it.
    pub tools: RefCell<Vec<(Tool, Enabled)>>,
    /// Whether a row can be opened now.
    pub open: RefCell<Enabled>,
}

impl Default for State {
    fn default() -> Self {
        Self { rows: RefCell::default(), tools: RefCell::default(), open: RefCell::new(Enabled::Yes) }
    }
}

pub type Shared = Rc<State>;

define_class!(
    /// The table's data source, delegate and drop delegate in one: they
    /// share the rows.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISBrowserTable"]
    #[ivars = Shared]
    pub struct TableData;

    unsafe impl NSObjectProtocol for TableData {}

    unsafe impl UITableViewDataSource for TableData {
        #[unsafe(method(tableView:numberOfRowsInSection:))]
        fn rows(&self, _t: &UITableView, _section: NSInteger) -> NSInteger {
            self.ivars().rows.borrow().len() as NSInteger
        }

        #[unsafe(method(tableView:cellForRowAtIndexPath:))]
        fn cell(&self, t: &UITableView, at: &NSIndexPath) -> *mut UITableViewCell {
            Retained::autorelease_return(self.make_cell(t, at))
        }
    }

    unsafe impl UIScrollViewDelegate for TableData {}

    unsafe impl UITableViewDelegate for TableData {
        #[unsafe(method(tableView:didSelectRowAtIndexPath:))]
        fn did_select(&self, t: &UITableView, at: &NSIndexPath) {
            if t.isEditing() {
                return report_selection(t);
            }
            let row = at.row() as usize;
            let is_dir = self.ivars().rows.borrow().get(row).is_some_and(|r| r.is_dir);
            if is_dir {
                crate::app::later(move || crate::app::browser_activate(row));
            } else {
                crate::app::later(move || crate::app::browser_select(vec![row]));
            }
        }

        #[unsafe(method(tableView:didDeselectRowAtIndexPath:))]
        fn did_deselect(&self, t: &UITableView, _at: &NSIndexPath) {
            // Outside Select, a deselection only precedes the next selection,
            // which reports itself.
            if t.isEditing() {
                report_selection(t);
            }
        }

        #[unsafe(method(tableView:shouldBeginMultipleSelectionInteractionAtIndexPath:))]
        fn should_multi(&self, _t: &UITableView, _at: &NSIndexPath) -> bool {
            true
        }

        #[unsafe(method(tableView:didBeginMultipleSelectionInteractionAtIndexPath:))]
        fn did_begin_multi(&self, t: &UITableView, _at: &NSIndexPath) {
            t.setEditing_animated(true, true);
        }

        #[unsafe(method(tableView:contextMenuConfigurationForRowAtIndexPath:point:))]
        fn context_menu(&self, t: &UITableView, at: &NSIndexPath, _p: CGPoint) -> *mut UIContextMenuConfiguration {
            match self.make_context_menu(t, at) {
                Some(c) => Retained::autorelease_return(c),
                None => std::ptr::null_mut(),
            }
        }
    }

    unsafe impl UITableViewDropDelegate for TableData {
        #[unsafe(method(tableView:canHandleDropSession:))]
        fn can_handle(&self, _t: &UITableView, session: &ProtocolObject<dyn UIDropSession>) -> bool {
            session.hasItemsConformingToTypeIdentifiers(&NSArray::from_retained_slice(&[ns("public.item")]))
        }

        /// Over a folder row the files go into that folder; anywhere else
        /// into the open folder.
        #[unsafe(method(tableView:dropSessionDidUpdate:withDestinationIndexPath:))]
        fn drop_update(
            &self,
            _t: &UITableView,
            _session: &ProtocolObject<dyn UIDropSession>,
            at: Option<&NSIndexPath>,
        ) -> *mut UITableViewDropProposal {
            let intent = if self.folder_at(at).is_some() {
                UITableViewDropIntent::InsertIntoDestinationIndexPath
            } else {
                UITableViewDropIntent::Unspecified
            };
            let p = UITableViewDropProposal::initWithDropOperation_intent(self.mtm().alloc(), UIDropOperation::Copy, intent);
            Retained::autorelease_return(p)
        }

        #[unsafe(method(tableView:performDropWithCoordinator:))]
        fn perform_drop(&self, _t: &UITableView, coordinator: &ProtocolObject<dyn UITableViewDropCoordinator>) {
            let into = self.folder_at(coordinator.destinationIndexPath().as_deref());
            let providers: Vec<_> = coordinator.session().items().iter().map(|i| i.itemProvider()).collect();
            load_dropped(providers, into);
        }
    }
);

impl TableData {
    pub fn new(mtm: MainThreadMarker, state: Shared) -> Retained<Self> {
        let this = mtm.alloc::<Self>().set_ivars(state);
        // SAFETY: NSObject's plain init.
        unsafe { msg_send![super(this), init] }
    }

    fn make_cell(&self, t: &UITableView, at: &NSIndexPath) -> Retained<UITableViewCell> {
        let mtm = self.mtm();
        let cell = t.dequeueReusableCellWithIdentifier(&ns("file")).unwrap_or_else(|| {
            UITableViewCell::initWithStyle_reuseIdentifier(mtm.alloc(), objc2_ui_kit::UITableViewCellStyle::Subtitle, Some(&ns("file")))
        });
        let rows = self.ivars().rows.borrow();
        let Some(r) = rows.get(at.row() as usize) else { return cell };
        let content = UIListContentConfiguration::subtitleCellConfiguration(mtm);
        content.setText(Some(&ns(&r.name)));
        content.setSecondaryText(Some(&ns(&details(r))));
        // The mode strings line up in a fixed-pitch font.
        // SAFETY: UIKit's own font weight constant.
        let weight = unsafe { objc2_ui_kit::UIFontWeightRegular };
        content.secondaryTextProperties().setFont(&UIFont::monospacedSystemFontOfSize_weight(12.0, weight));
        if let Some(img) = ui::icon(r.icon) {
            content.setImage(Some(&img));
        }
        cell.setContentConfiguration(Some(ProtocolObject::from_ref(&*content)));
        cell.setAccessoryType(if r.is_dir { UITableViewCellAccessoryType::DisclosureIndicator } else { UITableViewCellAccessoryType::None });
        ui::set_id(&cell, &format!("browser.row:{}", r.name));
        cell
    }

    /// The row at `at` when it is a folder.
    fn folder_at(&self, at: Option<&NSIndexPath>) -> Option<usize> {
        let row = at?.row() as usize;
        self.ivars().rows.borrow().get(row).filter(|r| r.is_dir).map(|_| row)
    }

    fn make_context_menu(&self, t: &UITableView, at: &NSIndexPath) -> Option<Retained<UIContextMenuConfiguration>> {
        let row = at.row() as usize;
        let is_dir = self.ivars().rows.borrow().get(row)?.is_dir;
        if !selected_rows(t).contains(&row) {
            // Synchronous, so the menu below is built for this row.
            crate::app::browser_select(vec![row]);
        }
        let state = self.ivars().clone();
        let provider = RcBlock::new(move |_suggested: NonNull<NSArray<UIMenuElement>>| {
            Retained::autorelease_return(row_menu(&state, row, is_dir))
        });
        // SAFETY: a provider returning an autoreleased menu, as a block's
        // return value is.
        Some(unsafe {
            UIContextMenuConfiguration::configurationWithIdentifier_previewProvider_actionProvider(
                None,
                std::ptr::null_mut(),
                &*provider as *const _ as *mut _,
                self.mtm(),
            )
        })
    }
}

/// A row's second line: size, mode, owner and group, date.
fn details(r: &Row) -> String {
    let owner = match (r.owner.is_empty(), r.group.is_empty()) {
        (false, false) => format!("{}:{}", r.owner, r.group),
        _ => format!("{}{}", r.owner, r.group),
    };
    [r.size.as_str(), r.mode.as_str(), owner.as_str(), r.date.as_str()]
        .iter()
        .filter(|s| !s.is_empty())
        .copied()
        .collect::<Vec<_>>()
        .join("   ")
}

/// A row's long-press menu: Open, then the commands on the selection,
/// greyed out with the controller's reason where they cannot run.
fn row_menu(state: &State, row: usize, is_dir: bool) -> Retained<UIMenu> {
    let open = ui::action(&t!("ipad-browser-open"), ui::symbol(if is_dir { "folder" } else { "doc.text" }), move || {
        crate::app::browser_activate(row)
    });
    disable(&open, &state.open.borrow());
    let tools = state.tools.borrow();
    let mut items = vec![ui::element(open)];
    for section in ROW_TOOLS {
        let actions = section
            .iter()
            .filter_map(|id| tools.iter().find(|(t, _)| t.id == *id))
            .map(|(t, e)| {
                let a = ui::command_action(&t.label, ui::icon(t.icon), t.id);
                a.setAccessibilityIdentifier(Some(&ns(t.id)));
                if t.id == ids::DELETE {
                    a.setAttributes(UIMenuElementAttributes::Destructive);
                }
                disable(&a, e);
                ui::element(a)
            })
            .collect();
        items.push(ui::section(actions));
    }
    ui::menu("", None, items)
}

/// Grey out `a` with the reason when it cannot run.
pub fn disable(a: &objc2_ui_kit::UIAction, e: &Enabled) {
    if let Some(reason) = e.reason() {
        a.setAttributes(a.attributes() | UIMenuElementAttributes::Disabled);
        if !reason.is_empty() {
            a.setSubtitle(Some(&ns(reason)));
        }
    }
}

/// The rows selected in the table, in order.
pub fn selected_rows(t: &UITableView) -> Vec<usize> {
    let mut v: Vec<usize> = t.indexPathsForSelectedRows().map(|a| a.iter().map(|p| p.row() as usize).collect()).unwrap_or_default();
    v.sort_unstable();
    v
}

/// Tell the controller what the table has selected, once UIKit's handler
/// returned.
pub fn report_selection(t: &UITableView) {
    let rows = selected_rows(t);
    crate::app::later(move || crate::app::browser_select(rows));
}

/// Files dropped from another app: take each as a file on this iPad, then
/// hand them all to the controller, which asks before it copies anything.
/// A file the source app lets IRIS open in place is used where it is (with
/// access kept for the session, as a picked file's is); any other is a
/// temporary copy that UIKit deletes when its handler returns, so it is
/// copied again into the app's own temporary folder first.
fn load_dropped(providers: Vec<Retained<objc2_foundation::NSItemProvider>>, into: Option<usize>) {
    if providers.is_empty() {
        return;
    }
    let pending = Arc::new(Mutex::new((providers.len(), Vec::<PathBuf>::new())));
    for provider in providers {
        let Some(kind) = provider.registeredTypeIdentifiers().firstObject() else {
            finish_one(&pending, None, into);
            continue;
        };
        let pending = pending.clone();
        let handler = RcBlock::new(move |url: *mut NSURL, in_place: Bool, _err: *mut NSError| {
            // SAFETY: UIKit's URL for the item, valid while the handler runs.
            let path = unsafe { url.as_ref() }.and_then(|url| {
                let path = PathBuf::from(url.path()?.to_string());
                if in_place.as_bool() {
                    // SAFETY: a URL the drop handed over.
                    if unsafe { url.startAccessingSecurityScopedResource() } {
                        std::mem::forget(url.retain());
                    }
                    Some(path)
                } else {
                    keep_copy(&path)
                }
            });
            finish_one(&pending, path, into);
        });
        // SAFETY: a plain completion block, called once on a background queue.
        let _ = unsafe { provider.loadInPlaceFileRepresentationForTypeIdentifier_completionHandler(&kind, &handler) };
    }
}

/// One dropped item is loaded (or failed): when it was the last, import them.
fn finish_one(pending: &Arc<Mutex<(usize, Vec<PathBuf>)>>, path: Option<PathBuf>, into: Option<usize>) {
    let Ok(mut p) = pending.lock() else { return };
    if let Some(path) = path {
        p.1.push(path);
    }
    p.0 = p.0.saturating_sub(1);
    if p.0 == 0 && !p.1.is_empty() {
        let paths = std::mem::take(&mut p.1);
        dispatch2::DispatchQueue::main().exec_async(move || crate::app::browser_drop(paths, into));
    }
}

/// Copy a temporary dropped file (or folder) into a folder of its own in
/// the app's temporary folder, keeping its name.
fn keep_copy(src: &Path) -> Option<PathBuf> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join("IRIS drops").join(format!("{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let dest = dir.join(src.file_name()?);
    copy_tree(src, &dest).ok()?;
    Some(dest)
}

fn copy_tree(src: &Path, dest: &Path) -> std::io::Result<()> {
    if src.is_dir() {
        std::fs::create_dir_all(dest)?;
        for e in std::fs::read_dir(src)? {
            let e = e?;
            copy_tree(&e.path(), &dest.join(e.file_name()))?;
        }
        Ok(())
    } else {
        std::fs::copy(src, dest).map(|_| ())
    }
}
