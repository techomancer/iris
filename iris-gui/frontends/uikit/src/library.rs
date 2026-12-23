//! The machine library in the sidebar: a table over the app controller's
//! groups (user folders first, then families). A row has the machine's
//! picture, its name and model, and a dot only when it is running or has a
//! problem. A long press gives the machine's menu
//! (`AppController::machine_menu`); a folder's heading folds it, and its own
//! long press renames or deletes it.

use std::cell::RefCell;

use objc2::rc::Retained;
use objc2::runtime::{NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{define_class, msg_send, DefinedClass, MainThreadMarker, MainThreadOnly};
use objc2_core_foundation::CGPoint;
use objc2_foundation::{NSIndexPath, NSInteger};
use objc2_ui_kit::{
    UIScrollViewDelegate, NSIndexPathUIKitAdditions, UIButton, UIButtonConfiguration, UIColor, UIContextMenuConfiguration, UIControlEvents,
    UIImageView, UIListContentConfiguration, UIMenuElement, UITableView, UITableViewCell, UITableViewCellAccessoryType,
    UITableViewDataSource, UITableViewDelegate, UITableViewStyle, UIView,
};
use iris_gui_core::controller::app::{AppAction, GroupKey, LibraryGroup, RowDot};
use iris_gui_core::controller::commands::menu as m;
use iris_gui_core::controller::ids;

use crate::ui::{self, ns};

#[derive(Default)]
pub struct State {
    groups: RefCell<Vec<LibraryGroup>>,
}

/// The groups, shared by the table's data source and its delegate.
type Shared = std::rc::Rc<State>;

impl State {
    /// The rows a section shows: none while its folder is folded.
    fn rows(&self, section: usize) -> usize {
        self.groups.borrow().get(section).map_or(0, |g| if g.collapsed { 0 } else { g.rows.len() })
    }
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISLibrarySource"]
    #[ivars = Shared]
    pub struct Source;

    unsafe impl NSObjectProtocol for Source {}

    unsafe impl UITableViewDataSource for Source {
        #[unsafe(method(numberOfSectionsInTableView:))]
        fn sections(&self, _t: &UITableView) -> NSInteger {
            self.ivars().groups.borrow().len() as NSInteger
        }

        #[unsafe(method(tableView:numberOfRowsInSection:))]
        fn rows(&self, _t: &UITableView, section: NSInteger) -> NSInteger {
            self.ivars().rows(section as usize) as NSInteger
        }

        #[unsafe(method(tableView:cellForRowAtIndexPath:))]
        fn cell(&self, t: &UITableView, at: &NSIndexPath) -> *mut UITableViewCell {
            Retained::autorelease_return(self.make_cell(t, at))
        }
    }
);

impl Source {
    fn make_cell(&self, t: &UITableView, at: &NSIndexPath) -> Retained<UITableViewCell> {
            let mtm = self.mtm();
            let cell = t.dequeueReusableCellWithIdentifier(&ns("machine")).unwrap_or_else(|| {
                UITableViewCell::initWithStyle_reuseIdentifier(
                    mtm.alloc(),
                    objc2_ui_kit::UITableViewCellStyle::Subtitle,
                    Some(&ns("machine")),
                )
            });
            let groups = self.ivars().groups.borrow();
            let Some(r) = groups.get(at.section() as usize).and_then(|g| g.rows.get(at.row() as usize)) else { return cell };
            let content = UIListContentConfiguration::subtitleCellConfiguration(mtm);
            content.setText(Some(&ns(&r.name)));
            content.setSecondaryText(Some(&ns(&r.subtitle)));
            if let Some(img) = ui::machine_image(r.icon, 36.0) {
                content.setImage(Some(&img));
            }
            cell.setContentConfiguration(Some(ProtocolObject::from_ref(&*content)));
            ui::set_id(&cell, &format!("library.row:{}", r.name));
            // The dot: green while running, orange with a problem (the reason
            // is what the summary page says).
            let dot = match &r.dot {
                Some(RowDot::Running) => Some(("circle.fill", UIColor::systemGreenColor())),
                Some(RowDot::Problem(_)) => Some(("exclamationmark.triangle.fill", UIColor::systemOrangeColor())),
                None => None,
            };
            match dot.and_then(|(name, color)| ui::symbol(name).map(|i| (i, color))) {
                Some((img, color)) => {
                    let v = UIImageView::initWithImage(mtm.alloc(), Some(&img));
                    // SAFETY: a plain setter.
                    unsafe { v.setTintColor(Some(&color)) };
                    cell.setAccessoryView(Some(&v));
                }
                None => {
                    cell.setAccessoryView(None);
                    cell.setAccessoryType(UITableViewCellAccessoryType::None);
                }
            }
        cell
    }
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISLibraryDelegate"]
    #[ivars = Shared]
    pub struct Delegate;

    unsafe impl NSObjectProtocol for Delegate {}

    unsafe impl UIScrollViewDelegate for Delegate {}

    unsafe impl UITableViewDelegate for Delegate {
        #[unsafe(method(tableView:didSelectRowAtIndexPath:))]
        fn did_select(&self, _t: &UITableView, at: &NSIndexPath) {
            let name = {
                let groups = self.ivars().groups.borrow();
                groups.get(at.section() as usize).and_then(|g| g.rows.get(at.row() as usize)).map(|r| r.name.clone())
            };
            if let Some(name) = name {
                crate::app::dispatch(AppAction::Select(name));
                crate::app::chose_machine();
            }
        }

        /// A folder's heading: a button that folds it, and a long press for
        /// its own commands. A family's is a plain title.
        #[unsafe(method(tableView:viewForHeaderInSection:))]
        fn header(&self, _t: &UITableView, section: NSInteger) -> *mut UIView {
            match self.make_header(section) {
                Some(v) => Retained::autorelease_return(v),
                None => std::ptr::null_mut(),
            }
        }

        #[unsafe(method(tableView:contextMenuConfigurationForRowAtIndexPath:point:))]
        fn context_menu(&self, _t: &UITableView, at: &NSIndexPath, _p: CGPoint) -> *mut UIContextMenuConfiguration {
            match self.make_context_menu(at) {
                Some(c) => Retained::autorelease_return(c),
                None => std::ptr::null_mut(),
            }
        }
    }
);

impl Delegate {
    fn make_header(&self, section: NSInteger) -> Option<Retained<UIView>> {
            let g = self.ivars().groups.borrow().get(section as usize).cloned()?;
            let mtm = self.mtm();
            let config = UIButtonConfiguration::plainButtonConfiguration(mtm);
            config.setTitle(Some(&ns(&g.title)));
            let chevron = match (&g.key, g.collapsed) {
                (GroupKey::Folder(_), true) => Some("chevron.right"),
                (GroupKey::Folder(_), false) => Some("chevron.down"),
                _ => None,
            };
            config.setImage(chevron.and_then(|c| ui::symbol_at(c, 11.0)).as_deref());
            config.setImagePadding(6.0);
            config.setBaseForegroundColor(Some(&UIColor::secondaryLabelColor()));
            let b = UIButton::buttonWithConfiguration_primaryAction(&config, None);
            b.setContentHorizontalAlignment(objc2_ui_kit::UIControlContentHorizontalAlignment::Leading);
            if let GroupKey::Folder(folder) = g.key.clone() {
                let f = folder.clone();
                ui::on(&b, UIControlEvents::PrimaryActionTriggered, move |_| {
                    crate::app::dispatch(AppAction::ToggleFolder { folder: f.clone() })
                });
                let (rename, delete) = (folder.clone(), folder);
                let items = vec![
                    ui::element(ui::action(&t!("mb-rename"), ui::symbol("pencil"), move || {
                        crate::app::dispatch(AppAction::RenameFolder { folder: rename.clone() })
                    })),
                    ui::element(ui::action(&t!("mb-delete"), ui::symbol("trash"), move || {
                        crate::app::dispatch(AppAction::DeleteFolder { folder: delete.clone() })
                    })),
                ];
                // SAFETY: a menu the button keeps; shown on a long press.
                b.setMenu(Some(&ui::menu("", None, items)));
            }
            Some(Retained::into_super(Retained::into_super(b)))
    }

    fn make_context_menu(&self, at: &NSIndexPath) -> Option<Retained<UIContextMenuConfiguration>> {
            let name = {
                let groups = self.ivars().groups.borrow();
                groups.get(at.section() as usize)?.rows.get(at.row() as usize)?.name.clone()
            };
            let provider = block2::RcBlock::new(move |_suggested: std::ptr::NonNull<objc2_foundation::NSArray<UIMenuElement>>| {
                Retained::autorelease_return(machine_menu(&name))
            });
            // SAFETY: a provider returning an autoreleased menu, as a block's
            // return value is.
            Some(unsafe {
                UIContextMenuConfiguration::configurationWithIdentifier_previewProvider_actionProvider(
                    None,
                    std::ptr::null_mut(),
                    &*provider as *const _ as *mut _,
                    MainThreadMarker::from(self),
                )
            })
    }
}

/// A machine's long-press menu, in the controller's sections. The Finder
/// entries have no iPad counterpart and are left out.
fn machine_menu(name: &str) -> Retained<objc2_ui_kit::UIMenu> {
    let sections = crate::app::machine_menu(name).unwrap_or_default();
    let items: Vec<Retained<UIMenuElement>> = sections
        .iter()
        .map(|entries| {
            let actions = entries
                .iter()
                .filter(|e| !e.id.ends_with(m::SHOW_IN_FINDER) && !e.id.ends_with(m::OPEN_CONFIG))
                .map(|e| ui::element(ui::entry_action(e)))
                .collect::<Vec<_>>();
            ui::section(actions)
        })
        .collect();
    ui::menu("", None, items)
}

pub struct Library {
    pub table: Retained<UITableView>,
    source: Retained<Source>,
    /// What the list shows in place of rows while there is no machine.
    empty: Retained<UIView>,
    _delegate: Retained<Delegate>,
}

impl Library {
    pub fn new(mtm: MainThreadMarker) -> Self {
        let state = std::rc::Rc::new(State::default());
        let source: Retained<Source> = {
            let this = mtm.alloc::<Source>().set_ivars(state.clone());
            // SAFETY: NSObject's plain init.
            unsafe { msg_send![super(this), init] }
        };
        let delegate: Retained<Delegate> = {
            let this = mtm.alloc::<Delegate>().set_ivars(state);
            // SAFETY: NSObject's plain init.
            unsafe { msg_send![super(this), init] }
        };
        let table = UITableView::initWithFrame_style(mtm.alloc(), objc2_core_foundation::CGRect::default(), UITableViewStyle::InsetGrouped);
        // SAFETY: the source lives as long as the table (both are kept in `Library`).
        unsafe {
            table.setDataSource(Some(ProtocolObject::from_ref(&*source)));
            table.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        }
        ui::set_id(&table, ids::library::LIST);
        let empty = UIView::new(mtm);
        let new = ui::filled_button(&t!("tb-new-machine"), || crate::app::command(iris_gui_core::controller::commands::menu::NEW_MACHINE));
        ui::set_id(&new, "library.new-machine");
        let start = ui::stack(&[ui::view(&ui::secondary(&t!("ipad-no-machine"))), ui::view(&new)], true, 16.0);
        start.setAlignment(objc2_ui_kit::UIStackViewAlignment::Center);
        start.setTranslatesAutoresizingMaskIntoConstraints(false);
        empty.addSubview(&start);
        start.centerXAnchor().constraintEqualToAnchor(&empty.centerXAnchor()).setActive(true);
        start.centerYAnchor().constraintEqualToAnchor(&empty.centerYAnchor()).setActive(true);
        table.setBackgroundView(Some(&empty));
        Self { table, empty, source, _delegate: delegate }
    }

    /// Show `groups`, with the selected machine highlighted. Reloads only on
    /// a change.
    pub fn refresh(&self, groups: Vec<LibraryGroup>) {
        let st = self.source.ivars();
        if *st.groups.borrow() != groups {
            let none = groups.iter().all(|g| g.rows.is_empty() && !g.collapsed);
            self.table.setBackgroundView(none.then_some(&*self.empty));
            *st.groups.borrow_mut() = groups;
            self.table.reloadData();
        }
        let selected = st.groups.borrow().iter().enumerate().find_map(|(s, g)| {
            (!g.collapsed).then_some(())?;
            g.rows.iter().position(|r| r.selected).map(|r| (s, r))
        });
        match selected {
            Some((s, r)) => {
                let path = NSIndexPath::indexPathForRow_inSection(r as NSInteger, s as NSInteger);
                if self.table.indexPathForSelectedRow().is_none_or(|p| p.section() != s as NSInteger || p.row() != r as NSInteger) {
                    self.table.selectRowAtIndexPath_animated_scrollPosition(Some(&path), false, objc2_ui_kit::UITableViewScrollPosition::None);
                }
            }
            None => {
                if let Some(p) = self.table.indexPathForSelectedRow() {
                    self.table.deselectRowAtIndexPath_animated(&p, false);
                }
            }
        }
    }
}

