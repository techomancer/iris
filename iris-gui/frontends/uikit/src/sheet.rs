//! A sheet: a navigation controller over one page, with a Close button that
//! reports to the shell (`app::panel_closed`). Sheets are modal while open
//! (a swipe down does not dismiss them): the controller decides when they
//! close, as the AppKit shell's windows close when their controllers say.

use objc2::rc::Retained;
use objc2::MainThreadMarker;
use objc2_foundation::NSArray;
use objc2_ui_kit::{
    UIBarButtonItem, UIBarButtonSystemItem, UIColor, UIModalPresentationStyle, UINavigationController, UIScrollView,
    UIStackView, UIView, UIViewController,
};

use crate::panels::Which;
use crate::ui::{self, ns};

pub struct Sheet {
    /// What is presented.
    pub vc: Retained<UIViewController>,
    /// The page inside it.
    pub page: Retained<UIViewController>,
}

impl Sheet {
    /// A sheet titled `title` whose Close reports `which`.
    pub fn new(mtm: MainThreadMarker, title: &str, which: Which) -> Self {
        let page = UIViewController::new(mtm);
        if let Some(v) = page.view() {
            v.setBackgroundColor(Some(&UIColor::systemGroupedBackgroundColor()));
        }
        let item = page.navigationItem();
        item.setTitle(Some(&ns(title)));
        let close = ui::action(&t!("common-close"), None, move || crate::app::panel_closed(which));
        let done = UIBarButtonItem::initWithBarButtonSystemItem_primaryAction(mtm.alloc(), UIBarButtonSystemItem::Close, Some(&close));
        item.setRightBarButtonItems(Some(&NSArray::from_retained_slice(&[done])));
        let nav = UINavigationController::initWithRootViewController(mtm.alloc(), &page);
        nav.setModalPresentationStyle(UIModalPresentationStyle::FormSheet);
        nav.setModalInPresentation(true);
        Self { vc: Retained::into_super(nav), page }
    }

    /// The page's view.
    pub fn view(&self) -> Retained<UIView> {
        self.page.view().expect("a view controller's view")
    }

    /// Put `content` in a scroll view filling the page, with margins.
    pub fn scrolling(&self, content: &UIStackView) -> Retained<UIScrollView> {
        let mtm = ui::mtm();
        let root = self.view();
        let scroll = UIScrollView::new(mtm);
        scroll.setTranslatesAutoresizingMaskIntoConstraints(false);
        root.addSubview(&scroll);
        let safe = root.safeAreaLayoutGuide();
        scroll.leadingAnchor().constraintEqualToAnchor(&safe.leadingAnchor()).setActive(true);
        scroll.trailingAnchor().constraintEqualToAnchor(&safe.trailingAnchor()).setActive(true);
        scroll.topAnchor().constraintEqualToAnchor(&safe.topAnchor()).setActive(true);
        scroll.bottomAnchor().constraintEqualToAnchor(&safe.bottomAnchor()).setActive(true);
        content.setTranslatesAutoresizingMaskIntoConstraints(false);
        scroll.addSubview(content);
        let guide = scroll.contentLayoutGuide();
        let frame = scroll.frameLayoutGuide();
        content.topAnchor().constraintEqualToAnchor_constant(&guide.topAnchor(), 20.0).setActive(true);
        content.bottomAnchor().constraintEqualToAnchor_constant(&guide.bottomAnchor(), -20.0).setActive(true);
        content.leadingAnchor().constraintEqualToAnchor_constant(&frame.leadingAnchor(), 20.0).setActive(true);
        content.trailingAnchor().constraintEqualToAnchor_constant(&frame.trailingAnchor(), -20.0).setActive(true);
        scroll
    }
}
