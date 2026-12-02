//! `iris --tui`: build a configuration in the terminal, then run it.
//!
//! A file browser opens and creates `.toml` files; the slot view shows the machine's slots with what is in each, and
//! adds, edits and removes devices there; `e` edits the whole file as text in `$VISUAL`/`$EDITOR`. A file in the older
//! spellings reads into the current ones, and saving writes those (the original is kept as `.bak`). Run hands the
//! config back to `load_config`, which starts the machine as it would from a file, and the terminal goes to the monitor.

mod model;
mod settings;

use std::io::IsTerminal;
use std::path::{Path, PathBuf};

use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Clear, List, ListItem, ListState, Paragraph, Wrap};
use ratatui::{DefaultTerminal, Frame};

use crate::config::{Cli, MachineConfig, MachineProfile, DEFAULT_CONFIG};
use crate::slot_path::MachineSlotPath;
use model::{Content, Doc, Form, FormKind};

/// Run the builder. `Some(config)` to run it, `None` when the user quit.
pub fn run(cli: &Cli) -> Result<Option<MachineConfig>, String> {
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return Err("needs a terminal".into());
    }
    let mut app = App::new(cli)?;
    let mut term = ratatui::init();
    let result = app.run(&mut term);
    ratatui::restore();
    result
}

/// A line being typed: its text and the cursor, in characters.
#[derive(Clone, Default)]
struct Input {
    text: String,
    cursor: usize,
}

impl Input {
    fn new(text: &str) -> Input {
        Input { text: text.to_string(), cursor: text.chars().count() }
    }

    fn byte(&self, c: usize) -> usize {
        self.text.char_indices().nth(c).map_or(self.text.len(), |(i, _)| i)
    }

    /// Apply a key: true when the key was the input's.
    fn key(&mut self, k: KeyEvent) -> bool {
        let n = self.text.chars().count();
        match k.code {
            KeyCode::Char(c) if !k.modifiers.contains(KeyModifiers::CONTROL) => {
                let at = self.byte(self.cursor);
                self.text.insert(at, c);
                self.cursor += 1;
            }
            KeyCode::Char('u') => {
                self.text.clear();
                self.cursor = 0;
            }
            KeyCode::Backspace if self.cursor > 0 => {
                self.cursor -= 1;
                let at = self.byte(self.cursor);
                self.text.remove(at);
            }
            KeyCode::Delete if self.cursor < n => {
                let at = self.byte(self.cursor);
                self.text.remove(at);
            }
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Right => self.cursor = (self.cursor + 1).min(n),
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = n,
            _ => return false,
        }
        true
    }

    /// The text with the cursor drawn as a reversed cell.
    fn line(&self) -> Line<'static> {
        let (a, b) = self.text.split_at(self.byte(self.cursor));
        let mut rest = b.chars();
        let at = rest.next().map_or(" ".to_string(), String::from);
        Line::from(vec![Span::raw(a.to_string()), Span::styled(at, Style::new().add_modifier(Modifier::REVERSED)), Span::raw(rest.collect::<String>())])
    }
}

/// What the file browser picks: a config to open, or a file whose path goes into a form's field.
enum Pick {
    Open,
    /// `dir`: the field takes a directory, which `.` (the one shown) picks; only directories are listed.
    Value { form: Form, field: usize, dir: bool },
}

struct Browser {
    dir: PathBuf,
    /// Names, directories first, each with whether it is a directory.
    entries: Vec<(String, bool)>,
    sel: usize,
    pick: Pick,
}

impl Browser {
    fn new(dir: PathBuf, pick: Pick) -> Browser {
        let mut b = Browser { dir, entries: Vec::new(), sel: 0, pick };
        b.read();
        b
    }

    fn read(&mut self) {
        let all = matches!(self.pick, Pick::Value { dir: false, .. });
        let dirs_only = matches!(self.pick, Pick::Value { dir: true, .. });
        let mut entries: Vec<(String, bool)> = std::fs::read_dir(&self.dir)
            .map(|rd| {
                rd.filter_map(Result::ok)
                    .filter_map(|e| {
                        let name = e.file_name().to_string_lossy().to_string();
                        let dir = e.path().is_dir();
                        (dir || (all && !dirs_only) || (!dirs_only && name.ends_with(".toml"))).then_some((name, dir))
                    })
                    .filter(|(n, _)| !n.starts_with('.'))
                    .collect()
            })
            .unwrap_or_default();
        entries.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.to_lowercase().cmp(&b.0.to_lowercase())));
        entries.insert(0, ("..".into(), true));
        if dirs_only {
            entries.insert(0, (".".into(), true));
        }
        self.entries = entries;
        self.sel = self.sel.min(self.entries.len() - 1);
    }

    fn select(&mut self, name: &str) {
        if let Some(i) = self.entries.iter().position(|(n, _)| n == name) {
            self.sel = i;
        }
    }

    fn enter_dir(&mut self, name: &str) {
        let from = self.dir.file_name().map(|n| n.to_string_lossy().to_string());
        self.dir = if name == ".." { self.dir.parent().map(Path::to_path_buf).unwrap_or_else(|| self.dir.clone()) } else { self.dir.join(name) };
        self.sel = 0;
        self.read();
        if let (Some(from), true) = (from, name == "..") {
            self.select(&from);
        }
    }
}

enum MachineThen {
    /// A new file under this name.
    New(PathBuf),
    /// A new machine with no name yet: the first save asks for one, suggesting this.
    Untitled(PathBuf),
}

enum PromptThen {
    NewFile,
    SaveAs,
}

enum ConfirmThen {
    Quit,
    Open(PathBuf),
    /// Save before a run from this directory.
    SaveBeforeRun(PathBuf),
    /// Run with these problems; the directory to go back to if not.
    RunAnyway(PathBuf),
    /// Edit this text (which did not read) again, for the open file or the file it is.
    Edit(String, Target),
}

enum Popup {
    Types { path: MachineSlotPath, types: Vec<&'static str>, sel: usize },
    Form { form: Form, sel: usize, edit: Option<Input>, error: String },
    /// The values a form's line takes, as a list, with typing one last.
    Choose { form: Form, field: usize, sel: usize, error: String },
    Machine { sel: usize, then: MachineThen },
    Prompt { title: String, input: Input, then: PromptThen },
    Confirm { text: String, keys: &'static str, then: ConfirmThen },
    Run { dirs: Vec<(String, PathBuf)>, sel: usize },
    Help,
}

/// What text edited in the user's editor becomes.
#[derive(Clone)]
enum Target {
    /// The open file's config.
    Doc,
    /// The file at this path, which did not read as it was.
    File(PathBuf),
}

/// What the loop does after a key.
enum Flow {
    Go,
    Exit(Option<MachineConfig>),
    /// Edit this text in the user's editor.
    Editor(String, Target),
}

#[derive(PartialEq)]
enum Screen {
    Browse,
    Slots,
}

struct App<'a> {
    /// Applied to the first file opened or created, as the command line changes a file.
    cli: Option<&'a Cli>,
    doc: Option<Doc>,
    screen: Screen,
    browser: Browser,
    sel: usize,
    popup: Option<Popup>,
    status: String,
    /// The current config's warnings and problems, recomputed when it changes.
    check: (Vec<String>, Vec<String>),
}

impl<'a> App<'a> {
    fn new(cli: &'a Cli) -> Result<App<'a>, String> {
        let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
        let mut app = App { cli: Some(cli), doc: None, screen: Screen::Browse, browser: Browser::new(cwd, Pick::Open), sel: 0, popup: None, status: String::new(), check: Default::default() };
        app.browser.select(DEFAULT_CONFIG);
        if cli.config != DEFAULT_CONFIG {
            let path = PathBuf::from(&cli.config);
            if path.exists() {
                app.open(&path);
            } else {
                match cli.machine.as_deref().map(MachineProfile::from_name) {
                    Some(Ok(p)) => app.create(&path, p, true),
                    _ => app.popup = Some(Popup::Machine { sel: 0, then: MachineThen::New(path) }),
                }
            }
        } else if !Path::new(DEFAULT_CONFIG).exists() {
            // As a first run with no file: a machine to build, named when it is saved.
            app.popup = Some(Popup::Machine { sel: 0, then: MachineThen::Untitled(PathBuf::from(DEFAULT_CONFIG)) });
            app.status = "choose a machine to build, or Esc for the files".into();
        } else {
            app.status = "Enter opens a file, n makes a new one, ? for help".into();
        }
        Ok(app)
    }

    fn run(&mut self, term: &mut DefaultTerminal) -> Result<Option<MachineConfig>, String> {
        loop {
            term.draw(|f| self.draw(f)).map_err(|e| e.to_string())?;
            let Event::Key(k) = event::read().map_err(|e| e.to_string())? else { continue };
            if k.kind != KeyEventKind::Press {
                continue;
            }
            match self.key(k) {
                Flow::Go => {}
                Flow::Exit(cfg) => return Ok(cfg),
                Flow::Editor(text, target) => self.editor(term, text, target),
            }
        }
    }

    // ── documents ──────────────────────────────────────────────────────────

    fn open(&mut self, path: &Path) {
        match Doc::open(path, self.cli.take()) {
            Ok(doc) => {
                self.status = match doc.notes.is_empty() {
                    true => format!("opened {}", path.display()),
                    false => format!("opened {}: converted from older keys, saving writes the current ones", path.display()),
                };
                self.set_doc(doc);
            }
            Err(e) => {
                let text = std::fs::read_to_string(path).unwrap_or_default();
                self.popup = Some(Popup::Confirm {
                    text: format!("{} does not read:\n\n{e}", path.display()),
                    keys: "e: fix it in your editor (the file is written when you save) · Esc: back",
                    then: ConfirmThen::Edit(text, Target::File(path.to_path_buf())),
                });
            }
        }
    }

    fn create(&mut self, path: &Path, profile: MachineProfile, named: bool) {
        match Doc::create(path, profile, self.cli.take(), named) {
            Ok(doc) => {
                self.status = match named {
                    true => format!("new {} for the {}; s saves it", path.display(), profile.label()),
                    false => format!("a new {}; s saves it under a name you choose", profile.label()),
                };
                self.set_doc(doc);
            }
            Err(e) => self.status = e,
        }
    }

    fn set_doc(&mut self, doc: Doc) {
        self.doc = Some(doc);
        self.sel = 0;
        self.screen = Screen::Slots;
        self.recheck();
    }

    fn recheck(&mut self) {
        self.check = self.doc.as_ref().map(Doc::check).unwrap_or_default();
    }

    fn save(&mut self, to: Option<PathBuf>) {
        if to.is_none() && self.doc.as_ref().is_some_and(|d| !d.named) {
            self.save_as();
            return;
        }
        if let Some(doc) = &mut self.doc {
            self.status = doc.save(to).unwrap_or_else(|e| format!("not saved: {e}"));
        }
    }

    /// Ask where to save the file.
    fn save_as(&mut self) {
        if let Some(doc) = &self.doc {
            let name = doc.path.to_string_lossy().to_string();
            self.popup = Some(Popup::Prompt { title: "Save as".into(), input: Input::new(&name), then: PromptThen::SaveAs });
        }
    }

    /// Edit `text` in `$VISUAL`/`$EDITOR` with the terminal handed over, then read it back.
    fn editor(&mut self, term: &mut DefaultTerminal, text: String, target: Target) {
        let file = std::env::temp_dir().join(format!("iris-tui-{}.toml", std::process::id()));
        if let Err(e) = std::fs::write(&file, &text) {
            self.status = format!("{}: {e}", file.display());
            return;
        }
        let editor = std::env::var("VISUAL").or_else(|_| std::env::var("EDITOR")).unwrap_or_else(|_| if cfg!(windows) { "notepad".into() } else { "vi".into() });
        let mut words = editor.split_whitespace();
        ratatui::restore();
        let ran = match words.next() {
            Some(cmd) => std::process::Command::new(cmd).args(words).arg(&file).status().map_err(|e| format!("{editor}: {e}")),
            None => Err("no editor".into()),
        };
        *term = ratatui::init();
        // Erase what the editor left, without asking the terminal where its cursor is (which `clear` does first).
        let _ = ratatui::crossterm::execute!(std::io::stdout(), ratatui::crossterm::terminal::Clear(ratatui::crossterm::terminal::ClearType::All));
        let _ = term.clear();
        let edited = ran.and_then(|_| std::fs::read_to_string(&file).map_err(|e| e.to_string()));
        let _ = std::fs::remove_file(&file);
        let edited = match edited {
            Ok(t) => t,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        if edited == text && matches!(target, Target::Doc) {
            self.status = "unchanged".into();
            return;
        }
        let read = match &target {
            Target::Doc => match &mut self.doc {
                Some(doc) => doc.set_text(&edited).map(|()| "edited".to_string()),
                None => return,
            },
            Target::File(path) => Doc::from_text(path, &edited).map(|doc| {
                self.set_doc(doc);
                format!("{} reads now; s saves it", path.display())
            }),
        };
        match read {
            Ok(said) => {
                self.status = said;
                self.recheck();
            }
            Err(e) => {
                self.popup = Some(Popup::Confirm { text: format!("The text does not read:\n\n{e}"), keys: "e: edit again · Esc: drop the edit", then: ConfirmThen::Edit(edited, target) })
            }
        }
    }

    // ── keys ───────────────────────────────────────────────────────────────

    fn key(&mut self, k: KeyEvent) -> Flow {
        if k.code == KeyCode::Char('c') && k.modifiers.contains(KeyModifiers::CONTROL) {
            return Flow::Exit(None);
        }
        if let Some(popup) = self.popup.take() {
            return self.popup_key(popup, k);
        }
        match self.screen {
            Screen::Browse => self.browse_key(k),
            Screen::Slots => self.slots_key(k),
        }
    }

    fn quit(&mut self) -> Flow {
        match self.doc.as_ref().is_some_and(|d| d.dirty) {
            true => {
                self.popup = Some(Popup::Confirm { text: "Quit without saving?".into(), keys: "y: quit · Esc: stay", then: ConfirmThen::Quit });
                Flow::Go
            }
            false => Flow::Exit(None),
        }
    }

    fn browse_key(&mut self, k: KeyEvent) -> Flow {
        let n = self.browser.entries.len();
        match k.code {
            KeyCode::Up | KeyCode::Char('k') => self.browser.sel = self.browser.sel.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => self.browser.sel = (self.browser.sel + 1).min(n - 1),
            KeyCode::PageUp => self.browser.sel = self.browser.sel.saturating_sub(10),
            KeyCode::PageDown => self.browser.sel = (self.browser.sel + 10).min(n - 1),
            KeyCode::Backspace | KeyCode::Left | KeyCode::Char('h') => self.browser.enter_dir(".."),
            KeyCode::Enter | KeyCode::Right | KeyCode::Char('l') => {
                let (name, dir) = self.browser.entries[self.browser.sel].clone();
                if name == "." {
                    let path = relative(&self.browser.dir);
                    return self.picked(path);
                } else if dir {
                    self.browser.enter_dir(&name);
                } else {
                    let path = relative(&self.browser.dir.join(&name));
                    return self.picked(path);
                }
            }
            KeyCode::Char('n') if matches!(self.browser.pick, Pick::Open) => {
                self.popup = Some(Popup::Prompt { title: "New file".into(), input: Input::new("iris.toml"), then: PromptThen::NewFile });
            }
            KeyCode::Esc | KeyCode::Tab if self.doc.is_some() || matches!(self.browser.pick, Pick::Value { .. }) => self.leave_browser(None),
            KeyCode::Char('?') => self.popup = Some(Popup::Help),
            KeyCode::Char('q') | KeyCode::Esc => return self.quit(),
            _ => {}
        }
        Flow::Go
    }

    /// A file chosen in the browser.
    fn picked(&mut self, path: PathBuf) -> Flow {
        match &self.browser.pick {
            Pick::Open if self.doc.as_ref().is_some_and(|d| d.dirty) => {
                self.popup = Some(Popup::Confirm { text: "Open another file without saving this one?".into(), keys: "y: open · Esc: stay", then: ConfirmThen::Open(path) });
            }
            Pick::Open => self.open(&path),
            Pick::Value { .. } => self.leave_browser(Some(path)),
        }
        Flow::Go
    }

    /// Back from the browser: to the slots, or to the form whose value it picked.
    fn leave_browser(&mut self, value: Option<PathBuf>) {
        let pick = std::mem::replace(&mut self.browser.pick, Pick::Open);
        self.browser.read();
        if let Pick::Value { mut form, field, .. } = pick {
            if let Some(v) = value {
                form.fields[field].pick(&v.to_string_lossy());
            }
            self.popup = Some(Popup::Form { form, sel: field, edit: None, error: String::new() });
        }
        if self.doc.is_some() {
            self.screen = Screen::Slots;
        }
    }

    fn slots_key(&mut self, k: KeyEvent) -> Flow {
        let Some(doc) = &self.doc else {
            self.screen = Screen::Browse;
            return Flow::Go;
        };
        let (rows, unplaced) = doc.rows();
        let n = rows.len() + unplaced.len();
        let row = rows.get(self.sel);
        let lost = self.sel.checked_sub(rows.len()).and_then(|i| unplaced.get(i));
        match k.code {
            KeyCode::Up | KeyCode::Char('k') => self.sel = self.sel.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => self.sel = (self.sel + 1).min(n.saturating_sub(1)),
            KeyCode::PageUp => self.sel = self.sel.saturating_sub(10),
            KeyCode::PageDown => self.sel = (self.sel + 10).min(n.saturating_sub(1)),
            KeyCode::Home => self.sel = 0,
            KeyCode::End => self.sel = n.saturating_sub(1),
            KeyCode::Enter => {
                if let Some(u) = lost {
                    if let Some(form) = doc.edit_form(Some(u.index), &MachineSlotPath::root()) {
                        self.popup = Some(Popup::Form { form, sel: 0, edit: None, error: u.error.clone() });
                    }
                } else if let Some(r) = row {
                    match &r.content {
                        Content::Device { index, .. } => match doc.edit_form(*index, &r.path) {
                            Some(form) => self.popup = Some(Popup::Form { form, sel: 0, edit: None, error: String::new() }),
                            None => self.status = "nothing to edit here".into(),
                        },
                        Content::Empty if r.open => {
                            let types = doc.types_for(&r.path);
                            match types.is_empty() {
                                true => self.status = format!("{} takes nothing iris models", r.path),
                                false => self.popup = Some(Popup::Types { path: r.path.clone(), types, sel: 0 }),
                            }
                        }
                        _ => self.status = format!("{} is part of the machine", r.path),
                    }
                }
            }
            KeyCode::Char('a') => {
                if let Some(r) = row.filter(|r| r.open) {
                    let types = doc.types_for(&r.path);
                    if !types.is_empty() {
                        self.popup = Some(Popup::Types { path: r.path.clone(), types, sel: 0 });
                    }
                }
            }
            KeyCode::Char('d') | KeyCode::Delete => {
                let path = row.map(|r| r.path.clone());
                let doc = self.doc.as_mut().expect("a doc");
                match (lost.map(|u| u.index), row.map(|r| r.content.clone())) {
                    (Some(i), _) | (None, Some(Content::Device { index: Some(i), default: false, .. })) => {
                        doc.remove(i);
                        self.status = "removed".into();
                    }
                    (None, Some(Content::Device { default: true, .. })) => {
                        doc.leave_empty(&path.expect("a row"));
                        self.status = "the slot is left empty (a none entry)".into();
                    }
                    _ => self.status = "nothing to remove here".into(),
                }
                self.recheck();
            }
            KeyCode::Char('m') => self.popup = Some(Popup::Form { form: doc.machine_form(), sel: 0, edit: None, error: String::new() }),
            KeyCode::Char('c') => match doc.settings_form() {
                Ok(form) => self.popup = Some(Popup::Form { form, sel: 0, edit: None, error: String::new() }),
                Err(e) => self.status = e,
            },
            KeyCode::Char('e') => match doc.text() {
                Ok(text) => return Flow::Editor(text, Target::Doc),
                Err(e) => self.status = e,
            },
            KeyCode::Char('s') => self.save(None),
            KeyCode::Char('S') => self.save_as(),
            KeyCode::Char('r') => self.popup = Some(Popup::Run { dirs: run_dirs(&doc.path), sel: 0 }),
            KeyCode::Char('o') | KeyCode::Tab => {
                self.screen = Screen::Browse;
                self.browser.read();
            }
            KeyCode::Char('?') => self.popup = Some(Popup::Help),
            KeyCode::Char('q') | KeyCode::Esc => return self.quit(),
            _ => {}
        }
        Flow::Go
    }

    fn popup_key(&mut self, popup: Popup, k: KeyEvent) -> Flow {
        let up = matches!(k.code, KeyCode::Up | KeyCode::Char('k'));
        let down = matches!(k.code, KeyCode::Down | KeyCode::Char('j'));
        match popup {
            Popup::Help => {}
            Popup::Types { path, types, mut sel } => match k.code {
                KeyCode::Enter => {
                    let form = self.doc.as_ref().expect("a doc").new_form(types[sel], &path);
                    // The first of the type's own keys: type, name and at come first.
                    let first = 3.min(form_len(&form) - 1);
                    self.popup = Some(Popup::Form { form, sel: first, edit: None, error: String::new() });
                }
                KeyCode::Esc => {}
                _ => {
                    if up {
                        sel = sel.saturating_sub(1);
                    } else if down {
                        sel = (sel + 1).min(types.len() - 1);
                    }
                    self.popup = Some(Popup::Types { path, types, sel });
                }
            },
            Popup::Machine { mut sel, then } => match k.code {
                KeyCode::Enter => {
                    let p = MachineProfile::ALL[sel];
                    match then {
                        MachineThen::New(path) => self.create(&path, p, true),
                        MachineThen::Untitled(path) => self.create(&path, p, false),
                    }
                }
                KeyCode::Esc => {}
                _ => {
                    if up {
                        sel = sel.saturating_sub(1);
                    } else if down {
                        sel = (sel + 1).min(MachineProfile::ALL.len() - 1);
                    }
                    self.popup = Some(Popup::Machine { sel, then });
                }
            },
            Popup::Form { form, sel, edit, error } => return self.form_key(form, sel, edit, error, k),
            Popup::Choose { form, field, mut sel, error } => {
                let n = form.fields[field].choices.len() + 1;
                match k.code {
                    KeyCode::Enter if sel + 1 == n => {
                        let value = form.fields[field].value.clone();
                        self.popup = Some(Popup::Form { form, sel: field, edit: Some(Input::new(&value)), error });
                    }
                    KeyCode::Enter => {
                        let mut form = form;
                        form.fields[field].value = form.fields[field].choices[sel].clone();
                        let (form, error) = self.changed(form, field, error);
                        self.popup = Some(Popup::Form { form, sel: field, edit: None, error });
                    }
                    KeyCode::Esc => self.popup = Some(Popup::Form { form, sel: field, edit: None, error }),
                    _ => {
                        if up {
                            sel = sel.saturating_sub(1);
                        } else if down {
                            sel = (sel + 1).min(n - 1);
                        }
                        self.popup = Some(Popup::Choose { form, field, sel, error });
                    }
                }
            }
            Popup::Prompt { title, mut input, then } => match k.code {
                KeyCode::Enter => {
                    let path = PathBuf::from(input.text.trim());
                    let path = if path.is_relative() { relative(&self.browser.dir.join(&path)) } else { path };
                    match then {
                        PromptThen::NewFile if path.exists() => self.status = format!("{} exists: open it instead", path.display()),
                        PromptThen::NewFile => self.popup = Some(Popup::Machine { sel: 0, then: MachineThen::New(path) }),
                        PromptThen::SaveAs => self.save(Some(path)),
                    }
                }
                KeyCode::Esc => {}
                _ => {
                    input.key(k);
                    self.popup = Some(Popup::Prompt { title, input, then });
                }
            },
            Popup::Confirm { text, keys, then } => {
                let yes = matches!(k.code, KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter) || matches!(then, ConfirmThen::Edit(..)) && k.code == KeyCode::Char('e');
                let no = matches!(k.code, KeyCode::Char('n') | KeyCode::Char('N'));
                let back = k.code == KeyCode::Esc;
                if !(yes || no || back) {
                    self.popup = Some(Popup::Confirm { text, keys, then });
                    return Flow::Go;
                }
                match then {
                    ConfirmThen::SaveBeforeRun(_) if back => {}
                    ConfirmThen::SaveBeforeRun(dir) => {
                        if yes {
                            if self.doc.as_ref().is_some_and(|d| !d.named) {
                                self.save_as();
                                self.status = "save it, then r runs it".into();
                                return Flow::Go;
                            }
                            self.save(None);
                            if self.doc.as_ref().is_some_and(|d| d.dirty) {
                                return Flow::Go;
                            }
                        }
                        return self.run_from(dir);
                    }
                    ConfirmThen::RunAnyway(dir) if !yes => {
                        let _ = std::env::set_current_dir(dir);
                        self.recheck();
                        self.status = "not run".into();
                    }
                    _ if !yes => {}
                    ConfirmThen::Quit => return Flow::Exit(None),
                    ConfirmThen::Open(path) => self.open(&path),
                    ConfirmThen::RunAnyway(_) => return self.start(),
                    ConfirmThen::Edit(text, target) => return Flow::Editor(text, target),
                }
            }
            Popup::Run { dirs, mut sel } => match k.code {
                KeyCode::Enter => {
                    let dir = dirs[sel].1.clone();
                    match self.doc.as_ref().is_some_and(|d| d.dirty) {
                        true => {
                            self.popup = Some(Popup::Confirm {
                                text: "Save the file before running?".into(),
                                keys: "y: save and run · n: run without saving · Esc: back",
                                then: ConfirmThen::SaveBeforeRun(dir),
                            })
                        }
                        false => return self.run_from(dir),
                    }
                }
                KeyCode::Esc => {}
                _ => {
                    if up {
                        sel = sel.saturating_sub(1);
                    } else if down {
                        sel = (sel + 1).min(dirs.len() - 1);
                    }
                    self.popup = Some(Popup::Run { dirs, sel });
                }
            },
        }
        Flow::Go
    }

    fn form_key(&mut self, mut form: Form, mut sel: usize, edit: Option<Input>, mut error: String, k: KeyEvent) -> Flow {
        let n = form_len(&form);
        if let Some(mut input) = edit {
            match k.code {
                KeyCode::Enter => {
                    form.fields[sel].value = input.text;
                    (form, error) = self.changed(form, sel, error);
                }
                KeyCode::Esc => {}
                _ => {
                    input.key(k);
                    self.popup = Some(Popup::Form { form, sel, edit: Some(input), error });
                    return Flow::Go;
                }
            }
            self.popup = Some(Popup::Form { form, sel, edit: None, error });
            return Flow::Go;
        }
        let apply = sel == form.fields.len();
        match k.code {
            KeyCode::Esc => {
                self.status = "not changed".into();
                return Flow::Go;
            }
            KeyCode::Up | KeyCode::Char('k') => sel = sel.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') | KeyCode::Tab => sel = (sel + 1).min(n - 1),
            KeyCode::Left | KeyCode::Right if !apply && !form.fields[sel].choices.is_empty() => {
                let f = &mut form.fields[sel];
                let at = f.choices.iter().position(|c| *c == f.value);
                let len = f.choices.len();
                let next = match (at, k.code == KeyCode::Right) {
                    (None, true) => 0,
                    (None, false) => len - 1,
                    (Some(i), true) => (i + 1) % len,
                    (Some(i), false) => (i + len - 1) % len,
                };
                f.value = f.choices[next].clone();
                (form, error) = self.changed(form, sel, error);
            }
            KeyCode::Char('b') if !apply => {
                let start = self.doc.as_ref().and_then(|d| d.path.parent().map(Path::to_path_buf)).filter(|p| !p.as_os_str().is_empty());
                let dir = start.unwrap_or_else(|| self.browser.dir.clone());
                self.browser = Browser::new(std::fs::canonicalize(&dir).unwrap_or(dir), Pick::Value { dir: form.fields[sel].is_dir(), form, field: sel });
                self.screen = Screen::Browse;
                return Flow::Go;
            }
            KeyCode::Char('a') | KeyCode::Enter if apply || k.code == KeyCode::Char('a') => {
                let doc = self.doc.as_mut().expect("a doc");
                let done = match form.kind {
                    FormKind::Machine => doc.apply_machine(&form),
                    FormKind::Settings => doc.apply_settings(&form),
                    FormKind::Device => doc.apply(&form),
                };
                match done {
                    Ok(()) => {
                        self.status = match form.kind {
                            FormKind::Machine => "machine settings written; entries that no longer fit are listed at the end".into(),
                            FormKind::Settings => "settings written".into(),
                            FormKind::Device => format!("{} written", form.ty),
                        };
                        self.sel = self.sel.min(self.doc.as_ref().map_or(0, |d| d.rows().0.len()));
                        self.recheck();
                        return Flow::Go;
                    }
                    Err(e) => error = e,
                }
            }
            KeyCode::Enter if !form.fields[sel].choices.is_empty() => {
                let at = form.fields[sel].choices.iter().position(|c| *c == form.fields[sel].value).unwrap_or(0);
                self.popup = Some(Popup::Choose { form, field: sel, sel: at, error });
                return Flow::Go;
            }
            KeyCode::Enter => {
                let value = form.fields[sel].value.clone();
                self.popup = Some(Popup::Form { form, sel, edit: Some(Input::new(&value)), error });
                return Flow::Go;
            }
            _ => {}
        }
        self.popup = Some(Popup::Form { form, sel, edit: None, error });
        Flow::Go
    }

    /// `form` after its line `field` changed: a new type or machine brings the lines that one has.
    fn changed(&self, form: Form, field: usize, error: String) -> (Form, String) {
        let doc = self.doc.as_ref().expect("a doc");
        let redone = match (form.kind, form.fields[field].key.as_str()) {
            (FormKind::Device, "type") if form.value("type") != form.ty => doc.retype(&form, form.value("type")),
            (FormKind::Machine, "profile" | "cpu") => doc.machine_form_for(&form),
            _ => return (form, error),
        };
        match redone {
            Ok(f) => (f, String::new()),
            Err(e) => (form, e),
        }
    }

    /// Go to `dir` and run there, after a look at what the run would refuse.
    fn run_from(&mut self, dir: PathBuf) -> Flow {
        let back = std::env::current_dir().unwrap_or_else(|_| dir.clone());
        if let Err(e) = std::env::set_current_dir(&dir) {
            self.status = format!("{}: {e}", dir.display());
            return Flow::Go;
        }
        self.recheck();
        match self.check.1.is_empty() {
            true => self.start(),
            false => {
                let text = format!("From {}, the run would stop at:\n\n{}", dir.display(), self.check.1.iter().map(|p| format!("• {p}")).collect::<Vec<_>>().join("\n"));
                self.popup = Some(Popup::Confirm { text, keys: "y: run anyway · Esc: back", then: ConfirmThen::RunAnyway(back) });
                Flow::Go
            }
        }
    }

    fn start(&mut self) -> Flow {
        Flow::Exit(self.doc.take().map(|d| d.cfg))
    }

    // ── drawing ────────────────────────────────────────────────────────────

    fn draw(&self, f: &mut Frame) {
        let notes = self.notes();
        // Each note as many rows as it wraps to, at most eight in all.
        let inner = f.area().width.saturating_sub(2).max(1) as usize;
        let rows: usize = notes.iter().map(|l| l.width().div_ceil(inner).max(1)).sum();
        let note_h = if notes.is_empty() { 0 } else { (rows as u16).min(8) + 2 };
        let [head, body, panel, status, foot] =
            Layout::vertical([Constraint::Length(1), Constraint::Min(3), Constraint::Length(note_h), Constraint::Length(1), Constraint::Length(1)]).areas(f.area());
        f.render_widget(Paragraph::new(self.header()).style(Style::new().bg(Color::Blue).fg(Color::White)), head);
        match self.screen {
            Screen::Browse => self.draw_browser(f, body),
            Screen::Slots => self.draw_slots(f, body),
        }
        if !notes.is_empty() {
            let title = format!(" checks: {} problem(s), {} warning(s) ", self.check.1.len(), self.check.0.len());
            f.render_widget(Paragraph::new(Text::from(notes)).wrap(Wrap { trim: false }).block(Block::bordered().title(title)), panel);
        }
        f.render_widget(Paragraph::new(self.status.as_str()), status);
        f.render_widget(Paragraph::new(self.footer()).style(Style::new().dim()), foot);
        if let Some(p) = &self.popup {
            self.draw_popup(f, p);
        }
    }

    fn header(&self) -> Line<'static> {
        match &self.doc {
            Some(d) => Line::from(format!(" iris config · {}{} · {}", d.path.display(), if d.dirty { " *" } else { "" }, d.cfg.machine.profile.label())),
            None => Line::from(" iris config"),
        }
    }

    fn footer(&self) -> &'static str {
        match (&self.popup, &self.screen) {
            (Some(Popup::Form { edit: Some(_), .. }), _) => "type the value · Enter: keep · Esc: undo · Ctrl-U: clear",
            (Some(Popup::Form { .. }), _) => "Enter: edit or choose · ←/→: next choice · b: browse for a file · a: apply · Esc: cancel",
            (Some(Popup::Choose { .. }), _) => "↑/↓: choose · Enter: take · Esc: back to the form",
            (Some(_), _) => "↑/↓: choose · Enter: take · Esc: back",
            (None, Screen::Browse) if matches!(self.browser.pick, Pick::Value { dir: true, .. }) => "Enter on .: take this directory · Enter: open · Backspace: up · Esc: back to the form",
            (None, Screen::Browse) if matches!(self.browser.pick, Pick::Value { .. }) => "Enter: take this file · Backspace: up · Esc: back to the form",
            (None, Screen::Browse) => "Enter: open · n: new file · Backspace: up · Tab: back · ?: help · q: quit",
            (None, Screen::Slots) => "Enter: add/edit · d: remove · m: machine · c: settings · e: edit as text · s: save · S: save as · r: run · o: files · ?: help · q: quit",
        }
    }

    fn notes(&self) -> Vec<Line<'static>> {
        if self.screen != Screen::Slots {
            return Vec::new();
        }
        let mut lines = Vec::new();
        for p in &self.check.1 {
            lines.push(Line::from(format!("✗ {p}")).red());
        }
        for w in &self.check.0 {
            lines.push(Line::from(format!("! {w}")).yellow());
        }
        for n in self.doc.iter().flat_map(|d| &d.notes) {
            lines.push(Line::from(format!("i {n}")).cyan());
        }
        lines
    }

    fn draw_browser(&self, f: &mut Frame, area: Rect) {
        let items: Vec<ListItem> = self
            .browser
            .entries
            .iter()
            .map(|(name, dir)| match dir {
                true => ListItem::new(format!("{name}/")).blue(),
                false => ListItem::new(name.clone()),
            })
            .collect();
        let title = match self.browser.pick {
            Pick::Open => format!(" {} ", self.browser.dir.display()),
            Pick::Value { dir: true, .. } => format!(" choose a directory · {} ", self.browser.dir.display()),
            Pick::Value { .. } => format!(" choose a file · {} ", self.browser.dir.display()),
        };
        let list = List::new(items).block(Block::bordered().title(title)).highlight_style(Style::new().add_modifier(Modifier::REVERSED));
        f.render_stateful_widget(list, area, &mut ListState::default().with_selected(Some(self.browser.sel)));
    }

    fn draw_slots(&self, f: &mut Frame, area: Rect) {
        let Some(doc) = &self.doc else { return };
        let (rows, unplaced) = doc.rows();
        let width = rows.iter().map(|r| 2 * r.depth + r.label.chars().count()).max().unwrap_or(0) + 2;
        let mut items: Vec<ListItem> = rows
            .iter()
            .map(|r| {
                let name = format!("{}{}", "  ".repeat(r.depth), r.label);
                let pad = " ".repeat(width.saturating_sub(name.chars().count()));
                let what = match &r.content {
                    Content::Builtin(part) => Span::raw(part.clone()),
                    Content::Device { summary, default: false, .. } => Span::styled(summary.clone(), Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
                    Content::Device { summary, default: true, .. } => Span::styled(format!("{summary} (default)"), Style::new().add_modifier(Modifier::DIM)),
                    Content::Empty if r.open => Span::styled(format!("- takes {}", r.takes), Style::new().add_modifier(Modifier::DIM)),
                    Content::Empty => Span::styled("-", Style::new().add_modifier(Modifier::DIM)),
                };
                ListItem::new(Line::from(vec![Span::raw(name), Span::raw(pad), what]))
            })
            .collect();
        for u in &unplaced {
            items.push(ListItem::new(Line::from(format!("no slot: {}: {}", u.summary, u.error))).red());
        }
        let title = format!(" {} ", doc.cfg.machine.profile.label());
        let list = List::new(items).block(Block::bordered().title(title)).highlight_style(Style::new().add_modifier(Modifier::REVERSED));
        let mut state = ListState::default().with_selected(Some(self.sel.min((rows.len() + unplaced.len()).saturating_sub(1))));
        f.render_stateful_widget(list, area, &mut state);
    }

    fn draw_popup(&self, f: &mut Frame, p: &Popup) {
        let hl = Style::new().add_modifier(Modifier::REVERSED);
        match p {
            Popup::Help => {
                let area = centred(f.area(), 78, 30);
                f.render_widget(Clear, area);
                f.render_widget(Paragraph::new(HELP).wrap(Wrap { trim: false }).block(Block::bordered().title(" help · any key closes ")), area);
            }
            Popup::Types { path, types, sel } => {
                let area = centred(f.area(), 44, types.len() as u16 + 2);
                f.render_widget(Clear, area);
                let list = List::new(types.iter().map(|t| ListItem::new(*t))).block(Block::bordered().title(format!(" add at {path} "))).highlight_style(hl);
                f.render_stateful_widget(list, area, &mut ListState::default().with_selected(Some(*sel)));
            }
            Popup::Machine { sel, .. } => {
                let area = centred(f.area(), 52, MachineProfile::ALL.len() as u16 + 2);
                f.render_widget(Clear, area);
                let items = MachineProfile::ALL.iter().map(|p| ListItem::new(format!("{:<16}{}", p.name(), p.label())));
                let list = List::new(items).block(Block::bordered().title(" machine ")).highlight_style(hl);
                f.render_stateful_widget(list, area, &mut ListState::default().with_selected(Some(*sel)));
            }
            Popup::Form { form, sel, edit, error } => {
                let kw = form.fields.iter().map(|f| f.key.len()).max().unwrap_or(0);
                let mut lines: Vec<Line> = Vec::new();
                for (i, fl) in form.fields.iter().enumerate() {
                    let key = Span::raw(format!(" {:<kw$} = ", fl.key));
                    let mut line = match (i == *sel, edit) {
                        (true, Some(input)) => {
                            let mut l = input.line();
                            l.spans.insert(0, key);
                            l
                        }
                        _ => {
                            let dim = Style::new().add_modifier(Modifier::DIM);
                            let mut spans = vec![key];
                            match fl.value.is_empty() && !fl.hint.is_empty() {
                                true => spans.push(Span::styled(format!("({})", fl.hint), dim)),
                                false => spans.push(Span::raw(fl.value.clone())),
                            }
                            let list = fl.choices.join(", ");
                            if fl.choices.len() > 1 && list.chars().count() <= 36 {
                                spans.push(Span::styled(format!("   ←/→ {list}"), dim));
                            } else if fl.choices.len() > 1 {
                                spans.push(Span::styled(format!("   Enter: choose of {}", fl.choices.len()), dim));
                            }
                            if fl.is_file() || fl.is_dir() {
                                spans.push(Span::styled("   b: browse", dim));
                            }
                            Line::from(spans)
                        }
                    };
                    if i == *sel && edit.is_none() {
                        line = line.style(hl);
                    }
                    lines.push(line);
                }
                lines.push(Line::from(""));
                let apply = Line::from("  [ apply ]");
                lines.push(if *sel == form.fields.len() { apply.style(hl) } else { apply });
                if !error.is_empty() {
                    lines.push(Line::from(""));
                    lines.push(Line::from(error.clone()).red());
                }
                let title = match (form.kind, form.index) {
                    (FormKind::Machine, _) => " machine settings ".to_string(),
                    (FormKind::Settings, _) => " settings · empty: the default, shown dim ".to_string(),
                    (FormKind::Device, Some(_)) => format!(" {} ", form.ty),
                    (FormKind::Device, None) => format!(" new {} ", form.ty),
                };
                // Long values wrap, so the box is as tall as the wrapped text, or [ apply ] falls off the bottom; taller
                // than the screen, it scrolls to keep the selected line in view.
                let w = 80.min(f.area().width);
                let inner = w.saturating_sub(2).max(1) as usize;
                let rows = |l: &Line| l.width().div_ceil(inner).max(1);
                // On [ apply ] the end is in view, with any error under it.
                let upto = if *sel == form.fields.len() { *sel + 1 } else { *sel };
                let above: usize = lines.iter().take(upto).map(rows).sum();
                let here: usize = lines.iter().skip(upto).take(if *sel == form.fields.len() { usize::MAX } else { 1 }).map(rows).sum();
                let para = Paragraph::new(lines).wrap(Wrap { trim: false }).block(Block::bordered().title(title));
                let area = centred(f.area(), w, para.line_count(w) as u16);
                let view = area.height.saturating_sub(2) as usize;
                let scroll = (above + here).saturating_sub(view);
                f.render_widget(Clear, area);
                f.render_widget(para.scroll((scroll as u16, 0)), area);
            }
            Popup::Choose { form, field, sel, .. } => {
                let fl = &form.fields[*field];
                let mut items: Vec<ListItem> = fl.choices.iter().map(|c| ListItem::new(c.clone())).collect();
                items.push(ListItem::new("type a value…").dim());
                let w = fl.choices.iter().map(|c| c.chars().count()).max().unwrap_or(0).max(20) as u16 + 6;
                let area = centred(f.area(), w, items.len() as u16 + 2);
                f.render_widget(Clear, area);
                let list = List::new(items).block(Block::bordered().title(format!(" {} ", fl.key))).highlight_style(hl);
                f.render_stateful_widget(list, area, &mut ListState::default().with_selected(Some(*sel)));
            }
            Popup::Prompt { title, input, .. } => {
                let area = centred(f.area(), 64, 3);
                f.render_widget(Clear, area);
                f.render_widget(Paragraph::new(input.line()).block(Block::bordered().title(format!(" {title} "))), area);
            }
            Popup::Confirm { text, keys, .. } => {
                let w = 76u16.min(f.area().width);
                let inner = w.saturating_sub(2).max(1) as usize;
                let lines: usize = text.lines().map(|l| l.chars().count().div_ceil(inner).max(1)).sum();
                let h = (lines as u16 + 4).min(f.area().height);
                let area = centred(f.area(), w, h);
                f.render_widget(Clear, area);
                let mut t = Text::from(text.clone());
                t.lines.push(Line::from(""));
                t.lines.push(Line::from(*keys).dim());
                f.render_widget(Paragraph::new(t).wrap(Wrap { trim: false }).block(Block::bordered()), area);
            }
            Popup::Run { dirs, sel } => {
                let area = centred(f.area(), 80, dirs.len() as u16 + 4);
                f.render_widget(Clear, area);
                let items = dirs.iter().map(|(what, d)| ListItem::new(format!("{what}: {}", d.display())));
                let list = List::new(items).block(Block::bordered().title(" run from · paths in the file are relative to it ")).highlight_style(hl);
                f.render_stateful_widget(list, area, &mut ListState::default().with_selected(Some(*sel)));
            }
        }
    }
}

const HELP: &str = "\
Files: Enter opens a .toml file or a directory, Backspace goes up, n makes a new file (after asking which machine).

Slots: the machine's slots, with what is in each: yellow is the file's own, dim the machine's default. \
Enter on an empty slot adds a device of a type that fits there; on a device it edits the entry (a default becomes \
an entry of the file). d removes an entry, or leaves a default's slot empty. Entries that found no slot are listed \
in red at the end.

In a form, Enter on a line with a few values (type, model, true/false) lists them, ←/→ steps through them, and \
b picks a file for a path, or a directory (. takes the one shown). Changing a device's type keeps its name, slot and the keys both types take.

m opens the machine settings: the machine, processor, processors per board, node boards, cache model, the \
clock IRIX reports (cpu_mhz, twice the Count rate) and the PRId and FPU id the processor reports. c opens every other key of the file this machine reads: the PROM, \
NVRAM and Indigo2 EEPROM files, memory banks, the clock offset ([rtc_offset]), the window, ports, logs, networking, \
NFS, port forwards, VNC, graphics, jitv2, debug and what this machine has beyond the shared keys (flash, L1, ...); an \
empty line leaves a key to its default, shown dim. e edits the whole file as text in $VISUAL or $EDITOR. s \
saves (the first save over a file keeps the original as .bak; comments are not kept; a new machine asks for a \
name), S saves under another name.

r runs: choose the directory to run from, since paths in the file are relative to it. The builder closes, the \
machine starts as it would from the file, and the terminal becomes the monitor.

A value is TOML when it reads as TOML, else a string: a path needs no quotes.";

/// The rows a form has: its fields, then apply.
fn form_len(form: &Form) -> usize {
    form.fields.len() + 1
}

/// A box `w` by `h` in the middle of `area`.
fn centred(area: Rect, w: u16, h: u16) -> Rect {
    let w = w.min(area.width);
    let h = h.min(area.height);
    Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h }
}

/// `path` relative to the current directory when it is under it.
fn relative(path: &Path) -> PathBuf {
    let cwd = std::env::current_dir().ok().and_then(|c| std::fs::canonicalize(c).ok());
    let full = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    match cwd.as_ref().and_then(|c| full.strip_prefix(c).ok()) {
        Some(rel) if !rel.as_os_str().is_empty() => rel.to_path_buf(),
        _ => full,
    }
}

/// Where a run can start: the current directory, the file's directory and the iris checkout above either.
fn run_dirs(config: &Path) -> Vec<(String, PathBuf)> {
    let cwd = std::env::current_dir().ok().and_then(|c| std::fs::canonicalize(c).ok());
    let file = std::fs::canonicalize(config).ok().and_then(|p| p.parent().map(Path::to_path_buf));
    let root = [cwd.clone(), file.clone()].into_iter().flatten().find_map(|d| d.ancestors().find(|a| is_iris_root(a)).map(Path::to_path_buf));
    let mut dirs: Vec<(String, PathBuf)> = Vec::new();
    for (what, d) in [("the current directory", cwd), ("the file's directory", file), ("the iris checkout", root)] {
        if let Some(d) = d.filter(|d| !dirs.iter().any(|(_, x)| x == d)) {
            dirs.push((what.to_string(), d));
        }
    }
    dirs
}

fn is_iris_root(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("Cargo.toml")).is_ok_and(|t| t.lines().any(|l| l.trim() == "name = \"iris\""))
}
