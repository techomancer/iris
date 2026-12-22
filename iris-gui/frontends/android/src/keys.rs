//! Keys for the guest.
//!
//! A hardware keyboard's events carry the Linux input code of the key
//! (`KeyEvent.getScanCode`), which names a physical position: it is sent as
//! it is, never layout-translated, and the guest applies its own `keybd=`
//! layout (clanker/gui/keyboard-layout-send-physical-keys-not-logical.md).
//! Events made by software have no such code; Android's own key code is the
//! next best thing.
//!
//! The on-screen keyboard gives characters instead. [`for_char`] finds the
//! US key, and whether Shift is wanted, that types each one.

use iris_gui_core::controller::display::GuestKey as K;

const LETTERS: [K; 26] = [
    K::KeyA, K::KeyB, K::KeyC, K::KeyD, K::KeyE, K::KeyF, K::KeyG, K::KeyH, K::KeyI, K::KeyJ, K::KeyK, K::KeyL, K::KeyM,
    K::KeyN, K::KeyO, K::KeyP, K::KeyQ, K::KeyR, K::KeyS, K::KeyT, K::KeyU, K::KeyV, K::KeyW, K::KeyX, K::KeyY, K::KeyZ,
];
const DIGITS: [K; 10] =
    [K::Digit0, K::Digit1, K::Digit2, K::Digit3, K::Digit4, K::Digit5, K::Digit6, K::Digit7, K::Digit8, K::Digit9];
const KEYPAD: [K; 10] = [
    K::Numpad0, K::Numpad1, K::Numpad2, K::Numpad3, K::Numpad4, K::Numpad5, K::Numpad6, K::Numpad7, K::Numpad8, K::Numpad9,
];
const FKEYS: [K; 12] = [K::F1, K::F2, K::F3, K::F4, K::F5, K::F6, K::F7, K::F8, K::F9, K::F10, K::F11, K::F12];

/// The function key `n`, 1 to 12.
pub fn function_key(n: usize) -> Option<K> {
    FKEYS.get(n.checked_sub(1)?).copied()
}

/// The guest key for a key event: by its Linux input code, or by Android's
/// key code when it has none.
pub fn guest_key(scan: i32, code: i32) -> Option<K> {
    if scan > 0 {
        by_scan(scan).or_else(|| by_code(code))
    } else {
        by_code(code)
    }
}

/// `linux/input-event-codes.h`.
fn by_scan(scan: i32) -> Option<K> {
    const TOP: [K; 10] =
        [K::KeyQ, K::KeyW, K::KeyE, K::KeyR, K::KeyT, K::KeyY, K::KeyU, K::KeyI, K::KeyO, K::KeyP];
    const HOME: [K; 9] = [K::KeyA, K::KeyS, K::KeyD, K::KeyF, K::KeyG, K::KeyH, K::KeyJ, K::KeyK, K::KeyL];
    const BOTTOM: [K; 7] = [K::KeyZ, K::KeyX, K::KeyC, K::KeyV, K::KeyB, K::KeyN, K::KeyM];
    let i = scan as usize;
    Some(match scan {
        1 => K::Escape,
        2..=10 => DIGITS[i - 1],
        11 => K::Digit0,
        12 => K::Minus,
        13 => K::Equal,
        14 => K::Backspace,
        15 => K::Tab,
        16..=25 => TOP[i - 16],
        26 => K::BracketLeft,
        27 => K::BracketRight,
        28 => K::Enter,
        29 => K::ControlLeft,
        30..=38 => HOME[i - 30],
        39 => K::Semicolon,
        40 => K::Quote,
        41 => K::Backquote,
        42 => K::ShiftLeft,
        43 => K::Backslash,
        44..=50 => BOTTOM[i - 44],
        51 => K::Comma,
        52 => K::Period,
        53 => K::Slash,
        54 => K::ShiftRight,
        55 => K::NumpadMultiply,
        56 => K::AltLeft,
        57 => K::Space,
        58 => K::CapsLock,
        59..=68 => FKEYS[i - 59],
        69 => K::NumLock,
        70 => K::ScrollLock,
        71..=73 => KEYPAD[i - 71 + 7],
        74 => K::NumpadSubtract,
        75..=77 => KEYPAD[i - 75 + 4],
        78 => K::NumpadAdd,
        79..=81 => KEYPAD[i - 79 + 1],
        82 => K::Numpad0,
        83 => K::NumpadDecimal,
        // The ISO key left of Z.
        86 => K::IntlBackslash,
        87 => K::F11,
        88 => K::F12,
        96 => K::NumpadEnter,
        97 => K::ControlRight,
        98 => K::NumpadDivide,
        99 => K::PrintScreen,
        100 => K::AltRight,
        102 => K::Home,
        103 => K::ArrowUp,
        104 => K::PageUp,
        105 => K::ArrowLeft,
        106 => K::ArrowRight,
        107 => K::End,
        108 => K::ArrowDown,
        109 => K::PageDown,
        110 => K::Insert,
        111 => K::Delete,
        117 => K::NumpadEqual,
        119 => K::Pause,
        125 => K::SuperLeft,
        126 => K::SuperRight,
        127 => K::ContextMenu,
        _ => return None,
    })
}

/// `android.view.KeyEvent.KEYCODE_*`.
fn by_code(code: i32) -> Option<K> {
    let i = code as usize;
    Some(match code {
        7..=16 => DIGITS[i - 7],
        19 => K::ArrowUp,
        20 => K::ArrowDown,
        21 => K::ArrowLeft,
        22 => K::ArrowRight,
        29..=54 => LETTERS[i - 29],
        55 => K::Comma,
        56 => K::Period,
        57 => K::AltLeft,
        58 => K::AltRight,
        59 => K::ShiftLeft,
        60 => K::ShiftRight,
        61 => K::Tab,
        62 => K::Space,
        66 => K::Enter,
        67 => K::Backspace,
        68 => K::Backquote,
        69 => K::Minus,
        70 => K::Equal,
        71 => K::BracketLeft,
        72 => K::BracketRight,
        73 => K::Backslash,
        74 => K::Semicolon,
        75 => K::Quote,
        76 => K::Slash,
        92 => K::PageUp,
        93 => K::PageDown,
        111 => K::Escape,
        112 => K::Delete,
        113 => K::ControlLeft,
        114 => K::ControlRight,
        115 => K::CapsLock,
        116 => K::ScrollLock,
        117 => K::SuperLeft,
        118 => K::SuperRight,
        120 => K::PrintScreen,
        121 => K::Pause,
        122 => K::Home,
        123 => K::End,
        124 => K::Insert,
        131..=142 => FKEYS[i - 131],
        143 => K::NumLock,
        144..=153 => KEYPAD[i - 144],
        154 => K::NumpadDivide,
        155 => K::NumpadMultiply,
        156 => K::NumpadSubtract,
        157 => K::NumpadAdd,
        158 => K::NumpadDecimal,
        160 => K::NumpadEnter,
        161 => K::NumpadEqual,
        _ => return None,
    })
}

/// The US key that types `c`, and whether it needs Shift.
pub fn for_char(c: char) -> Option<(K, bool)> {
    if c.is_ascii_alphabetic() {
        return Some((LETTERS[(c.to_ascii_lowercase() as u8 - b'a') as usize], c.is_ascii_uppercase()));
    }
    if let Some(d) = c.to_digit(10) {
        return Some((DIGITS[d as usize], false));
    }
    if let Some(i) = ")!@#$%^&*(".find(c) {
        return Some((DIGITS[i], true));
    }
    Some(match c {
        ' ' => (K::Space, false),
        '\n' | '\r' => (K::Enter, false),
        '\t' => (K::Tab, false),
        '-' => (K::Minus, false),
        '_' => (K::Minus, true),
        '=' => (K::Equal, false),
        '+' => (K::Equal, true),
        '[' => (K::BracketLeft, false),
        '{' => (K::BracketLeft, true),
        ']' => (K::BracketRight, false),
        '}' => (K::BracketRight, true),
        '\\' => (K::Backslash, false),
        '|' => (K::Backslash, true),
        ';' => (K::Semicolon, false),
        ':' => (K::Semicolon, true),
        // An on-screen keyboard may type the curly ones.
        '\'' | '\u{2018}' | '\u{2019}' => (K::Quote, false),
        '"' | '\u{201c}' | '\u{201d}' => (K::Quote, true),
        '`' => (K::Backquote, false),
        '~' => (K::Backquote, true),
        ',' => (K::Comma, false),
        '<' => (K::Comma, true),
        '.' => (K::Period, false),
        '>' => (K::Period, true),
        '/' => (K::Slash, false),
        '?' => (K::Slash, true),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn characters_find_their_us_keys() {
        assert_eq!(for_char('a'), Some((K::KeyA, false)));
        assert_eq!(for_char('Z'), Some((K::KeyZ, true)));
        assert_eq!(for_char('0'), Some((K::Digit0, false)));
        assert_eq!(for_char('!'), Some((K::Digit1, true)));
        assert_eq!(for_char(')'), Some((K::Digit0, true)));
        assert_eq!(for_char('é'), None);
    }

    #[test]
    fn a_scan_code_wins_over_a_translated_key_code() {
        // A French keyboard's top left letter: KEYCODE_A, at KEY_Q's place.
        assert_eq!(guest_key(16, 29), Some(K::KeyQ));
        assert_eq!(guest_key(0, 29), Some(K::KeyA));
        assert_eq!(guest_key(2, 0), Some(K::Digit1));
        assert_eq!(guest_key(11, 0), Some(K::Digit0));
        assert_eq!(guest_key(68, 0), Some(K::F10));
        assert_eq!(guest_key(71, 0), Some(K::Numpad7));
        assert_eq!(guest_key(0, 142), Some(K::F12));
        // Volume up is the tablet's own.
        assert_eq!(guest_key(115, 24), None);
    }
}
