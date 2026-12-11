//! Keys for the guest.
//!
//! A hardware keyboard reports USB HID usages (`UIKey.keyCode`), which name
//! physical positions: they are sent as they are, never layout-translated,
//! and the guest applies its own `keybd=` layout
//! (clanker/gui/keyboard-layout-send-physical-keys-not-logical.md).
//!
//! The on-screen keyboard gives characters instead. [`for_char`] finds the US
//! key, and whether Shift is wanted, that types each one.

use iris_gui_core::controller::display::GuestKey as K;

/// The guest key at USB HID usage `usage` (keyboard page 0x07).
pub fn guest_key(usage: isize) -> Option<K> {
    const LETTERS: [K; 26] = [
        K::KeyA, K::KeyB, K::KeyC, K::KeyD, K::KeyE, K::KeyF, K::KeyG, K::KeyH, K::KeyI, K::KeyJ, K::KeyK, K::KeyL, K::KeyM,
        K::KeyN, K::KeyO, K::KeyP, K::KeyQ, K::KeyR, K::KeyS, K::KeyT, K::KeyU, K::KeyV, K::KeyW, K::KeyX, K::KeyY, K::KeyZ,
    ];
    const DIGITS: [K; 10] =
        [K::Digit1, K::Digit2, K::Digit3, K::Digit4, K::Digit5, K::Digit6, K::Digit7, K::Digit8, K::Digit9, K::Digit0];
    const FKEYS: [K; 12] = [K::F1, K::F2, K::F3, K::F4, K::F5, K::F6, K::F7, K::F8, K::F9, K::F10, K::F11, K::F12];
    const KEYPAD: [K; 10] = [
        K::Numpad1, K::Numpad2, K::Numpad3, K::Numpad4, K::Numpad5, K::Numpad6, K::Numpad7, K::Numpad8, K::Numpad9, K::Numpad0,
    ];
    Some(match usage {
        0x04..=0x1D => LETTERS[(usage - 0x04) as usize],
        0x1E..=0x27 => DIGITS[(usage - 0x1E) as usize],
        0x28 => K::Enter,
        0x29 => K::Escape,
        0x2A => K::Backspace,
        0x2B => K::Tab,
        0x2C => K::Space,
        0x2D => K::Minus,
        0x2E => K::Equal,
        0x2F => K::BracketLeft,
        0x30 => K::BracketRight,
        0x31 => K::Backslash,
        // The ISO key beside Enter types what Backslash does on ANSI.
        0x32 => K::Backslash,
        0x33 => K::Semicolon,
        0x34 => K::Quote,
        0x35 => K::Backquote,
        0x36 => K::Comma,
        0x37 => K::Period,
        0x38 => K::Slash,
        0x39 => K::CapsLock,
        0x3A..=0x45 => FKEYS[(usage - 0x3A) as usize],
        0x46 => K::PrintScreen,
        0x47 => K::ScrollLock,
        0x48 => K::Pause,
        0x49 => K::Insert,
        0x4A => K::Home,
        0x4B => K::PageUp,
        0x4C => K::Delete,
        0x4D => K::End,
        0x4E => K::PageDown,
        0x4F => K::ArrowRight,
        0x50 => K::ArrowLeft,
        0x51 => K::ArrowDown,
        0x52 => K::ArrowUp,
        0x53 => K::NumLock,
        0x54 => K::NumpadDivide,
        0x55 => K::NumpadMultiply,
        0x56 => K::NumpadSubtract,
        0x57 => K::NumpadAdd,
        0x58 => K::NumpadEnter,
        0x59..=0x62 => KEYPAD[(usage - 0x59) as usize],
        0x63 => K::NumpadDecimal,
        // The ISO key left of Z.
        0x64 => K::IntlBackslash,
        0x65 => K::ContextMenu,
        0x67 => K::NumpadEqual,
        0xE0 => K::ControlLeft,
        0xE1 => K::ShiftLeft,
        0xE2 => K::AltLeft,
        0xE3 => K::SuperLeft,
        0xE4 => K::ControlRight,
        0xE5 => K::ShiftRight,
        0xE6 => K::AltRight,
        0xE7 => K::SuperRight,
        _ => return None,
    })
}

/// The US key that types `c`, and whether it needs Shift.
pub fn for_char(c: char) -> Option<(K, bool)> {
    if c.is_ascii_alphabetic() {
        let k = guest_key(0x04 + (c.to_ascii_lowercase() as isize - 'a' as isize))?;
        return Some((k, c.is_ascii_uppercase()));
    }
    if let Some(d) = c.to_digit(10) {
        // HID orders the digits 1..9, then 0.
        return Some((guest_key(0x1E + (d as isize + 9) % 10)?, false));
    }
    const SHIFTED_DIGITS: &str = "!@#$%^&*()";
    if let Some(i) = SHIFTED_DIGITS.find(c) {
        return Some((guest_key(0x1E + i as isize)?, true));
    }
    let (k, shift) = match c {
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
        '\'' => (K::Quote, false),
        '"' => (K::Quote, true),
        '`' => (K::Backquote, false),
        '~' => (K::Backquote, true),
        ',' => (K::Comma, false),
        '<' => (K::Comma, true),
        '.' => (K::Period, false),
        '>' => (K::Period, true),
        '/' => (K::Slash, false),
        '?' => (K::Slash, true),
        _ => return None,
    };
    Some((k, shift))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn characters_find_their_us_keys() {
        assert_eq!(for_char('a'), Some((K::KeyA, false)));
        assert_eq!(for_char('Z'), Some((K::KeyZ, true)));
        assert_eq!(for_char('1'), Some((K::Digit1, false)));
        assert_eq!(for_char('0'), Some((K::Digit0, false)));
        assert_eq!(for_char('!'), Some((K::Digit1, true)));
        assert_eq!(for_char(')'), Some((K::Digit0, true)));
        assert_eq!(for_char('?'), Some((K::Slash, true)));
        assert_eq!(for_char('é'), None);
    }

    #[test]
    fn hid_usages_name_physical_keys() {
        assert_eq!(guest_key(0x04), Some(K::KeyA));
        assert_eq!(guest_key(0x27), Some(K::Digit0));
        assert_eq!(guest_key(0x45), Some(K::F12));
        assert_eq!(guest_key(0x62), Some(K::Numpad0));
        assert_eq!(guest_key(0xE7), Some(K::SuperRight));
        assert_eq!(guest_key(0x66), None);
    }
}
