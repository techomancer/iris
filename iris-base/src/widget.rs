//! The Octane's Crosstalk widget windows as the processor addresses them.

/// HEART's widget number on the Octane's Crossbow, where widgets send
/// their interrupt packets.
pub const WIDGET_HEART: u8 = 0x8;

/// Widget `w`'s small window: 16 MiB at `0x1000_0000 + (w << 24)`.
pub const fn widget_small_base(w: u8) -> u64 {
    0x1000_0000 | (w as u64) << 24
}
pub const WIDGET_SMALL_SIZE: u64 = 0x0100_0000;
/// Widget `w`'s large window (widgets 8 to 15): 64 GiB at `w << 36`.
pub const fn widget_large_base(w: u8) -> u64 {
    (w as u64) << 36
}
pub const WIDGET_LARGE_SIZE: u64 = 1 << 36;
/// Widget `w`'s 2 GiB window, the first 2 GiB of its XIO space, at
/// `0x8_0000_0000 + w × 2 GiB` (`docs/octane-ip30-address-map.md`).
pub const fn widget_long_base(w: u8) -> u64 {
    0x8_0000_0000 + (w as u64) * WIDGET_LONG_SIZE
}
pub const WIDGET_LONG_SIZE: u64 = 0x8000_0000;
