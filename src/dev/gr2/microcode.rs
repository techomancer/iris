//! Which microcode the kernel started: fingerprints of the HQ2 microcode and
//! of the GE7 program.
//!
//! The microcode and the GL library ship together in an IRIX release, and
//! they agree on token numbers and on where the GE keeps GL state, which
//! differ between releases (IRIX 4.0.5 numbers its GL tokens differently
//! from 5.3 and 6.5, see `hq2::remap_405`). A fingerprint names the release
//! a guest runs before any of its tokens arrive, and the log line says which
//! microcode a run saw. Each download is hashed as its words are written,
//! which costs a few multiplies a word; the values are latched when the
//! microcode is started (the unstall write).

use std::fmt;

const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

/// A running FNV-1a hash of a download, updated as each word is written
/// (as four big-endian bytes). Plain data, valid zeroed: 0 is "nothing
/// loaded". Downloads are written in order from their first word, so a
/// write there starts the hash again and a reload of the same microcode
/// gives the same value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Running(u64);

impl Running {
    /// Start a word of the download at `index`.
    pub fn start(&mut self, index: usize) {
        if index == 0 || self.0 == 0 {
            self.0 = FNV_OFFSET;
        }
    }

    /// One more word of the current download item.
    pub fn add(&mut self, w: u32) {
        let mut h = self.0;
        for b in w.to_be_bytes() {
            h = (h ^ b as u64).wrapping_mul(FNV_PRIME);
        }
        self.0 = h;
    }

    /// Word `index` of the download is `w`.
    pub fn word(&mut self, index: usize, w: u32) {
        self.start(index);
        self.add(w);
    }

    pub fn get(&self) -> u64 {
        self.0
    }
}

/// The HQ2 microcode RAM and the GE7 program; 0 is "never started".
/// Plain data, valid zeroed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Fingerprints {
    pub hq: u64,
    pub ge: u64,
}

/// Microcode that has been seen, by HQ2 fingerprint. The PROM's textport
/// microcode is not a release: the IP22/IP24 PROM reads 209f012803bcbff6 /
/// GE7 e44db23970c54f5f (cf16c2ac832084ce / af73c06f31d7291f on the 2-GE7
/// Indigo2 XZ).
const KNOWN: &[(u64, &str)] = &[
    // GE7 33dcb595b1e8c21a.
    (0x4a52_c35c_7162_9420, "IRIX 4.0.5H"),
    // GE7 75192aab05e1d1ed; the same on an Indy XZ and an Indigo2 Elan.
    (0xc284_461a_3f71_e5de, "IRIX 5.3"),
    // GE7 9235ea923b03b29b.
    (0xd95f_6f15_5762_06de, "IRIX 6.5 (kernel 10070055, 2003)"),
];

impl Fingerprints {
    /// The release this HQ2 microcode came with, if it is a known one.
    pub fn release(&self) -> Option<&'static str> {
        KNOWN.iter().find(|(h, _)| *h == self.hq).map(|(_, r)| *r)
    }
}

impl fmt::Display for Fingerprints {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HQ2 {:016x} GE7 {:016x} ({})", self.hq, self.ge,
            self.release().unwrap_or("not a release on record"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reload_from_the_first_word_gives_the_same_fingerprint() {
        let load = |r: &mut Running, ws: &[u32]| ws.iter().enumerate().for_each(|(i, &w)| r.word(i, w));
        let (mut a, mut b) = (Running::default(), Running::default());
        load(&mut a, &[1, 2, 3]);
        load(&mut b, &[9, 9]);
        load(&mut b, &[1, 2, 3]);
        assert_eq!(a.get(), b.get());
        load(&mut b, &[1, 2, 4]);
        assert_ne!(a.get(), b.get());
        assert_eq!(Running::default().get(), 0);
    }
}
