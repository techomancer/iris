//! A pipe's flash memory: an Atmel AT29C040A, 512 KB in sectors of 256 bytes.
//! A sector is erased as it is written, and a write is done at once here.

use std::collections::BTreeMap;
use std::ops::Range;

use crate::snapshot::{field, field_bytes, field_u32, StateTable};

/// Manufacturer and device, as the driver checks them.
const ID: [u8; 2] = [0x1f, 0xa4];
pub const SIZE: u32 = 0x8_0000;
const SECTOR: usize = 256;

/// The sections a board has from the factory, which IRIX writes again only if
/// they are not in order: where the header is, where the section begins, its
/// size and its magic number. IRIX comes without the first `rpc` image of the
/// input, so it must be there. What the sections hold is not used here.
const FACTORY: [(u32, u32, u32, &[u8; 4]); 6] = [
    (0x7fe0, 0x0, 0x8000, b"LiNc"),
    (0x8000, 0x8000, 0xa100, b"RpC1"),
    (0x1_2100, 0x1_2100, 0xa100, b"RpC1"),
    (0x3_2100, 0x3_2100, 0x600, b"VpCk"),
    (0x3_2700, 0x3_2700, 0x600, b"VpK2"),
    (0x3_2d00, 0x3_2d00, 0x200, b"ApCk"),
];
const SECTION_VERSION: u32 = 1;
/// A header's word that makes the section's words add up to nothing.
const CHECKSUM: u32 = 0x14;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Mode {
    #[default]
    Read,
    Id,
    /// The bytes of a sector are coming.
    Program,
    /// One more unlocked command says what to erase.
    Erase,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Flash {
    /// The sectors that are not blank.
    sectors: BTreeMap<u32, Vec<u8>>,
    mode: Mode,
    /// How many of the two unlocking writes have come.
    unlocked: u8,
    /// Bytes still to come for the sector being written.
    left: usize,
}

impl Flash {
    /// As the board came: its sections in order and empty.
    pub fn factory() -> Self {
        let mut f = Self::default();
        for (header, start, size, magic) in FACTORY {
            f.poke(header, u32::from_be_bytes(*magic));
            f.poke(header + 4, SECTION_VERSION);
            f.poke(header + CHECKSUM, 0);
            let sum = f.sum(start, size);
            f.poke(header + CHECKSUM, sum.wrapping_neg());
        }
        f
    }

    /// What a file of `SIZE` bytes holds.
    pub fn from_image(image: &[u8]) -> Self {
        let sectors = image.chunks_exact(SECTOR).enumerate().filter(|(_, s)| s.iter().any(|&b| b != 0xff));
        Self { sectors: sectors.map(|(n, s)| (n as u32, s.to_vec())).collect(), ..Self::default() }
    }

    /// The bytes of `part`, a sector or less at a time, in order, without
    /// building the whole image.
    pub fn each_piece(&self, part: std::ops::Range<usize>, mut f: impl FnMut(usize, &[u8])) {
        const BLANK: [u8; SECTOR] = [0xff; SECTOR];
        let mut at = part.start;
        while at < part.end.min(SIZE as usize) {
            let n = at / SECTOR;
            let end = ((n + 1) * SECTOR).min(part.end);
            let sector = self.sectors.get(&(n as u32)).map_or(&BLANK[..], |s| &s[..]);
            f(at, &sector[at % SECTOR..][..end - at]);
            at = end;
        }
    }

    pub fn image(&self) -> Vec<u8> {
        let mut image = vec![0xff; SIZE as usize];
        for (&n, s) in &self.sectors {
            image[n as usize * SECTOR..][..SECTOR].copy_from_slice(s);
        }
        image
    }

    fn poke(&mut self, at: u32, word: u32) {
        let sector = self.sectors.entry(at / SECTOR as u32).or_insert_with(|| vec![0xff; SECTOR]);
        sector[at as usize % SECTOR..][..4].copy_from_slice(&word.to_be_bytes());
    }

    fn sum(&self, start: u32, size: u32) -> u32 {
        (start..start + size).step_by(4).fold(0, |sum, at| sum.wrapping_add(u32::from_be_bytes([0, 1, 2, 3].map(|i| self.read(at + i)))))
    }

    pub fn read(&self, at: u32) -> u8 {
        let at = at % SIZE;
        if self.mode == Mode::Id {
            return ID[at as usize & 1];
        }
        self.sectors.get(&(at / SECTOR as u32)).map_or(0xff, |s| s[at as usize % SECTOR])
    }

    /// A write to the part. Gives the bytes that are now other ones, once a
    /// whole sector has come or gone.
    pub fn write(&mut self, at: u32, v: u8) -> Option<Range<usize>> {
        let at = at % SIZE;
        let sector_at = at as usize / SECTOR * SECTOR;
        if self.mode == Mode::Program {
            let sector = self.sectors.entry(at / SECTOR as u32).or_default();
            if self.left == SECTOR {
                *sector = vec![0xff; SECTOR];
            }
            sector.resize(SECTOR, 0xff);
            sector[at as usize % SECTOR] = v;
            self.left -= 1;
            if self.left == 0 {
                self.mode = Mode::Read;
                return Some(sector_at..sector_at + SECTOR);
            }
            return None;
        }
        match (self.unlocked, at, v) {
            (0, 0x5555, 0xaa) => self.unlocked = 1,
            (1, 0x2aaa, 0x55) => self.unlocked = 2,
            (2, ..) => {
                // The driver erases any number of sectors after one unlocking.
                if self.mode == Mode::Erase && v == 0x30 {
                    self.sectors.remove(&(at / SECTOR as u32));
                    return Some(sector_at..sector_at + SECTOR);
                }
                self.unlocked = 0;
                let erased = (at, v) == (0x5555, 0x10) && self.mode == Mode::Erase;
                self.mode = match (at, v) {
                    (0x5555, 0x90) => Mode::Id,
                    (0x5555, 0x80) => Mode::Erase,
                    (0x5555, 0xa0) => {
                        self.left = SECTOR;
                        Mode::Program
                    }
                    (0x5555, 0x10) if self.mode == Mode::Erase => {
                        self.sectors.clear();
                        Mode::Read
                    }
                    // The first unlocking write of a command after an erase.
                    (0x5555, 0xaa) => {
                        self.unlocked = 1;
                        Mode::Read
                    }
                    _ => Mode::Read,
                };
                return erased.then_some(0..SIZE as usize);
            }
            _ => self.unlocked = 0,
        }
        None
    }

    /// What it holds; a command half given is forgotten.
    pub fn save_state(&self) -> toml::Value {
        toml::Value::Array(self.sectors.iter().map(|(&n, s)| StateTable::new().u32("sector", n).u8s("bytes", s).build()).collect())
    }

    pub fn load_state(v: &toml::Value) -> Result<Self, String> {
        let mut f = Self::default();
        for s in v.as_array().ok_or("flash: not a list")? {
            let (n, bytes) = (field_u32(s, "sector")?, field_bytes(s, "bytes")?);
            if n >= SIZE / SECTOR as u32 || bytes.len() != SECTOR {
                return Err(format!("flash: no sector {n} of {} bytes", bytes.len()));
            }
            f.sectors.insert(n, bytes);
        }
        Ok(f)
    }

    /// `v`'s flash; the factory's in a snapshot from before it was kept.
    pub fn field(v: &toml::Value) -> Result<Self, String> {
        field(v, "flash").map_or_else(|_| Ok(Self::factory()), Self::load_state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn command(f: &mut Flash, v: u8) {
        for (at, v) in [(0x5555, 0xaa), (0x2aaa, 0x55), (0x5555, v)] {
            f.write(at, v);
        }
    }

    #[test]
    fn the_factory_s_sections_add_up() {
        let f = Flash::factory();
        for (header, start, size, magic) in FACTORY {
            assert_eq!(f.sum(start, size), 0, "{header:#x}");
            assert_eq!([0, 1, 2, 3].map(|i| f.read(header + i)), *magic);
        }
    }

    #[test]
    fn the_driver_s_sequences_work() {
        let mut f = Flash::default();
        command(&mut f, 0x90);
        assert_eq!([f.read(0), f.read(1)], ID);
        command(&mut f, 0xf0);
        assert_eq!(f.read(0), 0xff);
        for sector in [0x7f, 0x80] {
            command(&mut f, 0xa0);
            (0..256).for_each(|i| _ = f.write(sector * 256 + i, i as u8 ^ sector as u8));
        }
        assert_eq!((f.read(0x7f05), f.read(0x80ff), f.read(0x8100)), (0x7a, 0x7f, 0xff));
        assert_eq!(Flash::load_state(&f.save_state()).unwrap(), f);
        assert_eq!(Flash::from_image(&f.image()), f);
        // Erase: reset, unlock, 0x80, unlock, then 0x30 to each sector.
        command(&mut f, 0xf0);
        command(&mut f, 0x80);
        f.write(0x5555, 0xaa);
        f.write(0x2aaa, 0x55);
        f.write(0x7f00, 0x30);
        f.write(0x8000, 0x30);
        assert_eq!((f.read(0x7f05), f.read(0x80ff)), (0xff, 0xff));
        command(&mut f, 0xa0);
        (0..256).for_each(|i| _ = f.write(0x100 + i, 1));
        assert_eq!((f.read(0x100), f.read(0x1ff), f.read(0x200)), (1, 1, 0xff));
    }
}
