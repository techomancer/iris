//! A disk image another app gave IRIS (Share, Open with): which medium it is,
//! and the choices for what to do with it. The shell asks and carries it out.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Medium {
    HardDisk,
    Disc,
}

/// An image waiting for the user to say where it goes.
pub struct Offer {
    pub path: PathBuf,
    /// Copied into the app for this: not kept when the user declines.
    pub fresh: bool,
    pub medium: Option<Medium>,
    /// The machines offered, as the question lists them.
    pub machines: Vec<String>,
    /// New Machine is the first choice, before them.
    pub new_first: bool,
}

impl Offer {
    pub fn name(&self) -> String {
        self.path.file_name().unwrap_or_default().to_string_lossy().into_owned()
    }
}

/// What `path` holds, when its name or contents tell. A raw image of an SGI
/// disc has a volume header as a hard disk does, so many do not.
pub fn medium(path: &Path) -> Option<Medium> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "iso" | "toast" | "cdr" => Some(Medium::Disc),
        "hda" => Some(Medium::HardDisk),
        "chd" => chd(path),
        _ => iso9660(path).then_some(Medium::Disc),
    }
}

/// Nothing was ever written to this raw disk, or it is not there. IRIX lays a
/// disk out from its start, with the volume header.
pub fn blank(path: &Path) -> bool {
    let mut start = Vec::new();
    match File::open(path) {
        Ok(f) => f.take(1 << 20).read_to_end(&mut start).is_ok() && start.iter().all(|b| *b == 0),
        Err(e) => e.kind() == std::io::ErrorKind::NotFound,
    }
}

fn at<const N: usize>(f: &mut File, offset: u64) -> Option<[u8; N]> {
    let mut b = [0; N];
    f.seek(SeekFrom::Start(offset)).ok()?;
    f.read_exact(&mut b).ok()?;
    Some(b)
}

fn iso9660(path: &Path) -> bool {
    File::open(path).ok().and_then(|mut f| at::<5>(&mut f, 16 * 2048 + 1)).is_some_and(|id| &id == b"CD001")
}

/// The metadata of a version 5 CHD names its medium: a list of entries, each
/// a tag, a length and the offset of the next.
fn chd(path: &Path) -> Option<Medium> {
    let mut f = File::open(path).ok()?;
    let head = at::<16>(&mut f, 0)?;
    if &head[..8] != b"MComprHD" || head[12..] != 5u32.to_be_bytes() {
        return None;
    }
    let mut next = u64::from_be_bytes(at(&mut f, 48)?);
    // A damaged file could chain in a circle.
    for _ in 0..200 {
        if next == 0 {
            break;
        }
        let entry = at::<16>(&mut f, next)?;
        match &entry[..4] {
            b"GDDD" => return Some(Medium::HardDisk),
            b"CHCD" | b"CHTR" | b"CHT2" | b"DVD " => return Some(Medium::Disc),
            _ => next = u64::from_be_bytes(entry[8..].try_into().ok()?),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_image_says_which_medium_it_is() {
        let dir = std::env::temp_dir().join(format!("iris-android-incoming-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let put = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            medium(&p)
        };
        let chd = |tag: &[u8; 4], loops: bool| {
            let mut b = vec![0u8; 124 + 32];
            b[..8].copy_from_slice(b"MComprHD");
            b[12..16].copy_from_slice(&5u32.to_be_bytes());
            b[48..56].copy_from_slice(&124u64.to_be_bytes());
            // Something else first, then the entry that tells.
            b[124..128].copy_from_slice(b"IDNT");
            b[132..140].copy_from_slice(&(if loops { 124u64 } else { 140 }).to_be_bytes());
            b[140..144].copy_from_slice(tag);
            b
        };
        assert_eq!(put("a.chd", &chd(b"GDDD", false)), Some(Medium::HardDisk));
        assert_eq!(put("b.CHD", &chd(b"CHT2", false)), Some(Medium::Disc));
        assert_eq!(put("c.chd", &chd(b"GDDD", true)), None);
        assert_eq!(put("d.chd", b"MComprHD"), None);
        assert_eq!(put("e.iso", b""), Some(Medium::Disc));
        let mut iso = vec![0u8; 40_000];
        assert_eq!(put("f.img", &iso), None);
        iso[32_769..32_774].copy_from_slice(b"CD001");
        assert_eq!(put("f.img", &iso), Some(Medium::Disc));
        assert!(blank(&dir.join("none")) && !blank(&dir.join("f.img")));
        std::fs::write(dir.join("new.raw"), vec![0u8; 4096]).unwrap();
        assert!(blank(&dir.join("new.raw")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
