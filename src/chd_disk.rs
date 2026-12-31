//! CHD-backed disk implementations for the SCSI subsystem.
//!
//! Two flavors:
//!   * [`ChdHd`] — hard-disk CHD as a writable block device. Uncompressed CHDs
//!     are written in place; compressed CHDs get an uncompressed `.diff.chd`
//!     sidecar so the parent stays untouched (MAME's strategy).
//!   * [`ChdCd`] — single-track MODE1 CD CHD exposed as a 2048-byte/sector
//!     read-only stream via libchdman-rs's `CdCookedReader`.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use libchdman_rs::cd::CdCookedReader;
use libchdman_rs::hd::HdImage;
use libchdman_rs::metadata::tags::HARD_DISK_METADATA_TAG;
use libchdman_rs::Chd;

fn map_err<E: std::fmt::Debug>(e: E) -> io::Error {
    io::Error::new(io::ErrorKind::Other, format!("{:?}", e))
}

/// Writable hard-disk CHD backend.
pub struct ChdHd {
    // Dropped in declaration order: MAME's child holds a non-owning pointer
    // to its parent, so `chd` must go before `parent`.
    chd: Chd,
    /// The read-only parent of a diff. Never written.
    parent: Option<Chd>,
    /// The file `chd` writes through.
    file: Arc<ChdFile>,
    sector_size: u32,
    total_bytes: u64,
    /// The base CHD path (the file the user configured).
    base_path: PathBuf,
    /// The `.diff.chd` sidecar, when writes go to a diff (compressed base, or a
    /// COW-style overlay). `None` when writing the base in place (uncompressed).
    diff_path: Option<PathBuf>,
    /// Whether the diff holds changes worth folding back into the base on a
    /// clean shutdown — either we wrote this session, or we reattached a diff
    /// that already existed (carrying changes from a previous session).
    dirty: bool,
    /// Copy-on-write requested for this disk (the per-disk `overlay`/COW flag).
    /// When set we ALWAYS overlay (even an uncompressed base gets a diff, so the
    /// base is never written in-session) and we NEVER auto-fold on exit — the
    /// user commits or rolls back deliberately via `cow commit` / `cow reset`.
    cow: bool,
}

// The underlying MAME chd_file holds a raw pointer (`*mut ChdFile`), making it
// !Send by default. We only ever own these from the SCSI worker thread (the
// backend is moved in once and never shared), so transferring ownership across
// threads is safe — we just don't share refs (no Sync).
unsafe impl Send for ChdHd {}
unsafe impl Send for ChdCd {}

impl ChdHd {
    pub fn open(path: &str, cow: bool) -> io::Result<Self> {
        let p = Path::new(path);
        let diff = diff_path_for(p);
        finish_interrupted_fold(p, &diff);

        // Cases:
        //  - a diff already exists → reattach to it; it carries changes from a
        //    previous session, so mark dirty so a (non-COW) clean exit folds it.
        //  - COW on → always overlay, even an uncompressed base, so the base is
        //    never written in-session (protect + rollback).
        //  - no diff, base opens writable in place (uncompressed, COW off) → no diff.
        //  - no diff, base won't open writable (compressed) → create a fresh diff.
        let (chd, parent, file, diff_path, dirty) = if diff.exists() {
            let (chd, parent, file) = open_diff(p, &diff)?;
            (chd, Some(parent), file, Some(diff), true)
        } else if cow {
            let (chd, parent, file) = create_diff(p, &diff)?;
            (chd, Some(parent), file, Some(diff), false)
        } else {
            match open_writable(p, None) {
                Ok((chd, file)) => (chd, None, file, None, false),
                Err(_) => {
                    let (chd, parent, file) = create_diff(p, &diff)?;
                    (chd, Some(parent), file, Some(diff), false)
                }
            }
        };

        let sector_size = sector_bytes(&chd)?;
        let total_bytes = chd.logical_bytes() / u64::from(sector_size) * u64::from(sector_size);
        Ok(Self { chd, parent, file, sector_size, total_bytes, base_path: p.to_path_buf(), diff_path, dirty, cow })
    }

    /// The file this disk's writes go to, for a thread that makes them
    /// durable (see [`ChdFile::sync`]).
    pub fn file(&self) -> Arc<ChdFile> {
        self.file.clone()
    }

    /// `(base, diff)` paths if a clean exit should **auto-fold** this disk's diff
    /// back into the base — i.e. it has diff-borne changes AND COW is off (COW on
    /// means "keep separate"; commit/rollback are then manual). `None` otherwise.
    pub fn pending_sync(&self) -> Option<(PathBuf, PathBuf)> {
        if self.cow {
            return None; // keep changes separate; never auto-fold
        }
        self.overlay_paths().filter(|_| self.dirty)
    }

    /// The base CHD this disk was opened from.
    pub fn base_path(&self) -> &Path {
        &self.base_path
    }

    /// Whether this disk is in copy-on-write mode (the per-disk COW flag).
    pub fn is_cow(&self) -> bool {
        self.cow
    }

    /// `(base, diff)` when writes are landing in a `.diff.chd` overlay (regardless
    /// of the COW flag — a compressed base always overlays). Used by commit/reset.
    pub fn overlay_paths(&self) -> Option<(PathBuf, PathBuf)> {
        self.diff_path.as_ref().map(|d| (self.base_path.clone(), d.clone()))
    }

    /// Whether the overlay holds uncommitted changes.
    pub fn diff_dirty(&self) -> bool {
        self.dirty
    }

    pub fn size(&self) -> u64 {
        self.total_bytes
    }

    /// The CHD's sector size in bytes (512 for a hard-disk image).
    pub fn sector_size(&self) -> u32 {
        self.sector_size
    }

    pub fn read_blocks(&mut self, lba: u64, count: usize, block_size: u64) -> io::Result<Vec<u8>> {
        let ss = u64::from(self.sector_size);
        let mut buf = vec![0u8; count * ss as usize];
        self.read_blocks_into(lba, count, block_size, &mut buf)?;
        Ok(buf)
    }

    /// [`read_blocks`](Self::read_blocks) into a caller's buffer: no
    /// allocation and no second copy of the sectors on the way out.
    pub fn read_blocks_into(&mut self, lba: u64, count: usize, block_size: u64, out: &mut [u8]) -> io::Result<()> {
        let ss = u64::from(self.sector_size);
        if block_size != ss {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("CHD HD sector size {} != requested block size {}", ss, block_size),
            ));
        }
        if out.len() != count * ss as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("CHD HD read buffer {} != {} sectors of {}", out.len(), count, ss),
            ));
        }
        self.chd.read_bytes(lba * ss, out).map_err(map_err)
    }

    pub fn write_sectors(&mut self, lba: u64, data: &[u8]) -> io::Result<()> {
        let ss = self.sector_size as usize;
        if !data.len().is_multiple_of(ss) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("CHD HD write length {} not a multiple of sector {}", data.len(), ss),
            ));
        }
        let offset = lba * ss as u64;
        if self.parent.is_some() {
            self.claim_zeroed_hunks(offset, data)?;
        }
        self.file.writing(|| self.chd.write_bytes(offset, data))?;
        // Writing to a diff means the sidecar now diverges from the base, so a
        // clean shutdown should fold it back. (No-op for an in-place base.)
        if self.diff_path.is_some() {
            self.dirty = true;
        }
        Ok(())
    }

    /// Copy into the diff each hunk this write would leave all zero, while
    /// the diff does not hold it and the parent's copy is not zero.
    ///
    /// MAME's `write_hunk` stores nothing for an all-zero hunk the CHD does
    /// not hold yet, because such a hunk reads as zeroes anyway. In a diff it
    /// reads from the parent instead, so the zeroes would be lost. An
    /// uncompressed v5 map entry has no value that means zero, so the only
    /// way to keep them is to hold the hunk: once it is copied, the write
    /// overwrites it in place.
    fn claim_zeroed_hunks(&mut self, offset: u64, data: &[u8]) -> io::Result<()> {
        let hunk_bytes = self.chd.hunk_bytes() as usize;
        let end = offset + data.len() as u64;
        let mut buf = Vec::new();
        for hunk in offset / hunk_bytes as u64..end.div_ceil(hunk_bytes as u64) {
            let start = hunk * hunk_bytes as u64;
            let lo = (offset.max(start) - start) as usize;
            let hi = (end.min(start + hunk_bytes as u64) - start) as usize;
            let part = &data[(start + lo as u64 - offset) as usize..][..hi - lo];
            if part.iter().any(|&b| b != 0) {
                continue;
            }
            let hunk = u32::try_from(hunk).map_err(map_err)?;
            // A hunk the diff holds has stored bytes; one it leaves to the
            // parent has none.
            if self.chd.hunk_info(hunk).map_err(map_err)?.compbytes != 0 {
                continue;
            }
            buf.resize(hunk_bytes, 0);
            self.chd.read_hunk(hunk, &mut buf).map_err(map_err)?;
            let zero = |b: &[u8]| b.iter().all(|&x| x == 0);
            // Bytes the write keeps from the parent that are not zero make
            // MAME store the hunk itself.
            if zero(&buf[lo..hi]) || !zero(&buf[..lo]) || !zero(&buf[hi..]) {
                continue;
            }
            self.file.writing(|| self.chd.write_hunk(hunk, &buf))?;
        }
        Ok(())
    }
}

/// The sector size in a hard-disk CHD's geometry record.
///
/// This does not use libchdman-rs's `hd::read_geometry`: that first sizes the
/// record by having MAME read it into a null buffer of length 0, and on a CHD
/// opened with `Chd::open_custom` the crate's read callback turns that null
/// pointer into a slice, which is undefined behaviour (debug builds abort).
/// `metadata_iter` has MAME read each record into a buffer it allocates.
fn sector_bytes(chd: &Chd) -> io::Result<u32> {
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "CHD has no valid hard-disk geometry");
    for entry in chd.metadata_iter() {
        let entry = entry.map_err(map_err)?;
        if entry.tag != HARD_DISK_METADATA_TAG {
            continue;
        }
        // "CYLS:%d,HEADS:%d,SECS:%d,BPS:%d", NUL-terminated.
        let s = std::str::from_utf8(&entry.data).map_err(|_| bad())?.trim_end_matches('\0');
        return s.split(',').find_map(|f| f.strip_prefix("BPS:")).and_then(|v| v.parse().ok()).ok_or_else(bad);
    }
    Err(bad())
}

/// Open `path`, an uncompressed v5 CHD, for writing through a [`ChdFile`].
/// A compressed CHD cannot be written in place, and is refused.
fn open_writable(path: &Path, parent: Option<&Chd>) -> io::Result<(Chd, Arc<ChdFile>)> {
    let file = Arc::new(ChdFile::open(path)?);
    let io = ChdFileIo { file: file.clone(), pos: 0 };
    let chd = Chd::open_custom(io, true, parent).map_err(map_err)?;
    Ok((chd, file))
}

/// Open an existing diff and its parent.
fn open_diff(parent_path: &Path, diff_path: &Path) -> io::Result<(Chd, Chd, Arc<ChdFile>)> {
    let parent = Chd::open(parent_path.to_str().ok_or_else(non_utf8)?, false, None).map_err(map_err)?;
    let (chd, file) = open_writable(diff_path, Some(&parent))?;
    Ok((chd, parent, file))
}

/// Create an empty uncompressed diff over `parent_path` and open it. The diff
/// is built under another name and renamed into place once it is on the
/// disk, so a crash never leaves a half-made diff where the next start would
/// reattach it.
fn create_diff(parent_path: &Path, diff_path: &Path) -> io::Result<(Chd, Chd, Arc<ChdFile>)> {
    let tmp = {
        let mut s = diff_path.as_os_str().to_owned();
        s.push(".new");
        PathBuf::from(s)
    };
    let built = (|| {
        let parent = Chd::open(parent_path.to_str().ok_or_else(non_utf8)?, false, None).map_err(map_err)?;
        let mut diff = Chd::create_with_parent(
            tmp.to_str().ok_or_else(non_utf8)?,
            parent.logical_bytes(),
            parent.hunk_bytes(),
            [0; 4],
            &parent,
        )
        .map_err(map_err)?;
        // MAME's create does not copy the parent's metadata (the geometry
        // among it) into the child; chdman does it by hand, and so do we.
        diff.clone_all_metadata(&parent).map_err(map_err)?;
        Ok::<_, io::Error>(())
    })();
    let placed = built.and_then(|()| {
        fsync_path(&tmp)?;
        std::fs::rename(&tmp, diff_path)?;
        // Best effort, as in flatten_diff: Windows cannot open a directory
        // to sync it.
        let _ = fsync_dir(diff_path.parent());
        Ok(())
    });
    if let Err(e) = placed {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    open_diff(parent_path, diff_path)
}

fn non_utf8() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, "non-UTF-8 CHD path")
}

/// The file under a writable hard-disk CHD, written by MAME's CHD code
/// through a `ChdFileIo`.
///
/// MAME stores a write to a hunk the image already holds in place. A write
/// to a hunk it does not hold yet is appended at the end of the file, and
/// the hunk's 4-byte entry in the map then points at it. If the host went
/// down with that entry on the disk but not the data, the hunk would read as
/// whatever the end of the file held, not as the parent or as zeroes. So the
/// map entries are held here and written only by [`ChdFile::sync`], after a
/// sync has put the data they point at on the disk: whatever the host
/// loses, the map on the disk only points at data that is there.
pub struct ChdFile {
    file: File,
    /// Where the map is in the file: a v5 uncompressed CHD's map is one
    /// 4-byte entry per hunk, at the offset its header gives.
    map: std::ops::Range<u64>,
    /// Writes to the map that are not in the file yet.
    held: Mutex<Held>,
    /// Taken for a whole sync, so that syncs run one at a time while a write
    /// takes only `held`, and only for as long as it adds an entry.
    syncing: Mutex<()>,
    /// The host's error behind the last failed write. MAME learns only that
    /// the write failed and reports a generic error, so a full host disk
    /// would otherwise reach the log as "InvalidFile".
    write_error: Mutex<Option<io::Error>>,
}

/// The map writes a [`ChdFile`] holds, oldest first.
#[derive(Default)]
struct Held {
    /// Being written by the sync in progress. Reads still see them, until
    /// the sync has put them on the disk.
    taken: Vec<(u64, Vec<u8>)>,
    /// Made since that sync took its entries.
    new: Vec<(u64, Vec<u8>)>,
}

impl Held {
    fn is_empty(&self) -> bool {
        self.taken.is_empty() && self.new.is_empty()
    }
}

impl ChdFile {
    /// Open `path` read-write, and find its map. Only an uncompressed v5
    /// CHD can be written, so anything else is refused.
    fn open(path: &Path) -> io::Result<Self> {
        const V5_HEADER: usize = 124;
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let mut h = [0u8; V5_HEADER];
        read_exact_at(&file, &mut h, 0)?;
        let be32 = |o: usize| u32::from_be_bytes(h[o..o + 4].try_into().unwrap());
        let be64 = |o: usize| u64::from_be_bytes(h[o..o + 8].try_into().unwrap());
        if &h[0..8] != b"MComprHD" || be32(8) as usize != V5_HEADER || be32(12) != 5 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a writable (v5) CHD"));
        }
        if (16..32).step_by(4).any(|o| be32(o) != 0) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "a compressed CHD is not written in place"));
        }
        let (logical, map, hunk) = (be64(32), be64(40), u64::from(be32(56)));
        if hunk == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "CHD with no hunk size"));
        }
        let hunks = logical.div_ceil(hunk);
        Ok(Self {
            file,
            map: map..map + hunks * 4,
            held: Mutex::default(),
            syncing: Mutex::new(()),
            write_error: Mutex::default(),
        })
    }

    /// Make every write so far durable: the data, then the map entries that
    /// point at it. `all` also syncs the file's other metadata, as a full
    /// flush does.
    ///
    /// Syncs run one at a time, so one that returns has put every map entry
    /// held before it on the disk, even when another thread's sync had
    /// already taken them. A write that holds a new entry meanwhile only
    /// waits for the entries to be taken: its data went to the file before
    /// the entry did, so the next sync's first sync of the data covers it.
    pub fn sync(&self, all: bool) -> io::Result<()> {
        let _one = self.syncing.lock().unwrap();
        let entries = {
            let mut held = self.held.lock().unwrap();
            let new = std::mem::take(&mut held.new);
            held.taken = new;
            held.taken.clone()
        };
        let stored = (|| {
            self.file.sync_data()?;
            if !entries.is_empty() {
                for (offset, bytes) in &entries {
                    write_all_at(&self.file, bytes, *offset)?;
                }
                self.file.sync_data()?;
            }
            Ok(())
        })();
        let mut held = self.held.lock().unwrap();
        if stored.is_err() {
            // Keep them for the next sync, ahead of the newer ones.
            let mut taken = std::mem::take(&mut held.taken);
            taken.append(&mut held.new);
            held.new = taken;
            return stored;
        }
        held.taken.clear();
        drop(held);
        if all {
            self.file.sync_all()?;
        }
        Ok(())
    }

    /// Run one MAME call that writes the file, and return the host's error
    /// behind a failure in place of MAME's generic one. Cleared first, so a
    /// failure MAME got past earlier is not reported for this one.
    fn writing<T, E: std::fmt::Debug>(&self, call: impl FnOnce() -> Result<T, E>) -> io::Result<T> {
        *self.write_error.lock().unwrap() = None;
        call().map_err(|e| self.write_error.lock().unwrap().take().unwrap_or_else(|| map_err(e)))
    }

    /// Whether map entries wait for a sync.
    pub fn holds_map_entries(&self) -> bool {
        !self.held.lock().unwrap().is_empty()
    }

    fn overlaps_map(&self, offset: u64, len: usize) -> bool {
        offset < self.map.end && offset + len as u64 > self.map.start
    }
}

/// How MAME reads and writes a [`ChdFile`]: data goes to the file at once,
/// and writes to the map are held for [`ChdFile::sync`].
struct ChdFileIo {
    file: Arc<ChdFile>,
    pos: u64,
}

impl Read for ChdFileIo {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if !self.file.overlaps_map(self.pos, buf.len()) {
            let n = read_at(&self.file.file, buf, self.pos)?;
            self.pos += n as u64;
            return Ok(n);
        }
        // MAME reads the map once, when it opens the file; lay any held
        // entries over a later read all the same. The lock is taken before
        // the file is read: a sync drops an entry only once it is in the
        // file, so the read sees each entry in one place or the other.
        let held = self.file.held.lock().unwrap();
        let n = read_at(&self.file.file, buf, self.pos)?;
        for (offset, bytes) in held.taken.iter().chain(&held.new) {
            for (i, b) in bytes.iter().enumerate() {
                let at = offset + i as u64;
                if at >= self.pos && at < self.pos + n as u64 {
                    buf[(at - self.pos) as usize] = *b;
                }
            }
        }
        self.pos += n as u64;
        Ok(n)
    }
}

impl Write for ChdFileIo {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.file.overlaps_map(self.pos, buf.len()) {
            self.file.held.lock().unwrap().new.push((self.pos, buf.to_vec()));
        } else if let Err(e) = write_all_at(&self.file.file, buf, self.pos) {
            let kind = e.kind();
            *self.file.write_error.lock().unwrap() = Some(e);
            return Err(kind.into());
        }
        self.pos += buf.len() as u64;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Seek for ChdFileIo {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let pos = match to {
            SeekFrom::Start(p) => Some(p),
            SeekFrom::End(d) => self.file.file.metadata()?.len().checked_add_signed(d),
            SeekFrom::Current(d) => self.pos.checked_add_signed(d),
        };
        self.pos = pos.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek before the start"))?;
        Ok(self.pos)
    }
}

impl Drop for ChdFileIo {
    /// MAME closes the CHD: put the held map entries in the file, in the
    /// same order a sync would.
    fn drop(&mut self) {
        if !self.file.held.lock().unwrap().is_empty() {
            if let Err(e) = self.file.sync(false) {
                eprintln!("iris: CHD map not written at close: {e}");
            }
        }
    }
}

#[cfg(unix)]
pub(crate) fn read_at(f: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(f, buf, offset)
}

#[cfg(windows)]
pub(crate) fn read_at(f: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(f, buf, offset)
}

#[cfg(unix)]
fn write_at(f: &File, buf: &[u8], offset: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::write_at(f, buf, offset)
}

#[cfg(windows)]
fn write_at(f: &File, buf: &[u8], offset: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_write(f, buf, offset)
}

/// `Read::read_exact` at `offset`: an interrupted call is tried again.
pub(crate) fn read_exact_at(f: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        match read_at(f, buf, offset) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `Write::write_all` at `offset`: an interrupted call is tried again.
pub(crate) fn write_all_at(f: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        match write_at(f, buf, offset) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => {
                buf = &buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// A sequential `Read` over the merged (parent + diff) sectors of an [`HdImage`],
/// used to feed [`flatten_diff`]'s rebuild. Reads one sector at a time.
///
/// The image sits in a slot shared with `flatten_diff` rather than being owned
/// here: libchdman-rs's `ChdCompressor::new` hands the reader to C++ with
/// `Box::into_raw` and never frees it, so anything the reader owns stays alive
/// — base and diff open — after `create_from_reader` returns. Windows will not
/// rename over an open file ("Access is denied"), so `flatten_diff` empties the
/// slot itself to close both before the rename.
struct MergedReader {
    img: Arc<Mutex<Option<HdImage>>>,
    sector_size: usize,
    sector_count: u64,
    next_lba: u64,
    buf: Vec<u8>,
    pos: usize, // bytes consumed from `buf`
    len: usize, // valid bytes in `buf`
}

impl MergedReader {
    fn new(img: Arc<Mutex<Option<HdImage>>>, sector_size: usize, sector_count: u64) -> Self {
        Self { img, sector_size, sector_count, next_lba: 0, buf: vec![0u8; sector_size], pos: 0, len: 0 }
    }
}

impl Read for MergedReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.len {
            if self.next_lba >= self.sector_count {
                return Ok(0); // EOF — every sector streamed
            }
            let mut img = self.img.lock().unwrap();
            let img = img.as_mut().ok_or_else(|| io::Error::other("CHD image closed mid-read"))?;
            img.read_sector(self.next_lba, &mut self.buf).map_err(map_err)?;
            self.next_lba += 1;
            self.pos = 0;
            self.len = self.sector_size;
        }
        let n = (self.len - self.pos).min(out.len());
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// Fold a `.diff.chd` back into its base CHD: rebuild the base from the merged
/// (parent + diff) view, preserving the base's codecs / geometry / hunk+unit
/// sizes (so a compressed base stays compressed), via a temp file + atomic
/// rename, then delete the diff.
///
/// Safety: the base is only ever replaced by an atomic rename of a fully-written,
/// fsynced temp file, and the diff is deleted only after that rename succeeds. On
/// any error or cancellation the base and diff are left exactly as they were, so
/// the next launch simply reattaches the diff — nothing is lost. A crash after
/// the rename and before the diff is gone is recovered by the next open (see
/// `finish_interrupted_fold`).
///
/// `progress(fraction)` receives 0.0..=1.0; `cancel()` aborts cleanly. The caller
/// MUST have dropped any open [`ChdHd`] for this base first (so the files are
/// closed) before calling this.
pub fn flatten_diff(
    base: &Path,
    diff: &Path,
    progress: &mut dyn FnMut(f32),
    cancel: &dyn Fn() -> bool,
) -> io::Result<()> {
    use libchdman_rs::hd::{create_from_reader, read_geometry, HdCreateOptions};
    use libchdman_rs::{Chd, CompressionProgress};

    let base_str = base.to_str().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "non-UTF-8 CHD path"))?;

    // Read the base's structure so the rebuilt CHD matches it byte-for-byte in
    // codecs/geometry (compressed stays compressed). Scope the handle so it's
    // closed before we rename over the base.
    let (codecs, hunk_bytes, unit_bytes, logical, geom) = {
        let bchd = Chd::open(base_str, false, None).map_err(map_err)?;
        let info = bchd.info().map_err(map_err)?;
        if !info.is_hd {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a hard-disk CHD"));
        }
        (info.codecs, info.hunk_bytes, info.unit_bytes, info.logical_bytes, read_geometry(&bchd).ok())
    };

    // Merged view: parent (base) with the diff applied. Its sectors are the
    // contents we rebuild the base from.
    let merged = HdImage::reopen_diff(base, diff).map_err(map_err)?;
    let sector_size = merged.sector_size() as usize;
    let sector_count = merged.sector_count();

    // Rebuild into a temp file next to the base (same filesystem → the rename is
    // atomic). The reader is never dropped (see MergedReader), so the merged
    // image goes in a shared slot that is emptied below, closing the base+diff
    // handles before the rename.
    let merged = Arc::new(Mutex::new(Some(merged)));
    let tmp = temp_sync_path_for(base);
    let opts = HdCreateOptions {
        logical_size: logical,
        hunk_size: hunk_bytes,
        unit_size: unit_bytes,
        codecs,
        geometry: geom,
        ident: None,
    };
    let reader = MergedReader::new(Arc::clone(&merged), sector_size, sector_count);
    let total = logical.max(1);
    let mut cb = |cp: CompressionProgress| {
        progress((cp.bytes_done as f64 / total as f64).min(1.0) as f32);
    };
    let created = create_from_reader(reader, &tmp, opts, &mut cb, cancel);
    drop(merged.lock().unwrap().take());
    if let Err(e) = created {
        let _ = std::fs::remove_file(&tmp); // base + diff untouched
        return Err(map_err(e));
    }

    // Durably replace the base, then drop the diff. The diff is removed only
    // after the rename, so an interruption anywhere above leaves base+diff intact.
    //
    // A crash between the rename and the removal would leave the folded base
    // with a diff whose parent no longer matches it, and the disk would not
    // open. The marker, durable before the rename, lets the next open tell
    // that case from a crash before the rename (see
    // [`finish_interrupted_fold`]).
    let marker = fold_marker_for(diff);
    let marked = fsync_path(&tmp).and_then(|()| {
        std::fs::write(&marker, sha1_of(&tmp)?)?;
        fsync_path(&marker)?;
        fsync_dir(marker.parent())
    });
    if let Err(e) = marked {
        let _ = std::fs::remove_file(&marker);
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, base)?;
    let _ = fsync_dir(base.parent());
    let _ = std::fs::remove_file(diff);
    let _ = fsync_dir(diff.parent());
    let _ = std::fs::remove_file(&marker);
    progress(1.0);
    Ok(())
}

/// The file that says a fold of `diff` has reached the point of replacing the
/// base. It holds the SHA-1 of the rebuilt base.
fn fold_marker_for(diff: &Path) -> PathBuf {
    let mut s = diff.as_os_str().to_owned();
    s.push(".folding");
    PathBuf::from(s)
}

fn sha1_of(path: &Path) -> io::Result<[u8; 20]> {
    Ok(Chd::open(path.to_str().ok_or_else(non_utf8)?, false, None).map_err(map_err)?.sha1())
}

/// Finish a fold that a crash cut short, before `diff` is opened.
///
/// [`flatten_diff`] writes the marker before it renames the rebuilt base into
/// place, and removes it last. A marker that is still there means the process
/// died somewhere after that. If the base is the rebuilt one, the diff was
/// already folded into it and no longer applies to it (its parent is the old base):
/// remove it. If the base is the old one the rename never happened, the diff
/// is good, and only the marker is stale.
fn finish_interrupted_fold(base: &Path, diff: &Path) {
    let marker = fold_marker_for(diff);
    let Ok(rebuilt) = std::fs::read(&marker) else { return };
    // A base that cannot be read says nothing: keep both and let the open
    // report it.
    let Ok(sha) = sha1_of(base) else { return };
    if sha[..] == rebuilt[..] {
        let _ = std::fs::remove_file(diff);
        let _ = fsync_dir(diff.parent());
    }
    let _ = std::fs::remove_file(&marker);
}

/// Temp path for the rebuilt CHD, alongside the base so the rename is atomic.
fn temp_sync_path_for(base: &Path) -> PathBuf {
    let mut s = base.as_os_str().to_owned();
    s.push(".synctmp.chd");
    PathBuf::from(s)
}

fn fsync_path(p: &Path) -> io::Result<()> {
    std::fs::OpenOptions::new().read(true).write(true).open(p)?.sync_all()
}

/// Make a rename or create in `dir` durable. Windows cannot open a directory
/// with `File::open` (it fails with access denied), and NTFS journals the
/// rename's metadata itself, so there it does nothing.
#[cfg(windows)]
pub(crate) fn fsync_dir(_dir: Option<&Path>) -> io::Result<()> {
    Ok(())
}

#[cfg(not(windows))]
pub(crate) fn fsync_dir(dir: Option<&Path>) -> io::Result<()> {
    if let Some(d) = dir {
        // A bare file name has the parent "", which means the current directory.
        let d = if d.as_os_str().is_empty() { Path::new(".") } else { d };
        std::fs::File::open(d)?.sync_all()?;
    }
    Ok(())
}

/// Read-only CD CHD backend.
pub struct ChdCd {
    reader: CdCookedReader,
    total_bytes: u64,
}

impl ChdCd {
    pub fn open(path: &str) -> io::Result<Self> {
        let chd = Chd::open(path, false, None).map_err(map_err)?;
        let reader = CdCookedReader::open(chd).map_err(map_err)?;
        let total_bytes = reader.len();
        Ok(Self { reader, total_bytes })
    }

    pub fn size(&self) -> u64 {
        self.total_bytes
    }

    pub fn read_blocks(&mut self, lba: u64, count: usize, block_size: u64) -> io::Result<Vec<u8>> {
        let byte_offset = lba * block_size;
        let byte_count = (count as u64) * block_size;
        let mut buf = vec![0u8; byte_count as usize];
        self.read_at(byte_offset, &mut buf)?;
        Ok(buf)
    }

    /// Read exactly `buf.len()` bytes starting at byte `offset`. The cooked
    /// reader is a plain byte stream, so no sector alignment is required.
    pub fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.reader.seek(SeekFrom::Start(offset))?;
        self.reader.read_exact(buf)
    }
}

/// The `.diff.chd` sidecar path for a base CHD (honors `IRIS_CHD_DIFF_DIR`).
/// Public so the GUI can check for / locate a disk's overlay for commit/rollback.
pub fn diff_path_for(parent: &Path) -> PathBuf {
    // A compressed HD CHD can't be written in place, so writes go to an
    // uncompressed `.diff.chd` sidecar. By default it sits next to the parent.
    //
    // That fails under the macOS App Sandbox: the user grants access to the CHD
    // *file*, but creating a new sibling in its directory needs write access to
    // the directory, which the sandbox denies. iris-gui's App Store build sets
    // IRIS_CHD_DIFF_DIR to a writable container path; when present, put the diff
    // there, named by the parent's stem plus a hash of its full path so two
    // like-named CHDs in different folders don't collide.
    if let Some(dir) = iris_env::CHD_DIFF_DIR.get() {
        let dir = PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        parent.hash(&mut h);
        let stem = parent.file_stem().and_then(|s| s.to_str()).unwrap_or("disk");
        return dir.join(format!("{stem}.{:016x}.diff.chd", h.finish()));
    }
    let mut s = parent.as_os_str().to_owned();
    s.push(".diff.chd");
    PathBuf::from(s)
}

/// The disk a CHD holds, in bytes: the logical size in its header. Unlike the
/// file's length, it does not grow as writes to an uncompressed CHD append
/// hunks. `None` when the file is not a readable CHD.
pub fn logical_size(path: &str) -> Option<u64> {
    Chd::open(path, false, None).ok().map(|c| c.logical_bytes())
}

pub fn is_chd(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("chd"))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use libchdman_rs::hd::{create_from_reader, HdCreateOptions};
    use libchdman_rs::{Chd, CHD_CODEC_ZLIB};
    use std::io::Cursor;

    /// An uncompressed CHD written in place appends hunks, so its file grows;
    /// its logical size, which a snapshot records for it, does not.
    #[test]
    fn writes_grow_an_uncompressed_chd_but_not_its_logical_size() {
        let dir = crate::test_temp::TempPath::dir("chd-logical");
        let base = dir.join("plain.chd");
        let logical = 256 * 1024u64;
        create_from_reader(
            Cursor::new(vec![0u8; logical as usize]),
            &base,
            HdCreateOptions { logical_size: logical, hunk_size: 4096, unit_size: 512, codecs: [0; 4], geometry: None, ident: None },
            &mut |_| {},
            &|| false,
        )
        .unwrap();
        let path = base.to_str().unwrap();
        let before = std::fs::metadata(&base).unwrap().len();
        assert_eq!(logical_size(path), Some(logical));
        let mut hd = ChdHd::open(path, false).unwrap();
        assert!(!hd.is_cow() && hd.pending_sync().is_none(), "written in place, no diff");
        for lba in [8u64, 100, 400] {
            hd.write_sectors(lba, &[0x5Au8; 512]).unwrap();
        }
        hd.file().sync(true).unwrap();
        drop(hd);
        assert!(std::fs::metadata(&base).unwrap().len() > before, "the writes appended hunks");
        assert_eq!(logical_size(path), Some(logical), "the disk is the same size");
    }

    /// The GUI tells by a file's size and time whether a disk was written
    /// since a machine was suspended, and a failed resume opens the disk.
    #[test]
    fn opening_a_disk_and_closing_it_unwritten_leaves_its_files_alone() {
        let dir = crate::test_temp::TempPath::dir("chd-untouched");
        let base = dir.join("base.chd");
        let opts = HdCreateOptions {
            logical_size: 256 * 1024,
            hunk_size: 4096,
            unit_size: 512,
            codecs: [CHD_CODEC_ZLIB, 0, 0, 0],
            geometry: None,
            ident: None,
        };
        create_from_reader(Cursor::new(vec![0xABu8; 256 * 1024]), &base, opts, &mut |_| {}, &|| false).unwrap();
        let mut hd = ChdHd::open(base.to_str().unwrap(), false).unwrap();
        hd.write_sectors(2, &[0x5Au8; 512]).unwrap();
        drop(hd);
        let stamps = || {
            [base.clone(), diff_path_for(&base)].map(|p| {
                let m = std::fs::metadata(&p).unwrap();
                (m.len(), m.modified().unwrap())
            })
        };
        let before = stamps();
        std::thread::sleep(std::time::Duration::from_millis(50));
        drop(ChdHd::open(base.to_str().unwrap(), false).unwrap());
        assert_eq!(stamps(), before);
    }

    /// End-to-end: a compressed base gets a write via its diff, and flatten folds
    /// the write back into the (still-compressed) base, removing the diff.
    #[test]
    fn flatten_folds_diff_into_compressed_base() {
        let dir = crate::test_temp::TempPath::dir("chd-disk");
        let base = dir.join("base.chd");
        let logical = 256 * 1024u64; // 512 sectors of 512 bytes
        // Build a COMPRESSED base full of 0xAB.
        let src = vec![0xABu8; logical as usize];
        create_from_reader(
            Cursor::new(src),
            &base,
            HdCreateOptions {
                logical_size: logical,
                hunk_size: 4096,
                unit_size: 512,
                codecs: [CHD_CODEC_ZLIB, 0, 0, 0],
                geometry: None,
                ident: None,
            },
            &mut |_| {},
            &|| false,
        )
        .unwrap();

        // Open via ChdHd: compressed → can't write in place → diff is created.
        let mut hd = ChdHd::open(base.to_str().unwrap(), false).unwrap();
        assert!(hd.pending_sync().is_none(), "fresh diff, nothing written → not pending");
        hd.write_sectors(2, &[0x5Au8; 512]).unwrap();
        let (b, d) = hd.pending_sync().expect("a write makes it pending");
        assert_eq!(b, base);
        assert!(d.exists(), "diff sidecar exists");
        drop(hd); // close the CHD before flattening

        // Flatten: fold the diff back into the base.
        let mut last = 0.0f32;
        flatten_diff(&b, &d, &mut |f| last = f, &|| false).unwrap();
        assert_eq!(last, 1.0, "progress reaches 100%");
        assert!(!d.exists(), "diff removed after a successful flatten");

        // Base now carries the write, is still readable, and still compressed.
        {
            let chd = Chd::open(base.to_str().unwrap(), false, None).unwrap();
            assert!(chd.info().unwrap().compressed, "base is still a compressed CHD");
            chd.verify().expect("flattened base verifies");
        }
        // Reopen as a disk (compressed → fresh empty diff) and read the sectors.
        let mut hd2 = ChdHd::open(base.to_str().unwrap(), false).unwrap();
        assert_eq!(hd2.read_blocks(2, 1, 512).unwrap(), vec![0x5A; 512], "the written sector folded in");
        assert_eq!(hd2.read_blocks(0, 1, 512).unwrap(), vec![0xAB; 512], "untouched sectors preserved");
        drop(hd2);
    }

    /// COW keeps changes in the overlay (no auto-fold), the same diff DOES auto-
    /// fold when COW is off, and a rollback (discard the diff) restores the base.
    #[test]
    fn cow_keeps_changes_separate_and_rolls_back() {
        let dir = crate::test_temp::TempPath::dir("chd-disk");
        let base = dir.join("base.chd");
        let logical = 128 * 1024u64;
        create_from_reader(
            Cursor::new(vec![0xCCu8; logical as usize]),
            &base,
            HdCreateOptions {
                logical_size: logical,
                hunk_size: 4096,
                unit_size: 512,
                codecs: [CHD_CODEC_ZLIB, 0, 0, 0],
                geometry: None,
                ident: None,
            },
            &mut |_| {},
            &|| false,
        )
        .unwrap();

        // COW on: writes land in the overlay and are NOT pending an auto-fold.
        let mut hd = ChdHd::open(base.to_str().unwrap(), true).unwrap();
        assert!(hd.is_cow());
        assert!(hd.overlay_paths().is_some());
        hd.write_sectors(1, &[0x33u8; 512]).unwrap();
        assert!(hd.diff_dirty());
        assert!(hd.pending_sync().is_none(), "COW keeps changes separate — never auto-folds");
        drop(hd);

        // Reopen COW off: the same dirty diff IS now pending an exit fold, and the
        // write is visible through the overlay.
        let mut hd_off = ChdHd::open(base.to_str().unwrap(), false).unwrap();
        assert!(hd_off.pending_sync().is_some(), "COW off: the diff auto-folds on a clean exit");
        assert_eq!(hd_off.read_blocks(1, 1, 512).unwrap(), vec![0x33; 512], "write visible via the overlay");
        drop(hd_off);

        // Roll back: discard the diff. A fresh overlay over the untouched base
        // reads the original content again.
        std::fs::remove_file(diff_path_for(&base)).unwrap();
        let mut hd_rb = ChdHd::open(base.to_str().unwrap(), true).unwrap();
        assert_eq!(hd_rb.read_blocks(1, 1, 512).unwrap(), vec![0xCC; 512], "rollback restored the base content");
        drop(hd_rb);
    }

    /// A sync in progress does not hold up a write that adds a map entry:
    /// the write waits only for the entries to be taken, not for the disk.
    /// The sync is stood in for by holding its lock.
    #[test]
    fn a_write_to_a_new_hunk_does_not_wait_for_a_sync() {
        let dir = crate::test_temp::TempPath::dir("chd-disk");
        let base = dir.join("base.chd");
        create_from_reader(
            Cursor::new(vec![0xABu8; 128 * 1024]),
            &base,
            HdCreateOptions {
                logical_size: 128 * 1024,
                hunk_size: 4096,
                unit_size: 512,
                codecs: [CHD_CODEC_ZLIB, 0, 0, 0],
                geometry: None,
                ident: None,
            },
            &mut |_| {},
            &|| false,
        )
        .unwrap();
        let mut hd = ChdHd::open(base.to_str().unwrap(), false).unwrap();
        let file = hd.file();
        let syncing = file.syncing.lock().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let writer = std::thread::spawn(move || {
            let r = hd.write_sectors(9, &[0x5Au8; 512]);
            tx.send(r.is_ok()).unwrap();
            hd
        });
        let done = rx.recv_timeout(std::time::Duration::from_secs(30));
        drop(syncing);
        assert_eq!(done, Ok(true), "the write finished while the sync held its lock");
        let mut hd = writer.join().unwrap();
        assert!(!file.held.lock().unwrap().is_empty(), "its map entry is held");
        file.sync(false).unwrap();
        assert!(file.held.lock().unwrap().is_empty());
        assert_eq!(hd.read_blocks(9, 1, 512).unwrap(), vec![0x5A; 512]);
        drop(hd);
    }

    /// A crash after the rebuilt base is renamed into place and before the
    /// diff is removed leaves the folded base with its old diff beside it.
    /// The disk must open, on the folded data, and the stale diff must go.
    #[test]
    fn a_diff_left_beside_its_folded_base_is_dropped_on_open() {
        let dir = crate::test_temp::TempPath::dir("chd-stale");
        let base = dir.join("base.chd");
        let logical = 128 * 1024u64;
        create_from_reader(
            Cursor::new(vec![0x11u8; logical as usize]),
            &base,
            HdCreateOptions {
                logical_size: logical,
                hunk_size: 4096,
                unit_size: 512,
                codecs: [CHD_CODEC_ZLIB, 0, 0, 0],
                geometry: None,
                ident: None,
            },
            &mut |_| {},
            &|| false,
        )
        .unwrap();
        let mut hd = ChdHd::open(base.to_str().unwrap(), false).unwrap();
        hd.write_sectors(1, &[0x22u8; 512]).unwrap();
        let (b, d) = hd.pending_sync().unwrap();
        drop(hd);
        // The files a crash between the rename and the removal leaves.
        let saved = dir.join("saved.diff");
        std::fs::copy(&d, &saved).unwrap();
        let marker = fold_marker_for(&d);
        flatten_diff(&b, &d, &mut |_| {}, &|| false).unwrap();
        assert!(!marker.exists(), "a finished fold leaves no marker behind");
        std::fs::copy(&saved, &d).unwrap();
        std::fs::write(&marker, sha1_of(&b).unwrap()).unwrap();

        let mut hd = ChdHd::open(base.to_str().unwrap(), false).expect("opens after the crash");
        assert_eq!(hd.read_blocks(1, 1, 512).unwrap(), vec![0x22u8; 512], "the fold's data");
        assert_eq!(hd.read_blocks(0, 1, 512).unwrap(), vec![0x11u8; 512]);
        assert!(!hd.diff_dirty(), "the stale diff did not come back");
        assert!(!marker.exists());
        drop(hd);

        // A crash before the rename leaves a marker and a diff that still
        // applies to its base: the diff is kept.
        let mut hd = ChdHd::open(base.to_str().unwrap(), false).unwrap();
        hd.write_sectors(3, &[0x33u8; 512]).unwrap();
        let (_, d) = hd.pending_sync().unwrap();
        drop(hd);
        let marker = fold_marker_for(&d);
        std::fs::write(&marker, [0u8; 20]).unwrap();
        let mut hd = ChdHd::open(base.to_str().unwrap(), false).unwrap();
        assert_eq!(hd.read_blocks(3, 1, 512).unwrap(), vec![0x33u8; 512], "the diff's data is kept");
        assert!(!marker.exists());
    }

    /// A cancelled flatten leaves the base and diff intact.
    #[test]
    fn cancelled_flatten_preserves_base_and_diff() {
        let dir = crate::test_temp::TempPath::dir("chd-disk");
        let base = dir.join("base.chd");
        let logical = 128 * 1024u64;
        create_from_reader(
            Cursor::new(vec![0x11u8; logical as usize]),
            &base,
            HdCreateOptions {
                logical_size: logical,
                hunk_size: 4096,
                unit_size: 512,
                codecs: [CHD_CODEC_ZLIB, 0, 0, 0],
                geometry: None,
                ident: None,
            },
            &mut |_| {},
            &|| false,
        )
        .unwrap();
        let mut hd = ChdHd::open(base.to_str().unwrap(), false).unwrap();
        hd.write_sectors(1, &[0x22u8; 512]).unwrap();
        let (b, d) = hd.pending_sync().unwrap();
        drop(hd);

        let err = flatten_diff(&b, &d, &mut |_| {}, &|| true).unwrap_err();
        let _ = err; // cancellation surfaces as an error
        assert!(b.exists(), "base intact after cancel");
        assert!(d.exists(), "diff intact after cancel");
        assert!(!temp_sync_path_for(&b).exists(), "no temp left behind");
    }
}
