//! Pictures that are not the shared line art: PNG files (a machine's last
//! screen, a saved state's thumbnail) and the application's own icon.

use std::path::Path;

use windows::Win32::UI::WindowsAndMessaging::{CreateIconFromResourceEx, HICON, LR_DEFAULTCOLOR};

/// A PNG as BGRA pixels with no alpha, the form a Direct2D bitmap takes.
pub fn load_png(path: &Path) -> Option<(u32, u32, Vec<u8>)> {
    let file = std::fs::File::open(path).ok()?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    let (w, h) = (info.width, info.height);
    let n = (w * h) as usize;
    let mut bgra = Vec::with_capacity(n * 4);
    match info.color_type {
        png::ColorType::Rgba => {
            for p in buf[..n * 4].chunks_exact(4) {
                bgra.extend_from_slice(&[p[2], p[1], p[0], 255]);
            }
        }
        png::ColorType::Rgb => {
            for p in buf[..n * 3].chunks_exact(3) {
                bgra.extend_from_slice(&[p[2], p[1], p[0], 255]);
            }
        }
        png::ColorType::Grayscale => {
            for p in &buf[..n] {
                bgra.extend_from_slice(&[*p, *p, *p, 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for p in buf[..n * 2].chunks_exact(2) {
                bgra.extend_from_slice(&[p[0], p[0], p[0], 255]);
            }
        }
        png::ColorType::Indexed => return None,
    }
    Some((w, h, bgra))
}

/// The application icon at `size` pixels, from the shared `.ico`: the
/// smallest image at least that large.
pub fn app_icon(size: u32) -> Option<HICON> {
    const ICO: &[u8] = include_bytes!("../../../assets/icons/icon.ico");
    let count = u16::from_le_bytes([*ICO.get(4)?, *ICO.get(5)?]) as usize;
    let mut best: Option<(u32, usize, usize)> = None;
    for i in 0..count {
        let e = ICO.get(6 + i * 16..22 + i * 16)?;
        let w = if e[0] == 0 { 256 } else { e[0] as u32 };
        let len = u32::from_le_bytes([e[8], e[9], e[10], e[11]]) as usize;
        let off = u32::from_le_bytes([e[12], e[13], e[14], e[15]]) as usize;
        let better = match best {
            None => true,
            Some((bw, _, _)) => (w >= size && (bw < size || w < bw)) || (w < size && bw < size && w > bw),
        };
        if better {
            best = Some((w, off, len));
        }
    }
    let (_, off, len) = best?;
    let bytes = ICO.get(off..off + len)?;
    unsafe { CreateIconFromResourceEx(bytes, true, 0x0003_0000, size as i32, size as i32, LR_DEFAULTCOLOR).ok() }
}
