//! Vertex arrays: what the client library sends for glDrawArrays, turned back
//! into the commands a vertex at a time would have been.
//!
//! Established from an IRIX 6.5.30 guest's stream (InfiniteReality3), 48
//! combinations of arrays:
//!
//! ```text
//! 0x180 table          which arrays, their sizes and types
//! begin
//! 0x181 0
//! 0x183 + e            loop entry e: the first vertices, fewer than a pass
//!   ... their data
//! 0x182 n x x          n more vertices, a whole number of passes
//!   ... their data
//! 0x1a3 0
//! end
//! ```
//!
//! The table word holds a type and a size in four bits each: the vertex's in
//! bits 0 to 7, the normal's type in 8 to 11, the colour's in 12 to 19, the
//! texture coordinate's in 20 to 26, bit 27 for the edge flags and the colour
//! index's type in 28 to 31. A type is the low four bits of OpenGL's type
//! name plus one (1 byte, 2 unsigned byte, 3 short, 4 unsigned short, 5 int,
//! 6 unsigned int, 7 float, 11 double); zero is an array that is off.
//!
//! A vertex's data is its arrays' elements one after another: normal, colour,
//! texture coordinate, vertex. Each element starts on a word and is its
//! components most significant byte first, padded to a word (four unsigned
//! bytes of colour are one word, three shorts two). The library applies the
//! first index and the strides itself.
//!
//! The pipe runs a table of 32 commands, one for each element, as many whole
//! vertices as fit: with k arrays a pass is `32 / k` vertices. Loop entry e
//! skips e commands of a pass, so it carries `32 / k - e / k` vertices; the
//! loop token's count is in vertices.
//!
//! Inferred: where the colour index and the edge flag sit among a vertex's
//! elements when other arrays are on too (each was seen only with the vertex
//! array, and came before it), and that bit 27 is the edge flags' alone.
//!
//! Every element becomes the float form of its command, so the GL path sees
//! what glArrayElement would have sent. Integer colours and normals are
//! scaled as OpenGL says; integer coordinates are taken as they are.

use crate::defs::*;

/// Whether `selector` is a vertex-array token or one of the packed vertex tokens taken here: the
/// back end executes those itself, so they are not geometry to the class table.
pub const fn is_token(selector: u32) -> bool {
    matches!(
        selector,
        SET_VERTEX_ARRAY_COMMAND_TABLE..=VERTEX_ARRAY_TEAR_DOWN
            | PACKED_VERTEX_POSITION_3_FLOATS
            | PACKED_VERTEX_POSITION_3_FLOATS_TEXTURE_COORDINATE_2_FLOATS
            | PACKED_VERTEX_SET_UP
            | PACKED_VERTEX_CLEAN_UP
    )
}

/// What an array holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Normal,
    Colour,
    Index,
    TexCoord,
    EdgeFlag,
    Vertex,
}

/// One array of a table: its components a vertex and their type code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Element {
    pub kind: Kind,
    pub size: u32,
    pub ty: u32,
}

const BYTE: u32 = 1;
const UNSIGNED_BYTE: u32 = 2;
const SHORT: u32 = 3;
const UNSIGNED_SHORT: u32 = 4;
const INT: u32 = 5;
const UNSIGNED_INT: u32 = 6;
const FLOAT: u32 = 7;
const DOUBLE: u32 = 11;

/// The commands of one pass of the pipe's table.
const PASS: u32 = 32;

fn type_bytes(ty: u32) -> Option<u32> {
    Some(match ty {
        BYTE | UNSIGNED_BYTE => 1,
        SHORT | UNSIGNED_SHORT => 2,
        INT | UNSIGNED_INT | FLOAT => 4,
        DOUBLE => 8,
        _ => return None,
    })
}

/// The arrays a table word turns on, in the order a vertex's data has them. None for a word with
/// no vertex array, or with a size or a type no array of that kind takes.
pub fn elements(table: u32) -> Option<([Element; 6], usize)> {
    let field = |at: u32| table >> at & 0xf;
    let mut list = [Element { kind: Kind::Vertex, size: 0, ty: 0 }; 6];
    let mut n = 0;
    let mut push = |kind, size, ty, sizes: std::ops::RangeInclusive<u32>| {
        if !sizes.contains(&size) || type_bytes(ty).is_none() {
            return false;
        }
        list[n] = Element { kind, size, ty };
        n += 1;
        true
    };
    if field(8) != 0 && !push(Kind::Normal, 3, field(8), 3..=3) {
        return None;
    }
    if field(12) != 0 && !push(Kind::Colour, field(16), field(12), 3..=4) {
        return None;
    }
    if field(28) != 0 && !push(Kind::Index, 1, field(28), 1..=1) {
        return None;
    }
    if field(20) != 0 && !push(Kind::TexCoord, field(24) & 7, field(20), 1..=4) {
        return None;
    }
    if table & 1 << 27 != 0 && !push(Kind::EdgeFlag, 1, UNSIGNED_BYTE, 1..=1) {
        return None;
    }
    if !push(Kind::Vertex, field(4), field(0), 2..=4) {
        return None;
    }
    Some((list, n))
}

impl Element {
    /// The words of one element.
    pub fn words(&self) -> u32 {
        (self.size * type_bytes(self.ty).unwrap_or(4)).div_ceil(4)
    }

    /// Component `i` as the float its command's float form takes.
    fn component(&self, words: &[u32], i: u32) -> f32 {
        let bytes = type_bytes(self.ty).unwrap_or(4);
        let at = (i * bytes) as usize;
        let byte = |k: usize| words.get(k / 4).map_or(0, |w| w.to_be_bytes()[k % 4]);
        let mut raw = 0u64;
        for k in 0..bytes as usize {
            raw = raw << 8 | byte(at + k) as u64;
        }
        let bits = bytes * 8;
        let signed = (raw << (64 - bits)) as i64 >> (64 - bits);
        let scaled = matches!(self.kind, Kind::Normal | Kind::Colour);
        let top = (u64::MAX >> (64 - bits)) as f64;
        match self.ty {
            FLOAT => f32::from_bits(raw as u32),
            DOUBLE => f64::from_bits(raw) as f32,
            UNSIGNED_BYTE | UNSIGNED_SHORT | UNSIGNED_INT if scaled => (raw as f64 / top) as f32,
            UNSIGNED_BYTE | UNSIGNED_SHORT | UNSIGNED_INT => raw as f32,
            _ if scaled => ((2.0 * signed as f64 + 1.0) / top) as f32,
            _ => signed as f32,
        }
    }

    /// The element as a command: the selector of its float form, and the argument words.
    pub fn command(&self, words: &[u32]) -> (u32, [u32; 4], usize) {
        let mut a = [0u32; 4];
        let n = self.size as usize;
        for (i, slot) in a.iter_mut().enumerate().take(n) {
            *slot = self.component(words, i as u32).to_bits();
        }
        let selector = match (self.kind, self.size) {
            (Kind::Normal, _) => SET_CURRENT_NORMAL_3_COMPONENTS_SINGLE_FLOAT,
            (Kind::Colour, 3) => SET_CURRENT_COLOUR_3_COMPONENTS_SINGLE_FLOAT,
            (Kind::Colour, _) => SET_CURRENT_COLOUR_4_COMPONENTS_SINGLE_FLOAT,
            (Kind::Index, _) => SET_CURRENT_COLOUR_INDEX_SINGLE_FLOAT,
            (Kind::TexCoord, 1) => SET_CURRENT_TEXTURE_COORDINATE_1_COMPONENTS_SINGLE_FLOAT,
            (Kind::TexCoord, 2) => SET_CURRENT_TEXTURE_COORDINATE_2_COMPONENTS_SINGLE_FLOAT,
            (Kind::TexCoord, 3) => SET_CURRENT_TEXTURE_COORDINATE_3_COMPONENTS_SINGLE_FLOAT,
            (Kind::TexCoord, _) => SET_CURRENT_TEXTURE_COORDINATE_4_COMPONENTS_SINGLE_FLOAT,
            (Kind::EdgeFlag, _) => {
                // A flag is a byte, in the word's top.
                a[0] = (words.first().is_some_and(|w| w >> 24 != 0)) as u32;
                SET_CURRENT_EDGE_FLAG
            }
            (Kind::Vertex, 2) => SUBMIT_VERTEX_2_COMPONENTS_SINGLE_FLOAT,
            (Kind::Vertex, 3) => SUBMIT_VERTEX_3_COMPONENTS_SINGLE_FLOAT,
            (Kind::Vertex, _) => SUBMIT_VERTEX_4_COMPONENTS_SINGLE_FLOAT,
        };
        (selector, a, n)
    }
}

/// The words of one vertex under `table`.
pub fn vertex_words(table: u32) -> Option<u32> {
    let (list, n) = elements(table)?;
    Some(list[..n].iter().map(Element::words).sum())
}

/// The data words behind loop entry `entry` (the token less the first entry's): the vertices the
/// entry leaves of a pass. None for an entry that does not start on a vertex.
pub fn entry_words(table: u32, entry: u32) -> Option<u32> {
    let (_, n) = elements(table)?;
    let k = n as u32;
    if entry % k != 0 || entry / k > PASS / k {
        return None;
    }
    (PASS / k - entry / k).checked_mul(vertex_words(table)?)
}

/// The data words behind a loop token for `vertices` vertices.
pub fn loop_words(table: u32, vertices: u32) -> Option<u32> {
    vertices.checked_mul(vertex_words(table)?)
}

/// A run's words as commands, a vertex at a time: `each` gets the selector and the arguments.
pub fn commands(table: u32, words: &[u32], mut each: impl FnMut(u32, &[u32])) {
    let Some((list, n)) = elements(table) else { return };
    let mut at = 0;
    while at < words.len() {
        for el in &list[..n] {
            let len = el.words() as usize;
            let Some(w) = words.get(at..at + len) else { return };
            let (selector, a, argc) = el.command(w);
            each(selector, &a[..argc]);
            at += len;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(v: f32) -> u32 {
        v.to_bits()
    }

    fn run(table: u32, words: &[u32]) -> Vec<(u32, Vec<u32>)> {
        let mut out = Vec::new();
        commands(table, words, |s, a| out.push((s, a.to_vec())));
        out
    }

    /// The table words a guest sent, and the entries that went with them.
    #[test]
    fn a_table_word_names_its_arrays_and_a_pass() {
        let kinds = |t| elements(t).map(|(l, n)| l[..n].iter().map(|e| (e.kind, e.size, e.ty)).collect::<Vec<_>>());
        assert_eq!(kinds(0x27), Some(vec![(Kind::Vertex, 2, FLOAT)]));
        assert_eq!(kinds(0x2747737), Some(vec![(Kind::Normal, 3, FLOAT), (Kind::Colour, 4, FLOAT), (Kind::TexCoord, 2, FLOAT), (Kind::Vertex, 3, FLOAT)]));
        assert_eq!(kinds(0x8000027), Some(vec![(Kind::EdgeFlag, 1, UNSIGNED_BYTE), (Kind::Vertex, 2, FLOAT)]));
        assert_eq!(kinds(0x70000027), Some(vec![(Kind::Index, 1, FLOAT), (Kind::Vertex, 2, FLOAT)]));
        assert_eq!(kinds(0x20), None, "no vertex type");
        assert_eq!(kinds(0x17), None, "a vertex of one component");
        assert_eq!(kinds(0x8027), None, "a type no array has");
        // Four vertices: one array enters at 28, two at 24, four at 16; three arrays fill 30 of
        // the 32 commands, so four vertices enter at 18 and one at 27.
        assert_eq!(entry_words(0x27, 28), Some(8));
        assert_eq!(entry_words(0x37027, 24), Some(20));
        assert_eq!(entry_words(0x2747737, 16), Some(48));
        assert_eq!(entry_words(0x37727, 18), Some(32));
        assert_eq!(entry_words(0x37727, 27), Some(8));
        assert_eq!(entry_words(0x37727, 28), None, "not on a vertex");
        assert_eq!(loop_words(0x37727, 40), Some(320));
        assert_eq!(loop_words(0x27, u32::MAX), None);
        // Words to a vertex: doubles take two each, three shorts two, four bytes one.
        assert_eq!([0x3b, 0x33, 0x25, 0x42027, 0x4b027, 0x337].map(|t| vertex_words(t).unwrap()), [6, 2, 2, 3, 10, 5]);
    }

    /// Elements as the guest sent them, back as float commands.
    #[test]
    fn elements_become_the_float_forms_of_their_commands() {
        // Colour 3 floats and vertex 2 floats, two vertices.
        assert_eq!(
            run(0x37027, &[f(0.125), f(0.25), f(0.375), f(10.0), f(20.0), f(0.5), f(0.75), f(1.0), f(30.0), f(40.0)]),
            vec![
                (SET_CURRENT_COLOUR_3_COMPONENTS_SINGLE_FLOAT, vec![f(0.125), f(0.25), f(0.375)]),
                (SUBMIT_VERTEX_2_COMPONENTS_SINGLE_FLOAT, vec![f(10.0), f(20.0)]),
                (SET_CURRENT_COLOUR_3_COMPONENTS_SINGLE_FLOAT, vec![f(0.5), f(0.75), f(1.0)]),
                (SUBMIT_VERTEX_2_COMPONENTS_SINGLE_FLOAT, vec![f(30.0), f(40.0)]),
            ]
        );
        // Four unsigned bytes of colour in one word; shorts two to a word; ints one each.
        assert_eq!(run(0x42027, &[0xff00_80ff, f(1.0), f(2.0)])[0], (SET_CURRENT_COLOUR_4_COMPONENTS_SINGLE_FLOAT, vec![f(1.0), f(0.0), f(128.0 / 255.0), f(1.0)]));
        assert_eq!(run(0x33, &[0x000a_0014, 0x001e_0000]), vec![(SUBMIT_VERTEX_3_COMPONENTS_SINGLE_FLOAT, vec![f(10.0), f(20.0), f(30.0)])]);
        assert_eq!(run(0x25, &[10, (-20i32) as u32]), vec![(SUBMIT_VERTEX_2_COMPONENTS_SINGLE_FLOAT, vec![f(10.0), f(-20.0)])]);
        // A double is two words, the high one first.
        let d = 10.5f64.to_bits();
        assert_eq!(run(0x2b, &[(d >> 32) as u32, d as u32, 0, 0]), vec![(SUBMIT_VERTEX_2_COMPONENTS_SINGLE_FLOAT, vec![f(10.5), f(0.0)])]);
        // A short normal is scaled to -1 to 1; a short texture coordinate is not.
        let n = run(0x337, &[0x7fff_8000, 0x0000_0000, f(1.0), f(2.0), f(3.0)]);
        assert_eq!(n[0].0, SET_CURRENT_NORMAL_3_COMPONENTS_SINGLE_FLOAT);
        assert_eq!([f32::from_bits(n[0].1[0]), f32::from_bits(n[0].1[1])], [1.0, -1.0]);
        assert_eq!(run(0x2300027, &[0x03e8_07d0, f(1.0), f(2.0)])[0], (SET_CURRENT_TEXTURE_COORDINATE_2_COMPONENTS_SINGLE_FLOAT, vec![f(1000.0), f(2000.0)]));
        // An edge flag is a byte at the top of its word.
        assert_eq!(run(0x8000027, &[0x0100_0000, f(1.0), f(2.0)])[0], (SET_CURRENT_EDGE_FLAG, vec![1]));
        // A run that ends inside a vertex stops there.
        assert_eq!(run(0x37027, &[f(0.1), f(0.2)]).len(), 0);
    }
}
