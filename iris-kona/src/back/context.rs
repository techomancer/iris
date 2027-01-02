//! The per-context state: the X path's and GL's, one copy per rendering context.
//!
//! The front end sends a `Context` job when a context becomes current, is
//! switched out or loses its window, and names the table entry current with
//! every job. Each entry keeps its own X state (graphics context, position,
//! clip, scissor, stipple cache and pixel transfer set-up), so one client's
//! loads do not reach another's draws. Commands that arrive with no context
//! current, as the kernel's and the PROM's do, use a state of their own.
//!
//! A switch-out keeps the entry's state, as the front end's table holds it
//! already; nothing is copied. A context that starts afresh begins from the
//! power-on state; one the pipe has seen keeps what it had. Saving the state
//! into the context image the front end owns, and restoring it from there, is
//! not done: a guest cannot read the back end's state through the image
//! (established), so nothing observes the difference.

use super::gl::state::Gl;
use super::gl::texture::TexContext;
use super::x::state::XState;
use crate::defs::CONTEXT_SLOTS;
use crate::job::ContextEvent;


/// What one rendering context holds.
#[derive(Default)]
pub struct Context {
    pub x: XState,
    pub gl: Box<Gl>,
    pub tex: TexContext,
}

impl Context {
    /// The power-on state of the context in slot `slot` (`CONTEXT_SLOTS` for the no-context state).
    pub fn new(slot: usize) -> Self {
        Context { tex: TexContext::new(slot), ..Default::default() }
    }

    /// Whether the context is part way through something a snapshot does not carry.
    pub fn busy(&self) -> bool {
        self.x.busy() || self.gl.busy()
    }

    /// The context's state, as the stream module reads and writes it.
    pub fn visit<S: crate::stream::Stream>(&mut self, s: &mut S) {
        // Every field is named, so a new one fails to compile until it is saved here or left out on purpose.
        let Self { x: _, gl: _, tex: _ } = self;
        self.x.visit(s);
        self.gl.visit(s);
        self.tex.visit(s);
    }
}

pub struct Contexts {
    none: Context,
    slots: Vec<Option<Box<Context>>>,
    /// The entry the last job named, or None for no context current.
    current: Option<usize>,
    /// The texture region the kernel placed last, as its offset in granules, and the context that
    /// holds that region's levels now (see `place_textures`).
    tex_region: Option<(u32, usize)>,
}

impl Default for Contexts {
    fn default() -> Self {
        Contexts { none: Context::new(CONTEXT_SLOTS), slots: Vec::new(), current: None, tex_region: None }
    }
}

impl Contexts {
    /// The state a job runs under: entry `slot`, or the no-context state.
    /// An entry past the table the front end keeps uses the no-context state.
    pub fn select(&mut self, slot: Option<usize>) -> &mut Context {
        self.current = slot.filter(|&s| s < CONTEXT_SLOTS);
        match self.current {
            None => &mut self.none,
            Some(s) => {
                if self.slots.len() <= s {
                    self.slots.resize_with(s + 1, || None);
                }
                self.slots[s].get_or_insert_with(|| Box::new(Context::new(s)))
            }
        }
    }

    /// The state the last job ran under.
    pub fn current(&self) -> &Context {
        self.current.and_then(|s| self.slots.get(s)).and_then(|s| s.as_deref()).unwrap_or(&self.none)
    }

    /// A context event: a fresh activation starts from power-on; a window
    /// released ends the transfer open on it.
    pub fn event(&mut self, e: ContextEvent) {
        match e {
            ContextEvent::Activated { slot, fresh: true } if slot < CONTEXT_SLOTS => {
                // The planes the slot's texture state held stay its own: after an exchange inside a share
                // group they are not the slot's by number, and another context holds those.
                let c = self.select(Some(slot));
                let planes = c.tex.planes();
                *c = Context { tex: TexContext::with_planes(planes), ..Context::new(slot) };
                if self.tex_region.is_some_and(|(_, holder)| holder == slot) {
                    self.tex_region = None;
                }
            }
            ContextEvent::WindowReleased { slot } if slot < CONTEXT_SLOTS => self.select(Some(slot)).x.pixel_release(),
            _ => {}
        }
    }

    /// The kernel placed a texture region (pipe memory class 3) while context `slot` was current:
    /// `offset` in granules, `size` zero for a region freed.
    ///
    /// Texture addresses count from the region placed last, whichever context sends them
    /// (established from a guest: the kernel places a context's region again each time the context
    /// is made current, and a context made with a share list, which sees the first one's textures,
    /// gets none placed and binds the other's addresses). The model keeps levels with a context, so
    /// the levels of the region follow the context that uses it: a placement at the offset another
    /// context holds the levels of takes them over. Approximated: a region is known by its offset,
    /// so two regions that had the same offset at different times are taken for one, and the levels
    /// of a share group end with the context that held them last.
    pub fn place_textures(&mut self, slot: Option<usize>, offset: u32, size: u32) {
        let Some(slot) = slot.filter(|&s| s < CONTEXT_SLOTS) else { return };
        if size == 0 {
            if self.tex_region.is_some_and(|(at, _)| at == offset) {
                self.tex_region = None;
            }
            // Only the context whose region it was loses it.
            let c = self.select(Some(slot));
            if c.tex.region == Some(offset) {
                c.tex.region = None;
            }
            return;
        }
        if let Some((at, holder)) = self.tex_region {
            if at == offset && holder != slot {
                self.swap_textures(slot, holder);
            }
        }
        self.select(Some(slot)).tex.region = Some(offset);
        self.tex_region = Some((offset, slot));
    }

    /// Before context `slot` loads, binds or reads a texture: if the region placed last is one it
    /// uses and another context holds its levels, take them. A context uses the region if the
    /// kernel placed that offset for it, or placed none for it at all.
    pub fn texture_memory(&mut self, slot: Option<usize>) {
        let (Some(slot), Some((at, holder))) = (slot.filter(|&s| s < CONTEXT_SLOTS), self.tex_region) else { return };
        if holder == slot {
            return;
        }
        if self.select(Some(slot)).tex.region.is_none_or(|own| own == at) {
            self.swap_textures(slot, holder);
            self.tex_region = Some((at, slot));
        }
    }

    /// Exchange the texture memory of two entries, if both are there.
    fn swap_textures(&mut self, a: usize, b: usize) {
        if a == b || a.max(b) >= self.slots.len() {
            return;
        }
        let (lo, hi) = (a.min(b), a.max(b));
        let (left, right) = self.slots.split_at_mut(hi);
        if let (Some(x), Some(y)) = (left[lo].as_deref_mut(), right[0].as_deref_mut()) {
            x.tex.swap_memory(&mut y.tex);
        }
    }

    /// A swap of display id `id` showing buffer `bank`: every context whose window has that id.
    pub fn swapped(&mut self, id: u32, bank: u8) {
        for c in self.slots.iter_mut().flatten() {
            c.gl.swapped(id, bank);
        }
        self.none.gl.swapped(id, bank);
    }

    /// Entries that were loaded with something; one that only a job selected
    /// or a window release touched does not count.
    pub fn held(&self) -> usize {
        self.slots.iter().flatten().filter(|c| c.x.loads != 0).count()
    }

    /// Whether any context is part way through something a snapshot does not carry.
    pub fn busy(&self) -> bool {
        self.none.busy() || self.slots.iter().flatten().any(|c| c.busy())
    }

    /// Every context, as the stream module reads and writes them: the no-context state,
    /// then each table entry that holds one. The entry the last job named is not saved
    /// (the next job names it again).
    pub fn visit<S: crate::stream::Stream>(&mut self, s: &mut S) {
        // Every field is named, so a new one fails to compile until it is saved here or left out on purpose.
        let Self { none: _, slots: _, current: _, tex_region: _ } = self;
        let mut region = self.tex_region.map(|(at, holder)| (at, holder as u32));
        s.opt(&mut region, |s, (at, holder)| {
            s.u32(at);
            s.u32(holder);
        });
        if s.loading() {
            self.tex_region = region.map(|(at, holder)| (at, holder as usize));
        }
        self.none.visit(s);
        let n = s.len(self.slots.len());
        if s.loading() {
            self.slots.clear();
            self.slots.resize_with(n.min(CONTEXT_SLOTS), || None);
        }
        for (at, slot) in self.slots.iter_mut().enumerate() {
            let mut some = slot.is_some();
            s.bool(&mut some);
            if s.loading() {
                *slot = some.then(|| Box::new(Context::new(at)));
            }
            if let Some(c) = slot {
                c.visit(s);
            }
        }
        if s.loading() {
            self.current = None;
        }
    }

    /// Power-on state for every entry.
    pub fn reset(&mut self) {
        *self = Contexts::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::defs::*;

    const GC: [u32; 13] = [0x5a000, 0x1ffe, 0xa5000, 0x1ffe, 0xf00fff, 0, 0x180c, 0x40001, 1, 6, 5, 1, 1];

    /// Each entry keeps the context it was loaded with; the no-context state
    /// is another.
    #[test]
    fn each_context_keeps_its_own_loads() {
        let mut c = Contexts::default();
        c.select(Some(0)).x.command(WINDOW_SYSTEM_GRAPHICS_CONTEXT_LOAD, &GC);
        c.select(Some(1)).x.command(WINDOW_SYSTEM_DRAWABLE_ORIGIN_AND_SIZE_LOAD, &[5, 6, 7, 8]);
        assert!(c.select(Some(0)).x.gc().is_ok());
        assert_eq!(c.select(Some(0)).x.origin(), (0, 0));
        assert_eq!(c.select(Some(1)).x.origin(), (5, 6));
        assert!(c.select(Some(1)).x.gc().is_err());
        assert!(c.select(None).x.gc().is_err());
        assert_eq!(c.held(), 2);
        c.select(Some(5));
        c.event(ContextEvent::WindowReleased { slot: 6 });
        assert_eq!(c.held(), 2, "an entry only selected, or released, holds nothing");
    }

    /// A switch-out keeps the state, a restore finds it, a fresh activation
    /// starts over.
    #[test]
    fn a_fresh_activation_starts_over_and_a_switch_keeps_the_state() {
        let mut c = Contexts::default();
        c.select(Some(2)).x.command(WINDOW_SYSTEM_GRAPHICS_CONTEXT_LOAD, &GC);
        c.event(ContextEvent::Deactivated { slot: 2 });
        c.event(ContextEvent::Activated { slot: 2, fresh: false });
        assert!(c.select(Some(2)).x.gc().is_ok());
        c.event(ContextEvent::Activated { slot: 2, fresh: true });
        assert!(c.select(Some(2)).x.gc().is_err());
    }

    /// An entry past the front end's table cannot grow the vector.
    #[test]
    fn a_slot_past_the_table_uses_the_no_context_state() {
        let mut c = Contexts::default();
        c.select(Some(1 << 20)).x.command(WINDOW_SYSTEM_GRAPHICS_CONTEXT_LOAD, &GC);
        assert_eq!(c.held(), 0);
        assert!(c.select(None).x.gc().is_ok());
    }
}
