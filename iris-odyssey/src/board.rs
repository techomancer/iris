//! The Odyssey (VPro) board's constants and state. The interrupt packet path
//! is the `packets` field of the host interface (`HostInterface`, interface.rs).
//!
//! Ported from include/hw/misc/sgi-odyssey.h in jamesbraid/qemu-sgi-origami.

use super::consts::{
    clip, cmd as hw_cmd, config, flctl, gl_cmd, intr, nic, pattern, write,
    ODSY_CONTROL_WIDGET_MASK, ODSY_DEPTH_FUNC_RESET, ODSY_DRAW_MASK_RESET, ODSY_F32_ONE,
    ODSY_F32_POINT_EIGHT, ODSY_F32_POINT_TWO, ODSY_XT_REQ_TIMEOUT_RESET,
};
use super::fifo::CommandFifo;
use super::geometry::LightScratch;
use super::assembly::{vtx, Assembly, CLIP_PLANES};
use super::interface::HostInterface;
use super::clip::ClipRect;
use super::pixel_dma::GuestMemory;
use super::raster_unit::RasterQueue;
use super::reader::DisplayShared;
use super::display_fifo::DisplayFifo;
#[cfg(test)]
use super::reader::ScanoutReader;
/// Distinct unimplemented offsets reported before the device falls silent
/// about them. Diagnostic bookkeeping, not guest state.
pub(super) const ODSY_UNIMP_REPORTS: u32 = 64;

/// The vertices an integer GL primitive holds while it streams: a QUADS
/// rectangle's four, or a strip's first and previous vertex.
pub(super) const ODSY_GL_HELD_VERTICES: u32 = 4;

/// The operands a register-select word's gather keeps: the arity field's
/// largest count, a 16-word burst.
pub(super) const ODSY_CMD_OPERANDS_MAX: u32 = 16;

/// The window-clip register's four rectangles, two words each.
pub(super) const ODSY_CLIP_RECTS: u32 = 4;

/// The polygon-mode word 0x415 out of reset: fill for both faces, the GL
/// default the library sends at make-current (the board's own reset value
/// is not established).
pub(super) const ODSY_POLYGON_MODE_RESET: u32 = 2 << 2 | 2;

/// The line-width and point-size words 0x84a out of reset: 1.0 times 128,
/// the GL default (the board's own reset value is not established).
pub(super) const ODSY_LINE_POINT_RESET: u32 = 128;

/// Geometry engine program state: constant-memory entries an 11-bit index
/// reaches.
pub(super) const ODSY_GL_CONSTANTS: u32 = 2048;
/// The texture level table's entries (0x0e80 .. 0x0ebf).
pub(super) const ODSY_TEX_LEVELS: u32 = 64;
pub(super) const ODSY_GL_ENTRIES: u32 = 4;
pub(super) const ODSY_GL_LIGHTS: u32 = 8;
pub(super) const ODSY_GL_LIGHT_COLOURS: u32 = 25;
pub(super) const ODSY_GL_PROGRAM_REPORTS: u32 = 16;
/// Program memory: 2048 instructions of six halfwords, of which the window
/// at 0x738 is the last 0xc7 (prog::WINDOW_BASE).
pub(super) const ODSY_GL_PROGRAM_ENTRIES: u32 = 2048;
pub(super) const ODSY_GL_WINDOW_ENTRIES: u32 = 0xc7;

/// The default boot mode (1280x1024).
pub(super) const ODSY_WIDTH: u32 = 1280;
pub(super) const ODSY_HEIGHT: u32 = 1024;
/// The largest display the board presents, and the size of the planes
/// sized to it: the polygon marks and the GPU raster's batch grid. A larger
/// display channel is cut to it. It covers every video format IRIX ships
/// (the largest is 1920x1200), 2048x2048, and 2560 wide for the 2560x1440
/// and 2560x1600 timings a guest can build with `vfc` (2560x1440 at 50 Hz is
/// about 200 MHz, inside the board's 202.6 MHz pixel clock). It is well
/// within the scan-out's own limit (`SCANOUT_MAX_DIM`) and a real V10's
/// 3840 viewport.
pub(super) const ODSY_MAX_WIDTH: u32 = 2560;
pub(super) const ODSY_MAX_HEIGHT: u32 = 2048;
/// The polygon marks' row length in snapshots taken before the board went
/// past 2048 wide; such marks are laid out again on restore.
const ODSY_OLD_MARK_WIDTH: usize = 2048;

#[derive(Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub(super) struct OpenVertex {
    pub word: u32,
    pub operands: [u32; 4],
    pub attribute: [[u32; 5]; 19],
    pub slot: u32,
}

/// Diagnostic bookkeeping, not guest state: what has been reported once.
pub(super) struct Reports {
    pub memory_control_reported: bool,
    pub setup_7f0_reported: bool,
    pub stats_reported: bool,
    pub draw_mask_stereo_reported: bool,
    pub draw_mask_high_reported: bool,
    pub drawable_word_reported: bool,
    pub obj_full_reported: bool,
    pub obj_forget_reported: bool,
    pub board_oob_reported: bool,
    pub tex_rect_reported: bool,
    /// pipe::texture::unimplemented bits reported.
    pub tex_unimplemented: u32,
    pub gl_aux_reported: bool,
    pub aux_mask_reported: bool,
    /// A rectangle copy with exactly one base at the id-plane base was
    /// refused and noted once.
    pub copy_mixed_base_reported: bool,
    pub aux_image_reported: bool,
    pub gl_rect_depth_logged: bool,
    pub gl_rect_stencil_logged: bool,
    pub gl_rect_pattern_logged: bool,
    pub gl_program_logged: [u32; (ODSY_GL_PROGRAM_REPORTS * 3) as usize],
    pub gl_program_logged_count: u32,
    pub gl_program_mem_reported: bool,
    pub gl_texgen_logged: bool,
    pub gl_clip_logged: bool,
    pub gl_block_logged: bool,
    pub ctx_open_prim_logged: bool,
    pub ctx_shadow_fail_reported: bool,
    pub gl_dither_reported: bool,
    pub colour_mode_reported: bool,
    pub gl_index_lit_reported: bool,
    pub image_code_reported: bool,
    pub reported_addr: [std::sync::atomic::AtomicU32; ODSY_UNIMP_REPORTS as usize],
    pub reported_addr_count: std::sync::atomic::AtomicU32,
    pub reported_cmd: [u32; ODSY_UNIMP_REPORTS as usize],
    pub reported_cmd_count: u32,
    pub line_stipple_reported: bool,
    pub dma_bpp_reported: bool,
    pub dma_readback_reported: bool,
    pub dma_code_reported: bool,
    /// One bit per dma::REPORT_* reason.
    pub dma_read_reported: u32,
    /// The texture packing check (Board::check_level_packing).
    #[cfg(feature = "vprodiag")]
    pub packing: super::packing::PackingCheck,
}

/// The vertex side's texture registers: the current texture coordinate
/// and the linear texgen planes. The fragment side's are in the draw state
/// slots (pipe::texture::TexRegs).
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct TexState {
    pub coord: [u32; 2],
    pub coord_r: u32,
    pub coord_q: u32,
    pub linear_plane: [[u32; 4]; 2],
    pub linear_plane_r: [u32; 4],
    pub linear_plane_q: [u32; 4],
    pub linear_valid: u32,
}

/// The current-query and raster-position records the kernel reads back.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct Query {
    // The command-FIFO interpreter (0x110000).
    pub current: [[u32; 5]; 5],
    pub captured: [[u32; 5]; 5],
    /// The index, colour and texture-coordinate records the raster position
    /// latched (indexed like `query_current`; the others are unused).
    pub latched: [[u32; 5]; 5],
    pub current_valid: u32,
    pub latched_valid: u32,
    pub captured_valid: u32,
    pub stage: u32,
    /// The open query's kind (word 0x4c0 + kind).
    pub kind: u32,
    pub count: u32,
    pub sync_index: u32,
    pub epoch: u64,
    pub captured_epoch: u64,
    pub base: u64,
    pub sync_base: u64,
}

/// The BEGIN-0xa image raster path.
pub(super) struct ImageRaster {
    // The BEGIN-0xa image raster path.
    pub active: bool,
    pub x1: u32,
    pub y1: u32,
    pub x2: u32,
    pub y2: u32,
    /// The box record's ten words as sent (operands 6 and 9 carry the
    /// raster depth under depth testing).
    pub box_words: [u32; 10],
    /// The fragment state and depth word a depth-tested image's pixels take,
    /// decoded once per box (Board::image_box_loaded()).
    pub fragment: Option<Box<(super::pipe::backend::BackendState, u32)>>,
    /// The slot those fragments go through on the GPU unit.
    pub gpu_slot: Option<super::gpu_unit::Slot>,
    pub cur_x: u32,
    pub cur_y: u32,
    pub fmt: u32,
    pub group_len: u32,
    pub group_painted: u32,
    pub code: u32,
    /// The header's whole write code, format and type (write::CODE_MASK).
    pub write_code: u32,
    /// The header's byte-swap bit (image::HEADER_SWAP): GL_UNPACK_SWAP_BYTES.
    pub swap: bool,
    /// The bytes of the pixel a write-table image is part way through.
    pub pixel: [u8; 16],
    pub bytes: u32,
    pub nbytes: u32,
}

/// The command-FIFO interpreter (0x110000): the word being parsed and its
/// operands.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct CommandParse {
    pub state: u32,
    pub tag: u32,
    pub operand: [u32; ODSY_CMD_OPERANDS_MAX as usize],
    pub operand_count: u32,
    pub operand_index: u32,
    pub from_kernel: bool,
}

/// Where the current context's window is, and the window as the kernel last
/// pushed it on its own port.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct Window {
    // Where the current context's window is.
    pub origin: [i32; 2],
    pub read_origin: [i32; 2],
    pub clip_words: [u32; (2 * ODSY_CLIP_RECTS) as usize],
    /// The second operand of the last 0x840 (enable, mask and value).
    pub id_compare: u32,
    pub clip_kept: u32,
    pub clip_rect: [ClipRect; ODSY_CLIP_RECTS as usize],
    // The window as the kernel last pushed it on its own port.
    pub committed_origin: [i32; 2],
    pub committed_clip: [u32; (2 * ODSY_CLIP_RECTS) as usize],
    pub committed_id_compare: u32,
    pub prior_origin: [i32; 2],
    pub origin_pending: bool,
    pub after_tail: bool,
}

/// The widget's configuration and the host-side registers that live on the
/// board: the properties, the modelled registers and the back end's indexed
/// file.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct Widget {
    // Properties.
    pub revision: u32,
    /// megabytes
    pub memory_size: u32,
    pub memory_banks: u32,
    pub cas_latency: u32,
    /// bits 2:0 of 0x23380c
    pub backend_version: u32,
    pub product: String,
    pub nic_serial: u64,
    pub nic_record: String,
    // Composed in Board::configure from the properties above.
    /// The product's record, if nic-record unset.
    pub product_record: String,
    pub memory_config: u32,
    // Modeled registers.
    pub flctl_config: u32,
    /// The memory controller's configuration word (+0x1004), as written.
    pub memory_control: u32,
    /// The FIFO set-up registers 0x6b0-0x6b3 and 0x7b5, in that order, as
    /// last written. Values only: their roles are unknown.
    pub fifo_setup: [u32; 5],
    /// Register 0x7f0 as last written. Its unit and meaning are unknown; the
    /// model records the value and runs no timer. Whether a nonzero value has
    /// been reported.
    pub setup_7f0: u32,
    // The DMA-sync command's host-write base (48-bit guest physical address).
    pub host_write_addr_upper: u32,
    pub host_write_addr_lower: u32,
    // The statistics buffer address (0x401c, 0x4024) and control (0x402c).
    pub stats_addr_upper: u32,
    pub stats_addr_lower: u32,
    pub stats_control: u32,
    // The kernel driver's context switch save address (0x4004/0x400c).
    pub ctx_shadow_addr_upper: u32,
    pub ctx_shadow_addr_lower: u32,
    pub buzz: [u32; 6],
    pub board_extra: [u32; 12],
    pub nic: u32,
    // Command-FIFO self-test.
    pub selftest_progress: u32,
    pub cfifo_selftest_ready: bool,
}

/// The geometry engine's program state: lighting, materials, the transforms
/// it keeps and the program it runs.
pub(super) struct Geometry {
    // Lighting: the geometry engine's program state.
    pub constants: [u32; ODSY_GL_CONSTANTS as usize],
    pub constant_index: u32,
    pub entry: [u32; ODSY_GL_ENTRIES as usize],
    pub light_colour: [u32; (ODSY_GL_LIGHT_COLOURS * 4) as usize],
    pub light_vec: [u32; (ODSY_GL_LIGHTS * 16) as usize],
    pub light_colour_sel: u32,
    pub light_vec_sel: u32,
    pub material: [u32; 16],
    pub shininess_sqrt: u32,
    /// Raw back material retained for idle context save, not lighting.
    pub back_material: [u32; 16],
    pub back_shininess_sqrt: u32,
    /// The class 0x35 colour-material word's eight bits.
    pub colour_material: u32,
    pub normal: [u32; 3],
    pub normal_matrix: [u32; 16],
    pub colour: [u32; 4],
    /// The model-view (slot 0x24), row-major float bits as sent.
    pub modelview: [u32; 16],
    /// The user clip planes in eye coordinates, four floats' bits a plane.
    pub clip_eye: [u32; (CLIP_PLANES * 4) as usize],
    pub lit: bool,
    /// The lit program lights back faces with the back material.
    pub two_sided: bool,
    /// The lit program keeps the specular colour apart (its texture-mode
    /// finish): GL_SEPARATE_SPECULAR_COLOR.
    pub separate_specular: bool,
    pub local_viewer: bool,
    /// The geometry program renormalises transformed normals.
    pub normalize: bool,
    pub colour_overridden: bool,
    /// Program memory as uploaded: ODSY_GL_PROGRAM_ENTRIES * 6
    /// halfwords.
    pub program_mem: Vec<u16>,
    pub program_addr: u32,
    /// The classes 0x20 to 0x35 as written; 0x27 also sets gl_program_addr.
    pub regs_20_35: [u32; 22],
    pub program_half: u32,
    /// Derived from the retained program list.
    pub linear_texgen: u32,
    /// GL_SPHERE_MAP generation, a bit a coordinate (S 1, T 2).
    pub sphere_texgen: u32,
}

/// The 2D stream's GL immediate-mode subset, the X server's and greeter's
/// drawing: points, lines, polygons and the one-bit text pattern.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct Stream2d {
    // The 2D stream's GL immediate-mode subset.
    pub primitive: u32,
    pub color: u32,
    pub vertex_x: [u32; ODSY_GL_HELD_VERTICES as usize],
    pub vertex_y: [u32; ODSY_GL_HELD_VERTICES as usize],
    pub vertex_count: u32,
    pub line_stipple: [u32; 3],
    /// One byte per framebuffer pixel; crossing marks of an open POLYGON.
    pub poly_marks: Vec<u8>,
    pub poly_row_lo: u32,
    pub poly_row_hi: u32,
    pub poly_col_lo: u32,
    // The one-bit pattern the greeter draws its text with.
    pub pattern_buffer: [u32; 32],
    pub pattern_shape: u32,
    pub pattern_mode: u32,
    pub pattern_load_offset: u32,
}

/// The GL primitive in flight between glBegin and glEnd, and what a context
/// switch needs to restart it.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct OpenPrimitive {
    pub in_prim: bool,
    pub begin_open: bool,
    pub integer_prim: bool,
    pub open_r: u32,
    pub open_c: u32,
    pub open_m3: u32,
    pub open_m4: u32,
    pub open_held: u32,
    pub open_vertex: [OpenVertex; 3],
    pub restart_type: u32,
    pub restart_select: u32,
    pub restart_absorb: u32,
    pub restart_total: u32,
    pub restart_c: u32,
    pub restart_m3: u32,
    pub restart_m4: u32,
    pub restart_armed: bool,
    pub restart_vertex: [[f32; vtx::FLOATS]; 3],
}

/// The front end's state, which the board's thread owns while it runs
/// stores (`BoardCell`), in parts by concern, each part with a single
/// owner (MGRAS instead splits its front, engine and raster state by
/// thread). A processor reaches it only through `BoardLocks::board()`, with
/// the FIFO drained or for the whole-word reads `BoardCell` names. The other threads' state is not here: the raster
/// unit's is `RasterCtx`, the display's `DisplayShared`, and the registers a
/// processor touches without waiting are the host interface's (`front`).
pub(super) struct Board {
    /// The crosstalk widget number.
    pub slot: u32,
    /// The host interface, under its own lock (interface.rs): the registers a
    /// processor may touch while the board works, the interrupt routing
    /// and the command-FIFO queue.
    pub front: std::sync::Arc<parking_lot::Mutex<HostInterface>>,
    /// The command FIFO, shared with the host interface.
    pub fifo: std::sync::Arc<CommandFifo>,
    /// The queue to BUZZ's raster unit (raster_unit.rs), which owns the
    /// planes below while it has jobs.
    pub raster: std::sync::Arc<RasterQueue>,
    /// Sticky host-GPU failure shared with the raster unit and scanout.
    pub gpu_fault: super::reader::GpuFault,
    /// Guest memory as the board's DMA reaches it (HEART's RAM on the
    /// Octane).
    pub guest: GuestMemory,
    pub nic_bus: Option<crate::w1::Bus>,

    /// The widget's configuration and the host-side registers that live
    /// on the board: the properties, the modelled registers and the back
    /// end's indexed file.
    pub widget: Widget,

    /// Diagnostic bookkeeping, not guest state: what has been reported once.
    pub diag: Reports,

    // Buffer selection.
    pub draw_mask: u32,
    pub draw_word: u32,
    pub read_word: u32,

    pub dest_base: u32,

    /// The board's memory (vram.rs), the strap's size.
    pub vram: super::vram::Vram,
    /// The pixel mode, block 0x017, as last written: origin, stride,
    /// status, coarse-Z origin. Every drawing's destination.
    pub pixel_mode: [u32; 4],
    /// Block 0x042 (0x00010842): Mode 2 4096-entry pixel-map LUT (table reference, format code).
    pub pixel_map_lut: [u32; 2],
    /// Board::dest_views() for the words it was built from.
    pub dest_cache: std::cell::Cell<Option<([u32; 6], super::view::DestViews)>>,
    /// The picture the guest is reading back strip by strip.
    pub read_strips: super::dma::ReadStrips,
    /// Board::gpu_dest_slot() for the destination, clip list and id test
    /// it was built from.
    pub slot_cache: std::cell::Cell<Option<(super::draw::SlotKey, Option<super::gpu_unit::Slot>)>>,

    /// The draw state slots: the fragment side's texture registers.
    pub slots: super::pipe::slot::Slots,
    /// The vertex side's texture registers.
    pub tex: TexState,
    pub dma_seq: u64,
    /// Monotonic for this device instance. Plain: every user holds `&mut Board`.
    pub trace_sequence: u64,
    /// The annotated trace (trace.rs), shared with the bus side.
    pub trace: std::sync::Arc<super::trace::Trace>,

    /// Tests: the next slice on the board's thread first sleeps this long.
    #[cfg(test)]
    pub test_slice_sleep_ms: u32,

    /// The current-query and raster-position records the kernel reads back.
    pub query: Query,

    /// The command-FIFO interpreter (0x110000): the word being parsed and
    /// its operands.
    pub cmd: CommandParse,

    /// Where the current context's window is, and the window as the
    /// kernel last pushed it on its own port.
    pub win: Window,

    /// The 2D stream's GL immediate-mode subset, the X server's and
    /// greeter's drawing: points, lines, polygons and the one-bit text
    /// pattern.
    pub stream: Stream2d,

    // The true-colour OpenGL path.
    /// Primitive assembly and the transform state its pieces are drawn
    /// under. Board::assemble() takes it out of the board while a piece
    /// draws.
    pub assembly: Assembly,
    /// The lighting state Board::gl_light() keeps between vertices; None
    /// until the first lit vertex.
    pub gl_light_scratch: Option<Box<LightScratch>>,
    /// The GL primitive in flight between glBegin and glEnd, and what a
    /// context switch needs to restart it.
    pub prim: OpenPrimitive,
    pub gl_matrix_slot: u32,
    pub gl_matrix: [u32; 16],
    pub gl_texture_matrix: [u32; 16],
    pub gl_rect: [u32; 10],

    // Depth.
    pub gl_depth_func: u32,
    pub gl_write_mask: u32,
    /// The alpha-test word 0x41e, the stencil word 0x41f, the logic-op word
    /// 0x422, the polygon-mode word 0x415, the polygon-offset word 0x458 and
    /// the line-width and point-size words 0x84a, as last written: the
    /// fragment pipeline reads them as they are (pipe/state.rs).
    pub alpha_word: u32,
    pub stencil_word: u32,
    pub logic_op_word: u32,
    pub polygon_mode_word: u32,
    pub polygon_offset_word: u32,
    pub line_point_words: [u32; 2],
    pub gl_combined: [u32; 16],
    pub gl_block16: [u32; 4],

    /// The scissor and window clip box, 0x081d, as last written.
    pub gl_clip_box: [u32; 2],
    pub gl_fog: [u32; 6],

    /// The geometry engine's program state: lighting, materials, the
    /// transforms it keeps and the program it runs.
    pub geom: Geometry,

    // The current fill's colour source.
    pub gl_color_index: u32,
    pub gl_color_is_index: bool,

    /// The colour-mode words as last sent, class 0x22 then 0x23.
    pub colour_mode: [u32; 2],

    pub dest_buffer_word: u32,
    pub plane_write_mask: u32,

    /// 0x0c21 operands 1 and 2, the constant colour.
    pub const_colour: [u32; 2],
    /// 0x0c21 operand 0, the factors and equation, as last written.
    pub blend_word: u32,

    /// The BEGIN-0xa image raster path.
    pub image: ImageRaster,

    /// What the board shares with the display: the display's registers,
    /// board memory, the retrace. The presented frame and the retrace are
    /// the display's own (`ScanoutReader`).
    pub display: std::sync::Arc<DisplayShared>,
    /// The display FIFO, with its own lock: processors store to it with no
    /// wait for the board's work (display_fifo.rs).
    pub display_fifo: std::sync::Arc<parking_lot::Mutex<DisplayFifo>>,
    /// Tests: the reader that stands in for the display thread
    /// (Board::scanout_update()).
    #[cfg(test)]
    pub reader: ScanoutReader,
}

impl Default for Board {
    fn default() -> Self {
        let front: std::sync::Arc<parking_lot::Mutex<HostInterface>> = Default::default();
        let fifo = front.lock().fifo.clone();
        let raster: std::sync::Arc<RasterQueue> = Default::default();
        let display = std::sync::Arc::new(DisplayShared::new(front.clone()));
        let gpu_fault = display.gpu_fault.clone();
        let display_fifo = std::sync::Arc::new(parking_lot::Mutex::new(DisplayFifo::new(display.clone())));
        Board {
            slot: 0,
            front,
            fifo,
            raster,
            gpu_fault,
            guest: None,
            nic_bus: None,
            widget: Widget {
                revision: 0,
                memory_size: 0,
                memory_banks: 0,
                cas_latency: 0,
                backend_version: 0,
                product: String::new(),
                nic_serial: 0,
                nic_record: String::new(),
                product_record: String::new(),
                memory_config: 0,
                flctl_config: 0,
                memory_control: 0,
                fifo_setup: [0; 5],
                setup_7f0: 0,
                host_write_addr_upper: 0,
                host_write_addr_lower: 0,
                stats_addr_upper: 0,
                stats_addr_lower: 0,
                stats_control: 0,
                ctx_shadow_addr_upper: 0,
                ctx_shadow_addr_lower: 0,
                buzz: [0; 6],
                board_extra: [0; 12],
                nic: 0,
                selftest_progress: 0,
                cfifo_selftest_ready: false,
            },
            diag: Reports {
                memory_control_reported: false,
                setup_7f0_reported: false,
                stats_reported: false,
                draw_mask_stereo_reported: false,
                draw_mask_high_reported: false,
                drawable_word_reported: false,
                obj_full_reported: false,
                obj_forget_reported: false,
                board_oob_reported: false,
                tex_rect_reported: false,
                tex_unimplemented: 0,
                gl_aux_reported: false,
                aux_mask_reported: false,
                copy_mixed_base_reported: false,
                aux_image_reported: false,
                gl_rect_depth_logged: false,
                gl_rect_stencil_logged: false,
                gl_rect_pattern_logged: false,
                gl_program_logged: [0; (ODSY_GL_PROGRAM_REPORTS * 3) as usize],
                gl_program_logged_count: 0,
                gl_program_mem_reported: false,
                gl_texgen_logged: false,
                gl_clip_logged: false,
                gl_block_logged: false,
                ctx_open_prim_logged: false,
                ctx_shadow_fail_reported: false,
                gl_dither_reported: false,
                colour_mode_reported: false,
                gl_index_lit_reported: false,
                image_code_reported: false,
                reported_addr: std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(0)),
                reported_addr_count: std::sync::atomic::AtomicU32::new(0),
                reported_cmd: [0; ODSY_UNIMP_REPORTS as usize],
                reported_cmd_count: 0,
                line_stipple_reported: false,
                dma_bpp_reported: false,
                dma_readback_reported: false,
                dma_code_reported: false,
                dma_read_reported: 0,
                #[cfg(feature = "vprodiag")]
                packing: Default::default(),
            },
            draw_mask: 0,
            draw_word: 0,
            read_word: 0,
            dest_base: 0,
            vram: Default::default(),
            pixel_mode: [0; 4],
            pixel_map_lut: [0; 2],
            dest_cache: Default::default(),
            read_strips: Default::default(),
            slot_cache: Default::default(),
            slots: Default::default(),
            tex: TexState {
                coord: [0; 2],
                coord_r: 0,
                coord_q: 0,
                linear_plane: [[0; 4]; 2],
                linear_plane_r: [0; 4],
                linear_plane_q: [0; 4],
                linear_valid: 0,
            },
            dma_seq: 0,
            trace_sequence: 0,
            trace: Default::default(),
            #[cfg(test)]
            test_slice_sleep_ms: 0,
            query: Query {
                current: [[0; 5]; 5],
                captured: [[0; 5]; 5],
                latched: [[0; 5]; 5],
                current_valid: 0,
                latched_valid: 0,
                captured_valid: 0,
                stage: 0,
                kind: 0,
                count: 0,
                sync_index: 0,
                epoch: 0,
                captured_epoch: 0,
                base: 0,
                sync_base: 0,
            },
            cmd: CommandParse {
                state: 0,
                tag: 0,
                operand: [0; ODSY_CMD_OPERANDS_MAX as usize],
                operand_count: 0,
                operand_index: 0,
                from_kernel: false,
            },
            win: Window {
                origin: [0; 2],
                read_origin: [0; 2],
                clip_words: [0; (2 * ODSY_CLIP_RECTS) as usize],
                id_compare: 0,
                clip_kept: 0,
                clip_rect: std::array::from_fn(|_| Default::default()),
                committed_origin: [0; 2],
                committed_clip: [0; (2 * ODSY_CLIP_RECTS) as usize],
                committed_id_compare: 0,
                prior_origin: [0; 2],
                origin_pending: false,
                after_tail: false,
            },
            stream: Stream2d {
                primitive: 0,
                color: 0,
                vertex_x: [0; ODSY_GL_HELD_VERTICES as usize],
                vertex_y: [0; ODSY_GL_HELD_VERTICES as usize],
                vertex_count: 0,
                line_stipple: [0; 3],
                poly_marks: Vec::new(),
                poly_row_lo: 0,
                poly_row_hi: 0,
                poly_col_lo: 0,
                pattern_buffer: [0; 32],
                pattern_shape: 0,
                pattern_mode: 0,
                pattern_load_offset: 0,
            },
            assembly: Assembly::default(),
            gl_light_scratch: None,
            prim: OpenPrimitive {
                in_prim: false,
                begin_open: false,
                integer_prim: false,
                open_r: 0,
                open_c: 0,
                open_m3: 0,
                open_m4: 0,
                open_held: 0,
                open_vertex: std::array::from_fn(|_| Default::default()),
                restart_type: 0,
                restart_select: 0,
                restart_absorb: 0,
                restart_total: 0,
                restart_c: 0,
                restart_m3: 0,
                restart_m4: 0,
                restart_armed: false,
                restart_vertex: [[0.0; vtx::FLOATS]; 3],
            },
            gl_matrix_slot: 0,
            gl_matrix: [0; 16],
            gl_texture_matrix: [0; 16],
            gl_rect: [0; 10],
            gl_depth_func: 0,
            gl_write_mask: 0,
            alpha_word: 0,
            stencil_word: 0,
            logic_op_word: 0,
            polygon_mode_word: ODSY_POLYGON_MODE_RESET,
            polygon_offset_word: 0,
            line_point_words: [ODSY_LINE_POINT_RESET; 2],
            gl_combined: [0; 16],
            gl_block16: [0; 4],
            gl_clip_box: [0; 2],
            gl_fog: [0; 6],
            geom: Geometry {
                constants: [0; ODSY_GL_CONSTANTS as usize],
                constant_index: 0,
                entry: [0; ODSY_GL_ENTRIES as usize],
                light_colour: [0; (ODSY_GL_LIGHT_COLOURS * 4) as usize],
                light_vec: [0; (ODSY_GL_LIGHTS * 16) as usize],
                light_colour_sel: 0,
                light_vec_sel: 0,
                material: [0; 16],
                shininess_sqrt: 0,
                back_material: [0; 16],
                back_shininess_sqrt: 0,
                colour_material: 0,
                normal: [0; 3],
                normal_matrix: [0; 16],
                colour: [0; 4],
                modelview: [0; 16],
                clip_eye: [0; (CLIP_PLANES * 4) as usize],
                lit: false,
                two_sided: false,
                separate_specular: false,
                local_viewer: false,
                normalize: false,
                colour_overridden: false,
                program_mem: vec![0; (ODSY_GL_PROGRAM_ENTRIES * 6) as usize],
                program_addr: 0,
                regs_20_35: [0; 22],
                program_half: 0,
                linear_texgen: 0,
                sphere_texgen: 0,
            },
            gl_color_index: 0,
            gl_color_is_index: false,
            colour_mode: [0; 2],
            dest_buffer_word: 0,
            plane_write_mask: 0,
            const_colour: [0; 2],
            blend_word: 0,
            image: ImageRaster {
                active: false,
                x1: 0,
                y1: 0,
                x2: 0,
                y2: 0,
                box_words: [0; 10],
                fragment: None,
                gpu_slot: None,
                cur_x: 0,
                cur_y: 0,
                fmt: 0,
                group_len: 0,
                group_painted: 0,
                code: 0,
                write_code: 0,
                swap: false,
                pixel: [0; 16],
                bytes: 0,
                nbytes: 0,
            },
            display,
            display_fifo,
            #[cfg(test)]
            reader: Default::default(),
        }
    }
}

impl Board {
    /// The board-identity record. Its field spelling is the one captured off
    /// real firmware, and the prologue (a format byte, four spaces and a
    /// semicolon, so a scanning reader meets ";Name:" and a positional reader
    /// finds the value at byte 11) follows the Bridge model's convention.
    ///
    /// One field by default, because the stock PROM was observed reading
    /// exactly one 32-byte page and stopping; a longer record is truncated
    /// where the master stops clocking. Without a nic-record, a selected
    /// product supplies its board's name, and otherwise the default is the
    /// public owner record of the board the Odyssey contract describes.
    pub fn build_nic_rom(&mut self, rom: &mut [u8; nic::ROM_SIZE]) {
        let fields: &str = if !self.widget.nic_record.is_empty() {
            &self.widget.nic_record
        } else if !self.widget.product_record.is_empty() {
            &self.widget.product_record
        } else {
            nic::RECORD_DEFAULT
        };
        let record = format!("\u{1}    ;{};", fields);
        let record = record.as_bytes();
        let length = record.len().min(nic::ROM_SIZE);

        rom.fill(0xff);
        rom[..length].copy_from_slice(&record[..length]);
        if length < nic::PAGE as usize {
            rom[length..nic::PAGE as usize].fill(b' ');
        }
    }

    pub fn attach_nic(&mut self) -> Result<(), String> {
        let mut rom = [0u8; nic::ROM_SIZE];

        if self.widget.nic_serial & !nic::SERIAL_MASK != 0 {
            return Err(format!("the sgi-odyssey one-wire serial {:#x} is wider than 48 bits", self.widget.nic_serial));
        }
        self.build_nic_rom(&mut rom);
        let mut bus = crate::w1::Bus::new();
        bus.add(Box::new(crate::w1::Ds2505::new(nic::FAMILY as u8, self.widget.nic_serial, &rom)));
        self.nic_bus = Some(bus);
        Ok(())
    }

    pub fn compose_memory_config(&mut self) -> Result<(), String> {
        let code: u32 = match self.widget.memory_size {
            32 => 0,
            64 => 1,
            128 => 2,
            _ => {
                return Err(format!("sgi-odyssey memory-size must be 32, 64 or 128 megabytes, not {}", self.widget.memory_size));
            }
        };
        if self.widget.memory_banks != 2 && self.widget.memory_banks != 4 {
            return Err(format!("sgi-odyssey memory-banks must be 2 or 4, not {}", self.widget.memory_banks));
        }
        if self.widget.cas_latency != 2 && self.widget.cas_latency != 3 {
            return Err(format!("sgi-odyssey cas-latency must be 2 or 3, not {}", self.widget.cas_latency));
        }
        // The strap nibble (bits 27:24) selects the clock part: 0 for BUZZ A
        // (V6/V8, ICS1523 at 0x26), 1 for BUZZ B (V10/V12, AMI at 0x58).
        let strap_nibble = if self.widget.revision >= 9 { config::COPY_FIELD } else { 0 };
        // The outstanding-operation count and the data-FIFO level, which the
        // driver waits to reach zero, stay zero: neither is modeled.
        self.widget.memory_config = code << config::SIZE_SHIFT
            | (if self.widget.memory_banks == 4 { config::FOUR_BANKS } else { 0 })
            | (if self.widget.cas_latency == 2 { config::LATENCY_2 } else { 0 })
            | strap_nibble;
        Ok(())
    }

    pub fn reset_registers(&mut self) {
        // The driver reads its own widget number out of the low nibble before
        // anything has written the register. The rest of the reset value is not
        // established, so it is zero.
        let identity = self.identity();
        let mut f = self.front.lock();
        f.identity = identity;
        f.widget_control = self.slot & ODSY_CONTROL_WIDGET_MASK;
        f.xt_req_timeout = ODSY_XT_REQ_TIMEOUT_RESET;
        f.int_dest_upper = 0;
        f.int_dest_lower = 0;
        f.error_command = 0;
        // The command FIFO is empty out of reset, so its low-water condition
        // holds and the low-water interrupt is pending. The kernel driver's
        // board reset arms a watchdog and then tears the board down unless the
        // driver sees this interrupt once, which is what lets it create the
        // direct rendering node the X server opens. Latch it at reset, because
        // the guest cannot reach the later FIFO-drain edge (a command
        // submission) until that node exists. Masked here until the driver
        // enables the source; enabling it then asserts.
        f.intr_flags = intr::FIFO_LOW_WATER;
        f.intr_enable = 0;
        // The level falls with the enables. The routed destination is reset
        // below, so no clearing packet has anywhere to go.
        f.interrupt_asserted = false;
        f.flag_held = false;
        f.sw_token = 0;
        f.flctl_target = 0;
        f.flctl_target_reported = false;
        f.route_dest_upper = 0;
        f.route_dest_lower = 0;
        f.route_vectors = 0;
        f.swap_arm = 0;
        f.swap_pending = 0;
        f.swap_control = 0;
        f.swap_control_companion = 0;
        f.swap_set = 0;
        f.swap_clear = 0;
        f.displayed_buffer = 0;
        f.displayed_written = false;
        drop(f);
        self.widget.flctl_config = flctl::CONFIG_RESET;
        self.widget.memory_control = 0;
        self.widget.fifo_setup = [0; 5];
        self.widget.setup_7f0 = 0;
        self.widget.host_write_addr_upper = 0;
        self.widget.host_write_addr_lower = 0;
        self.widget.stats_addr_upper = 0;
        self.widget.stats_addr_lower = 0;
        self.widget.stats_control = 0;
        self.widget.ctx_shadow_addr_upper = 0;
        self.widget.ctx_shadow_addr_lower = 0;
        self.widget.buzz = [0; 6];
        self.widget.board_extra = [0; 12];
        self.draw_mask = ODSY_DRAW_MASK_RESET;
        self.draw_word = 0;
        self.read_word = 0;
        self.diag.draw_mask_stereo_reported = false;
        self.diag.draw_mask_high_reported = false;
        self.diag.drawable_word_reported = false;
        self.widget.nic = 0;
        self.display_fifo.lock().reset();
        self.regs().reset();
        self.diag.gl_aux_reported = false;
        self.diag.aux_mask_reported = false;
        self.diag.copy_mixed_base_reported = false;
        self.diag.aux_image_reported = false;
        self.diag.reported_addr_count.store(0, std::sync::atomic::Ordering::Relaxed);
        self.diag.reported_cmd_count = 0;
        self.diag.line_stipple_reported = false;
        self.diag.dma_bpp_reported = false;
        self.diag.dma_readback_reported = false;
        self.diag.dma_code_reported = false;
        self.diag.dma_read_reported = 0;
        self.widget.selftest_progress = 0;
        self.widget.cfifo_selftest_ready = false;

        self.query_cancel();
        self.query_records_reset();
        self.win.origin = [0; 2];
        self.win.read_origin = [0; 2];
        for i in 0..ODSY_CLIP_RECTS as usize {
            self.win.clip_words[2 * i] = if i != 0 { clip::RESET_EMPTY } else { 0 };
            self.win.clip_words[2 * i + 1] = if i != 0 { 0 } else { clip::RESET_FULL };
        }
        self.clip_update();
        self.win.id_compare = 0;
        self.win.committed_origin = self.win.origin;
        self.win.committed_clip = self.win.clip_words;
        self.win.committed_id_compare = 0;
        self.win.prior_origin = [0; 2];
        self.win.origin_pending = false;
        self.win.after_tail = false;
        self.cmd.from_kernel = false;
        self.stream.primitive = 0;
        self.stream.color = 0;
        // GL's initial index is 1 (OpenGL 1.2.1 section 2.7), the value the
        // index record's default saves and a replay restores, so a context that
        // never sets an index draws GL vertices in index 1 before and after its
        // first switch. The board's reset index is unknown; this is a model
        // default. Limitation: the integer rectangle fill takes the index only
        // after an index word, so with none since reset it draws the packed
        // colour 0, and index 1 after a replay. Only a register test reaches
        // that: the X server sends an index or a colour before every fill.
        self.gl_color_index = 1;
        self.gl_color_is_index = false;
        // Out of reset the mode is unknown; RGBA until a context says otherwise.
        self.colour_mode = [0; 2];
        self.diag.colour_mode_reported = false;
        self.diag.gl_index_lit_reported = false;
        self.dest_buffer_word = 0;
        self.plane_write_mask = 0;
        self.dest_base = 0;
        self.pixel_mode = [0; 4];
        self.pixel_map_lut = [0; 2];
        self.diag.obj_full_reported = false;
        self.diag.obj_forget_reported = false;
        self.diag.board_oob_reported = false;
        *self.tex_mut() = super::pipe::texture::TexRegs::default();
        self.tex.coord = [0; 2];
        self.tex.coord_r = 0;
        self.tex.coord_q = ODSY_F32_ONE;
        self.diag.tex_rect_reported = false;
        #[cfg(feature = "vprodiag")]
        self.diag.packing.uploads.clear();
        self.stream.vertex_x.fill(0);
        self.stream.vertex_y.fill(0);
        self.stream.vertex_count = 0;
        self.stream.line_stipple[0] = 0xffff;
        self.stream.line_stipple[1] = 0xffff;
        self.stream.line_stipple[2] = 0;
        // No polygon is open; Board::reset clears the marks themselves.
        self.stream.poly_row_lo = ODSY_MAX_HEIGHT;
        self.stream.poly_row_hi = 0;
        self.stream.poly_col_lo = ODSY_MAX_WIDTH;
        // Primitive assembly starts over: identity matrices, white, no
        // primitive open (a reset can land inside one). Its viewport starts
        // empty: nothing is drawn until the client's combined matrix arrives.
        self.assembly.reset(gl_cmd::CONTEXT_HW_ID);
        self.prim.in_prim = false;
        self.prim.begin_open = false;
        self.prim.integer_prim = false;
        self.prim.open_r = 0;
        self.prim.open_c = 0;
        self.prim.open_m3 = 0;
        self.prim.open_m4 = 0;
        self.prim.open_held = 0;
        self.prim.restart_type = 0;
        self.prim.restart_select = 0;
        self.prim.restart_absorb = 0;
        self.prim.restart_total = 0;
        self.prim.restart_c = 0;
        self.prim.restart_m3 = 0;
        self.prim.restart_m4 = 0;
        self.prim.restart_armed = false;
        // The clip box, which is always the scissor: the whole window until
        // the client sends one.
        self.gl_clip_box[0] = clip::BOX_FIELD_MASK & (ODSY_WIDTH - 1);
        self.gl_clip_box[1] = clip::BOX_FIELD_MASK & (ODSY_HEIGHT - 1);
        self.gl_fog = [0; 6];
        self.gl_matrix_slot = gl_cmd::SLOT_MODELVIEW;
        self.geom.modelview = [0; 16];
        for i in 0..4usize {
            self.geom.modelview[i * 5] = ODSY_F32_ONE;
        }
        self.geom.clip_eye.fill(0);
        self.gl_matrix = [0; 16];
        self.gl_texture_matrix = [0; 16];
        for i in 0..4usize {
            self.gl_texture_matrix[i * 5] = ODSY_F32_ONE;
        }
        self.gl_rect = [0; 10];
        self.gl_depth_func = ODSY_DEPTH_FUNC_RESET;
        self.gl_write_mask = write::MASK_RESET;
        // The library sends these at make-current; their reset values are not
        // established, so they start at what encodes GL's defaults.
        self.alpha_word = 0;
        self.stencil_word = 0;
        self.logic_op_word = 0;
        self.polygon_mode_word = ODSY_POLYGON_MODE_RESET;
        self.polygon_offset_word = 0;
        self.line_point_words = [ODSY_LINE_POINT_RESET; 2];
        self.gl_combined = [0; 16];
        // The identity projection's (-0, -0, -0, 1): the depth row unflipped.
        self.gl_block16[0] = 0x80000000;
        self.gl_block16[1] = 0x80000000;
        self.gl_block16[2] = 0x80000000;
        self.gl_block16[3] = 0x3f800000;
        self.diag.gl_rect_depth_logged = false;
        self.diag.gl_rect_stencil_logged = false;
        self.diag.gl_rect_pattern_logged = false;
        // Lighting out of reset. The hardware's values are unknown; the model
        // starts at GL's initial material, light-model ambient, normal and
        // colour, zero light colours and vectors (the library loads every light
        // before a lit draw), an identity normal matrix and no program.
        self.geom.constants.fill(0);
        // Program memory's reset content is unknown; the kernel loads it.
        self.geom.program_mem.fill(0);
        self.geom.program_addr = 0;
        self.geom.regs_20_35 = [0; 22];
        self.geom.program_half = 0;
        self.diag.gl_program_mem_reported = false;
        self.geom.constant_index = 0;
        self.geom.entry = [0; ODSY_GL_ENTRIES as usize];
        // GL's own initial state, colour material off, as the library sends.
        self.geom.colour_material = 0;
        self.geom.light_colour.fill(0);
        for i in 0..3usize {
            self.geom.light_colour[gl_cmd::LIGHT_MODEL_AMBIENT as usize * 4 + i] = ODSY_F32_POINT_TWO;
            self.geom.material[i] = ODSY_F32_POINT_TWO; // ambient
            self.geom.material[4 + i] = ODSY_F32_POINT_EIGHT; // diffuse
            self.geom.material[8 + i] = 0; // specular
            self.geom.material[12 + i] = 0; // emission
        }
        for i in 0..4usize {
            self.geom.material[i * 4 + 3] = ODSY_F32_ONE;
            self.geom.colour[i] = ODSY_F32_ONE;
        }
        self.geom.light_colour[gl_cmd::LIGHT_MODEL_AMBIENT as usize * 4 + 3] = ODSY_F32_ONE;
        self.geom.light_vec.fill(0);
        self.geom.light_colour_sel = 0;
        self.geom.light_vec_sel = 0;
        self.geom.shininess_sqrt = 0;
        self.back_material_reset();
        self.geom.normal[0] = 0;
        self.geom.normal[1] = 0;
        self.geom.normal[2] = ODSY_F32_ONE;
        self.geom.normal_matrix = [0; 16];
        for i in 0..4usize {
            self.geom.normal_matrix[i * 5] = ODSY_F32_ONE;
        }
        self.geom.lit = false;
        self.geom.local_viewer = false;
        self.geom.two_sided = false;
        self.geom.separate_specular = false;
        self.geom.normalize = false;
        self.geom.colour_overridden = false;
        self.diag.gl_program_logged_count = 0;
        self.diag.gl_texgen_logged = false;
        self.geom.linear_texgen = 0;
        self.geom.sphere_texgen = 0;
        self.tex.linear_plane = [[0; 4]; 2];
        self.tex.linear_plane_r = [0; 4];
        self.tex.linear_plane_q = [0; 4];
        self.tex.linear_valid = 0;
        self.diag.gl_clip_logged = false;
        self.diag.gl_block_logged = false;
        self.diag.ctx_open_prim_logged = false;
        self.diag.ctx_shadow_fail_reported = false;
        self.diag.gl_dither_reported = false;
        self.stream.pattern_buffer = [0; 32];
        self.stream.pattern_shape = 0;
        self.const_colour = [0; 2];
        self.blend_word = 0;
        self.stream.pattern_mode = 0;
        self.stream.pattern_load_offset = 0;
        self.image.active = false;
        self.image.x1 = 0;
        self.image.y1 = 0;
        self.image.x2 = 0;
        self.image.y2 = 0;
        self.image.cur_x = 0;
        self.image.cur_y = 0;
        self.image.fmt = 0;
        self.image.group_len = 0;
        self.image.group_painted = 0;
        self.image.code = 0;
        self.image.write_code = 0;
        self.image.swap = false;
        self.image.bytes = 0;
        self.image.nbytes = 0;
        self.diag.image_code_reported = false;
        self.dma_seq = 0;
    }
}

/// One marketed board: name, revision, memory size, banks, back-end
/// version, identity record.
pub(super) struct Product {
    pub name: &'static str,
    pub revision: u32,
    pub memory_size: u32,
    pub memory_banks: u32,
    pub backend_version: u32,
    pub record: &'static str,
}

/// The four marketed boards. A driver turns widget revision 1-3 into one
/// part generation and 9-15 into the next, and the board-info tool prints
/// the minor number as the revision's offset less one: revision 2 is "A.1",
/// 10 is "B.1". The inventory names the board from those two facts and the
/// size: A at 32 or 128 MB is V6 or V8, B is V10 or V12. Public captures
/// give A.1 for a 32 MB V6, B.1 for a 32 MB V10 and a 128 MB V12, and four
/// banks for the V12. The V8's A.1 and four banks are inferred from its
/// generation and size; the V10's revision 10 is inferred from working
/// Fuel and Tezro V10s (B.2 boards, revision 11, also exist); the 32 MB
/// boards' two banks are inferred, since the tool prints a fixed "Banks: 2"
/// line for any 32 MB board. Every product is CAS latency 3 with back-end
/// (PB&J) version 1. The identity record is the Octane board's name as the
/// inventory prints it, with its part number beside each entry. Fuel and
/// Tezro boards are other assemblies; a profile answers the Octane name.
pub(super) static PRODUCTS: [Product; 4] = [
    Product { name: "v12", revision: 0xa, memory_size: 128, memory_banks: 4, backend_version: 1, record: "Name:ODY128VERSIONB" }, // 030-1611
    Product { name: "v10", revision: 0xa, memory_size: 32, memory_banks: 2, backend_version: 1, record: "Name:ODY32VERSIONB" }, // 030-1655
    Product { name: "v8", revision: 0x2, memory_size: 128, memory_banks: 4, backend_version: 1, record: "Name:ODY128" }, // 030-1404
    Product { name: "v6", revision: 0x2, memory_size: 32, memory_banks: 2, backend_version: 1, record: "Name:ODY32" }, // 030-1403
];

impl Board {
    /// The board's memory as the units that draw reach it.
    pub fn vram_ptr(&self) -> super::vram::VramPtr {
        self.vram.ptr_shared()
    }

#[cfg(test)]
    /// The board as the X server leaves it at depth 24 on a 128 MB board,
    /// for tests and benchmarks that draw without a guest: the scan-out at
    /// 1280 x 1024 over a 16-byte frame buffer at 0x2000 and the window-id
    /// buffer after it, window id 0 a double-buffered 8:8:8:8 window with
    /// depth, and the pixel mode drawing into it (the words a traced X start
    /// and GL client sent; measured.md sections 4, 5 and 9).
    pub fn test_screen(&mut self) {
        use super::frame::pbj;
        self.pixel_mode = [0x2000, 0x50, 0x0040_6d50, 0];
        // The window's draw and read drawable words, as the kernel sends them.
        self.draw_word = 0x8000_2000;
        self.read_word = 0x8000_2000;
        for (i, v) in [(pbj::OVERLAY_BASE, 0x14_2000), (pbj::PIXEL_BASE, 0x2000), (pbj::WIDTH, 1280), (pbj::HEIGHT, 1024), (pbj::STRIDE, 80), (pbj::DEPTH, 3)] {
            self.display_fifo.lock().ctl[(pbj::BASE - super::consts::backend::CTL_BASE) as usize + i] = v;
            self.regs().set_pbj(i, v);
        }
        self.regs().set_dispmode(0, 0x0096_55a6);
        // Depth starts far, as a GL client's first clear leaves it.
        let depth = self.dest_mem().depth;
        for y in 0..1024 {
            for x in 0..1280 {
                depth.store_word(x, y, super::consts::ODSY_DEPTH24_MAX);
            }
        }
    }

    /// Scan-out entry 0x2800 + i (frame::pbj) as the back end last took it,
    /// from the display's words (no lock: drawing reads it).
    pub fn pbj(&self, i: usize) -> u32 {
        self.regs().pbj(i)
    }

    /// Where drawing lands now (view::DestViews), kept for the register
    /// words it was built from, so a pixel loop builds it once.
    pub fn dest_views(&self) -> super::view::DestViews {
        use super::frame::pbj;
        let (base, stride) = (self.pbj(pbj::OVERLAY_BASE), self.pbj(pbj::STRIDE));
        let key = [self.pixel_mode[0], self.pixel_mode[1], self.pixel_mode[2], self.pixel_mode[3], base, stride];
        if let Some((k, v)) = self.dest_cache.get() {
            if k == key {
                return v;
            }
        }
        let v = super::view::DestViews::of(&self.pixel_mode, base, stride);
        self.dest_cache.set(Some((key, v)));
        v
    }

    pub fn resolve_product(&mut self) -> Result<(), String> {
        if self.widget.product.is_empty() {
            return Ok(());
        }
        for p in PRODUCTS.iter() {
            if self.widget.product == p.name {
                self.widget.revision = p.revision;
                self.widget.memory_size = p.memory_size;
                self.widget.memory_banks = p.memory_banks;
                self.widget.backend_version = p.backend_version;
                self.widget.product_record = p.record.to_string();
                return Ok(());
            }
        }
        Err(format!("sgi-odyssey product must be v12, v10, v8 or v6, not {}", self.widget.product))
    }

    pub fn configure(&mut self) -> Result<(), String> {
        self.resolve_product()?;
        if self.widget.revision > 0xf {
            return Err(format!("sgi-odyssey revision must be at most four bits wide, not {}", self.widget.revision));
        }
        self.compose_memory_config()?;
        self.reset_registers();
        Ok(())
    }

    pub fn allocate(&mut self) -> Result<(), String> {
        self.attach_nic()?;

        // The board's memory, at the size the strap reports.
        self.vram = super::vram::Vram::new((self.widget.memory_size.max(32) as u64) << 20);

        let pixels = ODSY_MAX_WIDTH as u64 * ODSY_MAX_HEIGHT as u64;
        self.stream.poly_marks = vec![0u8; pixels as usize];

        // The display reads board memory through a pointer that lives as
        // long as the board: the memory is never resized or moved.
        {
            let mem = self.vram.ptr();
            let _ = self.display.vram.set(mem);
        }

        // Setting the mode restarts the retrace at the mode's rate.
        self.set_scanout_size(ODSY_WIDTH, ODSY_HEIGHT);
        Ok(())
    }

    pub fn reset(&mut self) {
        self.work_reset();
        // The raster unit finishes what it was given before the planes clear.
        self.raster_wait();
        // A rejection clears; a device failure stays (`crate::gpu_fault`),
        // and the GPU paths below refuse work while it does.
        let _ = self.gpu_fault.power_on();
        self.reset_registers();
        self.front.lock().update_irq();
        // Board::configure() also calls Board::reset_registers(), before
        // the board memory exists; this runs after Board::allocate(). MODEL
        // CHOICE: memory reads zero after a reset (the board's SDRAM holds
        // whatever it held; the PROM and the driver clear what they use).
        self.vram.clear();
        if !self.raster.threaded() {
            self.raster.run_now(|ctx| {
                if let Some(g) = &mut ctx.gpu {
                    g.clear_all();
                }
            });
        }
        self.stream.poly_marks.fill(0);
        // Back to the boot size, and restart the phase.
        let mode = self.scanout_mode();
        if mode.width != ODSY_WIDTH || mode.height != ODSY_HEIGHT {
            self.set_scanout_size(ODSY_WIDTH, ODSY_HEIGHT);
        }
        self.display.restart_retrace();
    }
}

/// The synthetic one-wire serial for a component letter and index.
pub(super) fn synthetic_onewire_serial(letter: char, index: u32) -> u64 {
    0x51454d55u64 << 16 | (letter as u64) << 8 | index as u64
}

impl Board {
    /// A board of `product` (v12, v10, v8 or v6) in crosstalk widget
    /// `slot`: board revision A with a synthetic serial number in its
    /// one-wire NIC, and the memory the product carries. An error names a
    /// configuration the board cannot have.
    pub fn new(product: &str, slot: u32) -> Result<Box<Board>, String> {
        let mut s = Box::new(Board::default());

        s.widget.revision = 0xa;
        s.widget.memory_size = 128;
        s.widget.memory_banks = 4;
        s.widget.cas_latency = 3;
        s.widget.backend_version = 1;
        s.widget.nic_serial = synthetic_onewire_serial('G', 0);
        s.widget.product = product.to_string();
        s.slot = slot;
        s.configure()?;
        s.allocate()?;
        // IRIS_VPRO_GPU=1 puts every test board on the GPU unit.
        #[cfg(all(test, feature = "wgpu"))]
        if iris_env::VPRO_GPU.on() {
            s.enable_gpu(&iris_display::wgpu::GpuOptions::default())?;
        }
        Ok(s)
    }

    /// Draw on the host GPU from here on (gpu_unit.rs): the raster unit's
    /// work goes into batches on a GPU buffer, and this memory becomes the
    /// front end's mirror of it, brought current by `raster_wait`. Before
    /// the threads start.
    #[cfg(feature = "wgpu")]
    pub fn enable_gpu(&mut self, opts: &iris_display::wgpu::GpuOptions) -> Result<(), String> {
        use super::wgpu::{GpuRaster, PLANE_SPAN};

        if self.raster.threaded() {
            return Err("the GPU unit must be chosen before the board's threads start".into());
        }
        let gpu = iris_display::wgpu::gate::open_raster_gpu(iris_display::wgpu::gate::RasterBoard::Vpro, opts)?;
        let mut unit = GpuRaster::new(&gpu, self.vram.size(), PLANE_SPAN.0, PLANE_SPAN.1)?;
        unit.attach_fault(self.gpu_fault.clone());
        self.vram.track_dirty();
        unit.attach_mirror(self.vram.ptr());
        // The display composes on the GPU too, from the same memory.
        let (vram, words) = unit.vram_buffer();
        let scanout = super::wgpu::scanout::VproScanout::new(&gpu, &vram, words)?;
        let _ = self.display.gpu_scanout.set(parking_lot::Mutex::new(scanout));
        // Flips latch only once the unit has submitted the drawing before
        // them (HostInterface::retrace).
        unit.publish_stream(self.display.covered.clone());
        crate::dlog!(crate::devlog::LogModule::Odyssey, "sgi-odyssey: raster unit on the GPU: {}", gpu.caps);
        self.raster.run_now(|ctx| ctx.gpu = Some(Box::new(unit)));
        Ok(())
    }
}

impl Board {
    /// The current draw state slot's texture registers.
    pub fn tex_regs(&self) -> &super::pipe::texture::TexRegs {
        &self.slots.cur().tex
    }

    /// The current slot's texture registers to write: copied to a free slot
    /// first where a queued draw holds it, waiting for the raster unit where
    /// every slot is held.
    pub fn tex_mut(&mut self) -> &mut super::pipe::texture::TexRegs {
        while !self.slots.own() {
            self.raster_wait();
        }
        let s = self.slots.cur_mut();
        s.dirty = true;
        &mut s.tex
    }

    /// The current slot for a draw: latched, held, and what it does not
    /// decode reported once a reason.
    pub fn issue_state(&mut self) -> *const super::pipe::slot::DrawState {
        let s = self.slots.issue();
        // SAFETY: issued, so held until the draw releases it.
        let missing = unsafe { (*s).latch.unimplemented } & !self.diag.tex_unimplemented;
        if missing != 0 {
            self.diag.tex_unimplemented |= missing;
            for (i, name) in super::pipe::texture::unimplemented::NAMES.iter().enumerate() {
                if missing & (1 << i) != 0 {
                    crate::dlog!(crate::devlog::LogModule::Odyssey, "sgi-odyssey: texture state not modelled: {}", name);
                }
            }
        }
        s
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct BoardSnapshot {
    widget: Widget,
    draw_mask: u32,
    draw_word: u32,
    read_word: u32,
    dest_base: u32,
    pixel_mode: [u32; 4],
    #[serde(default)]
    pixel_map_lut: [u32; 2],
    slots: Vec<u8>,
    tex: TexState,
    dma_seq: u64,
    query: Query,
    cmd: CommandParse,
    win: Window,
    stream: Stream2d,
    assembly: Assembly,
    prim: OpenPrimitive,
    gl_matrix_slot: u32,
    gl_matrix: [u32; 16],
    gl_texture_matrix: [u32; 16],
    gl_rect: [u32; 10],
    gl_depth_func: u32,
    gl_write_mask: u32,
    alpha_word: u32,
    stencil_word: u32,
    logic_op_word: u32,
    polygon_mode_word: u32,
    polygon_offset_word: u32,
    line_point_words: [u32; 2],
    gl_combined: [u32; 16],
    gl_block16: [u32; 4],
    gl_clip_box: [u32; 2],
    gl_fog: [u32; 6],
    geom: GeometrySnapshot,
    gl_color_index: u32,
    gl_color_is_index: bool,
    colour_mode: [u32; 2],
    dest_buffer_word: u32,
    plane_write_mask: u32,
    const_colour: [u32; 2],
    blend_word: u32,
    image: ImageSnapshot,
    nic: Option<crate::state_toml::BinValue>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct GeometrySnapshot {
    constants: Vec<u32>,
    constant_index: u32,
    entry: Vec<u32>,
    light_colour: Vec<u32>,
    light_vec: Vec<u32>,
    light_colour_sel: u32,
    light_vec_sel: u32,
    material: [u32; 16],
    back_material: [u32; 16],
    shininess_sqrt: u32,
    back_shininess_sqrt: u32,
    colour: [u32; 4],
    normal: [u32; 3],
    normal_matrix: [u32; 16],
    modelview: [u32; 16],
    clip_eye: [u32; CLIP_PLANES as usize * 4],
    colour_material: u32,
    lit: bool,
    two_sided: bool,
    separate_specular: bool,
    local_viewer: bool,
    normalize: bool,
    colour_overridden: bool,
    program_mem: Vec<u16>,
    program_addr: u32,
    regs_20_35: Vec<u32>,
    program_half: u32,
    linear_texgen: u32,
    sphere_texgen: u32,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct ImageSnapshot {
    active: bool,
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    box_words: [u32; 10],
    cur_x: u32,
    cur_y: u32,
    fmt: u32,
    group_len: u32,
    group_painted: u32,
    code: u32,
    write_code: u32,
    swap: bool,
    pixel: [u8; 16],
    bytes: u32,
    nbytes: u32,
}

fn exact_vec<T, const N: usize>(name: &str, values: Vec<T>) -> Result<[T; N], String> {
    let len = values.len();
    values
        .try_into()
        .map_err(|_| format!("VPro {name} has {len} entries, expected {N}"))
}

impl GeometrySnapshot {
    fn capture(geom: &Geometry) -> Self {
        Self {
            constants: geom.constants.to_vec(),
            constant_index: geom.constant_index,
            entry: geom.entry.to_vec(),
            light_colour: geom.light_colour.to_vec(),
            light_vec: geom.light_vec.to_vec(),
            light_colour_sel: geom.light_colour_sel,
            light_vec_sel: geom.light_vec_sel,
            material: geom.material,
            back_material: geom.back_material,
            shininess_sqrt: geom.shininess_sqrt,
            back_shininess_sqrt: geom.back_shininess_sqrt,
            colour: geom.colour,
            normal: geom.normal,
            normal_matrix: geom.normal_matrix,
            modelview: geom.modelview,
            clip_eye: geom.clip_eye,
            colour_material: geom.colour_material,
            lit: geom.lit,
            two_sided: geom.two_sided,
            separate_specular: geom.separate_specular,
            local_viewer: geom.local_viewer,
            normalize: geom.normalize,
            colour_overridden: geom.colour_overridden,
            program_mem: geom.program_mem.clone(),
            program_addr: geom.program_addr,
            regs_20_35: geom.regs_20_35.to_vec(),
            program_half: geom.program_half,
            linear_texgen: geom.linear_texgen,
            sphere_texgen: geom.sphere_texgen,
        }
    }

    fn validate(&self) -> Result<(), String> {
        for (name, len, expected) in [
            (
                "geometry constants",
                self.constants.len(),
                ODSY_GL_CONSTANTS as usize,
            ),
            (
                "geometry entries",
                self.entry.len(),
                ODSY_GL_ENTRIES as usize,
            ),
            (
                "geometry light colours",
                self.light_colour.len(),
                ODSY_GL_LIGHT_COLOURS as usize * 4,
            ),
            (
                "geometry light vectors",
                self.light_vec.len(),
                ODSY_GL_LIGHTS as usize * 16,
            ),
            (
                "geometry program",
                self.program_mem.len(),
                (ODSY_GL_PROGRAM_ENTRIES * 6) as usize,
            ),
            ("geometry registers", self.regs_20_35.len(), 22),
        ] {
            if len != expected {
                return Err(format!(
                    "VPro {name} has {len} entries, expected {expected}"
                ));
            }
        }
        Ok(())
    }

    fn into_geometry(self) -> Result<Geometry, String> {
        self.validate()?;
        Ok(Geometry {
            constants: exact_vec("geometry constants", self.constants)?,
            constant_index: self.constant_index,
            entry: exact_vec("geometry entries", self.entry)?,
            light_colour: exact_vec("geometry light colours", self.light_colour)?,
            light_vec: exact_vec("geometry light vectors", self.light_vec)?,
            light_colour_sel: self.light_colour_sel,
            light_vec_sel: self.light_vec_sel,
            material: self.material,
            back_material: self.back_material,
            shininess_sqrt: self.shininess_sqrt,
            back_shininess_sqrt: self.back_shininess_sqrt,
            colour: self.colour,
            normal: self.normal,
            normal_matrix: self.normal_matrix,
            modelview: self.modelview,
            clip_eye: self.clip_eye,
            colour_material: self.colour_material,
            lit: self.lit,
            two_sided: self.two_sided,
            separate_specular: self.separate_specular,
            local_viewer: self.local_viewer,
            normalize: self.normalize,
            colour_overridden: self.colour_overridden,
            program_mem: self.program_mem,
            program_addr: self.program_addr,
            regs_20_35: exact_vec("geometry registers", self.regs_20_35)?,
            program_half: self.program_half,
            linear_texgen: self.linear_texgen,
            sphere_texgen: self.sphere_texgen,
        })
    }
}

impl ImageSnapshot {
    fn capture(image: &ImageRaster) -> Self {
        Self {
            active: image.active,
            x1: image.x1,
            y1: image.y1,
            x2: image.x2,
            y2: image.y2,
            box_words: image.box_words,
            cur_x: image.cur_x,
            cur_y: image.cur_y,
            fmt: image.fmt,
            group_len: image.group_len,
            group_painted: image.group_painted,
            code: image.code,
            write_code: image.write_code,
            swap: image.swap,
            pixel: image.pixel,
            bytes: image.bytes,
            nbytes: image.nbytes,
        }
    }

    fn into_image(self) -> ImageRaster {
        ImageRaster {
            active: self.active,
            x1: self.x1,
            y1: self.y1,
            x2: self.x2,
            y2: self.y2,
            box_words: self.box_words,
            cur_x: self.cur_x,
            cur_y: self.cur_y,
            fmt: self.fmt,
            group_len: self.group_len,
            group_painted: self.group_painted,
            code: self.code,
            write_code: self.write_code,
            swap: self.swap,
            pixel: self.pixel,
            bytes: self.bytes,
            nbytes: self.nbytes,
            fragment: None,
            gpu_slot: None,
        }
    }
}

impl BoardSnapshot {
    pub(super) fn capture(board: &Board) -> Result<Self, String> {
        Ok(Self {
            widget: board.widget.clone(),
            draw_mask: board.draw_mask,
            draw_word: board.draw_word,
            read_word: board.read_word,
            dest_base: board.dest_base,
            pixel_mode: board.pixel_mode,
            pixel_map_lut: board.pixel_map_lut,
            slots: board.slots.snapshot_bytes()?,
            tex: board.tex.clone(),
            dma_seq: board.dma_seq,
            query: board.query.clone(),
            cmd: board.cmd.clone(),
            win: board.win.clone(),
            stream: board.stream.clone(),
            assembly: board.assembly.clone(),
            prim: board.prim.clone(),
            gl_matrix_slot: board.gl_matrix_slot,
            gl_matrix: board.gl_matrix,
            gl_texture_matrix: board.gl_texture_matrix,
            gl_rect: board.gl_rect,
            gl_depth_func: board.gl_depth_func,
            gl_write_mask: board.gl_write_mask,
            alpha_word: board.alpha_word,
            stencil_word: board.stencil_word,
            logic_op_word: board.logic_op_word,
            polygon_mode_word: board.polygon_mode_word,
            polygon_offset_word: board.polygon_offset_word,
            line_point_words: board.line_point_words,
            gl_combined: board.gl_combined,
            gl_block16: board.gl_block16,
            gl_clip_box: board.gl_clip_box,
            gl_fog: board.gl_fog,
            geom: GeometrySnapshot::capture(&board.geom),
            gl_color_index: board.gl_color_index,
            gl_color_is_index: board.gl_color_is_index,
            colour_mode: board.colour_mode,
            dest_buffer_word: board.dest_buffer_word,
            plane_write_mask: board.plane_write_mask,
            const_colour: board.const_colour,
            blend_word: board.blend_word,
            image: ImageSnapshot::capture(&board.image),
            nic: board
                .nic_bus
                .as_ref()
                .map(|bus| crate::state_toml::BinValue::from_toml(&bus.save_state())),
        })
    }

    pub(super) fn validate(&self, board: &Board) -> Result<(), String> {
        let saved = &self.widget;
        let running = &board.widget;
        if (
            saved.product.as_str(),
            saved.revision,
            saved.memory_size,
            saved.memory_banks,
            saved.cas_latency,
            saved.backend_version,
            saved.nic_serial,
            saved.nic_record.as_str(),
            saved.product_record.as_str(),
        ) != (
            running.product.as_str(),
            running.revision,
            running.memory_size,
            running.memory_banks,
            running.cas_latency,
            running.backend_version,
            running.nic_serial,
            running.nic_record.as_str(),
            running.product_record.as_str(),
        ) {
            return Err(format!(
                "VPro snapshot board configuration does not match the running {}",
                running.product
            ));
        }
        self.geom.validate()?;
        super::pipe::slot::Slots::decode_snapshot(&self.slots)?;
        if self.query.stage > 4 {
            return Err(format!(
                "VPro query parser stage {} is invalid",
                self.query.stage
            ));
        }
        use super::dma::{
            ODSY_CMD_COPY_RECT, ODSY_CMD_GL_RECT, ODSY_CMD_IDLE, ODSY_CMD_IMAGE_BOX_LOAD,
            ODSY_CMD_IMAGE_BURST, ODSY_CMD_MATRIX_LOAD, ODSY_CMD_OPERANDS, ODSY_CMD_PATTERN_LOAD,
            ODSY_CMD_SKIP,
        };
        let active = |name: &str, expected: Option<u32>| -> Result<(), String> {
            if let Some(expected) = expected {
                if self.cmd.operand_count != expected {
                    return Err(format!(
                        "VPro {name} parser expects {expected} words, snapshot has {}",
                        self.cmd.operand_count
                    ));
                }
            }
            if self.cmd.operand_count == 0 || self.cmd.operand_index >= self.cmd.operand_count {
                return Err(format!(
                    "VPro {name} parser is at word {} of {}",
                    self.cmd.operand_index, self.cmd.operand_count
                ));
            }
            Ok(())
        };
        match self.cmd.state {
            ODSY_CMD_IDLE => {}
            ODSY_CMD_OPERANDS => {
                active("operand", None)?;
                if self.cmd.operand_count > ODSY_CMD_OPERANDS_MAX {
                    return Err(format!(
                        "VPro operand parser has {} words, maximum is {ODSY_CMD_OPERANDS_MAX}",
                        self.cmd.operand_count
                    ));
                }
            }
            ODSY_CMD_COPY_RECT => {
                if self.cmd.operand_index >= hw_cmd::COPY_RECT_WORDS {
                    return Err(format!(
                        "VPro copy parser is at word {}, maximum is {}",
                        self.cmd.operand_index,
                        hw_cmd::COPY_RECT_WORDS - 1
                    ));
                }
            }
            ODSY_CMD_PATTERN_LOAD => {
                active("pattern", Some(pattern::WORDS))?;
                if !matches!(self.stream.pattern_load_offset, 0 | pattern::WORDS) {
                    return Err(format!(
                        "VPro pattern load offset {} is invalid",
                        self.stream.pattern_load_offset
                    ));
                }
            }
            ODSY_CMD_IMAGE_BOX_LOAD => active("image box", Some(10))?,
            ODSY_CMD_IMAGE_BURST => active("image burst", None)?,
            ODSY_CMD_MATRIX_LOAD => active("matrix", Some(gl_cmd::MATRIX_FLOATS))?,
            ODSY_CMD_GL_RECT => active("rectangle", Some(gl_cmd::RECT_FLOATS))?,
            ODSY_CMD_SKIP => active("skip", None)?,
            state => return Err(format!("VPro command parser state {state} is invalid")),
        }
        if self.win.clip_kept > ODSY_CLIP_RECTS {
            return Err(format!(
                "VPro window keeps too many clip rectangles: {}",
                self.win.clip_kept
            ));
        }
        if self.prim.open_held > self.prim.open_vertex.len() as u32 {
            return Err(format!(
                "VPro open primitive holds too many vertices: {}",
                self.prim.open_held
            ));
        }
        if self.prim.restart_absorb > self.prim.restart_total || self.prim.restart_total > 3 {
            return Err(format!(
                "VPro primitive restart has {} of {} vertices left",
                self.prim.restart_absorb, self.prim.restart_total
            ));
        }
        if self.image.nbytes >= self.image.pixel.len() as u32 {
            return Err(format!(
                "VPro image parser holds too many bytes: {}",
                self.image.nbytes
            ));
        }
        if self.image.group_len != 0 && self.image.group_painted > self.image.group_len {
            return Err(format!(
                "VPro image group painted {} of {} pixels",
                self.image.group_painted, self.image.group_len
            ));
        }
        let expected_marks = ODSY_MAX_WIDTH as usize * ODSY_MAX_HEIGHT as usize;
        if self.stream.poly_marks.len() != expected_marks {
            return Err(format!(
                "VPro polygon marks have {} entries, expected {expected_marks}",
                self.stream.poly_marks.len()
            ));
        }
        if self.stream.poly_row_lo > ODSY_MAX_HEIGHT
            || self.stream.poly_row_hi > ODSY_MAX_HEIGHT
            || self.stream.poly_col_lo > ODSY_MAX_WIDTH
        {
            return Err(format!(
                "VPro polygon bounds ({}, {}) from column {} exceed {}x{}",
                self.stream.poly_row_lo,
                self.stream.poly_row_hi,
                self.stream.poly_col_lo,
                ODSY_MAX_WIDTH,
                ODSY_MAX_HEIGHT
            ));
        }
        let polygon_floats = (self.assembly.polygon.count as usize)
            .checked_mul(vtx::FLOATS)
            .ok_or("VPro polygon vertex count overflows")?;
        if polygon_floats > self.assembly.polygon.vertices.len()
            || self.assembly.polygon.vertices.len() % vtx::FLOATS != 0
        {
            return Err(format!(
                "VPro polygon buffer has {} floats for {} vertices",
                self.assembly.polygon.vertices.len(),
                self.assembly.polygon.count
            ));
        }
        if self.assembly.nheld > super::assembly::HELD_VERTICES {
            return Err(format!(
                "VPro assembly holds too many vertices: {}",
                self.assembly.nheld
            ));
        }
        match (&board.nic_bus, &self.nic) {
            (Some(bus), Some(nic)) => bus.validate_state(&nic.clone().into_toml())?,
            (None, None) => {}
            _ => return Err("VPro snapshot 1-Wire configuration does not match the board".into()),
        }
        Ok(())
    }
}

impl Board {
    pub(super) fn restore_snapshot(&mut self, mut snapshot: BoardSnapshot) -> Result<(), String> {
        // Marks from a board that stopped at 2048x2048: the same rows,
        // each moved to its place in the wider plane.
        let marks = &mut snapshot.stream.poly_marks;
        let (wide, tall) = (ODSY_MAX_WIDTH as usize, ODSY_MAX_HEIGHT as usize);
        if marks.len() == ODSY_OLD_MARK_WIDTH * ODSY_OLD_MARK_WIDTH && marks.len() != wide * tall {
            let mut laid = vec![0u8; wide * tall];
            for (row, old) in marks.chunks_exact(ODSY_OLD_MARK_WIDTH).take(tall).enumerate() {
                let n = ODSY_OLD_MARK_WIDTH.min(wide);
                laid[row * wide..row * wide + n].copy_from_slice(&old[..n]);
            }
            *marks = laid;
        }
        snapshot.validate(self)?;
        let geom = snapshot.geom.into_geometry()?;
        let (slot_tex, slot_dirty) = super::pipe::slot::Slots::decode_snapshot(&snapshot.slots)?;
        if let (Some(bus), Some(nic)) = (&mut self.nic_bus, snapshot.nic) {
            bus.load_state(&nic.into_toml())?;
        }
        self.widget = snapshot.widget;
        self.draw_mask = snapshot.draw_mask;
        self.draw_word = snapshot.draw_word;
        self.read_word = snapshot.read_word;
        self.dest_base = snapshot.dest_base;
        self.pixel_mode = snapshot.pixel_mode;
        self.pixel_map_lut = snapshot.pixel_map_lut;
        self.slots.apply_snapshot(slot_tex, slot_dirty);
        self.tex = snapshot.tex;
        self.dma_seq = snapshot.dma_seq;
        self.query = snapshot.query;
        self.cmd = snapshot.cmd;
        self.win = snapshot.win;
        self.stream = snapshot.stream;
        self.assembly = snapshot.assembly;
        self.prim = snapshot.prim;
        self.gl_matrix_slot = snapshot.gl_matrix_slot;
        self.gl_matrix = snapshot.gl_matrix;
        self.gl_texture_matrix = snapshot.gl_texture_matrix;
        self.gl_rect = snapshot.gl_rect;
        self.gl_depth_func = snapshot.gl_depth_func;
        self.gl_write_mask = snapshot.gl_write_mask;
        self.alpha_word = snapshot.alpha_word;
        self.stencil_word = snapshot.stencil_word;
        self.logic_op_word = snapshot.logic_op_word;
        self.polygon_mode_word = snapshot.polygon_mode_word;
        self.polygon_offset_word = snapshot.polygon_offset_word;
        self.line_point_words = snapshot.line_point_words;
        self.gl_combined = snapshot.gl_combined;
        self.gl_block16 = snapshot.gl_block16;
        self.gl_clip_box = snapshot.gl_clip_box;
        self.gl_fog = snapshot.gl_fog;
        self.geom = geom;
        self.gl_color_index = snapshot.gl_color_index;
        self.gl_color_is_index = snapshot.gl_color_is_index;
        self.colour_mode = snapshot.colour_mode;
        self.dest_buffer_word = snapshot.dest_buffer_word;
        self.plane_write_mask = snapshot.plane_write_mask;
        self.const_colour = snapshot.const_colour;
        self.blend_word = snapshot.blend_word;
        self.image = snapshot.image.into_image();
        self.gl_light_scratch = None;
        self.dest_cache.set(None);
        self.read_strips = Default::default();
        self.slot_cache.set(None);
        self.fifo.set_threshold_6b2(self.widget.fifo_setup[2]);
        if self.image.active {
            self.image_box_loaded();
        }
        Ok(())
    }
}

#[cfg(test)]
mod wide_plane_tests {
    use super::*;

    /// Polygon marks saved by a board that stopped at 2048x2048 restore
    /// into the wider plane with every mark at its row and column.
    #[test]
    fn marks_from_a_2048_wide_board_restore_in_place() {
        let vpro = crate::tests::octane_board(11, "v12", crate::gfx_display::RasterUnit::Cpu).expect("VPro board");
        vpro.state.with_stopped_board(|board| {
            let mut snapshot = BoardSnapshot::capture(board).expect("capture");
            let mut old = vec![0u8; ODSY_OLD_MARK_WIDTH * ODSY_OLD_MARK_WIDTH];
            old[3 * ODSY_OLD_MARK_WIDTH + 5] = 1;
            old[2047 * ODSY_OLD_MARK_WIDTH + 2047] = 1;
            snapshot.stream.poly_marks = old;
            board.restore_snapshot(snapshot).expect("restore");
            let wide = ODSY_MAX_WIDTH as usize;
            let marks = &board.stream.poly_marks;
            assert_eq!(marks.len(), wide * ODSY_MAX_HEIGHT as usize);
            assert_eq!(marks[3 * wide + 5], 1);
            assert_eq!(marks[2047 * wide + 2047], 1);
            assert_eq!(marks.iter().map(|&m| m as usize).sum::<usize>(), 2);
        });
    }
}
