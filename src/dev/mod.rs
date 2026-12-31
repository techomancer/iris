//! Emulated hardware. Each graphics board has a directory (GR2 `gr2`,
//! Newport `ng1`, IMPACT `mgras`, VPro `odyssey`, InfiniteReality `kona`,
//! the O2's CRIME and GBE `crime`).
//! A device too large for one file has one too, its module beside it or
//! inside (`ioc3`, `virtio`, `nvme`, `bcm5701`, `bedrock`, `xbridge`, the
//! QLogic adapters and others); the rest sit here as single files.

pub mod aic7880;
pub mod audio_dump;
// The O2's CRIME (CPU interface, memory, rendering engine) and GBE live in
// `crime/`; their old module paths stay valid.
pub use crime::{gfx as o2gfx, mem as crime_mem, trace as o2gfx_trace, ust as mace_ust};
pub use iris_base::gl;
pub use iris_gr2 as gr2;
pub mod mec;
pub mod mace;
pub mod mace_audio;
pub mod mace_isa;
pub mod mace_vchan;
pub mod mace_video;
pub use iris_crime as crime;
pub mod battery_clock;
pub mod ds1685;
pub mod eisa;
pub mod ds1687;
pub mod ds1744;
pub mod heart;
pub mod heart_mem;
pub mod ioc3;
pub mod ioc_serial_dma;
pub mod ioc3_kbc;
pub mod ioc4;
pub mod mii;
pub mod isp1040;
pub mod isp2200;
pub mod mace_id;
pub mod mace_pci;
pub mod mace_ps2;
pub mod mace_sdma;
pub mod mace_uart;
pub mod nvme;
pub mod ns16550;
pub mod qlogic_ring;
pub mod ice1724;
pub mod rad1;
pub use iris_mgras as mgras;
pub use iris_odyssey as odyssey;
pub use iris_kona as kona;
pub use iris_ng1 as ng1;
pub mod serial_dev;
pub mod serial_host;
pub mod serial_log;
pub mod serial_map;
pub mod sflash;
pub mod xbow;
pub mod bridge;
pub mod xio_pci;
pub mod divo;
pub mod evo;
pub use iris_base::w1;

pub mod camera;
pub mod cdmc;
pub mod daynaport;
pub mod ds1x86;
pub mod eeprom_93c56;
pub mod elsc;
pub mod elsc_nvram;
pub mod hal2;
pub mod host_pcm;
pub mod hpc3;
pub mod i2c;
pub mod ioc;
pub mod mc;
pub mod mc_vdma;
pub use iris_mem::mem;
pub mod o2000_module;
pub mod pcf8584;
pub mod pit8254;
pub mod embedded_prom;
pub mod prom;
pub mod ps2;
pub mod saa7191;
pub mod seeq8003;
pub mod sgi_nvram;
pub mod testdev;
#[cfg_attr(any(target_os = "ios", target_os = "android"), path = "ultra64_none.rs")]
pub mod ultra64;
pub mod video_board;
pub mod vino;
pub mod virtio;
pub mod wd33c93a;
pub mod z85c30;
pub mod baseio_flash;
pub mod node_flash;
#[macro_use]
mod reg_defs;
pub mod hub;
pub mod pi_gfx;
pub mod dp83840;
pub mod bedrock;
pub mod bedrock_flash;
pub mod bcm5701;
pub mod dp83843;
pub mod ics1890;
pub mod isp12160;
pub mod l1;
pub mod ohci;
pub mod pic;
pub mod pxbow;
pub mod prom_image;
pub mod timekeeper;
pub mod widths;
pub mod xbridge;
#[cfg(test)]
mod xtalk_test_doubles;
