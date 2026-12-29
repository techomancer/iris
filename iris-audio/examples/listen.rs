//! Lists the host's sound inputs, or shows the level of one for a few seconds:
//! `cargo run --example listen [NAME | default]`.

use iris_audio::{Audio, BackendChoice, InputConfig, input_devices};
use std::time::Duration;

fn main() -> Result<(), iris_audio::Error> {
    let Some(name) = std::env::args().nth(1) else {
        input_devices().iter().for_each(|d| println!("{d}"));
        return Ok(());
    };
    let device = (name != "default").then_some(name);
    let mut input = Audio::new(BackendChoice::Default)?.open_input(InputConfig { device, rate: 44100, ..Default::default() })?;
    let mut block = [0f32; 2 * 441];
    for _ in 0..5 {
        let (mut loudest, mut real) = (0f32, 0);
        for _ in 0..100 {
            std::thread::sleep(Duration::from_millis(10));
            real += input.read(&mut block);
            loudest = block.iter().fold(loudest, |m, s| m.max(s.abs()));
        }
        println!("{}: {real} frames in a second, peak {loudest:.4}, dropped {}", input.device(), input.dropped());
    }
    Ok(())
}
