#[cfg(target_os = "horizon")]
mod downscale;

#[cfg(target_os = "horizon")]
mod memory;

#[cfg(target_os = "horizon")]
mod keys;

#[cfg(target_os = "horizon")]
mod texture_pixels;

// By default libctru gives up to 32 MiB to the linear heap (GPU/audio), which
// leaves Ruffle under 30 MiB on an Old 3DS. Reserve less so Rust gets the rest.
#[cfg(target_os = "horizon")]
#[used]
#[unsafe(no_mangle)]
pub static mut __ctru_linear_heap_size: u32 = 9 * 1024 * 1024;

#[cfg(target_os = "horizon")]
mod gpu_commands;

#[cfg(target_os = "horizon")]
mod pointer_input;

#[cfg(target_os = "horizon")]
mod audio;

#[cfg(target_os = "horizon")]
mod app;

#[cfg(target_os = "horizon")]
mod renderer;

#[cfg(target_os = "horizon")]
mod ui_text;

#[cfg(target_os = "horizon")]
fn main() {
    app::run();
}

#[cfg(not(target_os = "horizon"))]
fn main() {
    eprintln!("ruffle_3ds can only be built for armv6k-nintendo-3ds");
}
