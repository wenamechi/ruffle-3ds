//! Bitmap downscaling to save RAM: the top screen is only 400x240.

/// Stored size for a bitmap of logical size `w` x `h`.
/// Small images are kept; larger ones are scaled to 60% (roughly the stage to
/// screen ratio) and never exceed `max_side`.
pub fn target_size(w: u32, h: u32, max_side: u32) -> (u32, u32) {
    let longest = w.max(h);
    if longest <= 128 {
        return (w, h);
    }
    let scale = (max_side as f32 / longest as f32).min(0.6);
    let fit = |v: u32| ((v as f32 * scale).round() as u32).clamp(1, v.max(1));
    (fit(w), fit(h))
}

/// Box-filter `src` (RGB or premultiplied RGBA, `channels` = 3 or 4) into a new
/// `dw` x `dh` RGBA buffer. Reads the source directly so no full-size RGBA copy
/// is made. Returns `None` if the input is too short or memory runs out.
pub fn to_rgba(src: &[u8], channels: usize, w: u32, h: u32, dw: u32, dh: u32) -> Option<Vec<u8>> {
    let (w, h, dw, dh) = (w as usize, h as usize, dw as usize, dh as usize);
    if src.len() < w.checked_mul(h)?.checked_mul(channels)? || dw > w || dh > h {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(dw.checked_mul(dh)?.checked_mul(4)?).ok()?;
    for y in 0..dh {
        let (y0, y1) = (y * h / dh, ((y + 1) * h / dh).max(y * h / dh + 1));
        for x in 0..dw {
            let (x0, x1) = (x * w / dw, ((x + 1) * w / dw).max(x * w / dw + 1));
            let mut sum = [0u32; 4];
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let p = &src[(sy * w + sx) * channels..][..channels];
                    for c in 0..3 {
                        sum[c] += u32::from(p[c]);
                    }
                    sum[3] += if channels == 4 { u32::from(p[3]) } else { 255 };
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as u32;
            out.extend(sum.map(|v| (v / n) as u8));
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(target_size(100, 50, 512), (100, 50));
        assert_eq!(target_size(2200, 1600, 512), (512, 372));
        assert_eq!(target_size(550, 400, 512), (330, 240));
    }

    #[test]
    fn averages_and_adds_alpha() {
        let rgb = [0, 0, 0, 200, 100, 50];
        assert_eq!(to_rgba(&rgb, 3, 2, 1, 1, 1).unwrap(), [100, 50, 25, 255]);
    }
}
