//! Surface: colour textures baked from a material's pattern.
//!
//! Patterns are drawn in UV space using the sweep layout in
//! [`crate::geometry::uv`], so a band is a band on every sweep.

use crate::file::{Material, Pattern};
use crate::geometry::uv;

/// Width and height of baked colour textures, in pixels.
pub const TEXTURE_SIZE: u32 = 1024;
/// Samples per pixel row when anti-aliasing band edges.
const ROW_SAMPLES: usize = 8;

pub fn to_linear(c: u8) -> f64 {
    let c = c as f64 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

pub fn to_srgb(l: f64) -> u8 {
    let c = if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
    (c.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Mixes two sRGB colours in linear light; `a` = 0 gives `x`, 1 gives `y`.
fn mix(x: [u8; 3], y: [u8; 3], a: f64) -> [u8; 3] {
    if a <= 0.0 {
        return x;
    }
    if a >= 1.0 {
        return y;
    }
    [0, 1, 2].map(|i| to_srgb(to_linear(x[i]) * (1.0 - a) + to_linear(y[i]) * a))
}

/// How much of the pixel row starting at `v0` (height `dv`) is band colour.
fn band_cover(v0: f64, dv: f64, count: u32, width: f64) -> f64 {
    let mut hits = 0;
    for k in 0..ROW_SAMPLES {
        let v = v0 + dv * (k as f64 + 0.5) / ROW_SAMPLES as f64;
        if v < uv::SIDE_V0 {
            continue; // cap strip: base colour
        }
        let t = (v - uv::SIDE_V0) / (1.0 - uv::SIDE_V0);
        // Band k is centred halfway through repeat k.
        let phase = (t * count as f64).fract();
        if (phase - 0.5).abs() < width / 2.0 {
            hits += 1;
        }
    }
    hits as f64 / ROW_SAMPLES as f64
}

/// sRGB RGB8 pixels of the material's colour texture, top row first
/// (V = 0 at the top, as glTF expects). `None` when it has no pattern.
pub fn base_color_pixels(m: &Material) -> Option<Vec<u8>> {
    let Pattern::Bands {
        color_srgb,
        count,
        width,
    } = m.pattern?;
    let size = TEXTURE_SIZE as usize;
    let dv = 1.0 / size as f64;
    let mut px = Vec::with_capacity(size * size * 3);
    for y in 0..size {
        let rgb = mix(m.base_srgb, color_srgb, band_cover(y as f64 * dv, dv, count, width));
        for _ in 0..size {
            px.extend(rgb);
        }
    }
    Some(px)
}

/// Encodes square RGB8 pixels as PNG.
pub fn encode_png(pixels: &[u8], size: u32) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, size, size);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::High);
        let mut writer = encoder.write_header().expect("writing PNG to memory cannot fail");
        writer
            .write_image_data(pixels)
            .expect("pixel buffer matches the PNG size");
        writer.finish().expect("writing PNG to memory cannot fail");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn material(pattern: Option<Pattern>) -> Material {
        Material {
            name: "m".into(),
            base_srgb: [10, 20, 30],
            roughness: 0.5,
            metallic: 0.0,
            pattern,
            detail: None,
            wear: 0.0,
            emissive: None,
        }
    }

    #[test]
    fn no_pattern_no_texture() {
        assert!(base_color_pixels(&material(None)).is_none());
    }

    #[test]
    fn bands_alternate_along_v() {
        let m = material(Some(Pattern::Bands {
            color_srgb: [200, 180, 60],
            count: 4,
            width: 0.5,
        }));
        let px = base_color_pixels(&m).unwrap();
        let size = TEXTURE_SIZE as usize;
        assert_eq!(px.len(), size * size * 3);
        let row = |v: f64| {
            let y = (v * size as f64) as usize;
            [px[y * size * 3], px[y * size * 3 + 1], px[y * size * 3 + 2]]
        };
        // Cap strip is base colour.
        assert_eq!(row(0.1), [10, 20, 30]);
        // Repeat 0 spans t 0..0.25; its band sits in the middle.
        let v_of = |t: f64| uv::SIDE_V0 + (1.0 - uv::SIDE_V0) * t;
        assert_eq!(row(v_of(0.125)), [200, 180, 60]);
        assert_eq!(row(v_of(0.01)), [10, 20, 30]);
    }

    #[test]
    fn png_is_deterministic_and_valid() {
        let m = material(Some(Pattern::Bands {
            color_srgb: [200, 180, 60],
            count: 12,
            width: 0.3,
        }));
        let px = base_color_pixels(&m).unwrap();
        let a = encode_png(&px, TEXTURE_SIZE);
        let b = encode_png(&px, TEXTURE_SIZE);
        assert_eq!(a, b);
        assert_eq!(&a[..8], b"\x89PNG\r\n\x1a\n");
    }
}
