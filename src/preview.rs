//! The preview: contact sheets of a built character, drawn on the CPU.
//!
//! The first sheet shows the character as it was exported (in its saved
//! pose) from the front, the side, the back and three-quarters, with a
//! close-up of the face and one of a hand. The second shows the bend
//! test's poses where they stretch the skin most, and the face rig's
//! expressions.
//!
//! Drawing is a plain rasterizer: each triangle as an engine draws the GLB
//! (positions skinned by linear blending, the material's colour times its
//! texture times the baked vertex colour, the normal map, occlusion,
//! roughness and metal), with back faces culled, so a part built inside
//! out shows as a hole. Two samples a pixel each way, fixed lights, no
//! threads: the same file always gives the same image.

use std::collections::BTreeSet;

use glam::{DMat4, DQuat, DVec2, DVec3};

use crate::file::Character;
use crate::{BuiltPart, Scene};

/// A contact sheet tile, in pixels.
const SHEET_TILE: [u32; 2] = [560, 700];
/// A pose sheet tile.
const POSE_TILE: [u32; 2] = [400, 480];
/// Tiles a row on the pose sheet.
const POSE_COLUMNS: usize = 6;
/// Bend-test joints shown, worst first.
const BEND_TILES: usize = 12;
/// Samples a pixel along each axis.
const SAMPLES: u32 = 2;
/// Vertical field of view: tan of half of it (about 30 degrees).
const TAN_HALF_FOV: f64 = 0.267_949_192;
/// A framed subject fills this share of the tile's half-width or height.
const FILL: f64 = 0.86;

/// An image, RGB8, rows from the top.
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl Image {
    fn new(width: u32, height: u32) -> Self {
        Image {
            width,
            height,
            rgb: vec![0; (width * height * 3) as usize],
        }
    }

    fn put(&mut self, x: u32, y: u32, c: [u8; 3]) {
        if x < self.width && y < self.height {
            let i = ((y * self.width + x) * 3) as usize;
            self.rgb[i..i + 3].copy_from_slice(&c);
        }
    }

    fn blit(&mut self, tile: &Image, x0: u32, y0: u32) {
        for y in 0..tile.height {
            for x in 0..tile.width {
                let i = ((y * tile.width + x) * 3) as usize;
                self.put(x0 + x, y0 + y, [tile.rgb[i], tile.rgb[i + 1], tile.rgb[i + 2]]);
            }
        }
    }

    /// PNG bytes; the same image always gives the same bytes.
    /// A black image, to paste others into.
    pub fn blank(width: u32, height: u32) -> Self {
        Image::new(width, height)
    }

    /// Copies `other` in with its top left corner at `x`, `y`.
    pub fn paste(&mut self, other: &Image, x: u32, y: u32) {
        self.blit(other, x, y);
    }

    pub fn png(&self) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, self.width, self.height);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_compression(png::Compression::Balanced);
            let mut writer = encoder.write_header().expect("PNG header");
            writer.write_image_data(&self.rgb).expect("PNG data");
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Text: a 5 by 7 bitmap font, capitals, digits and a few marks.

fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        ' ' => [0; 7],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '_' => [0, 0, 0, 0, 0, 0, 0x1F],
        '-' => [0, 0, 0, 0x1F, 0, 0, 0],
        '+' => [0, 0x04, 0x04, 0x1F, 0x04, 0x04, 0],
        '.' => [0, 0, 0, 0, 0, 0x0C, 0x0C],
        ':' => [0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '=' => [0, 0, 0x1F, 0, 0x1F, 0, 0],
        _ => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
    }
}

/// Writes `text` at the tile's top left on a dark band, `scale` pixels a
/// font dot.
fn label(img: &mut Image, text: &str, scale: u32) {
    let chars: Vec<char> = text.chars().collect();
    let (w, h) = ((chars.len() as u32 * 6 + 3) * scale, 10 * scale);
    for y in 0..h.min(img.height) {
        for x in 0..w.min(img.width) {
            let i = ((y * img.width + x) * 3) as usize;
            for c in 0..3 {
                img.rgb[i + c] = (u32::from(img.rgb[i + c]) * 2 / 7) as u8;
            }
        }
    }
    for (k, &c) in chars.iter().enumerate() {
        let g = glyph(c);
        for (row, bits) in g.iter().enumerate() {
            for col in 0..5u32 {
                if bits & (0x10 >> col) != 0 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let x = (2 + k as u32 * 6 + col) * scale + dx;
                            let y = (2 + row as u32 + 1) * scale + dy - scale;
                            img.put(x, y, [235, 235, 235]);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Textures and materials.

/// An RGB8 texture, sampled bilinearly with clamped edges.
struct Texture {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

impl Texture {
    fn square(rgb: Vec<u8>, size: u32) -> Self {
        Texture {
            width: size,
            height: size,
            rgb,
        }
    }

    /// Raw values 0 to 1 at `uv` (glTF: 0,0 is the image's top left).
    fn sample(&self, uv: DVec2) -> DVec3 {
        let x = (uv.x * f64::from(self.width) - 0.5).clamp(0.0, f64::from(self.width - 1));
        let y = (uv.y * f64::from(self.height) - 0.5).clamp(0.0, f64::from(self.height - 1));
        let (x0, y0) = (x.floor() as u32, y.floor() as u32);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let (fx, fy) = (x - f64::from(x0), y - f64::from(y0));
        let at = |x: u32, y: u32| {
            let i = ((y * self.width + x) * 3) as usize;
            DVec3::new(f64::from(self.rgb[i]), f64::from(self.rgb[i + 1]), f64::from(self.rgb[i + 2])) / 255.0
        };
        let top = at(x0, y0).lerp(at(x1, y0), fx);
        let bottom = at(x0, y1).lerp(at(x1, y1), fx);
        top.lerp(bottom, fy)
    }
}

fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn srgb(c: [u8; 3]) -> DVec3 {
    DVec3::new(srgb_to_linear(f64::from(c[0]) / 255.0), srgb_to_linear(f64::from(c[1]) / 255.0), srgb_to_linear(f64::from(c[2]) / 255.0))
}

/// How one material is drawn, as the exported GLB describes it.
#[derive(Clone, Copy)]
struct Look {
    base: DVec3,
    metallic: f64,
    roughness: f64,
    emissive: DVec3,
    color: Option<usize>,
    orm: Option<usize>,
    normal: Option<usize>,
    glow: Option<usize>,
}

fn looks(scene: &Scene, textures: &mut Vec<Texture>) -> Vec<Look> {
    let ch = &scene.character;
    match &scene.maps {
        Some(maps) => {
            let at = |textures: &mut Vec<Texture>, rgb: &Vec<u8>, size: u32| {
                textures.push(Texture::square(rgb.clone(), size));
                textures.len() - 1
            };
            let color = at(textures, &maps.color, maps.size);
            let orm = at(textures, &maps.orm, maps.size);
            let normal = at(textures, &maps.normal, maps.size);
            let glow = maps.emissive.as_ref().map(|e| at(textures, e, maps.size));
            let eye = maps.eye.as_ref().map(|e| at(textures, e, crate::texture::EYE_SIZE));
            ch.materials
                .iter()
                .enumerate()
                .map(|(mi, m)| match eye.filter(|_| maps.eye_materials.contains(&mi)) {
                    Some(eye) => Look {
                        base: srgb(m.base_srgb),
                        metallic: m.metallic,
                        roughness: m.roughness,
                        emissive: m.emissive.map_or(DVec3::ZERO, srgb),
                        color: Some(eye),
                        orm: None,
                        normal: None,
                        glow: None,
                    },
                    None => Look {
                        base: DVec3::ONE,
                        metallic: 1.0,
                        roughness: 1.0,
                        emissive: if m.emissive.is_some() { DVec3::ONE } else { DVec3::ZERO },
                        color: Some(color),
                        orm: Some(orm),
                        normal: Some(normal),
                        glow: glow.filter(|_| m.emissive.is_some()),
                    },
                })
                .collect()
        }
        None => ch
            .materials
            .iter()
            .enumerate()
            .map(|(mi, m)| {
                let used = scene.parts.iter().any(|p| p.material == mi);
                let pattern = used.then(|| crate::surface::base_color_pixels(m)).flatten();
                let (base, color) = match pattern {
                    Some(px) => {
                        textures.push(Texture::square(px, crate::surface::TEXTURE_SIZE));
                        (DVec3::ONE, Some(textures.len() - 1))
                    }
                    None => (srgb(m.base_srgb), None),
                };
                Look {
                    base,
                    metallic: m.metallic,
                    roughness: m.roughness,
                    emissive: DVec3::ZERO,
                    color,
                    orm: None,
                    normal: None,
                    glow: None,
                }
            })
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// A posed character, ready to draw.

struct Posed {
    positions: Vec<DVec3>,
    normals: Vec<DVec3>,
    tangents: Vec<[f64; 4]>,
    uvs: Vec<DVec2>,
    colors: Vec<DVec3>,
    /// Corners, and each triangle's material.
    triangles: Vec<[u32; 3]>,
    material: Vec<u32>,
}

/// Skins every part with `m` (one matrix per joint), as engines skin the
/// GLB.
fn pose(parts: &[BuiltPart], m: &[DMat4]) -> Posed {
    let mut out = Posed {
        positions: Vec::new(),
        normals: Vec::new(),
        tangents: Vec::new(),
        uvs: Vec::new(),
        colors: Vec::new(),
        triangles: Vec::new(),
        material: Vec::new(),
    };
    for p in parts {
        let base = out.positions.len() as u32;
        for v in 0..p.positions.len() {
            let inf = &p.influences[v];
            let mut blend = DMat4::ZERO;
            for k in 0..4 {
                if inf.weights[k] > 0.0 {
                    blend += m[inf.joints[k] as usize] * f64::from(inf.weights[k]);
                }
            }
            out.positions.push(blend.transform_point3(p.positions[v]));
            out.normals.push(blend.transform_vector3(p.normals[v]).normalize_or(DVec3::Y));
            out.tangents.push(match p.tangents.get(v) {
                Some(t) => {
                    let d = blend.transform_vector3(DVec3::new(t[0], t[1], t[2])).normalize_or(DVec3::X);
                    [d.x, d.y, d.z, t[3]]
                }
                None => [0.0; 4],
            });
            out.uvs.push(p.uvs.get(v).copied().unwrap_or(DVec2::ZERO));
            out.colors.push(p.colors.get(v).copied().unwrap_or(DVec3::ONE));
        }
        for t in &p.triangles {
            out.triangles.push(t.map(|i| i + base));
            out.material.push(p.material as u32);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Cameras.

#[derive(Clone, Copy)]
struct Camera {
    eye: DVec3,
    forward: DVec3,
    right: DVec3,
    up: DVec3,
    /// Width over height.
    aspect: f64,
}

impl Camera {
    fn looking(eye: DVec3, forward: DVec3, aspect: f64) -> Self {
        let forward = forward.normalize();
        let side = if forward.y.abs() > 0.98 { DVec3::Z } else { DVec3::Y };
        let right = forward.cross(side).normalize();
        let up = right.cross(forward);
        Camera {
            eye,
            forward,
            right,
            up,
            aspect,
        }
    }

    /// Fits `points` into the view seen from direction `toward` (from the
    /// subject to the camera), centred, at [`FILL`].
    fn framing(points: &[DVec3], toward: DVec3, aspect: f64) -> Self {
        let mut cam = Camera::looking(DVec3::ZERO, -toward, aspect);
        if points.is_empty() {
            cam.eye = toward * 3.0;
            return cam;
        }
        let (lo, hi) = points.iter().fold((DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)), |(a, b), p| (a.min(*p), b.max(*p)));
        let mut target = 0.5 * (lo + hi);
        let (tx, ty) = (TAN_HALF_FOV * aspect * FILL, TAN_HALF_FOV * FILL);
        let mut distance = 1.0;
        for _ in 0..3 {
            distance = points
                .iter()
                .map(|p| {
                    let r = *p - target;
                    let (x, y, z) = (r.dot(cam.right), r.dot(cam.up), r.dot(cam.forward));
                    (x.abs() / tx).max(y.abs() / ty) - z
                })
                .fold(1e-3, f64::max);
            // Centre what the camera sees.
            let (mut sx, mut sy) = ((f64::INFINITY, f64::NEG_INFINITY), (f64::INFINITY, f64::NEG_INFINITY));
            for p in points {
                let r = *p - target;
                let depth = distance + r.dot(cam.forward);
                let (x, y) = (r.dot(cam.right) / depth, r.dot(cam.up) / depth);
                sx = (sx.0.min(x), sx.1.max(x));
                sy = (sy.0.min(y), sy.1.max(y));
            }
            target += cam.right * (0.5 * (sx.0 + sx.1) * distance) + cam.up * (0.5 * (sy.0 + sy.1) * distance);
        }
        cam.eye = target - cam.forward * distance;
        cam
    }

    /// Screen position (pixels, y up) and depth along the view of `p`.
    fn project(&self, p: DVec3, w: f64, h: f64) -> Option<(DVec2, f64)> {
        let r = p - self.eye;
        let z = r.dot(self.forward);
        if z < 1e-4 {
            return None;
        }
        let x = r.dot(self.right) / (z * TAN_HALF_FOV * self.aspect);
        let y = r.dot(self.up) / (z * TAN_HALF_FOV);
        Some((DVec2::new((x * 0.5 + 0.5) * w, (y * 0.5 + 0.5) * h), z))
    }

    /// The direction through a screen position (pixels, y up).
    fn ray(&self, s: DVec2, w: f64, h: f64) -> DVec3 {
        let x = (s.x / w * 2.0 - 1.0) * TAN_HALF_FOV * self.aspect;
        let y = (s.y / h * 2.0 - 1.0) * TAN_HALF_FOV;
        (self.forward + self.right * x + self.up * y).normalize()
    }
}

// ---------------------------------------------------------------------------
// Drawing.

/// What a tile draws behind the character.
#[derive(Clone, Copy, PartialEq)]
enum Backdrop {
    /// A floor at this height under a plain sky.
    Floor(f64),
    Plain,
}

/// A close-up's subject, as a ball: triangles wholly between the camera
/// and the ball are not drawn, so an arm or a shoulder in front of a face
/// does not hide it. Everything beside and behind it is drawn.
#[derive(Clone, Copy)]
struct Focus {
    centre: DVec3,
    radius: f64,
}

impl Focus {
    /// Round `points`, this many times as far out as the farthest.
    fn round(points: &[DVec3], scale: f64) -> Option<Focus> {
        if points.is_empty() {
            return None;
        }
        let (lo, hi) = points.iter().fold((DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)), |(a, b), p| (a.min(*p), b.max(*p)));
        let centre = 0.5 * (lo + hi);
        let radius = points.iter().map(|p| p.distance(centre)).fold(0.0, f64::max) * scale;
        Some(Focus { centre, radius })
    }
}

struct Renderer {
    looks: Vec<Look>,
    textures: Vec<Texture>,
}

impl Renderer {
    fn new(scene: &Scene) -> Self {
        let mut textures = Vec::new();
        let looks = looks(scene, &mut textures);
        Renderer { looks, textures }
    }

    fn draw(&self, mesh: &Posed, cam: &Camera, size: [u32; 2], backdrop: Backdrop, focus: Option<Focus>) -> Image {
        let (w, h) = (size[0] * SAMPLES, size[1] * SAMPLES);
        let (wf, hf) = (f64::from(w), f64::from(h));
        let n = (w * h) as usize;
        let mut depth = vec![f64::INFINITY; n];
        let mut hit: Vec<(u32, f64, f64)> = vec![(u32::MAX, 0.0, 0.0); n];
        let screen: Vec<Option<(DVec2, f64)>> = mesh.positions.iter().map(|&p| cam.project(p, wf, hf)).collect();
        let near = focus.map(|f| (f.centre - cam.eye).dot(cam.forward) - f.radius);
        for (ti, t) in mesh.triangles.iter().enumerate() {
            if let Some(near) = near
                && t.iter().all(|&v| screen[v as usize].is_none_or(|s| s.1 < near))
            {
                continue;
            }
            let (Some(a), Some(b), Some(c)) = (screen[t[0] as usize], screen[t[1] as usize], screen[t[2] as usize]) else {
                continue;
            };
            let area = (b.0 - a.0).perp_dot(c.0 - a.0);
            // Counter-clockwise on screen (y up) is the front; back faces
            // and slivers are not drawn.
            if area <= 1e-12 {
                continue;
            }
            let lo = a.0.min(b.0).min(c.0);
            let hi = a.0.max(b.0).max(c.0);
            let (x0, x1) = ((lo.x - 0.5).ceil().max(0.0) as u32, ((hi.x - 0.5).floor().min(wf - 1.0)) as i64);
            let (y0, y1) = ((lo.y - 0.5).ceil().max(0.0) as u32, ((hi.y - 0.5).floor().min(hf - 1.0)) as i64);
            if x1 < i64::from(x0) || y1 < i64::from(y0) {
                continue;
            }
            let inv = 1.0 / area;
            let (ia, ib, ic) = (1.0 / a.1, 1.0 / b.1, 1.0 / c.1);
            for sy in y0..=y1 as u32 {
                for sx in x0..=x1 as u32 {
                    let p = DVec2::new(f64::from(sx) + 0.5, f64::from(sy) + 0.5);
                    let w0 = (c.0 - b.0).perp_dot(p - b.0) * inv;
                    let w1 = (a.0 - c.0).perp_dot(p - c.0) * inv;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let q = w0 * ia + w1 * ib + w2 * ic;
                    let z = 1.0 / q;
                    // Rows from the top of the image.
                    let k = ((h - 1 - sy) * w + sx) as usize;
                    if z < depth[k] {
                        depth[k] = z;
                        hit[k] = (ti as u32, w0 * ia * z, w1 * ib * z);
                    }
                }
            }
        }
        // Shade each sample, then average the samples of each pixel.
        let mut out = Image::new(size[0], size[1]);
        let mut acc = vec![DVec3::ZERO; (size[0] * size[1]) as usize];
        for row in 0..h {
            for col in 0..w {
                let k = (row * w + col) as usize;
                let s = DVec2::new(f64::from(col) + 0.5, hf - (f64::from(row) + 0.5));
                let ray = cam.ray(s, wf, hf);
                let c = match hit[k] {
                    (u32::MAX, _, _) => background(cam, ray, backdrop, f64::from(row) / hf),
                    (ti, b0, b1) => self.shade(mesh, cam, ti as usize, [b0, b1, 1.0 - b0 - b1], ray),
                };
                acc[((row / SAMPLES) * size[0] + col / SAMPLES) as usize] += c;
            }
        }
        let per = f64::from(SAMPLES * SAMPLES);
        for (i, c) in acc.iter().enumerate() {
            let c = tone(*c / per);
            let px = [c.x, c.y, c.z].map(|v| (linear_to_srgb(v) * 255.0 + 0.5) as u8);
            out.rgb[i * 3..i * 3 + 3].copy_from_slice(&px);
        }
        out
    }

    fn shade(&self, mesh: &Posed, cam: &Camera, ti: usize, b: [f64; 3], ray: DVec3) -> DVec3 {
        let t = mesh.triangles[ti];
        let lerp3 = |v: &[DVec3]| v[t[0] as usize] * b[0] + v[t[1] as usize] * b[1] + v[t[2] as usize] * b[2];
        let p = lerp3(&mesh.positions);
        let mut n = lerp3(&mesh.normals).normalize_or(-ray);
        let uv = mesh.uvs[t[0] as usize] * b[0] + mesh.uvs[t[1] as usize] * b[1] + mesh.uvs[t[2] as usize] * b[2];
        let look = &self.looks[mesh.material[ti] as usize];
        let mut base = look.base * lerp3(&mesh.colors);
        if let Some(c) = look.color {
            base *= DVec3::from_array(self.textures[c].sample(uv).to_array().map(srgb_to_linear));
        }
        let (mut occlusion, mut roughness, mut metallic) = (1.0, look.roughness, look.metallic);
        if let Some(o) = look.orm {
            let orm = self.textures[o].sample(uv);
            occlusion = orm.x;
            roughness *= orm.y;
            metallic *= orm.z;
        }
        if let Some(nt) = look.normal {
            let tg: Vec<DVec3> = t.iter().map(|&v| {
                let q = mesh.tangents[v as usize];
                DVec3::new(q[0], q[1], q[2])
            }).collect();
            let tangent = tg[0] * b[0] + tg[1] * b[1] + tg[2] * b[2];
            let handed = mesh.tangents[t[0] as usize][3];
            let tangent = (tangent - n * tangent.dot(n)).normalize_or_zero();
            if tangent != DVec3::ZERO {
                let bitangent = n.cross(tangent) * if handed < 0.0 { -1.0 } else { 1.0 };
                let m = self.textures[nt].sample(uv) * 2.0 - DVec3::ONE;
                n = (tangent * m.x + bitangent * m.y + n * m.z).normalize_or(n);
            }
        }
        let mut emissive = look.emissive;
        if let Some(g) = look.glow {
            emissive *= DVec3::from_array(self.textures[g].sample(uv).to_array().map(srgb_to_linear));
        }
        let v = (cam.eye - p).normalize_or(-ray);
        // Lights fixed to the camera: a key from above left, a fill from
        // the right and a rim from behind.
        let toward = |x: f64, y: f64, z: f64| (cam.right * x + cam.up * y - cam.forward * z).normalize();
        let lights = [(toward(-0.5, 0.75, 0.55), 2.3), (toward(0.75, 0.15, 0.5), 0.65), (toward(0.1, 0.6, -0.8), 0.7)];
        let diffuse_color = base * (1.0 - metallic);
        let f0 = DVec3::splat(0.04).lerp(base, metallic);
        let a = (roughness * roughness).max(0.002);
        let shininess = (2.0 / (a * a) - 2.0).clamp(1.0, 2048.0);
        let mut light = DVec3::ZERO;
        for (l, intensity) in lights {
            let nl = n.dot(l).max(0.0);
            if nl <= 0.0 {
                continue;
            }
            let hv = (l + v).normalize_or(n);
            let spec = (shininess + 2.0) / 8.0 * n.dot(hv).max(0.0).powf(shininess);
            light += (diffuse_color + f0 * spec) * (nl * intensity);
        }
        // Sky above, ground below, for light from everywhere else.
        let sky = DVec3::new(0.36, 0.38, 0.43);
        let ground = DVec3::new(0.13, 0.12, 0.11);
        let ambient = ground.lerp(sky, 0.5 + 0.5 * n.y);
        let r = (n * (2.0 * n.dot(v)) - v).normalize_or(n);
        let env = ground.lerp(DVec3::new(0.75, 0.78, 0.85), (0.5 + 0.5 * r.y).clamp(0.0, 1.0));
        light += (diffuse_color * ambient + f0 * env * (1.0 - 0.7 * roughness)) * occlusion;
        light + emissive
    }
}

/// A soft shoulder over 0.8, so bright metal does not clip flat.
fn tone(c: DVec3) -> DVec3 {
    let f = |v: f64| if v < 0.8 { v } else { 0.8 + 0.2 * (1.0 - (-(v - 0.8) / 0.2).exp()) };
    DVec3::new(f(c.x), f(c.y), f(c.z))
}

fn background(cam: &Camera, ray: DVec3, backdrop: Backdrop, row: f64) -> DVec3 {
    let sky = DVec3::new(0.050, 0.056, 0.072).lerp(DVec3::new(0.020, 0.022, 0.030), row);
    match backdrop {
        Backdrop::Floor(y) if ray.y < -1e-6 && cam.eye.y > y => {
            let t = (y - cam.eye.y) / ray.y;
            let q = cam.eye + ray * t;
            // Lines every 10 cm, fading with distance.
            let line = |v: f64| {
                let f = (v * 10.0).rem_euclid(1.0);
                f.min(1.0 - f) < 0.012 * (1.0 + 0.4 * t)
            };
            let floor = if line(q.x) || line(q.z) { DVec3::new(0.11, 0.115, 0.13) } else { DVec3::new(0.065, 0.068, 0.078) };
            floor.lerp(sky, (t / 25.0).clamp(0.0, 1.0))
        }
        _ => sky,
    }
}

// ---------------------------------------------------------------------------
// What to frame.

fn skinning(ch: &Character) -> Vec<DMat4> {
    crate::pose::skinning(&ch.joints, &ch.pose)
}

/// Joints at or below `j`.
fn below(ch: &Character, j: usize) -> Vec<bool> {
    let mut out = vec![false; ch.joints.len()];
    for k in 0..ch.joints.len() {
        out[k] = k == j || ch.joints[k].parent.is_some_and(|p| out[p]);
    }
    out
}

/// Posed positions of vertices that follow `group` for at least half
/// their weight.
fn following(scene: &Scene, mesh: &Posed, group: &[bool]) -> Vec<DVec3> {
    let mut out = Vec::new();
    let mut v = 0;
    for p in &scene.parts {
        for inf in &p.influences {
            let w: f64 = (0..4).filter(|&k| group[inf.joints[k] as usize]).map(|k| f64::from(inf.weights[k])).sum();
            if w >= 0.5 {
                out.push(mesh.positions[v]);
            }
            v += 1;
        }
    }
    out
}

/// The points within 2.2 times the middle distance from their centre, so a
/// long feeler does not shrink a face; hair and ears stay.
fn trimmed(points: &[DVec3]) -> Vec<DVec3> {
    if points.len() < 40 {
        return points.to_vec();
    }
    let centre = points.iter().fold(DVec3::ZERO, |a, p| a + *p) / points.len() as f64;
    let mut d: Vec<f64> = points.iter().map(|p| p.distance(centre)).collect();
    d.sort_by(f64::total_cmp);
    let keep = 2.2 * d[d.len() / 2];
    points.iter().copied().filter(|p| p.distance(centre) <= keep).collect()
}

fn joint_named(ch: &Character, names: &[&str]) -> Option<usize> {
    names.iter().find_map(|n| ch.joints.iter().position(|j| j.id == *n))
}

fn head_joint(ch: &Character) -> Option<usize> {
    ch.face.as_ref().map(|f| f.head).or_else(|| joint_named(ch, &["head"]))
}

/// The head and what it carries, less springy chains (antennae, ears
/// that swing), which would shrink the face in its frame.
fn head_group(ch: &Character, head: usize) -> Vec<bool> {
    let mut group = below(ch, head);
    for (j, g) in group.iter_mut().enumerate() {
        if ch.springs.get(j).is_some_and(Option::is_some) {
            *g = false;
        }
    }
    group
}

/// A hand to look at, or failing that the end of a limb, and what it is.
fn hand_joint(ch: &Character) -> Option<(usize, String)> {
    if let Some(j) = joint_named(ch, &["hand_l", "hand_r", "hand"]) {
        return Some((j, ch.joints[j].id.to_uppercase()));
    }
    for key in ["hand", "paw", "foot", "tarsus", "claw", "fin"] {
        if let Some(j) = ch.joints.iter().position(|j| j.id.contains(key)) {
            return Some((j, format!("{} (NO HAND)", ch.joints[j].id.to_uppercase())));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// The sheets.

/// The first sheet: front, side, back, three-quarter, face and hand.
pub fn contact_sheet(scene: &Scene) -> Image {
    let ch = &scene.character;
    let r = Renderer::new(scene);
    let mesh = pose(&scene.parts, &skinning(ch));
    let all = mesh.positions.clone();
    let floor = all.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
    let aspect = f64::from(SHEET_TILE[0]) / f64::from(SHEET_TILE[1]);
    let mut tiles: Vec<(String, Camera, Backdrop, Option<Focus>)> = Vec::new();
    for (name, toward) in [
        ("FRONT", DVec3::new(0.0, 0.12, 1.0)),
        ("SIDE (LEFT)", DVec3::new(1.0, 0.12, 0.0)),
        ("BACK", DVec3::new(0.0, 0.12, -1.0)),
        ("THREE-QUARTER", DVec3::new(0.85, 0.4, 1.0)),
    ] {
        tiles.push((name.to_string(), Camera::framing(&all, toward.normalize(), aspect), Backdrop::Floor(floor), None));
    }
    let face = match head_joint(ch) {
        Some(head) => {
            let pts = trimmed(&following(scene, &mesh, &head_group(ch, head)));
            (format!("FACE ({})", ch.joints[head].id.to_uppercase()), pts)
        }
        None => {
            let top = all.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
            let h = top - floor;
            ("TOP (NO HEAD)".to_string(), all.iter().copied().filter(|p| p.y > top - 0.3 * h).collect())
        }
    };
    tiles.push((
        face.0,
        Camera::framing(&face.1, DVec3::new(0.3, 0.12, 1.0).normalize(), aspect),
        Backdrop::Plain,
        Focus::round(&face.1, 1.3),
    ));
    let hand = match hand_joint(ch) {
        Some((j, name)) => {
            let pts = following(scene, &mesh, &below(ch, j));
            let centre = pts.iter().fold(DVec3::ZERO, |a, p| a + *p) / pts.len().max(1) as f64;
            let middle = 0.5 * (all.iter().fold(DVec3::splat(f64::INFINITY), |a, p| a.min(*p)) + all.iter().fold(DVec3::splat(f64::NEG_INFINITY), |a, p| a.max(*p)));
            let out = DVec3::new(centre.x - middle.x, 0.0, 0.0).normalize_or(DVec3::X);
            (
                format!("HAND: {name}"),
                Camera::framing(&pts, (out + DVec3::new(0.0, 0.35, 1.0)).normalize(), aspect),
                Focus::round(&pts, 1.3),
            )
        }
        None => ("HAND: NONE".to_string(), Camera::framing(&all, DVec3::new(0.85, 0.4, 1.0).normalize(), aspect), None),
    };
    tiles.push((hand.0, hand.1, Backdrop::Plain, hand.2));
    let mut sheet = Image::new(SHEET_TILE[0] * 3, SHEET_TILE[1] * 2);
    for (k, (name, cam, backdrop, focus)) in tiles.iter().enumerate() {
        let mut tile = r.draw(&mesh, cam, SHEET_TILE, *backdrop, *focus);
        label(&mut tile, &format!("{} {}", ch.name, name), 3);
        sheet.blit(&tile, (k as u32 % 3) * SHEET_TILE[0], (k as u32 / 3) * SHEET_TILE[1]);
    }
    sheet
}

/// The head in the pose the file asks for, seen from `toward`, as a
/// close-up of `size` pixels; `None` without a head.
pub fn head_view(scene: &Scene, toward: DVec3, size: [u32; 2]) -> Option<Image> {
    let ch = &scene.character;
    let head = head_joint(ch)?;
    let r = Renderer::new(scene);
    let mesh = pose(&scene.parts, &skinning(ch));
    let pts = following(scene, &mesh, &head_group(ch, head));
    let aspect = f64::from(size[0]) / f64::from(size[1]);
    let cam = Camera::framing(&pts, toward.normalize(), aspect);
    Some(r.draw(&mesh, &cam, size, Backdrop::Plain, Focus::round(&pts, 1.1)))
}

/// Longest stretch either way (1 is none) of the triangles that blend a
/// moved joint with one that is not, and the shortest and longest edge
/// against rest.
fn stretch(rest: &Posed, posed: &Posed, blended: &[bool]) -> (f64, [f64; 2]) {
    let mut s = [1.0f64, 1.0f64];
    for t in &rest.triangles {
        if !t.iter().any(|&v| blended[v as usize]) {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
            let r = rest.positions[a].distance(rest.positions[b]);
            if r > 1e-9 {
                let q = posed.positions[a].distance(posed.positions[b]) / r;
                s = [s[0].min(q), s[1].max(q)];
            }
        }
    }
    ((1.0 / s[0].max(1e-9)).max(s[1]), s)
}

/// The second sheet: the face rig's expressions, then the bend test's
/// joints that stretch the skin most, each in its worst pose.
pub fn pose_sheet(scene: &Scene) -> Image {
    let ch = &scene.character;
    let r = Renderer::new(scene);
    let bind: Vec<DQuat> = vec![DQuat::IDENTITY; ch.joints.len()];
    let rest = pose(&scene.parts, &crate::pose::skinning(&ch.joints, &bind));
    let aspect = f64::from(POSE_TILE[0]) / f64::from(POSE_TILE[1]);
    let mut tiles: Vec<Image> = Vec::new();

    if let (Some(face), Some(head)) = (&ch.face, head_joint(ch)) {
        let pts = trimmed(&following(scene, &rest, &head_group(ch, head)));
        let cam = Camera::framing(&pts, DVec3::new(0.15, 0.08, 1.0).normalize(), aspect);
        let focus = Focus::round(&pts, 1.3);
        let mut neutral = r.draw(&rest, &cam, POSE_TILE, Backdrop::Plain, focus);
        label(&mut neutral, "NEUTRAL", 2);
        tiles.push(neutral);
        for e in &face.expressions {
            let mut local = bind.clone();
            let mut offset = vec![DVec3::ZERO; ch.joints.len()];
            for m in &e.moves {
                local[m.joint] = m.rotation;
                offset[m.joint] = m.translation;
            }
            let mesh = pose(&scene.parts, &crate::pose::skinning_moved(&ch.joints, &local, &offset));
            let mut tile = r.draw(&mesh, &cam, POSE_TILE, Backdrop::Plain, focus);
            label(&mut tile, e.name, 2);
            tiles.push(tile);
        }
        while !tiles.len().is_multiple_of(POSE_COLUMNS) {
            tiles.push(Image::new(POSE_TILE[0], POSE_TILE[1]));
        }
    }

    // Each tested joint at its worst pose.
    let mut worst: Vec<(f64, usize, Vec<DQuat>, [f64; 2])> = Vec::new();
    let influences: Vec<&crate::skin::Influence> = scene.parts.iter().flat_map(|p| p.influences.iter()).collect();
    for (j, poses) in crate::bend::test_poses(ch, &scene.parts) {
        let mut best: Option<(f64, Vec<DQuat>, [f64; 2])> = None;
        for local in poses {
            let moved: Vec<bool> = {
                let mut m = vec![false; ch.joints.len()];
                for k in 0..ch.joints.len() {
                    m[k] = local[k] != DQuat::IDENTITY || ch.joints[k].parent.is_some_and(|p| m[p]);
                }
                m
            };
            let blended: Vec<bool> = influences
                .iter()
                .map(|i| {
                    let on = |want: bool| (0..4).any(|k| i.weights[k] > 0.0 && moved[i.joints[k] as usize] == want);
                    on(true) && on(false)
                })
                .collect();
            let mesh = pose(&scene.parts, &crate::pose::skinning(&ch.joints, &local));
            let (score, s) = stretch(&rest, &mesh, &blended);
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, local, s));
            }
        }
        if let Some((score, local, s)) = best {
            worst.push((score, j, local, s));
        }
    }
    worst.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut shown: BTreeSet<usize> = BTreeSet::new();
    for (_, j, local, s) in worst {
        if shown.len() >= BEND_TILES {
            break;
        }
        if shown.contains(&ch.mirror_of[j]) {
            continue;
        }
        shown.insert(j);
        let mesh = pose(&scene.parts, &crate::pose::skinning(&ch.joints, &local));
        // Look along the turn's axis, at the skin near the joint.
        let world = crate::pose::world(&ch.joints, &local);
        let pivot = world.positions[j];
        let reach = {
            let kids: Vec<f64> = (0..ch.joints.len())
                .filter(|&k| ch.joints[k].parent == Some(j))
                .map(|k| ch.joints[k].world.distance(ch.joints[j].world))
                .collect();
            let bone = kids.iter().copied().fold(0.0, f64::max).max(ch.joints[j].parent.map_or(0.0, |p| ch.joints[p].world.distance(ch.joints[j].world)));
            (1.3 * bone).max(0.04 * ch.target_height_m)
        };
        let pts: Vec<DVec3> = mesh.positions.iter().copied().filter(|p| p.distance(pivot) < reach).collect();
        let (axis, _) = local[j].to_axis_angle();
        let mut toward = if axis.is_finite() && axis.length() > 0.5 { axis } else { DVec3::Z };
        if toward.dot(DVec3::new(0.3, 0.2, 1.0)) < 0.0 {
            toward = -toward;
        }
        let cam = Camera::framing(&pts, toward.normalize(), aspect);
        let focus = Focus::round(&pts, 1.0);
        let mut tile = r.draw(&mesh, &cam, POSE_TILE, Backdrop::Plain, focus);
        label(&mut tile, &format!("{} {:.2}-{:.2}", ch.joints[j].id, s[0], s[1]), 2);
        tiles.push(tile);
    }
    if tiles.is_empty() {
        let mesh = pose(&scene.parts, &skinning(ch));
        let cam = Camera::framing(&mesh.positions, DVec3::new(0.85, 0.4, 1.0).normalize(), aspect);
        let mut tile = r.draw(&mesh, &cam, POSE_TILE, Backdrop::Plain, None);
        label(&mut tile, "NO JOINT BENDS SKIN", 2);
        tiles.push(tile);
    }
    let columns = tiles.len().min(POSE_COLUMNS) as u32;
    let rows = tiles.len().div_ceil(POSE_COLUMNS) as u32;
    let mut sheet = Image::new(POSE_TILE[0] * columns, POSE_TILE[1] * rows);
    for (k, tile) in tiles.iter().enumerate() {
        let k = k as u32;
        sheet.blit(tile, (k % columns) * POSE_TILE[0], (k / columns) * POSE_TILE[1]);
    }
    sheet
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_preview_is_the_same_every_time_and_shows_the_character() {
        let (_, scene) = crate::compile_scene(crate::fixtures::TWIG).unwrap();
        let a = contact_sheet(&scene);
        let b = contact_sheet(&scene);
        assert_eq!(a.rgb, b.rgb);
        assert_eq!((a.width, a.height), (SHEET_TILE[0] * 3, SHEET_TILE[1] * 2));
        // The front tile's middle is the character, brighter than the sky.
        let at = |x: u32, y: u32| {
            let i = ((y * a.width + x) * 3) as usize;
            u32::from(a.rgb[i]) + u32::from(a.rgb[i + 1]) + u32::from(a.rgb[i + 2])
        };
        let lit = (0..SHEET_TILE[1]).filter(|&y| at(SHEET_TILE[0] / 2, y) > 120).count();
        assert!(lit > 20, "{lit}");
        assert_eq!(a.png(), b.png());
    }

    #[test]
    fn a_sheet_wound_away_from_the_camera_is_not_drawn() {
        // A sleeve built inside out shows the skin under it.
        let r = Renderer {
            looks: vec![Look {
                base: DVec3::ONE,
                metallic: 0.0,
                roughness: 0.5,
                emissive: DVec3::ZERO,
                color: None,
                orm: None,
                normal: None,
                glow: None,
            }],
            textures: Vec::new(),
        };
        let sheet = |flip: bool| {
            let tris = if flip { vec![[0, 2, 1], [0, 3, 2]] } else { vec![[0, 1, 2], [0, 2, 3]] };
            Posed {
                positions: vec![DVec3::new(-1.0, -1.0, 0.0), DVec3::new(1.0, -1.0, 0.0), DVec3::new(1.0, 1.0, 0.0), DVec3::new(-1.0, 1.0, 0.0)],
                normals: vec![DVec3::Z; 4],
                tangents: vec![[0.0; 4]; 4],
                uvs: vec![DVec2::ZERO; 4],
                colors: vec![DVec3::ONE; 4],
                triangles: tris,
                material: vec![0, 0],
            }
        };
        let cam = Camera::looking(DVec3::new(0.0, 0.0, 6.0), -DVec3::Z, 1.0);
        let middle = |img: &Image| {
            let i = (((img.height / 2) * img.width + img.width / 2) * 3) as usize;
            u32::from(img.rgb[i]) + u32::from(img.rgb[i + 1]) + u32::from(img.rgb[i + 2])
        };
        let front = r.draw(&sheet(false), &cam, [64, 64], Backdrop::Plain, None);
        let back = r.draw(&sheet(true), &cam, [64, 64], Backdrop::Plain, None);
        let mut empty = sheet(false);
        empty.triangles.clear();
        empty.material.clear();
        let nothing = r.draw(&empty, &cam, [64, 64], Backdrop::Plain, None);
        assert!(middle(&front) > 2 * middle(&nothing), "{} {}", middle(&front), middle(&nothing));
        assert_eq!(back.rgb, nothing.rgb);
    }

    #[test]
    fn labels_are_drawn_in_capitals() {
        let mut img = Image::new(200, 40);
        label(&mut img, "arm_l 0.5", 2);
        assert!(img.rgb.iter().any(|&v| v > 200));
        assert_eq!(glyph('a'), glyph('A'));
    }
}
