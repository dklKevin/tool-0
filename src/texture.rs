//! Baked textures: one square atlas holding every part, with a colour map,
//! an occlusion-roughness-metal map, a normal map and, when a material
//! glows, an emissive map.
//!
//! The atlas is packed from charts. A chart is a piece of a part's
//! construction UVs: triangles that face the same way in UV and share
//! vertices, scaled to metres along each UV axis so every chart has the
//! same texel size. Triangles whose UVs collapse or stretch too far, and
//! pieces that overlap themselves, are box-projected instead: grouped by
//! the axis their normal faces most, each group flattened onto that axis's
//! plane.
//!
//! Each texel is baked from the triangle over it: the material's colour,
//! the shading the palette bakes (the height gradient and edge light,
//! crevice occlusion), worn edges, and the material's surface detail
//! (woven cloth, quilting, leather grain, hammered dents or mail rings),
//! whose height field also gives the normal map. Detail is laid out in
//! metres, so it is the same size on every part. Gutters round each chart
//! are filled from its edge, so filtering never reaches another chart.

use std::collections::HashMap;

use glam::{DVec2, DVec3};

use crate::file::{Character, Detail, Material};
use crate::surface::{to_linear, to_srgb};
use crate::BuiltPart;

/// The shared eye texture's edge, in pixels: every eyeball, iris and pupil
/// takes it instead of the atlas, the same image on every character.
pub const EYE_SIZE: u32 = 256;

/// How an eyeball, iris or pupil maps onto the eye texture: seen from in
/// front along `forward`, the disc of `radius` round `centre` fills one
/// quarter of it (0 sclera, 1 iris, 2 pupil, 3 a compound eye's facets).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeProj {
    pub centre: DVec3,
    pub forward: DVec3,
    pub up: DVec3,
    pub radius: f64,
    pub quad: usize,
}

impl EyeProj {
    pub fn mirrored(&self) -> EyeProj {
        let flip = |v: DVec3| DVec3::new(-v.x, v.y, v.z);
        EyeProj {
            centre: flip(self.centre),
            forward: flip(self.forward),
            up: flip(self.up),
            ..*self
        }
    }

    /// The eye texture UV of `p`.
    fn uv(&self, p: DVec3) -> DVec2 {
        let side = self.up.cross(self.forward).normalize();
        let o = p - self.centre;
        let mut d = DVec2::new(o.dot(side), o.dot(self.up)) / self.radius;
        if d.length() > 1.0 {
            d /= d.length();
        }
        let corner = DVec2::new((self.quad % 2) as f64, (self.quad / 2) as f64) * 0.5;
        corner + (DVec2::splat(0.5) + d * EYE_FILL) * 0.5
    }
}

/// How much of its quarter's half-width an eye disc fills, leaving a
/// gutter so filtering stays inside the quarter.
const EYE_FILL: f64 = 0.46;

/// The eye texture: four discs, greyscale, which each material's colour
/// tints: a sclera with faint veins toward its rim, an iris of radial
/// fibres with a dark limbal ring and a light collarette, a pupil, and a
/// compound eye's hexagonal facets. It depends on nothing about the
/// character, so every character's is the same image.
pub fn eye_image() -> Vec<u8> {
    let n = EYE_SIZE as usize;
    let half = n / 2;
    let mut out = vec![0u8; n * n * 3];
    for y in 0..n {
        for x in 0..n {
            let quad = (x / half) + 2 * (y / half);
            let local = DVec2::new((x % half) as f64 + 0.5, (y % half) as f64 + 0.5) / half as f64;
            let d = (local - DVec2::splat(0.5)) / EYE_FILL * 2.0 / 2.0;
            let r = d.length().min(1.2);
            let angle = d.y.atan2(d.x);
            let v: DVec3 = match quad {
                0 => {
                    let veins = noise(DVec2::new(angle * 6.0, r * 3.0), 41);
                    let vein = smoothstep(0.62, 0.72, veins) * smoothstep(0.55, 0.95, r);
                    DVec3::new(0.96, 0.95, 0.93).lerp(DVec3::new(0.82, 0.5, 0.48), 0.5 * vein)
                }
                1 => {
                    let fibre = 0.6 * noise(DVec2::new(angle * 24.0, r * 2.0), 42) + 0.4 * noise(DVec2::new(angle * 60.0, r * 5.0), 43);
                    let limbal = 1.0 - 0.55 * smoothstep(0.78, 0.98, r);
                    let collar = 1.0 + 0.25 * (1.0 - smoothstep(0.0, 0.1, (r - 0.38).abs()));
                    DVec3::splat((0.55 + 0.45 * fibre) * limbal * collar)
                }
                2 => DVec3::splat(0.05 + 0.06 * r),
                _ => {
                    let (h, tint, _) = detail(crate::file::Detail::Facets, d * (FACET * 9.0));
                    DVec3::splat((0.5 + 0.5 * h) * tint)
                }
            };
            let k = (y * n + x) * 3;
            for c in 0..3 {
                out[k + c] = to_srgb(v[c].clamp(0.0, 1.0));
            }
        }
    }
    out
}

/// The baked maps, RGB8, `size` by `size`, rows from the top.
pub struct Maps {
    pub size: u32,
    pub color: Vec<u8>,
    pub orm: Vec<u8>,
    pub normal: Vec<u8>,
    pub emissive: Option<Vec<u8>>,
    /// Texels per metre across the atlas.
    pub texels_per_m: f64,
    /// Charts in the atlas, and how many were box-projected.
    pub charts: usize,
    pub projected: usize,
    /// The shared eye texture, when eyes take it, and the materials that do.
    pub eye: Option<Vec<u8>>,
    pub eye_materials: Vec<usize>,
}

/// Texels of gutter round each chart.
const PAD: f64 = 4.0;
/// A triangle whose texel size is more than this many times its chart's,
/// or less than one over it, is box-projected.
const STRETCH: f64 = 3.0;

/// A chart: some of one part's triangles, with metre coordinates at their
/// corners.
struct Chart {
    part: usize,
    tris: Vec<usize>,
    min: DVec2,
    max: DVec2,
}

/// One part's triangles re-indexed for the atlas: each new vertex's source
/// vertex, and its metre coordinates in its chart.
struct Layout {
    source: Vec<u32>,
    metric: Vec<DVec2>,
    triangles: Vec<[u32; 3]>,
}

/// Groups of `tris` (indices into `triangles`) that share vertices.
fn components(triangles: &[[u32; 3]], tris: &[usize]) -> Vec<Vec<usize>> {
    let mut parent: HashMap<u32, u32> = HashMap::new();
    fn find(parent: &mut HashMap<u32, u32>, x: u32) -> u32 {
        let mut r = x;
        while let Some(&p) = parent.get(&r) {
            if p == r {
                break;
            }
            r = p;
        }
        // Point the path at its root.
        let mut y = x;
        while y != r {
            let next = parent[&y];
            parent.insert(y, r);
            y = next;
        }
        r
    }
    for &k in tris {
        for &v in &triangles[k] {
            parent.entry(v).or_insert(v);
        }
        let a = find(&mut parent, triangles[k][0]);
        for &v in &triangles[k][1..] {
            let b = find(&mut parent, v);
            if a != b {
                let (lo, hi) = (a.min(b), a.max(b));
                parent.insert(hi, lo);
            }
        }
    }
    let mut by_root: HashMap<u32, usize> = HashMap::new();
    let mut out: Vec<Vec<usize>> = Vec::new();
    for &k in tris {
        let r = find(&mut parent, triangles[k][0]);
        let i = *by_root.entry(r).or_insert_with(|| {
            out.push(Vec::new());
            out.len() - 1
        });
        out[i].push(k);
    }
    out
}

/// A triangle's area, and its UV area signed by which way it faces in UV.
fn areas(part: &BuiltPart, k: usize) -> (f64, f64) {
    let [a, b, c] = part.triangles[k].map(|v| v as usize);
    let area = 0.5 * (part.positions[b] - part.positions[a]).cross(part.positions[c] - part.positions[a]).length();
    let (d1, d2) = (part.uvs[b] - part.uvs[a], part.uvs[c] - part.uvs[a]);
    (area, 0.5 * (d1.x * d2.y - d1.y * d2.x))
}

/// Metres per unit of u and v over triangles that all face one way in UV:
/// the root mean square of the surface's rate of change along each.
fn scale_of(part: &BuiltPart, tris: &[usize]) -> Option<DVec2> {
    let (mut su, mut sv, mut total) = (0.0, 0.0, 0.0);
    for &k in tris {
        let [a, b, c] = part.triangles[k].map(|v| v as usize);
        let (e1, e2) = (part.positions[b] - part.positions[a], part.positions[c] - part.positions[a]);
        let (d1, d2) = (part.uvs[b] - part.uvs[a], part.uvs[c] - part.uvs[a]);
        let det = d1.x * d2.y - d1.y * d2.x;
        let area = 0.5 * e1.cross(e2).length();
        su += ((e1 * d2.y - e2 * d1.y) / det).length_squared() * area;
        sv += ((e2 * d1.x - e1 * d2.x) / det).length_squared() * area;
        total += area;
    }
    let scale = DVec2::new((su / total).sqrt(), (sv / total).sqrt());
    (total > 0.0 && scale.x.is_finite() && scale.y.is_finite() && scale.x > 1e-9 && scale.y > 1e-9).then_some(scale)
}

/// Whether a chart's triangles overlap each other once flat: some cell of
/// a coarse grid over it has its centre inside two of them.
fn overlaps(metric: &[DVec2], triangles: &[[u32; 3]], tris: &[usize]) -> bool {
    let (mut min, mut max) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
    let mut area = 0.0;
    for &k in tris {
        let q = triangles[k].map(|v| metric[v as usize]);
        for p in q {
            min = min.min(p);
            max = max.max(p);
        }
        area += 0.5 * (q[1] - q[0]).perp_dot(q[2] - q[0]).abs();
    }
    let cell = (area.sqrt() / OVERLAP_GRID).max(1e-9);
    let (nx, ny) = (((max.x - min.x) / cell).ceil() as usize + 1, ((max.y - min.y) / cell).ceil() as usize + 1);
    if nx * ny > 1 << 22 {
        return false;
    }
    let mut hits = vec![0u8; nx * ny];
    let mut twice = 0usize;
    let mut cells = 0usize;
    for &k in tris {
        let q = triangles[k].map(|v| (metric[v as usize] - min) / cell);
        let det = (q[1] - q[0]).perp_dot(q[2] - q[0]);
        if det.abs() < 1e-12 {
            continue;
        }
        let lo = q[0].min(q[1]).min(q[2]);
        let hi = q[0].max(q[1]).max(q[2]);
        for y in lo.y.floor().max(0.0) as usize..=(hi.y.ceil() as usize).min(ny - 1) {
            for x in lo.x.floor().max(0.0) as usize..=(hi.x.ceil() as usize).min(nx - 1) {
                let s = DVec2::new(x as f64 + 0.5, y as f64 + 0.5);
                let w1 = (s - q[0]).perp_dot(q[2] - q[0]) / det;
                let w2 = (q[1] - q[0]).perp_dot(s - q[0]) / det;
                if w1 > 1e-9 && w2 > 1e-9 && w1 + w2 < 1.0 - 1e-9 {
                    let h = &mut hits[y * nx + x];
                    if *h == 1 {
                        twice += 1;
                    }
                    if *h == 0 {
                        cells += 1;
                    }
                    *h = h.saturating_add(1);
                }
            }
        }
    }
    twice as f64 > OVERLAP_SHARE * cells.max(1) as f64
}

/// Cells across a chart's overlap grid, and the share of them that may be
/// covered twice (where neighbouring triangles' edges graze a centre).
const OVERLAP_GRID: f64 = 48.0;
const OVERLAP_SHARE: f64 = 0.005;

/// The plane a box projection flattens onto, for a normal: the two
/// coordinates kept, turned so the chart is not mirrored.
fn project(n: DVec3, q: DVec3) -> (usize, DVec2) {
    let a = n.abs();
    if a.x >= a.y && a.x >= a.z {
        if n.x > 0.0 { (0, DVec2::new(-q.z, -q.y)) } else { (1, DVec2::new(q.z, -q.y)) }
    } else if a.y >= a.z {
        if n.y > 0.0 { (2, DVec2::new(q.x, q.z)) } else { (3, DVec2::new(q.x, -q.z)) }
    } else if n.z > 0.0 {
        (4, DVec2::new(q.x, -q.y))
    } else {
        (5, DVec2::new(-q.x, -q.y))
    }
}

/// Lays out one part. Its triangles are grouped by the way they face in
/// UV (a mirrored limb's faces the other way to its original's), then by
/// the vertices they share. In each group, triangles whose texel size
/// strays too far, and every triangle of a group that overlaps itself or
/// whose UVs collapse, are box-projected instead.
fn layout(pi: usize, part: &BuiltPart, charts: &mut Vec<Chart>, projected: &mut usize) -> Layout {
    let mut out = Layout {
        source: Vec::new(),
        metric: Vec::new(),
        triangles: vec![[0; 3]; part.triangles.len()],
    };
    let mut boxed: Vec<usize> = Vec::new();
    let all: Vec<usize> = (0..part.triangles.len()).collect();
    let mut facing: [Vec<usize>; 2] = Default::default();
    for &k in &all {
        let (area, uv) = areas(part, k);
        if area <= 0.0 || uv.abs() < 1e-14 {
            boxed.push(k);
        } else {
            facing[usize::from(uv > 0.0)].push(k);
        }
    }
    for side in facing {
        for group in components(&part.triangles, &side) {
            let Some(scale) = scale_of(part, &group) else {
                boxed.extend(group);
                continue;
            };
            // Keep the triangles whose texel size is near the group's.
            let (keep, stray): (Vec<usize>, Vec<usize>) = group.iter().partition(|&&k| {
                let (area, uv) = areas(part, k);
                let flat = uv.abs() * scale.x * scale.y;
                flat / area > 1.0 / STRETCH && flat / area < STRETCH
            });
            boxed.extend(stray);
            for piece in components(&part.triangles, &keep) {
                let metric: Vec<DVec2> = part.uvs.iter().map(|&uv| uv * scale).collect();
                if overlaps(&metric, &part.triangles, &piece) {
                    boxed.extend(piece);
                    continue;
                }
                place(pi, &piece, |v| metric[v as usize], part, &mut out, charts);
            }
        }
    }
    // Box projection: by the axis each triangle faces most, then by the
    // vertices they share.
    let mut axes: [Vec<usize>; 6] = Default::default();
    for &k in &boxed {
        let [a, b, c] = part.triangles[k].map(|v| part.positions[v as usize]);
        axes[project((b - a).cross(c - a), a).0].push(k);
    }
    let normals = [DVec3::X, DVec3::NEG_X, DVec3::Y, DVec3::NEG_Y, DVec3::Z, DVec3::NEG_Z];
    for (axis, group) in axes.iter().enumerate() {
        for piece in components(&part.triangles, group) {
            *projected += 1;
            place(pi, &piece, |v| project(normals[axis], part.positions[v as usize]).1, part, &mut out, charts);
        }
    }
    out
}

/// Adds a chart: its triangles get vertices of their own, at `metric`.
fn place(pi: usize, tris: &[usize], metric: impl Fn(u32) -> DVec2, part: &BuiltPart, out: &mut Layout, charts: &mut Vec<Chart>) {
    let mut index: HashMap<u32, u32> = HashMap::new();
    let (mut min, mut max) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
    for &k in tris {
        out.triangles[k] = part.triangles[k].map(|v| {
            *index.entry(v).or_insert_with(|| {
                let m = metric(v);
                min = min.min(m);
                max = max.max(m);
                out.source.push(v);
                out.metric.push(m);
                (out.source.len() - 1) as u32
            })
        });
    }
    charts.push(Chart {
        part: pi,
        tris: tris.to_vec(),
        min,
        max,
    });
}

/// Each chart's corner in the atlas, in texels, at `scale` texels per
/// metre: each in turn, tallest first, as high up as it fits on the
/// skyline of those placed before it. `None` if they do not all fit.
fn pack(charts: &[Chart], order: &[usize], scale: f64, size: f64) -> Option<Vec<DVec2>> {
    let mut at = vec![DVec2::ZERO; charts.len()];
    // The skyline: (x, top) steps from the left edge, each to the next.
    let mut sky: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    for &c in order {
        let d = (charts[c].max - charts[c].min) * scale;
        let (w, h) = (d.x.ceil() + PAD, d.y.ceil() + PAD);
        if w > size {
            return None;
        }
        let mut best: Option<(f64, f64)> = None;
        for i in 0..sky.len() {
            let x = sky[i].0;
            if x + w > size {
                break;
            }
            let end = sky.partition_point(|s| s.0 < x + w);
            let top = sky[i..end].iter().map(|s| s.1).fold(0.0, f64::max);
            if top + h <= size && best.is_none_or(|(_, t)| top < t) {
                best = Some((x, top));
            }
        }
        let (x, top) = best?;
        at[c] = DVec2::new(x, top);
        // Raise the skyline over [x, x + w).
        let right = sky.iter().rev().find(|s| s.0 <= x + w).map_or(0.0, |s| s.1);
        sky.retain(|s| s.0 < x || s.0 > x + w);
        let at_x = sky.partition_point(|s| s.0 < x);
        sky.insert(at_x, (x, top + h));
        if x + w < size && !sky.iter().any(|s| s.0 == x + w) {
            sky.insert(at_x + 1, (x + w, right));
        }
    }
    Some(at)
}

/// A hash of two lattice coordinates and a seed, from 0 to 1.
fn hash(x: i64, y: i64, seed: u64) -> f64 {
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ seed;
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^= h >> 33;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Value noise, 0 to 1, varying over about one unit.
fn noise(p: DVec2, seed: u64) -> f64 {
    let (fx, fy) = (p.x.floor(), p.y.floor());
    let (ix, iy) = (fx as i64, fy as i64);
    let (u, v) = (smooth(p.x - fx), smooth(p.y - fy));
    let a = hash(ix, iy, seed) + (hash(ix + 1, iy, seed) - hash(ix, iy, seed)) * u;
    let b = hash(ix, iy + 1, seed) + (hash(ix + 1, iy + 1, seed) - hash(ix, iy + 1, seed)) * u;
    a + (b - a) * v
}

/// 4t(1 - t): 0 at a thread's edges, 1 at its middle.
fn bump(t: f64) -> f64 {
    4.0 * t * (1.0 - t)
}

/// Repeat of woven threads, in metres.
const WEAVE: f64 = 0.006;
/// Quilting's diamonds, and its stitches' half-width.
const QUILT: f64 = 0.05;
const STITCH: f64 = 0.0012;
/// Hammer dents across.
const DENT: f64 = 0.018;
/// Mail rings: spacing, radius and half the wire's width.
const RING_STEP: f64 = 0.006;
const RING_RADIUS: f64 = 0.0034;
const RING_WIRE: f64 = 0.0011;
/// cos 45 degrees.
const DIAGONAL: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// Fur streaks: across and along.
const FUR_ACROSS: f64 = 0.0009;
const FUR_ALONG: f64 = 0.007;
/// Wing scales across.
const SCALE: f64 = 0.0028;
/// Compound eye facets across, and a hex grid's row height against it
/// (sqrt 3 / 2, written out).
const FACET: f64 = 0.0035;
const HEX_ROW: f64 = 0.866_025_403_784_438_6;

/// A detail's surface at `m` (metres in its chart): height 0 to 1, how it
/// tints the colour, and how it moves the roughness.
fn detail(d: Detail, m: DVec2) -> (f64, f64, f64) {
    match d {
        Detail::Cloth => {
            let (h, _) = weave(m);
            (h, 0.86 + 0.14 * h, 0.06 * (1.0 - h))
        }
        Detail::Quilted => {
            let a = (m.x + m.y) * DIAGONAL / QUILT;
            let b = (m.x - m.y) * DIAGONAL / QUILT;
            let line = |t: f64| (t - t.floor()).min(1.0 + t.floor() - t) * QUILT;
            let d = line(a).min(line(b));
            let puff = smooth(d / (0.3 * QUILT));
            let (h, _) = weave(m);
            let stitch = if d < STITCH { 0.72 } else { 1.0 };
            (0.88 * puff + 0.12 * h, (0.72 + 0.28 * puff) * (0.92 + 0.08 * h) * stitch, 0.05 * (1.0 - puff))
        }
        Detail::Leather => {
            let n = 0.55 * noise(m / 0.02, 11) + 0.3 * noise(m / 0.006, 12) + 0.15 * noise(m / 0.002, 13);
            (n, 0.86 + 0.2 * n, 0.12 * (0.5 - n))
        }
        Detail::Hammered => {
            let p = m / DENT;
            let (cx, cy) = (p.x.floor() as i64, p.y.floor() as i64);
            let mut best = f64::INFINITY;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (x, y) = (cx + dx, cy + dy);
                    let c = DVec2::new(x as f64 + hash(x, y, 21), y as f64 + hash(x, y, 22));
                    best = best.min(c.distance_squared(p));
                }
            }
            let d = best.sqrt().min(1.0);
            (d * d, 0.93 + 0.1 * d, -0.08 * d)
        }
        Detail::Fur => {
            // Streaks: noise stretched along one axis.
            let n = 0.6 * noise(DVec2::new(m.x / FUR_ACROSS, m.y / FUR_ALONG), 31) + 0.4 * noise(DVec2::new(m.x / (0.5 * FUR_ACROSS), m.y / (0.6 * FUR_ALONG)), 32);
            (n, 0.78 + 0.3 * n, 0.1 * (0.5 - n))
        }
        Detail::Scales => {
            // Rows of round scales, each row overlapping the one below.
            let row = (m.y / SCALE).floor() as i64;
            let mut h: f64 = 0.0;
            for r in row - 1..=row + 1 {
                let shift = if r.rem_euclid(2) == 1 { 0.5 * SCALE } else { 0.0 };
                let col = ((m.x - shift) / SCALE).floor() as i64;
                for c in col - 1..=col + 1 {
                    let centre = DVec2::new(c as f64 * SCALE + shift + 0.5 * SCALE, r as f64 * SCALE);
                    let d = centre.distance(m) / (0.8 * SCALE);
                    if d < 1.0 {
                        // Higher rows lie over lower ones.
                        h = h.max((1.0 - d * d) * (0.6 + 0.4 * (r - row + 1) as f64 / 2.0));
                    }
                }
            }
            (h, 0.85 + 0.2 * h, 0.08 * (1.0 - h))
        }
        Detail::Facets => {
            // Hexagonal facets: distance to the nearest centre of a hex grid.
            let p = DVec2::new(m.x / FACET, m.y / (FACET * HEX_ROW));
            let row = p.y.floor() as i64;
            let mut best = f64::INFINITY;
            for r in row - 1..=row + 1 {
                let shift = if r.rem_euclid(2) == 1 { 0.5 } else { 0.0 };
                let col = (p.x - shift).floor() as i64;
                for c in col - 1..=col + 1 {
                    let centre = DVec2::new((c as f64 + shift + 0.5) * FACET, (r as f64 + 0.5) * FACET * HEX_ROW);
                    best = best.min(centre.distance(m));
                }
            }
            let d = (best / (0.55 * FACET)).min(1.0);
            let h = 1.0 - d * d;
            (h, 0.55 + 0.45 * h, -0.1 * h)
        }
        Detail::Chainmail => {
            let row = (m.y / RING_STEP).floor() as i64;
            let mut h: f64 = 0.0;
            for r in row - 1..=row + 1 {
                let shift = if r.rem_euclid(2) == 1 { 0.5 * RING_STEP } else { 0.0 };
                let col = ((m.x - shift) / RING_STEP).floor() as i64;
                for c in col - 1..=col + 1 {
                    let centre = DVec2::new(c as f64 * RING_STEP + shift + 0.5 * RING_STEP, r as f64 * RING_STEP + 0.5 * RING_STEP);
                    let d = (centre.distance(m) - RING_RADIUS) / RING_WIRE;
                    h = h.max((1.0 - d * d).max(0.0).sqrt());
                }
            }
            (h, 0.28 + 0.72 * h, 0.25 * (1.0 - h))
        }
    }
}

/// Over-and-under threads: height, and whether the warp is on top.
fn weave(m: DVec2) -> (f64, bool) {
    let (x, y) = (m.x / WEAVE, m.y / WEAVE);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let over = (x.floor() as i64 + y.floor() as i64).rem_euclid(2) == 0;
    if over {
        (bump(fy) * (0.55 + 0.45 * bump(fx)), true)
    } else {
        (bump(fx) * (0.55 + 0.45 * bump(fy)), false)
    }
}

/// How deep each detail's height runs, in metres, at `normal` = 1.
fn depth(d: Detail) -> f64 {
    match d {
        Detail::Cloth => 0.0005,
        Detail::Quilted => 0.004,
        Detail::Leather => 0.0004,
        Detail::Hammered => 0.0005,
        Detail::Chainmail => 0.0014,
        Detail::Fur => 0.0004,
        Detail::Scales => 0.0003,
        Detail::Facets => 0.0006,
    }
}

/// Step for the height field's slope, in metres.
const SLOPE_STEP: f64 = 0.0003;

/// What one texel shows: colour (linear), occlusion, roughness, metal,
/// tangent-space normal and glow (linear).
struct Texel {
    color: DVec3,
    orm: DVec3,
    normal: DVec3,
    glow: DVec3,
}

/// How far off a marking's sheet, in metres, a texel may lie and still take
/// it: past a wing's camber, short of another wing behind it.
const MARK_DEPTH: f64 = 0.05;
/// Width over which a marking's edge blends, in metres.
const MARK_EDGE: f64 = 0.003;

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The colour (linear) at bind position `pos` under `marks`, over `base`:
/// each ring of a spot from the outside in, then each stripe.
fn paint(marks: &[crate::file::Mark], pos: DVec3, base: DVec3) -> DVec3 {
    use crate::file::MarkShape;
    let mut c = base;
    let lin = |rgb: [u8; 3]| DVec3::from_array(rgb.map(to_linear));
    for m in marks {
        match &m.shape {
            MarkShape::Spot { centre, radius, colors } => {
                let o = pos - *centre;
                let off = o.dot(m.normal);
                if off.abs() > MARK_DEPTH {
                    continue;
                }
                let d = (o - m.normal * off).length();
                let n = colors.len() as f64;
                for (k, &rgb) in colors.iter().enumerate() {
                    let r = radius * (1.0 - k as f64 / n);
                    let a = smoothstep(r + 0.5 * MARK_EDGE, r - 0.5 * MARK_EDGE, d);
                    c = c.lerp(lin(rgb), a);
                }
            }
            MarkShape::Stripe { from, to, width, color } => {
                let mid = 0.5 * (*from + *to);
                let off = (pos - mid).dot(m.normal);
                if off.abs() > MARK_DEPTH {
                    continue;
                }
                let q = pos - m.normal * off;
                let ab = *to - *from;
                let t = ((q - *from).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
                let d = q.distance(*from + ab * t);
                let a = smoothstep(0.5 * width + 0.5 * MARK_EDGE, 0.5 * width - 0.5 * MARK_EDGE, d);
                c = c.lerp(lin(*color), a);
            }
        }
    }
    c
}

fn shade(m: &Material, base: DVec3, metric: DVec2, tone: f64, ao: f64, edge: f64, normal_depth: f64) -> Texel {
    let (tint, rough, n) = match m.detail {
        Some(d) => {
            let (_, tint, rough) = detail(d, metric);
            let e = SLOPE_STEP;
            let dx = (detail(d, metric + DVec2::new(e, 0.0)).0 - detail(d, metric - DVec2::new(e, 0.0)).0) / (2.0 * e);
            let dy = (detail(d, metric + DVec2::new(0.0, e)).0 - detail(d, metric - DVec2::new(0.0, e)).0) / (2.0 * e);
            let k = depth(d) * normal_depth;
            (tint, rough, DVec3::new(-dx * k, -dy * k, 1.0).normalize())
        }
        None => (1.0, 0.0, DVec3::Z),
    };
    // Worn edges: brighter and smoother, metal most.
    let wear = m.wear * edge;
    let shine = 1.0 + wear * (0.4 + 0.6 * m.metallic);
    let color = (base * tone * tint * shine).min(DVec3::ONE);
    let roughness = (m.roughness + rough - 0.2 * wear).clamp(0.04, 1.0);
    let glow = m.emissive.map_or(DVec3::ZERO, |e| DVec3::from_array(e.map(to_linear)));
    Texel {
        color,
        orm: DVec3::new(ao.clamp(0.0, 1.0), roughness, m.metallic),
        normal: n,
        glow,
    }
}

/// Bakes the maps, and gives every part atlas UVs and tangents (splitting
/// vertices where box-projected charts meet).
pub fn bake(ch: &Character, parts: &mut [BuiltPart], size: u32, normal_depth: f64) -> Maps {
    let mut charts = Vec::new();
    let mut projected = 0;
    // Eyes take the shared eye texture, when nothing else has their
    // material.
    let mut eye_materials: Vec<usize> = parts.iter().filter(|p| p.eye.is_some()).map(|p| p.material).collect();
    eye_materials.sort_unstable();
    eye_materials.dedup();
    eye_materials.retain(|&mi| parts.iter().all(|p| p.material != mi || p.eye.is_some()));
    let on_eye: Vec<bool> = parts.iter().map(|p| p.eye.is_some() && eye_materials.contains(&p.material)).collect();
    let layouts: Vec<Layout> = parts
        .iter()
        .enumerate()
        .map(|(pi, p)| {
            if on_eye[pi] {
                Layout {
                    source: (0..p.positions.len() as u32).collect(),
                    metric: vec![DVec2::ZERO; p.positions.len()],
                    triangles: p.triangles.clone(),
                }
            } else {
                layout(pi, p, &mut charts, &mut projected)
            }
        })
        .collect();

    // Pack: the most texels per metre that fit, tallest charts first.
    let side = size as f64;
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| {
        let (ha, hb) = (charts[a].max.y - charts[a].min.y, charts[b].max.y - charts[b].min.y);
        hb.total_cmp(&ha).then(a.cmp(&b))
    });
    let area: f64 = charts.iter().map(|c| (c.max - c.min).x * (c.max - c.min).y).sum();
    let (mut lo, mut hi) = (1e-3, 2.0 * side / area.max(1e-12).sqrt());
    let mut best = None;
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        match pack(&charts, &order, mid, side) {
            Some(at) => {
                lo = mid;
                best = Some((mid, at));
            }
            None => hi = mid,
        }
    }
    let (scale, at) = best.unwrap_or_else(|| (lo, pack(&charts, &order, lo, side).unwrap_or(vec![DVec2::ZERO; charts.len()])));

    // Re-index every part for its charts, with atlas UVs.
    let mut atlas: Vec<Vec<DVec2>> = layouts.iter().map(|l| vec![DVec2::ZERO; l.source.len()]).collect();
    for (c, chart) in charts.iter().enumerate() {
        let l = &layouts[chart.part];
        for &k in &chart.tris {
            for v in l.triangles[k] {
                let m = l.metric[v as usize];
                let px = at[c] + DVec2::splat(0.5 * PAD) + (m - chart.min) * scale;
                atlas[chart.part][v as usize] = px / side;
            }
        }
    }
    for ((p, l), uv) in parts.iter_mut().zip(&layouts).zip(atlas) {
        let src: Vec<usize> = l.source.iter().map(|&v| v as usize).collect();
        let pick = |v: &[f64]| -> Vec<f64> { if v.is_empty() { Vec::new() } else { src.iter().map(|&i| v[i]).collect() } };
        p.positions = src.iter().map(|&i| p.positions[i]).collect();
        p.normals = src.iter().map(|&i| p.normals[i]).collect();
        p.influences = src.iter().map(|&i| p.influences[i]).collect();
        p.surface_vertex = src.iter().map(|&i| p.surface_vertex[i]).collect();
        if !p.colors.is_empty() {
            p.colors = src.iter().map(|&i| p.colors[i]).collect();
        }
        p.tone = pick(&p.tone);
        p.occlusion = pick(&p.occlusion);
        p.edge = pick(&p.edge);
        p.triangles = l.triangles.clone();
        // An eye has no normal map, so no tangents either.
        match p.eye {
            Some(e) if eye_materials.contains(&p.material) => {
                p.uvs = p.positions.iter().map(|&q| e.uv(q)).collect();
                p.tangents = Vec::new();
            }
            _ => {
                p.uvs = uv;
                p.tangents = tangents(p);
            }
        }
    }

    // Bake, triangle by triangle.
    let n = size as usize;
    let mut color = vec![DVec3::ZERO; n * n];
    let mut orm = vec![DVec3::ZERO; n * n];
    let mut normal = vec![DVec3::Z; n * n];
    let mut glow = vec![DVec3::ZERO; n * n];
    let mut filled = vec![false; n * n];
    let glows = ch.materials.iter().any(|m| m.emissive.is_some());
    for ((p, l), _) in parts.iter().zip(&layouts).zip(&on_eye).filter(|(_, e)| !**e) {
        let m = &ch.materials[p.material];
        for t in &p.triangles {
            let [a, b, c] = t.map(|v| v as usize);
            let q = [p.uvs[a], p.uvs[b], p.uvs[c]].map(|uv| uv * side);
            let det = (q[1] - q[0]).perp_dot(q[2] - q[0]);
            if det.abs() < 1e-12 {
                continue;
            }
            let lo = q[0].min(q[1]).min(q[2]) - DVec2::splat(1.0);
            let hi = q[0].max(q[1]).max(q[2]) + DVec2::splat(1.0);
            let (x0, y0) = (lo.x.floor().max(0.0) as usize, lo.y.floor().max(0.0) as usize);
            let (x1, y1) = ((hi.x.ceil() as usize).min(n - 1), (hi.y.ceil() as usize).min(n - 1));
            // How far outside its edges a texel centre may be, as a share of
            // each edge's height, so texels the triangle only grazes count.
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let s = DVec2::new(x as f64 + 0.5, y as f64 + 0.5);
                    let w1 = (s - q[0]).perp_dot(q[2] - q[0]) / det;
                    let w2 = (q[1] - q[0]).perp_dot(s - q[0]) / det;
                    let w0 = 1.0 - w1 - w2;
                    // Inside, or within about half a texel of an edge.
                    let reach = |w: f64, i: usize, j: usize| w * det.abs() / q[i].distance(q[j]).max(1e-9);
                    if reach(w0, 1, 2) < -0.71 || reach(w1, 2, 0) < -0.71 || reach(w2, 0, 1) < -0.71 {
                        continue;
                    }
                    let k = y * n + x;
                    let inside = w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0;
                    if filled[k] && !inside {
                        continue;
                    }
                    let (w0, w1, w2) = clamp_weights(w0, w1, w2);
                    let mix = |v: &[f64], fallback: f64| if v.is_empty() { fallback } else { v[a] * w0 + v[b] * w1 + v[c] * w2 };
                    let metric = l.metric[a] * w0 + l.metric[b] * w1 + l.metric[c] * w2;
                    let mut base = DVec3::from_array(m.base_srgb.map(to_linear));
                    if !p.marks.is_empty() {
                        let pos = p.positions[a] * w0 + p.positions[b] * w1 + p.positions[c] * w2;
                        base = paint(&p.marks, pos, base);
                    }
                    let texel = shade(m, base, metric, mix(&p.tone, 1.0), mix(&p.occlusion, 1.0), mix(&p.edge, 0.0), normal_depth);
                    color[k] = texel.color;
                    orm[k] = texel.orm;
                    normal[k] = texel.normal;
                    glow[k] = texel.glow;
                    filled[k] = true;
                }
            }
        }
    }
    dilate(&mut [&mut color, &mut orm, &mut normal, &mut glow], &mut filled, n, PAD as usize);

    let rgb8 = |v: &[DVec3], f: &dyn Fn(f64) -> u8| -> Vec<u8> { v.iter().flat_map(|c| [f(c.x), f(c.y), f(c.z)]).collect() };
    let unit = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
    let signed = |x: f64| ((x.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8;
    Maps {
        size,
        color: rgb8(&color, &to_srgb),
        orm: rgb8(&orm, &unit),
        normal: rgb8(&normal, &signed),
        emissive: glows.then(|| rgb8(&glow, &to_srgb)),
        texels_per_m: scale,
        charts: charts.len(),
        projected,
        eye: (!eye_materials.is_empty()).then(eye_image),
        eye_materials,
    }
}

/// Barycentric weights pulled back onto the triangle, summing to 1.
fn clamp_weights(w0: f64, w1: f64, w2: f64) -> (f64, f64, f64) {
    let (a, b, c) = (w0.max(0.0), w1.max(0.0), w2.max(0.0));
    let s = (a + b + c).max(1e-12);
    (a / s, b / s, c / s)
}

/// Fills `passes` texels round every filled region from its edge, so
/// filtering and smaller mip levels never reach the empty atlas.
fn dilate(maps: &mut [&mut Vec<DVec3>], filled: &mut [bool], n: usize, passes: usize) {
    for _ in 0..passes {
        let before = filled.to_vec();
        let mut grow = Vec::new();
        for y in 0..n {
            for x in 0..n {
                let k = y * n + x;
                if before[k] {
                    continue;
                }
                let mut near = Vec::new();
                for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx >= 0 && ny >= 0 && (nx as usize) < n && (ny as usize) < n && before[ny as usize * n + nx as usize] {
                        near.push(ny as usize * n + nx as usize);
                    }
                }
                if !near.is_empty() {
                    grow.push((k, near));
                }
            }
        }
        for (k, near) in grow {
            for map in maps.iter_mut() {
                let sum: DVec3 = near.iter().map(|&j| map[j]).sum();
                map[k] = sum / near.len() as f64;
            }
            filled[k] = true;
        }
    }
    // The rest of the atlas: flat normal, no glow.
    for (k, &f) in filled.iter().enumerate() {
        if !f {
            maps[2][k] = DVec3::Z;
        }
    }
}

/// Per-vertex tangents from the atlas UVs: the way u runs over the
/// surface, square to the normal, with the handedness that makes
/// cross(normal, tangent) * w run the way v does.
fn tangents(p: &BuiltPart) -> Vec<[f64; 4]> {
    let mut tu = vec![DVec3::ZERO; p.positions.len()];
    let mut tv = vec![DVec3::ZERO; p.positions.len()];
    for t in &p.triangles {
        let [a, b, c] = t.map(|v| v as usize);
        let (e1, e2) = (p.positions[b] - p.positions[a], p.positions[c] - p.positions[a]);
        let (d1, d2) = (p.uvs[b] - p.uvs[a], p.uvs[c] - p.uvs[a]);
        let det = d1.x * d2.y - d1.y * d2.x;
        if det.abs() < 1e-18 {
            continue;
        }
        // Weighted by area: the cross product's length, over det.
        let dpdu = (e1 * d2.y - e2 * d1.y) * det.signum();
        let dpdv = (e2 * d1.x - e1 * d2.x) * det.signum();
        for v in [a, b, c] {
            tu[v] += dpdu;
            tv[v] += dpdv;
        }
    }
    (0..p.positions.len())
        .map(|v| {
            let n = p.normals[v].normalize_or(DVec3::Y);
            let t = (tu[v] - n * n.dot(tu[v])).try_normalize().unwrap_or_else(|| n.any_orthonormal_vector());
            let w = if n.cross(t).dot(tv[v]) < 0.0 { -1.0 } else { 1.0 };
            [t.x, t.y, t.z, w]
        })
        .collect()
}

#[cfg(test)]
mod tests {

    #[test]
    fn the_eye_texture_is_the_same_four_discs_on_every_character() {
        let a = eye_image();
        assert_eq!(a.len(), (EYE_SIZE * EYE_SIZE * 3) as usize);
        assert_eq!(a, eye_image());
        // A pupil's quarter is dark (0.05 linear, 64 in sRGB), a sclera's
        // light.
        let at = |x: u32, y: u32| a[((y * EYE_SIZE + x) * 3) as usize];
        let q = EYE_SIZE / 4;
        assert!(at(q, q) > 200, "{}", at(q, q));
        assert!(at(q, 3 * q) < 80, "{}", at(q, 3 * q));
    }

    #[test]
    fn an_eye_projects_into_its_own_quarter() {
        let e = EyeProj {
            centre: DVec3::ZERO,
            forward: DVec3::Z,
            up: DVec3::Y,
            radius: 0.01,
            quad: 1,
        };
        for p in [DVec3::new(0.0, 0.0, 0.01), DVec3::new(0.01, 0.0, 0.0), DVec3::new(-0.02, 0.02, -0.01)] {
            for uv in [e.uv(p), e.mirrored().uv(DVec3::new(-p.x, p.y, p.z))] {
                assert!(uv.x > 0.5 && uv.x < 1.0 && uv.y > 0.0 && uv.y < 0.5, "{uv:?}");
            }
        }
        assert!((e.uv(DVec3::new(0.0, 0.0, 0.01)) - DVec2::new(0.75, 0.25)).length() < 1e-12);
    }

    #[test]
    fn a_wing_mark_paints_only_near_its_sheet() {
        use crate::file::{Mark, MarkShape};
        let base = DVec3::splat(0.5);
        let marks = [Mark {
            normal: DVec3::Z,
            shape: MarkShape::Spot { centre: DVec3::ZERO, radius: 0.1, colors: vec![[0, 0, 0], [255, 255, 255]] },
        }];
        assert_eq!(paint(&marks, DVec3::new(0.0, 0.0, 0.001), base), DVec3::ONE);
        assert_eq!(paint(&marks, DVec3::new(0.08, 0.0, 0.0), base), DVec3::ZERO);
        assert_eq!(paint(&marks, DVec3::new(0.3, 0.0, 0.0), base), base);
        assert_eq!(paint(&marks, DVec3::new(0.0, 0.0, 0.2), base), base);
    }
    use super::*;

    #[test]
    fn details_stay_in_range_and_mail_has_gaps() {
        for d in [
            Detail::Cloth,
            Detail::Quilted,
            Detail::Leather,
            Detail::Hammered,
            Detail::Chainmail,
            Detail::Fur,
            Detail::Scales,
            Detail::Facets,
        ] {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for i in 0..400 {
                let m = DVec2::new(i as f64 * 0.00037, (i * 7 % 400) as f64 * 0.00041);
                let (h, tint, _) = detail(d, m);
                assert!((0.0..=1.0).contains(&h), "{d:?} height {h}");
                assert!(tint > 0.0 && tint < 1.3, "{d:?} tint {tint}");
                lo = lo.min(h);
                hi = hi.max(h);
            }
            assert!(hi - lo > 0.2, "{d:?} barely varies: {lo}..{hi}");
        }
        // Between rings, mail is open.
        assert!(detail(Detail::Chainmail, DVec2::new(0.5 * RING_STEP, 0.5 * RING_STEP)).0 < 0.01);
    }

    #[test]
    fn box_projection_is_not_mirrored() {
        // A triangle facing each axis keeps its winding when flattened.
        for n in [DVec3::X, DVec3::NEG_X, DVec3::Y, DVec3::NEG_Y, DVec3::Z, DVec3::NEG_Z] {
            let u = n.any_orthonormal_vector();
            let v = n.cross(u);
            let tri = [DVec3::ZERO, u, v];
            let f = tri.map(|q| project(n, q).1);
            // Image rows run down, so a face seen from outside winds
            // clockwise in the atlas.
            assert!((f[1] - f[0]).perp_dot(f[2] - f[0]) < 0.0, "{n}");
        }
    }
}
