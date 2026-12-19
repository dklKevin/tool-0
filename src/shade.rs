//! Baked shading: a colour per vertex that multiplies its material's base
//! colour (glTF `COLOR_0`), so the character reads as lit in any viewer.
//!
//! Three terms, each a brightness:
//!
//! - crevices: how much of the sky over a vertex the character itself hides
//!   nearby (ambient occlusion), from fixed rays against every triangle.
//!   Armpits, the gaps between fingers, under hair and round the eyes go
//!   darker.
//! - edges: how sharply the surface bends outward there. Tight convex
//!   curves (knuckles, the nose, hems) catch more light; hollows less.
//! - gradient: from the feet to the top of the head, so the eye goes to the
//!   face.
//!
//! The product is held to 0..1, as `COLOR_0` must be. Everything runs in a
//! fixed order with fixed ray directions, so a file always bakes the same.

use std::collections::HashMap;

use glam::DVec3;

use crate::BuiltPart;
use crate::file::Shading;

/// Ray directions round a vertex's normal (z), spread evenly and weighted
/// toward the normal as light falls, written out so every build agrees.
const RAYS: [[f64; 3]; 32] = [
    [0.125000000, 0.000000000, 0.992156742],
    [-0.159645045, 0.146247939, 0.976281209],
    [0.024436233, -0.278438271, 0.960143218],
    [0.201222239, 0.262458779, 0.943729304],
    [-0.369267557, -0.065318231, 0.927024811],
    [0.349802466, -0.222515696, 0.910013736],
    [-0.117002079, 0.435241902, 0.892678554],
    [-0.223135654, -0.429634123, 0.875000000],
    [0.484115115, 0.176798064, 0.856956825],
    [-0.503641109, 0.207895728, 0.838525492],
    [0.242788294, -0.518824483, 0.819679816],
    [0.179414374, 0.572001296, 0.800390530],
    [-0.540757006, -0.313379738, 0.780624750],
    [0.634369523, -0.139464360, 0.760345316],
    [-0.387145845, 0.550675126, 0.739509973],
    [-0.089439655, -0.690199644, 0.718070331],
    [0.549071757, 0.462758258, 0.695970545],
    [-0.738878471, 0.030554945, 0.673145601],
    [0.538955125, -0.536332334, 0.649519053],
    [-0.036058186, 0.779791515, 0.625000000],
    [-0.512817532, -0.614526793, 0.599478940],
    [0.812359593, 0.109301834, 0.572821962],
    [-0.688310641, 0.478908616, 0.544862368],
    [0.188086057, -0.836061382, 0.515388203],
    [0.435033266, 0.759191055, 0.484122918],
    [-0.850448410, -0.271316239, 0.450693909],
    [0.826102401, -0.381680263, 0.414578099],
    [-0.357888202, 0.855155562, 0.375000000],
    [-0.319407334, -0.888033758, 0.330718914],
    [0.849908635, 0.446688159, 0.279508497],
    [-0.944034646, 0.248844503, 0.216506351],
    [0.536595808, -0.834529771, 0.125000000],
];

/// How far occluding rays reach, against the character's height.
pub const REACH: f64 = 0.06;
/// A surface curving round this share of the character's height counts as
/// a full edge (or a full hollow).
pub const EDGE_RADIUS: f64 = 0.012;
/// Occlusion is strengthened this much before `crevices` scales it, so a
/// half-hidden crease reads as dark.
const OCCLUSION_GAIN: f64 = 1.6;

/// Bakes `colors` for every built part.
pub fn bake(shading: &Shading, parts: &mut [BuiltPart]) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in parts.iter() {
        for v in &p.positions {
            lo = lo.min(v.y);
            hi = hi.max(v.y);
        }
    }
    let height = (hi - lo).max(1e-6);
    let bvh = Bvh::new(parts);
    let reach = REACH * height;
    let curvature = curvature(parts);
    // Per surface vertex: (tone, occlusion, edge).
    let mut done: HashMap<(usize, u32), (f64, f64, f64)> = HashMap::new();
    for p in parts.iter_mut() {
        let shades: Vec<(f64, f64, f64)> = (0..p.positions.len())
            .map(|v| {
                let key = (p.surface, p.surface_vertex[v]);
                *done.entry(key).or_insert_with(|| {
                    let (q, n) = (p.positions[v], p.normals[v].normalize_or(DVec3::Y));
                    let occluded = bvh.occlusion(q, n, reach, height);
                    let ao = 1.0 - shading.crevices * (occluded * OCCLUSION_GAIN).min(1.0);
                    let bend = (curvature.get(&key).copied().unwrap_or(0.0) * EDGE_RADIUS * height).clamp(-1.0, 1.0);
                    let edge = 1.0 + shading.edges * bend;
                    let u = (q.y - lo) / height;
                    let gradient = shading.gradient[0] + (shading.gradient[1] - shading.gradient[0]) * u;
                    (edge * gradient, ao, bend.max(0.0))
                })
            })
            .collect();
        p.colors = shades.iter().map(|&(tone, ao, _)| DVec3::splat((ao * tone).clamp(0.0, 1.0))).collect();
        p.tone = shades.iter().map(|s| s.0).collect();
        p.occlusion = shades.iter().map(|s| s.1).collect();
        p.edge = shades.iter().map(|s| s.2).collect();
    }
}

/// Mean curvature at each surface vertex, positive where the surface bends
/// outward: over its edges, the change in normal along the edge against
/// the edge's length squared (1 / r on a ball of radius r).
fn curvature(parts: &[BuiltPart]) -> HashMap<(usize, u32), f64> {
    let mut sum: HashMap<(usize, u32), (f64, u32)> = HashMap::new();
    for p in parts {
        for t in &p.triangles {
            for k in 0..3 {
                let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                let d = p.positions[a] - p.positions[b];
                let l2 = d.length_squared();
                if l2 < 1e-18 {
                    continue;
                }
                let c = (p.normals[a] - p.normals[b]).dot(d) / l2;
                for v in [a, b] {
                    let e = sum.entry((p.surface, p.surface_vertex[v])).or_default();
                    e.0 += c;
                    e.1 += 1;
                }
            }
        }
    }
    sum.into_iter().map(|(k, (s, n))| (k, s / f64::from(n.max(1)))).collect()
}

/// The character's triangles, for occlusion rays.
struct Bvh(crate::bvh::Bvh);

impl Bvh {
    fn new(parts: &[BuiltPart]) -> Self {
        let tris = parts
            .iter()
            .flat_map(|p| p.triangles.iter().map(|t| t.map(|i| p.positions[i as usize])))
            .collect();
        Bvh(crate::bvh::Bvh::new(tris))
    }

    /// The share of the sky over `q` (facing `n`) hidden within `reach`,
    /// each hit counting less the farther it is.
    fn occlusion(&self, q: DVec3, n: DVec3, reach: f64, height: f64) -> f64 {
        let t = n.any_orthonormal_vector();
        let b = n.cross(t);
        let origin = q + n * (1e-4 * height);
        let mut hidden = 0.0;
        for r in RAYS {
            let d = t * r[0] + b * r[1] + n * r[2];
            if let Some(hit) = self.0.nearest(origin, d, reach) {
                hidden += 1.0 - hit.dist / reach;
            }
        }
        hidden / RAYS.len() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rays_are_unit_and_face_up() {
        for r in RAYS {
            let v = DVec3::from_array(r);
            assert!((v.length() - 1.0).abs() < 1e-8 && v.z > 0.0);
        }
    }
}
