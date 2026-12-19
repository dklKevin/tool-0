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
/// Triangles per BVH leaf.
const LEAF: usize = 4;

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

#[derive(Debug, Clone, Copy)]
struct Node {
    min: DVec3,
    max: DVec3,
    /// A leaf's first triangle, or an inner node's first child (the second
    /// follows it).
    first: u32,
    /// Triangles in a leaf; 0 for an inner node.
    count: u32,
}

/// A bounding volume tree over every triangle, for rays.
struct Bvh {
    nodes: Vec<Node>,
    tris: Vec<[DVec3; 3]>,
}

impl Bvh {
    fn new(parts: &[BuiltPart]) -> Self {
        let mut tris: Vec<[DVec3; 3]> = parts
            .iter()
            .flat_map(|p| p.triangles.iter().map(|t| t.map(|i| p.positions[i as usize])))
            .collect();
        let mut nodes = vec![Node {
            min: DVec3::ZERO,
            max: DVec3::ZERO,
            first: 0,
            count: 0,
        }];
        let n = tris.len();
        Self::split(&mut nodes, &mut tris, 0, 0, n);
        Bvh { nodes, tris }
    }

    fn split(nodes: &mut Vec<Node>, tris: &mut [[DVec3; 3]], node: usize, start: usize, end: usize) {
        let (mut min, mut max) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
        let (mut cmin, mut cmax) = (min, max);
        for t in &tris[start..end] {
            for p in t {
                min = min.min(*p);
                max = max.max(*p);
            }
            let c = (t[0] + t[1] + t[2]) / 3.0;
            cmin = cmin.min(c);
            cmax = cmax.max(c);
        }
        nodes[node].min = min;
        nodes[node].max = max;
        if end - start <= LEAF {
            nodes[node].first = start as u32;
            nodes[node].count = (end - start) as u32;
            return;
        }
        let ext = cmax - cmin;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let key = |t: &[DVec3; 3]| (t[0][axis] + t[1][axis] + t[2][axis]) / 3.0;
        tris[start..end].sort_by(|a, b| key(a).total_cmp(&key(b)));
        let mid = (start + end) / 2;
        let left = nodes.len();
        let blank = Node {
            min: DVec3::ZERO,
            max: DVec3::ZERO,
            first: 0,
            count: 0,
        };
        nodes.push(blank);
        nodes.push(blank);
        nodes[node].first = left as u32;
        nodes[node].count = 0;
        Self::split(nodes, tris, left, start, mid);
        Self::split(nodes, tris, left + 1, mid, end);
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
            if let Some(dist) = self.nearest(origin, d, reach) {
                hidden += 1.0 - dist / reach;
            }
        }
        hidden / RAYS.len() as f64
    }

    /// Distance to the nearest triangle along the ray, within `reach`.
    fn nearest(&self, o: DVec3, d: DVec3, reach: f64) -> Option<f64> {
        let inv = DVec3::ONE / d;
        let mut best = reach;
        let mut hit = false;
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let node = self.nodes[i];
            if !slab(node.min, node.max, o, inv, best) {
                continue;
            }
            if node.count > 0 {
                let s = node.first as usize;
                for tri in &self.tris[s..s + node.count as usize] {
                    if let Some(t) = ray_triangle(o, d, tri)
                        && t < best
                    {
                        best = t;
                        hit = true;
                    }
                }
            } else {
                stack.push(node.first as usize);
                stack.push(node.first as usize + 1);
            }
        }
        hit.then_some(best)
    }
}

/// Whether the ray from `o` (direction with inverse `inv`) enters the box
/// before `far`.
fn slab(min: DVec3, max: DVec3, o: DVec3, inv: DVec3, far: f64) -> bool {
    let a = (min - o) * inv;
    let b = (max - o) * inv;
    let lo = a.min(b).max_element().max(0.0);
    let hi = a.max(b).min_element().min(far);
    lo <= hi
}

/// Distance along the ray to the triangle, if it crosses it ahead.
fn ray_triangle(o: DVec3, d: DVec3, t: &[DVec3; 3]) -> Option<f64> {
    let e1 = t[1] - t[0];
    let e2 = t[2] - t[0];
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-14 {
        return None;
    }
    let inv = 1.0 / det;
    let s = o - t[0];
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = d.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let dist = e2.dot(q) * inv;
    (dist > 0.0).then_some(dist)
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

    #[test]
    fn a_ray_hits_a_triangle_ahead_and_not_behind() {
        let tri = [DVec3::new(-1.0, -1.0, 2.0), DVec3::new(1.0, -1.0, 2.0), DVec3::new(0.0, 1.0, 2.0)];
        assert!((ray_triangle(DVec3::ZERO, DVec3::Z, &tri).unwrap() - 2.0).abs() < 1e-12);
        assert!(ray_triangle(DVec3::ZERO, -DVec3::Z, &tri).is_none());
    }
}
