//! The bend test: what bending each joint does to the skin.
//!
//! Every joint that bends skin (some vertex follows both it, or a joint
//! below it, and a joint that is not) is turned 45 degrees each way about
//! two axes across its bone, one joint at a time. A twist bone's driver is
//! also twisted a quarter turn each way, its twist bones by their shares.
//! Each pose is skinned as an engine skins the GLB, by linear blending of
//! its weights, and measured near the joint:
//!
//! - pinch: the smallest ratio of a blended vertex's distance from the
//!   skeleton, posed against rest. Linear blending pulls skin on the inside
//!   of a bend in toward the bones, and a twisted limb in toward its axis:
//!   1 is none, 0 collapses onto the bone. Weights that blend over a wide
//!   stretch pinch more; weights that switch sharply overlap more.
//! - overlap: pairs of triangles that cross in the pose but not at rest, at
//!   least one of them where the skin blends across the joint, so the skin
//!   folds through itself. A limb that swings into the body without
//!   bending skin is a question of how far the joint turns, not of skin.
//! - stretch: the shortest and longest edge, posed against rest.
//!
//! Each surface is tested on its own; separate parts may overlap by design.

use std::collections::{BTreeMap, HashSet};

use glam::{DMat4, DQuat, DVec3};

use crate::BuiltPart;
use crate::file::Character;
use crate::pose;
use crate::skin::Influence;

/// The zone measured round a joint reaches this many times as far as its
/// farthest blended vertex.
const ZONE: f64 = 1.5;

/// What bending one joint did, at its worst over its poses.
#[derive(Debug, Clone, PartialEq)]
pub struct JointBend {
    pub joint: usize,
    pub pinch: f64,
    pub overlaps: usize,
    pub stretch: [f64; 2],
}

/// The whole test: every joint tested, worst first by pinch.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Bend {
    pub joints: Vec<JointBend>,
}

impl Bend {
    /// The joint that pinches most, and by how much.
    pub fn worst_pinch(&self) -> Option<&JointBend> {
        self.joints.iter().min_by(|a, b| a.pinch.total_cmp(&b.pinch).then(a.joint.cmp(&b.joint)))
    }

    /// The joint whose bend folds the most triangles through each other.
    pub fn worst_overlap(&self) -> Option<&JointBend> {
        self.joints
            .iter()
            .max_by(|a, b| a.overlaps.cmp(&b.overlaps).then(b.joint.cmp(&a.joint)))
    }

    /// Shortest and longest edge over every pose, against rest.
    pub fn stretch(&self) -> [f64; 2] {
        self.joints.iter().fold([1.0, 1.0], |s, j| [s[0].min(j.stretch[0]), s[1].max(j.stretch[1])])
    }
}

/// One closed surface: its vertices, their weights, and its triangles.
struct Surface {
    positions: Vec<DVec3>,
    influences: Vec<Influence>,
    triangles: Vec<[u32; 3]>,
    /// Each vertex's distance from the skeleton at rest.
    depth: Vec<f64>,
}

fn surfaces(parts: &[BuiltPart]) -> Vec<Surface> {
    let mut by_id: BTreeMap<usize, Surface> = BTreeMap::new();
    for p in parts {
        let s = by_id.entry(p.surface).or_insert_with(|| Surface {
            positions: Vec::new(),
            influences: Vec::new(),
            triangles: Vec::new(),
            depth: Vec::new(),
        });
        for (k, &sv) in p.surface_vertex.iter().enumerate() {
            let sv = sv as usize;
            if s.positions.len() <= sv {
                s.positions.resize(sv + 1, DVec3::ZERO);
                s.influences.resize(
                    sv + 1,
                    Influence {
                        joints: [0; 4],
                        weights: [0.0; 4],
                    },
                );
            }
            s.positions[sv] = p.positions[k];
            s.influences[sv] = p.influences[k];
        }
        s.triangles
            .extend(p.triangles.iter().map(|t| t.map(|i| p.surface_vertex[i as usize])));
    }
    by_id.into_values().collect()
}

/// The skeleton as line segments, each end carried by a joint: every bone
/// (not those from the root, nor twist bones, which lie along a bone), and
/// past each end joint as far along its bone as the skin it carries.
struct Bones {
    ends: Vec<[(usize, DVec3); 2]>,
}

impl Bones {
    fn new(ch: &Character, surfaces: &[Surface], is_twist: &[bool]) -> Self {
        let n = ch.joints.len();
        let mut has_child = vec![false; n];
        for k in 0..n {
            if let Some(p) = ch.joints[k].parent.filter(|_| !is_twist[k]) {
                has_child[p] = true;
            }
        }
        let mut ends = Vec::new();
        for k in 1..n {
            let Some(p) = ch.joints[k].parent else { continue };
            if p == 0 || is_twist[k] {
                continue;
            }
            let (a, b) = (ch.joints[p].world, ch.joints[k].world);
            ends.push([(p, a), (k, b)]);
            let Some(dir) = (b - a).try_normalize().filter(|_| !has_child[k]) else {
                continue;
            };
            let reach = surfaces
                .iter()
                .flat_map(|s| s.positions.iter().zip(&s.influences))
                .filter(|(_, i)| (0..4).any(|t| i.weights[t] > 0.0 && usize::from(i.joints[t]) == k))
                .map(|(q, _)| (*q - b).dot(dir))
                .fold(0.0, f64::max);
            if reach > 0.0 {
                ends.push([(k, b), (k, b + dir * reach)]);
            }
        }
        Bones { ends }
    }

    fn rest(&self) -> Vec<[DVec3; 2]> {
        self.ends.iter().map(|e| [e[0].1, e[1].1]).collect()
    }

    fn posed(&self, m: &[DMat4]) -> Vec<[DVec3; 2]> {
        self.ends
            .iter()
            .map(|e| [m[e[0].0].transform_point3(e[0].1), m[e[1].0].transform_point3(e[1].1)])
            .collect()
    }

    /// Distance from `q` to the nearest segment with an end on a joint the
    /// vertex follows, so that a bone it does not follow, swinging close,
    /// is not taken for pinching.
    fn depth(&self, q: DVec3, i: &Influence, segments: &[[DVec3; 2]]) -> f64 {
        let follows = |j: usize| (0..4).any(|t| i.weights[t] > 0.0 && usize::from(i.joints[t]) == j);
        self.ends
            .iter()
            .zip(segments)
            .filter(|(e, _)| follows(e[0].0) || follows(e[1].0))
            .map(|(_, &[a, b])| {
                let ab = b - a;
                let len2 = ab.length_squared();
                let t = if len2 > 0.0 { ((q - a).dot(ab) / len2).clamp(0.0, 1.0) } else { 0.0 };
                q.distance(a + ab * t)
            })
            .fold(f64::INFINITY, f64::min)
    }
}

/// A pose to test: local rotations, the joints that move with the bent one
/// (by group), and the joint it turns about.
struct Pose {
    local: Vec<DQuat>,
    group: Vec<u32>,
    pivot: DVec3,
}

fn subtree(ch: &Character, j: usize) -> Vec<u32> {
    let mut group = vec![0u32; ch.joints.len()];
    for k in 0..ch.joints.len() {
        group[k] = u32::from(k == j || ch.joints[k].parent.is_some_and(|p| group[p] == 1));
    }
    group
}

/// [`subtree`], with each twist bone that `j` drives in a group of its own:
/// they turn by their own shares when `j` twists.
fn twisting(ch: &Character, j: usize) -> Vec<u32> {
    let mut group = subtree(ch, j);
    for (g, t) in ch.twists.iter().filter(|t| t.driver == j).enumerate() {
        group[t.joint] = 2 + g as u32;
    }
    group
}

/// The poses for joint `j`: 45 degrees each way about two axes across its
/// bone, and a quarter turn each way if it drives twist bones.
fn poses_for(ch: &Character, j: usize, is_twist: &[bool]) -> Vec<Pose> {
    let count = ch.joints.len();
    let at = ch.joints[j].world;
    let children: Vec<DVec3> = (0..count)
        .filter(|&k| ch.joints[k].parent == Some(j) && !is_twist[k])
        .filter_map(|k| (ch.joints[k].world - at).try_normalize())
        .collect();
    let bone = children
        .iter()
        .copied()
        .fold(DVec3::ZERO, |a, b| a + b)
        .try_normalize()
        .or_else(|| ch.joints[j].parent.and_then(|p| (at - ch.joints[p].world).try_normalize()))
        .unwrap_or(DVec3::Y);
    let u = bone.any_orthonormal_vector();
    let v = bone.cross(u);
    let group = subtree(ch, j);
    // sin 22.5 and cos 22.5 degrees, from square roots only, so that debug
    // and release builds agree: a 45 degree turn.
    let r2 = 2.0_f64.sqrt();
    let (sin, cos) = (0.5 * (2.0 - r2).sqrt(), 0.5 * (2.0 + r2).sqrt());
    let mut out = Vec::new();
    for axis in [u, v] {
        for sign in [1.0, -1.0] {
            let mut local = vec![DQuat::IDENTITY; count];
            let a = axis * (sign * sin);
            local[j] = DQuat::from_xyzw(a.x, a.y, a.z, cos);
            out.push(Pose {
                local,
                group: group.clone(),
                pivot: at,
            });
        }
    }
    let twists: Vec<_> = ch.twists.iter().filter(|t| t.driver == j).collect();
    if let Some(first) = twists.first() {
        let axis = (at - ch.joints[first.on].world).normalize();
        let group = twisting(ch, j);
        let r = 0.5_f64.sqrt();
        for sign in [1.0, -1.0] {
            let mut local = vec![DQuat::IDENTITY; count];
            let a = axis * (sign * r);
            local[j] = DQuat::from_xyzw(a.x, a.y, a.z, r);
            for t in &twists {
                local[t.joint] = DQuat::from_axis_angle(axis, sign * t.share * std::f64::consts::FRAC_PI_2);
            }
            out.push(Pose {
                local,
                group: group.clone(),
                pivot: at,
            });
        }
    }
    out
}

fn groups_of(i: &Influence, group: &[u32]) -> (u32, bool) {
    let mut first = None;
    let mut mixed = false;
    for k in 0..4 {
        if i.weights[k] > 0.0 {
            let g = group[i.joints[k] as usize];
            match first {
                None => first = Some(g),
                Some(f) if f != g => mixed = true,
                _ => {}
            }
        }
    }
    (first.unwrap_or(0), mixed)
}

fn skin(p: DVec3, i: &Influence, m: &[DMat4]) -> DVec3 {
    let mut q = DVec3::ZERO;
    for k in 0..4 {
        if i.weights[k] > 0.0 {
            q += m[i.joints[k] as usize].transform_point3(p) * f64::from(i.weights[k]);
        }
    }
    q
}

/// Runs the bend test over every surface.
pub fn run(ch: &Character, parts: &[BuiltPart]) -> Bend {
    let is_twist: Vec<bool> = (0..ch.joints.len()).map(|j| ch.twists.iter().any(|t| t.joint == j)).collect();
    let mut surfaces = surfaces(parts);
    let bones = Bones::new(ch, &surfaces, &is_twist);
    let rest = bones.rest();
    for s in &mut surfaces {
        s.depth = s
            .positions
            .iter()
            .zip(&s.influences)
            .map(|(&q, i)| bones.depth(q, i, &rest))
            .collect();
    }
    let mut joints = Vec::new();
    for j in 1..ch.joints.len() {
        if is_twist[j] {
            continue;
        }
        let group = twisting(ch, j);
        let bends = surfaces
            .iter()
            .any(|s| s.influences.iter().any(|i| groups_of(i, &group).1));
        if !bends {
            continue;
        }
        let poses = poses_for(ch, j, &is_twist);
        let mut result = JointBend {
            joint: j,
            pinch: 1.0,
            overlaps: 0,
            stretch: [1.0, 1.0],
        };
        for s in &surfaces {
            measure(s, &poses, ch, &bones, &mut result);
        }
        joints.push(result);
    }
    Bend { joints }
}

fn measure(s: &Surface, poses: &[Pose], ch: &Character, bones: &Bones, out: &mut JointBend) {
    // The zone round the joint: as far as its blended vertices, and more.
    let base = &poses[0];
    let blended: Vec<usize> = (0..s.positions.len())
        .filter(|&v| poses.iter().any(|p| groups_of(&s.influences[v], &p.group).1))
        .collect();
    if blended.is_empty() {
        return;
    }
    let reach = blended
        .iter()
        .map(|&v| s.positions[v].distance(base.pivot))
        .fold(0.0, f64::max)
        * ZONE;
    let zone: Vec<[u32; 3]> = s
        .triangles
        .iter()
        .copied()
        .filter(|t| t.iter().any(|&v| s.positions[v as usize].distance(base.pivot) <= reach))
        .collect();
    let rest_crossing = crossings(&zone, &s.positions);

    let mut posed = s.positions.clone();
    for p in poses {
        let m = pose::skinning(&ch.joints, &p.local);
        let mut moved: Vec<usize> = Vec::new();
        for v in 0..s.positions.len() {
            let (g, mixed) = groups_of(&s.influences[v], &p.group);
            if mixed || g != 0 {
                posed[v] = skin(s.positions[v], &s.influences[v], &m);
                moved.push(v);
            } else {
                posed[v] = s.positions[v];
            }
        }
        // Pinch over this pose's blended vertices.
        let segments = bones.posed(&m);
        for v in (0..s.positions.len()).filter(|&v| groups_of(&s.influences[v], &p.group).1) {
            let rest = s.depth[v];
            if rest.is_finite() && rest > 1e-9 {
                let r = bones.depth(posed[v], &s.influences[v], &segments) / rest;
                out.pinch = out.pinch.min(r);
            }
        }
        // Edges in the zone.
        for t in &zone {
            for k in 0..3 {
                let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                let rest = s.positions[a].distance(s.positions[b]);
                if rest > 1e-12 {
                    let r = posed[a].distance(posed[b]) / rest;
                    out.stretch = [out.stretch[0].min(r), out.stretch[1].max(r)];
                }
            }
        }
        let blends = |t: u32| {
            zone[t as usize]
                .iter()
                .any(|&v| groups_of(&s.influences[v as usize], &p.group).1)
        };
        let crossing = crossings(&zone, &posed);
        let new = crossing
            .iter()
            .filter(|pair| !rest_crossing.contains(pair) && (blends(pair.0) || blends(pair.1)))
            .count();
        out.overlaps = out.overlaps.max(new);
        for v in moved {
            posed[v] = s.positions[v];
        }
    }
}

/// Pairs of triangles (by index into `tris`) that cross each other, not
/// counting neighbours that share a vertex.
fn crossings(tris: &[[u32; 3]], positions: &[DVec3]) -> HashSet<(u32, u32)> {
    let corners = |t: &[u32; 3]| t.map(|v| positions[v as usize]);
    let mut boxes: Vec<(f64, f64, DVec3, DVec3, usize)> = tris
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let c = corners(t);
            let lo = c[0].min(c[1]).min(c[2]);
            let hi = c[0].max(c[1]).max(c[2]);
            (lo.x, hi.x, lo, hi, i)
        })
        .collect();
    boxes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.4.cmp(&b.4)));
    let mut out = HashSet::new();
    let mut active: Vec<usize> = Vec::new();
    for k in 0..boxes.len() {
        let (lo_x, _, lo, hi, i) = boxes[k];
        active.retain(|&a| boxes[a].1 >= lo_x);
        for &a in &active {
            let (_, _, alo, ahi, ai) = boxes[a];
            if alo.y > hi.y || ahi.y < lo.y || alo.z > hi.z || ahi.z < lo.z {
                continue;
            }
            let (ta, tb) = (tris[ai], tris[i]);
            if ta.iter().any(|v| tb.contains(v)) {
                continue;
            }
            if tri_tri(&corners(&ta), &corners(&tb)) {
                out.insert((ai.min(i) as u32, ai.max(i) as u32));
            }
        }
        active.push(k);
    }
    out
}

/// Whether two triangles cross (Möller, 1997). Triangles that only touch,
/// or lie in one plane, do not count.
fn tri_tri(a: &[DVec3; 3], b: &[DVec3; 3]) -> bool {
    let scale = [a[1] - a[0], a[2] - a[0], b[1] - b[0], b[2] - b[0]]
        .iter()
        .fold(0.0_f64, |m, e| m.max(e.length()));
    let side = |n: DVec3, o: DVec3, p: &[DVec3; 3]| {
        let eps = 1e-9 * n.length() * scale;
        p.map(|q| {
            let d = n.dot(q - o);
            if d.abs() < eps { 0.0 } else { d }
        })
    };
    let n2 = (b[1] - b[0]).cross(b[2] - b[0]);
    let da = side(n2, b[0], a);
    if (da[0] > 0.0 && da[1] > 0.0 && da[2] > 0.0) || (da[0] < 0.0 && da[1] < 0.0 && da[2] < 0.0) {
        return false;
    }
    let n1 = (a[1] - a[0]).cross(a[2] - a[0]);
    let db = side(n1, a[0], b);
    if (db[0] > 0.0 && db[1] > 0.0 && db[2] > 0.0) || (db[0] < 0.0 && db[1] < 0.0 && db[2] < 0.0) {
        return false;
    }
    if da == [0.0; 3] || db == [0.0; 3] {
        return false;
    }
    let d = n1.cross(n2);
    let axis = if d.x.abs() >= d.y.abs() && d.x.abs() >= d.z.abs() {
        0
    } else if d.y.abs() >= d.z.abs() {
        1
    } else {
        2
    };
    let (Some(ia), Some(ib)) = (interval(a.map(|p| p[axis]), da), interval(b.map(|p| p[axis]), db)) else {
        return false;
    };
    ia.1.min(ib.1) - ia.0.max(ib.0) > 1e-9 * scale
}

/// Where a triangle crosses the other's plane, along the line both planes
/// share: the interval between its two edge crossings.
fn interval(p: [f64; 3], d: [f64; 3]) -> Option<(f64, f64)> {
    let cut = |lone: usize, o1: usize, o2: usize| {
        let t1 = p[lone] + (p[o1] - p[lone]) * d[lone] / (d[lone] - d[o1]);
        let t2 = p[lone] + (p[o2] - p[lone]) * d[lone] / (d[lone] - d[o2]);
        Some((t1.min(t2), t1.max(t2)))
    };
    if d[0] * d[1] > 0.0 {
        cut(2, 0, 1)
    } else if d[0] * d[2] > 0.0 {
        cut(1, 0, 2)
    } else if d[1] * d[2] > 0.0 || d[0] != 0.0 {
        cut(0, 1, 2)
    } else if d[1] != 0.0 {
        cut(1, 0, 2)
    } else if d[2] != 0.0 {
        cut(2, 0, 1)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [DVec3; 3] {
        [DVec3::from_array(a), DVec3::from_array(b), DVec3::from_array(c)]
    }

    #[test]
    fn crossing_triangles_are_found_and_others_not() {
        let flat = tri([-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]);
        let through = tri([0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.2, 1.0, 0.1]);
        let above = tri([0.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.2, 1.0, 0.1]);
        let beside = tri([5.0, -1.0, 0.0], [5.0, 1.0, 0.0], [5.2, 1.0, 0.1]);
        assert!(tri_tri(&flat, &through) && tri_tri(&through, &flat));
        assert!(!tri_tri(&flat, &above));
        assert!(!tri_tri(&flat, &beside));
        // Touching at one point is not crossing.
        let touch = tri([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 1.0, 0.1]);
        assert!(!tri_tri(&flat, &touch));
    }
}
