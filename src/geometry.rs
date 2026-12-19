//! Part geometry: builds each part's low-polygon quad cage around its bones.
//!
//! `sweep`: cross-sections placed along a centre line (a chain of joints, or
//! a path on one joint), joined into rings of quads and closed with a cap at
//! the start and a cap, point or claw at the end (see [`crate::ends`]).
//! Section rings and `rect` corners may carry creases. Sweeps that join
//! another are built into its mesh by [`crate::hub`].
//! `sheet`: a thin closed slab, such as a fin, spread between rays on a
//! sweep's spine.
//! UVs come from construction.

use std::collections::HashMap;
use std::f64::consts::PI;

use glam::{DQuat, DVec2, DVec3};

use crate::file::{BindMode, Joint, Part, Shell, Sheet};

/// UV layout. A sweep's side fills the texture from `SIDE_V0` to 1 in V
/// (U runs once round the ring, V along the spine); its two end caps are
/// discs in the strip above. A sheet's top face fills U 0 to 0.5 and its
/// bottom face U 0.5 to 1, both with V along the rays from base to tip; its
/// rim is a band in the strip above.
pub mod uv {
    use glam::DVec2;

    pub const SIDE_V0: f64 = 0.25;
    pub const CAP_RADIUS: f64 = 0.1;
    pub const CAP_START: DVec2 = DVec2::new(0.125, 0.125);
    pub const CAP_END: DVec2 = DVec2::new(0.375, 0.125);
    pub const RIM_V: (f64, f64) = (0.05, 0.2);

    /// V coordinate on a sweep's side for spine position `t`, or on a
    /// sheet's face for the fraction `t` along a ray (both 0 to 1).
    pub fn side_v(t: f64) -> f64 {
        SIDE_V0 + (1.0 - SIDE_V0) * t
    }
}

/// How many joints a hand may make that a cage vertex can carry a share
/// of: a mitten uses two (fingers, thumb); a hand of fingers three for the
/// thumb and three for each of up to four fingers.
pub const HAND_CHANNELS: usize = 15;
/// A cage vertex's share of each of its hand's joints, by channel.
pub type Share = [f64; HAND_CHANNELS];
/// No share of any hand joint.
pub const NO_SHARE: Share = [0.0; HAND_CHANNELS];

/// A closed polygon cage, faces counter-clockwise seen from outside.
#[derive(Debug, Clone)]
pub struct Cage {
    pub positions: Vec<DVec3>,
    pub faces: Vec<Vec<u32>>,
    /// One UV per face corner: face by face, corner by corner.
    pub corner_uvs: Vec<DVec2>,
    /// Distance along the spine each vertex belongs to, in metres (for a
    /// sheet, along its host's spine).
    pub spine_s: Vec<f64>,
    /// Creased edges: two vertex indices and a sharpness.
    pub creases: Vec<(u32, u32, f64)>,
    /// For a joined mesh, which of its sweeps built each vertex (0 is the
    /// host) and each face; empty when one part built everything.
    pub owner: Vec<u32>,
    pub face_owner: Vec<u32>,
    /// Each vertex's share of its hand's joints; empty when no vertex has
    /// any.
    pub hand: Vec<Share>,
    /// Each face's material where it is not its owner's, such as a socket's
    /// eyelids in the host's skin; empty when every face takes its owner's.
    pub face_material: Vec<Option<usize>>,
}

/// A cage under construction: vertices with their spine distance, faces
/// with one UV per corner, and creases.
#[derive(Debug, Clone, Default)]
pub(crate) struct Builder {
    pub positions: Vec<DVec3>,
    pub spine_s: Vec<f64>,
    pub faces: Vec<Vec<u32>>,
    pub corner_uvs: Vec<DVec2>,
    pub creases: Vec<(u32, u32, f64)>,
    /// Each vertex's share of its hand's joints.
    pub hand: Vec<Share>,
    /// Each face's material where it is not its owner's.
    pub face_material: Vec<Option<usize>>,
}

impl Builder {
    pub fn vertex(&mut self, p: DVec3, s: f64) -> u32 {
        self.vertex_hand(p, s, NO_SHARE)
    }

    /// A vertex with a share of its hand's joints.
    pub fn vertex_hand(&mut self, p: DVec3, s: f64, hand: Share) -> u32 {
        self.positions.push(p);
        self.spine_s.push(s);
        self.hand.push(hand);
        (self.positions.len() - 1) as u32
    }

    pub fn face(&mut self, verts: Vec<u32>, uvs: impl IntoIterator<Item = DVec2>) {
        self.faces.push(verts);
        self.face_material.push(None);
        self.corner_uvs.extend(uvs);
    }

    /// Like [`Self::band`], but the faces take `material`.
    pub fn band_in(&mut self, a: &[u32], b: &[u32], va: f64, vb: f64, material: Option<usize>) {
        let first = self.faces.len();
        self.band(a, b, va, vb);
        for m in &mut self.face_material[first..] {
            *m = material;
        }
    }

    /// Quads joining ring `a` to ring `b`, corner for corner, with U running
    /// once round and V from `va` to `vb`. Both rings run the same way round.
    pub fn band(&mut self, a: &[u32], b: &[u32], va: f64, vb: f64) {
        let k = a.len();
        for i in 0..k {
            let j = (i + 1) % k;
            let (u0, u1) = (i as f64 / k as f64, (i + 1) as f64 / k as f64);
            self.face(
                vec![a[i], a[j], b[j], b[i]],
                [DVec2::new(u0, va), DVec2::new(u1, va), DVec2::new(u1, vb), DVec2::new(u0, vb)],
            );
        }
    }
}

/// Distance along the spine to each of the part's joints, in metres.
/// The first is 0; the last is the spine's length.
pub fn joint_distances(part: &Part, joints: &[Joint]) -> Vec<f64> {
    let mut out = vec![0.0];
    for w in part.joints.windows(2) {
        let last = *out.last().unwrap();
        out.push(last + joints[w[0]].world.distance(joints[w[1]].world));
    }
    out
}

/// A point on a spine, with its axes.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    pub centre: DVec3,
    pub tangent: DVec3,
    /// First axis across the spine: world +X (the character's left) on the
    /// first bone, carried along without twisting.
    pub across: DVec3,
    /// `tangent × across`.
    pub depth: DVec3,
}

/// The centre line of a sweep: its joints, with an `across` axis carried
/// from bone to bone by parallel transport so the sweep does not twist.
#[derive(Debug, Clone)]
pub struct Spine {
    points: Vec<DVec3>,
    dist: Vec<f64>,
    dirs: Vec<DVec3>,
    across: Vec<DVec3>,
    /// +1 or -1: the sign that turns `depth` toward up, or toward forward
    /// on an upright spine.
    up_sign: f64,
}

impl Spine {
    /// The spine through `points`, a sweep's [`Part::spine`].
    pub fn new(points: &[DVec3]) -> Self {
        Self::with_across(points, None)
    }

    /// Like [`Self::new`], with the first ring's across direction given
    /// (made square to the spine) instead of chosen from the world axes.
    pub fn with_across(points: &[DVec3], across0: Option<DVec3>) -> Self {
        let points = points.to_vec();
        let mut dist = vec![0.0];
        for w in points.windows(2) {
            let last = *dist.last().unwrap();
            dist.push(last + w[0].distance(w[1]));
        }
        let dirs: Vec<DVec3> = points.windows(2).map(|w| (w[1] - w[0]).normalize()).collect();
        let d0 = dirs[0];
        let reference = across0
            .filter(|a| a.cross(d0).length() > 1e-6)
            .unwrap_or(if d0.x.abs() < 0.9 { DVec3::X } else { DVec3::Z });
        let mut across = vec![(reference - d0 * reference.dot(d0)).normalize()];
        for k in 1..dirs.len() {
            let a = DQuat::from_rotation_arc(dirs[k - 1], dirs[k]) * across[k - 1];
            across.push((a - dirs[k] * a.dot(dirs[k])).normalize());
        }
        // Up is world +Y for a spine that runs more level than upright. On
        // an upright spine "up" would point down its own length, so it is
        // forward (+Z) instead; a slight lean must not flip it to the back.
        let depth0 = d0.cross(across[0]);
        let upright = d0.y.abs() >= std::f64::consts::FRAC_1_SQRT_2;
        let up_sign = if !upright && depth0.y.abs() > 1e-9 {
            depth0.y.signum()
        } else if depth0.z.abs() > 1e-9 {
            depth0.z.signum()
        } else if depth0.y >= 0.0 {
            1.0
        } else {
            -1.0
        };
        Spine {
            points,
            dist,
            dirs,
            across,
            up_sign,
        }
    }

    /// +1 or -1: the sign that turns `depth` toward up, or toward forward
    /// on an upright spine.
    pub fn up_sign(&self) -> f64 {
        self.up_sign
    }

    /// Length in metres.
    pub fn total(&self) -> f64 {
        *self.dist.last().unwrap()
    }

    /// Distance along the spine to each joint, in metres.
    pub fn distances(&self) -> &[f64] {
        &self.dist
    }

    /// The spine position (0 to 1) nearest to `q`.
    pub fn nearest(&self, q: DVec3) -> f64 {
        let mut best = (f64::INFINITY, 0.0);
        for k in 0..self.dirs.len() {
            let (a, b) = (self.points[k], self.points[k + 1]);
            let ab = b - a;
            let u = ((q - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
            let d = (a + ab * u).distance_squared(q);
            if d < best.0 {
                best = (d, (self.dist[k] + u * (self.dist[k + 1] - self.dist[k])) / self.total());
            }
        }
        best.1
    }

    /// The frame at `t`: 0 at the first joint, 1 at the last, by length.
    /// Past either end the spine carries straight on. At an interior joint
    /// the tangent bisects its two bones, so a ring there sits between them.
    pub fn frame(&self, t: f64) -> Frame {
        let total = self.total();
        let s = t * total;
        let eps = 1e-9 * total.max(1.0);
        let segments = self.dirs.len();
        let k = (0..segments).rev().find(|&k| self.dist[k] <= s + eps).unwrap_or(0);
        if k > 0 && (s - self.dist[k]).abs() <= eps {
            let tangent = (self.dirs[k - 1] + self.dirs[k]).normalize_or(self.dirs[k]);
            let a = DQuat::from_rotation_arc(self.dirs[k - 1], tangent) * self.across[k - 1];
            let across = (a - tangent * a.dot(tangent)).normalize();
            return Frame {
                centre: self.points[k],
                tangent,
                across,
                depth: tangent.cross(across),
            };
        }
        let u = (s - self.dist[k]) / (self.dist[k + 1] - self.dist[k]);
        let (tangent, across) = (self.dirs[k], self.across[k]);
        Frame {
            centre: self.points[k].lerp(self.points[k + 1], u),
            tangent,
            across,
            depth: tangent.cross(across),
        }
    }

    /// The unit direction `angle_deg` round the spine at `frame`: 0 is
    /// `across` (the character's left), 90 is up, or forward (+Z) on a spine
    /// that starts closer to upright than level.
    pub fn direction(&self, frame: &Frame, angle_deg: f64) -> DVec3 {
        let a = angle_deg.to_radians();
        frame.across * a.cos() + frame.depth * (self.up_sign * a.sin())
    }
}

/// Half-width of the zone round each joint where a `segments`-bound sweep
/// bends, in metres: the section's radius there, but at most a quarter of
/// the shorter bone. 0 at the first and last joint. Narrower zones keep more
/// of each segment rigid but overstretch the skin across a bent joint.
pub fn segment_gaps(part: &Part, distances: &[f64]) -> Vec<f64> {
    let n = distances.len();
    let total = distances[n - 1];
    let mut gaps = vec![0.0; n];
    for k in 1..n.saturating_sub(1) {
        if part.bones.get(k - 1) == part.bones.get(k) {
            // Where a sweep turns through a parent, one joint moves both sides.
            continue;
        }
        let [sx, sy] = scale_at(part, distances[k] / total);
        let shorter = (distances[k] - distances[k - 1]).min(distances[k + 1] - distances[k]);
        gaps[k] = sx.max(sy).min(0.25 * shorter);
    }
    gaps
}

/// Distance between an `oval` part's rings, in metres: the spacing of the
/// corners round its widest section, so its quads come out about square.
pub(crate) fn ring_step(part: &Part) -> f64 {
    let n = part.sections[0].poly.sides() as f64;
    part.sections
        .iter()
        .map(|s| {
            // Ramanujan's perimeter of an ellipse.
            let [a, b] = s.scale;
            PI * (3.0 * (a + b) - ((3.0 * a + b) * (a + 3.0 * b)).sqrt())
        })
        .fold(0.0, f64::max)
        / n
}

/// Spine positions (0 to 1) of the rings to build.
///
/// Always one ring per section. A `chain`-bound part also gets a ring at
/// every joint and halfway along every bone, so it has geometry where it
/// bends. A `segments`-bound part gets a ring at every inner joint and at
/// each edge of the zone where it bends. An `oval` part gets more rings
/// between those, [`ring_step`] apart, except close to an inner joint where
/// its spine bends: there a ring square to one bone would cross the ring
/// at the joint on the inside of the bend.
pub(crate) fn ring_ts(part: &Part, distances: &[f64]) -> Vec<f64> {
    let total = *distances.last().unwrap();
    let first = part.sections[0].t;
    let last = part.sections[part.sections.len() - 1].t;
    let mut ts: Vec<f64> = part.sections.iter().map(|s| s.t).collect();
    ts.extend(part.rings.iter().copied());
    if matches!(part.bind, BindMode::Chain | BindMode::Smooth) {
        for k in 0..distances.len() {
            ts.push(distances[k] / total);
            if k + 1 < distances.len() {
                ts.push(0.5 * (distances[k] + distances[k + 1]) / total);
            }
        }
    }
    if part.bind == BindMode::Segments {
        let gaps = segment_gaps(part, distances);
        for k in 1..distances.len() - 1 {
            ts.extend([distances[k] - gaps[k], distances[k], distances[k] + gaps[k]].map(|d| d / total));
        }
    }
    ts.retain(|t| *t >= first - 1e-12 && *t <= last + 1e-12);
    ts.sort_by(f64::total_cmp);
    ts.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    if !part.auto || ts.len() < 2 || part.spine.len() != distances.len() {
        return ts;
    }
    if let Some(tol) = part.thin {
        return thin_rings(part, distances, ts, tol);
    }
    let step = ring_step(part);
    // A zone's edges are rings, so each gap lies in one zone or none; an
    // edge close to a ring already there (a joint's, where the spine may
    // bend) moves onto it, so no two rings nearly touch.
    if !part.zones.is_empty() {
        let near = 0.5 * step / total;
        let edges: Vec<f64> = part
            .zones
            .iter()
            .flat_map(|z| [z[0], z[1]])
            .filter(|&t| t > first && t < last && !ts.iter().any(|&r| (r - t).abs() < near))
            .collect();
        ts.extend(edges);
        ts.sort_by(f64::total_cmp);
        ts.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    }
    // Each bent inner joint keeps clear the distance a ring of its size,
    // turned half the bend, reaches along the spine, and a little more.
    let mut clear: Vec<(f64, f64)> = Vec::new();
    for k in 1..distances.len().saturating_sub(1) {
        let a = (part.spine[k] - part.spine[k - 1]).normalize();
        let b = (part.spine[k + 1] - part.spine[k]).normalize();
        let tan_half = a.cross(b).length() / (1.0 + a.dot(b)).max(1e-9);
        if tan_half > 1e-3 {
            let [sx, sy] = scale_at(part, distances[k] / total);
            clear.push((distances[k], sx.max(sy) * tan_half + 0.25 * step));
        }
    }
    let mut out = vec![ts[0]];
    for w in ts.windows(2) {
        let fine = zone_detail(part, 0.5 * (w[0] + w[1]));
        let pieces = ((w[1] - w[0]) * total * fine / step).ceil().max(1.0) as usize;
        for j in 1..pieces {
            let t = w[0] + (w[1] - w[0]) * j as f64 / pieces as f64;
            if !clear.iter().any(|&(d, half)| (t * total - d).abs() < half) {
                out.push(t);
            }
        }
        out.push(w[1]);
    }
    out
}

/// How far subdivision draws an oval ring of `n` corners in, at its
/// corners: the smooth ring's size against the cage's.
pub fn ring_shrink(n: usize) -> f64 {
    (2.0 + (2.0 * PI / n as f64).cos()) / 3.0
}

/// What a ring of `n` corners on a sweep of `base` corners is scaled by, so
/// it smooths to the size the sweep's own rings do: a zone's finer rings
/// are drawn in less, and would stand proud of the rings beside them.
pub fn zone_scale(base: usize, n: usize) -> f64 {
    if n == base { 1.0 } else { ring_shrink(base) / ring_shrink(n) }
}

/// How much finer the zone round `t` builds its sweep: 1 outside any.
pub fn zone_detail(part: &Part, t: f64) -> f64 {
    part.zones
        .iter()
        .find(|z| t >= z[0] - 1e-9 && t <= z[1] + 1e-9)
        .map_or(1.0, |z| z[2])
}

/// Corners round each ring at `ts`: the sweep's own, times 2 or 4 in a
/// zone (the power of two nearest its detail). Neighbouring rings differ
/// by at most twice, so a zone's first ring may have fewer than its others.
pub fn ring_sides(part: &Part, ts: &[f64]) -> Vec<usize> {
    let base = part.sections[0].poly.sides();
    let mut m: Vec<usize> = ts
        .iter()
        .map(|&t| {
            let d = zone_detail(part, t);
            1usize << (d.log2().round().clamp(0.0, 2.0) as u32)
        })
        .collect();
    for r in 1..m.len() {
        m[r] = m[r].min(2 * m[r - 1]);
    }
    for r in (0..m.len().saturating_sub(1)).rev() {
        m[r] = m[r].min(2 * m[r + 1]);
    }
    m.into_iter().map(|k| base * k).collect()
}

/// The faces between a ring of `na` corners and the next of `nb`, as
/// (on the next ring, corner) pairs running the way the sweep's quads do. A
/// corner may be numbered `n`: the first again, at the end of the U seam.
///
/// Equal rings take quads. Where one ring has twice the corners of the
/// other, every two edges of the coarser ring meet four of the finer one in
/// three quads: one rising from the coarser ring's middle corner to three
/// corners of the finer, between two that rise as usual. All faces stay
/// quads, and of every four finer corners only one has three edges, so
/// smoothing leaves no ridge along the change.
pub fn ring_faces(na: usize, nb: usize) -> Vec<Vec<(bool, usize)>> {
    if na == nb {
        (0..na).map(|i| vec![(false, i), (false, i + 1), (true, i + 1), (true, i)]).collect()
    } else if nb == 2 * na {
        assert!(na.is_multiple_of(2), "a ring changing corners has an even number");
        (0..na / 2)
            .flat_map(|u| {
                let (a, c) = (2 * u, 4 * u);
                [
                    vec![(false, a), (false, a + 1), (true, c + 1), (true, c)],
                    vec![(false, a + 1), (true, c + 3), (true, c + 2), (true, c + 1)],
                    vec![(false, a + 1), (false, a + 2), (true, c + 4), (true, c + 3)],
                ]
            })
            .collect()
    } else {
        assert_eq!(na, 2 * nb, "neighbouring rings differ by at most twice");
        assert!(nb.is_multiple_of(2), "a ring changing corners has an even number");
        (0..nb / 2)
            .flat_map(|u| {
                let (f, g) = (4 * u, 2 * u);
                [
                    vec![(false, f), (false, f + 1), (true, g + 1), (true, g)],
                    vec![(false, f + 1), (false, f + 2), (false, f + 3), (true, g + 1)],
                    vec![(false, f + 3), (false, f + 4), (true, g + 2), (true, g + 1)],
                ]
            })
            .collect()
    }
}

/// A thin part's rings: its sections, a ring at each spine point and
/// halfway along each stretch (where it bends, and to bend with its
/// bones), and more between any two where its smooth sections stray more
/// than `tol` from a straight line between them.
fn thin_rings(part: &Part, distances: &[f64], mut ts: Vec<f64>, tol: f64) -> Vec<f64> {
    let total = *distances.last().unwrap();
    let first = part.sections[0].t;
    let last = part.sections[part.sections.len() - 1].t;
    for k in 0..distances.len() {
        ts.push(distances[k] / total);
        if k + 1 < distances.len() {
            ts.push(0.5 * (distances[k] + distances[k + 1]) / total);
        }
    }
    ts.retain(|t| *t >= first - 1e-12 && *t <= last + 1e-12);
    ts.sort_by(f64::total_cmp);
    ts.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    // Halve any gap the smooth sections stray across, until none does.
    let strays = |a: f64, b: f64| {
        let (sa, sb) = (scale_at(part, a), scale_at(part, b));
        (1..THIN_SAMPLES).any(|j| {
            let f = j as f64 / THIN_SAMPLES as f64;
            let s = scale_at(part, a + (b - a) * f);
            (0..2).any(|k| (s[k] - (sa[k] + (sb[k] - sa[k]) * f)).abs() > tol)
        })
    };
    let mut out = vec![ts[0]];
    let mut stack: Vec<(f64, f64)> = ts.windows(2).rev().map(|w| (w[0], w[1])).collect();
    while let Some((a, b)) = stack.pop() {
        if (b - a) * total > 2.0 * tol && strays(a, b) {
            let m = 0.5 * (a + b);
            stack.push((m, b));
            stack.push((a, m));
        } else {
            out.push(b);
        }
    }
    out
}

/// Samples along each gap of a thin part checked against the tolerance.
const THIN_SAMPLES: usize = 8;

/// A sweep's section half-widths at `t`, held at the end sections beyond
/// them. Between sections they run in straight lines, or, on an `oval`
/// part, along a smooth curve that never overshoots (monotone cubic,
/// Fritsch and Carlson 1980), so its many rings show no kink at a section.
pub(crate) fn scale_at(part: &Part, t: f64) -> [f64; 2] {
    let s = &part.sections;
    let k = s
        .windows(2)
        .position(|w| t <= w[1].t)
        .unwrap_or(s.len() - 2);
    let (a, b) = (s[k], s[k + 1]);
    let u = ((t - a.t) / (b.t - a.t)).clamp(0.0, 1.0);
    if !part.auto || s.len() < 3 {
        return [
            a.scale[0] + (b.scale[0] - a.scale[0]) * u,
            a.scale[1] + (b.scale[1] - a.scale[1]) * u,
        ];
    }
    let h = b.t - a.t;
    let (u2, u3) = (u * u, u * u * u);
    let (h00, h10, h01, h11) = (2.0 * u3 - 3.0 * u2 + 1.0, u3 - 2.0 * u2 + u, -2.0 * u3 + 3.0 * u2, u3 - u2);
    [0, 1].map(|c| {
        let (m0, m1) = (pchip_slope(s, k, c), pchip_slope(s, k + 1, c));
        h00 * a.scale[c] + h10 * h * m0 + h01 * b.scale[c] + h11 * h * m1
    })
}

/// The slope of half-width `c` at section `k` for [`scale_at`]'s smooth
/// curve: 0 at a peak or dip, a weighted harmonic mean of the slopes on
/// either side elsewhere, and a one-sided estimate kept from overshooting
/// at the first and last section.
fn pchip_slope(s: &[crate::file::Section], k: usize, c: usize) -> f64 {
    let n = s.len();
    let h = |i: usize| s[i + 1].t - s[i].t;
    let d = |i: usize| (s[i + 1].scale[c] - s[i].scale[c]) / h(i);
    let end = |h0: f64, h1: f64, d0: f64, d1: f64| {
        let m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
        if m * d0 <= 0.0 {
            0.0
        } else if d0 * d1 < 0.0 && m.abs() > 3.0 * d0.abs() {
            3.0 * d0
        } else {
            m
        }
    };
    if k == 0 {
        return end(h(0), h(1), d(0), d(1));
    }
    if k == n - 1 {
        return end(h(n - 2), h(n - 3), d(n - 2), d(n - 3));
    }
    let (d0, d1) = (d(k - 1), d(k));
    if d0 * d1 <= 0.0 {
        return 0.0;
    }
    let (w1, w2) = (2.0 * h(k) + h(k - 1), h(k) + 2.0 * h(k - 1));
    (w1 + w2) / (w1 / d0 + w2 / d1)
}

/// Exponent of the rounded square a section of squareness `s` follows:
/// 2 is an oval.
fn square_power(s: f64) -> f64 {
    2.0 + 6.0 * s
}

/// Wraps an angle into -π to π.
pub(crate) fn wrap_angle(a: f64) -> f64 {
    (a + PI).rem_euclid(2.0 * PI) - PI
}

/// A section profile's point at corner angle `theta`, in half-widths: the
/// unit circle for a plain oval. `up` is the spine's up sign, which turns
/// the file's angles (90 up or forward) into the ring's.
pub fn profile_point(p: &crate::file::Profile, up: f64, theta: f64) -> DVec2 {
    let (s, c) = theta.sin_cos();
    let mut q = if p.square > 0.0 {
        let e = 2.0 / square_power(p.square);
        DVec2::new(c.signum() * c.abs().powf(e), s.signum() * s.abs().powf(e))
    } else {
        DVec2::new(c, s)
    };
    for &(a, amount) in &p.flats {
        if amount <= 0.0 {
            continue;
        }
        let d = DVec2::new(a.cos(), up * a.sin());
        let over = q.dot(d) - (1.0 - amount);
        if over > 0.0 {
            q -= d * over;
        }
    }
    if p.pinches.iter().any(|p| p.1 > 0.0) {
        let psi = q.y.atan2(q.x);
        let mut keep = 1.0;
        for &(a, depth, width) in &p.pinches {
            if depth <= 0.0 {
                continue;
            }
            let at = (up * a.sin()).atan2(a.cos());
            let x = wrap_angle(psi - at) / width;
            if x.abs() < 1.0 {
                keep -= depth * (0.5 * PI * x).cos().powi(2);
            }
        }
        q *= keep.max(0.2);
    }
    q
}

/// Whether every section of `part` is a plain oval or rectangle.
pub fn plain(part: &Part) -> bool {
    part.sections.iter().all(|s| s.profile.is_plain())
}

/// A sweep's ring at `t`, corner angle `theta`, in half-widths: its
/// sections' profiles blended in step along it.
pub fn ring_unit(part: &Part, up: f64, t: f64, theta: f64) -> DVec2 {
    let s = &part.sections;
    let k = s.windows(2).position(|w| t <= w[1].t).unwrap_or(s.len() - 2);
    let (a, b) = (&s[k], &s[k + 1]);
    let pa = profile_point(&a.profile, up, theta);
    if a.profile == b.profile {
        return pa;
    }
    let u = ((t - a.t) / (b.t - a.t)).clamp(0.0, 1.0);
    pa.lerp(profile_point(&b.profile, up, theta), u)
}

/// The corner angle whose ring point at `t` lies in direction `psi` (in
/// half-widths, as [`ring_unit`] gives points), and that point's distance
/// from the centre.
pub fn ring_angle(part: &Part, up: f64, t: f64, psi: f64) -> (f64, f64) {
    let polar = |th: f64| {
        let q = ring_unit(part, up, t, th);
        (q.y.atan2(q.x), q.length())
    };
    let (mut lo, mut hi) = (psi - 0.5 * PI, psi + 0.5 * PI);
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if wrap_angle(polar(mid).0 - psi) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let th = 0.5 * (lo + hi);
    (th, polar(th).1)
}

/// A shaped sweep's ring at `t` in the direction `psi` (in half-widths):
/// corners are spaced evenly by direction, so a corner keeps its direction
/// from ring to ring however the sections' profiles change, and a squared
/// or flattened side gets as many corners as a round one.
pub fn ring_point(part: &Part, up: f64, t: f64, psi: f64) -> DVec2 {
    let (th, _) = ring_angle(part, up, t, psi);
    ring_unit(part, up, t, th)
}

/// Builds the cage of a `sweep` part.
///
/// Section `t` runs from 0 at the start of the spine to 1 at its end, by
/// length. Each ring has its section shape's corners (see
/// [`crate::file::Poly`]). A section's crease sharpens the ring of edges
/// round it; `corner_crease` sharpens the edges along a `rect`'s corners.
pub fn sweep(part: &Part) -> Cage {
    let spine = Spine::with_across(&part.spine, part.across);
    let total = spine.total();
    let poly = part.sections[0].poly;
    let sides = poly.sides();
    let shaped = !plain(part);
    let ts = ring_ts(part, spine.distances());
    let rings = ts.len();
    let ns = ring_sides(part, &ts);
    let base: Vec<u32> = ns.iter().scan(0u32, |acc, &k| {
        let b = *acc;
        *acc += k as u32;
        Some(b)
    }).collect();

    let mut positions = Vec::with_capacity(ns.iter().sum());
    let mut spine_s = Vec::with_capacity(positions.capacity());
    for (r, &t) in ts.iter().enumerate() {
        let f = spine.frame(t);
        let scale = scale_at(part, t);
        let k = ns[r];
        let ring_poly = if k == sides { poly } else { crate::file::Poly::Oval(k) };
        let fit = zone_scale(sides, k);
        for i in 0..k {
            let c = if shaped {
                ring_point(part, spine.up_sign(), t, 2.0 * PI * i as f64 / k as f64)
            } else {
                ring_poly.corner(i)
            } * fit;
            positions.push(f.centre + f.across * (c.x * scale[0]) + f.depth * (c.y * scale[1]));
            spine_s.push(t * total);
        }
    }

    let mut faces = Vec::with_capacity(positions.len() + 2);
    let mut corner_uvs = Vec::with_capacity(positions.len() * 4 + 2 * sides);
    for r in 0..rings - 1 {
        let (v0, v1) = (uv::side_v(ts[r]), uv::side_v(ts[r + 1]));
        // U is not wrapped, so the last column meets the first at a seam.
        for face in ring_faces(ns[r], ns[r + 1]) {
            let mut f = Vec::with_capacity(face.len());
            for (next, c) in face {
                let (rr, v) = if next { (r + 1, v1) } else { (r, v0) };
                f.push(base[rr] + (c % ns[rr]) as u32);
                corner_uvs.push(DVec2::new(c as f64 / ns[rr] as f64, v));
            }
            faces.push(f);
        }
    }
    let n0 = ns[0] as u32;
    let disc = |centre: DVec2, i: u32, k: u32| {
        let angle = 2.0 * PI * i as f64 / k as f64;
        centre + uv::CAP_RADIUS * DVec2::new(angle.cos(), angle.sin())
    };
    // Start cap faces back down the spine; the end is closed forward.
    faces.push((0..n0).rev().collect());
    corner_uvs.extend((0..n0).rev().map(|i| disc(uv::CAP_START, i, n0)));
    let n = ns[rings - 1] as u32;
    let last = base[rings - 1];
    let hand = vec![NO_SHARE; positions.len()];
    let face_material = vec![None; faces.len()];
    let mut b = Builder {
        positions,
        spine_s,
        faces,
        corner_uvs,
        creases: Vec::new(),
        hand,
        face_material,
    };
    let ring: Vec<u32> = (last..last + n).collect();
    crate::ends::close(&mut b, &ring, part.end, &spine, ts[rings - 1], scale_at(part, ts[rings - 1]));
    let Builder {
        positions,
        spine_s,
        faces,
        corner_uvs,
        creases: end_creases,
        hand,
        ..
    } = b;

    let mut creases = end_creases;
    for section in part.sections.iter().filter(|s| s.crease > 0.0) {
        if let Some(r) = ts.iter().position(|t| (t - section.t).abs() < 2e-9) {
            let (b0, k) = (base[r], ns[r] as u32);
            creases.extend((0..k).map(|i| (b0 + i, b0 + (i + 1) % k, section.crease)));
        }
    }
    if part.corner_crease > 0.0 && poly.has_corners() {
        for r in 0..rings - 1 {
            let k = ns[r] as u32;
            creases.extend((0..k).map(|i| (base[r] + i, base[r + 1] + i, part.corner_crease)));
        }
    }

    let hand = if hand.iter().any(|h| h.iter().any(|&x| x > 0.0)) { hand } else { Vec::new() };
    Cage {
        positions,
        faces,
        corner_uvs,
        spine_s,
        creases,
        owner: Vec::new(),
        face_owner: Vec::new(),
        hand,
        face_material: Vec::new(),
    }
}

/// Holding loops sit this many sheet thicknesses in from a sheet's outline.
const HOLD_THICKNESSES: f64 = 1.5;
/// Largest share of a gap a holding loop may take.
const HOLD_MAX: f64 = 0.3;

/// Builds the cage of a `sheet_membrane` part: a thin closed slab on its
/// host's spine.
///
/// The mid-surface is ruled between neighbouring rays; a point `[t, out]`
/// sits `out` metres from the host's spine at `t`, toward the sheet's angle.
/// Each side of the slab is a grid: rows across the sheet (one per ray,
/// plus a holding row just inside the first and last rays) and columns
/// along the rays (base, middle, a holding column just inside the tip, tip).
/// The holding loops keep the outline crisp after subdivision while the rim
/// rounds over the thickness. The base is meant to sit inside the host.
pub fn sheet(sheet: &Sheet, host: &Part) -> Cage {
    let spine = Spine::new(&host.spine);
    let total = spine.total();
    let rays = &sheet.rays;
    let n = rays.len();
    let hold = HOLD_THICKNESSES * sheet.thickness;
    let metric = |q: DVec2| DVec2::new(q.x * total, q.y);

    // Rows: positions between rays, k + fraction toward ray k + 1.
    let tip_gap = |k: usize| metric(rays[k][1]).distance(metric(rays[k + 1][1]));
    let first_hold = (hold / tip_gap(0)).min(HOLD_MAX);
    let last_hold = (hold / tip_gap(n - 2)).min(HOLD_MAX);
    let mut rows = vec![0.0, first_hold];
    rows.extend((1..n - 1).map(|k| k as f64));
    rows.extend([(n - 1) as f64 - last_hold, (n - 1) as f64]);

    let ray_at = |r: f64| -> [DVec2; 2] {
        let k = (r.floor() as usize).min(n - 2);
        let a = r - k as f64;
        [rays[k][0].lerp(rays[k + 1][0], a), rays[k][1].lerp(rays[k + 1][1], a)]
    };
    const COLS: usize = 4;
    let rows_n = rows.len();

    // Grid points: top side first, then bottom, row by row.
    let mut top = Vec::with_capacity(rows_n * COLS);
    let mut bottom = Vec::with_capacity(rows_n * COLS);
    let mut spine_s = Vec::with_capacity(2 * rows_n * COLS);
    let mut fractions = Vec::with_capacity(rows_n * COLS);
    for &r in &rows {
        let [base, tip] = ray_at(r);
        let length = metric(base).distance(metric(tip));
        let tip_hold = (hold / length).min(HOLD_MAX);
        for f in [0.0, 0.5, 1.0 - tip_hold, 1.0] {
            let q = base.lerp(tip, f);
            let frame = spine.frame(q.x);
            let dir = spine.direction(&frame, sheet.angle_deg);
            let normal = frame.tangent.cross(dir).normalize();
            let mid = frame.centre + dir * q.y;
            top.push(mid + normal * (sheet.thickness / 2.0));
            bottom.push(mid - normal * (sheet.thickness / 2.0));
            spine_s.push(q.x * total);
            fractions.push(f);
        }
    }
    spine_s.extend_from_within(..);
    let offset = (rows_n * COLS) as u32;
    let mut positions = top;
    positions.extend(bottom);

    let at = |r: usize, c: usize| (r * COLS + c) as u32;
    let u_of = |r: usize| 0.5 * rows[r] / (n - 1) as f64;
    let mut faces: Vec<Vec<u32>> = Vec::new();
    let mut corner_uvs = Vec::new();
    for r in 0..rows_n - 1 {
        for c in 0..COLS - 1 {
            let quad = [(r, c), (r + 1, c), (r + 1, c + 1), (r, c + 1)];
            faces.push(quad.iter().map(|&(r, c)| at(r, c)).collect());
            corner_uvs.extend(quad.iter().map(|&(r, c)| DVec2::new(u_of(r), uv::side_v(fractions[r * COLS + c]))));
            // The bottom face is the top one turned over.
            faces.push(quad.iter().rev().map(|&(r, c)| offset + at(r, c)).collect());
            corner_uvs.extend(
                quad.iter()
                    .rev()
                    .map(|&(r, c)| DVec2::new(1.0 - u_of(r), uv::side_v(fractions[r * COLS + c]))),
            );
        }
    }

    // Rim: one quad under every outline edge of the top grid, walked in
    // order round the outline so its UVs run on without a break.
    let mut uses: HashMap<(u32, u32), u32> = HashMap::new();
    for f in faces.iter().step_by(2) {
        for k in 0..4 {
            let (a, b) = (f[k], f[(k + 1) % 4]);
            *uses.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let mut next: HashMap<u32, u32> = HashMap::new();
    let mut start = None;
    for f in faces.iter().step_by(2) {
        for k in 0..4 {
            let (a, b) = (f[k], f[(k + 1) % 4]);
            if uses[&(a.min(b), a.max(b))] == 1 {
                next.insert(a, b);
                start.get_or_insert(a);
            }
        }
    }
    let start = start.expect("a sheet grid has an outline");
    let outline = next.len();
    let (v_top, v_bottom) = uv::RIM_V;
    let mut a = start;
    for k in 0..outline {
        let b = next[&a];
        let (u0, u1) = (k as f64 / outline as f64, (k + 1) as f64 / outline as f64);
        faces.push(vec![b, a, offset + a, offset + b]);
        corner_uvs.extend([
            DVec2::new(u1, v_top),
            DVec2::new(u0, v_top),
            DVec2::new(u0, v_bottom),
            DVec2::new(u1, v_bottom),
        ]);
        a = b;
    }

    // The rays may run either way round; turn the slab outward if needed.
    if signed_volume(&positions, &faces) < 0.0 {
        let mut corner = 0;
        for f in &mut faces {
            let len = f.len();
            f.reverse();
            corner_uvs[corner..corner + len].reverse();
            corner += len;
        }
    }

    Cage {
        positions,
        faces,
        corner_uvs,
        spine_s,
        creases: Vec::new(),
        owner: Vec::new(),
        face_owner: Vec::new(),
        hand: Vec::new(),
        face_material: Vec::new(),
    }
}

/// A point on an oval sweep's cage surface: `t` along its spine and `phi`
/// round its rings in the corners' terms (corner `i` of `n` at `2πi / n`):
/// the direction in half-widths, on a shaped sweep as on a plain one.
pub fn surface_at(part: &Part, spine: &Spine, t: f64, phi: f64) -> DVec3 {
    let f = spine.frame(t);
    let [sx, sy] = scale_at(part, t);
    if !plain(part) {
        let q = ring_point(part, spine.up_sign(), t, phi);
        return f.centre + f.across * (q.x * sx) + f.depth * (q.y * sy);
    }
    f.centre + f.across * (phi.cos() * sx) + f.depth * (phi.sin() * sy)
}

/// Where `q` lies against an oval sweep's cage: the spine position
/// nearest it (kept between the first and last section), how far out it
/// is (1 on the cage's surface, less inside) and its corner angle.
pub fn locate(part: &Part, spine: &Spine, q: DVec3) -> (f64, f64, f64) {
    let first = part.sections[0].t;
    let last = part.sections[part.sections.len() - 1].t;
    let t = spine.nearest(q).clamp(first, last);
    let f = spine.frame(t);
    let [sx, sy] = scale_at(part, t);
    let o = q - f.centre;
    let (x, y) = (o.dot(f.across) / sx, o.dot(f.depth) / sy);
    let psi = y.atan2(x);
    if plain(part) {
        return (t, (x * x + y * y).sqrt(), psi);
    }
    let (_, r) = ring_angle(part, spine.up_sign(), t, psi);
    (t, (x * x + y * y).sqrt() / r.max(1e-9), psi)
}

/// The corner angle `phi` (see [`surface_at`]) at `t` of the direction
/// `angle_deg` round the spine: 0 the character's left, 90 up.
pub fn phi_of(part: &Part, spine: &Spine, t: f64, angle_deg: f64) -> f64 {
    let f = spine.frame(t);
    let d = spine.direction(&f, angle_deg);
    let [sx, sy] = scale_at(part, t);
    (d.dot(f.depth) / sy).atan2(d.dot(f.across) / sx)
}

/// The outward unit normal of an oval sweep's cage surface at `t`, `phi`.
pub fn surface_normal(part: &Part, spine: &Spine, t: f64, phi: f64) -> DVec3 {
    let h = 1e-4;
    let along = surface_at(part, spine, t + h, phi) - surface_at(part, spine, t - h, phi);
    let round = surface_at(part, spine, t, phi + h) - surface_at(part, spine, t, phi - h);
    let n = round.cross(along).normalize_or(DVec3::Y);
    let out = surface_at(part, spine, t, phi) - spine.frame(t).centre;
    if n.dot(out) < 0.0 { -n } else { n }
}

/// A ball's rings as a sweep: fraction along its spine and size against
/// its widest ring. The rings sit at 20, 50, 90, 130 and 160 degrees of
/// latitude, written out so no build computes them differently.
const BALL_RINGS: [(f64, f64); 5] = [
    (0.0, 0.342_020_14),
    (0.157_979_86, 0.766_044_44),
    (0.5, 1.0),
    (0.842_020_14, 0.766_044_44),
    (1.0, 0.342_020_14),
];
/// Half the length of a ball's spine against its widest ring: cos 20°.
const BALL_HALF: f64 = 0.939_692_62;
/// A ball's widest cage ring against the radius it should have once smooth:
/// subdivision draws the cage in.
pub(crate) const BALL_CAGE: f64 = 1.09;

/// The point of triangle `a b c` nearest `p`, as weights on its corners
/// that sum to 1 (Ericson, Real-Time Collision Detection, 5.1.5).
pub fn closest_on_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> [f64; 3] {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [1.0 - v, v, 0.0];
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [1.0 - w, 0.0, w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0.0, 1.0 - w, w];
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    [1.0 - v - w, v, w]
}

/// The spine and sections of a sweep that smooths to a ball of radius `r`
/// round `centre`, its spine along `axis`.
pub fn ball(centre: DVec3, axis: DVec3, r: f64) -> (Vec<DVec3>, Vec<crate::file::Section>) {
    ball_with(centre, axis, r, 12)
}

/// Like [`ball`], with `sides` corners round each ring.
pub fn ball_with(centre: DVec3, axis: DVec3, r: f64, sides: usize) -> (Vec<DVec3>, Vec<crate::file::Section>) {
    let rc = r * BALL_CAGE;
    let a = axis.normalize() * (rc * BALL_HALF);
    let sections = BALL_RINGS
        .iter()
        .map(|&(t, size)| crate::file::Section {
            t,
            poly: crate::file::Poly::Oval(sides),
            scale: [rc * size, rc * size],
            crease: 0.0,
            profile: Default::default(),
        })
        .collect();
    (vec![centre - a, centre + a], sections)
}

/// Builds the cage of an `offset_shell`: a slab over a region of its host,
/// `offset` off the host's smooth surface and `thickness` thick.
///
/// The region is a grid, columns round the host and rows along it, about
/// square and about as fine as the host's own corners. Each grid point sits
/// on the host's surface (its cage drawn in to where subdivision takes it),
/// lifted along the surface normal. The inside and outside are the grid
/// turned in and out, joined by a rim round the outline; `rim_crease`
/// sharpens both outlines.
pub fn shell(shell: &Shell, host: &Part) -> Cage {
    let spine = Spine::new(&host.spine);
    let total = spine.total();
    let sides = host.sections[0].poly.sides();
    // How far subdivision draws an oval ring in at its corners.
    let shrink = (2.0 + (2.0 * PI / sides as f64).cos()) / 3.0;
    let [t0, t1] = shell.t;
    let [a0, a1] = shell.angle_deg;
    let columns = ((a1 - a0) / 360.0 * sides as f64).ceil().max(2.0) as usize;
    let tm = 0.5 * (t0 + t1);
    let point = |t: f64, a: f64| -> (DVec3, DVec3) {
        let phi = phi_of(host, &spine, t, a);
        let centre = spine.frame(t).centre;
        let p = centre + (surface_at(host, &spine, t, phi) - centre) * shrink;
        (p, surface_normal(host, &spine, t, phi))
    };
    let around: f64 = (0..columns)
        .map(|c| {
            let a = |c: usize| a0 + (a1 - a0) * c as f64 / columns as f64;
            point(tm, a(c)).0.distance(point(tm, a(c + 1)).0)
        })
        .sum();
    let cell = around / columns as f64;
    let rows = (((t1 - t0) * total / cell).round() as usize).max(1);

    // Grid points, outside first then inside, row by row along the host.
    let (cn, rn) = (columns + 1, rows + 1);
    let mut outside = Vec::with_capacity(cn * rn);
    let mut inside = Vec::with_capacity(cn * rn);
    let mut spine_s = Vec::with_capacity(2 * cn * rn);
    for r in 0..rn {
        let t = t0 + (t1 - t0) * r as f64 / rows as f64;
        for c in 0..cn {
            let a = a0 + (a1 - a0) * c as f64 / columns as f64;
            let (p, n) = point(t, a);
            inside.push(p + n * shell.offset);
            outside.push(p + n * (shell.offset + shell.thickness));
            spine_s.push(t * total);
        }
    }
    spine_s.extend_from_within(..);
    let flip = (cn * rn) as u32;
    let mut positions = outside;
    positions.extend(inside);

    let at = |r: usize, c: usize| (r * cn + c) as u32;
    let uv_of = |r: usize, c: usize, inner: bool| {
        let u = 0.5 * c as f64 / columns as f64;
        DVec2::new(if inner { 1.0 - u } else { u }, uv::side_v(r as f64 / rows as f64))
    };
    let mut faces: Vec<Vec<u32>> = Vec::new();
    let mut corner_uvs = Vec::new();
    for r in 0..rows {
        for c in 0..columns {
            let quad = [(r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)];
            faces.push(quad.iter().map(|&(r, c)| at(r, c)).collect());
            corner_uvs.extend(quad.iter().map(|&(r, c)| uv_of(r, c, false)));
            faces.push(quad.iter().rev().map(|&(r, c)| flip + at(r, c)).collect());
            corner_uvs.extend(quad.iter().rev().map(|&(r, c)| uv_of(r, c, true)));
        }
    }

    // The outline, walked round the outside grid: along the first row,
    // up the last column, back along the last row, down the first column.
    let mut outline: Vec<u32> = (0..columns).map(|c| at(0, c)).collect();
    outline.extend((0..rows).map(|r| at(r, columns)));
    outline.extend((1..=columns).rev().map(|c| at(rows, c)));
    outline.extend((1..=rows).rev().map(|r| at(r, 0)));
    let k = outline.len();
    let (v_out, v_in) = uv::RIM_V;
    let mut creases = Vec::new();
    for i in 0..k {
        let (a, b) = (outline[i], outline[(i + 1) % k]);
        let (u0, u1) = (i as f64 / k as f64, (i + 1) as f64 / k as f64);
        faces.push(vec![b, a, flip + a, flip + b]);
        corner_uvs.extend([
            DVec2::new(u1, v_out),
            DVec2::new(u0, v_out),
            DVec2::new(u0, v_in),
            DVec2::new(u1, v_in),
        ]);
        if shell.rim_crease > 0.0 {
            creases.push((a, b, shell.rim_crease));
            creases.push((flip + a, flip + b, shell.rim_crease));
        }
    }

    // The angles may turn either way round the host; face the slab outward.
    if signed_volume(&positions, &faces) < 0.0 {
        let mut corner = 0;
        for f in &mut faces {
            let len = f.len();
            f.reverse();
            corner_uvs[corner..corner + len].reverse();
            corner += len;
        }
    }

    Cage {
        positions,
        faces,
        corner_uvs,
        spine_s,
        creases,
        owner: Vec::new(),
        face_owner: Vec::new(),
        hand: Vec::new(),
        face_material: Vec::new(),
    }
}

/// Volume enclosed by a closed polygon mesh; positive when faces point out.
pub fn signed_volume(positions: &[DVec3], faces: &[Vec<u32>]) -> f64 {
    faces
        .iter()
        .map(|f| {
            let p0 = positions[f[0] as usize];
            (1..f.len() - 1)
                .map(|k| p0.dot(positions[f[k] as usize].cross(positions[f[k + 1] as usize])) / 6.0)
                .sum::<f64>()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::file::{Poly, Section};
    use crate::mesh::HalfEdgeMesh;

    fn joint(id: &str, parent: Option<usize>, world: DVec3) -> Joint {
        Joint {
            id: id.into(),
            parent,
            local: world,
            world,
        }
    }

    fn straight() -> Vec<Joint> {
        vec![
            joint("root", None, DVec3::ZERO),
            joint("a", Some(0), DVec3::ZERO),
            joint("b", Some(1), DVec3::new(0.0, 1.0, 0.0)),
        ]
    }

    /// A chain that zig-zags in the ground plane.
    fn bent() -> Vec<Joint> {
        let mut js = vec![joint("root", None, DVec3::ZERO)];
        for k in 0..6 {
            let x = if k % 2 == 0 { 0.0 } else { 0.3 };
            js.push(joint(&format!("j{k}"), Some(k), DVec3::new(x, 0.1, k as f64 * 0.5)));
        }
        js
    }

    /// A horizontal body running toward -Z, like a fish whose chain starts at the head.
    fn fish() -> Vec<Joint> {
        vec![
            joint("root", None, DVec3::ZERO),
            joint("head", Some(0), DVec3::new(0.0, 0.2, 0.2)),
            joint("mid", Some(1), DVec3::new(0.0, 0.2, 0.0)),
            joint("tail", Some(2), DVec3::new(0.0, 0.2, -0.2)),
        ]
    }

    fn part(js: &[Joint], joints: Vec<usize>, bind: BindMode) -> Part {
        let sec = |t: f64, r: f64| Section {
            t,
            poly: Poly::Oval(8),
            scale: [r, r],
            crease: 0.0,
            profile: Default::default(),
        };
        Part {
            id: "p".into(),
            spine: joints.iter().map(|&j| js[j].world).collect(),
            bones: joints[..joints.len() - 1].to_vec(),
            joints,
            sections: vec![sec(0.0, 0.05), sec(0.5, 0.08), sec(1.0, 0.02)],
            corner_crease: 0.0,
            sheet: None,
            shell: None,
            material: 0,
            bind,
            mirror: false,
            join: None,
            join_at: crate::file::JoinAt::Side,
            end: crate::file::End::Cap,
            hand_bones: Vec::new(),
            auto: false,
            thin: None,
            rings: Vec::new(),
            across: None,
            strap: None,
            cloth: None,
            plume: None,
            zones: Vec::new(),
        }
    }

    #[test]
    fn a_thin_part_gets_rings_only_where_its_shape_needs_them() {
        let js = bent();
        let mut p = part(&js, (1..7).collect(), BindMode::Chain);
        p.auto = true;
        let spine = Spine::new(&p.spine);
        let dense = ring_ts(&p, spine.distances());
        let tol = 1e-3;
        p.thin = Some(tol);
        let ts = ring_ts(&p, spine.distances());
        assert!(ts.len() < dense.len(), "{} vs {}", ts.len(), dense.len());
        // Every joint, every stretch's middle and every section keeps a ring.
        let total = spine.total();
        let d = spine.distances();
        let must = d.iter().map(|x| x / total).chain(d.windows(2).map(|w| 0.5 * (w[0] + w[1]) / total)).chain(p.sections.iter().map(|s| s.t));
        for t in must {
            assert!(ts.iter().any(|u| (t - u).abs() < 1e-9), "no ring at {t}");
        }
        // Between rings, the sections stray from a straight line by at most
        // the tolerance.
        for w in ts.windows(2) {
            let (a, b) = (scale_at(&p, w[0]), scale_at(&p, w[1]));
            for j in 1..8 {
                let f = j as f64 / 8.0;
                let s = scale_at(&p, w[0] + (w[1] - w[0]) * f);
                assert!((s[0] - (a[0] + (b[0] - a[0]) * f)).abs() <= tol * 1.5, "{w:?}");
            }
        }
    }

    #[test]
    fn an_oval_part_gets_rings_as_far_apart_as_its_corners_but_none_crossing_at_a_bend() {
        let js = bent();
        let mut p = part(&js, (1..7).collect(), BindMode::Chain);
        let spine = Spine::new(&p.spine);
        let before = ring_ts(&p, spine.distances());
        p.auto = true;
        let ts = ring_ts(&p, spine.distances());
        let total = spine.total();
        let step = ring_step(&p);
        assert!(ts.len() > 3 * before.len(), "{} vs {}", ts.len(), before.len());
        // Every ring of the plain part is still there.
        assert!(before.iter().all(|t| ts.iter().any(|u| (t - u).abs() < 1e-12)));
        // No gap wider than a step, but near a bent joint.
        let d = spine.distances();
        for w in ts.windows(2) {
            let gap = (w[1] - w[0]) * total;
            let near_joint = d[1..d.len() - 1].iter().any(|&j| (w[0] * total - j).abs() < 0.2 || (w[1] * total - j).abs() < 0.2);
            assert!(gap <= step * (1.0 + 1e-9) || near_joint, "gap {gap} at {w:?}");
        }
        // Rings square to a bone keep clear of the joint ring on the inside
        // of the bend: none but the joint's own within a ring's reach.
        for k in 1..d.len() - 1 {
            let [sx, sy] = scale_at(&p, d[k] / total);
            let a = (p.spine[k] - p.spine[k - 1]).normalize();
            let b = (p.spine[k + 1] - p.spine[k]).normalize();
            let reach = sx.max(sy) * a.cross(b).length() / (1.0 + a.dot(b));
            for &t in &ts {
                let off = (t * total - d[k]).abs();
                assert!(off < 1e-9 || off >= reach, "ring {off} m from joint {k}, reach {reach}");
            }
        }
    }

    #[test]
    fn an_oval_part_is_smooth_between_sections_without_overshooting() {
        let js = straight();
        let mut p = part(&js, vec![1, 2], BindMode::Chain);
        p.sections[1].scale = [0.08, 0.06];
        p.auto = true;
        // Through every section.
        for s in &p.sections {
            let v = scale_at(&p, s.t);
            assert!((v[0] - s.scale[0]).abs() < 1e-12 && (v[1] - s.scale[1]).abs() < 1e-12, "{v:?} at {}", s.t);
        }
        // Never past the sections on either side, and no kink at the middle
        // one: the slope is the same just either side of it.
        let mut last = scale_at(&p, 0.0);
        for k in 1..=200 {
            let v = scale_at(&p, k as f64 / 200.0);
            assert!(v[0] <= 0.08 + 1e-12 && v[0] >= 0.02 - 1e-12, "{v:?}");
            last = v;
        }
        assert!((last[0] - 0.02).abs() < 1e-12);
        let h = 1e-6;
        let slope = |t: f64| (scale_at(&p, t + h)[0] - scale_at(&p, t - h)[0]) / (2.0 * h);
        assert!((slope(0.5 - 1e-3) - slope(0.5 + 1e-3)).abs() < 1e-2, "{} {}", slope(0.499), slope(0.501));
        // The peak stays a peak: flat at the section.
        assert!(slope(0.5).abs() < 1e-3);
    }

    /// A box on joint 1 along its own path, with creased ends and corners.
    fn crate_box() -> Part {
        let sec = |t: f64| Section {
            t,
            poly: Poly::Rect,
            scale: [0.2, 0.1],
            crease: 2.0,
            profile: Default::default(),
        };
        Part {
            id: "box".into(),
            joints: vec![1],
            bones: vec![1],
            spine: vec![DVec3::new(0.0, 1.0, 0.0), DVec3::new(0.0, 1.0, 0.5)],
            sections: vec![sec(0.0), sec(1.0)],
            corner_crease: 3.0,
            sheet: None,
            shell: None,
            material: 0,
            bind: BindMode::Rigid,
            mirror: false,
            join: None,
            join_at: crate::file::JoinAt::Side,
            end: crate::file::End::Cap,
            hand_bones: Vec::new(),
            auto: false,
            thin: None,
            rings: Vec::new(),
            across: None,
            strap: None,
            cloth: None,
            plume: None,
            zones: Vec::new(),
        }
    }

    fn fin(angle_deg: f64, rays: &[[[f64; 2]; 2]]) -> Sheet {
        Sheet {
            host: 0,
            angle_deg,
            rays: rays.iter().map(|r| r.map(DVec2::from_array)).collect(),
            thickness: 0.004,
        }
    }

    /// Signed volume after checking the cage is a closed manifold.
    fn volume(cage: &Cage) -> f64 {
        HalfEdgeMesh::from_polygons(cage.positions.clone(), &cage.faces).expect("cage must be a closed manifold");
        assert_eq!(cage.corner_uvs.len(), cage.faces.iter().map(Vec::len).sum::<usize>());
        assert_eq!(cage.spine_s.len(), cage.positions.len());
        signed_volume(&cage.positions, &cage.faces)
    }

    #[test]
    fn shaped_ring_corners_keep_their_direction() {
        let src = r##"
[meta]
name = "box"
target_height_m = 1.0

[[skeleton.joints]]
id = "a"
parent = "root"
pos = [0, 0, 0]

[[skeleton.joints]]
id = "b"
parent = "a"
pos = [0, 1, 0]

[[parts]]
id = "body"
kind = "sweep"
joints = ["a", "b"]
bind = "rigid"
material = "m"
sections = [
  { t = 0.0, poly = "oval", scale = [0.2, 0.2], square = 0.6, flat = [[270, 0.3]], pinch = [[90, 0.2, 40]] },
  { t = 1.0, poly = "oval", scale = [0.2, 0.2] },
]

[materials.m]
base = "#808080"
"##;
        let (ch, _) = crate::file::parse(src).unwrap();
        let part = &ch.parts[0];
        // Corner i points the same way on a squared, flattened, pinched ring
        // as on a round one, so rings of different shapes line up. (Near a
        // squared ring's axes its direction moves fast with the corner
        // angle, so it is found to a hundred-thousandth of a radian there.)
        for t in [0.0, 0.3, 1.0] {
            for i in 0..24 {
                let psi = wrap_angle(2.0 * PI * i as f64 / 24.0);
                let q = ring_point(part, 1.0, t, psi);
                assert!(wrap_angle(q.y.atan2(q.x) - psi).abs() < 1e-4, "{t} {i}: {} {psi}", q.y.atan2(q.x));
            }
        }
        // The square pushes the diagonals out; the flat brings the back in.
        let diagonal = ring_point(part, 1.0, 0.0, 0.25 * PI).length();
        assert!(diagonal > 1.05, "{diagonal}");
        assert!(ring_point(part, 1.0, 0.0, 1.5 * PI).length() <= 0.7 + 1e-9);
    }

    #[test]
    fn rings_doubling_their_corners_stay_quads_and_close() {
        for (na, nb) in [(8, 16), (16, 8), (12, 12)] {
            let faces = ring_faces(na, nb);
            assert!(faces.iter().all(|f| f.len() == 4), "{na} {nb}");
            // Each edge of either ring is in exactly one face.
            for (next, n) in [(false, na), (true, nb)] {
                for i in 0..n {
                    let (a, b) = ((next, i), (next, i + 1));
                    let uses = faces
                        .iter()
                        .filter(|f| (0..f.len()).any(|j| {
                            let (p, q) = (f[j], f[(j + 1) % f.len()]);
                            (p == a && q == b) || (p == b && q == a)
                        }))
                        .count();
                    assert_eq!(uses, 1, "{na} {nb} ring {next} edge {i}");
                }
            }
        }
        // Smoothing draws a finer ring in less, so it is built smaller to
        // end the size of its neighbours.
        assert!(zone_scale(8, 16) < 1.0 && zone_scale(8, 8) == 1.0);
    }

    #[test]
    fn rigid_sweep_has_one_ring_per_section() {
        let cage = sweep(&part(&straight(), vec![1, 2], BindMode::Rigid));
        assert_eq!(cage.positions.len(), 3 * 8);
        assert_eq!(cage.faces.len(), 2 * 8 + 2);
        assert!(volume(&cage) > 0.0);
        assert!((cage.positions[0] - DVec3::new(0.05, 0.0, 0.0)).length() < 1e-12);
    }

    #[test]
    fn chain_sweep_adds_rings_at_joints_and_mid_bones() {
        let js = bent();
        let p = part(&js, (1..=6).collect(), BindMode::Chain);
        let cage = sweep(&p);
        // Equal bones: joints at t = 0, 0.2 .. 1 and mid-bones at 0.1, 0.3 .. 0.9.
        // The sections (0, 0.5, 1) all coincide with those, so 11 rings.
        assert_eq!(cage.positions.len() / 8, 6 + 5);
        assert!(volume(&cage) > 0.0, "bent sweep must stay outward");
        // Rings at interior joints are centred on the joint.
        let ring_centre = |r: usize| cage.positions[r * 8..r * 8 + 8].iter().copied().sum::<DVec3>() / 8.0;
        let at_j1 = (0..cage.positions.len() / 8).any(|r| ring_centre(r).distance(js[2].world) < 1e-9);
        assert!(at_j1);
    }

    #[test]
    fn side_uvs_span_the_island() {
        let cage = sweep(&part(&straight(), vec![1, 2], BindMode::Rigid));
        let side = &cage.corner_uvs[..2 * 8 * 4];
        let min_v = side.iter().map(|u| u.y).fold(f64::INFINITY, f64::min);
        let max_u = side.iter().map(|u| u.x).fold(0.0, f64::max);
        assert!((min_v - uv::SIDE_V0).abs() < 1e-12);
        assert!((max_u - 1.0).abs() < 1e-12);
    }

    #[test]
    fn spine_angles_point_left_and_up_whichever_way_it_runs() {
        for js in [fish(), {
            let mut f = fish();
            // The same body with its chain running tail first.
            f[1].world.z = -0.2;
            f[3].world.z = 0.2;
            f
        }] {
            let spine = Spine::new(&part(&js, vec![1, 2, 3], BindMode::Chain).spine);
            let frame = spine.frame(0.3);
            assert!((spine.direction(&frame, 0.0) - DVec3::X).length() < 1e-12);
            assert!((spine.direction(&frame, 90.0) - DVec3::Y).length() < 1e-12);
            // Past the end, the spine carries straight on.
            let beyond = spine.frame(1.25);
            assert!((beyond.centre - js[3].world - (js[3].world - js[2].world) * 0.5).length() < 1e-12);
        }
    }

    #[test]
    fn rect_sweep_is_a_box_with_creased_rims_and_corners() {
        let cage = sweep(&crate_box());
        // Two rings of 4 corners, 4 sides and 2 caps: a box.
        assert_eq!((cage.positions.len(), cage.faces.len()), (8, 6));
        assert!((volume(&cage) - 0.4 * 0.2 * 0.5).abs() < 1e-12);
        // Its corners sit at the full half-widths, across (x) and up (y).
        assert!((cage.positions[0] - DVec3::new(0.2, 1.1, 0.0)).length() < 1e-12, "{}", cage.positions[0]);
        // 4 edges round each end ring at crease 2, 4 along the corners at 3.
        let count = |s: f64| cage.creases.iter().filter(|c| c.2 == s).count();
        assert_eq!((count(2.0), count(3.0)), (8, 4));
        let mut mesh = HalfEdgeMesh::from_polygons(cage.positions.clone(), &cage.faces).unwrap();
        for &(a, b, s) in &cage.creases {
            assert!(mesh.set_crease(a, b, s), "no edge {a}-{b}");
        }
        // The limit surface keeps the box's flat sides out to its bevels.
        let limit = mesh.subdivide().subdivide().limit().unwrap();
        let top = limit.positions.iter().map(|p| p.y).fold(f64::MIN, f64::max);
        assert!((top - 1.1).abs() < 1e-9, "{top}");
    }

    #[test]
    fn sheet_is_a_closed_outward_slab() {
        let js = fish();
        let host = part(&js, vec![1, 2, 3], BindMode::Chain);
        // A dorsal fin: rays from inside the body up and back.
        let dorsal = fin(90.0, &[[[0.3, 0.04], [0.4, 0.12]], [[0.45, 0.04], [0.55, 0.13]], [[0.6, 0.04], [0.7, 0.06]]]);
        let cage = sheet(&dorsal, &host);
        // 3 rays + 2 holding rows, 4 columns, both sides.
        assert_eq!(cage.positions.len(), 2 * 5 * 4);
        // Top and bottom 4 x 3 quads each, rim of 2 x (4 + 3).
        assert_eq!(cage.faces.len(), 2 * 4 * 3 + 2 * (4 + 3));
        let v = volume(&cage);
        assert!(v > 0.0);
        // Roughly the fin's area times its thickness.
        assert!(v < 0.2 * 0.1 * 0.004 && v > 0.1 * 0.05 * 0.004, "{v}");
        // It stands up from the body: the tips are above the spine, in the mid-plane.
        let top = cage.positions.iter().map(|p| p.y).fold(f64::MIN, f64::max);
        assert!((top - (0.2 + 0.13)).abs() < 0.01, "{top}");
        assert!(cage.positions.iter().all(|p| p.x.abs() <= 0.002 + 1e-12));
    }

    #[test]
    fn sheet_rays_may_run_either_way_and_past_the_end() {
        let js = fish();
        let host = part(&js, vec![1, 2, 3], BindMode::Chain);
        // A tail fin fanning out behind the last joint, listed bottom to top.
        let rays = [
            [[0.95, -0.01], [1.3, -0.08]],
            [[0.96, 0.0], [1.2, 0.0]],
            [[0.95, 0.01], [1.3, 0.08]],
        ];
        let cage = sheet(&fin(90.0, &rays), &host);
        assert!(volume(&cage) > 0.0);
        let back = cage.positions.iter().map(|p| p.z).fold(f64::MAX, f64::min);
        assert!(back < -0.2 - 0.1, "fin reaches past the tail: {back}");
        assert!(cage.spine_s.iter().any(|s| *s > 0.4));
    }

    #[test]
    fn closest_point_on_a_triangle_by_region() {
        let (a, b, c) = (DVec3::ZERO, DVec3::X, DVec3::Y);
        let at = |p: DVec3| {
            let w = closest_on_triangle(p, a, b, c);
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{w:?}");
            a * w[0] + b * w[1] + c * w[2]
        };
        // Above the face: straight down onto it.
        assert!((at(DVec3::new(0.2, 0.3, 0.7)) - DVec3::new(0.2, 0.3, 0.0)).length() < 1e-12);
        // Past each corner: the corner.
        assert_eq!(at(DVec3::new(-1.0, -1.0, 0.5)), a);
        assert_eq!(at(DVec3::new(2.0, -0.5, 0.0)), b);
        assert_eq!(at(DVec3::new(-0.5, 2.0, 0.0)), c);
        // Beside each edge: the edge.
        assert!((at(DVec3::new(0.5, -1.0, 0.3)) - DVec3::new(0.5, 0.0, 0.0)).length() < 1e-12);
        assert!((at(DVec3::new(-1.0, 0.5, 0.3)) - DVec3::new(0.0, 0.5, 0.0)).length() < 1e-12);
        assert!((at(DVec3::new(1.0, 1.0, 0.0)) - DVec3::new(0.5, 0.5, 0.0)).length() < 1e-12);
    }

}
