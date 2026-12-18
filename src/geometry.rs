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

use crate::file::{BindMode, Joint, Part, Sheet};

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
}

impl Builder {
    pub fn vertex(&mut self, p: DVec3, s: f64) -> u32 {
        self.positions.push(p);
        self.spine_s.push(s);
        (self.positions.len() - 1) as u32
    }

    pub fn face(&mut self, verts: Vec<u32>, uvs: impl IntoIterator<Item = DVec2>) {
        self.faces.push(verts);
        self.corner_uvs.extend(uvs);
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
    /// +1 or -1: the sign that turns `depth` toward up.
    up_sign: f64,
}

impl Spine {
    /// The spine through `points`, a sweep's [`Part::spine`].
    pub fn new(points: &[DVec3]) -> Self {
        let points = points.to_vec();
        let mut dist = vec![0.0];
        for w in points.windows(2) {
            let last = *dist.last().unwrap();
            dist.push(last + w[0].distance(w[1]));
        }
        let dirs: Vec<DVec3> = points.windows(2).map(|w| (w[1] - w[0]).normalize()).collect();
        let d0 = dirs[0];
        let reference = if d0.x.abs() < 0.9 { DVec3::X } else { DVec3::Z };
        let mut across = vec![(reference - d0 * reference.dot(d0)).normalize()];
        for k in 1..dirs.len() {
            let a = DQuat::from_rotation_arc(dirs[k - 1], dirs[k]) * across[k - 1];
            across.push((a - dirs[k] * a.dot(dirs[k])).normalize());
        }
        // Up is world +Y where the spine allows, else forward (+Z).
        let depth0 = d0.cross(across[0]);
        let up_sign = if depth0.y.abs() > 1e-9 {
            depth0.y.signum()
        } else if depth0.z >= 0.0 {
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
    /// `across` (the character's left), 90 is up.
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

/// Spine positions (0 to 1) of the rings to build.
///
/// Always one ring per section. A `chain`-bound part also gets a ring at
/// every joint and halfway along every bone, so it has geometry where it
/// bends. A `segments`-bound part gets a ring at every inner joint and at
/// each edge of the zone where it bends.
pub(crate) fn ring_ts(part: &Part, distances: &[f64]) -> Vec<f64> {
    let total = *distances.last().unwrap();
    let first = part.sections[0].t;
    let last = part.sections[part.sections.len() - 1].t;
    let mut ts: Vec<f64> = part.sections.iter().map(|s| s.t).collect();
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
    ts
}

/// A sweep's section half-widths at `t`, interpolated linearly between
/// sections and held at the end sections beyond them.
pub(crate) fn scale_at(part: &Part, t: f64) -> [f64; 2] {
    let s = &part.sections;
    let k = s
        .windows(2)
        .position(|w| t <= w[1].t)
        .unwrap_or(s.len() - 2);
    let (a, b) = (s[k], s[k + 1]);
    let u = ((t - a.t) / (b.t - a.t)).clamp(0.0, 1.0);
    [
        a.scale[0] + (b.scale[0] - a.scale[0]) * u,
        a.scale[1] + (b.scale[1] - a.scale[1]) * u,
    ]
}

/// Builds the cage of a `sweep` part.
///
/// Section `t` runs from 0 at the start of the spine to 1 at its end, by
/// length. Each ring has its section shape's corners (see
/// [`crate::file::Poly`]). A section's crease sharpens the ring of edges
/// round it; `corner_crease` sharpens the edges along a `rect`'s corners.
pub fn sweep(part: &Part) -> Cage {
    let spine = Spine::new(&part.spine);
    let total = spine.total();
    let poly = part.sections[0].poly;
    let sides = poly.sides();
    let n = sides as u32;
    let ts = ring_ts(part, spine.distances());
    let rings = ts.len();

    let mut positions = Vec::with_capacity(rings * sides);
    let mut spine_s = Vec::with_capacity(rings * sides);
    for &t in &ts {
        let f = spine.frame(t);
        let scale = scale_at(part, t);
        for i in 0..sides {
            let c = poly.corner(i);
            positions.push(f.centre + f.across * (c.x * scale[0]) + f.depth * (c.y * scale[1]));
            spine_s.push(t * total);
        }
    }

    let mut faces = Vec::with_capacity((rings - 1) * sides + 2);
    let mut corner_uvs = Vec::with_capacity((rings - 1) * sides * 4 + 2 * sides);
    for r in 0..rings - 1 {
        let (v0, v1) = (uv::side_v(ts[r]), uv::side_v(ts[r + 1]));
        let r = r as u32;
        for i in 0..n {
            let j = (i + 1) % n;
            faces.push(vec![r * n + i, r * n + j, (r + 1) * n + j, (r + 1) * n + i]);
            // U is not wrapped, so the last column meets the first at a seam.
            let (u0, u1) = (i as f64 / sides as f64, (i + 1) as f64 / sides as f64);
            corner_uvs.extend([
                DVec2::new(u0, v0),
                DVec2::new(u1, v0),
                DVec2::new(u1, v1),
                DVec2::new(u0, v1),
            ]);
        }
    }
    let disc = |centre: DVec2, i: u32| {
        let angle = 2.0 * PI * i as f64 / sides as f64;
        centre + uv::CAP_RADIUS * DVec2::new(angle.cos(), angle.sin())
    };
    // Start cap faces back down the spine; the end is closed forward.
    faces.push((0..n).rev().collect());
    corner_uvs.extend((0..n).rev().map(|i| disc(uv::CAP_START, i)));
    let last = (rings as u32 - 1) * n;
    let mut b = Builder {
        positions,
        spine_s,
        faces,
        corner_uvs,
        creases: Vec::new(),
    };
    let ring: Vec<u32> = (last..last + n).collect();
    crate::ends::close(&mut b, &ring, part.end, &spine, ts[rings - 1], scale_at(part, ts[rings - 1]));
    let Builder {
        positions,
        spine_s,
        faces,
        corner_uvs,
        ..
    } = b;

    let mut creases = Vec::new();
    for section in part.sections.iter().filter(|s| s.crease > 0.0) {
        if let Some(r) = ts.iter().position(|t| (t - section.t).abs() < 2e-9) {
            let r = r as u32;
            creases.extend((0..n).map(|i| (r * n + i, r * n + (i + 1) % n, section.crease)));
        }
    }
    if part.corner_crease > 0.0 && poly.has_corners() {
        for r in 0..rings as u32 - 1 {
            creases.extend((0..n).map(|i| (r * n + i, (r + 1) * n + i, part.corner_crease)));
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
        };
        Part {
            id: "p".into(),
            spine: joints.iter().map(|&j| js[j].world).collect(),
            bones: joints[..joints.len() - 1].to_vec(),
            joints,
            sections: vec![sec(0.0, 0.05), sec(0.5, 0.08), sec(1.0, 0.02)],
            corner_crease: 0.0,
            sheet: None,
            material: 0,
            bind,
            mirror: false,
            join: None,
            end: crate::file::End::Cap,
        }
    }

    /// A box on joint 1 along its own path, with creased ends and corners.
    fn crate_box() -> Part {
        let sec = |t: f64| Section {
            t,
            poly: Poly::Rect,
            scale: [0.2, 0.1],
            crease: 2.0,
        };
        Part {
            id: "box".into(),
            joints: vec![1],
            bones: vec![1],
            spine: vec![DVec3::new(0.0, 1.0, 0.0), DVec3::new(0.0, 1.0, 0.5)],
            sections: vec![sec(0.0), sec(1.0)],
            corner_crease: 3.0,
            sheet: None,
            material: 0,
            bind: BindMode::Rigid,
            mirror: false,
            join: None,
            end: crate::file::End::Cap,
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
}
