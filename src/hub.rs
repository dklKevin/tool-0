//! Joined sweeps: several sweeps built as one surface, such as legs that
//! meet a body.
//!
//! A sweep with `join` is built into its host's mesh. Where its centre line
//! leaves the host, a hole is cut in the host's cage: a block of quads,
//! `columns` round the host and `rows` along it, whose rim has as many
//! corners as the joined sweep's rings. The joined sweep's first ring sits a
//! little outside the host, and a band of quads bridges the rim to it, so
//! the join subdivides into a smooth fillet. Rings are added to the host so
//! each hole is about square; other host rings too close to a hole are
//! dropped, or reported if they carry a crease or a joint's bend.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use glam::DVec3;

use crate::diag::Diagnostic;
use crate::file::{BindMode, Joint, Part};
use crate::geometry::{self, Builder, Cage, Spine, scale_at, uv};

/// Steps when looking for where a joined sweep leaves its host.
const EXIT_STEPS: usize = 400;
/// A joined sweep's first ring sits past where it leaves the host by this
/// share of the hole's half-width, plus this share of its own radius.
const CLEARANCE_HOLE: f64 = 0.6;
const CLEARANCE_RADIUS: f64 = 0.5;
/// Host rings closer to a hole than this share of a row are dropped, or
/// reported if they carry a crease or a joint's bend.
const NEAR_ROW: f64 = 0.3;
/// How far each hole's rim moves toward a circle, so the fillet comes out
/// round instead of following the block of quads it was cut from.
const ROUND_RIM: f64 = 0.6;

/// Where one joined sweep meets its host.
#[derive(Debug, Clone)]
pub struct Port {
    /// Index into the character's parts.
    pub part: usize,
    /// Whether this is the mirror copy of a mirrored joined sweep.
    pub mirrored: bool,
    /// The joined sweep's joints, the joints that move its stretches, and
    /// its centre line, all mirrored for a mirror copy.
    pub joints: Vec<usize>,
    pub bones: Vec<usize>,
    pub spine: Vec<DVec3>,
    /// Host spine positions of the hole's two edges along the host.
    pub lo: f64,
    pub hi: f64,
    /// The hole's first host ring (index into [`Plan::ring_ts`]) and how
    /// many rows of quads it spans.
    pub row0: usize,
    pub rows: usize,
    /// The hole's first host corner and how many columns it spans.
    pub column: usize,
    pub columns: usize,
    /// Spine position of the joined sweep's first ring.
    pub start_t: f64,
}

/// A host and everything joined to it.
#[derive(Debug, Clone)]
pub struct Plan {
    pub host: usize,
    /// Spine positions of the host's rings.
    pub ring_ts: Vec<f64>,
    /// Each joined sweep, a mirrored one directly followed by its copy.
    pub ports: Vec<Port>,
}

/// A host sweep, for finding where things leave it.
struct Body<'a> {
    part: &'a Part,
    spine: Spine,
    sides: usize,
    /// The smooth surface's size against the cage's, round a ring.
    shrink: f64,
    first: f64,
    last: f64,
}

impl<'a> Body<'a> {
    fn new(part: &'a Part) -> Self {
        let sides = part.sections[0].poly.sides();
        Body {
            part,
            spine: Spine::new(&part.spine),
            sides,
            shrink: (2.0 + (2.0 * PI / sides as f64).cos()) / 3.0,
            first: part.sections[0].t,
            last: part.sections[part.sections.len() - 1].t,
        }
    }

    /// The host spine position nearest `q`, how far out `q` is (1 on the
    /// cage's ring, less inside), and its angle round the ring in the
    /// corners' terms (corner `i` is at `2πi / sides`).
    fn locate(&self, q: DVec3) -> (f64, f64, f64) {
        let t = self.spine.nearest(q).clamp(self.first, self.last);
        let f = self.spine.frame(t);
        let [sx, sy] = scale_at(self.part, t);
        let o = q - f.centre;
        let (x, y) = (o.dot(f.across) / sx, o.dot(f.depth) / sy);
        (t, (x * x + y * y).sqrt(), y.atan2(x))
    }

    fn inside(&self, q: DVec3) -> bool {
        self.locate(q).1 < self.shrink
    }

    /// Cage corner `i` of the ring at `t`.
    fn corner(&self, t: f64, i: usize) -> DVec3 {
        let f = self.spine.frame(t);
        let [sx, sy] = scale_at(self.part, t);
        let c = self.part.sections[0].poly.corner(i % self.sides);
        f.centre + f.across * (c.x * sx) + f.depth * (c.y * sy)
    }
}

/// The joint whose bone carries the host at distance `s` along its spine.
fn host_bone(host: &Part, distances: &[f64], s: f64) -> usize {
    if host.bind == BindMode::Rigid || host.joints.len() < 2 {
        return host.joints[0];
    }
    let k = (0..host.bones.len()).rfind(|&k| distances[k] <= s).unwrap_or(0);
    host.bones[k]
}

/// Host rings that must stay where they are: creased sections, and the
/// bend zones of a `segments`-bound host. Each with what it is, for errors.
fn fixed_rings(host: &Part, joints: &[Joint], distances: &[f64]) -> Vec<(f64, String)> {
    let total = distances[distances.len() - 1];
    let mut out: Vec<(f64, String)> = host
        .sections
        .iter()
        .filter(|s| s.crease > 0.0)
        .map(|s| (s.t, "a creased section".to_string()))
        .collect();
    if host.bind == BindMode::Segments {
        let gaps = geometry::segment_gaps(host, distances);
        for k in 1..distances.len() - 1 {
            if host.bones[k - 1] == host.bones[k] {
                continue;
            }
            let what = format!(
                "the joint between `{}` and `{}`",
                joints[host.bones[k - 1]].id, joints[host.bones[k]].id
            );
            for d in [distances[k] - gaps[k], distances[k], distances[k] + gaps[k]] {
                out.push((d / total, what.clone()));
            }
        }
    }
    out
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Plans every sweep joined to `host`: where each meets it, and the host's
/// rings. `paths` gives each part's place in the file, for errors.
pub fn plan(
    parts: &[Part],
    joints: &[Joint],
    mirror_of: &[usize],
    host: usize,
    paths: &[String],
) -> Result<Plan, Vec<Diagnostic>> {
    let h = &parts[host];
    let body = Body::new(h);
    let total = body.spine.total();
    let n = body.sides;
    let host_id = &h.id;
    let mut errs = Vec::new();
    let mut ports: Vec<Port> = Vec::new();

    for (pi, part) in parts.iter().enumerate().filter(|(_, q)| q.join == Some(host)) {
        let path = &paths[pi];
        let jspine = Spine::new(&part.spine);
        let jtotal = jspine.total();
        let t0 = part.sections[0].t;
        let t1 = part.sections[part.sections.len() - 1].t;
        let at = |k: usize| t0 + (t1 - t0) * k as f64 / EXIT_STEPS as f64;
        let inside = |t: f64| body.inside(jspine.frame(t).centre);

        // Where the centre line leaves the host.
        let t_exit = if !inside(t0) {
            t0
        } else {
            match (1..=EXIT_STEPS).find(|&k| !inside(at(k))) {
                None => {
                    errs.push(Diagnostic::new(
                        "bad_value",
                        format!("{path}.join"),
                        format!("`{}` stays inside `{host_id}`, so there is nowhere to join it", part.id),
                        format!("lengthen `{}` so it comes out of `{host_id}`, or remove join", part.id),
                    ));
                    continue;
                }
                Some(k) => {
                    let (mut a, mut b) = (at(k - 1), at(k));
                    for _ in 0..50 {
                        let m = 0.5 * (a + b);
                        if inside(m) {
                            a = m;
                        } else {
                            b = m;
                        }
                    }
                    b
                }
            }
        };
        let (tp, _, angle) = body.locate(jspine.frame(t_exit).centre);

        // The hole: as many rim corners as the joined sweep's rings have.
        let k = part.sections[0].poly.sides();
        let half = k / 2;
        let columns = half.div_ceil(2);
        let rows = half - columns;
        let step = 2.0 * PI / n as f64;
        let first = if columns % 2 == 0 {
            (angle / step).round() as i64 - (columns / 2) as i64
        } else {
            (angle / step).floor() as i64 - ((columns - 1) / 2) as i64
        };
        let column = first.rem_euclid(n as i64) as usize;
        let around: f64 = (0..columns)
            .map(|j| body.corner(tp, column + j).distance(body.corner(tp, column + j + 1)))
            .sum();
        let row = around / columns as f64;
        let half_t = 0.5 * rows as f64 * row / total;
        let (lo, hi) = (tp - half_t, tp + half_t);
        let margin = NEAR_ROW * row / total;
        if lo - margin <= body.first || hi + margin >= body.last {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{path}.join"),
                format!(
                    "`{}` meets `{host_id}` at t = {}, too close to its end for a join {:.4} m long",
                    part.id,
                    round3(tp),
                    rows as f64 * row
                ),
                format!("move where `{}` comes out of `{host_id}` (its joints or path) away from its ends", part.id),
            ));
            continue;
        }

        // The joined sweep's first ring, a little outside.
        let [sx, sy] = scale_at(part, t_exit);
        let start_t = t_exit + (CLEARANCE_HOLE * 0.5 * around + CLEARANCE_RADIUS * sx.max(sy)) / jtotal;
        if start_t >= t1 - 1e-6 {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{path}.join"),
                format!(
                    "`{}` leaves `{host_id}` at t = {} of its length, too close to its end to join",
                    part.id,
                    round3(t_exit)
                ),
                format!("lengthen `{}` or start it deeper inside `{host_id}`", part.id),
            ));
            continue;
        }

        // Its first joint should move with the host bone it meets.
        let bone = host_bone(h, body.spine.distances(), tp * total);
        let j0 = part.joints[0];
        if j0 != bone && joints[j0].parent != Some(bone) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{path}.joints[0]"),
                format!(
                    "`{}` meets `{host_id}` on bone `{}`, but its joint `{}` does not hang from it",
                    part.id, joints[bone].id, joints[j0].id
                ),
                format!(
                    "set parent = \"{}\" on `{}`, or move `{}` so it meets `{host_id}` on the bone of `{}`",
                    joints[bone].id,
                    joints[j0].id,
                    part.id,
                    joints[j0].parent.map_or("root", |p| joints[p].id.as_str())
                ),
            ));
            continue;
        }

        let port = Port {
            part: pi,
            mirrored: false,
            joints: part.joints.clone(),
            bones: part.bones.clone(),
            spine: part.spine.clone(),
            lo,
            hi,
            row0: 0,
            rows,
            column,
            columns,
            start_t,
        };
        if part.mirror {
            let mirror = Port {
                mirrored: true,
                joints: part.joints.iter().map(|&j| mirror_of[j]).collect(),
                bones: part.bones.iter().map(|&j| mirror_of[j]).collect(),
                spine: part.spine.iter().map(|v| DVec3::new(-v.x, v.y, v.z)).collect(),
                column: (n as i64 / 2 - column as i64 - columns as i64).rem_euclid(n as i64) as usize,
                ..port.clone()
            };
            ports.push(port);
            ports.push(mirror);
        } else {
            ports.push(port);
        }
    }

    // Holes against the host's fixed rings and against each other.
    let fixed = fixed_rings(h, joints, body.spine.distances());
    let margin = |p: &Port| NEAR_ROW * (p.hi - p.lo) / p.rows as f64;
    let name = |p: &Port| {
        let id = &parts[p.part].id;
        if p.mirrored {
            id.strip_suffix("_l").map_or(id.clone(), |s| format!("{s}_r"))
        } else {
            id.clone()
        }
    };
    for p in ports.iter().filter(|p| !p.mirrored) {
        let m = margin(p);
        if let Some((t, what)) = fixed.iter().find(|(t, _)| *t > p.lo - m && *t < p.hi + m) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{}.join", paths[p.part]),
                format!(
                    "`{}` meets `{host_id}` from t = {} to {}, across {what} (t = {})",
                    name(p),
                    round3(p.lo),
                    round3(p.hi),
                    round3(*t)
                ),
                format!(
                    "move where `{}` comes out of `{host_id}` (its joints or path) so the join clears t = {}",
                    name(p),
                    round3(*t)
                ),
            ));
        }
    }
    let row_m = |p: &Port| (p.hi - p.lo) / p.rows as f64 * total;
    for (i, p) in ports.iter().enumerate() {
        for q in &ports[i + 1..] {
            let (mp, mq) = (margin(p), margin(q));
            if !(p.lo < q.hi + mq.max(mp) && q.lo < p.hi + mp.max(mq)) {
                continue;
            }
            let same_rows = (p.lo - q.lo).abs() < 1e-9 && (p.hi - q.hi).abs() < 1e-9 && p.rows == q.rows;
            let columns_meet = {
                let ends = |c: usize, w: usize| (0..=w).map(move |j| (c + j) % n);
                ends(p.column, p.columns).any(|c| ends(q.column, q.columns).any(|d| d == c))
            };
            if same_rows && !columns_meet {
                continue;
            }
            let (pid, qid) = (name(p), name(q));
            let (problem, fix) = if same_rows {
                (
                    format!("`{qid}` meets `{host_id}` where `{pid}` does"),
                    format!("move where `{qid}` comes out of `{host_id}` round it, away from `{pid}`"),
                )
            } else {
                let need = 0.5 * (row_m(p) * p.rows as f64 + row_m(q) * q.rows as f64) + row_m(p).max(row_m(q));
                (
                    format!(
                        "`{qid}` meets `{host_id}` at t = {}, too close along it to where `{pid}` does (t = {})",
                        round3(0.5 * (q.lo + q.hi)),
                        round3(0.5 * (p.lo + p.hi))
                    ),
                    format!(
                        "move where `{qid}` and `{pid}` come out of `{host_id}` about {need:.4} m apart along it, or give `{host_id}` more corners so each join is smaller"
                    ),
                )
            };
            errs.push(Diagnostic::new("bad_value", format!("{}.join", paths[q.part]), problem, fix));
        }
    }
    if !errs.is_empty() {
        return Err(errs);
    }

    // Host rings: its own, less those too close to a hole, plus the holes' rows.
    let mut ring_ts: Vec<f64> = geometry::ring_ts(h, body.spine.distances())
        .into_iter()
        .filter(|&t| !ports.iter().any(|p| t > p.lo - margin(p) && t < p.hi + margin(p)))
        .collect();
    for p in &ports {
        ring_ts.extend((0..=p.rows).map(|j| p.lo + (p.hi - p.lo) * j as f64 / p.rows as f64));
    }
    ring_ts.sort_by(f64::total_cmp);
    ring_ts.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    for p in &mut ports {
        p.row0 = ring_ts
            .iter()
            .position(|t| (t - p.lo).abs() < 1e-9)
            .expect("each hole's first row is a host ring");
    }
    Ok(Plan {
        host,
        ring_ts,
        ports,
    })
}

/// The rim of a hole: host vertex indices, running the way the removed
/// faces ran round it (counter-clockwise seen from outside).
fn rim(port: &Port, sides: usize) -> Vec<u32> {
    let n = sides as u32;
    let v = |r: usize, j: usize| r as u32 * n + ((port.column + j) % sides) as u32;
    let (r0, rb, a) = (port.row0, port.row0 + port.rows, port.columns);
    let mut out: Vec<u32> = (0..=a).map(|j| v(r0, j)).collect();
    out.extend((r0 + 1..=rb).map(|r| v(r, a)));
    out.extend((0..a).rev().map(|j| v(rb, j)));
    out.extend((r0 + 1..rb).rev().map(|r| v(r, 0)));
    out
}

/// A joined sweep on its own: its first `k` vertices stand for the hole's
/// rim (`rim`, in order), then come its rings and end.
fn branch(part: &Part, port: &Port, rim: &[DVec3]) -> Builder {
    let spine = Spine::new(&port.spine);
    let total = spine.total();
    let k = rim.len();
    let mut b = Builder::default();
    for &p in rim {
        b.vertex(p, 0.0);
    }

    // Rings from the first one outside the host; others too close to it go.
    let [sx0, sy0] = scale_at(part, port.start_t);
    let mut ts = vec![port.start_t];
    ts.extend(
        geometry::ring_ts(part, spine.distances())
            .into_iter()
            .filter(|t| (t - port.start_t) * total > 0.5 * sx0.max(sy0)),
    );

    // Corner i of every ring faces rim corner i: same way round, and turned
    // to line up with the rim as closely as it can.
    let f0 = spine.frame(port.start_t);
    let phi: Vec<f64> = rim
        .iter()
        .map(|p| {
            let o = *p - f0.centre;
            (o.dot(f0.depth) / sy0).atan2(o.dot(f0.across) / sx0)
        })
        .collect();
    let wrap = |a: f64| (a + PI).rem_euclid(2.0 * PI) - PI;
    let turning: f64 = (0..k).map(|i| wrap(phi[(i + 1) % k] - phi[i])).sum();
    let dir = if turning >= 0.0 { 1.0 } else { -1.0 };
    let step = |i: usize| dir * 2.0 * PI * i as f64 / k as f64;
    let (sin, cos) = (0..k).fold((0.0, 0.0), |(s, c), i| {
        let a = phi[i] - step(i);
        (s + a.sin(), c + a.cos())
    });
    let offset = sin.atan2(cos);

    let mut prev: Vec<u32> = (0..k as u32).collect();
    let mut v_prev = uv::SIDE_V0;
    for &t in &ts {
        let f = spine.frame(t);
        let [sx, sy] = scale_at(part, t);
        let ring: Vec<u32> = (0..k)
            .map(|i| {
                let a = offset + step(i);
                b.vertex(f.centre + f.across * (a.cos() * sx) + f.depth * (a.sin() * sy), t * total)
            })
            .collect();
        let v = uv::side_v(t);
        b.band(&prev, &ring, v_prev, v);
        for s in part.sections.iter().filter(|s| s.crease > 0.0 && (s.t - t).abs() < 2e-9) {
            b.creases.extend((0..k).map(|i| (ring[i], ring[(i + 1) % k], s.crease)));
        }
        prev = ring;
        v_prev = v;
    }
    let t_last = ts[ts.len() - 1];
    crate::ends::close(&mut b, &prev, part.end, &spine, t_last, geometry::scale_at(part, t_last));
    b
}

/// Builds the host and everything joined to it as one cage.
///
/// Faces wind counter-clockwise seen from outside; a mirrored joined sweep
/// is built as the mirror image of its original, so the two match exactly.
pub fn build(plan: &Plan, parts: &[Part]) -> Cage {
    let h = &parts[plan.host];
    let body = Body::new(h);
    let total = body.spine.total();
    let sides = body.sides;
    let n = sides as u32;
    let ts = &plan.ring_ts;
    let rings = ts.len();

    let mut b = Builder::default();
    for &t in ts {
        for i in 0..sides {
            b.vertex(body.corner(t, i), t * total);
        }
    }
    let mut removed = vec![false; (rings - 1) * sides];
    for p in &plan.ports {
        for r in p.row0..p.row0 + p.rows {
            for j in 0..p.columns {
                removed[r * sides + (p.column + j) % sides] = true;
            }
        }
    }
    for r in 0..rings - 1 {
        let (v0, v1) = (uv::side_v(ts[r]), uv::side_v(ts[r + 1]));
        for i in 0..sides {
            if removed[r * sides + i] {
                continue;
            }
            let (r32, i32, j32) = (r as u32, i as u32, ((i + 1) % sides) as u32);
            let (u0, u1) = (i as f64 / sides as f64, (i + 1) as f64 / sides as f64);
            b.face(
                vec![r32 * n + i32, r32 * n + j32, (r32 + 1) * n + j32, (r32 + 1) * n + i32],
                [
                    glam::DVec2::new(u0, v0),
                    glam::DVec2::new(u1, v0),
                    glam::DVec2::new(u1, v1),
                    glam::DVec2::new(u0, v1),
                ],
            );
        }
    }
    let disc = |i: u32| {
        let angle = 2.0 * PI * i as f64 / sides as f64;
        uv::CAP_START + uv::CAP_RADIUS * glam::DVec2::new(angle.cos(), angle.sin())
    };
    b.face((0..n).rev().collect(), (0..n).rev().map(disc));
    let last = (rings as u32 - 1) * n;
    let ring: Vec<u32> = (last..last + n).collect();
    crate::ends::close(&mut b, &ring, h.end, &body.spine, ts[rings - 1], geometry::scale_at(h, ts[rings - 1]));
    for s in h.sections.iter().filter(|s| s.crease > 0.0) {
        if let Some(r) = ts.iter().position(|t| (t - s.t).abs() < 2e-9) {
            let r = r as u32;
            b.creases.extend((0..n).map(|i| (r * n + i, r * n + (i + 1) % n, s.crease)));
        }
    }
    let mut owner = vec![0u32; b.positions.len()];
    let mut face_owner = vec![0u32; b.faces.len()];

    // Round every rim first: in its own plane, each corner moves part way
    // to the circle of the rim's mean radius, keeping its direction.
    for port in &plan.ports {
        let ids = rim(port, sides);
        let pts: Vec<DVec3> = ids.iter().map(|&v| b.positions[v as usize]).collect();
        let k = pts.len();
        let centre = pts.iter().copied().sum::<DVec3>() / k as f64;
        let normal = (0..k)
            .map(|i| (pts[i] - centre).cross(pts[(i + 1) % k] - centre))
            .sum::<DVec3>()
            .normalize_or(DVec3::Y);
        let flat: Vec<DVec3> = pts.iter().map(|p| (*p - centre) - normal * (*p - centre).dot(normal)).collect();
        let radius = flat.iter().map(|d| d.length()).sum::<f64>() / k as f64;
        for (i, &v) in ids.iter().enumerate() {
            let target = pts[i] - flat[i] + flat[i].normalize_or_zero() * radius;
            b.positions[v as usize] = pts[i].lerp(target, ROUND_RIM);
        }
    }

    // Each joined sweep, built once and mirrored for its copy. The bridge
    // (its first `k` faces) takes the host's material, so the colour
    // changes at the joined sweep's first ring, not at the square hole.
    let mut pieces: BTreeMap<usize, (Builder, Vec<DVec3>)> = BTreeMap::new();
    for (pi, port) in plan.ports.iter().enumerate() {
        let rim_ids = rim(port, sides);
        if !port.mirrored {
            let rim_pos: Vec<DVec3> = rim_ids.iter().map(|&v| b.positions[v as usize]).collect();
            pieces.insert(port.part, (branch(&parts[port.part], port, &rim_pos), rim_pos));
        }
        let (piece, rim_pos) = &pieces[&port.part];
        let k = rim_pos.len();
        let flip = |v: DVec3| if port.mirrored { DVec3::new(-v.x, v.y, v.z) } else { v };
        // Rim corner i of the built sweep stands for this host vertex.
        let to_host: Vec<u32> = rim_pos
            .iter()
            .map(|&p| {
                let q = flip(p);
                *rim_ids
                    .iter()
                    .min_by(|&&x, &&y| {
                        let dx = b.positions[x as usize].distance_squared(q);
                        let dy = b.positions[y as usize].distance_squared(q);
                        dx.total_cmp(&dy)
                    })
                    .expect("a rim has corners")
            })
            .collect();
        let base = b.positions.len() as u32;
        let map = |v: u32| if (v as usize) < k { to_host[v as usize] } else { base + v - k as u32 };
        for v in k..piece.positions.len() {
            b.vertex(flip(piece.positions[v]), piece.spine_s[v]);
            owner.push(pi as u32 + 1);
        }
        let mut corner = 0;
        for (fi, f) in piece.faces.iter().enumerate() {
            let mut verts: Vec<u32> = f.iter().map(|&v| map(v)).collect();
            let mut uvs = piece.corner_uvs[corner..corner + f.len()].to_vec();
            corner += f.len();
            if port.mirrored {
                // A mirror image winds the other way; turn it back outward.
                verts.reverse();
                uvs.reverse();
            }
            b.face(verts, uvs);
            face_owner.push(if fi < k { 0 } else { pi as u32 + 1 });
        }
        b.creases.extend(piece.creases.iter().map(|&(x, y, s)| (map(x), map(y), s)));
    }

    // Drop the host vertices inside the holes.
    let mut used = vec![false; b.positions.len()];
    for f in &b.faces {
        for &v in f {
            used[v as usize] = true;
        }
    }
    let mut remap = vec![u32::MAX; used.len()];
    let mut next = 0u32;
    for (v, u) in used.iter().enumerate() {
        if *u {
            remap[v] = next;
            next += 1;
        }
    }
    let keep = |v: &usize| used[*v];
    Cage {
        positions: (0..used.len()).filter(keep).map(|v| b.positions[v]).collect(),
        spine_s: (0..used.len()).filter(keep).map(|v| b.spine_s[v]).collect(),
        owner: (0..used.len()).filter(keep).map(|v| owner[v]).collect(),
        faces: b.faces.iter().map(|f| f.iter().map(|&v| remap[v as usize]).collect()).collect(),
        corner_uvs: b.corner_uvs,
        creases: b
            .creases
            .iter()
            .map(|&(x, y, s)| (remap[x as usize], remap[y as usize], s))
            .collect(),
        face_owner,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::file::parse;
    use crate::fixtures::BUG;
    use crate::geometry::signed_volume;
    use crate::mesh::HalfEdgeMesh;

    fn bug_plan(src: &str) -> (crate::file::Character, Plan) {
        let (ch, _) = parse(src).unwrap();
        let paths: Vec<String> = (0..ch.parts.len()).map(|i| format!("parts[{i}]")).collect();
        let plan = plan(&ch.parts, &ch.joints, &ch.mirror_of, 0, &paths).unwrap();
        (ch, plan)
    }

    #[test]
    fn holes_sit_where_the_legs_leave_the_body() {
        let (_, plan) = bug_plan(BUG);
        assert_eq!(plan.ports.len(), 2);
        let (l, r) = (&plan.ports[0], &plan.ports[1]);
        // oval_8 legs: a hole 2 columns round and 2 rows along, at z = 0
        // (t = 0.5), on the left (corner 0) and right (corner 8) of oval_16.
        assert_eq!((l.columns, l.rows, r.columns, r.rows), (2, 2, 2, 2));
        assert!(((l.lo + l.hi) * 0.5 - 0.5).abs() < 1e-6);
        assert_eq!((l.column, r.column), (15, 7));
        assert!(!l.mirrored && r.mirrored && r.joints != l.joints);
        // The holes' rows are host rings.
        for j in 0..=l.rows {
            let t = l.lo + (l.hi - l.lo) * j as f64 / l.rows as f64;
            assert!((plan.ring_ts[l.row0 + j] - t).abs() < 1e-9);
        }
    }

    #[test]
    fn joined_cage_is_one_closed_outward_surface_and_symmetric() {
        let (ch, plan) = bug_plan(BUG);
        let cage = build(&plan, &ch.parts);
        let mesh = HalfEdgeMesh::from_polygons(cage.positions.clone(), &cage.faces).expect("closed manifold");
        assert!(signed_volume(&cage.positions, &cage.faces) > 0.0);
        assert!(mesh.subdivide().limit().is_ok());
        assert_eq!(cage.owner.len(), cage.positions.len());
        assert_eq!(cage.face_owner.len(), cage.faces.len());
        assert_eq!(cage.corner_uvs.len(), cage.faces.iter().map(Vec::len).sum::<usize>());
        // Each leg owns the same number of vertices, all on its side.
        for (o, sign) in [(1, 1.0), (2, -1.0)] {
            let xs: Vec<f64> = cage.positions.iter().zip(&cage.owner).filter(|(_, w)| **w == o).map(|(p, _)| p.x).collect();
            assert!(!xs.is_empty() && xs.iter().all(|x| x * sign > 0.1));
        }
        // Mirror symmetric: every vertex has its mirror image.
        for p in &cage.positions {
            let m = DVec3::new(-p.x, p.y, p.z);
            assert!(cage.positions.iter().any(|q| q.distance(m) < 1e-9), "{p}");
        }
    }

    #[test]
    fn join_problems_are_reported_with_fixes() {
        let errs = |src: String| crate::file::parse(&src).expect_err("expected errors");
        // The leg stays inside the body.
        let e = errs(BUG.replace("pos = [0.25, 0, 0]", "pos = [0.03, 0, 0]").replace("pos = [0.05, -0.25, 0]", "pos = [0, -0.05, 0]"));
        assert_eq!(e[0].path, "parts[1].join", "{e:?}");
        assert!(e[0].problem.contains("stays inside"), "{e:?}");
        // The leg's first joint does not hang from the body bone it meets.
        let e = errs(BUG.replace("parent = \"body\"\npos = [0.1, 0, 0.4]", "parent = \"root\"\npos = [0.1, 0.3, 0]"));
        assert_eq!(e[0].path, "parts[1].joints[0]", "{e:?}");
        assert!(e[0].fix.contains("parent = \"body\""), "{e:?}");
        // A second pair of legs too close along the body.
        let leg2 = BUG[BUG.find("[[parts]]\nid = \"leg_l\"").unwrap()..BUG.find("[materials").unwrap()]
            .replace("leg_l", "leg2_l")
            .replace("\"hip_l\", \"knee_l\", \"foot_l\"", "\"hip2_l\", \"knee2_l\", \"foot2_l\"");
        let joints2 = "[[skeleton.joints]]\nid = \"hip2_l\"\nparent = \"body\"\npos = [0.1, 0, 0.45]\nmirror_x = true\n\n\
                       [[skeleton.joints]]\nid = \"knee2_l\"\nparent = \"hip2_l\"\npos = [0.25, 0, 0]\n\n\
                       [[skeleton.joints]]\nid = \"foot2_l\"\nparent = \"knee2_l\"\npos = [0.05, -0.25, 0]\n\n";
        let src = BUG.replacen("[[parts]]", &format!("{joints2}[[parts]]"), 1).replace("[materials.shell]", &format!("{leg2}[materials.shell]"));
        let e = errs(src);
        assert_eq!(e[0].path, "parts[2].join", "{e:?}");
        assert!(e[0].problem.contains("too close along it"), "{e:?}");
        // A body joint where the leg meets it.
        let src = BUG
            .replace("[[skeleton.joints]]\nid = \"front\"", "[[skeleton.joints]]\nid = \"mid\"\nparent = \"body\"\npos = [0, 0, 0.35]\n\n[[skeleton.joints]]\nid = \"front\"")
            .replace("parent = \"body\"\npos = [0.1, 0, 0.4]", "parent = \"mid\"\npos = [0.1, 0, 0.05]")
            .replace("parent = \"body\"\npos = [0, 0, 0.8]", "parent = \"mid\"\npos = [0, 0, 0.45]")
            .replace("joints = [\"body\", \"front\"]\nbind = \"rigid\"", "joints = [\"body\", \"mid\", \"front\"]\nbind = \"segments\"");
        let e = errs(src);
        assert_eq!(e[0].path, "parts[1].join", "{e:?}");
        assert!(e[0].problem.contains("across the joint between `body` and `mid`"), "{e:?}");
    }
}
