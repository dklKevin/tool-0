//! Joined sweeps and sockets: several sweeps built as one surface, such as
//! legs that meet a body, and recesses cut into a sweep, such as eye
//! sockets.
//!
//! A sweep joined at the side is built into its host's mesh. Where its
//! centre line leaves the host, a hole is cut in the host's cage: a block of
//! quads, `columns` round the host and `rows` along it, whose rim has as
//! many corners as the joined sweep's rings. The joined sweep's first ring
//! sits a little outside the host, and a band of quads bridges the rim to
//! it, so the join subdivides into a smooth fillet. Rings are added to the
//! host so each hole is about square; other host rings too close to a hole
//! are dropped, or reported if they carry a crease or a joint's bend.
//!
//! A pair of legs joined at the hip share one end of the host instead: the
//! end ring is split at its front and back, and each leg takes one half
//! plus a crotch of new vertices down the middle, bridged to its first ring.
//!
//! A socket is a hole cut like a side join's, but its rim is bridged to an
//! opening on the host's surface, from which a lining runs in to a rounded
//! bottom.

use std::collections::{BTreeMap, HashSet};
use std::f64::consts::PI;

use glam::{DVec2, DVec3};

use crate::diag::Diagnostic;
use crate::file::{BindMode, JoinAt, Joint, Part, Socket};
use crate::geometry::{self, Builder, Cage, Spine, scale_at, uv};

/// Steps when looking for where a joined sweep leaves its host.
const EXIT_STEPS: usize = 400;
/// A side-joined sweep's first ring sits past where it leaves the host by
/// this share of the hole's half-width, plus this share of its own radius.
const CLEARANCE_HOLE: f64 = 0.6;
const CLEARANCE_RADIUS: f64 = 0.5;
/// Host rings closer to a hole than this share of a row are dropped, or
/// reported if they carry a crease or a joint's bend.
const NEAR_ROW: f64 = 0.3;
/// How far each side hole's rim moves toward a circle, so the fillet comes
/// out round instead of following the block of quads it was cut from.
const ROUND_RIM: f64 = 0.6;
/// A hip leg's first ring sits past the host's end by this share of its
/// own radius.
const HIP_CLEARANCE: f64 = 0.6;
/// How far past the end ring the middle of the crotch hangs, against the
/// ring's half-depth.
const CROTCH_DROP: f64 = 0.25;
/// A hip leg must leave the end ring within this share of its size, and
/// at least `HIP_OFF_CENTRE` of its half-width off the centre line.
const HIP_INSIDE: f64 = 0.9;
const HIP_OFF_CENTRE: f64 = 0.05;
/// A socket's hole reaches this share of its opening's size past the
/// opening, so the band round the opening is not too thin.
const SOCKET_MARGIN: f64 = 0.35;
/// A socket's lining: fraction of its depth, and size against the opening.
/// The last ring is closed by the bottom.
const SOCKET_RINGS: [(f64, f64); 4] = [(0.12, 0.93), (0.5, 0.88), (0.85, 0.7), (1.0, 0.35)];
/// Crease round a socket's opening, so its edge stays defined.
const SOCKET_LIP_CREASE: f64 = 1.0;

/// What meets the host at a port.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PortKind {
    /// A joined sweep through a hole in the host's side.
    Side,
    /// A joined sweep out of the host's first end (`last` false) or its last,
    /// on the character's left (`left`) or right.
    Hip { last: bool, left: bool },
    /// A socket: index into the character's sockets, and its opening's
    /// centre as a host spine position and corner angle.
    Socket { socket: usize, t: f64, phi: f64 },
}

/// Where one joined sweep or socket meets its host.
#[derive(Debug, Clone)]
pub struct Port {
    pub kind: PortKind,
    /// Index into the character's parts: the joined sweep, or the host for
    /// a socket.
    pub part: usize,
    /// Index into [`Plan::ports`] of the port this one mirrors, or its own.
    pub source: usize,
    /// Whether this is the mirror copy of a mirrored join or socket.
    pub mirrored: bool,
    /// The joined sweep's joints, the joints that move its stretches, and
    /// its centre line, all mirrored for a mirror copy; the host's for a
    /// socket.
    pub joints: Vec<usize>,
    pub bones: Vec<usize>,
    pub spine: Vec<DVec3>,
    /// Host spine positions of a hole's two edges along the host; for a hip,
    /// both are the end's.
    pub lo: f64,
    pub hi: f64,
    /// A hole's first host ring (index into [`Plan::ring_ts`]) and how many
    /// rows of quads it spans; a hip's end ring, and no rows.
    pub row0: usize,
    pub rows: usize,
    /// A hole's first host corner and how many columns it spans.
    pub column: usize,
    pub columns: usize,
    /// Corners round the host's rings where the port is.
    pub sides: usize,
    /// Spine position of a joined sweep's first ring.
    pub start_t: f64,
}

impl Port {
    /// Whether the port cuts a hole in the host's side.
    fn holed(&self) -> bool {
        self.rows > 0
    }
}

/// A host and everything joined to it or cut into it.
#[derive(Debug, Clone)]
pub struct Plan {
    pub host: usize,
    /// Spine positions of the host's rings.
    pub ring_ts: Vec<f64>,
    /// Each joined sweep and socket, a mirrored one directly followed by its
    /// copy.
    pub ports: Vec<Port>,
}

/// A host sweep, for finding where things leave it.
struct Body<'a> {
    part: &'a Part,
    spine: Spine,
    sides: usize,
    first: f64,
    last: f64,
    /// Whether any section is squared, flattened or pinched.
    shaped: bool,
}

impl<'a> Body<'a> {
    fn new(part: &'a Part) -> Self {
        let sides = part.sections[0].poly.sides();
        Body {
            part,
            spine: Spine::new(&part.spine),
            sides,
            first: part.sections[0].t,
            last: part.sections[part.sections.len() - 1].t,
            shaped: !geometry::plain(part),
        }
    }

    /// The host spine position nearest `q`, how far out `q` is (1 on the
    /// cage's ring, less inside), and its angle round the ring in the
    /// corners' terms (corner `i` is at `2πi / sides`).
    fn locate(&self, q: DVec3) -> (f64, f64, f64) {
        geometry::locate(self.part, &self.spine, q)
    }

    fn inside(&self, q: DVec3) -> bool {
        let (t, r, _) = self.locate(q);
        let n = self.sides_at(t);
        r < (2.0 + (2.0 * PI / n as f64).cos()) / 3.0
    }

    /// Corners round the ring at `t`: more in a zone that builds it finer.
    fn sides_at(&self, t: f64) -> usize {
        let d = geometry::zone_detail(self.part, t);
        self.sides << (d.log2().round().clamp(0.0, 2.0) as u32)
    }

    /// Cage corner `i` of the ring at `t`.
    fn corner(&self, t: f64, i: usize) -> DVec3 {
        self.corner_of(t, i, self.sides_at(t))
    }

    /// Cage corner `i` of a ring of `n` corners at `t`.
    fn corner_of(&self, t: f64, i: usize, n: usize) -> DVec3 {
        let f = self.spine.frame(t);
        let [sx, sy] = scale_at(self.part, t);
        let c = if self.shaped {
            geometry::ring_point(self.part, self.spine.up_sign(), t, 2.0 * PI * (i % n) as f64 / n as f64)
        } else if n == self.sides {
            self.part.sections[0].poly.corner(i % n)
        } else {
            crate::file::Poly::Oval(n).corner(i % n)
        } * geometry::zone_scale(self.sides, n);
        f.centre + f.across * (c.x * sx) + f.depth * (c.y * sy)
    }

    /// Total length of `columns` cage edges round the ring at `t` from
    /// corner `column`.
    fn around(&self, t: f64, column: usize, columns: usize) -> f64 {
        (0..columns).map(|j| self.corner(t, column + j).distance(self.corner(t, column + j + 1))).sum()
    }
}

/// The joint whose bone carries the host at distance `s` along its spine.
pub(crate) fn host_bone(host: &Part, distances: &[f64], s: f64) -> usize {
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

/// Where the centre line of `jspine` first crosses from `<= 0` to `> 0` on
/// `side`, between spine positions `t0` and `t1`; `t0` itself if it starts
/// out there.
fn crossing(jspine: &Spine, t0: f64, t1: f64, side: impl Fn(DVec3) -> f64) -> Option<f64> {
    let at = |k: usize| t0 + (t1 - t0) * k as f64 / EXIT_STEPS as f64;
    let out = |t: f64| side(jspine.frame(t).centre) > 0.0;
    if out(t0) {
        return Some(t0);
    }
    let k = (1..=EXIT_STEPS).find(|&k| out(at(k)))?;
    let (mut a, mut b) = (at(k - 1), at(k));
    for _ in 0..50 {
        let m = 0.5 * (a + b);
        if out(m) {
            b = m;
        } else {
            a = m;
        }
    }
    Some(b)
}

/// Plans every sweep joined to `host` and every socket cut into it: where
/// each meets it, and the host's rings. `paths` gives each part's place in
/// the file, for errors.
pub fn plan(
    parts: &[Part],
    joints: &[Joint],
    mirror_of: &[usize],
    sockets: &[Socket],
    host: usize,
    paths: &[String],
) -> Result<Plan, Vec<Diagnostic>> {
    let h = &parts[host];
    let body = Body::new(h);
    let total = body.spine.total();
    let host_id = &h.id;
    let mut errs = Vec::new();
    let mut ports: Vec<Port> = Vec::new();
    let mirror_port = |port: &Port, at: usize| Port {
        mirrored: true,
        source: at,
        joints: port.joints.iter().map(|&j| mirror_of[j]).collect(),
        bones: port.bones.iter().map(|&j| mirror_of[j]).collect(),
        spine: port.spine.iter().map(|v| DVec3::new(-v.x, v.y, v.z)).collect(),
        column: if port.holed() {
            (port.sides as i64 / 2 - port.column as i64 - port.columns as i64).rem_euclid(port.sides as i64) as usize
        } else {
            0
        },
        kind: match port.kind {
            PortKind::Hip { last, left } => PortKind::Hip { last, left: !left },
            PortKind::Socket { socket, t, phi } => PortKind::Socket { socket, t, phi: PI - phi },
            PortKind::Side => PortKind::Side,
        },
        ..port.clone()
    };
    let push = |ports: &mut Vec<Port>, mut port: Port, mirror: bool| {
        let at = ports.len();
        port.source = at;
        if mirror {
            let copy = mirror_port(&port, at);
            ports.push(port);
            ports.push(copy);
        } else {
            ports.push(port);
        }
    };

    for (pi, part) in parts.iter().enumerate().filter(|(_, q)| q.join == Some(host)) {
        let path = &paths[pi];
        let jspine = Spine::new(&part.spine);
        let jtotal = jspine.total();
        let t0 = part.sections[0].t;
        let t1 = part.sections[part.sections.len() - 1].t;

        if part.join_at == JoinAt::Hip {
            // Out through whichever end ring it crosses first.
            let ends: Vec<(bool, f64, f64)> = [(false, body.first), (true, body.last)]
                .into_iter()
                .filter_map(|(last, te)| {
                    let f = body.spine.frame(te);
                    let out = if last { f.tangent } else { -f.tangent };
                    crossing(&jspine, t0, t1, |q| (q - f.centre).dot(out)).map(|t| (last, te, t))
                })
                .collect();
            let Some(&(last, te, t_exit)) = ends.iter().min_by(|a, b| a.2.total_cmp(&b.2)) else {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{path}.join"),
                    format!("`{}` does not come out of either end of `{host_id}`, so it cannot join at the hip", part.id),
                    format!(
                        "start `{}` inside `{host_id}` near one end and run it out through that end, or join at the side",
                        part.id
                    ),
                ));
                continue;
            };
            let f = body.spine.frame(te);
            let q = jspine.frame(t_exit).centre;
            let [sx, sy] = scale_at(h, te);
            let o = q - f.centre;
            let (x, y) = (o.dot(f.across) / sx, o.dot(f.depth) / sy);
            let where_ = if last { "last end" } else { "first end" };
            if (x * x + y * y).sqrt() >= HIP_INSIDE || x.abs() < HIP_OFF_CENTRE {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{path}.join"),
                    format!(
                        "`{}` leaves the {where_} of `{host_id}` at {}, {}",
                        part.id,
                        crate::file::fmt_point(q),
                        if x.abs() < HIP_OFF_CENTRE { "on its centre line" } else { "outside its end ring" }
                    ),
                    format!(
                        "move `{}`'s joints so it comes out through the end ring between x = {:.3} and {:.3} on its side",
                        part.id,
                        HIP_OFF_CENTRE * sx,
                        HIP_INSIDE * sx
                    ),
                ));
                continue;
            }
            let [lx, ly] = scale_at(part, t_exit);
            let start_t = t_exit + HIP_CLEARANCE * lx.max(ly) / jtotal;
            if start_t >= t1 - 1e-6 {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{path}.join"),
                    format!("`{}` leaves `{host_id}` too close to its own end to join", part.id),
                    format!("lengthen `{}` or start it deeper inside `{host_id}`", part.id),
                ));
                continue;
            }
            let bone = host_bone(h, body.spine.distances(), te * total);
            let j0 = part.joints[0];
            if j0 != bone && joints[j0].parent != Some(bone) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{path}.joints[0]"),
                    format!(
                        "`{}` leaves the {where_} of `{host_id}`, carried by bone `{}`, but its joint `{}` does not hang from it",
                        part.id, joints[bone].id, joints[j0].id
                    ),
                    format!("set parent = \"{}\" on `{}`", joints[bone].id, joints[j0].id),
                ));
                continue;
            }
            if ports.iter().any(|p| matches!(p.kind, PortKind::Hip { last: l, .. } if l == last)) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{path}.join"),
                    format!("`{}` leaves the {where_} of `{host_id}`, which another pair of legs already takes", part.id),
                    "join one pair at each end, and others at the side",
                ));
                continue;
            }
            let port = Port {
                kind: PortKind::Hip { last, left: x > 0.0 },
                part: pi,
                source: 0,
                mirrored: false,
                joints: part.joints.clone(),
                bones: part.bones.clone(),
                spine: part.spine.clone(),
                lo: te,
                hi: te,
                row0: 0,
                rows: 0,
                column: 0,
                columns: 0,
                sides: body.sides_at(te),
                start_t,
            };
            push(&mut ports, port, part.mirror);
            continue;
        }

        // Where the centre line leaves the host's side.
        let Some(t_exit) = crossing(&jspine, t0, t1, |q| if body.inside(q) { 0.0 } else { 1.0 }) else {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{path}.join"),
                format!("`{}` stays inside `{host_id}`, so there is nowhere to join it", part.id),
                format!("lengthen `{}` so it comes out of `{host_id}`, or remove join", part.id),
            ));
            continue;
        };
        let (tp, _, angle) = body.locate(jspine.frame(t_exit).centre);

        // The hole: as many rim corners as the joined sweep's rings have.
        let k = part.sections[0].poly.sides();
        let half = k / 2;
        let columns = half.div_ceil(2);
        let rows = half - columns;
        let n = body.sides_at(tp);
        let step = 2.0 * PI / n as f64;
        let first = if columns % 2 == 0 {
            (angle / step).round() as i64 - (columns / 2) as i64
        } else {
            (angle / step).floor() as i64 - ((columns - 1) / 2) as i64
        };
        let column = first.rem_euclid(n as i64) as usize;
        let around = body.around(tp, column, columns);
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
            kind: PortKind::Side,
            part: pi,
            source: 0,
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
            sides: n,
            start_t,
        };
        push(&mut ports, port, part.mirror);
    }

    // Sockets: a hole round each opening, a little bigger than it.
    for (si, s) in sockets.iter().enumerate().filter(|(_, s)| s.host == host) {
        let phi = geometry::phi_of(h, &body.spine, s.t, s.angle_deg);
        let [sx, sy] = scale_at(h, s.t);
        let speed = (sx * sx * phi.sin().powi(2) + sy * sy * phi.cos().powi(2)).sqrt();
        let reach = s.half[0] * (1.0 + SOCKET_MARGIN) / speed;
        let n = body.sides_at(s.t);
        let step = 2.0 * PI / n as f64;
        let lo_i = ((phi - reach) / step).floor() as i64;
        let hi_i = ((phi + reach) / step).ceil() as i64;
        let columns = ((hi_i - lo_i).max(2)) as usize;
        if columns > n / 2 - 1 {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{}.{}", s.path, if s.half[0] == s.half[1] { "radius" } else { "size" }),
                format!("{} is too wide for `{host_id}`: it would reach half way round it", s.path),
                format!("make it narrower, or give `{host_id}` more corners"),
            ));
            continue;
        }
        let column = lo_i.rem_euclid(n as i64) as usize;
        let cell = body.around(s.t, column, columns) / columns as f64;
        let half_t = s.half[1] * (1.0 + SOCKET_MARGIN) / total;
        let rows = ((2.0 * half_t * total / cell).round() as usize).max(2);
        let (lo, hi) = (s.t - half_t, s.t + half_t);
        let margin = NEAR_ROW * (hi - lo) / rows as f64;
        if lo - margin <= body.first || hi + margin >= body.last {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{}.t", s.path),
                format!(
                    "{} at t = {} reaches past `{host_id}`'s sections, which run from t = {} to {}",
                    s.path,
                    s.t,
                    body.first,
                    body.last
                ),
                format!("move it toward the middle of `{host_id}`, or make it smaller"),
            ));
            continue;
        }
        let port = Port {
            kind: PortKind::Socket { socket: si, t: s.t, phi },
            part: host,
            source: 0,
            mirrored: false,
            joints: h.joints.clone(),
            bones: h.bones.clone(),
            spine: h.spine.clone(),
            lo,
            hi,
            row0: 0,
            rows,
            column,
            columns,
            sides: n,
            start_t: 0.0,
        };
        push(&mut ports, port, s.mirror);
    }

    // Holes whose rows overlap share one grid of rows, so many limbs can
    // leave one stretch of the host side by side, each in its own columns:
    // every hole's edges move to the nearest lines of a common step.
    snap_rows(&mut ports);
    for p in ports.iter().filter(|p| !p.mirrored && p.holed()) {
        let m = NEAR_ROW * (p.hi - p.lo) / p.rows as f64;
        if p.lo - m <= body.first || p.hi + m >= body.last {
            errs.push(Diagnostic::new(
                "bad_value",
                match p.kind {
                    PortKind::Socket { socket, .. } => format!("{}.t", sockets[socket].path),
                    _ => format!("{}.join", paths[p.part]),
                },
                format!(
                    "`{}` meets `{host_id}` from t = {} to {}, too close to its end once lined up with the holes beside it",
                    parts[p.part].id,
                    round3(p.lo),
                    round3(p.hi)
                ),
                "move it away from the host's ends",
            ));
        }
    }

    // Holes against the host's fixed rings and against each other.
    let fixed = fixed_rings(h, joints, body.spine.distances());
    let margin = |p: &Port| NEAR_ROW * (p.hi - p.lo) / p.rows as f64;
    let name = |p: &Port| match p.kind {
        PortKind::Socket { socket, .. } => {
            format!("{}{}", sockets[socket].path, if p.mirrored { " (mirror)" } else { "" })
        }
        _ => {
            let id = &parts[p.part].id;
            if p.mirrored {
                id.strip_suffix("_l").map_or(id.clone(), |s| format!("{s}_r"))
            } else {
                id.clone()
            }
        }
    };
    let path_of = |p: &Port| match p.kind {
        PortKind::Socket { socket, .. } => format!("{}.t", sockets[socket].path),
        _ => format!("{}.join", paths[p.part]),
    };
    let moves = |p: &Port| match p.kind {
        PortKind::Socket { .. } => format!("move {}", name(p)),
        _ => format!("move where `{}` comes out of `{host_id}` (its joints or path)", name(p)),
    };
    for p in ports.iter().filter(|p| !p.mirrored && p.holed()) {
        let m = margin(p);
        if let Some((t, what)) = fixed.iter().find(|(t, _)| *t > p.lo - m && *t < p.hi + m) {
            errs.push(Diagnostic::new(
                "bad_value",
                path_of(p),
                format!(
                    "`{}` meets `{host_id}` from t = {} to {}, across {what} (t = {})",
                    name(p),
                    round3(p.lo),
                    round3(p.hi),
                    round3(*t)
                ),
                format!("{} so it clears t = {}", moves(p), round3(*t)),
            ));
        }
    }
    let row_m = |p: &Port| (p.hi - p.lo) / p.rows as f64 * total;
    let holed: Vec<&Port> = ports.iter().filter(|p| p.holed()).collect();
    for (i, p) in holed.iter().enumerate() {
        for q in &holed[i + 1..] {
            let (mp, mq) = (margin(p), margin(q));
            if !(p.lo < q.hi + mq.max(mp) && q.lo < p.hi + mp.max(mq)) {
                continue;
            }
            let same_rows = (p.lo - q.lo).abs() < 1e-9 && (p.hi - q.hi).abs() < 1e-9 && p.rows == q.rows;
            // On one grid of rows: they share a ring line, or a row of faces
            // lies between them.
            let on_grid = |t: f64, o: &Port| {
                let step = (o.hi - o.lo) / o.rows as f64;
                let k = (t - o.lo) / step;
                (k - k.round()).abs() < 1e-6
            };
            let aligned = on_grid(q.lo, p) && on_grid(q.hi, p);
            let share_rings = p.lo < q.hi + 1e-9 && q.lo < p.hi + 1e-9;
            let shared = {
                let n = p.sides;
                let ends = |c: usize, w: usize| (0..=w).map(move |j| (c + j) % n);
                ends(p.column, p.columns).filter(|c| ends(q.column, q.columns).any(|d| d == *c)).count()
            };
            // Sockets may share one column of corners: each rim takes one side
            // of it. A join's rim is rounded, so it may not.
            let sockets_only = matches!(p.kind, PortKind::Socket { .. }) && matches!(q.kind, PortKind::Socket { .. });
            if same_rows && (shared == 0 || (sockets_only && shared == 1)) {
                continue;
            }
            if aligned && (!share_rings || shared == 0) {
                continue;
            }
            let (pid, qid) = (name(p), name(q));
            let pair = q.mirrored && std::ptr::eq(*p, &ports[q.source]);
            // Lined up on one grid of rows, they sit side by side when they
            // overlap more along the host than round it (move one round),
            // and one past the other when they overlap more round it (move
            // one along).
            let row_overlap = (p.hi.min(q.hi) - p.lo.max(q.lo)).max(0.0) / (p.hi - p.lo).min(q.hi - q.lo).max(1e-12);
            let column_overlap = shared as f64 / (p.columns.min(q.columns) + 1) as f64;
            let side_by_side = same_rows || (aligned && row_overlap >= column_overlap);
            let (problem, fix) = if same_rows && pair && sockets_only {
                (
                    format!("`{pid}` and its mirror overlap across the middle of `{host_id}`"),
                    format!("move {} further from the middle (an angle nearer 0), make it smaller, or give `{host_id}` more corners", pid),
                )
            } else if side_by_side {
                (
                    format!("`{qid}` meets `{host_id}` where `{pid}` does: their holes would share corners"),
                    format!(
                        "{} round it, away from `{pid}`; give `{qid}` fewer corners (such as oval_8) so its hole is smaller; or give `{host_id}` more corners",
                        moves(q)
                    ),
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
                        "{} and `{pid}` about {need:.4} m apart along `{host_id}`, or give `{host_id}` more corners so each hole is smaller",
                        moves(q)
                    ),
                )
            };
            errs.push(Diagnostic::new("bad_value", path_of(q), problem, fix));
        }
    }
    if !errs.is_empty() {
        return Err(errs);
    }

    // Host rings: its own, less those too close to a hole, plus the holes' rows.
    let mut ring_ts: Vec<f64> = geometry::ring_ts(h, body.spine.distances())
        .into_iter()
        .filter(|&t| !ports.iter().filter(|p| p.holed()).any(|p| t > p.lo - margin(p) && t < p.hi + margin(p)))
        .collect();
    for p in ports.iter().filter(|p| p.holed()) {
        ring_ts.extend((0..=p.rows).map(|j| p.lo + (p.hi - p.lo) * j as f64 / p.rows as f64));
    }
    ring_ts.sort_by(f64::total_cmp);
    ring_ts.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    let rings = ring_ts.len();
    for p in &mut ports {
        p.row0 = match p.kind {
            PortKind::Hip { last, .. } => {
                if last {
                    rings - 1
                } else {
                    0
                }
            }
            _ => ring_ts
                .iter()
                .position(|t| (t - p.lo).abs() < 1e-9)
                .expect("each hole's first row is a host ring"),
        };
    }
    // Every ring a hole spans, or a hip's end ring, has the corners the
    // port was planned for: a zone's edge may not cut through a hole.
    let ns = geometry::ring_sides(h, &ring_ts);
    for p in ports.iter().filter(|p| !p.mirrored) {
        if (p.row0..=p.row0 + p.rows).all(|r| ns[r] == p.sides) {
            continue;
        }
        let what = match p.kind {
            PortKind::Socket { socket, .. } => sockets[socket].path.clone(),
            _ => format!("`{}`", parts[p.part].id),
        };
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{}.zones", paths[host]),
            format!(
                "a zone of `{host_id}` starts or ends across where {what} meets it, t = {} to {}",
                round3(p.lo),
                round3(p.hi)
            ),
            format!("move the zone's edge outside t = {} to {}, so the hole lies wholly in or out of it", round3(p.lo), round3(p.hi)),
        ));
    }
    if !errs.is_empty() {
        return Err(errs);
    }
    Ok(Plan { host, ring_ts, ports })
}

/// Lines up the rows of holes whose stretches of the host overlap.
///
/// Holes are grouped where their spans, with a margin, overlap. In a group
/// whose holes do not already share their rows, every hole keeps its number
/// of rows, each the group's mean row height, and its edges move to the
/// nearest lines of that step from the group's lowest edge. A hole and its
/// mirror stay together.
fn snap_rows(ports: &mut [Port]) {
    let holed: Vec<usize> = (0..ports.len()).filter(|&i| ports[i].holed()).collect();
    if holed.len() < 2 {
        return;
    }
    let margin = |p: &Port| NEAR_ROW * (p.hi - p.lo) / p.rows as f64;
    let mut order = holed.clone();
    order.sort_by(|&a, &b| ports[a].lo.total_cmp(&ports[b].lo).then(a.cmp(&b)));
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut reach = f64::NEG_INFINITY;
    for &i in &order {
        let p = &ports[i];
        match groups.last_mut() {
            Some(g) if p.lo - margin(p) < reach => g.push(i),
            _ => groups.push(vec![i]),
        }
        reach = reach.max(p.hi + margin(p));
    }
    for g in groups {
        let first = &ports[g[0]];
        if g.iter().all(|&i| {
            let p = &ports[i];
            (p.lo - first.lo).abs() < 1e-9 && (p.hi - first.hi).abs() < 1e-9 && p.rows == first.rows
        }) {
            continue;
        }
        let step = g.iter().map(|&i| (ports[i].hi - ports[i].lo) / ports[i].rows as f64).sum::<f64>() / g.len() as f64;
        let origin = g.iter().map(|&i| ports[i].lo).fold(f64::INFINITY, f64::min);
        for &i in &g {
            let p = &mut ports[i];
            let centre = 0.5 * (p.lo + p.hi);
            let lo = centre - 0.5 * p.rows as f64 * step;
            let k = ((lo - origin) / step).round();
            p.lo = origin + k * step;
            p.hi = origin + (k + p.rows as f64) * step;
        }
    }
}

/// The rim of a side hole: host vertex indices, running the way the removed
/// faces ran round it (counter-clockwise seen from outside).
fn rim(port: &Port, base: &[u32]) -> Vec<u32> {
    let sides = port.sides;
    let v = |r: usize, j: usize| base[r] + ((port.column + j) % sides) as u32;
    let (r0, rb, a) = (port.row0, port.row0 + port.rows, port.columns);
    let mut out: Vec<u32> = (0..=a).map(|j| v(r0, j)).collect();
    out.extend((r0 + 1..=rb).map(|r| v(r, a)));
    out.extend((0..a).rev().map(|j| v(rb, j)));
    out.extend((r0 + 1..rb).rev().map(|r| v(r, 0)));
    out
}

/// The rim of a hip leg: its half of the end ring, from the front or back
/// corner round its side to the other, then the crotch back to the start,
/// running the way the end cap it replaces ran. `crotch` runs front to back.
fn hip_rim(port: &Port, base: &[u32], crotch: &[u32]) -> Vec<u32> {
    let PortKind::Hip { last, left } = port.kind else { unreachable!("not a hip") };
    let sides = port.sides;
    let base = base[port.row0];
    let v = |i: usize| base + i as u32;
    let (back, front) = (sides / 4, 3 * sides / 4);
    let front_to_back: Vec<u32> = crotch.to_vec();
    let back_to_front: Vec<u32> = crotch.iter().rev().copied().collect();
    let mut out: Vec<u32> = Vec::new();
    match (last, left) {
        // The first end's cap runs down the corners; the last end's up.
        (false, true) => {
            out.extend((0..=back).rev().map(v));
            out.extend((front..sides).rev().map(v));
            out.extend(front_to_back);
        }
        (false, false) => {
            out.extend((back..=front).rev().map(v));
            out.extend(back_to_front);
        }
        (true, true) => {
            out.extend((front..sides).map(v));
            out.extend((0..=back).map(v));
            out.extend(back_to_front);
        }
        (true, false) => {
            out.extend((back..=front).map(v));
            out.extend(front_to_back);
        }
    }
    out
}

/// Turns ring corners to face a rim: corner `i` of a ring of `k` faces rim
/// corner `i`, the same way round. `points` are the rim corners in the
/// ring's plane, its centre at the origin; returns the angle of corner 0
/// and the step per corner.
///
/// Which way round the rim runs is the sign of its area in that plane. A
/// rim seen nearly edge-on (an arm hanging down beside the body leaves a
/// hole whose plane is nearly the arm's own direction) flattens to a sliver
/// through the centre: its corners' angles jump by nearly half a turn, so
/// adding up the steps between them can come out the wrong way round, and
/// the arm is built inside out. The area keeps its sign.
fn line_up(points: &[DVec2]) -> (f64, f64) {
    let k = points.len();
    let angles: Vec<f64> = points.iter().map(|p| p.y.atan2(p.x)).collect();
    let area: f64 = (0..k).map(|i| points[i].perp_dot(points[(i + 1) % k])).sum();
    let dir = if area >= 0.0 { 1.0 } else { -1.0 };
    let step = dir * 2.0 * PI / k as f64;
    let (sin, cos) = (0..k).fold((0.0, 0.0), |(s, c), i| {
        let a = angles[i] - step * i as f64;
        (s + a.sin(), c + a.cos())
    });
    (sin.atan2(cos), step)
}

/// Which way round a hole's rim runs, seen from outside the host: 1 if
/// counter-clockwise about `outward` (the host's outward normal there),
/// else -1. The rim lies on the host's surface, so this is never edge-on.
fn rim_turn(rim: &[DVec3], outward: DVec3) -> f64 {
    let k = rim.len();
    let centre = rim.iter().sum::<DVec3>() / k as f64;
    let area: DVec3 = (0..k).map(|i| (rim[i] - centre).cross(rim[(i + 1) % k] - centre)).sum();
    if area.dot(outward) >= 0.0 { 1.0 } else { -1.0 }
}

/// Corner angle and step for rings whose corners run `turn` (1
/// counter-clockwise, -1 clockwise, in the ring's plane) and line up with
/// `points` as closely as they can.
fn line_up_turning(points: &[DVec2], turn: f64) -> (f64, f64) {
    let k = points.len();
    let step = turn * 2.0 * PI / k as f64;
    let (sin, cos) = points.iter().enumerate().fold((0.0, 0.0), |(s, c), (i, p)| {
        let a = p.y.atan2(p.x) - step * i as f64;
        (s + a.sin(), c + a.cos())
    });
    (sin.atan2(cos), step)
}

/// A joined sweep on its own: its first `k` vertices stand for the rim
/// (`rim`, in order), then come its rings and end. `outward` is the host's
/// outward normal at a side hole: the sweep leaves the host that way, so
/// its rings run round its spine as the rim runs round `outward`. An arm
/// hanging down beside the body leaves a hole nearly edge-on to its own
/// rings, and the rim's turn seen in their plane can come out either way;
/// seen from outside the host it cannot. Without it (a hip), the rim's
/// turn in the rings' plane decides.
fn branch(part: &Part, port: &Port, rim: &[DVec3], outward: Option<DVec3>) -> Builder {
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
    let flat: Vec<DVec2> = rim
        .iter()
        .map(|p| {
            let o = *p - f0.centre;
            DVec2::new(o.dot(f0.across) / sx0, o.dot(f0.depth) / sy0)
        })
        .collect();
    let (offset, step) = match outward {
        Some(n) => line_up_turning(&flat, rim_turn(rim, n)),
        None => line_up(&flat),
    };

    let mut prev: Vec<u32> = (0..k as u32).collect();
    let mut v_prev = uv::SIDE_V0;
    let shaped = !geometry::plain(part);
    for &t in &ts {
        let f = spine.frame(t);
        let [sx, sy] = scale_at(part, t);
        let ring: Vec<u32> = (0..k)
            .map(|i| {
                let a = offset + step * i as f64;
                let c = if shaped { geometry::ring_point(part, spine.up_sign(), t, a) } else { DVec2::new(a.cos(), a.sin()) };
                b.vertex(f.centre + f.across * (c.x * sx) + f.depth * (c.y * sy), t * total)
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

/// A socket on its own: its first `k` vertices stand for the rim (`rim`, in
/// order), then come the opening on the host's surface, the lining rings
/// running in, and the bottom. An eye with lids has its lids between the
/// opening and the lining (see [`lids`]); a mouth with lips, its lips (see
/// [`lips`]).
fn cup(host: &Part, spine: &Spine, socket: &Socket, t: f64, phi: f64, rim: &[DVec3]) -> Builder {
    let total = spine.total();
    let s_at = t * total;
    let k = rim.len();
    let mut b = Builder::default();
    for &p in rim {
        b.vertex(p, s_at);
    }
    let centre = geometry::surface_at(host, spine, t, phi);
    let normal = geometry::surface_normal(host, spine, t, phi);
    let [sx, sy] = scale_at(host, t);
    let speed = if geometry::plain(host) {
        (sx * sx * phi.sin().powi(2) + sy * sy * phi.cos().powi(2)).sqrt()
    } else {
        let h = 1e-4;
        geometry::surface_at(host, spine, t, phi + h).distance(geometry::surface_at(host, spine, t, phi - h)) / (2.0 * h)
    };
    let (a_phi, a_t) = (socket.half[0] / speed, socket.half[1] / total);
    // Axes in the surface at the centre: round the host, then along it.
    let h = 1e-4;
    let round = (geometry::surface_at(host, spine, t, phi + h) - geometry::surface_at(host, spine, t, phi - h)).normalize();
    let along = normal.cross(round);
    let flat: Vec<DVec2> = rim
        .iter()
        .map(|p| {
            let o = *p - centre;
            DVec2::new(o.dot(round) / socket.half[0], o.dot(along) / socket.half[1])
        })
        .collect();
    let (offset, step) = line_up(&flat);
    // Round the host is +phi; along it is +t when `along` points up the spine.
    let t_sign = if along.dot(spine.frame(t).tangent) >= 0.0 { 1.0 } else { -1.0 };
    // A point on the host's surface at corner `i`'s direction, `fx` and
    // `fy` of the opening's half-sizes out from its centre.
    let on_surface = |i: usize, fx: f64, fy: f64| {
        let a = offset + step * i as f64;
        geometry::surface_at(host, spine, t + t_sign * a_t * a.sin() * fy, phi + a_phi * a.cos() * fx)
    };
    let opening: Vec<DVec3> = (0..k).map(|i| on_surface(i, 1.0, 1.0)).collect();
    let lip: Vec<u32> = opening.iter().map(|&p| b.vertex(p, s_at)).collect();
    b.band(&(0..k as u32).collect::<Vec<_>>(), &lip, uv::SIDE_V0, uv::side_v(0.1));
    if let Some(l) = socket.lids {
        lids(&mut b, host, socket, l, &lip, s_at);
        return b;
    }
    let mut prev = lip.clone();
    let mut v_prev = uv::side_v(0.1);
    let mut base = opening.clone();
    if let Some(l) = socket.lips {
        b.creases.extend((0..k).map(|i| (lip[i], lip[(i + 1) % k], LIP_BORDER_CREASE)));
        let up = spine.frame(t).tangent;
        let skin = Some(l.material.unwrap_or(host.material));
        for (r, &(fx, fy, out, crease)) in LIP_RINGS.iter().enumerate() {
            let pts: Vec<DVec3> = (0..k)
                .map(|i| {
                    let a = offset + step * i as f64;
                    let lower = (opening[i] - centre).dot(up) < 0.0;
                    let full = if lower { LOWER_LIP } else { UPPER_LIP };
                    let swell = a.sin().abs().powf(LIP_SWELL) * full;
                    on_surface(i, fx, fy) + normal * (out * l.thickness * swell)
                })
                .collect();
            let ring: Vec<u32> = pts.iter().map(|&p| b.vertex(p, s_at)).collect();
            let v = uv::side_v(0.1 + 0.05 * (r + 1) as f64);
            b.band_in(&prev, &ring, v_prev, v, skin);
            if crease > 0.0 {
                b.creases.extend((0..k).map(|i| (ring[i], ring[(i + 1) % k], crease)));
            }
            prev = ring;
            v_prev = v;
            base = pts;
        }
    } else {
        b.creases.extend((0..k).map(|i| (lip[i], lip[(i + 1) % k], SOCKET_LIP_CREASE)));
    }
    let middle = if socket.lips.is_some() { base.iter().copied().sum::<DVec3>() / k as f64 } else { centre };
    let v0 = v_prev;
    for (depth, size) in SOCKET_RINGS {
        let next: Vec<u32> = base
            .iter()
            .map(|&p| b.vertex(middle + (p - middle) * size - normal * (depth * socket.depth), s_at))
            .collect();
        let v = v0 + (1.0 - v0) * depth;
        b.band(&prev, &next, v_prev, v);
        prev = next;
        v_prev = v;
    }
    crate::ends::close(&mut b, &prev, crate::file::End::Cap, spine, t, [sx, sy]);
    b
}

/// A lip's rings in from the opening, its outline: share of the opening's
/// half-width and half-height, how far out from the face against the lips'
/// thickness (where they are fullest), and the crease on the ring. The crest
/// of each lip, where they meet, and the edge of the mouth inside.
const LIP_RINGS: [(f64, f64, f64, f64); 3] = [(0.9, 0.6, 1.0, 0.0), (0.93, 0.2, 0.55, 0.5), (0.9, 0.05, -0.2, 0.0)];
/// Crease on a lipped mouth's outline.
const LIP_BORDER_CREASE: f64 = 0.7;
/// How the lips swell toward their middle: `|sin a|` to this power, where
/// `a` is the angle round the mouth from a corner.
const LIP_SWELL: f64 = 0.7;
/// The upper and lower lip's fullness against the lips' thickness.
const UPPER_LIP: f64 = 0.85;
const LOWER_LIP: f64 = 1.1;

/// An eyelid's rings in from the socket's opening: the margin's angle from
/// the eye's axis scaled by the first value, on a sphere round the eyeball's
/// centre of the second times its radius; how much of its lid's joint the
/// ring follows; and the crease on the ring. The fold, the crest, the margin
/// round the visible eye and its inner edge are skin; then the lid tucks in
/// behind the eyeball and the lining closes behind it.
const LID_RINGS: [(f64, f64, f64, f64); 7] = [
    (1.55, 1.22, 0.25, 0.0),
    (1.2, 1.17, 0.75, 0.0),
    (1.0, crate::face::LID_GAP, 1.0, 1.2),
    (0.97, 1.09, 1.0, 0.6),
    (1.3, crate::face::LID_CLEAR, 1.0, 0.0),
    (1.75, 0.98, 0.8, 0.0),
    (2.3, 0.9, 0.3, 0.0),
];
/// Lid rings before this one are skin; the rest are the socket's lining.
const LID_SKIN_RINGS: usize = 5;
/// How far the fold ring is drawn back toward the opening on the head.
const LID_FOLD_BLEND: f64 = 0.3;

/// Eyelids from the opening ring `lip` (on the head) to the margin round
/// the visible eye, then tucked in behind the eyeball and closed. Lid
/// vertices take a share of the upper lid's joint (share channel 0) above
/// the eye's middle and of the lower lid's (channel 1) below, fading toward
/// the corners and out toward the opening.
fn lids(b: &mut Builder, host: &Part, socket: &Socket, l: crate::file::Lids, lip: &[u32], s_at: f64) {
    let lay = crate::face::eye_layout(host, socket, l.size, l.open);
    let k = lip.len();
    let opening: Vec<DVec3> = lip.iter().map(|&v| b.positions[v as usize]).collect();
    let middle = opening.iter().copied().sum::<DVec3>() / k as f64;
    let dirs: Vec<DVec3> = opening
        .iter()
        .map(|p| {
            let o = *p - middle;
            (o - lay.forward * o.dot(lay.forward)).normalize_or(lay.side)
        })
        .collect();
    let skin = Some(host.material);
    let mut prev = lip.to_vec();
    let mut v_prev = uv::side_v(0.1);
    for (r, &(scale, radius, follow, crease)) in LID_RINGS.iter().enumerate() {
        let ring: Vec<u32> = (0..k)
            .map(|i| {
                let d = dirs[i];
                let mut p = lay.centre + lay.margin_dir(d, scale) * (radius * lay.radius);
                if r == 0 {
                    p = p.lerp(opening[i], LID_FOLD_BLEND);
                }
                let psi = d.dot(lay.up).atan2(d.dot(lay.side));
                let mut share = geometry::NO_SHARE;
                share[0] = follow * psi.sin().max(0.0).sqrt();
                share[1] = follow * (-psi.sin()).max(0.0).sqrt();
                b.vertex_hand(p, s_at, share)
            })
            .collect();
        let v = uv::side_v(0.1 + 0.9 * (r + 1) as f64 / (LID_RINGS.len() + 1) as f64);
        b.band_in(&prev, &ring, v_prev, v, if r < LID_SKIN_RINGS { skin } else { None });
        if crease > 0.0 {
            b.creases.extend((0..k).map(|i| (ring[i], ring[(i + 1) % k], crease)));
        }
        prev = ring;
        v_prev = v;
    }
    // The lining closes behind the eyeball.
    let disc = |i: usize| {
        let angle = 2.0 * PI * i as f64 / k as f64;
        uv::CAP_END + uv::CAP_RADIUS * glam::DVec2::new(angle.cos(), angle.sin())
    };
    b.face(prev.clone(), (0..k).map(disc));
}

/// Builds the host and everything joined to it or cut into it as one cage.
///
/// Faces wind counter-clockwise seen from outside; a mirrored joined sweep
/// or socket is built as the mirror image of its original, so the two match
/// exactly.
pub fn build(plan: &Plan, parts: &[Part], sockets: &[Socket]) -> Cage {
    let h = &parts[plan.host];
    let body = Body::new(h);
    let total = body.spine.total();
    let ts = &plan.ring_ts;
    let rings = ts.len();
    let ns = geometry::ring_sides(h, ts);
    let base: Vec<u32> = ns
        .iter()
        .scan(0u32, |acc, &k| {
            let b = *acc;
            *acc += k as u32;
            Some(b)
        })
        .collect();
    let hip_at = |last: bool| plan.ports.iter().find(|p| matches!(p.kind, PortKind::Hip { last: l, .. } if l == last));

    let mut b = Builder::default();
    for (r, &t) in ts.iter().enumerate() {
        for i in 0..ns[r] {
            b.vertex(body.corner_of(t, i, ns[r]), t * total);
        }
    }
    // Holes lie where neighbouring rings have the same corners, so a
    // removed face is the quad from corner `i` of ring `r`.
    let mut removed: HashSet<(usize, usize)> = HashSet::new();
    for p in plan.ports.iter().filter(|p| p.holed()) {
        for (r, &n) in ns.iter().enumerate().skip(p.row0).take(p.rows) {
            for j in 0..p.columns {
                removed.insert((r, (p.column + j) % n));
            }
        }
    }
    for r in 0..rings - 1 {
        let (v0, v1) = (uv::side_v(ts[r]), uv::side_v(ts[r + 1]));
        for face in geometry::ring_faces(ns[r], ns[r + 1]) {
            if ns[r] == ns[r + 1] && removed.contains(&(r, face[0].1)) {
                continue;
            }
            let mut verts = Vec::with_capacity(face.len());
            let mut uvs = Vec::with_capacity(face.len());
            for (next, c) in face {
                let (rr, v) = if next { (r + 1, v1) } else { (r, v0) };
                verts.push(base[rr] + (c % ns[rr]) as u32);
                uvs.push(glam::DVec2::new(c as f64 / ns[rr] as f64, v));
            }
            b.face(verts, uvs);
        }
    }
    if hip_at(false).is_none() {
        let n = ns[0] as u32;
        let disc = |i: u32| {
            let angle = 2.0 * PI * i as f64 / n as f64;
            uv::CAP_START + uv::CAP_RADIUS * glam::DVec2::new(angle.cos(), angle.sin())
        };
        b.face((0..n).rev().collect(), (0..n).rev().map(disc));
    }
    if hip_at(true).is_none() {
        let (last, n) = (base[rings - 1], ns[rings - 1] as u32);
        let ring: Vec<u32> = (last..last + n).collect();
        crate::ends::close(&mut b, &ring, h.end, &body.spine, ts[rings - 1], geometry::scale_at(h, ts[rings - 1]));
    }
    for s in h.sections.iter().filter(|s| s.crease > 0.0) {
        if let Some(r) = ts.iter().position(|t| (t - s.t).abs() < 2e-9) {
            let (b0, n) = (base[r], ns[r] as u32);
            b.creases.extend((0..n).map(|i| (b0 + i, b0 + (i + 1) % n, s.crease)));
        }
    }

    // Each hip end's crotch: new vertices from the end ring's front corner
    // to its back one, hanging a little past the end.
    let mut crotch: BTreeMap<bool, Vec<u32>> = BTreeMap::new();
    for last in [false, true] {
        let Some(p) = hip_at(last) else { continue };
        let legs = parts[p.part].sections[0].poly.sides();
        let sides = p.sides;
        let count = legs - sides / 2 - 1;
        let te = if last { body.last } else { body.first };
        let f = body.spine.frame(te);
        let out = if last { f.tangent } else { -f.tangent };
        let [_, sy] = scale_at(h, te);
        let at = base[p.row0] as usize;
        let (back, front) = (b.positions[at + sides / 4], b.positions[at + 3 * sides / 4]);
        let ids = (1..=count)
            .map(|j| {
                let u = j as f64 / (count + 1) as f64;
                let drop = CROTCH_DROP * sy * (PI * u).sin();
                b.vertex(front.lerp(back, u) + out * drop, te * total)
            })
            .collect();
        crotch.insert(last, ids);
    }
    let mut owner = vec![0u32; b.positions.len()];
    let mut face_owner = vec![0u32; b.faces.len()];

    // Each port's rim. Side holes' rims are rounded first: in its own
    // plane, each corner moves part way to the circle of the rim's mean
    // radius, keeping its direction.
    let rims: Vec<Vec<u32>> = plan
        .ports
        .iter()
        .map(|p| match p.kind {
            PortKind::Hip { last, .. } => hip_rim(p, &base, &crotch[&last]),
            _ => rim(p, &base),
        })
        .collect();
    for (port, ids) in plan.ports.iter().zip(&rims) {
        if port.kind != PortKind::Side {
            continue;
        }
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

    // Each joined sweep and socket, built once and mirrored for its copy.
    // The bridge (its first `k` faces) takes the host's material, so the
    // colour changes at the joined sweep's first ring or at a socket's
    // opening, not at the square hole.
    let mut pieces: BTreeMap<usize, (Builder, Vec<DVec3>)> = BTreeMap::new();
    for (pi, port) in plan.ports.iter().enumerate() {
        let rim_ids = &rims[pi];
        if !port.mirrored {
            let rim_pos: Vec<DVec3> = rim_ids.iter().map(|&v| b.positions[v as usize]).collect();
            let piece = match port.kind {
                PortKind::Socket { socket, t, phi } => cup(h, &body.spine, &sockets[socket], t, phi, &rim_pos),
                PortKind::Side => {
                    let centre = rim_pos.iter().sum::<DVec3>() / rim_pos.len() as f64;
                    let (t, _, phi) = body.locate(centre);
                    let outward = geometry::surface_normal(h, &body.spine, t, phi);
                    branch(&parts[port.part], port, &rim_pos, Some(outward))
                }
                PortKind::Hip { .. } => branch(&parts[port.part], port, &rim_pos, None),
            };
            pieces.insert(port.source, (piece, rim_pos));
        }
        let (piece, rim_pos) = &pieces[&port.source];
        let k = rim_pos.len();
        let flip = |v: DVec3| if port.mirrored { DVec3::new(-v.x, v.y, v.z) } else { v };
        // Rim corner i of the built piece stands for this host vertex.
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
            b.vertex_hand(flip(piece.positions[v]), piece.spine_s[v], piece.hand[v]);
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
            let last = b.face_material.len() - 1;
            b.face_material[last] = piece.face_material[fi];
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
    let hand: Vec<geometry::Share> = (0..used.len()).filter(keep).map(|v| b.hand[v]).collect();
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
        hand: if hand.iter().any(|h| h.iter().any(|&x| x > 0.0)) { hand } else { Vec::new() },
        face_material: if b.face_material.iter().any(Option::is_some) { b.face_material } else { Vec::new() },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::file::parse;
    use crate::fixtures::BUG;
    use crate::geometry::signed_volume;
    use crate::mesh::HalfEdgeMesh;

    #[test]
    fn a_side_hole_turns_by_the_outward_side_however_its_sweep_leaves() {
        // A square hole on a +X side, counter-clockwise seen from outside
        // (from +Y towards +Z).
        let rim = [
            DVec3::new(1.0, -0.1, -0.1),
            DVec3::new(1.0, 0.1, -0.1),
            DVec3::new(1.0, 0.1, 0.1),
            DVec3::new(1.0, -0.1, 0.1),
        ];
        assert_eq!(rim_turn(&rim, DVec3::X), 1.0);
        let back: Vec<DVec3> = rim.iter().rev().copied().collect();
        assert_eq!(rim_turn(&back, DVec3::X), -1.0);
        // Seen in a plane edge-on to the hole the rim is a sliver, but the
        // turn asked for is the one used.
        let sliver = [DVec2::new(0.0, -1.0), DVec2::new(0.01, 0.0), DVec2::new(0.0, 1.0), DVec2::new(-0.01, 0.0)];
        assert!(line_up_turning(&sliver, 1.0).1 > 0.0);
        assert!(line_up_turning(&sliver, -1.0).1 < 0.0);
    }

    #[test]
    fn a_rim_seen_edge_on_still_runs_the_right_way_round() {
        // A rim beside the ring's centre, not round it, as an arm hanging
        // down sees the hole it leaves: summing the steps between its
        // corners' angles gives no turn at all, so it cannot tell the way
        // round. Its area can.
        let rim = |dir: f64| -> Vec<DVec2> {
            (0..12)
                .map(|i| {
                    let a = dir * 2.0 * PI * f64::from(i) / 12.0;
                    DVec2::new(3.0 + a.cos(), 0.05 * a.sin())
                })
                .collect()
        };
        let wrap = |a: f64| (a + PI).rem_euclid(2.0 * PI) - PI;
        let angles: Vec<f64> = rim(1.0).iter().map(|p| p.y.atan2(p.x)).collect();
        let turning: f64 = (0..12).map(|i| wrap(angles[(i + 1) % 12] - angles[i])).sum();
        assert!(turning.abs() < 1e-9, "{turning}");
        assert!(line_up(&rim(1.0)).1 > 0.0);
        assert!(line_up(&rim(-1.0)).1 < 0.0);
        // Round the centre, both agree.
        let round: Vec<DVec2> = (0..8).map(|i| DVec2::from_angle(-0.3 * f64::from(i))).collect();
        assert!(line_up(&round).1 < 0.0);
    }

    fn bug_plan(src: &str) -> (crate::file::Character, Plan) {
        let (ch, _) = parse(src).unwrap();
        let paths: Vec<String> = (0..ch.parts.len()).map(|i| format!("parts[{i}]")).collect();
        let plan = plan(&ch.parts, &ch.joints, &ch.mirror_of, &ch.sockets, 0, &paths).unwrap();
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
        let cage = build(&plan, &ch.parts, &ch.sockets);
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
