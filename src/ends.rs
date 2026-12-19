//! How a sweep's last end is closed: a flat cap, a sharp point, a claw of
//! two hooked points, a paw of digits, a mitten, or a hand of fingers (see
//! [`crate::hand`]).
//!
//! Each works on the sweep's last ring, whose corners run counter-clockwise
//! seen from beyond the end, and adds faces that keep that winding.

use std::f64::consts::PI;

use glam::{DQuat, DVec2, DVec3};

use crate::file::{Claw, End, Mitten, Paw};
use crate::geometry::{Builder, Spine, uv};

/// A point's tapering rings: fraction of the way from the last ring to the
/// tip, and size against the last ring. More rings close to the tip keep it
/// sharp after subdivision, which rounds everything a little. Sizes are
/// about `(1 - f) ^ 0.85`, a cone that bulges slightly outward, written out
/// so no build computes them differently.
const POINT_RINGS: [(f64, f64); 3] = [(0.45, 0.6), (0.75, 0.31), (0.92, 0.12)];
/// A claw hook's rings: fraction of its length, and size against its root.
const HOOK_RINGS: [(f64, f64); 4] = [(0.3, 0.8), (0.55, 0.58), (0.75, 0.36), (0.9, 0.15)];
/// How far the crotch between the hooks sits past the last ring, in ring radii.
const CROTCH: f64 = 0.3;
/// A digit's rings: fraction of its length, and size across and up against
/// its knuckle. Digits are flatter than they are wide.
const DIGIT_RINGS: [(f64, f64, f64); 3] = [(0.12, 0.95, 0.8), (0.45, 0.85, 0.62), (0.75, 0.72, 0.52)];
/// The last ring before a pointed or a round digit tip.
const DIGIT_POINT: (f64, f64, f64) = (0.9, 0.4, 0.3);
const DIGIT_ROUND: (f64, f64, f64) = (0.92, 0.6, 0.45);
/// The knuckle row is a rounded box: its thickness falls off toward the
/// sides as `(1 - (x / (KNUCKLE_ROUND * half-width))^4)^(1/4)`.
const KNUCKLE_ROUND: f64 = 1.25;

/// Closes the sweep end whose last ring is `ring`, at spine position
/// `t_last`, where the section's half-widths are `scale`.
pub(crate) fn close(b: &mut Builder, ring: &[u32], end: End, spine: &Spine, t_last: f64, scale: [f64; 2]) {
    match end {
        End::Cap => cap(b, ring),
        End::Cup => cup(b, ring, spine, t_last),
        End::Point => point(b, ring, spine, t_last),
        End::Claw(claw) => hooks(b, ring, &claw, spine, t_last),
        End::Paw(paw) => digits(b, ring, &paw, spine, t_last, scale),
        End::Mitten(m) => mitten(b, ring, &m, spine, t_last, scale),
        End::Hand(h) => crate::hand::build(b, ring, &h, spine, t_last, scale),
    }
}

fn cap(b: &mut Builder, ring: &[u32]) {
    let k = ring.len();
    let disc = |i: usize| {
        let angle = 2.0 * PI * i as f64 / k as f64;
        uv::CAP_END + uv::CAP_RADIUS * DVec2::new(angle.cos(), angle.sin())
    };
    b.face(ring.to_vec(), (0..k).map(disc));
}

/// A cup's rings past the end ring: size against the end ring, how far
/// out along the spine against its mean radius, and the crease on the
/// ring. The rim's crest, its inside edge, and the bottom of the bowl.
const CUP_RINGS: [(f64, f64, f64); 3] = [(0.97, 0.28, 0.8), (0.74, 0.16, 0.0), (0.5, -0.4, 0.0)];

/// Rolls the end ring over into a rim and sinks a bowl inside it.
fn cup(b: &mut Builder, ring: &[u32], spine: &Spine, t_last: f64) {
    let total = spine.total();
    let f = spine.frame(t_last);
    let offsets = local_offsets(b, ring, spine, t_last);
    let radius = offsets.iter().map(|o| o.x.hypot(o.y)).sum::<f64>() / offsets.len() as f64;
    let mut prev = ring.to_vec();
    let mut v_prev = uv::side_v(t_last);
    for (k, &(size, out, crease)) in CUP_RINGS.iter().enumerate() {
        let next: Vec<u32> = offsets
            .iter()
            .map(|o| {
                let p = f.centre + (f.across * o.x + f.depth * o.y) * size + f.tangent * (o.z + out * radius);
                b.vertex(p, t_last * total)
            })
            .collect();
        let v = v_prev + (1.0 - v_prev) * (k + 1) as f64 / (CUP_RINGS.len() + 1) as f64;
        b.band(&prev, &next, v_prev, v);
        if crease > 0.0 {
            let n = next.len();
            b.creases.extend((0..n).map(|i| (next[i], next[(i + 1) % n], crease)));
        }
        prev = next;
        v_prev = v;
    }
    cap(b, &prev);
}

/// The ring's corners in the frame at `t_last`: across, depth, along.
fn local_offsets(b: &Builder, ring: &[u32], spine: &Spine, t_last: f64) -> Vec<DVec3> {
    let f = spine.frame(t_last);
    ring.iter()
        .map(|&v| {
            let o = b.positions[v as usize] - f.centre;
            DVec3::new(o.dot(f.across), o.dot(f.depth), o.dot(f.tangent))
        })
        .collect()
}

/// Narrows to a point at the end of the spine (t = 1), following its curve.
fn point(b: &mut Builder, ring: &[u32], spine: &Spine, t_last: f64) {
    let total = spine.total();
    let offsets = local_offsets(b, ring, spine, t_last);
    let mut prev = ring.to_vec();
    let mut v_prev = uv::side_v(t_last);
    for (f, size) in POINT_RINGS {
        let t = t_last + (1.0 - t_last) * f;
        let fr = spine.frame(t);
        let next: Vec<u32> = offsets
            .iter()
            .map(|o| {
                let p = fr.centre + (fr.across * o.x + fr.depth * o.y + fr.tangent * o.z) * size;
                b.vertex(p, t * total)
            })
            .collect();
        let v = uv::side_v(t);
        b.band(&prev, &next, v_prev, v);
        prev = next;
        v_prev = v;
    }
    let tip = b.vertex(spine.frame(1.0).centre, total);
    fan(b, &prev, tip, v_prev);
}

/// Triangles from a ring to one tip vertex.
fn fan(b: &mut Builder, ring: &[u32], tip: u32, v: f64) {
    let k = ring.len();
    for i in 0..k {
        let (u0, u1) = (i as f64 / k as f64, (i + 1) as f64 / k as f64);
        b.face(
            vec![ring[i], ring[(i + 1) % k], tip],
            [DVec2::new(u0, v), DVec2::new(u1, v), DVec2::new(0.5 * (u0 + u1), 1.0)],
        );
    }
}

/// Splits the end into two hooks side by side, each curling toward
/// `claw.toward` and narrowing to a point.
///
/// The split runs through the ring corner that points most toward the bend
/// and the one opposite, plus one new crotch vertex in the middle, so each
/// hook starts from half the ring and the crotch: all quads, every vertex
/// shared by exactly the faces round it.
fn hooks(b: &mut Builder, ring: &[u32], claw: &Claw, spine: &Spine, t_last: f64) {
    let k = ring.len();
    let half = k / 2;
    let total = spine.total();
    let f = spine.frame(t_last);
    let (c, along) = (f.centre, f.tangent);
    let toward = claw.toward.normalize();
    let mut down = toward - along * toward.dot(along);
    if down.length() < 1e-6 {
        down = -f.depth;
    }
    let down = down.normalize();
    let side = along.cross(down).normalize();
    let pos = |b: &Builder, i: usize| b.positions[ring[i % k] as usize];
    let radius = (0..k).map(|i| pos(b, i).distance(c)).sum::<f64>() / k as f64;
    // The corner most toward the bend; ties go to the first.
    let mut q = 0;
    for i in 1..k {
        if (pos(b, i) - c).dot(down) > (pos(b, q) - c).dot(down) + 1e-12 {
            q = i;
        }
    }
    let s_end = t_last * total;
    let crotch = b.vertex(c + along * (CROTCH * radius), s_end + CROTCH * radius);
    let mut loop_a: Vec<u32> = (q..=q + half).map(|i| ring[i % k]).collect();
    loop_a.push(crotch);
    let mut loop_b: Vec<u32> = (q + half..=q + k).map(|i| ring[i % k]).collect();
    loop_b.push(crotch);

    let v0 = uv::side_v(t_last);
    let curl = claw.curl_deg.to_radians();
    for root in [loop_a, loop_b] {
        let points: Vec<DVec3> = root.iter().map(|&v| b.positions[v as usize]).collect();
        let centre = points.iter().copied().sum::<DVec3>() / points.len() as f64;
        // Each hook leans away from the other by half the spread.
        let lean = if (centre - c).dot(side) >= 0.0 { 1.0 } else { -1.0 };
        let spread = DQuat::from_axis_angle(down, -lean * 0.5 * claw.spread_deg.to_radians());
        let dir0 = spread * along;
        let axis = dir0.cross(down).normalize_or(side);
        // Centre line: an arc of `curl` over the hook's length.
        let centre_at = |u: f64| {
            let a = curl * u;
            let reach = if curl.abs() < 1e-9 {
                dir0 * u
            } else {
                (dir0 * a.sin() + axis.cross(dir0) * (1.0 - a.cos())) / curl
            };
            centre + reach * claw.length
        };
        let mut prev = root.clone();
        let mut v_prev = v0;
        for (u, size) in HOOK_RINGS {
            let turn = DQuat::from_axis_angle(axis, curl * u) * spread;
            let at = centre_at(u);
            let next: Vec<u32> = points
                .iter()
                .map(|&p| b.vertex(at + turn * (p - centre) * size, s_end + u * claw.length))
                .collect();
            let v = v0 + (1.0 - v0) * u;
            b.band(&prev, &next, v_prev, v);
            prev = next;
            v_prev = v;
        }
        let tip = b.vertex(centre_at(1.0), s_end + claw.length);
        fan(b, &prev, tip, v_prev);
    }
}

/// Turns the last ring into a row of knuckles and grows a digit from each.
///
/// The ring has two corners per digit and two more. Its corners move to a
/// rounded box across the paw, square to the sole: `digits + 1` along the
/// top and as many along the bottom, so the front is a row of quads, one
/// per digit. Each digit is a four-sided tube grown from its quad, fanned
/// across the paw by `spread`, curling toward the sole by `curl`, and ending
/// in a point or a round tip. Neighbouring digits share the edge between
/// their quads, so the paw is one closed surface of quads and tip triangles.
fn digits(b: &mut Builder, ring: &[u32], paw: &Paw, spine: &Spine, t_last: f64, scale: [f64; 2]) {
    let n = ring.len();
    let d = paw.digits;
    debug_assert_eq!(n, 2 * d + 2);
    let f = spine.frame(t_last);
    let (c, along) = (f.centre, f.tangent);
    let toward = paw.toward.normalize();
    let mut sole = toward - along * toward.dot(along);
    if sole.length() < 1e-6 {
        sole = -f.depth;
    }
    let up = -sole.normalize();
    // Across and up turn the same way as the ring's across and depth.
    let hand = if f.across.cross(f.depth).dot(along) >= 0.0 { 1.0 } else { -1.0 };
    let across = up.cross(along) * hand;
    // Knuckle-row slot m takes the ring corner nearest it in angle, so the
    // last stretch of the sweep twists by at most half a corner.
    let phi = across.dot(f.depth).atan2(across.dot(f.across));
    let shift = (phi * n as f64 / (2.0 * PI) + 0.5).round() as i64;
    let corner = |m: usize| ring[(m as i64 + shift).rem_euclid(n as i64) as usize];
    let [w, h] = scale;
    for m in 0..n {
        let (x, side) = if m <= d {
            (w * (1.0 - 2.0 * m as f64 / d as f64), 1.0)
        } else {
            (-w * (1.0 - 2.0 * (m - d - 1) as f64 / d as f64), -1.0)
        };
        let q = x / (KNUCKLE_ROUND * w);
        let rise = (1.0 - q * q * q * q).sqrt().sqrt();
        b.positions[corner(m) as usize] = c + across * x + up * (side * h * rise);
    }

    let s_end = t_last * spine.total();
    let v0 = uv::side_v(t_last);
    let curl = paw.curl_deg.to_radians();
    for j in 0..d {
        // Counter-clockwise seen from beyond, like the ring it came from.
        let root = vec![corner(j), corner(j + 1), corner(2 * d - j), corner(2 * d + 1 - j)];
        let points: Vec<DVec3> = root.iter().map(|&v| b.positions[v as usize]).collect();
        let centre = points.iter().copied().sum::<DVec3>() / 4.0;
        let offsets: Vec<(f64, f64)> = points.iter().map(|&p| ((p - centre).dot(across), (p - centre).dot(up))).collect();
        let length = paw.lengths[j];
        // Digit 0 is on the +across side and leans that way.
        let lean = if d > 1 {
            paw.spread_deg.to_radians() * ((d - 1) as f64 * 0.5 - j as f64) / (d - 1) as f64
        } else {
            0.0
        };
        let splay = DQuat::from_axis_angle(up, hand * lean);
        let dir0 = splay * along;
        let axis = up.cross(dir0).normalize_or(across);
        let centre_at = |u: f64| {
            let a = curl * u;
            let reach = if curl.abs() < 1e-9 {
                dir0 * u
            } else {
                (dir0 * a.sin() + axis.cross(dir0) * (1.0 - a.cos())) / curl
            };
            centre + reach * length
        };
        let tip_ring = if paw.round { DIGIT_ROUND } else { DIGIT_POINT };
        let mut prev = root;
        let mut v_prev = v0;
        for (u, size_across, size_up) in DIGIT_RINGS.into_iter().chain([tip_ring]) {
            let turn = DQuat::from_axis_angle(axis, curl * u) * splay;
            let at = centre_at(u);
            let next: Vec<u32> = offsets
                .iter()
                .map(|&(x, y)| b.vertex(at + turn * (across * (x * size_across) + up * (y * size_up)), s_end + u * length))
                .collect();
            let v = v0 + (1.0 - v0) * u;
            b.band(&prev, &next, v_prev, v);
            prev = next;
            v_prev = v;
        }
        if paw.round {
            cap(b, &prev);
        } else {
            let tip = b.vertex(centre_at(1.0), s_end + length);
            fan(b, &prev, tip, v_prev);
        }
    }
}

/// A mitten's rings past the end joint: fraction of the palm's length, and
/// size across the palm and through it against `scale`. The thumb's root
/// sits between the first two; the last is the knuckles, at the palm's end.
const PALM_RINGS: [(f64, f64, f64); 3] = [(0.3, 0.9, 0.95), (0.65, 1.0, 1.0), (1.0, 1.0, 0.95)];
/// Finger rings: fraction of the finger block's length, sizes as above.
/// The last comes before the round tip.
const FINGER_RINGS: [(f64, f64, f64); 3] = [(0.35, 0.97, 0.88), (0.7, 0.88, 0.78), (0.92, 0.62, 0.52)];
/// How square a mitten's cross-section is: 2 is an ellipse, more is boxier.
const MITTEN_SQUARE: f64 = 2.6;
/// The thumb's rings: fraction of its length and size against its root.
/// The last comes before the round tip.
const THUMB_RINGS: [(f64, f64); 4] = [(0.12, 0.95), (0.45, 0.92), (0.8, 0.8), (0.94, 0.55)];
/// Share of the palm's ring the thumb's root takes, however many corners
/// the ring has.
const THUMB_ARC: f64 = 1.0 / 6.0;
/// The thumb's radius against the mean radius of the hole it grows from.
const THUMB_FILL: f64 = 0.85;
/// How much of the finger joint the knuckle ring follows; the rest
/// follows the hand.
const KNUCKLE_SHARE: f64 = 0.5;
/// The finger joint's share rises from 0 to the knuckle's over this share
/// of the palm before the knuckles, and on to 1 over this share of the
/// fingers past them: by distance, so added rings make it no steeper.
const FINGER_RAMP: f64 = 0.35;

/// The finger joint's share at fraction `u` of the palm (`palm` true) or
/// of the fingers past the knuckles.
fn finger_share(palm: bool, u: f64) -> f64 {
    let ease = |x: f64| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    if palm {
        KNUCKLE_SHARE * ease((u - (1.0 - FINGER_RAMP)) / FINGER_RAMP)
    } else {
        KNUCKLE_SHARE + (1.0 - KNUCKLE_SHARE) * ease(u / FINGER_RAMP)
    }
}

/// A mitten vertex's shares: channel 0 is the finger joint, 1 the thumb's.
fn mitten_share(fingers: f64, thumb: f64) -> crate::geometry::Share {
    let mut s = crate::geometry::NO_SHARE;
    s[0] = fingers;
    s[1] = thumb;
    s
}

/// The thumb joint's share at fraction `u` of the thumb: 0 at its root,
/// easing up to 1 at its second fixed ring, so the thumb bends along its
/// base instead of folding where it leaves the palm.
fn thumb_share(u: f64) -> f64 {
    let x = (u / THUMB_RINGS[1].0).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// How far a palm ring at `u`, its fraction of the palm's length, has
/// turned from the wrist's shape into the palm's: 0 at the wrist, 1 at the
/// knuckles, easing in and out, so the hand grows out of the arm instead of
/// pinching where they meet.
fn palm_blend(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Stations between `from` and `to` (each a position along a stretch and
/// sizes), `pieces` of them, ending at `to`, sizes interpolated.
fn stations<const K: usize>(from: [f64; K], to: [f64; K], pieces: usize) -> impl Iterator<Item = [f64; K]> {
    (1..=pieces).map(move |j| {
        let a = j as f64 / pieces as f64;
        std::array::from_fn(|c| from[c] + (to[c] - from[c]) * a)
    })
}

/// Pieces a stretch `length` metres long is cut into when rings sit about
/// `step` apart; 1 when `step` is 0.
fn pieces(length: f64, step: f64) -> usize {
    if step > 0.0 { (length / step).ceil().max(1.0) as usize } else { 1 }
}

/// Where a mitten's parts sit, from the frame at the sweep's end.
#[derive(Debug, Clone)]
pub(crate) struct MittenLayout {
    /// The end joint's position and the hand's direction.
    pub wrist: DVec3,
    pub along: DVec3,
    /// Toward the thumb's side, and the way the palm faces.
    pub across: DVec3,
    pub palm: DVec3,
    /// Centre of the knuckle ring, where the finger joint sits.
    pub knuckle: DVec3,
    /// Centre of the thumb's root on the palm's side, where the thumb joint
    /// sits; the thumb's direction; its radius at the root.
    pub thumb_root: DVec3,
    pub thumb_dir: DVec3,
    pub thumb_radius: f64,
    /// The ring slots' second axis, `along × across`, so slots turn the way
    /// the sweep's own ring corners do.
    w: DVec3,
    scale: [f64; 2],
    /// The wrist ring's half-widths along `across` and `w`.
    wrist_size: (f64, f64),
    palm_length: f64,
    sides: usize,
    /// Half the slots the thumb's root spans round the palm.
    thumb_half: usize,
    /// Palm rings, wrist left out: fraction of the palm's length and sizes
    /// against `scale`. The thumb's root spans those from `thumb_lo` to
    /// `thumb_hi`; the last is the knuckles.
    palm_stations: Vec<[f64; 3]>,
    thumb_lo: usize,
    thumb_hi: usize,
    /// Distance between rings on a dense hand, in metres; 0 on one that
    /// takes only its fixed rings.
    step: f64,
}

impl MittenLayout {
    /// The point of slot `m` round a mitten ring centred at `centre`, whose
    /// axes are `across` and `w`, with half-widths `half` and squareness
    /// `square` (2 an ellipse, more boxier). Slot 0 is on the thumb's side.
    fn slot(&self, centre: DVec3, across: DVec3, w: DVec3, m: usize, half: (f64, f64), square: f64) -> DVec3 {
        let a = 2.0 * PI * m as f64 / self.sides as f64;
        let e = 2.0 / square;
        let (c, s) = (a.cos(), a.sin());
        let x = c.signum() * c.abs().powf(e);
        let y = s.signum() * s.abs().powf(e);
        centre + across * (x * half.0) + w * (y * half.1)
    }

    /// The palm ring at fraction `u` of the palm's length, sized `sa`, `sw`
    /// against the palm's scale once it has grown out of the wrist.
    fn palm_ring(&self, [u, sa, sw]: [f64; 3]) -> Vec<DVec3> {
        let b = palm_blend(u);
        let half = (
            self.wrist_size.0 + (self.scale[0] * sa - self.wrist_size.0) * b,
            self.wrist_size.1 + (self.scale[1] * sw - self.wrist_size.1) * b,
        );
        let square = 2.0 + (MITTEN_SQUARE - 2.0) * b;
        let centre = self.wrist + self.along * (u * self.palm_length);
        (0..self.sides).map(|m| self.slot(centre, self.across, self.w, m, half, square)).collect()
    }

    /// The hole on the thumb's side, as (palm ring, slot) pairs in the
    /// winding of the faces it replaces: along its first ring, up its far
    /// side, back along its last ring and down its near side.
    fn thumb_rim(&self) -> Vec<(usize, usize)> {
        let (n, h) = (self.sides, self.thumb_half);
        let slot = |j: i64| j.rem_euclid(n as i64) as usize;
        let (lo, hi) = (self.thumb_lo, self.thumb_hi);
        let mut out: Vec<(usize, usize)> = (-(h as i64)..=h as i64).map(|j| (lo, slot(j))).collect();
        out.extend((lo + 1..hi).map(|r| (r, slot(h as i64))));
        out.extend((-(h as i64)..=h as i64).rev().map(|j| (hi, slot(j))));
        out.extend((lo + 1..hi).rev().map(|r| (r, slot(-(h as i64)))));
        out
    }
}

/// The layout of mitten `m` on the end, at `t_last`, of a sweep whose rings
/// have `sides` corners and whose last section has half-widths `wrist`.
/// The thumb is on the side that makes it a left hand for a hand at x >= 0
/// and a right one below; a mirrored sweep's copy mirrors it.
pub(crate) fn mitten_layout(spine: &Spine, t_last: f64, sides: usize, m: &Mitten, wrist: [f64; 2]) -> MittenLayout {
    let f = spine.frame(t_last);
    let along = f.tangent;
    let toward = m.toward.normalize();
    let mut palm = toward - along * toward.dot(along);
    if palm.length() < 1e-6 {
        palm = -f.depth;
    }
    let palm = palm.normalize();
    let side = if f.centre.x >= 0.0 { 1.0 } else { -1.0 };
    let across = palm.cross(along).normalize() * side;
    let w = along.cross(across);
    // The wrist ring's reach along each of the hand's axes.
    let reach = |d: DVec3| ((wrist[0] * d.dot(f.across)).powi(2) + (wrist[1] * d.dot(f.depth)).powi(2)).sqrt();
    let palm_length = m.palm * m.length;
    // On a dense hand, rings about as far apart as the corners round the palm.
    let step = if m.dense {
        let [a, b] = m.scale;
        PI * (3.0 * (a + b) - ((3.0 * a + b) * (a + 3.0 * b)).sqrt()) / sides as f64
    } else {
        0.0
    };
    let mut palm_stations = Vec::new();
    let mut prev = [0.0, PALM_RINGS[0].1, PALM_RINGS[0].2];
    let (mut thumb_lo, mut thumb_hi) = (0, 0);
    for (r, &(u, sa, sw)) in PALM_RINGS.iter().enumerate() {
        let next = [u, sa, sw];
        let count = pieces((u - prev[0]) * palm_length, step);
        if r == 1 {
            thumb_lo = palm_stations.len() - 1;
        }
        palm_stations.extend(stations(prev, next, count));
        if r == 1 {
            thumb_hi = palm_stations.len() - 1;
        }
        prev = next;
    }
    let mut lay = MittenLayout {
        wrist: f.centre,
        along,
        across,
        palm,
        knuckle: f.centre + along * palm_length,
        thumb_root: DVec3::ZERO,
        thumb_dir: DVec3::ZERO,
        thumb_radius: 0.0,
        w,
        scale: m.scale,
        wrist_size: (reach(across), reach(w)),
        palm_length,
        sides,
        thumb_half: ((sides as f64 * THUMB_ARC / 2.0).round() as usize).max(1),
        palm_stations,
        thumb_lo,
        thumb_hi,
        step,
    };
    let rings: Vec<Vec<DVec3>> = lay.palm_stations.iter().map(|&s| lay.palm_ring(s)).collect();
    let rim: Vec<DVec3> = lay.thumb_rim().into_iter().map(|(r, j)| rings[r][j]).collect();
    let centre = rim.iter().copied().sum::<DVec3>() / rim.len() as f64;
    let mean = rim.iter().map(|p| p.distance(centre)).sum::<f64>() / rim.len() as f64;
    let spread = m.thumb_spread_deg.to_radians();
    lay.thumb_root = centre;
    lay.thumb_dir = (along * spread.cos() + across * spread.sin()).normalize();
    lay.thumb_radius = THUMB_FILL * mean;
    lay
}

/// The axes the finger and thumb joints turn about to close the hand: the
/// axes their curl is built about, so a positive turn curls them further.
pub(crate) fn grip_axes(lay: &MittenLayout) -> [DVec3; 2] {
    let fingers = lay.along.cross(lay.palm).normalize();
    [fingers, thumb_frame(lay).2]
}

/// The thumb's direction, the way it bends (toward the palm), and the axis
/// it bends about.
fn thumb_frame(lay: &MittenLayout) -> (DVec3, DVec3, DVec3) {
    let d0 = lay.thumb_dir;
    let mut e1 = lay.palm - d0 * lay.palm.dot(d0);
    if e1.length() < 1e-6 {
        e1 = lay.along - d0 * lay.along.dot(d0);
    }
    let e1 = e1.normalize();
    (d0, e1, d0.cross(e1).normalize())
}

/// A mitten: the end ring stays as the wrist; past it the ring grows out of
/// the wrist's shape into a palm, then the knuckles, then a block for all
/// the fingers that bends toward the palm by `curl` and ends round. The
/// thumb grows from a hole on the palm's side, a fixed share of the way
/// round it, toward the hand's direction turned out by `thumb_spread`, and
/// bends toward the palm by `thumb_curl`. On a dense hand (an `oval` arm)
/// rings are added between the fixed ones, as far apart as the corners.
/// Finger vertices carry a share of the finger joint, thumb vertices of the
/// thumb joint.
fn mitten(b: &mut Builder, ring: &[u32], m: &Mitten, spine: &Spine, t_last: f64, wrist: [f64; 2]) {
    let n = ring.len();
    let lay = mitten_layout(spine, t_last, n, m, wrist);
    let f = spine.frame(t_last);
    let s_end = t_last * spine.total();
    let v0 = uv::side_v(t_last);
    let v_at = |u: f64| v0 + (1.0 - v0) * u;

    // The end ring's corner nearest the thumb's side becomes slot 0.
    let phi = lay.across.dot(f.depth).atan2(lay.across.dot(f.across));
    let shift = (phi * n as f64 / (2.0 * PI)).round() as i64;
    let wrist_ring: Vec<u32> = (0..n).map(|m| ring[(m as i64 + shift).rem_euclid(n as i64) as usize]).collect();

    // Palm rings, the last of them the knuckles. Rings that cross the
    // thumb's hole have no corners inside it.
    let last = lay.palm_stations.len() - 1;
    let u_total = |s: [f64; 3]| s[0] * lay.palm_length / m.length;
    let h = lay.thumb_half;
    let in_hole = |r: usize, j: usize| {
        let off = if j > n / 2 { n - j } else { j };
        r > lay.thumb_lo && r < lay.thumb_hi && off < h
    };
    let palm: Vec<Vec<u32>> = lay
        .palm_stations
        .iter()
        .enumerate()
        .map(|(r, &s)| {
            let share = mitten_share(finger_share(true, s[0]), 0.0);
            let pts = lay.palm_ring(s);
            pts.into_iter()
                .enumerate()
                .map(|(j, p)| if in_hole(r, j) { u32::MAX } else { b.vertex_hand(p, s_end + s[0] * lay.palm_length, share) })
                .collect()
        })
        .collect();
    b.band(&wrist_ring, &palm[0], v0, v_at(u_total(lay.palm_stations[0])));
    for r in 0..last {
        let (a, c) = (&palm[r], &palm[r + 1]);
        let (va, vc) = (v_at(u_total(lay.palm_stations[r])), v_at(u_total(lay.palm_stations[r + 1])));
        if r >= lay.thumb_lo && r < lay.thumb_hi {
            // All but the thumb's hole.
            for i in h..n - h {
                let j = i + 1;
                let (u0, u1) = (i as f64 / n as f64, j as f64 / n as f64);
                b.face(
                    vec![a[i], a[j % n], c[j % n], c[i]],
                    [DVec2::new(u0, va), DVec2::new(u1, va), DVec2::new(u1, vc), DVec2::new(u0, vc)],
                );
            }
        } else {
            b.band(a, c, va, vc);
        }
    }

    // The finger block, bending toward the palm about the knuckles.
    let finger_length = m.length - lay.palm_length;
    let curl = m.curl_deg.to_radians();
    let axis = lay.along.cross(lay.palm).normalize();
    let bend = |u: f64| -> (DVec3, DQuat) {
        let a = curl * u;
        let reach = if curl.abs() < 1e-9 {
            lay.along * u
        } else {
            (lay.along * a.sin() + lay.palm * (1.0 - a.cos())) / curl
        };
        (lay.knuckle + reach * finger_length, DQuat::from_axis_angle(axis, a))
    };
    let mut prev = palm[last].clone();
    let mut v_prev = v_at(u_total(lay.palm_stations[last]));
    let knuckle = lay.palm_stations[last];
    let mut from = [0.0, knuckle[1], knuckle[2]];
    for (u, sa, sw) in FINGER_RINGS {
        let to = [u, sa, sw];
        for [u, sa, sw] in stations(from, to, pieces((u - from[0]) * finger_length, lay.step)) {
            let (centre, turn) = bend(u);
            let (across, w) = (turn * lay.across, turn * lay.w);
            let s = s_end + (lay.palm_length + u * finger_length);
            let half = (lay.scale[0] * sa, lay.scale[1] * sw);
            let share = mitten_share(finger_share(false, u), 0.0);
            let next: Vec<u32> = (0..n)
                .map(|k| b.vertex_hand(lay.slot(centre, across, w, k, half, MITTEN_SQUARE), s, share))
                .collect();
            let v = v_at((lay.palm_length + u * finger_length) / m.length);
            b.band(&prev, &next, v_prev, v);
            prev = next;
            v_prev = v;
        }
        from = to;
    }
    cap(b, &prev);

    // The thumb, from the hole's corners.
    let rim: Vec<u32> = lay.thumb_rim().into_iter().map(|(r, j)| palm[r][j]).collect();
    let k = rim.len();
    let (d0, e1, e2) = thumb_frame(&lay);
    let psi: Vec<f64> = rim
        .iter()
        .map(|&v| {
            let o = b.positions[v as usize] - lay.thumb_root;
            o.dot(e2).atan2(o.dot(e1))
        })
        .collect();
    let wrap = |a: f64| (a + PI).rem_euclid(2.0 * PI) - PI;
    let turning: f64 = (0..k).map(|i| wrap(psi[(i + 1) % k] - psi[i])).sum();
    let dir = if turning >= 0.0 { 1.0 } else { -1.0 };
    let step = |i: usize| dir * 2.0 * PI * i as f64 / k as f64;
    let (sin, cos) = (0..k).fold((0.0, 0.0), |(s, c), i| {
        let a = psi[i] - step(i);
        (s + a.sin(), c + a.cos())
    });
    let offset = sin.atan2(cos);
    let thumb_curl = m.thumb_curl_deg.to_radians();
    let thumb_axis = e2;
    let thumb_at = |u: f64| -> (DVec3, DQuat) {
        let a = thumb_curl * u;
        let reach = if thumb_curl.abs() < 1e-9 {
            d0 * u
        } else {
            (d0 * a.sin() + e1 * (1.0 - a.cos())) / thumb_curl
        };
        (lay.thumb_root + reach * m.thumb_length, DQuat::from_axis_angle(thumb_axis, a))
    };
    let lo_u = lay.palm_stations[lay.thumb_lo][0];
    let hi_u = lay.palm_stations[lay.thumb_hi][0];
    let s_thumb = s_end + 0.5 * (lo_u + hi_u) * lay.palm_length;
    let thumb_step = if lay.step > 0.0 { 2.0 * PI * lay.thumb_radius / k as f64 } else { 0.0 };
    let mut prev: Vec<u32> = rim;
    let mut v_prev = v0;
    let mut from = [0.0, 1.0];
    for (u, size) in THUMB_RINGS {
        let to = [u, size];
        for [u, size] in stations(from, to, pieces((u - from[0]) * m.thumb_length, thumb_step)) {
            let (centre, turn) = thumb_at(u);
            let (a1, a2) = (turn * e1, turn * e2);
            let share = mitten_share(0.0, thumb_share(u));
            let next: Vec<u32> = (0..k)
                .map(|i| {
                    let a = offset + step(i);
                    let p = centre + (a1 * a.cos() + a2 * a.sin()) * (lay.thumb_radius * size);
                    b.vertex_hand(p, s_thumb, share)
                })
                .collect();
            let v = v0 + (1.0 - v0) * u;
            b.band(&prev, &next, v_prev, v);
            prev = next;
            v_prev = v;
        }
        from = to;
    }
    cap(b, &prev);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::signed_volume;
    use crate::mesh::HalfEdgeMesh;

    /// A closed tube along +Z: a start cap, `rings` rings of `k` corners.
    fn tube(k: usize, end: End) -> (Builder, Spine) {
        let spine = Spine::new(&[DVec3::ZERO, DVec3::new(0.0, 0.0, 1.0)]);
        let mut b = Builder::default();
        let mut rings = Vec::new();
        for t in [0.0, 0.5] {
            let f = spine.frame(t);
            let ring: Vec<u32> = (0..k)
                .map(|i| {
                    let a = 2.0 * PI * i as f64 / k as f64;
                    b.vertex(f.centre + (f.across * a.cos() + f.depth * a.sin()) * 0.2, t)
                })
                .collect();
            rings.push(ring);
        }
        let start: Vec<u32> = rings[0].iter().rev().copied().collect();
        b.face(start, (0..k).map(|_| DVec2::ZERO));
        b.band(&rings[0].clone(), &rings[1].clone(), 0.25, 0.5);
        close(&mut b, &rings[1].clone(), end, &spine, 0.5, [0.1, 0.1]);
        (b, spine)
    }

    fn closed_and_outward(b: &Builder) {
        let mesh = HalfEdgeMesh::from_polygons(b.positions.clone(), &b.faces).expect("closed manifold");
        assert!(signed_volume(&b.positions, &b.faces) > 0.0);
        assert_eq!(b.corner_uvs.len(), b.faces.iter().map(Vec::len).sum::<usize>());
        // Subdivides and has a limit, so it is usable all the way through.
        assert!(mesh.subdivide().limit().is_ok());
    }

    #[test]
    fn point_narrows_to_the_end_of_the_spine() {
        let (b, _) = tube(8, End::Point);
        closed_and_outward(&b);
        let tip = *b.positions.last().unwrap();
        assert!(tip.distance(DVec3::new(0.0, 0.0, 1.0)) < 1e-12);
        // The tapering rings shrink toward the tip.
        let radius = |v: usize| DVec2::new(b.positions[v].x, b.positions[v].y).length();
        assert!(radius(16) > radius(24) && radius(24) > radius(32) && radius(32) > 0.0);
    }

    #[test]
    fn claw_makes_two_hooks_that_bend_toward_the_given_side() {
        let claw = Claw {
            length: 0.3,
            spread_deg: 40.0,
            curl_deg: 90.0,
            toward: DVec3::NEG_Y,
        };
        for k in [6, 8] {
            let (b, _) = tube(k, End::Claw(claw));
            closed_and_outward(&b);
            let tips: Vec<DVec3> = b
                .positions
                .iter()
                .zip(&b.spine_s)
                .filter(|(_, s)| (**s - (0.5 + 0.3)).abs() < 1e-12)
                .map(|(p, _)| *p)
                .collect();
            assert_eq!(tips.len(), 2, "one tip per hook");
            // Side by side, one each way, both bent down past the end.
            assert!(tips[0].x * tips[1].x < 0.0);
            for t in &tips {
                assert!(t.y < -0.1 && t.z > 0.5, "{t}");
            }
            // With a corner pointing straight down, the halves are mirror images.
            if k % 4 == 0 {
                assert!((tips[0].x + tips[1].x).abs() < 1e-9 && (tips[0].y - tips[1].y).abs() < 1e-9);
            }
        }
    }

    /// A tube of `k` corners and radius 0.1 along +Z, ended by mitten `m`.
    fn mittened(k: usize, m: Mitten) -> (Builder, Spine) {
        let spine = Spine::new(&[DVec3::ZERO, DVec3::new(0.0, 0.0, 1.0)]);
        let mut b = Builder::default();
        let mut rings = Vec::new();
        for t in [0.0, 0.5] {
            let f = spine.frame(t);
            let ring: Vec<u32> = (0..k)
                .map(|i| {
                    let a = 2.0 * PI * i as f64 / k as f64;
                    b.vertex(f.centre + (f.across * a.cos() + f.depth * a.sin()) * 0.1, t)
                })
                .collect();
            rings.push(ring);
        }
        let start: Vec<u32> = rings[0].iter().rev().copied().collect();
        b.face(start, (0..k).map(|_| DVec2::ZERO));
        b.band(&rings[0].clone(), &rings[1].clone(), 0.25, 0.5);
        close(&mut b, &rings[1].clone(), End::Mitten(m), &spine, 0.5, [0.1, 0.1]);
        (b, spine)
    }

    fn hand(dense: bool) -> Mitten {
        Mitten {
            length: 0.3,
            scale: [0.11, 0.065],
            palm: 0.45,
            curl_deg: 30.0,
            toward: DVec3::NEG_Y,
            thumb_length: 0.11,
            thumb_spread_deg: 50.0,
            thumb_curl_deg: 20.0,
            dense,
        }
    }

    #[test]
    fn mitten_grows_out_of_the_wrist_and_keeps_its_thumb_at_any_density() {
        let mut thumbs = Vec::new();
        for (k, dense) in [(12, false), (12, true), (40, true)] {
            let (b, spine) = mittened(k, hand(dense));
            closed_and_outward(&b);
            let lay = mitten_layout(&spine, 0.5, k, &hand(dense), [0.1, 0.1]);
            // The thumb's root takes about a sixth of the way round the palm,
            // and its rim has a corner per slot and row on each side.
            let share = 2.0 * lay.thumb_half as f64 / k as f64;
            assert!((share - THUMB_ARC).abs() <= 1.0 / k as f64, "{k}: {share}");
            let rows = lay.thumb_hi - lay.thumb_lo;
            assert_eq!(lay.thumb_rim().len(), 2 * (2 * lay.thumb_half + rows));
            if !dense {
                assert_eq!((lay.palm_stations.len(), rows), (PALM_RINGS.len(), 1));
            }
            thumbs.push(lay.thumb_radius);
            // The first palm ring is still mostly the wrist's shape: between
            // the wrist's size and the palm's, nearer the wrist.
            let first = lay.palm_ring(lay.palm_stations[0]);
            let centre = first.iter().copied().sum::<DVec3>() / k as f64;
            let across = first.iter().map(|p| (*p - centre).dot(lay.across).abs()).fold(0.0, f64::max);
            let palm = lay.scale[0] * lay.palm_stations[0][1];
            assert!(across >= lay.wrist_size.0.min(palm) - 1e-9 && across <= lay.wrist_size.0.max(palm) + 1e-9);
            assert!((across - lay.wrist_size.0).abs() < (across - palm).abs() + 1e-9, "{across} {:?} {palm}", lay.wrist_size);
        }
        // The thumb is about as thick whatever the corners.
        assert!((thumbs[2] / thumbs[0] - 1.0).abs() < 0.3, "{thumbs:?}");
    }

    fn paw(digits: usize, round: bool) -> Paw {
        let mut lengths = [0.0; crate::file::MAX_DIGITS];
        for (k, l) in lengths.iter_mut().take(digits).enumerate() {
            *l = 0.2 + 0.037 * k as f64;
        }
        Paw {
            digits,
            lengths,
            spread_deg: 60.0,
            curl_deg: 30.0,
            toward: DVec3::NEG_Y,
            round,
        }
    }

    #[test]
    fn paw_grows_fanned_digits_that_curl_toward_the_sole() {
        for (digits, round) in [(2, false), (4, true), (5, false), (6, false)] {
            let (b, _) = tube(2 * digits + 2, End::Paw(paw(digits, round)));
            closed_and_outward(&b);
            // Each digit's tip: its tip vertex, or the middle of a round tip's
            // last ring.
            let last = if round { DIGIT_ROUND.0 } else { 1.0 };
            let tips: Vec<DVec3> = (0..digits)
                .map(|j| {
                    let s = 0.5 + last * (0.2 + 0.037 * j as f64);
                    let near: Vec<DVec3> = b
                        .positions
                        .iter()
                        .zip(&b.spine_s)
                        .filter(|(_, v)| (**v - s).abs() < 1e-12)
                        .map(|(p, _)| *p)
                        .collect();
                    assert_eq!(near.len(), if round { 4 } else { 1 });
                    near.iter().copied().sum::<DVec3>() / near.len() as f64
                })
                .collect();
            for (j, t) in tips.iter().enumerate() {
                // Past the end, bent down toward the sole.
                assert!(t.z > 0.55 && t.y < -0.01, "digit {j} of {digits}: {t}");
            }
            // Fanned: digit 0 leans to the paw's left (+X here), the last to its
            // right, and they spread across in order.
            assert!(tips[0].x > 0.0 && tips[digits - 1].x < 0.0);
            assert!(tips.windows(2).all(|w| w[0].x > w[1].x), "{tips:?}");
            if !round {
                let points = b.faces.iter().filter(|f| f.len() == 3).count();
                assert_eq!(points, 4 * digits, "each pointed digit ends in a fan of 4");
            }
        }
    }
}
