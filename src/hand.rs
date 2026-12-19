//! A hand of separate fingers at the end of a sweep: a palm that grows out
//! of the wrist, a row of fingers from the knuckles and a thumb from the
//! palm's side, each finger and the thumb on three joints that tool-0 makes.
//!
//! The layout of edge loops is fixed, whatever the arm's corners: the
//! palm's rings have `4 d + 4` corners for `d` fingers, one at each side and
//! `2 d + 1` across the back and across the front. At the knuckles the two
//! rows split into one cell per finger, two corners wide, and between
//! neighbouring fingers a web corner joins the back to the front, so each
//! finger grows from a ring of 8 corners and neighbours share the edges
//! between them. The arm's last ring is bridged to the first palm ring,
//! however many corners it has.

use std::f64::consts::PI;

use glam::{DQuat, DVec2, DVec3};

use crate::file::Hand;
use crate::geometry::{Builder, NO_SHARE, Share, Spine, uv};

/// The palm's rings past the wrist: fraction of the palm's length, and size
/// across the palm and through it against `scale`. The thumb's root sits
/// between the first two; the last is the knuckles.
const PALM_RINGS: [(f64, f64, f64); 3] = [(0.3, 0.9, 0.95), (0.65, 1.0, 1.0), (1.0, 1.0, 0.95)];
/// How the knuckle rows round off toward the sides: a row corner at `x`
/// (-1 to 1 across) sits `(1 - (x / KNUCKLE_ROUND)^4)^(1/4)` of the way up.
const KNUCKLE_ROUND: f64 = 1.25;
/// How far the palm's sides bulge past its rows.
const SIDE_BULGE: f64 = 1.05;
/// How far the outer knuckles sit back from the middle ones, against the
/// palm's length, at the palm's sides.
const ARCH: f64 = 0.08;
/// How far forward of the knuckles the web between two fingers sits,
/// against a finger's half-width.
const WEB: f64 = 0.6;
/// A finger's half-width against its cell's, and its half-thickness against
/// the palm's (at most its half-width).
const FINGER_FILL: f64 = 0.94;
const FINGER_THICK: f64 = 0.62;
/// How far a finger's centre sits toward the back of the hand, against the
/// difference between the palm's and the finger's half-thickness, so the
/// back of the hand runs on into the fingers and the step is on the palm's
/// side.
const BACK_ALIGN: f64 = 0.75;
/// The three segments' shares of a finger's length, knuckle out.
const PHALANX: [f64; 3] = [0.45, 0.3, 0.25];
/// Each joint's share of a finger's rest curl, knuckle out.
const CURL_SHARE: [f64; 3] = [0.25, 0.45, 0.3];
/// A finger's rings: segment, fraction along it, and size across and up
/// against the finger's half-sizes. Rings at the end of a segment sit at the
/// next joint, a little wider, so the knuckles show. The last comes before
/// the round tip.
const FINGER_RINGS: [(usize, f64, f64, f64); 8] = [
    (0, 0.2, 0.96, 0.94),
    (0, 0.6, 0.88, 0.86),
    (0, 1.0, 0.92, 0.9),
    (1, 0.5, 0.84, 0.82),
    (1, 1.0, 0.86, 0.84),
    (2, 0.45, 0.8, 0.76),
    (2, 0.78, 0.74, 0.68),
    (2, 0.93, 0.56, 0.5),
];
/// How square a finger's cross-section is: 2 is an ellipse, more boxier.
const FINGER_SQUARE: f64 = 2.3;
/// Share of the palm's ring the thumb's root takes, however many corners
/// the ring has, centred a corner toward the palm from the hand's side.
const THUMB_ARC: f64 = 1.0 / 6.0;
/// The thumb's radius against the mean radius of the hole it grows from.
const THUMB_FILL: f64 = 0.85;
/// How far the thumb points toward the palm, against its sideways spread.
const THUMB_TILT: f64 = 0.35;
/// The thumb's segments' shares of its length, root out, and each of its
/// two outer joints' share of its curl.
const THUMB_PHALANX: [f64; 3] = [0.42, 0.3, 0.28];
const THUMB_CURL_SHARE: [f64; 2] = [0.5, 0.5];
/// A coarse hand's finger rings (see [`FINGER_RINGS`]): one at each
/// knuckle, one along the first and last segment, and the last before the
/// tip.
const FINGER_RINGS_LOW: [(usize, f64, f64, f64); 5] =
    [(0, 0.4, 0.93, 0.9), (0, 1.0, 0.92, 0.9), (1, 1.0, 0.86, 0.84), (2, 0.6, 0.78, 0.72), (2, 0.93, 0.56, 0.5)];
/// A coarse hand's thumb rings (see [`THUMB_RINGS`]).
const THUMB_RINGS_LOW: [(f64, f64); 5] = [(0.15, 0.97), (0.42, 0.92), (0.66, 0.86), (0.85, 0.78), (0.95, 0.52)];

/// The thumb's rings: fraction of its length and size against its root.
/// The last comes before the round tip.
const THUMB_RINGS: [(f64, f64); 7] = [
    (0.12, 0.98),
    (0.27, 0.93),
    (0.42, 0.92),
    (0.57, 0.86),
    (0.72, 0.86),
    (0.85, 0.78),
    (0.95, 0.52),
];
/// How much of the finger joint the knuckle ring follows; the rest follows
/// the hand. The share rises from 0 over this share of the palm before the
/// knuckles.
const KNUCKLE_SHARE: f64 = 0.5;
const FINGER_RAMP: f64 = 0.35;
/// How much of the thumb's root joint the rim of its hole follows; the
/// share reaches 1 this far along the thumb.
const THUMB_BASE: f64 = 0.35;
const THUMB_RAMP: f64 = 0.2;
/// Half-width of the zone round a finger or thumb joint where its skin
/// bends, against the digit's half-width.
const BEND_ZONE: f64 = 1.0;

/// Default finger lengths against the longest, by number of fingers.
pub const DEFAULT_LENGTHS: [&[f64]; 3] = [&[1.0, 0.9], &[0.95, 1.0, 0.85], &[0.92, 1.0, 0.95, 0.78]];

/// The names of a hand's fingers, from the thumb's side, by number of
/// fingers.
pub const FINGER_NAMES: [&[&str]; 3] = [&["index", "pinky"], &["index", "middle", "pinky"], &["index", "middle", "ring", "pinky"]];

/// Share channel of segment `seg` (0 to 2) of digit `digit`: the thumb is
/// digit 0, the fingers 1 on from the thumb's side.
pub fn channel(digit: usize, seg: usize) -> usize {
    3 * digit + seg
}

fn ease(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// How far a palm ring at `u`, its fraction of the palm's length, has turned
/// from the wrist's shape into the palm's.
fn palm_blend(u: f64) -> f64 {
    ease(u)
}

/// A finger or the thumb: its three joints from the root out, its tip, and
/// the axes it is built and curled about.
#[derive(Debug, Clone)]
pub(crate) struct Digit {
    /// The joint at its root, then the two between its segments.
    pub joints: [DVec3; 3],
    /// Each segment's direction, and the turn about `axis` that takes the
    /// digit's straight direction to it.
    pub dirs: [DVec3; 3],
    turns: [f64; 3],
    /// The axis it curls about: a positive turn bends it toward the palm.
    pub axis: DVec3,
    /// Its section's axes before any curl.
    across: DVec3,
    up: DVec3,
    /// Each segment's length, in metres.
    pub lengths: [f64; 3],
    /// Half-sizes of its section, in metres.
    half: (f64, f64),
}

impl Digit {
    /// Centre and section axes at fraction `a` of segment `seg`; at the
    /// end of a segment the section turns half way to the next.
    fn at(&self, seg: usize, a: f64) -> (DVec3, DVec3, DVec3) {
        let centre = self.joints[seg] + self.dirs[seg] * (a * self.lengths[seg]);
        let turn = if a >= 1.0 - 1e-9 && seg < 2 {
            0.5 * (self.turns[seg] + self.turns[seg + 1])
        } else {
            self.turns[seg]
        };
        let q = DQuat::from_axis_angle(self.axis, turn);
        (centre, q * self.across, q * self.up)
    }

    /// Distance from the root joint along the digit to fraction `a` of
    /// segment `seg`.
    fn distance(&self, seg: usize, a: f64) -> f64 {
        self.lengths[..seg].iter().sum::<f64>() + a * self.lengths[seg]
    }
}

/// Where a hand's parts sit, from the frame at the sweep's end.
#[derive(Debug, Clone)]
pub(crate) struct HandLayout {
    pub wrist: DVec3,
    pub along: DVec3,
    /// Toward the thumb's side, and the way the palm faces.
    pub across: DVec3,
    pub palm: DVec3,
    /// `along × across`, so ring slots turn the way the sweep's corners do.
    w: DVec3,
    scale: [f64; 2],
    /// The wrist ring's half-widths along `across` and `w`.
    wrist_size: (f64, f64),
    palm_length: f64,
    fingers: usize,
    /// Corners round the palm: `4 d + 4`.
    pub sides: usize,
    /// The slot the thumb's hole is centred on, and half the slots it spans.
    thumb_slot: i64,
    thumb_half: i64,
    /// Palm rings, wrist left out: fraction of the palm's length and sizes.
    /// The thumb's hole spans those from `thumb_lo` to `thumb_hi`; the last
    /// is the knuckles.
    palm_stations: Vec<[f64; 3]>,
    thumb_lo: usize,
    thumb_hi: usize,
    /// The thumb's hole: centre and mean radius, and its axes.
    thumb_root: DVec3,
    thumb_radius: f64,
    /// The thumb first, then the fingers from the thumb's side.
    pub digits: Vec<Digit>,
}

/// Unit coordinates of slot `m` of a palm ring for `d` fingers: `x` across
/// (1 the thumb's side), `y` along `w`.
fn box_slot(d: usize, m: usize) -> (f64, f64) {
    let row = 2 * d + 1;
    let rise = |x: f64| {
        let q = x / KNUCKLE_ROUND;
        (1.0 - q * q * q * q).sqrt().sqrt()
    };
    let x_at = |k: usize| 1.0 - 2.0 * k as f64 / (2 * d) as f64;
    if m == 0 {
        (SIDE_BULGE, 0.0)
    } else if m <= row {
        let x = x_at(m - 1);
        (x, rise(x))
    } else if m == row + 1 {
        (-SIDE_BULGE, 0.0)
    } else {
        let x = -x_at(m - row - 2);
        (x, -rise(x))
    }
}

/// Each finger's share of the knuckle zone at `x` across the palm (-1 to
/// 1): tents round each cell's centre, so neighbours split their border.
fn finger_tents(d: usize, x: f64) -> Vec<f64> {
    let cell = 2.0 / d as f64;
    let centre = |f: usize| 1.0 - (2 * f + 1) as f64 / d as f64;
    let x = x.clamp(centre(d - 1), centre(0));
    (0..d).map(|f| (1.0 - (x - centre(f)).abs() / cell).max(0.0)).collect()
}

/// Pieces a stretch `length` metres long is cut into when rings sit about
/// `step` apart; 1 when `step` is 0.
fn pieces(length: f64, step: f64) -> usize {
    if step > 0.0 { (length / step).ceil().max(1.0) as usize } else { 1 }
}

impl HandLayout {
    /// The palm ring at fraction `u` of the palm's length, sized `sa`, `sw`
    /// against the palm's scale once it has grown out of the wrist.
    fn palm_ring(&self, [u, sa, sw]: [f64; 3]) -> Vec<DVec3> {
        let b = palm_blend(u);
        let (wa, wb) = self.wrist_size;
        let (a, bb) = (self.scale[0] * sa, self.scale[1] * sw);
        let u4 = u * u * u * u;
        (0..self.sides)
            .map(|m| {
                // The wrist's ellipse at the slot's angle, growing into the
                // palm's rounded box.
                let (x, y) = box_slot(self.fingers, m);
                let th = y.atan2(x);
                let (c, s) = (th.cos(), th.sin());
                let px = wa * c + (x * a - wa * c) * b;
                let py = wb * s + (y * bb - wb * s) * b;
                let ahead = u * self.palm_length - ARCH * self.palm_length * u4 * x.clamp(-1.0, 1.0).powi(2);
                self.wrist + self.along * ahead + self.across * px + self.w * py
            })
            .collect()
    }

    /// The hole on the thumb's side, as (palm ring, slot) pairs in the
    /// winding of the faces it replaces.
    fn thumb_rim(&self) -> Vec<(usize, usize)> {
        let n = self.sides as i64;
        let slot = |j: i64| (self.thumb_slot + j).rem_euclid(n) as usize;
        let (lo, hi, h) = (self.thumb_lo, self.thumb_hi, self.thumb_half);
        let mut out: Vec<(usize, usize)> = (-h..=h).map(|j| (lo, slot(j))).collect();
        out.extend((lo + 1..hi).map(|r| (r, slot(h))));
        out.extend((-h..=h).rev().map(|j| (hi, slot(j))));
        out.extend((lo + 1..hi).rev().map(|r| (r, slot(-h))));
        out
    }

    /// Whether slot `j` of palm ring `r` lies inside the thumb's hole.
    fn in_hole(&self, r: usize, j: usize) -> bool {
        let n = self.sides as i64;
        let off = (j as i64 - self.thumb_slot).rem_euclid(n);
        let off = off.min(n - off);
        r > self.thumb_lo && r < self.thumb_hi && off < self.thumb_half
    }

    /// The thumb's direction, the way it bends (toward the palm), and the
    /// axis it bends about.
    fn thumb_frame(&self, spread: f64) -> (DVec3, DVec3, DVec3) {
        let d0 = (self.along * spread.cos() + self.across * spread.sin() + self.palm * (THUMB_TILT * spread.sin())).normalize();
        let mut e1 = self.palm - d0 * self.palm.dot(d0);
        if e1.length() < 1e-6 {
            e1 = self.along - d0 * self.along.dot(d0);
        }
        let e1 = e1.normalize();
        (d0, e1, d0.cross(e1).normalize())
    }
}

/// The layout of hand `h` on the end, at `t_last`, of a sweep whose last
/// section has half-widths `wrist`. The thumb is on the side that makes it a
/// left hand for a hand at x >= 0 and a right one below; a mirrored sweep's
/// copy mirrors it.
pub(crate) fn hand_layout(spine: &Spine, t_last: f64, h: &Hand, wrist: [f64; 2]) -> HandLayout {
    let f = spine.frame(t_last);
    let along = f.tangent;
    let toward = h.toward.normalize();
    let mut palm = toward - along * toward.dot(along);
    if palm.length() < 1e-6 {
        palm = -f.depth;
    }
    let palm = palm.normalize();
    let side = if f.centre.x >= 0.0 { 1.0 } else { -1.0 };
    let across = palm.cross(along).normalize() * side;
    let w = along.cross(across);
    let reach = |d: DVec3| ((wrist[0] * d.dot(f.across)).powi(2) + (wrist[1] * d.dot(f.depth)).powi(2)).sqrt();
    let d = h.fingers;
    let sides = 4 * d + 4;
    let palm_length = h.palm * h.length;
    let step = if h.dense {
        let [a, b] = h.scale;
        PI * (3.0 * (a + b) - ((3.0 * a + b) * (a + 3.0 * b)).sqrt()) / sides as f64 / h.detail
    } else {
        0.0
    };
    let mut palm_stations: Vec<[f64; 3]> = Vec::new();
    let mut prev = [0.0, PALM_RINGS[0].1, PALM_RINGS[0].2];
    let (mut thumb_lo, mut thumb_hi) = (0, 0);
    for (r, &(u, sa, sw)) in PALM_RINGS.iter().enumerate() {
        let next = [u, sa, sw];
        let count = pieces((u - prev[0]) * palm_length, step);
        if r == 1 {
            thumb_lo = palm_stations.len() - 1;
        }
        palm_stations.extend((1..=count).map(|j| {
            let a = j as f64 / count as f64;
            std::array::from_fn(|c| prev[c] + (next[c] - prev[c]) * a)
        }));
        if r == 1 {
            thumb_hi = palm_stations.len() - 1;
        }
        prev = next;
    }
    // The palm's side of the ring: slots past 0 run along +w.
    let toward_palm: i64 = if w.dot(palm) >= 0.0 { 1 } else { -1 };
    let mut lay = HandLayout {
        wrist: f.centre,
        along,
        across,
        palm,
        w,
        scale: h.scale,
        wrist_size: (reach(across), reach(w)),
        palm_length,
        fingers: d,
        sides,
        thumb_slot: toward_palm,
        thumb_half: ((sides as f64 * THUMB_ARC / 2.0).round() as i64).max(1),
        palm_stations,
        thumb_lo,
        thumb_hi,
        thumb_root: DVec3::ZERO,
        thumb_radius: 0.0,
        digits: Vec::new(),
    };

    // The thumb, from the middle of its hole.
    let rings: Vec<Vec<DVec3>> = lay.palm_stations.iter().map(|&s| lay.palm_ring(s)).collect();
    let rim: Vec<DVec3> = lay.thumb_rim().into_iter().map(|(r, j)| rings[r][j]).collect();
    let centre = rim.iter().copied().sum::<DVec3>() / rim.len() as f64;
    let mean = rim.iter().map(|p| p.distance(centre)).sum::<f64>() / rim.len() as f64;
    lay.thumb_root = centre;
    lay.thumb_radius = THUMB_FILL * mean;
    let (d0, _, e2) = lay.thumb_frame(h.thumb_spread_deg.to_radians());
    let lengths = THUMB_PHALANX.map(|s| s * h.thumb_length);
    let curl = h.thumb_curl_deg.to_radians();
    let turns = [0.0, THUMB_CURL_SHARE[0] * curl, curl];
    lay.digits.push(digit(centre, d0, e2, e2, turns, lengths, (lay.thumb_radius, lay.thumb_radius)));

    // The fingers, fanned across the palm by `spread`.
    let knuckle = *lay.palm_stations.last().expect("palm rings");
    let cell = h.scale[0] * knuckle[1] / d as f64;
    let hw = FINGER_FILL * cell;
    let hh = (FINGER_THICK * h.scale[1] * knuckle[2]).min(0.95 * hw);
    let longest = h.length - palm_length;
    let curl = h.curl_deg.to_radians();
    let turns = [
        CURL_SHARE[0] * curl,
        (CURL_SHARE[0] + CURL_SHARE[1]) * curl,
        curl,
    ];
    for fi in 0..d {
        let x = 1.0 - (2 * fi + 1) as f64 / d as f64;
        let back = BACK_ALIGN * (h.scale[1] * knuckle[2] - hh).max(0.0);
        let root = lay.wrist
            + along * (palm_length - ARCH * palm_length * x * x)
            + across * (x * h.scale[0] * knuckle[1])
            - palm * back;
        let lean = if d > 1 {
            h.spread_deg.to_radians() * ((d - 1) as f64 * 0.5 - fi as f64) / (d - 1) as f64
        } else {
            0.0
        };
        let splay = DQuat::from_axis_angle(w, lean);
        let dir0 = splay * along;
        let axis = dir0.cross(palm).normalize();
        let lengths = PHALANX.map(|s| s * longest * h.lengths[fi]);
        lay.digits.push(digit(root, dir0, splay * across, axis, turns, lengths, (hw, hh)));
    }
    lay
}

/// A digit from its root, straight direction, section axis across it, curl
/// axis, turn at each joint, segment lengths and half-sizes.
fn digit(root: DVec3, dir0: DVec3, across: DVec3, axis: DVec3, turns: [f64; 3], lengths: [f64; 3], half: (f64, f64)) -> Digit {
    let dirs = turns.map(|a| DQuat::from_axis_angle(axis, a) * dir0);
    let j1 = root;
    let j2 = j1 + dirs[0] * lengths[0];
    let j3 = j2 + dirs[1] * lengths[1];
    let across = (across - dir0 * across.dot(dir0)).normalize_or(axis);
    Digit {
        joints: [j1, j2, j3],
        dirs,
        turns,
        axis,
        across,
        up: dir0.cross(across),
        lengths,
        half,
    }
}

/// The axes each of the hand's joints turns about to close it, by share
/// channel: a positive turn curls the digit further toward the palm.
pub(crate) fn grip_axes(lay: &HandLayout) -> Vec<DVec3> {
    lay.digits.iter().flat_map(|d| [d.axis; 3]).collect()
}

/// Where each of the hand's joints sits, by share channel.
pub(crate) fn joint_positions(lay: &HandLayout) -> Vec<DVec3> {
    lay.digits.iter().flat_map(|d| d.joints).collect()
}

/// Shares for one digit's vertex at distance `s` from its root joint: the
/// root joint's share rises from `base` to 1 over `ramp`, the next two
/// joints' each over a zone of `zone` round them.
fn digit_share(digit: usize, d: &Digit, s: f64, base: f64, ramp: f64, zone: f64) -> Share {
    let r1 = base + (1.0 - base) * ease(s / ramp);
    let r2 = ease((s - d.lengths[0] + zone) / (2.0 * zone));
    let r3 = ease((s - d.lengths[0] - d.lengths[1] + zone) / (2.0 * zone));
    let mut out = NO_SHARE;
    out[channel(digit, 0)] = (r1 - r2).max(0.0);
    out[channel(digit, 1)] = (r2 - r3).max(0.0);
    out[channel(digit, 2)] = r3;
    out
}

/// Faces joining ring `a` to ring `c`, which may have different numbers of
/// corners: both run the same way round, with corner angles `ta` and `tc`
/// (radians, `ta[0]` and `tc[0]` close together). Corners are paired by
/// angle into quads, with a triangle wherever one ring has a corner more.
fn bridge(b: &mut Builder, a: &[u32], c: &[u32], ta: &[f64], tc: &[f64], va: f64, vc: f64) {
    let (n, m) = (a.len(), c.len());
    let unwrap = |t: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(t.len() + 1);
        let mut last = t[0];
        out.push(0.0);
        for &x in &t[1..] {
            let mut d = (x - last).rem_euclid(2.0 * PI);
            if d > PI {
                d -= 2.0 * PI;
            }
            out.push(out[out.len() - 1] + d.abs());
            last = x;
        }
        let total = out[out.len() - 1] + {
            let d = (t[0] - last).rem_euclid(2.0 * PI);
            if d > PI { 2.0 * PI - d } else { d }
        };
        out.push(total);
        out.iter().map(|v| v / total).collect()
    };
    let (pa, pc) = (unwrap(ta), unwrap(tc));
    // Steps round both rings: true advances `a`, false advances `c`.
    let (mut i, mut j) = (0usize, 0usize);
    let mut steps: Vec<bool> = Vec::with_capacity(n + m);
    while i < n || j < m {
        let take_a = j >= m || (i < n && 0.5 * (pa[i] + pa[i + 1]) <= 0.5 * (pc[j] + pc[j + 1]));
        steps.push(take_a);
        if take_a {
            i += 1;
        } else {
            j += 1;
        }
    }
    let ua = |i: usize| DVec2::new(i as f64 / n as f64, va);
    let uc = |j: usize| DVec2::new(j as f64 / m as f64, vc);
    let (mut i, mut j) = (0usize, 0usize);
    let mut k = 0;
    while k < steps.len() {
        if k + 1 < steps.len() && steps[k] != steps[k + 1] {
            b.face(vec![a[i % n], a[(i + 1) % n], c[(j + 1) % m], c[j % m]], [ua(i), ua(i + 1), uc(j + 1), uc(j)]);
            i += 1;
            j += 1;
            k += 2;
        } else if steps[k] {
            b.face(vec![a[i % n], a[(i + 1) % n], c[j % m]], [ua(i), ua(i + 1), uc(j)]);
            i += 1;
            k += 1;
        } else {
            b.face(vec![a[i % n], c[(j + 1) % m], c[j % m]], [ua(i), uc(j + 1), uc(j)]);
            j += 1;
            k += 1;
        }
    }
}

/// A hand: the end ring stays as the wrist; past it the ring grows into a
/// palm, then splits at the knuckles into one finger per cell, each bent at
/// its three joints toward the palm by its share of `curl` and ending round.
/// The thumb grows from a hole on the palm's side. Vertices carry shares of
/// the joints of the digit they belong to, so each bends at its joints.
pub(crate) fn build(b: &mut Builder, ring: &[u32], h: &Hand, spine: &Spine, t_last: f64, wrist: [f64; 2]) {
    let lay = hand_layout(spine, t_last, h, wrist);
    let n = lay.sides;
    let d = lay.fingers;
    let s_end = t_last * spine.total();
    let v0 = uv::side_v(t_last);
    let v_at = |u: f64| v0 + (1.0 - v0) * u.clamp(0.0, 1.0);
    let angle = |p: DVec3, c: DVec3| {
        let o = p - c;
        o.dot(lay.w).atan2(o.dot(lay.across))
    };

    // Palm rings, the last of them the knuckles, without corners inside the
    // thumb's hole.
    let last = lay.palm_stations.len() - 1;
    let rim_slots: Vec<(usize, usize)> = lay.thumb_rim();
    let u_total = |s: [f64; 3]| s[0] * lay.palm_length / h.length;
    let palm: Vec<Vec<u32>> = lay
        .palm_stations
        .iter()
        .enumerate()
        .map(|(r, &st)| {
            let pts = lay.palm_ring(st);
            let knuckle = KNUCKLE_SHARE * ease((st[0] - (1.0 - FINGER_RAMP)) / FINGER_RAMP);
            pts.into_iter()
                .enumerate()
                .map(|(j, p)| {
                    if lay.in_hole(r, j) {
                        return u32::MAX;
                    }
                    let mut share = NO_SHARE;
                    if knuckle > 0.0 {
                        let (x, _) = box_slot(d, j);
                        for (fi, t) in finger_tents(d, x).into_iter().enumerate() {
                            share[channel(fi + 1, 0)] = knuckle * t;
                        }
                    }
                    if rim_slots.contains(&(r, j)) {
                        share[channel(0, 0)] = THUMB_BASE;
                    }
                    b.vertex_hand(p, s_end + st[0] * lay.palm_length, share)
                })
                .collect()
        })
        .collect();

    // The wrist to the first palm ring, by angle round the hand.
    let ta: Vec<f64> = ring.iter().map(|&v| angle(b.positions[v as usize], lay.wrist)).collect();
    let start = (0..ring.len())
        .min_by(|&x, &y| ta[x].abs().total_cmp(&ta[y].abs()))
        .expect("a ring has corners");
    let wrist_ring: Vec<u32> = (0..ring.len()).map(|i| ring[(start + i) % ring.len()]).collect();
    let ta: Vec<f64> = (0..ring.len()).map(|i| ta[(start + i) % ring.len()]).collect();
    let c0 = lay.wrist + lay.along * (lay.palm_stations[0][0] * lay.palm_length);
    let tc: Vec<f64> = palm[0].iter().map(|&v| angle(b.positions[v as usize], c0)).collect();
    bridge(b, &wrist_ring, &palm[0], &ta, &tc, v0, v_at(u_total(lay.palm_stations[0])));
    for r in 0..last {
        let (a, c) = (&palm[r], &palm[r + 1]);
        let (va, vc) = (v_at(u_total(lay.palm_stations[r])), v_at(u_total(lay.palm_stations[r + 1])));
        for i in 0..n {
            let j = (i + 1) % n;
            // Rows across the thumb's hole have no faces inside it.
            if r >= lay.thumb_lo && r < lay.thumb_hi {
                let nn = n as i64;
                let o = (i as i64 - lay.thumb_slot).rem_euclid(nn);
                let o = if o > nn / 2 { o - nn } else { o };
                if o >= -lay.thumb_half && o < lay.thumb_half {
                    continue;
                }
            }
            let (u0, u1) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
            b.face(
                vec![a[i], a[j], c[j], c[i]],
                [DVec2::new(u0, va), DVec2::new(u1, va), DVec2::new(u1, vc), DVec2::new(u0, vc)],
            );
        }
    }

    // The webs between fingers, a little ahead of the knuckles.
    let knuckle = &palm[last];
    let row = 2 * d + 1;
    let top = |k: usize| knuckle[1 + k];
    let bottom = |k: usize| knuckle[row + 2 + (2 * d - k)];
    let webs: Vec<u32> = (1..d)
        .map(|fi| {
            let k = 2 * fi;
            let (p, q) = (b.positions[top(k) as usize], b.positions[bottom(k) as usize]);
            let mid = (p + q) * 0.5 + lay.along * (WEB * lay.digits[1].half.0);
            let mut share = NO_SHARE;
            share[channel(fi, 0)] = 0.5 * KNUCKLE_SHARE;
            share[channel(fi + 1, 0)] = 0.5 * KNUCKLE_SHARE;
            b.vertex_hand(mid, s_end + lay.palm_length, share)
        })
        .collect();

    // Each finger, from its cell of the knuckle ring.
    let finger_v0 = v_at(u_total(lay.palm_stations[last]));
    for fi in 0..d {
        let dg = &lay.digits[fi + 1];
        let (k0, k1, k2) = (2 * fi, 2 * fi + 1, 2 * fi + 2);
        let right = if fi + 1 == d { knuckle[row + 1] } else { webs[fi] };
        let left = if fi == 0 { knuckle[0] } else { webs[fi - 1] };
        let root = vec![top(k0), top(k1), top(k2), right, bottom(k2), bottom(k1), bottom(k0), left];
        let zone = BEND_ZONE * dg.half.0;
        let total = dg.distance(2, 1.0);
        let e = 2.0 / FINGER_SQUARE;
        let mut prev = root;
        let mut v_prev = finger_v0;
        let rings: &[(usize, f64, f64, f64)] = if h.detail < crate::file::HAND_LOW_DETAIL { &FINGER_RINGS_LOW } else { &FINGER_RINGS };
        for &(seg, a, sa, su) in rings {
            let (centre, across, up) = dg.at(seg, a);
            let dist = dg.distance(seg, a);
            let share = digit_share(fi + 1, dg, dist, KNUCKLE_SHARE, zone, zone);
            let s = s_end + lay.palm_length + dist;
            let next: Vec<u32> = (0..8)
                .map(|i| {
                    let th = (i + 1) as f64 * PI / 4.0;
                    let (c, sn) = (th.cos(), th.sin());
                    let x = c.signum() * c.abs().powf(e) * dg.half.0 * sa;
                    let y = sn.signum() * sn.abs().powf(e) * dg.half.1 * su;
                    b.vertex_hand(centre + across * x + up * y, s, share)
                })
                .collect();
            let v = finger_v0 + (1.0 - finger_v0) * dist / total;
            b.band(&prev, &next, v_prev, v);
            prev = next;
            v_prev = v;
        }
        cap(b, &prev);
    }

    // The thumb, from the hole's corners.
    let rim: Vec<u32> = rim_slots.iter().map(|&(r, j)| palm[r][j]).collect();
    let k = rim.len();
    let th = &lay.digits[0];
    let (e1, e2) = (th.up, th.across);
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
    let lo_u = lay.palm_stations[lay.thumb_lo][0];
    let hi_u = lay.palm_stations[lay.thumb_hi][0];
    let s_thumb = s_end + 0.5 * (lo_u + hi_u) * lay.palm_length;
    let thumb_length = th.distance(2, 1.0);
    let zone = BEND_ZONE * lay.thumb_radius;
    let mut prev = rim;
    let mut v_prev = v0;
    let rings: &[(f64, f64)] = if h.detail < crate::file::HAND_LOW_DETAIL { &THUMB_RINGS_LOW } else { &THUMB_RINGS };
    for &(u, size) in rings {
        let dist = u * thumb_length;
        let (seg, a) = if dist <= th.lengths[0] {
            (0, dist / th.lengths[0])
        } else if dist <= th.lengths[0] + th.lengths[1] {
            (1, (dist - th.lengths[0]) / th.lengths[1])
        } else {
            (2, (dist - th.lengths[0] - th.lengths[1]) / th.lengths[2])
        };
        let (centre, a2, a1) = th.at(seg, a);
        let share = digit_share(0, th, dist, THUMB_BASE, THUMB_RAMP * thumb_length, zone);
        let next: Vec<u32> = (0..k)
            .map(|i| {
                let ang = offset + step(i);
                let p = centre + (a1 * ang.cos() + a2 * ang.sin()) * (lay.thumb_radius * size);
                b.vertex_hand(p, s_thumb, share)
            })
            .collect();
        let v = v0 + (1.0 - v0) * u;
        b.band(&prev, &next, v_prev, v);
        prev = next;
        v_prev = v;
    }
    cap(b, &prev);
}

/// A flat cap over a ring.
fn cap(b: &mut Builder, ring: &[u32]) {
    let k = ring.len();
    let disc = |i: usize| {
        let angle = 2.0 * PI * i as f64 / k as f64;
        uv::CAP_END + uv::CAP_RADIUS * DVec2::new(angle.cos(), angle.sin())
    };
    b.face(ring.to_vec(), (0..k).map(disc));
}
