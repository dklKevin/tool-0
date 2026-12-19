//! Bulges, ridges and noses: a sweep's smooth surface raised (or sunk)
//! along its normals once it is built, so a muscle, a brow, a cheekbone, a
//! jaw line or a nose is part of the skin, not a part stuck on it.
//!
//! Each form is placed on the sweep's surface where the file puts it (a
//! spine position and an angle round it) and reaches across the surface by
//! its own size. A vertex takes the form's height where it lies, measured
//! in the form's own frame; a vertex on the far side of a thin part faces
//! away from the form and takes none. Where forms overlap, the tallest
//! wins, so a nose's tip and bridge do not add up into a lump.

use glam::DVec3;

use crate::file::Part;
use crate::geometry::{Spine, phi_of, surface_at, surface_normal};

/// A form on a sweep's surface, as the file gives it.
#[derive(Debug, Clone, PartialEq)]
pub struct Form {
    /// Index into the character's parts: the sweep it raises.
    pub part: usize,
    pub kind: FormKind,
    /// How far it raises the surface at its highest, in metres; below 0 it
    /// sinks it.
    pub height: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FormKind {
    /// A rounded mound at `t` and `angle` (degrees, the file's: 0 left, 90
    /// up or forward), `size` its half-extent along the spine and round it,
    /// in metres.
    Bulge { t: f64, angle: f64, size: [f64; 2] },
    /// A ridge along `[t, angle]` points on the surface, `width` its
    /// half-width in metres. It tapers off at both ends.
    Ridge { points: Vec<[f64; 2]>, width: f64 },
    /// A nose: its bridge starts at `t` and `angle` and runs `length` down
    /// the spine to its tip; `width` is across its wings.
    Nose { t: f64, angle: f64, length: f64, width: f64 },
}

/// Samples along a ridge's path, for finding the nearest point on it.
const RIDGE_SAMPLES: usize = 48;
/// A vertex whose normal turns further than this from a form's own (the
/// dot of the two) is on the far side and takes none of it.
const FACING: f64 = 0.2;

/// A form placed on its sweep: points and axes in the bind pose.
#[derive(Debug, Clone)]
enum Placed {
    Bulge {
        centre: DVec3,
        normal: DVec3,
        along: DVec3,
        round: DVec3,
        size: [f64; 2],
        height: f64,
    },
    Ridge {
        points: Vec<DVec3>,
        normals: Vec<DVec3>,
        /// Distance along the path to each point.
        dist: Vec<f64>,
        width: f64,
        height: f64,
    },
    Nose {
        top: DVec3,
        normal: DVec3,
        /// Down the face, from the bridge toward the tip.
        down: DVec3,
        round: DVec3,
        length: f64,
        width: f64,
        height: f64,
    },
}

/// The forms on one sweep, placed on its surface.
#[derive(Debug, Clone)]
pub struct Field {
    items: Vec<Placed>,
}

/// A point on `part`'s surface at `t` and `angle_deg`, its outward normal,
/// and the way up its spine there laid in the surface.
fn place(part: &Part, spine: &Spine, t: f64, angle_deg: f64) -> (DVec3, DVec3, DVec3) {
    let phi = phi_of(part, spine, t, angle_deg);
    let at = surface_at(part, spine, t, phi);
    let normal = surface_normal(part, spine, t, phi);
    let up = spine.frame(t).tangent;
    let along = (up - normal * up.dot(normal)).normalize_or(up);
    (at, normal, along)
}

impl Field {
    /// The forms on `part`, placed on its surface.
    pub fn new(part: &Part, forms: &[&Form]) -> Field {
        let spine = Spine::with_across(&part.spine, part.across);
        let items = forms
            .iter()
            .map(|f| match &f.kind {
                FormKind::Bulge { t, angle, size } => {
                    let (centre, normal, along) = place(part, &spine, *t, *angle);
                    Placed::Bulge {
                        centre,
                        normal,
                        along,
                        round: normal.cross(along),
                        size: *size,
                        height: f.height,
                    }
                }
                FormKind::Ridge { points, width } => {
                    let mut pts = Vec::with_capacity(RIDGE_SAMPLES + 1);
                    let mut normals = Vec::with_capacity(RIDGE_SAMPLES + 1);
                    for k in 0..=RIDGE_SAMPLES {
                        let [t, a] = path_at(points, k as f64 / RIDGE_SAMPLES as f64);
                        let (p, n, _) = place(part, &spine, t, a);
                        pts.push(p);
                        normals.push(n);
                    }
                    let mut dist = vec![0.0];
                    for w in pts.windows(2) {
                        dist.push(dist[dist.len() - 1] + w[0].distance(w[1]));
                    }
                    Placed::Ridge {
                        points: pts,
                        normals,
                        dist,
                        width: *width,
                        height: f.height,
                    }
                }
                FormKind::Nose { t, angle, length, width } => {
                    let (top, normal, up) = place(part, &spine, *t, *angle);
                    let down = -up;
                    Placed::Nose {
                        top,
                        normal,
                        down,
                        round: normal.cross(down),
                        length: *length,
                        width: *width,
                        height: f.height,
                    }
                }
            })
            .collect();
        Field { items }
    }

    /// How far the forms raise the surface at `p`, whose outward normal is
    /// `n`: the tallest of them there (the deepest, for those that sink).
    pub fn height(&self, p: DVec3, n: DVec3) -> f64 {
        let mut up: f64 = 0.0;
        let mut down: f64 = 0.0;
        for item in &self.items {
            let h = item.height(p, n);
            up = up.max(h);
            down = down.min(h);
        }
        up + down
    }
}

impl Placed {
    fn height(&self, p: DVec3, n: DVec3) -> f64 {
        match self {
            Placed::Bulge {
                centre,
                normal,
                along,
                round,
                size,
                height,
            } => {
                let o = p - *centre;
                if n.dot(*normal) < FACING || o.dot(*normal).abs() > size[0].max(size[1]) {
                    return 0.0;
                }
                let r2 = (o.dot(*along) / size[0]).powi(2) + (o.dot(*round) / size[1]).powi(2);
                if r2 >= 1.0 { 0.0 } else { height * (1.0 - r2).powi(2) }
            }
            Placed::Ridge {
                points,
                normals,
                dist,
                width,
                height,
            } => {
                let total = dist[dist.len() - 1];
                let mut best = (f64::INFINITY, 0.0, DVec3::Z);
                for k in 0..points.len() - 1 {
                    let (a, b) = (points[k], points[k + 1]);
                    let ab = b - a;
                    let u = ((p - a).dot(ab) / ab.length_squared().max(1e-18)).clamp(0.0, 1.0);
                    let q = a + ab * u;
                    let nq = normals[k].lerp(normals[k + 1], u).normalize_or(normals[k]);
                    let o = p - q;
                    let lateral = (o - nq * o.dot(nq)).length();
                    if lateral < best.0 && o.dot(nq).abs() < 3.0 * width {
                        best = (lateral, dist[k] + u * (dist[k + 1] - dist[k]), nq);
                    }
                }
                let (lateral, along, nq) = best;
                if n.dot(nq) < FACING || lateral >= *width {
                    return 0.0;
                }
                let r2 = (lateral / width).powi(2);
                let reach = (2.0 * width).min(0.5 * total).max(1e-9);
                let taper = smooth((along.min(total - along) / reach).clamp(0.0, 1.0));
                height * (1.0 - r2).powi(2) * taper
            }
            Placed::Nose {
                top,
                normal,
                down,
                round,
                length,
                width,
                height,
            } => {
                let o = p - *top;
                if n.dot(*normal) < FACING || o.dot(*normal).abs() > *length {
                    return 0.0;
                }
                nose_height(o.dot(*round), o.dot(*down), *length, *width, *height)
            }
        }
    }
}

/// `3u² - 2u³`.
fn smooth(u: f64) -> f64 {
    u * u * (3.0 - 2.0 * u)
}

/// A point along a ridge's `[t, angle]` points at `s` from 0 to 1, through
/// each in turn, evenly by count.
fn path_at(points: &[[f64; 2]], s: f64) -> [f64; 2] {
    let segs = points.len() - 1;
    let x = s * segs as f64;
    let k = (x.floor() as usize).min(segs - 1);
    let u = x - k as f64;
    let (a, b) = (points[k], points[k + 1]);
    [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]
}

/// The bridge's half-width at its top and at its tip, against the nose's
/// width.
const BRIDGE_HALF: (f64, f64) = (0.2, 0.34);
/// The bridge's height at its top against the nose's.
const BRIDGE_ROOT: f64 = 0.4;
/// The tip: how far down the nose its centre is, and its radius against
/// the width.
const TIP_AT: f64 = 0.84;
const TIP_RADIUS: f64 = 0.3;
/// Each wing: how far out and down its centre is (against width and
/// length), its radius against the width, and its height against the nose's.
const WING: (f64, f64, f64, f64) = (0.3, 0.9, 0.22, 0.55);

/// A nose's height at `x` across and `y` down from the top of its bridge:
/// a bridge rising toward the tip, a round tip and two wings, the tallest
/// of them. Below the tip and wings it drops away.
fn nose_height(x: f64, y: f64, length: f64, width: f64, height: f64) -> f64 {
    let u = (y / length).clamp(0.0, 1.0);
    let half = width * (BRIDGE_HALF.0 + (BRIDGE_HALF.1 - BRIDGE_HALF.0) * u);
    let fade = smooth(((y + 0.15 * length) / (0.25 * length)).clamp(0.0, 1.0)) * smooth(((TIP_AT * length - y) / (0.1 * length) + 1.0).clamp(0.0, 1.0));
    let bridge = if x.abs() < half {
        height * (BRIDGE_ROOT + (1.0 - BRIDGE_ROOT) * u.powf(1.6)) * (1.0 - (x / half).powi(2)).powi(2) * fade
    } else {
        0.0
    };
    let ball = |cx: f64, cy: f64, r: f64, h: f64, power: f64| {
        let r2 = ((x - cx).powi(2) + (y - cy).powi(2)) / (r * r);
        if r2 >= 1.0 { 0.0 } else { h * (1.0 - r2).powf(power) }
    };
    let tip = ball(0.0, TIP_AT * length, TIP_RADIUS * width, height, 0.7);
    let wings = ball(WING.0 * width, WING.1 * length, WING.2 * width, WING.3 * height, 0.8)
        .max(ball(-WING.0 * width, WING.1 * length, WING.2 * width, WING.3 * height, 0.8));
    bridge.max(tip).max(wings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nose_is_tallest_at_its_tip_and_drops_away_below() {
        let (l, w, h) = (0.05, 0.03, 0.02);
        let tip = nose_height(0.0, TIP_AT * l, l, w, h);
        assert!((tip - h).abs() < 1e-12);
        assert!(nose_height(0.0, 0.2 * l, l, w, h) < 0.5 * h);
        assert_eq!(nose_height(0.0, 1.3 * l, l, w, h), 0.0);
        assert_eq!(nose_height(w, 0.5 * l, l, w, h), 0.0);
        // Symmetric across.
        assert_eq!(nose_height(0.01, 0.04, l, w, h), nose_height(-0.01, 0.04, l, w, h));
    }

    #[test]
    fn a_path_runs_through_its_points_in_turn() {
        let pts = [[0.0, 0.0], [1.0, 10.0], [1.0, 30.0]];
        assert_eq!(path_at(&pts, 0.0), [0.0, 0.0]);
        assert_eq!(path_at(&pts, 0.5), [1.0, 10.0]);
        assert_eq!(path_at(&pts, 1.0), [1.0, 30.0]);
        assert_eq!(path_at(&pts, 0.75), [1.0, 20.0]);
    }
}
