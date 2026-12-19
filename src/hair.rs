//! Hair chunks: a `curve_array` of flat, tapering locks rooted along a
//! curve on a sweep's surface.
//!
//! Each chunk starts just under the surface, so its root never shows a gap,
//! and leaves it along the surface in its direction: down the host (toward
//! its first section), turned round it by `swing` degrees. From there it
//! drapes: each step bends a little toward world down, as hair falls, but
//! never closer to the host than `lift`, so it lies over a rounded head and
//! hangs straight past it. It is flat across, square to its own path and to
//! the surface it leaves, and narrows to a point.

use glam::DVec3;

use crate::file::{Part, Poly, Section};
use crate::geometry::{Spine, phi_of, surface_at, surface_normal};

/// Steps along a chunk.
pub const STEPS: usize = 10;
/// How far each step turns toward world down, as a share of the step.
const GRAVITY: f64 = 0.18;
/// A chunk's cross-sections: fraction along it and size against its width
/// and thickness. It ends in a point from the last one.
const SECTIONS: [(f64, f64, f64); 4] = [(0.0, 0.55, 0.6), (0.12, 1.0, 1.0), (0.5, 0.9, 1.0), (0.78, 0.55, 0.75)];
/// Rings between the sections, so a chunk keeps the curve of its path.
pub const RINGS: [f64; 3] = [0.06, 0.3, 0.62];
/// Corners round a chunk; 4 on a coarse array and 8 on a fine one.
pub const SIDES: usize = 6;

/// Corners round each chunk of an array of `detail`.
pub fn sides(detail: f64) -> usize {
    if detail < 0.8 {
        4
    } else if detail > 1.3 {
        8
    } else {
        SIDES
    }
}

/// One chunk's root and shape.
#[derive(Debug, Clone, Copy)]
pub struct Chunk {
    /// Where it grows: section `t` along the host and angle round it.
    pub t: f64,
    pub angle_deg: f64,
    /// Length, half-width at its fullest and half-thickness, in metres.
    pub length: f64,
    pub width: f64,
    pub thickness: f64,
    /// Least gap between the chunk's middle and the host's surface.
    pub lift: f64,
    /// Turn round the host from straight down it, in degrees.
    pub swing_deg: f64,
}

/// A point `lift` out from the host's smooth surface at `t`, `phi`: the
/// cage surface drawn in as subdivision draws an oval ring at its corners.
pub(crate) fn above(host: &Part, spine: &Spine, t: f64, phi: f64, lift: f64) -> DVec3 {
    let sides = host.sections[0].poly.sides();
    let shrink = (2.0 + (2.0 * std::f64::consts::PI / sides as f64).cos()) / 3.0;
    let centre = spine.frame(t).centre;
    let p = centre + (surface_at(host, spine, t, phi) - centre) * shrink;
    p + surface_normal(host, spine, t, phi) * lift
}

/// The spine of a chunk, and the direction across it at its root (flat
/// side along the surface).
pub fn path(host: &Part, chunk: &Chunk) -> (Vec<DVec3>, DVec3) {
    let spine = Spine::new(&host.spine);
    let total = spine.total();
    let first = host.sections[0].t;
    let last = host.sections[host.sections.len() - 1].t;
    let t = chunk.t.clamp(first, last);
    let phi = phi_of(host, &spine, t, chunk.angle_deg);
    let normal = surface_normal(host, &spine, t, phi);
    // The way it leaves: down the host, turned round it by the swing.
    let h = 1e-3;
    let down = above(host, &spine, (t - h).max(first), phi, 0.0) - above(host, &spine, (t + h).min(last), phi, 0.0);
    let round = above(host, &spine, t, phi + h, 0.0) - above(host, &spine, t, phi - h, 0.0);
    let (s, c) = chunk.swing_deg.to_radians().sin_cos();
    let mut dir = (down.normalize_or(DVec3::NEG_Y) * c + round.normalize_or(DVec3::X) * s).normalize_or(DVec3::NEG_Y);
    dir = (dir - normal * dir.dot(normal)).normalize_or(DVec3::NEG_Y);
    let across = dir.cross(normal).normalize_or(DVec3::X);
    // The root sits under the surface by its thickness, so it never floats.
    let mut points = vec![above(host, &spine, t, phi, -chunk.thickness)];
    let mut p = above(host, &spine, t, phi, chunk.lift);
    points.push(p);
    let step = chunk.length / STEPS as f64;
    for _ in 1..STEPS {
        dir = (dir + DVec3::NEG_Y * GRAVITY).normalize();
        let mut q = p + dir * step;
        // Not closer to the host than the lift.
        let tq = spine.nearest(q).clamp(first, last);
        let f = spine.frame(tq);
        let o = q - f.centre;
        let radial = o - f.tangent * o.dot(f.tangent);
        if radial.length() > 1e-9 {
            let a = (radial.dot(spine.direction(&f, 90.0))).atan2(radial.dot(spine.direction(&f, 0.0)));
            let phi_q = phi_of(host, &spine, tq, a.to_degrees());
            let floor = above(host, &spine, tq, phi_q, chunk.lift) - f.centre;
            let floor_r = floor - f.tangent * floor.dot(f.tangent);
            if radial.length() < floor_r.length() && tq > first + 1e-6 && tq < last - 1e-6 {
                q += radial.normalize() * (floor_r.length() - radial.length());
            }
        }
        dir = (q - p).normalize_or(dir);
        p = q;
        points.push(p);
        let _ = total;
    }
    (points, across)
}

/// The sections of a chunk.
pub fn sections(chunk: &Chunk, sides: usize) -> Vec<Section> {
    SECTIONS
        .iter()
        .map(|&(t, w, th)| Section {
            t,
            poly: Poly::Oval(sides),
            scale: [chunk.width * w, chunk.thickness * th],
            crease: 0.0,
            profile: Default::default(),
        })
        .collect()
}
