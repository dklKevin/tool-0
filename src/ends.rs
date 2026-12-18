//! How a sweep's last end is closed: a flat cap, a sharp point, a claw of
//! two hooked points, or a paw of digits.
//!
//! Each works on the sweep's last ring, whose corners run counter-clockwise
//! seen from beyond the end, and adds faces that keep that winding.

use std::f64::consts::PI;

use glam::{DQuat, DVec2, DVec3};

use crate::file::{Claw, End, Paw};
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
        End::Point => point(b, ring, spine, t_last),
        End::Claw(claw) => hooks(b, ring, &claw, spine, t_last),
        End::Paw(paw) => digits(b, ring, &paw, spine, t_last, scale),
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
