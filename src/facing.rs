//! Which way each part faces: rays from outside the character, from a
//! fixed set of directions on a fixed grid, and for each part the share of
//! its first hits that land on a back face. A part built inside out shows
//! its back faces to every ray; a correct one shows almost none (a ray can
//! slip under the open edge of a one-sided cover and see its inside).
//!
//! A cover is counted apart over each part of the skin under it, so a
//! sleeve turned inside out over one arm stands out from the rest of a
//! shirt.

use glam::DVec3;

use crate::BuiltPart;
use crate::bvh::Bvh;

/// Marks a triangle's part label as the mirror copy of the part.
pub const MIRRORED: u32 = 1 << 31;
/// A label's own part is its low 16 bits; above them, for a cover, the
/// part of the skin under it, plus one (0 for none), with
/// [`REGION_MIRRORED`] for that part's mirror copy.
const PART_BITS: u32 = 0xFFFF;
const REGION_SHIFT: u32 = 16;
const REGION_BITS: u32 = 0x3FFF;
pub const REGION_MIRRORED: u32 = 1 << 30;
/// Rays are this share of the character's height apart.
const SPACING: f64 = 1.0 / 200.0;
/// A part fails when more than this share of its first hits are back
/// faces: correct parts stay under a few hundredths (rays under a cover's
/// open edge), parts built inside out are far over it.
pub const MAX_BACK_SHARE: f64 = 0.10;
/// ... and at least this many of them are.
pub const MIN_BACK_HITS: u32 = 16;

/// The label of a cover's triangle that lies over skin labelled `skin`.
pub fn over(cover: u32, skin: u32) -> u32 {
    let region = ((skin & PART_BITS) + 1) & REGION_BITS;
    cover | (region << REGION_SHIFT) | if skin & MIRRORED != 0 { REGION_MIRRORED } else { 0 }
}

/// A label as its mirror copy's: both its part and the skin under it swap
/// sides.
pub fn mirrored(label: u32) -> u32 {
    let region = (label >> REGION_SHIFT) & REGION_BITS != 0;
    label ^ MIRRORED ^ if region { REGION_MIRRORED } else { 0 }
}

/// The character part a label belongs to.
pub fn part_of(label: u32) -> usize {
    (label & PART_BITS) as usize
}

/// First hits on one part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartFacing {
    /// Index into the character's parts, with [`MIRRORED`] for a mirror
    /// copy.
    pub label: u32,
    pub hits: u32,
    pub back: u32,
}

impl PartFacing {
    pub fn back_share(&self) -> f64 {
        if self.hits == 0 { 0.0 } else { f64::from(self.back) / f64::from(self.hits) }
    }

    pub fn fails(&self) -> bool {
        self.back >= MIN_BACK_HITS && self.back_share() > MAX_BACK_SHARE
    }
}

/// The 26 directions to a cube's faces, edges and corners.
fn directions() -> Vec<DVec3> {
    let mut out = Vec::with_capacity(26);
    for x in -1i32..=1 {
        for y in -1i32..=1 {
            for z in -1i32..=1 {
                if (x, y, z) != (0, 0, 0) {
                    out.push(DVec3::new(f64::from(x), f64::from(y), f64::from(z)).normalize());
                }
            }
        }
    }
    out
}

/// First hits per part label, in label order.
pub fn measure(parts: &[BuiltPart]) -> Vec<PartFacing> {
    let mut tris = Vec::new();
    let mut labels = Vec::new();
    let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    for p in parts {
        for (k, t) in p.triangles.iter().enumerate() {
            let tri = t.map(|i| p.positions[i as usize]);
            for v in tri {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            tris.push(tri);
            labels.push(p.tri_part.get(k).copied().unwrap_or(u32::MAX));
        }
    }
    if tris.is_empty() {
        return Vec::new();
    }
    let normals: Vec<DVec3> = tris.iter().map(|t| (t[1] - t[0]).cross(t[2] - t[0])).collect();
    let bvh = Bvh::new(tris);
    let height = (hi.y - lo.y).max((hi - lo).max_element()).max(1e-6);
    let step = SPACING * height;
    let corners: Vec<DVec3> = (0..8)
        .map(|k| DVec3::new([lo.x, hi.x][k & 1], [lo.y, hi.y][(k >> 1) & 1], [lo.z, hi.z][(k >> 2) & 1]))
        .collect();
    let mut counts: std::collections::BTreeMap<u32, (u32, u32)> = std::collections::BTreeMap::new();
    for d in directions() {
        let u = d.cross(if d.y.abs() < 0.9 { DVec3::Y } else { DVec3::X }).normalize();
        let v = d.cross(u);
        let range = |axis: DVec3| {
            corners
                .iter()
                .map(|c| c.dot(axis))
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)))
        };
        let ((u0, u1), (v0, v1), (d0, d1)) = (range(u), range(v), range(d));
        let (nu, nv) = (((u1 - u0) / step).ceil() as usize, ((v1 - v0) / step).ceil() as usize);
        let reach = d1 - d0 + 2.0 * step;
        for i in 0..nu {
            for j in 0..nv {
                let o = u * (u0 + (i as f64 + 0.5) * step) + v * (v0 + (j as f64 + 0.5) * step) + d * (d0 - step);
                let Some(hit) = bvh.nearest(o, d, reach) else { continue };
                let e = counts.entry(labels[hit.tri as usize]).or_default();
                e.0 += 1;
                if normals[hit.tri as usize].dot(d) > 0.0 {
                    e.1 += 1;
                }
            }
        }
    }
    counts
        .into_iter()
        .map(|(label, (hits, back))| PartFacing { label, hits, back })
        .collect()
}

/// A label's name: the part's id, or its mirror's; for a cover, with the
/// part of the skin under it.
pub fn label_name(ids: &[String], label: u32) -> String {
    let name = |part: usize, mirror: bool| {
        let id = &ids[part];
        if !mirror {
            id.clone()
        } else if let Some(base) = id.strip_suffix("_l") {
            format!("{base}_r")
        } else {
            format!("{id} (mirror)")
        }
    };
    if label == u32::MAX || part_of(label) >= ids.len() {
        return "unlabelled triangles".to_string();
    }
    let own = name(part_of(label), label & MIRRORED != 0);
    match (label >> REGION_SHIFT) & REGION_BITS {
        0 => own,
        r if (r as usize) <= ids.len() => format!("{own} over {}", name(r as usize - 1, label & REGION_MIRRORED != 0)),
        _ => own,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A closed box, wound outward, or inward when `flip`.
    fn cube(flip: bool, label: u32) -> BuiltPart {
        let positions: Vec<DVec3> = (0..8)
            .map(|k| DVec3::new((k & 1) as f64, ((k >> 1) & 1) as f64, ((k >> 2) & 1) as f64))
            .collect();
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let mut triangles = Vec::new();
        for q in quads {
            let (a, b) = ([q[0], q[1], q[2]], [q[0], q[2], q[3]]);
            for t in [a, b] {
                triangles.push(if flip { [t[0], t[2], t[1]] } else { t });
            }
        }
        BuiltPart {
            tri_part: vec![label; triangles.len()],
            positions,
            triangles,
            ..Default::default()
        }
    }

    #[test]
    fn a_box_wound_inward_shows_only_back_faces() {
        let out = measure(&[cube(false, 0)]);
        assert_eq!(out.len(), 1);
        assert!(out[0].hits > 1000 && out[0].back == 0 && !out[0].fails(), "{out:?}");
        let inside_out = measure(&[cube(true, 3)]);
        assert_eq!(inside_out[0].label, 3);
        assert_eq!(inside_out[0].back, inside_out[0].hits);
        assert!(inside_out[0].fails());
    }

    #[test]
    fn mirror_labels_name_the_other_side() {
        let ids = vec!["arm_l".to_string(), "body".to_string(), "shirt".to_string()];
        assert_eq!(label_name(&ids, 0), "arm_l");
        assert_eq!(label_name(&ids, MIRRORED), "arm_r");
        assert_eq!(label_name(&ids, 1 | MIRRORED), "body (mirror)");
        let sleeve = over(2, MIRRORED);
        assert_eq!(part_of(sleeve), 2);
        assert_eq!(label_name(&ids, sleeve), "shirt over arm_r");
        assert_eq!(label_name(&ids, mirrored(sleeve)), "shirt (mirror) over arm_l");
        assert_eq!(label_name(&ids, over(2, 1)), "shirt over body");
    }
}
