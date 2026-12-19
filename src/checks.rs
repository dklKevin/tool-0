//! Checks on the built model: budgets and mesh validity.

use std::collections::{BTreeMap, HashMap};

use glam::DVec3;

use crate::BuiltPart;
use crate::diag::Diagnostic;
use crate::file::{Character, MAX_BONES};

/// glTF and most engines allow at most this many joints per vertex.
pub const MAX_INFLUENCES: usize = 4;
/// A triangle smaller than this, in square metres, counts as degenerate.
const DEGENERATE_AREA: f64 = 1e-12;
/// Height may differ from `meta.target_height_m` by this fraction before a warning.
const HEIGHT_TOLERANCE: f64 = 0.10;
/// A posed model may dip this far below the ground, in metres, before a warning.
const GROUND_TOLERANCE: f64 = 0.005;

/// Totals for the built model.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub parts: usize,
    pub vertices: usize,
    pub tris: usize,
    pub tri_budget: u32,
    pub bones: usize,
    pub bones_max: usize,
    /// Most joints any one vertex follows.
    pub influences: usize,
    pub influences_max: usize,
    pub subdivisions: u32,
    /// How far, in millimetres, `oval` parts' smooth surface may stray from
    /// the true curve; `None` when no part uses `oval`.
    pub tolerance_mm: Option<f64>,
    pub height_m: f64,
    pub target_height_m: f64,
    pub non_manifold_edges: usize,
    pub degenerate_tris: usize,
    /// Baked colour textures (one per used material with a pattern).
    pub textures: usize,
    /// Edge length of each baked texture, in pixels.
    pub texture_size: u32,
    /// Edge length of the shared eye texture, when eyes take it.
    pub eye_texture: Option<u32>,
    /// With `[textures]`: the atlas's texel size in millimetres, and its
    /// charts (all of them, and those box-projected).
    pub texel_mm: Option<f64>,
    pub charts: Option<(usize, usize)>,
    /// Triangles in each lower detail level.
    pub lod_tris: Vec<usize>,
    /// Pose targets solved (mirrored ones count too); 0 when not posed.
    pub pose_targets: usize,
    /// Largest distance from a targeted joint to its target, in metres.
    pub pose_miss_m: f64,
    /// Lowest point of the posed model; the ground is y = 0.
    pub ground_m: f64,
    /// Joints below the bone that carries a rigged face; `None` without a
    /// face rig.
    pub face_bones: Option<usize>,
    /// What bending each joint does to the skin.
    pub bend: crate::bend::Bend,
    /// Built shells (armor) over other parts' skin, mirrors included.
    pub shells: usize,
    /// Rays from outside: for each part (mirror copies by their own name),
    /// its first hits and how many of them land on a back face.
    pub facing: Vec<(String, u32, u32)>,
}

/// Edges not shared by exactly two oppositely wound triangles. On an
/// `open` surface (skin under clothes left out) an edge of one triangle is
/// the rim of such a hole, not a fault.
fn non_manifold_edges(tris: &[[u32; 3]], open: bool) -> usize {
    let mut directed: HashMap<(u32, u32), u32> = HashMap::with_capacity(tris.len() * 3);
    for t in tris {
        for k in 0..3 {
            *directed.entry((t[k], t[(k + 1) % 3])).or_default() += 1;
        }
    }
    let mut bad = 0;
    for (&(a, b), &count) in &directed {
        let back = directed.get(&(b, a)).copied().unwrap_or(0);
        // Count each undirected edge once: from its smaller end, or from the
        // only direction present.
        if (a < b || back == 0) && (count != 1 || back != 1) && !(open && count == 1 && back == 0) {
            bad += 1;
        }
    }
    bad
}

pub fn run(
    ch: &Character,
    parts: &[BuiltPart],
    warnings: &mut Vec<Diagnostic>,
) -> Result<Report, Vec<Diagnostic>> {
    let vertices: usize = parts.iter().map(|p| p.positions.len()).sum();
    let tris: usize = parts.iter().map(|p| p.triangles.len()).sum();
    let influences = parts
        .iter()
        .flat_map(|p| p.influences.iter().map(|i| i.used()))
        .max()
        .unwrap_or(0);

    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut non_manifold = 0;
    let mut degenerate = 0;
    for p in parts {
        for v in &p.positions {
            min_y = min_y.min(v.y);
            max_y = max_y.max(v.y);
        }
        for t in &p.triangles {
            let [a, b, c] = t.map(|i| p.positions[i as usize]);
            if 0.5 * (b - a).cross(c - a).length() < DEGENERATE_AREA {
                degenerate += 1;
            }
        }
    }
    // Check each surface, not the render meshes: UV seams split vertices and
    // a joined mesh is split by material, but neither opens the surface.
    let mut surfaces: BTreeMap<usize, (Vec<[u32; 3]>, bool)> = BTreeMap::new();
    for p in parts {
        let s = surfaces.entry(p.surface).or_default();
        s.0.extend(p.triangles.iter().map(|t| t.map(|i| p.surface_vertex[i as usize])));
        s.1 |= p.open;
    }
    for (tris, open) in surfaces.values() {
        non_manifold += non_manifold_edges(tris, *open);
    }
    let height_m = if max_y >= min_y { max_y - min_y } else { 0.0 };

    // The pose, as a viewer shows it: blend skinning from the bind pose.
    let skin = crate::pose::skinning(&ch.joints, &ch.pose);
    let mut ground_m = f64::INFINITY;
    for p in parts {
        for (v, inf) in p.positions.iter().zip(&p.influences) {
            let mut q = DVec3::ZERO;
            for k in 0..4 {
                if inf.weights[k] > 0.0 {
                    q += skin[inf.joints[k] as usize].transform_point3(*v) * f64::from(inf.weights[k]);
                }
            }
            ground_m = ground_m.min(q.y);
        }
    }
    let ids: Vec<String> = ch.parts.iter().map(|p| p.id.clone()).collect();
    let facing = crate::facing::measure(parts);
    let world = crate::pose::world(&ch.joints, &ch.pose);
    let pose_miss_m = ch
        .targets
        .iter()
        .map(|&(j, target)| world.positions[j].distance(target))
        .fold(0.0, f64::max);

    let report = Report {
        parts: parts.len(),
        vertices,
        tris,
        tri_budget: ch.tri_budget,
        bones: ch.joints.len(),
        bones_max: MAX_BONES,
        influences,
        influences_max: MAX_INFLUENCES,
        subdivisions: ch.subdivisions,
        tolerance_mm: ch.density.map(|d| d.tolerance * 1000.0),
        height_m,
        target_height_m: ch.target_height_m,
        non_manifold_edges: non_manifold,
        degenerate_tris: degenerate,
        textures: ch
            .materials
            .iter()
            .enumerate()
            .filter(|(mi, m)| m.pattern.is_some() && parts.iter().any(|p| p.material == *mi))
            .count(),
        texture_size: crate::surface::TEXTURE_SIZE,
        eye_texture: None,
        texel_mm: None,
        charts: None,
        lod_tris: Vec::new(),
        pose_targets: ch.targets.len(),
        pose_miss_m,
        ground_m,
        face_bones: ch.face.as_ref().map(|f| crate::rig::descendants(&ch.joints, f.head)),
        bend: crate::bend::run(ch, parts),
        facing: facing
            .iter()
            .map(|f| (crate::facing::label_name(&ids, f.label), f.hits, f.back))
            .collect(),
        shells: parts
            .iter()
            .filter(|p| p.covers.is_some())
            .map(|p| p.surface)
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
    };

    let mut errs = Vec::new();
    // A part whose outside faces in: every viewer shows its inside, or
    // nothing where back faces are culled.
    for f in facing.iter().filter(|f| f.fails()) {
        let part = crate::facing::part_of(f.label);
        errs.push(Diagnostic::new(
            "inside_out",
            format!("parts[{part}]"),
            format!(
                "`{}` faces inward: {:.0}% of rays from outside ({} of {}) hit the back of its faces",
                crate::facing::label_name(&ids, f.label),
                100.0 * f.back_share(),
                f.back,
                f.hits
            ),
            "tool-0 built it inside out: this is a tool-0 bug, so report it with the character file",
        ));
    }
    if tris > ch.tri_budget as usize {
        // Every subdivision level multiplies the triangle count by 4.
        let fits = (1..ch.subdivisions)
            .rev()
            .map(|level| (level, tris >> (2 * (ch.subdivisions - level))))
            .find(|&(_, t)| t <= ch.tri_budget as usize);
        // Raising the budget helps only while the count is under the cap.
        let cap = crate::file::MAX_TRI_BUDGET as usize;
        let raise = if tris <= cap {
            format!("raise meta.tri_budget to at least {tris}, or ")
        } else {
            format!("that is over the cap of {cap}, so ")
        };
        let fix = match fits {
            _ if ch.density.is_some() => {
                format!("tool-0 built the oval parts as coarsely as it can; {raise}use fewer or smaller parts")
            }
            Some((level, t)) => format!("{raise}set meta.subdivisions = {level} ({t} triangles)"),
            None => format!("{raise}use fewer sections or sides"),
        };
        errs.push(Diagnostic::new(
            "over_budget",
            "meta.tri_budget",
            format!("{tris} triangles is over the budget of {}", ch.tri_budget),
            fix,
        ));
    }
    if influences > MAX_INFLUENCES {
        errs.push(Diagnostic::new(
            "over_budget",
            "parts",
            format!("a vertex follows {influences} joints; the limit is {MAX_INFLUENCES}"),
            "this is a tool-0 bug; report it with the character file",
        ));
    }
    if non_manifold > 0 || degenerate > 0 {
        warnings.push(Diagnostic::new(
            "mesh_invalid",
            "parts",
            format!("{non_manifold} non-manifold edges and {degenerate} degenerate triangles"),
            "make every section scale clearly larger than zero",
        ));
    }
    if !ch.targets.is_empty() && ground_m < -GROUND_TOLERANCE {
        warnings.push(Diagnostic::new(
            "below_ground",
            "pose",
            format!(
                "the posed model reaches {} m below the ground (y = 0)",
                crate::toon::num(-ground_m)
            ),
            format!(
                "raise the targets of the limbs that touch the ground by {} m, or lift the joints they hang from",
                crate::toon::num(-ground_m)
            ),
        ));
    }
    let off = (height_m - ch.target_height_m).abs() / ch.target_height_m;
    if off > HEIGHT_TOLERANCE {
        warnings.push(Diagnostic::new(
            "height_mismatch",
            "meta.target_height_m",
            format!(
                "the model is {} m tall but the target is {} m",
                crate::toon::num(height_m),
                crate::toon::num(ch.target_height_m)
            ),
            format!(
                "scale joint positions and section scales by {}, or set target_height_m = {}",
                crate::toon::num(ch.target_height_m / height_m.max(1e-9)),
                crate::toon::num(height_m)
            ),
        ));
    }

    if errs.is_empty() { Ok(report) } else { Err(errs) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_tetrahedron_is_manifold() {
        let tris = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
        assert_eq!(non_manifold_edges(&tris, false), 0);
    }

    #[test]
    fn open_or_doubled_edges_are_counted() {
        assert_eq!(non_manifold_edges(&[[0, 1, 2]], false), 3);
        assert_eq!(non_manifold_edges(&[[0, 1, 2]], true), 0);
        let doubled = [[0, 1, 2], [0, 1, 3], [1, 0, 4]];
        assert!(non_manifold_edges(&doubled, false) > 0);
    }
}
