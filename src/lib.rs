//! tool-0: compiles a text character file into a rigged, skinned GLB.
//!
//! The mesh is built around the skeleton, so the rig is correct by
//! construction: parse and validate the file, build each part's cage,
//! subdivide to the smooth limit surface, bind, check, and export.
//!
//! The library does no file or console I/O, so it can also build to WebAssembly.

pub mod bend;
pub mod checks;
pub mod diag;
pub mod ends;
pub mod export;
pub mod file;
pub mod geometry;
pub mod hub;
pub mod mesh;
pub mod pose;
pub mod skin;
pub mod soft;
pub mod surface;
pub mod toon;

use std::collections::{BTreeMap, HashMap};

use glam::{DVec2, DVec3};

use crate::checks::Report;
use crate::diag::Diagnostic;
use crate::file::{BindMode, Character, Part};
use crate::geometry::Spine;
use crate::mesh::HalfEdgeMesh;
use crate::skin::Influence;

/// One part after building: a smooth triangle mesh with UVs and skin weights.
///
/// Vertices are split where UVs meet at a seam; the copies share position,
/// normal and weights, and `surface_vertex` maps each back to the one
/// surface vertex they came from.
#[derive(Debug, Clone, Default)]
pub struct BuiltPart {
    pub positions: Vec<DVec3>,
    pub normals: Vec<DVec3>,
    pub uvs: Vec<DVec2>,
    pub influences: Vec<Influence>,
    pub triangles: Vec<[u32; 3]>,
    pub surface_vertex: Vec<u32>,
    pub material: usize,
    /// Which surface this came from. Parts split by material from one
    /// joined mesh share it, and `surface_vertex` numbers its vertices.
    pub surface: usize,
}

/// A successful compile: the GLB bytes, totals, and any warnings.
#[derive(Debug, Clone)]
pub struct Build {
    pub name: String,
    /// Every joint's id, in skin order.
    pub joint_ids: Vec<String>,
    pub glb: Vec<u8>,
    pub report: Report,
    pub warnings: Vec<Diagnostic>,
}

/// Compiles character-file text into a GLB.
///
/// The same text always gives the same bytes.
pub fn compile(source: &str) -> Result<Build, Vec<Diagnostic>> {
    let (ch, mut warnings) = file::parse(source)?;
    let mut built = Vec::with_capacity(ch.parts.len());
    let mut surface = 0;
    for (i, part) in ch.parts.iter().enumerate() {
        if part.join.is_some() {
            // Built with the part it joins.
            continue;
        }
        if ch.parts.iter().any(|q| q.join == Some(i)) {
            for mut b in build_hub(&ch, i)? {
                b.surface = surface;
                built.push(b);
            }
            surface += 1;
            continue;
        }
        let mut b = build_part(&ch, i, part)?;
        b.surface = surface;
        surface += 1;
        if part.mirror {
            let mut m = mirror_part(&b, &ch.mirror_of);
            m.surface = surface;
            surface += 1;
            built.push(b);
            built.push(m);
        } else {
            built.push(b);
        }
    }
    let report = checks::run(&ch, &built, &mut warnings)?;
    let glb = export::glb(&ch, &built);
    Ok(Build {
        name: ch.name.clone(),
        joint_ids: ch.joints.iter().map(|j| j.id.clone()).collect(),
        glb,
        report,
        warnings,
    })
}

fn build_part(ch: &Character, index: usize, part: &Part) -> Result<BuiltPart, Vec<Diagnostic>> {
    let internal = |e: mesh::MeshError| {
        vec![Diagnostic::new(
            "internal",
            format!("parts[{index}]"),
            format!("tool-0 built an invalid mesh: {e}"),
            "this is a tool-0 bug; report it with the character file",
        )]
    };
    let cage = match &part.sheet {
        Some(sheet) => geometry::sheet(sheet, &ch.parts[sheet.host]),
        None => geometry::sweep(part),
    };
    let mut mesh = HalfEdgeMesh::from_polygons(cage.positions, &cage.faces).map_err(internal)?;
    for &(a, b, sharpness) in &cage.creases {
        if !mesh.set_crease(a, b, sharpness) {
            return Err(internal(mesh::MeshError::BadIndex { face: 0, vertex: a }));
        }
    }
    let mut uvs = cage.corner_uvs;
    // Distance along the spine, carried through subdivision like a position.
    let mut spine: Vec<DVec3> = cage.spine_s.iter().map(|&s| DVec3::new(s, 0.0, 0.0)).collect();
    for _ in 0..ch.subdivisions {
        uvs = mesh.subdivide_corners(&uvs);
        spine = mesh.subdivide_values(&spine);
        mesh = mesh.subdivide();
    }
    let limit = mesh.limit().map_err(internal)?;
    let surface_influences = match part.bind {
        BindMode::Rigid => skin::rigid(part.joints[0], limit.positions.len()),
        BindMode::Chain | BindMode::Segments | BindMode::Smooth => {
            let s: Vec<f64> = mesh.limit_values(&spine).map_err(internal)?.iter().map(|v| v.x).collect();
            let stretches = Stretches::new(
                part,
                part.joints.clone(),
                part.bones.clone(),
                geometry::joint_distances(part, &ch.joints),
            );
            let stations = twist_stations(ch);
            let built: Vec<Influence> = s.iter().map(|&s| stretches.weights(part.bind, s, &stations)).collect();
            if part.bind == BindMode::Smooth {
                let total = Spine::new(&part.spine).total();
                let reach: Vec<f64> = s.iter().map(|&s| reach(part, s / total)).collect();
                let all = vec![true; built.len()];
                soft::soften(&limit.positions, &mesh.vertex_rings(), &built, &all, &reach)
            } else {
                built
            }
        }
    };

    // One render vertex per (surface vertex, UV) pair, in order of first use.
    let mut out = BuiltPart {
        material: part.material,
        ..Default::default()
    };
    let mut index: HashMap<(u32, u64, u64), u32> = HashMap::new();
    for corners in mesh.triangle_corners(&limit.positions) {
        let mut tri = [0u32; 3];
        for (slot, h) in tri.iter_mut().zip(corners) {
            let v = mesh.corner_vertex(h);
            let uv = uvs[h as usize];
            *slot = *index.entry((v, uv.x.to_bits(), uv.y.to_bits())).or_insert_with(|| {
                let vi = v as usize;
                out.positions.push(limit.positions[vi]);
                out.normals.push(limit.normals[vi]);
                out.uvs.push(uv);
                out.influences.push(surface_influences[vi]);
                out.surface_vertex.push(v);
                (out.positions.len() - 1) as u32
            });
        }
        out.triangles.push(tri);
    }
    Ok(out)
}

/// Render vertices by (surface vertex, UV bits).
type VertexIndex = HashMap<(u32, u64, u64), u32>;

/// How far a smooth-bound vertex's weights are averaged: [`soft::REACH`]
/// times the sweep's thickness (mean half-width) at spine position `t`.
fn reach(part: &Part, t: f64) -> f64 {
    let [sx, sy] = geometry::scale_at(part, t);
    soft::REACH * 0.5 * (sx + sy)
}

/// For each joint, its twist bones in order along its bone.
fn twist_stations(ch: &Character) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new(); ch.joints.len()];
    for t in &ch.twists {
        out[t.on].push(t.joint);
    }
    out
}

/// How a sweep's stretches bind: its joints (mirrored for a mirror copy),
/// the joint that moves each stretch, each joint's distance along the
/// spine, and the bend zones of a `segments` binding. A paw adds a stretch
/// past the end, moved by the end joint and as long as its digits on
/// average, so the digits follow that joint.
struct Stretches {
    joints: Vec<usize>,
    bones: Vec<usize>,
    distances: Vec<f64>,
    gaps: Vec<f64>,
}

impl Stretches {
    fn new(part: &Part, mut joints: Vec<usize>, mut bones: Vec<usize>, mut distances: Vec<f64>) -> Self {
        let mut gaps = if part.bind == BindMode::Segments {
            geometry::segment_gaps(part, &distances)
        } else {
            Vec::new()
        };
        if let file::End::Paw(paw) = part.end
            && joints.len() >= 2
        {
            let n = distances.len();
            let end = joints[n - 1];
            let reach = paw.reach();
            if part.bind == BindMode::Segments {
                let [sx, sy] = geometry::scale_at(part, 1.0);
                gaps[n - 1] = sx.max(sy).min(0.25 * (distances[n - 1] - distances[n - 2]).min(reach));
                gaps.push(0.0);
            }
            distances.push(distances[n - 1] + reach);
            bones.push(end);
            joints.push(end);
        }
        Stretches {
            joints,
            bones,
            distances,
            gaps,
        }
    }

    /// Weights at distance `s` along the spine. `stations` gives each
    /// joint's twist bones.
    fn weights(&self, bind: BindMode, s: f64, stations: &[Vec<usize>]) -> Influence {
        let w = match bind {
            BindMode::Rigid => return skin::rigid(self.joints[0], 1)[0],
            BindMode::Chain | BindMode::Smooth => skin::chain(&self.bones, &self.distances, &[s])[0],
            BindMode::Segments => skin::segments(&self.bones, &self.distances, &self.gaps, &[s])[0],
        };
        let layout = skin::TwistLayout {
            joints: &self.joints,
            bones: &self.bones,
            distances: &self.distances,
            stations,
        };
        if layout.any() { layout.spread(w, s) } else { w }
    }
}

/// How one sweep of a joined mesh binds.
struct Owner {
    /// Index into the character's parts.
    part: usize,
    stretches: Stretches,
    bind: BindMode,
    material: usize,
    /// Length of its spine, in metres.
    total: f64,
}

impl Owner {
    fn new(ch: &Character, part: usize, joints: Vec<usize>, bones: Vec<usize>) -> Self {
        let p = &ch.parts[part];
        let spine = Spine::new(&p.spine);
        Owner {
            part,
            stretches: Stretches::new(p, joints, bones, spine.distances().to_vec()),
            bind: p.bind,
            material: p.material,
            total: spine.total(),
        }
    }

    fn weights(&self, s: f64, stations: &[Vec<usize>]) -> Influence {
        self.stretches.weights(self.bind, s, stations)
    }
}

/// Builds a sweep and every sweep joined to it as one smooth surface, split
/// into one part per material.
///
/// Weights: each vertex of the cage belongs to the sweep that built it.
/// That share, and the share times the vertex's distance along its sweep's
/// spine, are carried through subdivision for every sweep. On the limit
/// surface a vertex mixes each sweep's weights at its own distance by its
/// share, so a joined limb blends into the body across the fillet and is
/// exactly its own binding elsewhere.
fn build_hub(ch: &Character, host: usize) -> Result<Vec<BuiltPart>, Vec<Diagnostic>> {
    let internal = |e: mesh::MeshError| {
        vec![Diagnostic::new(
            "internal",
            format!("parts[{host}]"),
            format!("tool-0 built an invalid joined mesh: {e}"),
            "this is a tool-0 bug; report it with the character file",
        )]
    };
    let paths: Vec<String> = (0..ch.parts.len()).map(|i| format!("parts[{i}]")).collect();
    let plan = hub::plan(&ch.parts, &ch.joints, &ch.mirror_of, host, &paths)?;
    let cage = hub::build(&plan, &ch.parts);
    let host_part = &ch.parts[host];
    let owners: Vec<Owner> = std::iter::once(Owner::new(ch, host, host_part.joints.clone(), host_part.bones.clone()))
        .chain(plan.ports.iter().map(|p| Owner::new(ch, p.part, p.joints.clone(), p.bones.clone())))
        .collect();

    let mut mesh = HalfEdgeMesh::from_polygons(cage.positions, &cage.faces).map_err(internal)?;
    for &(a, b, sharpness) in &cage.creases {
        if !mesh.set_crease(a, b, sharpness) {
            return Err(internal(mesh::MeshError::BadIndex { face: 0, vertex: a }));
        }
    }
    let mut uvs = cage.corner_uvs;
    let mut face_owner = cage.face_owner;
    let mut shares: Vec<Vec<DVec3>> = (0..owners.len())
        .map(|o| {
            cage.owner
                .iter()
                .zip(&cage.spine_s)
                .map(|(&w, &s)| if w as usize == o { DVec3::new(1.0, s, 0.0) } else { DVec3::ZERO })
                .collect()
        })
        .collect();
    for _ in 0..ch.subdivisions {
        uvs = mesh.subdivide_corners(&uvs);
        face_owner = mesh.subdivide_faces(&face_owner);
        for c in shares.iter_mut() {
            *c = mesh.subdivide_values(c);
        }
        mesh = mesh.subdivide();
    }
    let limit = mesh.limit().map_err(internal)?;
    let shares: Vec<Vec<DVec3>> = shares
        .iter()
        .map(|c| mesh.limit_values(c))
        .collect::<Result<_, _>>()
        .map_err(internal)?;
    let stations = twist_stations(ch);
    let mut influences: Vec<Influence> = (0..limit.positions.len())
        .map(|v| {
            let parts: Vec<(f64, Influence)> = owners
                .iter()
                .zip(&shares)
                .filter(|(_, c)| c[v].x > 1e-9)
                .map(|(o, c)| (c[v].x, o.weights(c[v].y / c[v].x, &stations)))
                .collect();
            skin::mix(&parts)
        })
        .collect();
    // Smooth-bound sweeps soften their part of the surface, each vertex as
    // far as the sweeps it belongs to are thick there.
    if owners.iter().any(|o| o.bind == BindMode::Smooth) {
        let mut smooth = Vec::with_capacity(influences.len());
        let mut reaches = Vec::with_capacity(influences.len());
        for v in 0..influences.len() {
            let (mut total, mut soft_share, mut r) = (0.0, 0.0, 0.0);
            for (o, c) in owners.iter().zip(&shares) {
                let share = c[v].x;
                if share <= 1e-9 {
                    continue;
                }
                total += share;
                if o.bind == BindMode::Smooth {
                    soft_share += share;
                }
                r += share * reach(&ch.parts[o.part], c[v].y / share / o.total);
            }
            smooth.push(soft_share > 0.5 * total);
            reaches.push(if total > 0.0 { r / total } else { 0.0 });
        }
        influences = soft::soften(&limit.positions, &mesh.vertex_rings(), &influences, &smooth, &reaches);
    }

    // One part per material; after subdivision every face is a quad, so
    // triangles come two per face.
    let mut out: BTreeMap<usize, (BuiltPart, VertexIndex)> = BTreeMap::new();
    for (k, corners) in mesh.triangle_corners(&limit.positions).into_iter().enumerate() {
        let material = owners[face_owner[k / 2] as usize].material;
        let (part, index) = out.entry(material).or_insert_with(|| {
            (
                BuiltPart {
                    material,
                    ..Default::default()
                },
                HashMap::new(),
            )
        });
        let mut tri = [0u32; 3];
        for (slot, h) in tri.iter_mut().zip(corners) {
            let v = mesh.corner_vertex(h);
            let uv = uvs[h as usize];
            *slot = *index.entry((v, uv.x.to_bits(), uv.y.to_bits())).or_insert_with(|| {
                let vi = v as usize;
                part.positions.push(limit.positions[vi]);
                part.normals.push(limit.normals[vi]);
                part.uvs.push(uv);
                part.influences.push(influences[vi]);
                part.surface_vertex.push(v);
                (part.positions.len() - 1) as u32
            });
        }
        part.triangles.push(tri);
    }
    Ok(out.into_values().map(|(p, _)| p).collect())
}

/// The mirror image of a built part across x = 0, bound to the mirrored
/// joints. Winding is reversed so its faces still point outward.
fn mirror_part(part: &BuiltPart, mirror_of: &[usize]) -> BuiltPart {
    let flip = |v: &DVec3| DVec3::new(-v.x, v.y, v.z);
    BuiltPart {
        positions: part.positions.iter().map(flip).collect(),
        normals: part.normals.iter().map(flip).collect(),
        uvs: part.uvs.clone(),
        influences: part
            .influences
            .iter()
            .map(|i| Influence {
                joints: i.joints.map(|j| mirror_of[j as usize] as u8),
                weights: i.weights,
            })
            .collect(),
        triangles: part.triangles.iter().map(|&[a, b, c]| [a, c, b]).collect(),
        surface_vertex: part.surface_vertex.clone(),
        material: part.material,
        surface: part.surface,
    }
}

/// Character files shared by unit tests.
#[cfg(test)]
pub(crate) mod fixtures {
    /// One sweep from a tail's tip through the hips to the chest, a springy
    /// tail, and a mirrored arm with two twist bones.
    pub const TWIG: &str = r##"
[meta]
name = "twig"
target_height_m = 0.2
tri_budget = 20000
subdivisions = 1

[[skeleton.joints]]
id = "hips"
parent = "root"
pos = [0, 0.1, 0]

[[skeleton.joints]]
id = "tail"
parent = "hips"
pos = [0, 0, -0.2]
spring = { stiffness = 0.5 }

[[skeleton.joints]]
id = "tip"
parent = "tail"
pos = [0, 0, -0.2]

[[skeleton.joints]]
id = "chest"
parent = "hips"
pos = [0, 0, 0.2]

[[skeleton.joints]]
id = "elbow_l"
parent = "chest"
pos = [0.1, 0, 0]
mirror_x = true
twist = 2

[[skeleton.joints]]
id = "wrist_l"
parent = "elbow_l"
pos = [0.3, 0, 0]

[[parts]]
id = "body"
kind = "sweep"
joints = ["tip", "tail", "hips", "chest"]
bind = "chain"
material = "skin"
sections = [
  { t = 0.0, poly = "oval_8", scale = [0.02, 0.02] },
  { t = 1.0, poly = "oval_8", scale = [0.05, 0.05] },
]

[[parts]]
id = "arm_l"
kind = "sweep"
joints = ["elbow_l", "wrist_l"]
bind = "chain"
material = "skin"
mirror_x = true
sections = [
  { t = 0.0, poly = "oval_8", scale = [0.02, 0.02] },
  { t = 1.0, poly = "oval_8", scale = [0.02, 0.02] },
]

[materials.skin]
base = "#5E9E4A"
"##;

    /// A body along +Z with a mirrored pair of segmented, clawed legs joined
    /// to its sides at z = 0, where it is 0.3 wide and 0.24 deep.
    pub const BUG: &str = r##"
[meta]
name = "bug"
target_height_m = 0.4
tri_budget = 20000
subdivisions = 1

[[skeleton.joints]]
id = "body"
parent = "root"
pos = [0, 0.3, -0.4]

[[skeleton.joints]]
id = "front"
parent = "body"
pos = [0, 0, 0.8]

[[skeleton.joints]]
id = "hip_l"
parent = "body"
pos = [0.1, 0, 0.4]
mirror_x = true

[[skeleton.joints]]
id = "knee_l"
parent = "hip_l"
pos = [0.25, 0, 0]

[[skeleton.joints]]
id = "foot_l"
parent = "knee_l"
pos = [0.05, -0.25, 0]

[[parts]]
id = "body"
kind = "sweep"
joints = ["body", "front"]
bind = "rigid"
material = "shell"
sections = [
  { t = 0.0, poly = "oval_16", scale = [0.05, 0.05] },
  { t = 0.2, poly = "oval_16", scale = [0.15, 0.12] },
  { t = 0.8, poly = "oval_16", scale = [0.15, 0.12] },
  { t = 1.0, poly = "oval_16", scale = [0.05, 0.05] },
]

[[parts]]
id = "leg_l"
kind = "sweep"
joints = ["hip_l", "knee_l", "foot_l"]
bind = "segments"
material = "leg"
join = "body"
mirror_x = true
claw = { length = 0.05 }
sections = [
  { t = 0.0, poly = "oval_8", scale = [0.04, 0.04] },
  { t = 1.0, poly = "oval_8", scale = [0.025, 0.025] },
]

[materials.shell]
base = "#4A2418"

[materials.leg]
base = "#2B1710"
"##;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paw_digits_follow_the_end_joint() {
        let src = fixtures::TWIG
            .replace("oval_8", "oval_10")
            .replace("mirror_x = true\nsections", "mirror_x = true\npaw = { digits = 4, length = 0.05 }\nsections");
        let (ch, _) = file::parse(&src).unwrap();
        let id = |name: &str| ch.joints.iter().position(|j| j.id == name).unwrap() as u8;
        let arm = build_part(&ch, 1, &ch.parts[1]).unwrap();
        let wrist = id("wrist_l");
        let mut digits = 0;
        for (p, inf) in arm.positions.iter().zip(&arm.influences) {
            assert_eq!(inf.weights.iter().sum::<f32>(), 1.0);
            // Past the knuckles by more than half a digit: the wrist alone.
            if p.x > 0.4 + 0.026 {
                assert_eq!(inf.joints[0], wrist, "{p} {inf:?}");
                assert_eq!(inf.weights[0], 1.0);
                digits += 1;
            }
        }
        assert!(digits > 0);
    }

    #[test]
    fn the_bend_test_measures_every_joint_that_bends_skin() {
        let (ch, _) = file::parse(fixtures::TWIG).unwrap();
        let bend = compile(fixtures::TWIG).unwrap().report.bend;
        let tested: Vec<&str> = bend.joints.iter().map(|b| ch.joints[b.joint].id.as_str()).collect();
        // The tail bends the body. The chest and elbows carry no skin that
        // blends: each arm is a part of its own, all on its elbow and twist
        // bones. The wrists twist those. The hips carry the whole body.
        assert_eq!(tested, ["tail", "wrist_l", "wrist_r"]);
        for b in &bend.joints {
            assert!(b.pinch > 0.0 && b.pinch < 1.0, "{b:?}");
            assert!(b.stretch[0] > 0.0 && b.stretch[0] <= 1.0 && b.stretch[1] >= 1.0, "{b:?}");
        }
    }

    #[test]
    fn smooth_weights_soften_where_a_limb_joins() {
        let variant = |bind: &str| {
            let bind = format!("bind = \"{bind}\"");
            fixtures::BUG
                .replace(r#"bind = "segments""#, &bind)
                .replace(r#"bind = "rigid""#, &bind)
        };
        let (ch, _) = file::parse(&variant("smooth")).unwrap();
        let id = |name: &str| ch.joints.iter().position(|j| j.id == name).unwrap();
        let (body, hip) = (id("body") as u8, id("hip_l") as u8);
        let blended = |bind: &str| {
            let (ch, _) = file::parse(&variant(bind)).unwrap();
            let mut count = 0;
            for p in build_hub(&ch, 0).unwrap() {
                for inf in &p.influences {
                    assert_eq!(inf.weights.iter().sum::<f32>(), 1.0);
                    let has = |j: u8| (0..4).any(|k| inf.joints[k] == j && inf.weights[k] > 0.0);
                    count += usize::from(has(body) && has(hip));
                }
            }
            count
        };
        let (s, c) = (blended("smooth"), blended("chain"));
        assert!(2 * s > 3 * c, "{s} {c}");
        // Spread wider, the bend at the hip squashes edges less.
        let hip_bend = |bind: &str| {
            let bend = compile(&variant(bind)).unwrap().report.bend;
            bend.joints.into_iter().find(|b| b.joint == usize::from(hip)).unwrap()
        };
        let (chain, smooth) = (hip_bend("chain"), hip_bend("smooth"));
        assert!(smooth.stretch[0] > chain.stretch[0], "{chain:?} {smooth:?}");
    }

    #[test]
    fn twist_bones_share_an_arm_and_extras_say_how() {
        let build = compile(fixtures::TWIG).unwrap();
        let (ch, _) = file::parse(fixtures::TWIG).unwrap();
        let id = |name: &str| ch.joints.iter().position(|j| j.id == name).unwrap() as u8;
        let (elbow, t1, t2) = (id("elbow_l"), id("elbow_twist1_l"), id("elbow_twist2_l"));
        let arm = build_part(&ch, 1, &ch.parts[1]).unwrap();
        let mut seen_between = false;
        for (p, inf) in arm.positions.iter().zip(&arm.influences) {
            assert_eq!(inf.weights.iter().sum::<f32>(), 1.0);
            let along = (p.x - 0.1) / 0.3;
            let w = |j: u8| (0..4).filter(|&k| inf.joints[k] == j).map(|k| inf.weights[k]).sum::<f32>();
            if along > 0.05 && along < 0.3 {
                assert!(w(elbow) > 0.0 && w(t1) > 0.0, "{p} {inf:?}");
            }
            if (0.4..0.6).contains(&along) {
                assert!(w(t1) > 0.0 && w(t2) > 0.0 && w(elbow) == 0.0, "{p} {inf:?}");
                seen_between = true;
            }
            if along > 0.7 {
                assert_eq!(w(t2), 1.0, "{p} {inf:?}");
            }
        }
        assert!(seen_between);
        let text = String::from_utf8_lossy(&build.glb);
        assert!(text.contains(r#""extras":{"twist":{"driver":"wrist_l","share":0.33333334}}"#), "{text}");
        assert!(text.contains(r#""extras":{"twist":{"driver":"wrist_r","share":0.6666667}}"#));
        let spring = r#""extras":{"spring":{"stiffness":0.5,"drag":0.4,"gravity":0}}"#;
        assert_eq!(text.matches(spring).count(), 2, "tail and tip");
    }

    #[test]
    fn joined_legs_blend_into_the_body_and_are_rigid_beyond() {
        let (ch, _) = file::parse(fixtures::BUG).unwrap();
        let built = build_hub(&ch, 0).unwrap();
        // One part per material, one surface.
        assert_eq!(built.len(), 2);
        let id = |name: &str| ch.joints.iter().position(|j| j.id == name).unwrap() as u8;
        let (body, hip, knee) = (id("body"), id("hip_l"), id("knee_l"));
        let follows = |inf: &Influence, j: u8| (0..4).any(|k| inf.joints[k] == j && inf.weights[k] > 0.0);
        let mut fillet = 0;
        for p in &built {
            for (v, inf) in p.positions.iter().zip(&p.influences) {
                assert_eq!(inf.weights.iter().sum::<f32>(), 1.0);
                if v.x > 0.4 {
                    // Past the knee's bend zone: the lower leg alone.
                    assert_eq!(*inf, skin::rigid(knee as usize, 1)[0], "{v}");
                } else if v.x.abs() < 0.1 || v.z.abs() > 0.2 {
                    // Body away from the legs: the body alone.
                    assert_eq!(*inf, skin::rigid(body as usize, 1)[0], "{v}");
                } else if follows(inf, body) && follows(inf, hip) {
                    fillet += 1;
                }
            }
        }
        assert!(fillet > 0, "the fillet blends body and hip");
    }

    #[test]
    fn mirrored_part_keeps_faces_outward_and_swaps_joints() {
        // A tetrahedron with outward faces, on joint 1 (mirror: joint 2).
        let part = BuiltPart {
            positions: vec![
                DVec3::new(1.0, 0.0, 0.0),
                DVec3::new(2.0, 0.0, 0.0),
                DVec3::new(1.0, 1.0, 0.0),
                DVec3::new(1.0, 0.0, 1.0),
            ],
            normals: vec![DVec3::X; 4],
            uvs: vec![DVec2::ZERO; 4],
            influences: vec![skin::rigid(1, 1)[0]; 4],
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            surface_vertex: vec![0, 1, 2, 3],
            material: 0,
            surface: 0,
        };
        let volume = |p: &BuiltPart| -> f64 {
            p.triangles
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|i| p.positions[i as usize]);
                    a.dot(b.cross(c)) / 6.0
                })
                .sum()
        };
        assert!(volume(&part) > 0.0);
        let m = mirror_part(&part, &[0, 2, 1]);
        assert!((volume(&m) - volume(&part)).abs() < 1e-12);
        assert_eq!(m.positions[1], DVec3::new(-2.0, 0.0, 0.0));
        assert_eq!(m.normals[0], DVec3::NEG_X);
        assert_eq!(m.influences[0].joints[0], 2);
    }
}
