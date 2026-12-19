//! tool-0: compiles a text character file into a rigged, skinned GLB.
//!
//! The mesh is built around the skeleton, so the rig is correct by
//! construction: parse and validate the file, build each part's cage,
//! subdivide to the smooth limit surface, bind, check, and export.
//!
//! The library does no file or console I/O, so it can also build to WebAssembly.

pub mod bend;
pub mod bvh;
pub mod checks;
pub mod diag;
pub mod ends;
pub mod export;
pub mod face;
pub mod facing;
pub mod forms;
pub mod file;
pub mod geometry;
pub mod hair;
pub mod hand;
pub mod hub;
pub mod mesh;
pub mod pose;
pub mod preview;
pub mod rig;
pub mod shade;
pub mod texture;
pub mod lod;
pub mod skin;
pub mod soft;
pub mod surface;
pub mod toon;

use std::collections::{BTreeMap, HashMap, HashSet};

use glam::{DVec2, DVec3};

use crate::checks::Report;
use crate::diag::Diagnostic;
use crate::file::{BindMode, Character, Part};
use crate::geometry::{Cage, Spine};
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
    /// For a shell: the surface of the skin it covers.
    pub covers: Option<usize>,
    /// Skin under clothes was left out, so the surface has holes there.
    pub open: bool,
    /// Baked shading per vertex, multiplying the base colour (`COLOR_0`);
    /// empty without a palette.
    pub colors: Vec<DVec3>,
    /// The parts of that shading, per vertex, for baking textures: the
    /// height gradient and edge light, the crevice occlusion, and how
    /// sharply the surface bends outward there (0 to 1).
    pub tone: Vec<f64>,
    pub occlusion: Vec<f64>,
    pub edge: Vec<f64>,
    /// Per-vertex tangent (xyz) and handedness (w), when textures are baked.
    pub tangents: Vec<[f64; 4]>,
    /// Markings painted on when textures are baked, such as a wing's
    /// eyespots; both sides' for a mirrored part.
    pub marks: Vec<file::Mark>,
    /// An eyeball, iris or pupil: how it is projected onto the shared eye
    /// texture instead of the atlas.
    pub eye: Option<texture::EyeProj>,
    /// For each triangle, the character part it was built for: its index,
    /// with [`facing::MIRRORED`] for a mirror copy.
    pub tri_part: Vec<u32>,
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

/// What a compile built, for drawing it: the character, every part as it
/// was exported, and the baked maps.
pub struct Scene {
    pub character: file::Character,
    pub parts: Vec<BuiltPart>,
    pub maps: Option<texture::Maps>,
}

/// Tries at fitting `oval` parts into the triangle budget.
const BUDGET_TRIES: usize = 12;

/// A build under the budget by no more than this share of it is close
/// enough; one further under is built again, finer.
const BUDGET_FILL: f64 = 0.96;

/// A character built at one coarsening, with its warnings.
type Attempt = (file::Character, Vec<BuiltPart>, Vec<Diagnostic>);

/// Compiles character-file text into a GLB.
///
/// `oval` parts are built as finely as [`file::SURFACE_TOLERANCE`] asks;
/// if that is over the triangle budget, they are built more coarsely, all
/// alike, until the model fits. The same text always gives the same bytes.
pub fn compile(source: &str) -> Result<Build, Vec<Diagnostic>> {
    compile_scene(source).map(|(build, _)| build)
}

/// [`compile`], keeping what was built for drawing it.
pub fn compile_scene(source: &str) -> Result<(Build, Scene), Vec<Diagnostic>> {
    let mut coarsen = 1.0;
    let mut tries = 0;
    let mut last: Option<(f64, f64)> = None;
    // The finest coarsening that broke the file (a join with too few
    // corners left), and the last build that did not.
    let mut broke = f64::INFINITY;
    let mut fits: Option<Attempt> = None;
    // The coarsest try over the budget, and the most triangles under it
    // with the coarsening that gave them.
    let mut over = 0.0_f64;
    let mut under: Option<(usize, f64, Attempt)> = None;
    loop {
        tries += 1;
        let parsed = file::parse_with(source, coarsen).and_then(|(ch, w)| build_all(&ch).map(|b| (ch, b, w)));
        let (ch, built, warnings) = match parsed {
            Ok(p) => p,
            // Built too coarsely for a join: back off toward the last that
            // worked.
            Err(e) => match last {
                _ if under.is_some() => {
                    let (_, _, (ch, built, warnings)) = under.take().expect("checked");
                    return finish(ch, built, warnings);
                }
                Some((c0, _)) if tries < BUDGET_TRIES && coarsen / c0 > 1.01 => {
                    broke = broke.min(coarsen);
                    coarsen = (c0 * broke).sqrt();
                    continue;
                }
                _ => match fits.take() {
                    Some((ch, built, warnings)) => return finish(ch, built, warnings),
                    None => return Err(e),
                },
            },
        };
        let tris: usize = built.iter().map(|b| b.triangles.len()).sum();
        let budget = ch.tri_budget as usize;
        if ch.density.is_none() || (tris <= budget && over == 0.0) {
            return finish(ch, built, warnings);
        }
        if tris <= budget {
            // Under: keep the fullest build, and if it leaves much of the
            // budget unused, try between it and the last one over.
            if under.as_ref().is_none_or(|u| tris > u.0) {
                under = Some((tris, coarsen, (ch, built, warnings)));
            }
            let (best, at, _) = under.as_ref().expect("just set");
            let next = (over * at).sqrt();
            if tries >= BUDGET_TRIES || *best as f64 >= BUDGET_FILL * budget as f64 || next / over < 1.005 {
                let (_, _, (ch, built, warnings)) = under.take().expect("just set");
                return finish(ch, built, warnings);
            }
            coarsen = next;
            continue;
        }
        over = over.max(coarsen);
        if let Some((_, at, _)) = &under {
            let next = (over * at).sqrt();
            if tries >= BUDGET_TRIES || at / over < 1.005 {
                let (_, _, (ch, built, warnings)) = under.take().expect("checked");
                return finish(ch, built, warnings);
            }
            coarsen = next;
            continue;
        }
        if tries >= BUDGET_TRIES {
            return finish(ch, built, warnings);
        }
        // Corners and rings each grow as one over the root of the
        // tolerance, so `oval` triangles grow as one over it; hands, hair
        // chunks and eyes stay as they are. From two tries, fit
        // tris = fixed + k / coarsen and aim just under the budget.
        let budget = budget as f64;
        let (c, n) = (coarsen, tris as f64);
        let mut next = c * n / budget * 1.02;
        if let Some((c0, n0)) = last {
            let k = (n0 - n) / (1.0 / c0 - 1.0 / c);
            let fixed = n - k / c;
            if k > 0.0 && fixed < 0.98 * budget {
                next = next.max(k / (0.98 * budget - fixed));
            }
        }
        last = Some((c, n));
        next = next.clamp(c * 1.02, c * 8.0);
        if next >= broke {
            // Nothing coarser than `broke` builds: try between.
            next = (c * broke).sqrt();
            if next / c < 1.01 {
                return finish(ch, built, warnings);
            }
        }
        fits = Some((ch, built, warnings));
        coarsen = next;
    }
}

/// Every part built: joined meshes, standalone parts and their mirrors,
/// then shells over the skin they cover.
fn build_all(ch: &Character) -> Result<Vec<BuiltPart>, Vec<Diagnostic>> {
    let mut built: Vec<BuiltPart> = Vec::with_capacity(ch.parts.len());
    let mut surface = 0;
    // The surface each part was built into, for shells that follow it.
    let mut surface_of = vec![usize::MAX; ch.parts.len()];
    // Each joined surface's cage, for covers over it.
    let mut skins: BTreeMap<usize, HubSkin> = BTreeMap::new();
    // Shells last, so that the skin a shell follows is built before it;
    // straps after them, so they lie on the covers.
    let stage = |q: &Part| u8::from(q.shell.is_some()) + 2 * u8::from(q.strap.is_some());
    let order = (0..3u8).flat_map(|k| (0..ch.parts.len()).filter(move |&i| stage(&ch.parts[i]) == k));
    for i in order {
        let part = &ch.parts[i];
        if part.join.is_some() {
            // Built with the part it joins.
            continue;
        }
        let covered = ch.parts.iter().any(|q| lies_on(q, i));
        if ch.parts.iter().any(|q| q.join == Some(i)) || ch.sockets.iter().any(|s| s.host == i) || covered {
            let (parts, skin) = build_hub(ch, i)?;
            for mut b in parts {
                b.surface = surface;
                built.push(b);
            }
            skins.insert(i, skin);
            surface_of[i] = surface;
            for (q, other) in ch.parts.iter().enumerate() {
                if other.join == Some(i) {
                    surface_of[q] = surface;
                }
            }
            surface += 1;
            continue;
        }
        let mut b = match part.shell {
            _ if part.strap.is_some() => {
                let host = part.strap.as_ref().map_or(0, |s| s.host);
                strap_part(ch, i, &skins[&host])
            }
            _ if part.cloth.is_some() => cloth_part(ch, i),
            Some(shell) if shell.is_cover() => cover_part(ch, i, skins.get_mut(&shell.host).expect("the skin is built first")).map_err(|e| {
                vec![Diagnostic::new(
                    "bad_value",
                    format!("parts[{i}].cover"),
                    format!("`{}` {e}", part.id),
                    "check the cover's stretches",
                )]
            })?,
            _ => build_part(ch, i, part)?,
        };
        if let Some(shell) = &part.shell {
            b.covers = Some(surface_of[shell.host]);
            match skins.get(&shell.host).filter(|s| !s.full.triangles.is_empty()) {
                // A cover already carries the weights of the skin under it.
                _ if shell.is_cover() => {}
                // Skin under clothes was left out: follow the whole skin.
                Some(s) if part.bind == BindMode::Follow => {
                    let mut full = s.full.clone();
                    full.surface = usize::MAX;
                    follow_skin(&mut b, std::slice::from_ref(&full), usize::MAX);
                }
                _ if part.bind == BindMode::Follow => follow_skin(&mut b, &built, surface_of[shell.host]),
                _ => {}
            }
        }
        b.eye = eye_proj(ch, i);
        if b.tri_part.len() != b.triangles.len() {
            b.tri_part = vec![i as u32; b.triangles.len()];
        }
        surface_of[i] = surface;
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
    Ok(built)
}

/// For an eyeball, iris or pupil part (made by `[head] eyes.eyeball`), how
/// it is projected onto the shared eye texture: its ball's centre and the
/// way it looks, and the radius of the disc that shows, where it comes out
/// of the ball under it.
fn eye_proj(ch: &Character, i: usize) -> Option<texture::EyeProj> {
    let eyes = ch.sockets.iter().find(|s| s.mirror)?;
    let host = &ch.parts[eyes.host].id;
    let id = &ch.parts[i].id;
    let role = ["eye", "iris", "pupil"].iter().position(|w| *id == format!("{host}_{w}_l"))?;
    let ball = |what: &str| {
        let q = ch.parts.iter().find(|q| q.id == format!("{host}_{what}_l"))?;
        let centre = 0.5 * (q.spine[0] + q.spine[1]);
        let forward = (q.spine[0] - q.spine[1]).normalize();
        let r = q.sections.iter().map(|s| s.scale[0]).fold(0.0, f64::max) / geometry::BALL_CAGE;
        Some((centre, forward, r))
    };
    let (centre, forward, r) = ball(["eye", "iris", "pupil"][role])?;
    // The disc that shows: where this ball leaves the one under it.
    let shown = match role {
        0 => r,
        _ => {
            let (c, _, ru) = ball(["eye", "iris"][role - 1])?;
            let d = centre.distance(c);
            let x = (d * d + ru * ru - r * r) / (2.0 * d);
            (ru * ru - x * x).max(0.0).sqrt().max(1e-6)
        }
    };
    let facets = ch.materials[ch.parts[i].material].detail == Some(file::Detail::Facets);
    let quad = match role {
        0 if facets => 3,
        r => r,
    };
    let up = (DVec3::Y - forward * forward.y).normalize_or(DVec3::Z);
    Some(texture::EyeProj {
        centre,
        forward,
        up,
        radius: shown,
        quad,
    })
}

/// Checks and exports a built character.
fn finish(ch: Character, mut built: Vec<BuiltPart>, mut warnings: Vec<Diagnostic>) -> Result<(Build, Scene), Vec<Diagnostic>> {
    if let Some(r) = &ch.face {
        follow_face(r, &mut built);
    }
    let mut report = checks::run(&ch, &built, &mut warnings)?;
    // Textures bake the palette's shading in; without a palette, its
    // defaults.
    let shading = ch.shading.or(ch.textures.map(|_| file::Shading {
        gradient: file::DEFAULT_GRADIENT,
        crevices: file::DEFAULT_CREVICES,
        edges: file::DEFAULT_EDGES,
    }));
    if let Some(s) = &shading {
        shade::bake(s, &mut built);
    }
    let maps = ch.textures.map(|t| {
        let maps = texture::bake(&ch, &mut built, t.size, t.normal);
        for p in &mut built {
            p.colors.clear();
        }
        report.textures = 3 + usize::from(maps.emissive.is_some()) + usize::from(maps.eye.is_some());
        report.eye_texture = maps.eye.as_ref().map(|_| texture::EYE_SIZE);
        report.texture_size = t.size;
        report.texel_mm = Some(1000.0 / maps.texels_per_m);
        report.charts = Some((maps.charts, maps.projected));
        maps
    });
    let lods = lod::levels(&built, ch.lods - 1);
    report.lod_tris = lods.iter().map(|l| l.iter().map(|p| p.triangles.len()).sum()).collect();
    let glb = export::glb(&ch, &built, maps.as_ref(), &lods);
    let build = Build {
        name: ch.name.clone(),
        joint_ids: ch.joints.iter().map(|j| j.id.clone()).collect(),
        glb,
        report,
        warnings,
    };
    Ok((
        build,
        Scene {
            character: ch,
            parts: built,
            maps,
        },
    ))
}

/// Separate parts on the face, such as a nose, brows or teeth, held whole
/// by the head's bone or the jaw: each vertex takes the face rig's pulls
/// where it lies, so brows lift with the brow bones and a nose follows its
/// tip. Parts out of the rig's reach, such as hair on the crown, keep
/// their one bone.
fn follow_face(r: &rig::FaceRig, built: &mut [BuiltPart]) {
    let jaw = r.bones.iter().find(|b| b.carrier != r.head).map(|b| b.carrier);
    for p in built.iter_mut() {
        let Some(first) = p.influences.first() else { continue };
        let carrier = usize::from(first.joints[0]);
        let single = |i: &Influence| i.weights[0] >= 1.0 && usize::from(i.joints[0]) == carrier;
        if !(carrier == r.head || Some(carrier) == jaw) || !p.influences.iter().all(single) {
            continue;
        }
        for (q, inf) in p.positions.iter().zip(p.influences.iter_mut()) {
            let pulls: Vec<(usize, usize, f64)> = rig::pulls(r, *q).into_iter().filter(|x| x.1 == carrier).collect();
            if pulls.is_empty() {
                continue;
            }
            let total: f64 = pulls.iter().map(|x| x.2).sum();
            let mut sum = vec![(inf.joints[0], 1.0 - total.min(1.0))];
            for (bone, _, w) in pulls {
                sum.push((skin::skin_index(bone), w / total.max(1.0)));
            }
            *inf = skin::normalize_soft(sum);
        }
    }
}

/// Points binned in a uniform grid, for finding the nearest few.
struct Grid {
    min: DVec3,
    cell: f64,
    dims: [i64; 3],
    bins: HashMap<[i64; 3], Vec<usize>>,
}

impl Grid {
    fn new(points: &[DVec3]) -> Self {
        let (mut min, mut max) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
        for p in points {
            min = min.min(*p);
            max = max.max(*p);
        }
        let ext = (max - min).max(DVec3::splat(1e-6));
        // About two points to a cell over the box's volume.
        let cell = (ext.x * ext.y * ext.z / (points.len().max(1) as f64 / 2.0)).cbrt().max(1e-6);
        let dims = [ext.x, ext.y, ext.z].map(|e| (e / cell).floor() as i64 + 1);
        let mut bins: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        for (i, p) in points.iter().enumerate() {
            bins.entry(Self::key(min, cell, *p)).or_default().push(i);
        }
        Grid { min, cell, dims, bins }
    }

    fn key(min: DVec3, cell: f64, p: DVec3) -> [i64; 3] {
        let k = (p - min) / cell;
        [k.x.floor() as i64, k.y.floor() as i64, k.z.floor() as i64]
    }

    /// The `count` points nearest `q`, nearest first, ties by index: the
    /// same as a search of every point.
    fn nearest(&self, points: &[DVec3], q: DVec3, count: usize) -> Vec<(f64, usize)> {
        let c = Self::key(self.min, self.cell, q);
        let mut near: Vec<(f64, usize)> = Vec::with_capacity(count + 1);
        let far = self.dims.iter().copied().max().unwrap_or(1) + c.iter().map(|x| x.abs()).max().unwrap_or(0) + 1;
        for r in 0..=far {
            // Every point outside the shell of radius r is at least
            // (r - 1) cells away from q.
            if near.len() == count {
                let reach = (r - 1).max(0) as f64 * self.cell;
                if near[count - 1].0 < reach * reach {
                    break;
                }
            }
            for x in c[0] - r..=c[0] + r {
                for y in c[1] - r..=c[1] + r {
                    for z in c[2] - r..=c[2] + r {
                        if (x - c[0]).abs() != r && (y - c[1]).abs() != r && (z - c[2]).abs() != r {
                            continue;
                        }
                        let Some(bin) = self.bins.get(&[x, y, z]) else { continue };
                        for &i in bin {
                            let d = points[i].distance_squared(q);
                            let worse = |&(e, j): &(f64, usize)| e < d || (e == d && j < i);
                            if near.len() < count || !worse(&near[near.len() - 1]) {
                                let at = near.partition_point(worse);
                                near.insert(at, (d, i));
                                near.truncate(count);
                            }
                        }
                    }
                }
            }
        }
        near
    }
}

/// Skin vertices whose triangles are searched for the nearest point.
const FOLLOW_NEAR: usize = 8;

/// Gives each vertex of a following shell the weights of the nearest point
/// of the skin it covers, blended from that triangle's corners, so the shell
/// moves as the skin under it does. A shell vertex lies a small, even gap
/// above the skin, so the nearest point is the one under it; the triangles
/// round its nearest few skin vertices hold that point.
fn follow_skin(shell: &mut BuiltPart, built: &[BuiltPart], surface: usize) {
    let mut positions: Vec<DVec3> = Vec::new();
    let mut influences: Vec<Influence> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    for b in built.iter().filter(|b| b.surface == surface) {
        let first = positions.len() as u32;
        positions.extend_from_slice(&b.positions);
        influences.extend_from_slice(&b.influences);
        triangles.extend(b.triangles.iter().map(|t| t.map(|i| i + first)));
    }
    let mut around: Vec<Vec<usize>> = vec![Vec::new(); positions.len()];
    for (k, t) in triangles.iter().enumerate() {
        for &v in t {
            around[v as usize].push(k);
        }
    }
    let grid = Grid::new(&positions);
    for (q, out) in shell.positions.iter().zip(shell.influences.iter_mut()) {
        // The nearest few skin vertices, nearest first, ties by index.
        let near = grid.nearest(&positions, *q, FOLLOW_NEAR);
        let mut best: Option<(f64, usize, [f64; 3])> = None;
        for &(_, v) in &near {
            for &k in &around[v] {
                let [a, b, c] = triangles[k].map(|i| positions[i as usize]);
                let w = geometry::closest_on_triangle(*q, a, b, c);
                let d = (a * w[0] + b * w[1] + c * w[2]).distance_squared(*q);
                if best.is_none_or(|(e, j, _)| d < e || (d == e && k < j)) {
                    best = Some((d, k, w));
                }
            }
        }
        if let Some((_, k, w)) = best {
            let t = triangles[k];
            *out = skin::mix(&[
                (w[0], influences[t[0] as usize]),
                (w[1], influences[t[1] as usize]),
                (w[2], influences[t[2] as usize]),
            ]);
        }
    }
}

fn build_part(ch: &Character, index: usize, part: &Part) -> Result<BuiltPart, Vec<Diagnostic>> {
    let cage = match (&part.sheet, &part.shell) {
        (Some(sheet), _) => geometry::sheet(sheet, &ch.parts[sheet.host]),
        (_, Some(shell)) => geometry::shell(shell, &ch.parts[shell.host]),
        _ => geometry::sweep(part),
    };
    let mut built = build_cage(ch, index, part, cage)?;
    if let Some(pl) = &part.plume {
        plume_barbs(part, pl, &mut built);
    }
    Ok(built)
}

/// Each barb of a plume: from just inside the sweep, a flat blade with a
/// diamond cross-section, `(along, width)` at each ring as shares of its
/// length and root width, closing to a point.
const BARB_RINGS: [(f64, f64); 3] = [(0.0, 1.0), (0.4, 0.8), (0.75, 0.5)];
/// A barb's thickness against its width.
const BARB_THIN: f64 = 0.36;
/// How far out from the sweep's centre a barb is rooted, against its
/// smaller radius there: inside it, so the root is hidden.
const BARB_ROOT: f64 = 0.6;
/// Barbs run from the plume's start to this far along the sweep.
const PLUME_END: f64 = 0.96;

/// Adds a plume's barbs to a built sweep: two rows round it, each barb
/// leaning toward the tip, longest in the middle of the plume, and moving
/// with the sweep where it is rooted.
fn plume_barbs(part: &Part, pl: &file::Plume, b: &mut BuiltPart) {
    let spine = Spine::new(&part.spine);
    let total = spine.total();
    let mut next = b.surface_vertex.iter().max().map_or(0, |m| m + 1);
    let half = std::hint::black_box(pl.spread * 0.5).to_radians();
    let lean = std::hint::black_box(pl.angle).to_radians();
    for k in 0..pl.count {
        let u = (k as f64 + 0.5) / pl.count as f64;
        let t = pl.from + (PLUME_END - pl.from) * u;
        let f = spine.frame(t);
        let up = spine.direction(&f, 90.0);
        let side = spine.direction(&f, 0.0);
        let bulge = (std::f64::consts::PI * u).sin();
        let len = pl.length * (0.3 + 0.7 * bulge);
        let width = pl.width * (0.55 + 0.45 * bulge);
        let [sx, sy] = geometry::scale_at(part, t);
        let inf = if part.joints.len() < 2 {
            Influence::single(part.joints[0])
        } else {
            skin::chain(&part.bones, spine.distances(), &[t * total])[0]
        };
        for sign in [1.0, -1.0] {
            let d = -up * half.cos() + side * (sign * half.sin());
            let dir = (d * lean.cos() + f.tangent * lean.sin()).normalize();
            let root = f.centre + d * (BARB_ROOT * sx.min(sy));
            let flat = (f.tangent - dir * f.tangent.dot(dir)).normalize_or(side);
            let thin = dir.cross(flat).normalize();
            let base = b.positions.len() as u32;
            for &(along, w) in &BARB_RINGS {
                let c = root + dir * (along * len);
                let (hw, ht) = (0.5 * width * w, 0.5 * BARB_THIN * width * w);
                for (q, (o, n)) in [(flat * hw, flat), (thin * ht, thin), (-flat * hw, -flat), (-thin * ht, -thin)].into_iter().enumerate() {
                    b.positions.push(c + o);
                    b.normals.push(n);
                    b.uvs.push(DVec2::new(q as f64 / 4.0, along));
                    b.influences.push(inf);
                    b.surface_vertex.push(next);
                    next += 1;
                }
            }
            b.positions.push(root + dir * len);
            b.normals.push(dir);
            b.uvs.push(DVec2::new(0.5, 1.0));
            b.influences.push(inf);
            b.surface_vertex.push(next);
            next += 1;
            let tip = base + 4 * BARB_RINGS.len() as u32;
            let at = |ring: u32, c: u32| base + 4 * ring + c % 4;
            let mut tris = Vec::new();
            for ring in 0..BARB_RINGS.len() as u32 - 1 {
                for c in 0..4 {
                    tris.push([at(ring, c), at(ring, c + 1), at(ring + 1, c + 1)]);
                    tris.push([at(ring, c), at(ring + 1, c + 1), at(ring + 1, c)]);
                }
            }
            let last = BARB_RINGS.len() as u32 - 1;
            for c in 0..4 {
                tris.push([at(last, c), at(last, c + 1), tip]);
            }
            tris.push([at(0, 0), at(0, 2), at(0, 1)]);
            tris.push([at(0, 0), at(0, 3), at(0, 2)]);
            // Faces out: the first side face against its outward corner.
            let t0 = tris[0].map(|v| b.positions[v as usize]);
            let n0 = (t0[1] - t0[0]).cross(t0[2] - t0[0]);
            let outward = (t0[0] + t0[1] + t0[2]) / 3.0 - (root + dir * (0.2 * len));
            if n0.dot(outward) < 0.0 {
                for t in &mut tris {
                    t.swap(1, 2);
                }
            }
            b.triangles.extend(tris);
        }
    }
}

/// Subdivides a part's cage, binds it and splits it into render vertices.
fn build_cage(ch: &Character, index: usize, part: &Part, cage: Cage) -> Result<BuiltPart, Vec<Diagnostic>> {
    let internal = |e: mesh::MeshError| {
        vec![Diagnostic::new(
            "internal",
            format!("parts[{index}]"),
            format!("tool-0 built an invalid mesh: {e}"),
            "this is a tool-0 bug; report it with the character file",
        )]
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
    let mut hand = hand_values(&cage.hand);
    for _ in 0..ch.subdivisions {
        uvs = mesh.subdivide_corners(&uvs);
        spine = mesh.subdivide_values(&spine);
        if let Some(h) = hand.as_mut() {
            subdivide_hand(&mesh, h);
        }
        mesh = mesh.subdivide();
    }
    let mut limit = mesh.limit().map_err(internal)?;
    let hand = hand.map(|h| limit_hand(&mesh, &h)).transpose().map_err(internal)?;
    raise_forms(ch, &mut limit, &|_| vec![(index, false, 1.0)]);
    let mut surface_influences = match part.bind {
        // A following shell gets its weights from the skin it covers, once
        // that is built (see `follow_skin`); until then it is rigid.
        BindMode::Rigid | BindMode::Follow => skin::rigid(part.joints[0], limit.positions.len()),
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
    if let Some(h) = &hand
        && !part.hand_bones.is_empty()
    {
        for (inf, share) in surface_influences.iter_mut().zip(h) {
            *inf = with_hand(*inf, share, &part.hand_bones);
        }
    }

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

/// Who owns a smooth surface's vertex: each part with its share, and
/// whether the vertex is on that part's mirror copy.
type Owned<'a> = dyn Fn(usize) -> Vec<(usize, bool, f64)> + 'a;

/// Step, in metres, for the slope of a form's height across the surface.
const FORM_SLOPE_STEP: f64 = 2e-4;

/// Raises the smooth surface by the bulges, ridges and nose of the parts
/// that own it, each vertex along its normal by its owners' shares. A
/// mirror copy's vertex takes the form of its mirror image. Each raised
/// vertex's normal tips against the slope of the height there, so the
/// forms shade as smoothly as the surface under them.
fn raise_forms(ch: &Character, limit: &mut mesh::Limit, owned: &Owned) {
    if ch.forms.is_empty() {
        return;
    }
    let mut fields: BTreeMap<usize, Option<forms::Field>> = BTreeMap::new();
    for part in ch.forms.iter().map(|f| f.part) {
        fields.entry(part).or_insert_with(|| {
            let mine: Vec<&forms::Form> = ch.forms.iter().filter(|f| f.part == part).collect();
            Some(forms::Field::new(&ch.parts[part], &mine))
        });
    }
    let height = |v: usize, p: DVec3, n: DVec3| -> f64 {
        let mut h = 0.0;
        for (part, mirrored, share) in owned(v) {
            if share <= 1e-9 {
                continue;
            }
            let Some(Some(field)) = fields.get(&part) else { continue };
            let flip = |q: DVec3| if mirrored { DVec3::new(-q.x, q.y, q.z) } else { q };
            h += share * field.height(flip(p), flip(n));
        }
        h
    };
    for v in 0..limit.positions.len() {
        let (p, n) = (limit.positions[v], limit.normals[v]);
        let h = height(v, p, n);
        if h == 0.0 {
            continue;
        }
        let a = n.any_orthonormal_vector();
        let b = n.cross(a);
        let e = FORM_SLOPE_STEP;
        let slope = |d: DVec3| (height(v, p + d * e, n) - height(v, p - d * e, n)) / (2.0 * e);
        limit.positions[v] = p + n * h;
        limit.normals[v] = (n - a * slope(a) - b * slope(b)).normalize_or(n);
    }
}

/// Hand shares packed three channels to a value, to carry through
/// subdivision like positions.
const HAND_GROUPS: usize = geometry::HAND_CHANNELS.div_ceil(3);

/// A cage's hand shares as values to carry through subdivision, one array
/// per group of three channels; `None` when it has none.
fn hand_values(hand: &[geometry::Share]) -> Option<Vec<Vec<DVec3>>> {
    (!hand.is_empty()).then(|| {
        (0..HAND_GROUPS)
            .map(|g| {
                let at = |h: &geometry::Share, k: usize| h.get(3 * g + k).copied().unwrap_or(0.0);
                hand.iter().map(|h| DVec3::new(at(h, 0), at(h, 1), at(h, 2))).collect()
            })
            .collect()
    })
}

/// Carries hand shares through one level of subdivision of `mesh`.
fn subdivide_hand(mesh: &HalfEdgeMesh, groups: &mut [Vec<DVec3>]) {
    for g in groups.iter_mut() {
        *g = mesh.subdivide_values(g);
    }
}

/// Each vertex's hand shares on the limit surface of `mesh`.
fn limit_hand(mesh: &HalfEdgeMesh, groups: &[Vec<DVec3>]) -> Result<Vec<geometry::Share>, mesh::MeshError> {
    let limits: Vec<Vec<DVec3>> = groups.iter().map(|g| mesh.limit_values(g)).collect::<Result<_, _>>()?;
    let count = limits.first().map_or(0, Vec::len);
    Ok((0..count)
        .map(|v| {
            let mut s = geometry::NO_SHARE;
            for (k, slot) in s.iter_mut().enumerate() {
                *slot = limits[k / 3][v][k % 3];
            }
            s
        })
        .collect())
}

/// Weights `base` with a share of each of a hand's joints mixed in:
/// `share[k]` of `bones[k]`.
fn with_hand(base: Influence, share: &geometry::Share, bones: &[usize]) -> Influence {
    let mut parts: Vec<(f64, Influence)> = Vec::with_capacity(bones.len() + 1);
    let mut total = 0.0;
    for (&s, &bone) in share.iter().zip(bones) {
        let s = s.clamp(0.0, 1.0);
        if s > 1e-9 {
            parts.push((s, Influence::single(bone)));
            total += s;
        }
    }
    if total <= 1e-9 {
        return base;
    }
    parts.push(((1.0 - total).max(0.0), base));
    skin::mix(&parts)
}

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
        let past_end = match part.end {
            file::End::Paw(paw) => Some(paw.reach()),
            file::End::Mitten(m) => Some(m.palm * m.length),
            file::End::Hand(h) => Some(h.palm * h.length),
            _ => None,
        };
        if let Some(reach) = past_end
            && joints.len() >= 2
        {
            let n = distances.len();
            let end = joints[n - 1];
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
            BindMode::Rigid | BindMode::Follow => return skin::rigid(self.joints[0], 1)[0],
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

/// How one sweep or socket of a joined mesh binds.
struct Owner {
    /// Index into the character's parts: the sweep, or a socket's host.
    part: usize,
    stretches: Stretches,
    bind: BindMode,
    material: usize,
    /// Length of its spine, in metres.
    total: f64,
    /// The joints its hand made, by share channel, mirrored for a mirror
    /// copy; empty for a sweep without a hand.
    hand: Vec<usize>,
    /// A socket's lining, which no cover lies over.
    socket: bool,
    /// The mirror copy of a mirrored join or socket.
    mirrored: bool,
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
            hand: p.hand_bones.clone(),
            socket: false,
            mirrored: false,
        }
    }

    /// The owner of a port: a joined sweep's, its mitten mirrored for a
    /// mirror copy; a socket's lining takes its host's binding and the
    /// socket's material.
    fn port(ch: &Character, p: &hub::Port) -> Self {
        let mut o = Owner::new(ch, p.part, p.joints.clone(), p.bones.clone());
        if let hub::PortKind::Socket { socket, .. } = p.kind {
            o.socket = true;
            o.material = ch.sockets[socket].material;
            // An eye's lids take shares of its lid joints, channels 0 and 1.
            o.hand = ch.sockets[socket].lids.map_or_else(Vec::new, |l| l.joints.to_vec());
        }
        if p.mirrored {
            o.hand = o.hand.iter().map(|&j| ch.mirror_of[j]).collect();
            o.mirrored = true;
        }
        o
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
/// What a cover needs of a joined surface: its cage, with the sweep and the
/// place along it of each cage vertex; and the finished skin, with the cage
/// face each of its triangles came from.
struct HubSkin {
    positions: Vec<DVec3>,
    faces: Vec<Vec<u32>>,
    /// The sweep each vertex belongs to; `None` in a socket's lining.
    part: Vec<Option<usize>>,
    /// Where along that sweep, 0 to 1.
    t: Vec<f64>,
    /// The whole smooth skin, skin under clothes included: what clothes are
    /// built on and take their weights from. Empty when nothing covers it.
    full: BuiltPart,
    /// For each triangle of `full`: the cage face it came from, and the UV
    /// at each corner.
    tri_face: Vec<u32>,
    /// For each cage face, the part it was built for, as a facing label.
    face_label: Vec<u32>,
    tri_uvs: Vec<[DVec2; 3]>,
    /// How high the covers built so far stand off each vertex of `full`:
    /// the next cover lies on top of them.
    stack: Vec<f64>,
}

fn build_hub(ch: &Character, host: usize) -> Result<(Vec<BuiltPart>, HubSkin), Vec<Diagnostic>> {
    let internal = |e: mesh::MeshError| {
        vec![Diagnostic::new(
            "internal",
            format!("parts[{host}]"),
            format!("tool-0 built an invalid joined mesh: {e}"),
            "this is a tool-0 bug; report it with the character file",
        )]
    };
    let paths: Vec<String> = (0..ch.parts.len()).map(|i| format!("parts[{i}]")).collect();
    let plan = hub::plan(&ch.parts, &ch.joints, &ch.mirror_of, &ch.sockets, host, &paths)?;
    let cage = hub::build(&plan, &ch.parts, &ch.sockets);
    let host_part = &ch.parts[host];
    let owners: Vec<Owner> = std::iter::once(Owner::new(ch, host, host_part.joints.clone(), host_part.bones.clone()))
        .chain(plan.ports.iter().map(|p| Owner::port(ch, p)))
        .collect();
    let mut skin = HubSkin {
        positions: cage.positions.clone(),
        faces: cage.faces.clone(),
        part: cage.owner.iter().map(|&o| (!owners[o as usize].socket).then_some(owners[o as usize].part)).collect(),
        t: cage
            .owner
            .iter()
            .zip(&cage.spine_s)
            .map(|(&o, &s)| s / owners[o as usize].total)
            .collect(),
        full: BuiltPart::default(),
        tri_face: Vec::new(),
        face_label: cage
            .face_owner
            .iter()
            .map(|&o| {
                let o = &owners[o as usize];
                o.part as u32 | if o.mirrored { facing::MIRRORED } else { 0 }
            })
            .collect(),
        tri_uvs: Vec::new(),
        stack: Vec::new(),
    };
    let covered_here = ch.parts.iter().any(|q| lies_on(q, host));
    // Skin deep under a cover is left out: faces whose corners, and every
    // corner next to those, the cover covers. A band of skin stays inside
    // each hem.
    let mut hidden = vec![false; cage.faces.len()];
    for shell in ch.parts.iter().filter_map(|q| q.shell).filter(|s| s.is_cover() && s.host == host) {
        let covered = covered_mask(ch, &shell, &skin);
        let mut near: Vec<Vec<u32>> = vec![Vec::new(); covered.len()];
        for f in &cage.faces {
            for &a in f {
                near[a as usize].extend(f.iter().copied());
            }
        }
        let deep: Vec<bool> = (0..covered.len()).map(|v| covered[v] && near[v].iter().all(|&u| covered[u as usize])).collect();
        for (fi, f) in cage.faces.iter().enumerate() {
            if f.iter().all(|&v| deep[v as usize]) {
                hidden[fi] = true;
            }
        }
    }

    let mut mesh = HalfEdgeMesh::from_polygons(cage.positions, &cage.faces).map_err(internal)?;
    for &(a, b, sharpness) in &cage.creases {
        if !mesh.set_crease(a, b, sharpness) {
            return Err(internal(mesh::MeshError::BadIndex { face: 0, vertex: a }));
        }
    }
    let mut uvs = cage.corner_uvs;
    let mut face_owner = cage.face_owner;
    let mut face_material = cage.face_material;
    let mut origin: Vec<u32> = (0..cage.faces.len() as u32).collect();
    let mut hand = hand_values(&cage.hand);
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
        hidden = mesh.subdivide_faces(&hidden);
        origin = mesh.subdivide_faces(&origin);
        if !face_material.is_empty() {
            face_material = mesh.subdivide_faces(&face_material);
        }
        for c in shares.iter_mut() {
            *c = mesh.subdivide_values(c);
        }
        if let Some(h) = hand.as_mut() {
            subdivide_hand(&mesh, h);
        }
        mesh = mesh.subdivide();
    }
    let mut limit = mesh.limit().map_err(internal)?;
    let hand = hand.map(|h| limit_hand(&mesh, &h)).transpose().map_err(internal)?;
    let shares: Vec<Vec<DVec3>> = shares
        .iter()
        .map(|c| mesh.limit_values(c))
        .collect::<Result<_, _>>()
        .map_err(internal)?;
    // A socket's lining keeps its shape: only the sweeps' own skin rises.
    raise_forms(ch, &mut limit, &|v| {
        owners
            .iter()
            .zip(&shares)
            .filter(|(o, _)| !o.socket)
            .map(|(o, c)| (o.part, o.mirrored, c[v].x))
            .collect()
    });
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
    // A face stays on the bone that carries it: its weights are not
    // softened, so the head nods without bending its eyes and mouth, and the
    // blend into the neck lies below the head's joint, as a rigger paints it.
    if owners.iter().any(|o| o.bind == BindMode::Smooth) {
        let spine = Spine::new(&host_part.spine);
        let face_bones: Vec<usize> = ch
            .sockets
            .iter()
            .filter(|s| s.host == host)
            .map(|s| hub::host_bone(host_part, spine.distances(), s.t * spine.total()))
            .collect();
        let on_face = |i: &Influence| {
            !face_bones.is_empty() && (0..4).all(|k| i.weights[k] <= 0.0 || face_bones.contains(&(i.joints[k] as usize)))
        };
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
            smooth.push(soft_share > 0.5 * total && !on_face(&influences[v]));
            reaches.push(if total > 0.0 { r / total } else { 0.0 });
        }
        influences = soft::soften(&limit.positions, &mesh.vertex_rings(), &influences, &smooth, &reaches);
    }
    // The mouth's jaw: the head below the mouth follows it. Only weight on
    // the bone that carries the mouth passes to the jaw, so a face cut into
    // a whole body moves its chin, not the chest and arms below it.
    if let Some(jaw) = ch.jaw.filter(|j| ch.sockets[j.socket].host == host) {
        let s = &ch.sockets[jaw.socket];
        let spine = Spine::new(&host_part.spine);
        let face_bone = hub::host_bone(host_part, spine.distances(), s.t * spine.total());
        let shares = jaw_shares(ch, jaw, &limit.positions);
        for (inf, &w) in influences.iter_mut().zip(&shares) {
            let on_face: f64 = (0..4)
                .filter(|&k| inf.joints[k] as usize == face_bone)
                .map(|k| f64::from(inf.weights[k]))
                .sum();
            let w = w * on_face;
            if w > 1e-9 {
                *inf = skin::mix(&[(1.0 - w, *inf), (w, Influence::single(jaw.joint))]);
            }
        }
    }
    // The face rig: each face bone takes its pull's share of the weight of
    // the bone that carries it there, the head's or the jaw's.
    // Where the rig reaches, the face rides the head and jaw alone: weight
    // on joints above the head, such as the neck's where the head's joint
    // sits low, passes to them as fully as the rig covers the vertex.
    if let Some(r) = ch.face.as_ref().filter(|r| r.host == host) {
        let mut face_group = vec![false; ch.joints.len()];
        face_group[r.head] = true;
        for (j, joint) in ch.joints.iter().enumerate() {
            if joint.parent.is_some_and(|p| face_group[p]) {
                face_group[j] = true;
            }
        }
        let head = skin::skin_index(r.head);
        for (v, inf) in influences.iter_mut().enumerate() {
            let p = limit.positions[v];
            let cover = rig::coverage(r, p);
            if cover <= 0.0 {
                continue;
            }
            let pulls = rig::pulls(r, p);
            let mut sum: Vec<(u8, f64)> = (0..4)
                .filter(|&k| inf.weights[k] > 0.0)
                .map(|k| (inf.joints[k], f64::from(inf.weights[k])))
                .collect();
            let (mut above, mut face) = (0.0, 0.0);
            for (j, w) in &mut sum {
                if face_group[usize::from(*j)] {
                    face += *w;
                } else {
                    above += *w * cover;
                    *w *= 1.0 - cover;
                }
            }
            if above > 0.0 {
                if face > 0.0 {
                    for (j, w) in &mut sum {
                        if face_group[usize::from(*j)] {
                            *w += above * *w / face;
                        }
                    }
                } else {
                    sum.push((head, above));
                }
            }
            let mut carriers: Vec<usize> = pulls.iter().map(|p| p.1).collect();
            carriers.sort_unstable();
            carriers.dedup();
            for c in carriers {
                let Some(at) = sum.iter().position(|(j, _)| usize::from(*j) == c) else { continue };
                let carried = sum[at].1;
                let total: f64 = pulls.iter().filter(|p| p.1 == c).map(|p| p.2).sum();
                sum[at].1 = carried * (1.0 - total.min(1.0));
                for &(bone, _, w) in pulls.iter().filter(|p| p.1 == c) {
                    sum.push((skin::skin_index(bone), carried * w / total.max(1.0)));
                }
            }
            *inf = skin::normalize_soft(sum);
        }
    }
    // Hand vertices: the share of the hand's joints, from the hand of the
    // sweep that owns most of the vertex.
    if let Some(h) = &hand {
        for (v, inf) in influences.iter_mut().enumerate() {
            let owner = owners
                .iter()
                .zip(&shares)
                .filter(|(o, _)| !o.hand.is_empty())
                .max_by(|a, b| a.1[v].x.total_cmp(&b.1[v].x));
            if let Some((o, c)) = owner
                && c[v].x > 1e-9
            {
                *inf = with_hand(*inf, &h[v], &o.hand);
            }
        }
    }

    // One part per material; after subdivision every face is a quad, so
    // triangles come two per face.
    let mut out: BTreeMap<usize, (BuiltPart, VertexIndex)> = BTreeMap::new();
    let open = hidden.iter().any(|&h| h);
    for (k, corners) in mesh.triangle_corners(&limit.positions).into_iter().enumerate() {
        if covered_here {
            skin.full.triangles.push(corners.map(|h| mesh.corner_vertex(h)));
            skin.tri_face.push(origin[k / 2]);
            skin.tri_uvs.push(corners.map(|h| uvs[h as usize]));
        }
        if hidden[k / 2] {
            continue;
        }
        let material = face_material
            .get(k / 2)
            .copied()
            .flatten()
            .unwrap_or(owners[face_owner[k / 2] as usize].material);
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
        let owner = &owners[face_owner[k / 2] as usize];
        part.tri_part.push(owner.part as u32 | if owner.mirrored { facing::MIRRORED } else { 0 });
    }
    if covered_here {
        skin.full.positions = limit.positions.clone();
        skin.full.normals = limit.normals.clone();
        skin.full.influences = influences.clone();
        skin.stack = vec![0.0; limit.positions.len()];
    }
    let parts = out
        .into_values()
        .map(|(mut p, _)| {
            p.open = open;
            p
        })
        .collect();
    Ok((parts, skin))
}

/// Which cage vertices of `skin` a cover's stretches cover.
///
/// Each stretch's ends move to the nearest ring of the sweep that was
/// built: a hem ring that falls where a joined limb's hole is cut moves to
/// the hole's edge, and the stretch follows it.
fn covered_mask(ch: &Character, shell: &file::Shell, skin: &HubSkin) -> Vec<bool> {
    let spines: BTreeMap<usize, Spine> = shell
        .cover
        .iter()
        .flatten()
        .map(|c| (c.part, Spine::new(&ch.parts[c.part].spine)))
        .collect();
    let snap = |part: usize, t: f64| -> f64 {
        (0..skin.t.len())
            .filter(|&v| skin.part[v] == Some(part))
            .map(|v| skin.t[v])
            .min_by(|a, b| (a - t).abs().total_cmp(&(b - t).abs()).then(a.total_cmp(b)))
            .unwrap_or(t)
    };
    let ends: Vec<Option<[f64; 2]>> = shell.cover.iter().map(|c| c.map(|c| [snap(c.part, c.t[0]), snap(c.part, c.t[1])])).collect();
    let covered: Vec<bool> = (0..skin.positions.len())
        .map(|v| {
            let Some(part) = skin.part[v] else { return false };
            let t = skin.t[v];
            shell.cover.iter().zip(&ends).filter_map(|(c, e)| c.zip(*e)).filter(|(c, _)| c.part == part).any(|(c, [t0, t1])| {
                if t < t0 - 1e-9 || t > t1 + 1e-9 {
                    return false;
                }
                // A stretch that leaves out the mirror image covers only
                // the side its part is on.
                if let Some(side) = c.only
                    && skin.positions[v].x * side <= 0.0
                {
                    return false;
                }
                let Some([a0, a1]) = c.angle else { return true };
                let spine = &spines[&part];
                let f = spine.frame(t);
                let d = skin.positions[v] - f.centre;
                let (x, y) = (d.dot(spine.direction(&f, 0.0)), d.dot(spine.direction(&f, 90.0)));
                let a = y.atan2(x).to_degrees();
                let a = a0 + (a - a0).rem_euclid(360.0);
                a <= a1 + 1e-9
            })
        })
        .collect();
    covered
}

/// Whether part `q` lies on the finished skin of surface `host`: a cover
/// over it, or a strap round it.
fn lies_on(q: &Part, host: usize) -> bool {
    q.shell.is_some_and(|s| s.is_cover() && s.host == host) || q.strap.as_ref().is_some_and(|s| s.host == host)
}

/// The nearest point to `q` on triangle `t`, as barycentric weights.
fn nearest_on_triangle(q: DVec3, t: [DVec3; 3]) -> DVec3 {
    let (a, b, c) = (t[0], t[1], t[2]);
    let (ab, ac, ap) = (b - a, c - a, q - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return DVec3::X;
    }
    let bp = q - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return DVec3::Y;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return DVec3::new(1.0 - v, v, 0.0);
    }
    let cp = q - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return DVec3::Z;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return DVec3::new(1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return DVec3::new(0.0, 1.0 - w, w);
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    DVec3::new(1.0 - v - w, v, w)
}

/// A Catmull-Rom point between `b` and `c` at `f`.
fn catmull<T>(a: T, b: T, c: T, d: T, f: f64) -> T
where
    T: Copy + std::ops::Mul<f64, Output = T> + std::ops::Add<Output = T> + std::ops::Sub<Output = T>,
{
    let f2 = f * f;
    let f3 = f2 * f;
    (b * 2.0 + (c - a) * f + (a * 2.0 - b * 5.0 + c * 4.0 - d) * f2 + (b * 3.0 - a - c * 3.0 + d) * f3) * 0.5
}

/// Corners round a strap's cross-section, as (across, out) in its half
/// width and half thickness, with the bevel at each corner.
const STRAP_RING: [(f64, f64); 8] = [
    (1.0, 0.5),
    (0.8, 1.0),
    (-0.8, 1.0),
    (-1.0, 0.5),
    (-1.0, -0.5),
    (-0.8, -1.0),
    (0.8, -1.0),
    (1.0, -0.5),
];

/// A strap: a band along a closed path round a joined surface, lying `gap`
/// above the skin and the covers on it there, its weights blended from the
/// skin under it, so it moves as that skin does.
fn strap_part(ch: &Character, index: usize, skin: &HubSkin) -> BuiltPart {
    let part = &ch.parts[index];
    let s = part.strap.as_ref().expect("a strap");
    let host = &ch.parts[s.part];
    let spine = Spine::new(&host.spine);
    let (first, last) = (host.sections[0].t, host.sections[host.sections.len() - 1].t);
    let n = s.path.len() as isize;
    let ctrl = |k: isize| -> DVec2 {
        let m = k.rem_euclid(n) as usize;
        DVec2::new(s.path[m][0], s.path[m][1] + 360.0 * k.div_euclid(n) as f64)
    };
    // Through every path point, back to the first a turn later.
    let at = |u: f64| -> DVec2 {
        let k = u.floor() as isize;
        catmull(ctrl(k - 1), ctrl(k), ctrl(k + 1), ctrl(k + 2), u - k as f64)
    };
    let on = |ta: DVec2| {
        let t = ta.x.clamp(first, last);
        geometry::surface_at(host, &spine, t, geometry::phi_of(host, &spine, t, ta.y))
    };
    let dense = 64 * n as usize;
    let mut along = vec![0.0];
    let mut prev = on(at(0.0));
    for i in 1..=dense {
        let q = on(at(i as f64 * n as f64 / dense as f64));
        along.push(along[i - 1] + prev.distance(q));
        prev = q;
    }
    let total = along[dense];
    let step = (0.5 * s.width).clamp(0.004, 0.02);
    let count = ((total / step).ceil() as usize).max(24);
    let full = &skin.full;
    // Each sample: its point on the finished skin, the normal there, the
    // height of the covers, and the skin's weights.
    let samples: Vec<(DVec3, DVec3, Influence)> = (0..count)
        .map(|i| {
            let want = total * i as f64 / count as f64;
            let j = along.partition_point(|&d| d < want).clamp(1, dense);
            let f = if along[j] > along[j - 1] { (want - along[j - 1]) / (along[j] - along[j - 1]) } else { 0.0 };
            let u = ((j - 1) as f64 + f) * n as f64 / dense as f64;
            let p = on(at(u));
            let mut best = (f64::INFINITY, 0usize, DVec3::X);
            for (k, t) in full.triangles.iter().enumerate() {
                let tri = t.map(|v| full.positions[v as usize]);
                // Cheap rejection before the exact test.
                if tri.iter().all(|v| v.distance_squared(p) > best.0 + 1e-2) && best.0 < f64::INFINITY {
                    continue;
                }
                let b = nearest_on_triangle(p, tri);
                let d = (tri[0] * b.x + tri[1] * b.y + tri[2] * b.z).distance_squared(p);
                if d < best.0 {
                    best = (d, k, b);
                }
            }
            let (_, k, b) = best;
            let t = full.triangles[k].map(|v| v as usize);
            let w = [b.x, b.y, b.z];
            let q: DVec3 = (0..3).map(|c| full.positions[t[c]] * w[c]).sum();
            let nrm = (0..3).map(|c| full.normals[t[c]] * w[c]).sum::<DVec3>().normalize_or(DVec3::Y);
            let height: f64 = (0..3).map(|c| skin.stack[t[c]] * w[c]).sum();
            let inf = skin::mix(&[(w[0], full.influences[t[0]]), (w[1], full.influences[t[1]]), (w[2], full.influences[t[2]])]);
            (q + nrm * (height + s.gap + 0.5 * s.thickness), nrm, inf)
        })
        .collect();
    let (hw, ht) = (0.5 * s.width, 0.5 * s.thickness);
    let mut out = BuiltPart {
        material: part.material,
        ..Default::default()
    };
    let ring = STRAP_RING.len();
    // u by length round the band's cross-section, v by length along it.
    let corner = |k: usize| DVec2::new(STRAP_RING[k % ring].0 * hw, STRAP_RING[k % ring].1 * ht);
    let mut round = vec![0.0];
    for k in 0..ring {
        round.push(round[k] + corner(k).distance(corner(k + 1)));
    }
    let perimeter = round[ring];
    // One more ring and column than the band has, for the UV seams.
    for i in 0..=count {
        let (c, nrm, inf) = samples[i % count];
        let tangent = (samples[(i + 1) % count].0 - samples[(i + count - 1) % count].0).normalize_or(DVec3::X);
        let up = (nrm - tangent * nrm.dot(tangent)).normalize_or(DVec3::Y);
        let side = tangent.cross(up);
        for k in 0..=ring {
            let (a, b) = STRAP_RING[k % ring];
            out.positions.push(c + side * (a * hw) + up * (b * ht));
            out.normals.push((side * a + up * b * 2.0).normalize());
            out.uvs.push(DVec2::new(round[k] / perimeter, i as f64 / count as f64 * total / perimeter));
            out.influences.push(inf);
            out.surface_vertex.push(((i % count) * ring + k % ring) as u32);
        }
    }
    let row = ring as u32 + 1;
    for i in 0..count as u32 {
        for k in 0..ring as u32 {
            let (a, b) = (i * row + k, i * row + k + 1);
            let (c, d) = (a + row, b + row);
            out.triangles.push([a, b, d]);
            out.triangles.push([a, d, c]);
        }
    }
    // Faces out: if the first quad faces in, every quad does.
    let t = out.triangles[0].map(|v| out.positions[v as usize]);
    if (t[1] - t[0]).cross(t[2] - t[0]).dot(out.normals[0]) < 0.0 {
        for t in &mut out.triangles {
            t.swap(1, 2);
        }
    }
    out
}

/// Vertices between two columns of a cloth, and between two rows.
const CLOTH_ACROSS: usize = 4;
const CLOTH_DOWN: usize = 5;

/// A cloth: a sheet through its columns' joints, `thickness` thick, two
/// sided with a flat rim. Each vertex blends the two columns beside it, and
/// along each the bones whose middles it lies between, the top row on the
/// joint the cloth hangs from.
fn cloth_part(ch: &Character, index: usize) -> BuiltPart {
    let part = &ch.parts[index];
    let c = part.cloth.as_ref().expect("a cloth");
    let cols = c.columns.len();
    let rows = c.paths[0].len() - 1;
    let nu = (cols - 1) * CLOTH_ACROSS + 1;
    let nv = rows * CLOTH_DOWN + 1;
    let column_at = |k: isize, y: f64| -> DVec3 {
        let k = k.clamp(0, cols as isize - 1) as usize;
        let path = &c.paths[k];
        let r = (y.floor() as isize).clamp(0, rows as isize - 1);
        let f = y - r as f64;
        let p = |i: isize| path[i.clamp(0, rows as isize) as usize];
        catmull(p(r - 1), p(r), p(r + 1), p(r + 2), f)
    };
    let point = |x: f64, y: f64| -> DVec3 {
        let k = (x.floor() as isize).clamp(0, cols as isize - 2);
        catmull(column_at(k - 1, y), column_at(k, y), column_at(k + 1, y), column_at(k + 2, y), x - k as f64)
    };
    let grid: Vec<DVec3> = (0..nv)
        .flat_map(|j| (0..nu).map(move |i| (i, j)))
        .map(|(i, j)| point(i as f64 / CLOTH_ACROSS as f64, j as f64 / CLOTH_DOWN as f64))
        .collect();
    let g = |i: usize, j: usize| grid[j * nu + i];
    // The way out of the sheet, away from the body it hangs on.
    let out_at = |i: usize| {
        let x = i as f64 / CLOTH_ACROSS as f64;
        let k = (x.floor() as usize).min(cols - 2);
        let f = x - k as f64;
        c.out[k] * (1.0 - f) + c.out[k + 1] * f
    };
    let normals: Vec<DVec3> = (0..nv)
        .flat_map(|j| (0..nu).map(move |i| (i, j)))
        .map(|(i, j)| {
            let du = g((i + 1).min(nu - 1), j) - g(i.saturating_sub(1), j);
            let dv = g(i, (j + 1).min(nv - 1)) - g(i, j.saturating_sub(1));
            let n = du.cross(dv).normalize_or(out_at(i));
            if n.dot(out_at(i)) < 0.0 { -n } else { n }
        })
        .collect();
    let joint = |k: usize, r: isize| -> usize { if r < 0 { c.anchor } else { c.columns[k][(r as usize).min(rows - 1)] } };
    let weights: Vec<Influence> = (0..nv)
        .flat_map(|j| (0..nu).map(move |i| (i, j)))
        .map(|(i, j)| {
            let x = i as f64 / CLOTH_ACROSS as f64;
            let k0 = (x.floor() as usize).min(cols - 2);
            let fx = x - k0 as f64;
            // Bone r runs from row r to row r + 1; between two bones'
            // middles a vertex blends them. The top row hangs on the anchor.
            let yb = j as f64 / CLOTH_DOWN as f64 - 0.5;
            let r0 = (yb.floor() as isize).clamp(-1, rows as isize - 1);
            let fr = (yb - r0 as f64).clamp(0.0, 1.0);
            let r1 = (r0 + 1).min(rows as isize - 1);
            skin::mix(&[
                ((1.0 - fx) * (1.0 - fr), Influence::single(joint(k0, r0))),
                ((1.0 - fx) * fr, Influence::single(joint(k0, r1))),
                (fx * (1.0 - fr), Influence::single(joint(k0 + 1, r0))),
                (fx * fr, Influence::single(joint(k0 + 1, r1))),
            ])
        })
        .collect();
    let half = 0.5 * c.thickness;
    let mut out = BuiltPart {
        material: part.material,
        marks: c.marks.clone(),
        ..Default::default()
    };
    let count = (nu * nv) as u32;
    // Outside then inside, the inside's UVs mirrored so they read the same way.
    for side in [1.0, -1.0] {
        for j in 0..nv {
            for i in 0..nu {
                let v = j * nu + i;
                out.positions.push(grid[v] + normals[v] * (side * half));
                out.normals.push(normals[v] * side);
                let u = i as f64 / (nu - 1) as f64;
                out.uvs.push(DVec2::new(if side > 0.0 { u } else { 1.0 - u }, j as f64 / (nv - 1) as f64));
                out.influences.push(weights[v]);
                out.surface_vertex.push(if side > 0.0 { v as u32 } else { count + v as u32 });
            }
        }
    }
    let id = |side: u32, i: usize, j: usize| side * count + (j * nu + i) as u32;
    for j in 0..nv - 1 {
        for i in 0..nu - 1 {
            let (a, b, c2, d) = (id(0, i, j), id(0, i + 1, j), id(0, i + 1, j + 1), id(0, i, j + 1));
            out.triangles.push([a, d, c2]);
            out.triangles.push([a, c2, b]);
            let (a, b, c2, d) = (id(1, i, j), id(1, i + 1, j), id(1, i + 1, j + 1), id(1, i, j + 1));
            out.triangles.push([a, c2, d]);
            out.triangles.push([a, b, c2]);
        }
    }
    // The rim: round the outline, outside to inside, flat-shaded on copies.
    let outline: Vec<(usize, usize)> = (0..nu - 1)
        .map(|i| (i, 0))
        .chain((0..nv - 1).map(|j| (nu - 1, j)))
        .chain((1..nu).rev().map(|i| (i, nv - 1)))
        .chain((1..nv).rev().map(|j| (0, j)))
        .collect();
    let m = outline.len();
    for e in 0..m {
        let (a, b) = (outline[e], outline[(e + 1) % m]);
        let (va, vb) = (a.1 * nu + a.0, b.1 * nu + b.0);
        let along = grid[vb] - grid[va];
        let face = along.cross(normals[va] + normals[vb]).normalize_or(DVec3::X);
        let base = out.positions.len() as u32;
        for (v, side) in [(va, 1.0), (vb, 1.0), (vb, -1.0), (va, -1.0)] {
            out.positions.push(grid[v] + normals[v] * (side * half));
            out.normals.push(face);
            out.uvs.push(DVec2::ZERO);
            out.influences.push(weights[v]);
            out.surface_vertex.push(if side > 0.0 { v as u32 } else { count + v as u32 });
        }
        out.triangles.push([base, base + 1, base + 2]);
        out.triangles.push([base, base + 2, base + 3]);
    }
    // Faces out: if the outside's first triangle faces in, flip them all.
    let t = out.triangles[0].map(|v| out.positions[v as usize]);
    if (t[1] - t[0]).cross(t[2] - t[0]).dot(out.normals[out.triangles[0][0] as usize]) < 0.0 {
        for t in &mut out.triangles {
            t.swap(1, 2);
        }
    }
    out
}

/// Segments round a cover's rolled hem, from its outside to its inside.
const HEM_SEGMENTS: usize = 4;

/// A cover: the finished skin under its stretches (the triangles from cage
/// faces whose corners it all covers), moved out along the skin's normals.
/// Built on the finished skin rather than its cage, it keeps its gap
/// everywhere, however few cage faces the skin has. Covers lie on each
/// other in the order they are listed: each stands `offset` above the
/// covers before it, which `skin.stack` records. Where a later cover lies
/// over it all round, a cover is left out, as skin is under clothes, so
/// only the outermost layer is built there. A cover is one-sided: its hem
/// rolls under in a half-ellipse, jutting past it by half the thickness at
/// `rim_crease` 0, less as the crease rises, to a flat band at 4. A
/// following cover's vertices take the weights of the skin vertex each was
/// raised from, so it moves as the skin does; a rigid one follows its joint.
fn cover_part(ch: &Character, index: usize, skin: &mut HubSkin) -> Result<BuiltPart, String> {
    let part = &ch.parts[index];
    let shell = part.shell.expect("a cover is a shell");
    let whole_of = |s: &file::Shell, skin: &HubSkin| -> Vec<bool> {
        let covered = covered_mask(ch, s, skin);
        skin.faces.iter().map(|f| f.iter().all(|&v| covered[v as usize])).collect()
    };
    let whole = whole_of(&shell, skin);
    let mut around: Vec<Vec<usize>> = vec![Vec::new(); skin.positions.len()];
    for (fi, f) in skin.faces.iter().enumerate() {
        for &v in f {
            around[v as usize].push(fi);
        }
    }
    // Faces that a later cover lies over, with every face around them.
    let mut deep = vec![false; skin.faces.len()];
    for later in ch.parts[index + 1..].iter().filter_map(|q| q.shell).filter(|s| s.is_cover() && s.host == shell.host) {
        let w = whole_of(&later, skin);
        for (fi, f) in skin.faces.iter().enumerate() {
            if w[fi] && f.iter().all(|&v| around[v as usize].iter().all(|&g| w[g])) {
                deep[fi] = true;
            }
        }
    }
    let full = &skin.full;
    let tris: Vec<usize> = (0..full.triangles.len()).filter(|&k| whole[skin.tri_face[k] as usize]).collect();
    if tris.is_empty() {
        return Err("covers no whole face of the skin; widen its stretches".to_string());
    }
    let shown: Vec<usize> = tris.iter().copied().filter(|&k| !deep[skin.tri_face[k] as usize]).collect();
    let n_skin = full.positions.len() as u32;
    let half = 0.5 * shell.thickness;
    let stack = &skin.stack;
    let normal = |v: u32| full.normals[v as usize].normalize_or(DVec3::Y);
    // A rigid cover follows its joint, or that joint's mirror image where
    // the cover lies on the other side.
    let side_of = |id: &str| if id.ends_with("_l") { 1.0 } else if id.ends_with("_r") { -1.0 } else { 0.0 };
    let influence = |v: u32| {
        if part.bind == BindMode::Rigid {
            let j = part.joints[0];
            let x = full.positions[v as usize].x;
            let flip = side_of(&ch.joints[j].id) * x < 0.0;
            Influence::single(if flip { ch.mirror_of[j] } else { j })
        } else {
            full.influences[v as usize]
        }
    };
    let mut out = BuiltPart {
        material: part.material,
        open: true,
        ..Default::default()
    };
    let push = |out: &mut BuiltPart, q: DVec3, n: DVec3, uv: DVec2, v: u32, id: u32| {
        out.positions.push(q);
        out.normals.push(n);
        out.uvs.push(uv);
        out.influences.push(influence(v));
        out.surface_vertex.push(id);
        (out.positions.len() - 1) as u32
    };
    // The outside: one vertex per (skin vertex, UV), as on the skin.
    let mut index_of: HashMap<(u32, u64, u64), u32> = HashMap::new();
    for &k in &shown {
        let mut t = [0u32; 3];
        for c in 0..3 {
            let v = full.triangles[k][c];
            let uv = skin.tri_uvs[k][c];
            t[c] = *index_of.entry((v, uv.x.to_bits(), uv.y.to_bits())).or_insert_with(|| {
                let n = normal(v);
                let lift = stack[v as usize] + shell.offset + shell.thickness;
                push(&mut out, full.positions[v as usize] + n * lift, n, uv, v, v)
            });
        }
        out.triangles.push(t);
        out.tri_part.push(facing::over(index as u32, skin.face_label[skin.tri_face[k] as usize]));
    }
    // The hem: edges of the whole cover with no covered triangle on their
    // other side, as they run round the outside; rolled where they show.
    let edges_of = |set: &[usize]| -> HashSet<(u32, u32)> {
        let mut e = HashSet::new();
        for &k in set {
            let t = full.triangles[k];
            for c in 0..3 {
                e.insert((t[c], t[(c + 1) % 3]));
            }
        }
        e
    };
    let edges = edges_of(&tris);
    let shown_edges = edges_of(&shown);
    let mut outline: Vec<(u32, u32)> = edges.iter().filter(|&&(a, b)| !edges.contains(&(b, a))).copied().collect();
    outline.sort_unstable();
    let mut starts: HashMap<u32, usize> = HashMap::new();
    for &(a, _) in &outline {
        *starts.entry(a).or_default() += 1;
    }
    if starts.values().any(|&n| n > 1) {
        return Err("its outline touches itself at a corner; move a stretch's ends a little".to_string());
    }
    outline.retain(|e| shown_edges.contains(e));
    // Each hem vertex's way out of the cover, along the skin.
    let mut away: BTreeMap<u32, DVec3> = BTreeMap::new();
    for &(a, b) in &outline {
        let along = (full.positions[b as usize] - full.positions[a as usize]).normalize_or_zero();
        for v in [a, b] {
            *away.entry(v).or_insert(DVec3::ZERO) += along.cross(normal(v));
        }
    }
    let round = (1.0 - shell.rim_crease / 4.0).clamp(0.0, 1.0);
    let reach = half * round;
    let segments = if round > 0.0 { HEM_SEGMENTS } else { 1 };
    let mut ring: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (&v, &a) in &away {
        let n = normal(v);
        let a = (a - n * a.dot(n)).normalize_or_zero();
        let base = full.positions[v as usize] + n * (stack[v as usize] + shell.offset + half);
        let ids: Vec<u32> = (0..=segments)
            .map(|j| {
                let th = std::f64::consts::PI * j as f64 / segments as f64;
                let (sin, cos) = th.sin_cos();
                let q = base + n * (half * cos) + a * (reach * sin);
                let nn = if round > 0.0 { (n * (reach * cos) + a * (half * sin)).normalize_or(a) } else { a };
                // The first ring is the outside's edge, so the two join.
                let id = if j == 0 { v } else { v + j as u32 * n_skin };
                push(&mut out, q, nn, DVec2::ZERO, v, id)
            })
            .collect();
        ring.insert(v, ids);
    }
    for &(a, b) in &outline {
        let (ra, rb) = (&ring[&a], &ring[&b]);
        for j in 0..segments {
            out.triangles.push([rb[j], ra[j], ra[j + 1]]);
            out.triangles.push([rb[j], ra[j + 1], rb[j + 1]]);
            out.tri_part.extend([index as u32; 2]);
        }
    }
    // The next cover lies on this one, and a little past its hem, where
    // the hem rolls out.
    let near: Vec<bool> = (0..skin.faces.len())
        .map(|fi| whole[fi] || skin.faces[fi].iter().any(|&v| around[v as usize].iter().any(|&g| whole[g])))
        .collect();
    let rise = shell.offset + shell.thickness;
    let mut top = skin.stack.clone();
    for (k, t) in full.triangles.iter().enumerate() {
        if near[skin.tri_face[k] as usize] {
            for &v in t {
                top[v as usize] = top[v as usize].max(skin.stack[v as usize] + rise);
            }
        }
    }
    skin.stack = top;
    Ok(out)
}

/// The band where a vertex changes from the head to the jaw widens by this
/// share of how far it is from the middle of the mouth, past this share of
/// the mouth's half-width, so the corners and cheeks stretch smoothly while
/// the lips part.
const JAW_SPREAD: f64 = 0.5;
const JAW_LIPS: f64 = 0.5;
/// The jaw's share fades from 0 to 1 between this share of the head's
/// radius behind its hinge and as far in front of it.
const JAW_BACK: f64 = 0.35;

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How much each head vertex follows the jaw that opens its mouth.
///
/// The mouth line runs across the opening, square to the way down. Below it
/// a vertex follows the jaw, above it the head. Across the middle of the
/// opening the change takes less than the lips' half-height, so the lips
/// part; toward the corners and past them it widens, so they stretch. Behind the hinge the
/// head keeps everything, so only the front of the head drops. The mouth's
/// lining, inside, is split the same way and stretches open.
fn jaw_shares(ch: &Character, jaw: file::Jaw, positions: &[DVec3]) -> Vec<f64> {
    let s = &ch.sockets[jaw.socket];
    let host = &ch.parts[s.host];
    let spine = Spine::new(&host.spine);
    let phi = geometry::phi_of(host, &spine, s.t, s.angle_deg);
    let centre = geometry::surface_at(host, &spine, s.t, phi);
    let normal = geometry::surface_normal(host, &spine, s.t, phi);
    // Down across the face: world down, flattened onto the opening.
    let mut down = DVec3::NEG_Y - normal * DVec3::NEG_Y.dot(normal);
    if down.length() < 1e-6 {
        down = -spine.frame(s.t).tangent;
    }
    let down = down.normalize();
    let side = normal.cross(down).normalize();
    let front = (normal - down * normal.dot(down)).normalize();
    let hinge = ch.joints[jaw.joint].world;
    let [sx, sy] = geometry::scale_at(host, s.t);
    let radius = sx.max(sy);
    let [half_w, half_h] = s.half;
    positions
        .iter()
        .map(|&p| {
            let o = p - centre;
            let band = 0.5 * half_h + JAW_SPREAD * (o.dot(side).abs() - JAW_LIPS * half_w).max(0.0);
            let below = smoothstep(-band, band, o.dot(down));
            let ahead = smoothstep(-JAW_BACK * radius, JAW_BACK * radius, (p - hinge).dot(front));
            below * ahead
        })
        .collect()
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
        covers: part.covers,
        open: part.open,
        colors: part.colors.clone(),
        tone: part.tone.clone(),
        occlusion: part.occlusion.clone(),
        edge: part.edge.clone(),
        tangents: part.tangents.iter().map(|t| [-t[0], t[1], t[2], -t[3]]).collect(),
        marks: part.marks.clone(),
        eye: part.eye.map(|e| e.mirrored()),
        tri_part: part.tri_part.iter().map(|&t| facing::mirrored(t)).collect(),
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

    const GOLEM: &str = include_str!("../examples/golem.toml");

    #[test]
    fn the_head_below_the_mouth_follows_the_jaw() {
        let (ch, _) = file::parse(GOLEM).unwrap();
        let jaw = ch.jaw.unwrap();
        let s = &ch.sockets[jaw.socket];
        let head = &ch.parts[s.host];
        let spine = Spine::new(&head.spine);
        let phi = geometry::phi_of(head, &spine, s.t, s.angle_deg);
        let mouth = geometry::surface_at(head, &spine, s.t, phi);
        let out = geometry::surface_normal(head, &spine, s.t, phi);
        let at = |dy: f64, dz: f64| mouth + DVec3::new(0.0, dy, 0.0) + out * dz;
        let shares = jaw_shares(&ch, jaw, &[at(-0.03, 0.0), at(0.03, 0.0), at(-0.016, 0.0), at(0.016, 0.0), at(-0.03, -0.25)]);
        // Chin follows, brow stays; the lips part; the back of the head stays.
        assert!(shares[0] > 0.999 && shares[1] < 1e-3, "{shares:?}");
        assert!(shares[2] > 0.999 && shares[3] < 1e-3, "{shares:?}");
        assert!(shares[4] < 1e-3, "{shares:?}");
    }

    #[test]
    fn oval_parts_are_built_more_coarsely_to_fit_the_budget() {
        let fine = compile(GOLEM).unwrap().report;
        let tight = GOLEM.replace("target_height_m = 1.74\n", "target_height_m = 1.74\ntri_budget = 20000\n");
        let coarse = compile(&tight).unwrap().report;
        assert!(coarse.tris <= 20_000 && coarse.tris > 15_000, "{}", coarse.tris);
        assert!(coarse.tolerance_mm.unwrap() > fine.tolerance_mm.unwrap());
        assert!(fine.tris <= file::MAX_TRI_BUDGET as usize);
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
            for p in build_hub(&ch, 0).unwrap().0 {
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
        let built = build_hub(&ch, 0).unwrap().0;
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
    fn a_following_shell_takes_the_weights_of_the_skin_under_it() {
        // A strip of skin along x, from joint 1 at x = 0 to joint 2 at x = 2.
        let skin = BuiltPart {
            positions: vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(2.0, 0.0, 0.0),
                DVec3::new(0.0, 0.0, 1.0),
                DVec3::new(2.0, 0.0, 1.0),
            ],
            influences: vec![
                skin::rigid(1, 1)[0],
                skin::rigid(2, 1)[0],
                skin::rigid(1, 1)[0],
                skin::rigid(2, 1)[0],
            ],
            triangles: vec![[0, 2, 1], [1, 2, 3]],
            surface: 3,
            ..Default::default()
        };
        let other = BuiltPart {
            positions: vec![DVec3::new(1.0, 0.05, 0.5)],
            influences: vec![skin::rigid(7, 1)[0]],
            surface: 4,
            ..Default::default()
        };
        // Shell points a little above the skin: a quarter, half and all the
        // way along it, and one past its end.
        let mut shell = BuiltPart {
            positions: vec![
                DVec3::new(0.5, 0.02, 0.5),
                DVec3::new(1.0, 0.02, 0.5),
                DVec3::new(2.0, 0.02, 0.5),
                DVec3::new(2.5, 0.02, 0.5),
            ],
            influences: vec![skin::rigid(0, 1)[0]; 4],
            ..Default::default()
        };
        follow_skin(&mut shell, &[skin, other], 3);
        let weight = |i: &Influence, j: u8| (0..4).filter(|&k| i.joints[k] == j).map(|k| f64::from(i.weights[k])).sum::<f64>();
        for (v, want) in [(0, 0.25), (1, 0.5), (2, 1.0), (3, 1.0)] {
            let i = &shell.influences[v];
            assert!((weight(i, 2) - want).abs() < 1e-6, "vertex {v}: {i:?}");
            assert!((weight(i, 1) + weight(i, 2) - 1.0).abs() < 1e-6, "vertex {v}: {i:?}");
        }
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
            covers: None,
            open: false,
            colors: Vec::new(),
            tone: Vec::new(),
            occlusion: Vec::new(),
            edge: Vec::new(),
            tangents: Vec::new(),
            marks: Vec::new(),
            eye: None,
            tri_part: Vec::new(),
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
