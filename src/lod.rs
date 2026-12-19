//! Lower detail levels: the finished mesh with its cheapest edges
//! collapsed, until each level has about half the triangles of the one
//! before.
//!
//! An edge collapse moves one end of an edge onto the other and drops the
//! two triangles between them (a half-edge collapse), so every vertex left
//! keeps its own position, UVs, normal and weights: nothing is averaged.
//! Collapses are ordered by the quadric error they add (the summed squared
//! distance to the planes of the triangles each vertex has absorbed), and
//! one is made only if
//!
//! - the vertex that moves is not on an open edge, so holes, hems and
//!   sheet rims keep their outline;
//! - every UV or material piece the moving vertex belongs to also holds
//!   the edge, so a seam is only ever collapsed along itself;
//! - the surface stays manifold (the two ends share no neighbour besides
//!   the triangles between them); and
//! - no triangle flips, in space or in UV.
//!
//! Vertices are joined across a surface's parts by their surface vertex,
//! so a joined mesh split by material or UV seam is simplified as one.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use glam::{DVec2, DVec3};

use crate::BuiltPart;

/// A symmetric 4x4 quadric, as its ten distinct entries.
#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    /// The plane through `p` with unit normal `n`, weighted by `w`.
    fn plane(n: DVec3, p: DVec3, w: f64) -> Quadric {
        let d = -n.dot(p);
        let (a, b, c) = (n.x, n.y, n.z);
        Quadric([a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d].map(|v| v * w))
    }

    fn add(&mut self, o: &Quadric) {
        for k in 0..10 {
            self.0[k] += o.0[k];
        }
    }

    fn error(&self, p: DVec3) -> f64 {
        let q = &self.0;
        let (x, y, z) = (p.x, p.y, p.z);
        q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x + q[4] * y * y + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9]
    }
}

/// A candidate collapse: `from` moves onto `to`.
#[derive(PartialEq)]
struct Candidate {
    cost: f64,
    from: u32,
    to: u32,
    /// The two ends' versions when it was costed; stale if either changed.
    stamp: (u32, u32),
}

impl Eq for Candidate {}

impl Ord for Candidate {
    fn cmp(&self, o: &Self) -> Ordering {
        // Cheapest first, ties by index, so the order never depends on how
        // the heap happens to hold them.
        o.cost.total_cmp(&self.cost).then(o.from.cmp(&self.from)).then(o.to.cmp(&self.to))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

struct Mesh<'a> {
    parts: &'a [BuiltPart],
    /// Each wedge (a part's vertex): its part and index, and its point.
    wedges: Vec<(usize, u32)>,
    point_of: Vec<u32>,
    /// Each point (vertices joined across a surface): where it is, its
    /// quadric, its wedges, the triangles round it, whether it is on an
    /// open edge, its version, and whether it is gone.
    at: Vec<DVec3>,
    quadric: Vec<Quadric>,
    point_wedges: Vec<Vec<u32>>,
    around: Vec<Vec<u32>>,
    locked: Vec<bool>,
    version: Vec<u32>,
    /// Each triangle: its wedges, and whether it is still there.
    tris: Vec<[u32; 3]>,
    alive: Vec<bool>,
    live: usize,
}

impl<'a> Mesh<'a> {
    fn new(parts: &'a [BuiltPart]) -> Self {
        let mut wedges = Vec::new();
        let mut point_of = Vec::new();
        let mut point_key: BTreeMap<(usize, u32), u32> = BTreeMap::new();
        let mut at = Vec::new();
        let mut wedge_of: Vec<Vec<u32>> = Vec::with_capacity(parts.len());
        for (pi, p) in parts.iter().enumerate() {
            let mut ids = Vec::with_capacity(p.positions.len());
            for v in 0..p.positions.len() {
                let key = (p.surface, p.surface_vertex[v]);
                let point = *point_key.entry(key).or_insert_with(|| {
                    at.push(p.positions[v]);
                    (at.len() - 1) as u32
                });
                ids.push(wedges.len() as u32);
                wedges.push((pi, v as u32));
                point_of.push(point);
            }
            wedge_of.push(ids);
        }
        let n = at.len();
        let mut point_wedges = vec![Vec::new(); n];
        for (w, &pt) in point_of.iter().enumerate() {
            point_wedges[pt as usize].push(w as u32);
        }
        let mut tris = Vec::new();
        for (pi, p) in parts.iter().enumerate() {
            for t in &p.triangles {
                tris.push(t.map(|v| wedge_of[pi][v as usize]));
            }
        }
        let mut around = vec![Vec::new(); n];
        let mut quadric = vec![Quadric::default(); n];
        // Edges by their points, counting the triangles on each.
        let mut edges: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for (k, t) in tris.iter().enumerate() {
            let pts = t.map(|w| point_of[w as usize]);
            let q = pts.map(|p| at[p as usize]);
            let cross = (q[1] - q[0]).cross(q[2] - q[0]);
            let area = 0.5 * cross.length();
            if let Some(normal) = cross.try_normalize() {
                let plane = Quadric::plane(normal, q[0], area);
                for &p in &pts {
                    quadric[p as usize].add(&plane);
                }
            }
            for c in 0..3 {
                around[pts[c] as usize].push(k as u32);
                let (a, b) = (pts[c], pts[(c + 1) % 3]);
                *edges.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        let mut locked = vec![false; n];
        for (&(a, b), &count) in &edges {
            if count != 2 {
                locked[a as usize] = true;
                locked[b as usize] = true;
            }
        }
        let live = tris.len();
        Mesh {
            parts,
            wedges,
            point_of,
            at,
            quadric,
            point_wedges,
            around,
            locked,
            version: vec![0; n],
            alive: vec![true; tris.len()],
            tris,
            live,
        }
    }

    fn point(&self, w: u32) -> u32 {
        self.point_of[w as usize]
    }

    fn uv(&self, w: u32) -> DVec2 {
        let (p, v) = self.wedges[w as usize];
        self.parts[p].uvs[v as usize]
    }

    /// The live triangles round point `p`.
    fn live_around(&self, p: u32) -> impl Iterator<Item = u32> + '_ {
        self.around[p as usize].iter().copied().filter(|&t| self.alive[t as usize])
    }

    fn neighbours(&self, p: u32) -> Vec<u32> {
        let mut out: Vec<u32> = self
            .live_around(p)
            .flat_map(|t| self.tris[t as usize].map(|w| self.point(w)))
            .filter(|&q| q != p)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    fn cost(&self, from: u32, to: u32) -> f64 {
        let mut q = self.quadric[from as usize];
        q.add(&self.quadric[to as usize]);
        q.error(self.at[to as usize])
    }

    /// Where each wedge of `from` goes if `from` collapses onto `to`, or
    /// `None` if the collapse breaks a rule (see the module notes).
    fn plan(&self, from: u32, to: u32) -> Option<Vec<(u32, u32)>> {
        if self.locked[from as usize] {
            return None;
        }
        let shared: Vec<u32> = self
            .live_around(from)
            .filter(|&t| self.tris[t as usize].iter().any(|&w| self.point(w) == to))
            .collect();
        if shared.is_empty() {
            return None;
        }
        // Manifold: the ends' only common neighbours are across the shared
        // triangles.
        let (nf, nt) = (self.neighbours(from), self.neighbours(to));
        let common = nf.iter().filter(|q| nt.binary_search(q).is_ok()).count();
        if common != shared.len() {
            return None;
        }
        // Each wedge of `from` must share a triangle with a wedge of `to`.
        let mut map = Vec::new();
        let used: Vec<u32> = {
            let mut u: Vec<u32> = self
                .live_around(from)
                .flat_map(|t| self.tris[t as usize])
                .filter(|&w| self.point(w) == from)
                .collect();
            u.sort_unstable();
            u.dedup();
            u
        };
        for wf in used {
            let target = self
                .live_around(from)
                .filter(|&t| self.tris[t as usize].contains(&wf))
                .flat_map(|t| self.tris[t as usize])
                .filter(|&w| self.point(w) == to)
                .min()?;
            map.push((wf, target));
        }
        // No triangle that stays may flip, in space or in UV, or collapse.
        let pt = self.at[to as usize];
        for t in self.live_around(from) {
            if shared.contains(&t) {
                continue;
            }
            let tri = self.tris[t as usize];
            let before = tri.map(|w| self.at[self.point(w) as usize]);
            let after = tri.map(|w| if self.point(w) == from { pt } else { self.at[self.point(w) as usize] });
            let (n0, n1) = ((before[1] - before[0]).cross(before[2] - before[0]), (after[1] - after[0]).cross(after[2] - after[0]));
            if n1.length_squared() <= 1e-24 || n0.normalize_or_zero().dot(n1.normalize_or_zero()) < FLIP_COS {
                return None;
            }
            let uv0 = tri.map(|w| self.uv(w));
            let uv1 = tri.map(|w| map.iter().find(|m| m.0 == w).map_or(self.uv(w), |m| self.uv(m.1)));
            let (a0, a1) = ((uv0[1] - uv0[0]).perp_dot(uv0[2] - uv0[0]), (uv1[1] - uv1[0]).perp_dot(uv1[2] - uv1[0]));
            if a0 * a1 <= 0.0 && a0.abs() > 1e-14 {
                return None;
            }
        }
        Some(map)
    }

    fn collapse(&mut self, from: u32, to: u32, map: &[(u32, u32)]) {
        let round: Vec<u32> = self.live_around(from).collect();
        for t in round {
            let tri = &mut self.tris[t as usize];
            if tri.iter().any(|&w| self.point_of[w as usize] == to) {
                self.alive[t as usize] = false;
                self.live -= 1;
                continue;
            }
            for w in tri.iter_mut() {
                if let Some(m) = map.iter().find(|m| m.0 == *w) {
                    *w = m.1;
                }
            }
            self.around[to as usize].push(t);
        }
        let q = self.quadric[from as usize];
        self.quadric[to as usize].add(&q);
        self.version[from as usize] += 1;
        self.version[to as usize] += 1;
        self.around[from as usize].clear();
        let _ = &self.point_wedges;
    }

    fn push(&self, heap: &mut BinaryHeap<Candidate>, p: u32) {
        for q in self.neighbours(p) {
            for (from, to) in [(p, q), (q, p)] {
                if !self.locked[from as usize] {
                    heap.push(Candidate {
                        cost: self.cost(from, to),
                        from,
                        to,
                        stamp: (self.version[from as usize], self.version[to as usize]),
                    });
                }
            }
        }
    }

    /// The live mesh, as parts with only the vertices still used.
    fn snapshot(&self) -> Vec<BuiltPart> {
        let mut out: Vec<BuiltPart> = self
            .parts
            .iter()
            .map(|p| BuiltPart {
                material: p.material,
                surface: p.surface,
                covers: p.covers,
                open: p.open,
                ..Default::default()
            })
            .collect();
        let mut index: Vec<BTreeMap<u32, u32>> = vec![BTreeMap::new(); self.parts.len()];
        for (k, tri) in self.tris.iter().enumerate() {
            if !self.alive[k] {
                continue;
            }
            let pi = self.wedges[tri[0] as usize].0;
            let src = &self.parts[pi];
            let dst = &mut out[pi];
            let t = tri.map(|w| {
                let (_, v) = self.wedges[w as usize];
                *index[pi].entry(v).or_insert_with(|| {
                    let v = v as usize;
                    dst.positions.push(src.positions[v]);
                    dst.normals.push(src.normals[v]);
                    dst.uvs.push(src.uvs[v]);
                    dst.influences.push(src.influences[v]);
                    dst.surface_vertex.push(src.surface_vertex[v]);
                    if !src.colors.is_empty() {
                        dst.colors.push(src.colors[v]);
                    }
                    if !src.tangents.is_empty() {
                        dst.tangents.push(src.tangents[v]);
                    }
                    (dst.positions.len() - 1) as u32
                })
            });
            dst.triangles.push(t);
        }
        out.retain(|p| !p.triangles.is_empty());
        out
    }
}

/// Cosine of the most a kept triangle's normal may turn in one collapse.
const FLIP_COS: f64 = 0.3;

/// Lower detail levels: `count` of them, each with about half the
/// triangles of the one before (fewer collapses if no more are allowed).
pub fn levels(parts: &[BuiltPart], count: u32) -> Vec<Vec<BuiltPart>> {
    if count == 0 {
        return Vec::new();
    }
    let mut mesh = Mesh::new(parts);
    let mut heap = BinaryHeap::new();
    for p in 0..mesh.at.len() as u32 {
        // Each edge once from each side: push from the smaller end only.
        for q in mesh.neighbours(p).into_iter().filter(|&q| q > p) {
            for (from, to) in [(p, q), (q, p)] {
                if !mesh.locked[from as usize] {
                    heap.push(Candidate {
                        cost: mesh.cost(from, to),
                        from,
                        to,
                        stamp: (0, 0),
                    });
                }
            }
        }
    }
    let full = mesh.live;
    let mut out = Vec::new();
    for level in 1..=count {
        let target = full >> level;
        while mesh.live > target {
            let Some(c) = heap.pop() else { break };
            if c.stamp != (mesh.version[c.from as usize], mesh.version[c.to as usize]) {
                continue;
            }
            let Some(map) = mesh.plan(c.from, c.to) else { continue };
            mesh.collapse(c.from, c.to, &map);
            mesh.push(&mut heap, c.to);
        }
        out.push(mesh.snapshot());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skin::Influence;

    /// Half a tube, `n` by `m` quads, as one part.
    fn tube(n: usize, m: usize) -> BuiltPart {
        let mut p = BuiltPart::default();
        let row = n + 1;
        for j in 0..=m {
            for i in 0..=n {
                let a = i as f64 / n as f64 * std::f64::consts::PI;
                p.positions.push(DVec3::new(a.cos(), j as f64 * 0.2, a.sin()));
                p.normals.push(DVec3::new(a.cos(), 0.0, a.sin()));
                p.uvs.push(DVec2::new(i as f64 / n as f64, j as f64 / m as f64));
                p.influences.push(Influence::single(1));
                p.surface_vertex.push((j * row + i) as u32);
            }
        }
        for j in 0..m {
            for i in 0..n {
                let (a, b) = ((j * row + i) as u32, (j * row + i + 1) as u32);
                let (c, d) = (a + row as u32, b + row as u32);
                p.triangles.push([a, c, b]);
                p.triangles.push([b, c, d]);
            }
        }
        p
    }

    #[test]
    fn levels_halve_and_keep_open_rims() {
        let part = tube(32, 32);
        let full = part.triangles.len();
        let lv = levels(std::slice::from_ref(&part), 3);
        assert_eq!(lv.len(), 3);
        let counts: Vec<usize> = lv.iter().map(|l| l.iter().map(|p| p.triangles.len()).sum()).collect();
        for (k, &c) in counts.iter().enumerate() {
            let want = full >> (k + 1);
            assert!(c <= want + 2 && c * 10 >= want * 7, "level {} has {c}, want about {want}", k + 1);
        }
        // The open rims keep every vertex.
        let last = &lv[2][0];
        let rim = |y: f64| last.positions.iter().filter(|p| (p.y - y).abs() < 1e-9).count();
        assert_eq!((rim(0.0), rim(6.4)), (33, 33));
    }
}
