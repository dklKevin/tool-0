//! Half-edge polygon mesh, Catmull-Clark subdivision, and limit-surface evaluation.
//!
//! Meshes here are closed, consistently oriented 2-manifolds: every edge has
//! exactly two faces, and the faces around every vertex form one fan.
//! Edges may carry a semi-sharp crease (DeRose, Kass and Truong 1998): an
//! edge of sharpness `s` follows the sharp rules for `s` levels, blending in
//! the last fraction, then the smooth ones. Boundaries are not built yet.

// Half-edge code indexes several parallel arrays with the same index.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::f64::consts::PI;
use std::fmt;

use glam::{DVec2, DVec3};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeshError {
    FaceTooSmall { face: usize },
    BadIndex { face: usize, vertex: u32 },
    RepeatedVertex { face: usize, vertex: u32 },
    DuplicateEdge { from: u32, to: u32 },
    OpenEdge { from: u32, to: u32 },
    UnusedVertex { vertex: u32 },
    NonManifoldVertex { vertex: u32 },
    NotAllQuads { face: usize },
}

impl fmt::Display for MeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MeshError::FaceTooSmall { face } => write!(f, "face {face} has fewer than 3 corners"),
            MeshError::BadIndex { face, vertex } => write!(f, "face {face} uses missing vertex {vertex}"),
            MeshError::RepeatedVertex { face, vertex } => write!(f, "face {face} uses vertex {vertex} twice"),
            MeshError::DuplicateEdge { from, to } => {
                write!(f, "edge {from}->{to} is used by more than one face, or faces are flipped")
            }
            MeshError::OpenEdge { from, to } => write!(f, "edge {from}->{to} has a face on one side only"),
            MeshError::UnusedVertex { vertex } => write!(f, "vertex {vertex} is not used by any face"),
            MeshError::NonManifoldVertex { vertex } => write!(f, "the faces around vertex {vertex} do not form one fan"),
            MeshError::NotAllQuads { face } => write!(f, "face {face} is not a quad"),
        }
    }
}

/// Limit-surface positions and unit normals, one per mesh vertex.
#[derive(Debug, Clone)]
pub struct Limit {
    pub positions: Vec<DVec3>,
    pub normals: Vec<DVec3>,
}

/// A closed polygon mesh stored as half-edges.
///
/// The half-edges of face `f` are stored contiguously from `face_start[f]`,
/// in the face's counter-clockwise corner order.
#[derive(Debug, Clone)]
pub struct HalfEdgeMesh {
    positions: Vec<DVec3>,
    origin: Vec<u32>,
    next: Vec<u32>,
    prev: Vec<u32>,
    twin: Vec<u32>,
    face_of: Vec<u32>,
    face_start: Vec<u32>,
    face_len: Vec<u32>,
    vert_out: Vec<u32>,
    edge_of: Vec<u32>,
    edge_he: Vec<u32>,
    /// Crease sharpness per edge; 0 is smooth.
    sharpness: Vec<f64>,
}

impl HalfEdgeMesh {
    /// Builds a mesh from vertex positions and counter-clockwise polygons.
    pub fn from_polygons(positions: Vec<DVec3>, faces: &[Vec<u32>]) -> Result<Self, MeshError> {
        let nv = positions.len();
        let nh: usize = faces.iter().map(Vec::len).sum();
        let mut origin = Vec::with_capacity(nh);
        let mut next = Vec::with_capacity(nh);
        let mut prev = Vec::with_capacity(nh);
        let mut face_of = Vec::with_capacity(nh);
        let mut face_start = Vec::with_capacity(faces.len());
        let mut face_len = Vec::with_capacity(faces.len());

        for (f, poly) in faces.iter().enumerate() {
            let n = poly.len();
            if n < 3 {
                return Err(MeshError::FaceTooSmall { face: f });
            }
            for (i, &v) in poly.iter().enumerate() {
                if v as usize >= nv {
                    return Err(MeshError::BadIndex { face: f, vertex: v });
                }
                if poly[..i].contains(&v) {
                    return Err(MeshError::RepeatedVertex { face: f, vertex: v });
                }
            }
            let start = origin.len() as u32;
            face_start.push(start);
            face_len.push(n as u32);
            for (i, &v) in poly.iter().enumerate() {
                origin.push(v);
                next.push(start + ((i + 1) % n) as u32);
                prev.push(start + ((i + n - 1) % n) as u32);
                face_of.push(f as u32);
            }
        }

        // Lookups only, never iterated, so the hash order cannot leak into output.
        let mut directed: HashMap<(u32, u32), u32> = HashMap::with_capacity(nh);
        for h in 0..nh {
            let key = (origin[h], origin[next[h] as usize]);
            if directed.insert(key, h as u32).is_some() {
                return Err(MeshError::DuplicateEdge { from: key.0, to: key.1 });
            }
        }
        let mut twin = vec![0u32; nh];
        for h in 0..nh {
            let (a, b) = (origin[h], origin[next[h] as usize]);
            match directed.get(&(b, a)) {
                Some(&t) => twin[h] = t,
                None => return Err(MeshError::OpenEdge { from: a, to: b }),
            }
        }

        let mut edge_of = vec![u32::MAX; nh];
        let mut edge_he = Vec::with_capacity(nh / 2);
        for h in 0..nh {
            if edge_of[h] == u32::MAX {
                let e = edge_he.len() as u32;
                edge_of[h] = e;
                edge_of[twin[h] as usize] = e;
                edge_he.push(h as u32);
            }
        }

        let mut vert_out = vec![u32::MAX; nv];
        let mut out_count = vec![0usize; nv];
        for h in 0..nh {
            let v = origin[h] as usize;
            if vert_out[v] == u32::MAX {
                vert_out[v] = h as u32;
            }
            out_count[v] += 1;
        }

        let sharpness = vec![0.0; edge_he.len()];
        let mesh = Self {
            positions,
            origin,
            next,
            prev,
            twin,
            face_of,
            face_start,
            face_len,
            vert_out,
            edge_of,
            edge_he,
            sharpness,
        };
        for v in 0..nv {
            if mesh.vert_out[v] == u32::MAX {
                return Err(MeshError::UnusedVertex { vertex: v as u32 });
            }
            if mesh.fan(v).count() != out_count[v] {
                return Err(MeshError::NonManifoldVertex { vertex: v as u32 });
            }
        }
        Ok(mesh)
    }

    pub fn positions(&self) -> &[DVec3] {
        &self.positions
    }

    /// Sets the crease sharpness of the edge between vertices `a` and `b`.
    /// Returns false if they share no edge.
    pub fn set_crease(&mut self, a: u32, b: u32, sharpness: f64) -> bool {
        let Some(h) = self.fan(a as usize).find(|&h| self.dest(h) == b as usize) else {
            return false;
        };
        self.sharpness[self.edge_of[h] as usize] = sharpness.max(0.0);
        true
    }

    /// The largest crease sharpness on any edge; 0 when the mesh is smooth.
    pub fn max_sharpness(&self) -> f64 {
        self.sharpness.iter().copied().fold(0.0, f64::max)
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edge_he.len()
    }

    pub fn face_count(&self) -> usize {
        self.face_start.len()
    }

    /// Corner vertices of face `f`, counter-clockwise.
    pub fn face(&self, f: usize) -> impl Iterator<Item = u32> + '_ {
        let start = self.face_start[f] as usize;
        let len = self.face_len[f] as usize;
        self.origin[start..start + len].iter().copied()
    }

    /// Outgoing half-edges of vertex `v`, walking once around its fan.
    fn fan(&self, v: usize) -> impl Iterator<Item = usize> + '_ {
        let start = self.vert_out[v] as usize;
        let mut cur = Some(start);
        std::iter::from_fn(move || {
            let h = cur?;
            let nxt = self.twin[self.prev[h] as usize] as usize;
            cur = (nxt != start).then_some(nxt);
            Some(h)
        })
    }

    /// Each vertex's neighbours, in order round it.
    pub fn vertex_rings(&self) -> Vec<Vec<u32>> {
        (0..self.vertex_count())
            .map(|v| self.fan(v).map(|h| self.dest(h) as u32).collect())
            .collect()
    }

    fn dest(&self, h: usize) -> usize {
        self.origin[self.next[h] as usize] as usize
    }

    /// One level of Catmull-Clark subdivision. Every face becomes quads.
    ///
    /// New vertices are ordered: moved original vertices, then edge points,
    /// then face points. New faces are ordered by old face, then by corner,
    /// so the new half-edges of old corner `h` are `4 * h .. 4 * h + 4`.
    /// Both halves of a creased edge keep its sharpness less 1.
    pub fn subdivide(&self) -> Self {
        let positions = self.subdivide_values(&self.positions);
        let nv = self.vertex_count();
        let ne = self.edge_count();
        let nf = self.face_count();
        let mut faces = Vec::with_capacity(self.origin.len());
        for f in 0..nf {
            let start = self.face_start[f] as usize;
            let len = self.face_len[f] as usize;
            let centre = (nv + ne + f) as u32;
            for h in start..start + len {
                let v = self.origin[h];
                let e_next = nv as u32 + self.edge_of[h];
                let e_prev = nv as u32 + self.edge_of[self.prev[h] as usize];
                faces.push(vec![v, e_next, centre, e_prev]);
            }
        }
        let mut child = Self::from_polygons(positions, &faces)
            .expect("Catmull-Clark of a closed manifold mesh is a closed manifold mesh");
        for h in 0..self.origin.len() {
            // New half-edge 4h runs from h's vertex along h's edge; 4h + 3
            // runs back to it along the previous corner's edge.
            for (new_h, old_e) in [(4 * h, self.edge_of[h]), (4 * h + 3, self.edge_of[self.prev[h] as usize])] {
                let s = self.sharpness[old_e as usize] - 1.0;
                if s > 0.0 {
                    child.sharpness[child.edge_of[new_h] as usize] = s;
                }
            }
        }
        child
    }

    /// Per-face values (such as which part built a face) for the mesh
    /// [`Self::subdivide`] returns: each new face keeps its old face's value.
    pub fn subdivide_faces<T: Copy>(&self, values: &[T]) -> Vec<T> {
        self.face_of.iter().map(|&f| values[f as usize]).collect()
    }

    /// Per-corner values (such as UVs) for the mesh [`Self::subdivide`] returns.
    ///
    /// Interpolated bilinearly inside each face, so seams stay where they are
    /// and values never bleed across them.
    pub fn subdivide_corners(&self, values: &[DVec2]) -> Vec<DVec2> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for f in 0..self.face_count() {
            let start = self.face_start[f] as usize;
            let len = self.face_len[f] as usize;
            let centre = values[start..start + len].iter().copied().sum::<DVec2>() / len as f64;
            for h in start..start + len {
                let next = self.next[h] as usize;
                let prev = self.prev[h] as usize;
                out.push(values[h]);
                out.push((values[h] + values[next]) * 0.5);
                out.push(centre);
                out.push((values[prev] + values[h]) * 0.5);
            }
        }
        out
    }

    /// Any per-vertex value carried through one level of Catmull-Clark,
    /// with the same rules as positions, in the new mesh's vertex order.
    pub fn subdivide_values(&self, values: &[DVec3]) -> Vec<DVec3> {
        let nv = self.vertex_count();
        let ne = self.edge_count();
        let nf = self.face_count();
        let p = values;

        let face_pts: Vec<DVec3> = (0..nf)
            .map(|f| {
                let n = self.face_len[f] as f64;
                self.face(f).map(|v| p[v as usize]).sum::<DVec3>() / n
            })
            .collect();

        let edge_pts: Vec<DVec3> = self
            .edge_he
            .iter()
            .enumerate()
            .map(|(e, &h)| {
                let h = h as usize;
                let t = self.twin[h] as usize;
                let (a, b) = (p[self.origin[h] as usize], p[self.origin[t] as usize]);
                let smooth = (a + b + face_pts[self.face_of[h] as usize] + face_pts[self.face_of[t] as usize]) * 0.25;
                let s = self.sharpness[e];
                if s > 0.0 {
                    // Sharp: the midpoint; between 0 and 1, part way there.
                    smooth.lerp((a + b) * 0.5, s.min(1.0))
                } else {
                    smooth
                }
            })
            .collect();

        let vert_pts: Vec<DVec3> = (0..nv)
            .map(|v| {
                let pv = p[v];
                let mut f_sum = DVec3::ZERO;
                let mut r_sum = DVec3::ZERO;
                let mut n = 0usize;
                let mut sharp_ends = DVec3::ZERO;
                let mut sharp_count = 0usize;
                let mut sharp_sum = 0.0;
                for h in self.fan(v) {
                    f_sum += face_pts[self.face_of[h] as usize];
                    r_sum += (pv + p[self.dest(h)]) * 0.5;
                    n += 1;
                    let s = self.sharpness[self.edge_of[h] as usize];
                    if s > 0.0 {
                        sharp_ends += p[self.dest(h)];
                        sharp_count += 1;
                        sharp_sum += s;
                    }
                }
                let n = n as f64;
                let smooth = (f_sum / n + 2.0 * r_sum / n + (n - 3.0) * pv) / n;
                if sharp_count < 2 {
                    // Smooth, or a dart where a single crease ends.
                    return smooth;
                }
                // Two creased edges: the vertex slides along the crease
                // curve. More: a corner, which stays put.
                let sharp = if sharp_count == 2 { (sharp_ends + 6.0 * pv) / 8.0 } else { pv };
                let weight = (sharp_sum / sharp_count as f64).min(1.0);
                smooth.lerp(sharp, weight)
            })
            .collect();

        let mut out = Vec::with_capacity(nv + ne + nf);
        out.extend(vert_pts);
        out.extend(edge_pts);
        out.extend(face_pts);
        out
    }

    /// Limit-surface values of any per-vertex value, for an all-quad mesh.
    ///
    /// Where creases remain, the mesh is first subdivided until they have
    /// all relaxed (see [`Self::limit`]).
    pub fn limit_values(&self, values: &[DVec3]) -> Result<Vec<DVec3>, MeshError> {
        self.require_quads()?;
        if self.max_sharpness() > 0.0 {
            let (mut mesh, mut vals) = (self.subdivide(), self.subdivide_values(values));
            while mesh.max_sharpness() > 0.0 {
                vals = mesh.subdivide_values(&vals);
                mesh = mesh.subdivide();
            }
            let mut out = mesh.limit_values(&vals)?;
            out.truncate(self.vertex_count());
            return Ok(out);
        }
        Ok((0..self.vertex_count())
            .map(|v| {
                let mut n = 0usize;
                let mut e_sum = DVec3::ZERO;
                let mut d_sum = DVec3::ZERO;
                for h in self.fan(v) {
                    e_sum += values[self.dest(h)];
                    d_sum += values[self.dest(self.next[h] as usize)];
                    n += 1;
                }
                let n = n as f64;
                (n * n * values[v] + 4.0 * e_sum + d_sum) / (n * (n + 5.0))
            })
            .collect())
    }

    fn require_quads(&self) -> Result<(), MeshError> {
        match (0..self.face_count()).find(|&f| self.face_len[f] != 4) {
            Some(face) => Err(MeshError::NotAllQuads { face }),
            None => Ok(()),
        }
    }

    /// The vertex at corner (half-edge) `h`.
    pub fn corner_vertex(&self, h: u32) -> u32 {
        self.origin[h as usize]
    }

    /// Number of corners (half-edges); per-corner arrays have this length.
    pub fn corner_count(&self) -> usize {
        self.origin.len()
    }

    /// Exact Catmull-Clark limit positions and normals for an all-quad mesh.
    ///
    /// Uses the eigen-analysis stencils (Halstead, Kass and DeRose 1993), so
    /// extraordinary vertices get their true limit normal. Those stencils
    /// hold only where the surface is smooth, so a mesh with creases left is
    /// first subdivided until every crease has relaxed; each vertex keeps its
    /// index through subdivision, so its limit is read off the finer mesh.
    pub fn limit(&self) -> Result<Limit, MeshError> {
        self.require_quads()?;
        if self.max_sharpness() > 0.0 {
            let mut fine = self.subdivide();
            while fine.max_sharpness() > 0.0 {
                fine = fine.subdivide();
            }
            let mut out = fine.limit()?;
            out.positions.truncate(self.vertex_count());
            out.normals.truncate(self.vertex_count());
            return Ok(out);
        }
        let p = &self.positions;
        let nv = self.vertex_count();
        let mut positions = Vec::with_capacity(nv);
        let mut normals = Vec::with_capacity(nv);
        for v in 0..nv {
            let pv = p[v];
            let ring: Vec<usize> = self.fan(v).collect();
            let n = ring.len();
            let nf = n as f64;
            let c = (2.0 * PI / nf).cos();
            let a = 1.0 + c + (PI / nf).cos() * (2.0 * (9.0 + c)).sqrt();

            let mut e_sum = DVec3::ZERO;
            let mut d_sum = DVec3::ZERO;
            let mut t1 = DVec3::ZERO;
            let mut t2 = DVec3::ZERO;
            let mut around = DVec3::ZERO;
            for (i, &h) in ring.iter().enumerate() {
                let e = p[self.dest(h)];
                let d = p[self.dest(self.next[h] as usize)];
                let x = p[self.origin[self.prev[h] as usize] as usize];
                let th0 = 2.0 * PI * i as f64 / nf;
                let th1 = 2.0 * PI * (i + 1) as f64 / nf;
                e_sum += e;
                d_sum += d;
                t1 += a * th0.cos() * e + (th0.cos() + th1.cos()) * d;
                t2 += a * th0.sin() * e + (th0.sin() + th1.sin()) * d;
                around += (e - pv).cross(x - pv);
            }
            positions.push((nf * nf * pv + 4.0 * e_sum + d_sum) / (nf * (nf + 5.0)));
            let mut normal = t1.cross(t2);
            if normal.dot(around) < 0.0 {
                normal = -normal;
            }
            normals.push(normal.normalize_or(around.normalize_or(DVec3::Y)));
        }
        Ok(Limit { positions, normals })
    }

    /// Splits every face into triangles of vertex indices, counter-clockwise.
    ///
    /// Quads are split along their shorter diagonal in `positions`.
    pub fn triangles(&self, positions: &[DVec3]) -> Vec<[u32; 3]> {
        self.triangle_corners(positions)
            .into_iter()
            .map(|t| t.map(|h| self.origin[h as usize]))
            .collect()
    }

    /// Like [`Self::triangles`], but gives corners (half-edges), so
    /// per-corner values such as UVs can be looked up.
    pub fn triangle_corners(&self, positions: &[DVec3]) -> Vec<[u32; 3]> {
        let mut tris = Vec::with_capacity(self.origin.len());
        for f in 0..self.face_count() {
            let start = self.face_start[f];
            let len = self.face_len[f];
            let c: Vec<u32> = (start..start + len).collect();
            let pos = |h: u32| positions[self.origin[h as usize] as usize];
            if c.len() == 4 {
                let [a, b, cc, d] = [c[0], c[1], c[2], c[3]];
                let ac = pos(a).distance_squared(pos(cc));
                let bd = pos(b).distance_squared(pos(d));
                if ac <= bd {
                    tris.push([a, b, cc]);
                    tris.push([a, cc, d]);
                } else {
                    tris.push([a, b, d]);
                    tris.push([b, cc, d]);
                }
            } else {
                for k in 1..c.len() - 1 {
                    tris.push([c[0], c[k], c[k + 1]]);
                }
            }
        }
        tris
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> HalfEdgeMesh {
        let positions = vec![
            DVec3::new(-1.0, -1.0, -1.0),
            DVec3::new(1.0, -1.0, -1.0),
            DVec3::new(1.0, 1.0, -1.0),
            DVec3::new(-1.0, 1.0, -1.0),
            DVec3::new(-1.0, -1.0, 1.0),
            DVec3::new(1.0, -1.0, 1.0),
            DVec3::new(1.0, 1.0, 1.0),
            DVec3::new(-1.0, 1.0, 1.0),
        ];
        let faces = vec![
            vec![0, 3, 2, 1], // -z
            vec![4, 5, 6, 7], // +z
            vec![0, 1, 5, 4], // -y
            vec![2, 3, 7, 6], // +y
            vec![0, 4, 7, 3], // -x
            vec![1, 2, 6, 5], // +x
        ];
        HalfEdgeMesh::from_polygons(positions, &faces).unwrap()
    }

    #[test]
    fn cube_counts() {
        let m = cube();
        assert_eq!((m.vertex_count(), m.edge_count(), m.face_count()), (8, 12, 6));
        let s = m.subdivide();
        assert_eq!((s.vertex_count(), s.edge_count(), s.face_count()), (26, 48, 24));
        let s2 = s.subdivide();
        let euler = s2.vertex_count() as i64 - s2.edge_count() as i64 + s2.face_count() as i64;
        assert_eq!(euler, 2);
    }

    #[test]
    fn cube_vertex_point_matches_known_value() {
        // A unit cube corner moves to 5/9 of the way in after one level.
        let s = cube().subdivide();
        let corner = s.positions()[6];
        assert!((corner - DVec3::splat(5.0 / 9.0)).length() < 1e-12, "{corner}");
    }

    #[test]
    fn limit_normals_point_outward_and_are_unit() {
        let s = cube().subdivide().subdivide();
        let lim = s.limit().unwrap();
        for (p, n) in lim.positions.iter().zip(&lim.normals) {
            assert!((n.length() - 1.0).abs() < 1e-9);
            assert!(n.dot(*p) > 0.0, "normal {n} at {p} points inward");
            assert!(p.abs().max_element() < 1.0);
        }
    }

    #[test]
    fn limit_positions_are_stable_under_subdivision() {
        // A vertex's limit point is the same surface point at every level.
        let s3 = cube().subdivide().subdivide().subdivide();
        let lim3 = s3.limit().unwrap();
        let s4 = s3.subdivide();
        let lim4 = s4.limit().unwrap();
        // Original vertices keep their index through subdivision.
        for v in 0..s3.vertex_count() {
            assert!((lim3.positions[v] - lim4.positions[v]).length() < 1e-9);
        }
    }

    #[test]
    fn rejects_open_and_flipped_meshes() {
        let c = cube();
        let positions = c.positions().to_vec();
        let open = vec![vec![0, 3, 2, 1], vec![4, 5, 6, 7]];
        assert!(matches!(
            HalfEdgeMesh::from_polygons(positions.clone(), &open),
            Err(MeshError::OpenEdge { .. })
        ));
        let flipped = vec![
            vec![1, 2, 3, 0],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![2, 3, 7, 6],
            vec![0, 4, 7, 3],
            vec![5, 6, 2, 1],
        ];
        assert!(HalfEdgeMesh::from_polygons(positions, &flipped).is_err());
    }

    #[test]
    fn limit_values_of_positions_match_limit() {
        let s = cube().subdivide().subdivide();
        let lim = s.limit().unwrap();
        let vals = s.limit_values(s.positions()).unwrap();
        for (a, b) in lim.positions.iter().zip(&vals) {
            assert!((*a - *b).length() < 1e-12);
        }
    }

    #[test]
    fn subdivided_values_follow_vertex_order() {
        let c = cube();
        let s = c.subdivide();
        let vals = c.subdivide_values(c.positions());
        assert_eq!(vals.len(), s.vertex_count());
        for (a, b) in vals.iter().zip(s.positions()) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn corner_values_are_bilinear_and_match_corners() {
        let c = cube();
        // Each face gets its own unit square, so every edge is a "seam".
        let square = [
            DVec2::new(0.0, 0.0),
            DVec2::new(1.0, 0.0),
            DVec2::new(1.0, 1.0),
            DVec2::new(0.0, 1.0),
        ];
        let uvs: Vec<DVec2> = (0..c.face_count()).flat_map(|_| square).collect();
        let s = c.subdivide();
        let sub = c.subdivide_corners(&uvs);
        assert_eq!(sub.len(), s.corner_count());
        // First new quad of face 0: corner, edge midpoint, centre, edge midpoint.
        assert_eq!(&sub[0..4], &[
            DVec2::new(0.0, 0.0),
            DVec2::new(0.5, 0.0),
            DVec2::new(0.5, 0.5),
            DVec2::new(0.0, 0.5),
        ]);
        // New corner 4h is the old corner h's vertex.
        for h in 0..c.corner_count() as u32 {
            assert_eq!(s.corner_vertex(4 * h), c.corner_vertex(h));
        }
    }

    fn creased_cube(s: f64) -> HalfEdgeMesh {
        let mut c = cube();
        for (a, b) in [
            (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
            (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7),
        ] {
            assert!(c.set_crease(a, b, s));
        }
        c
    }

    #[test]
    fn set_crease_needs_an_edge() {
        let mut c = cube();
        assert!(c.set_crease(0, 1, 2.0));
        assert!(c.set_crease(1, 0, 2.0));
        // 0 and 6 are opposite corners: no edge.
        assert!(!c.set_crease(0, 6, 2.0));
        assert_eq!(c.max_sharpness(), 2.0);
    }

    #[test]
    fn sharp_cube_keeps_its_corners_and_flat_faces() {
        let s = creased_cube(3.0).subdivide();
        // Corners stay put; points on the old edges stay on them.
        assert_eq!(s.positions()[6], DVec3::ONE);
        for p in s.positions() {
            let on_face = p.abs().max_element();
            assert!((on_face - 1.0).abs() < 1e-12, "{p} left the cube's surface");
        }
        // Sharpness drops by one per level, on both halves of each edge.
        assert_eq!(s.max_sharpness(), 2.0);
        assert_eq!(s.sharpness.iter().filter(|&&v| v == 2.0).count(), 24);
        assert_eq!(s.subdivide().subdivide().max_sharpness(), 0.0);
    }

    #[test]
    fn creases_make_a_bevel_between_cube_and_ball() {
        // The limit corner of a smooth cube sits well inside it; each level
        // of crease halves how far a creased cube's corner sits in.
        let inset = |m: HalfEdgeMesh| 1.0 - m.subdivide().limit().unwrap().positions[6].x;
        let smooth = inset(cube());
        for s in [1.0, 2.0, 3.0] {
            let creased = inset(creased_cube(s));
            assert!((creased - smooth * 0.5f64.powf(s)).abs() < 1e-12, "crease {s}: {creased}");
        }
    }

    #[test]
    fn fractional_crease_blends_smooth_and_sharp() {
        let smooth = cube().subdivide().positions()[6];
        let sharp = creased_cube(1.0).subdivide().positions()[6];
        let half = creased_cube(0.5).subdivide().positions()[6];
        assert!((half - smooth.lerp(sharp, 0.5)).length() < 1e-12);
    }

    #[test]
    fn creased_limit_is_stable_under_subdivision() {
        let m = creased_cube(2.5).subdivide();
        let a = m.limit().unwrap();
        let b = m.subdivide().limit().unwrap();
        for v in 0..m.vertex_count() {
            assert!((a.positions[v] - b.positions[v]).length() < 1e-9);
            assert!((a.normals[v] - b.normals[v]).length() < 1e-9);
        }
        let vals = m.limit_values(m.positions()).unwrap();
        for v in 0..m.vertex_count() {
            assert!((vals[v] - a.positions[v]).length() < 1e-12);
        }
    }

    #[test]
    fn triangles_cover_every_quad() {
        let s = cube().subdivide();
        let tris = s.triangles(s.positions());
        assert_eq!(tris.len(), 48);
    }
}
