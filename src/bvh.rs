//! A bounding volume tree over triangles, for rays: shading's occlusion,
//! the facing check and the preview all cast against it.

use glam::DVec3;

/// Triangles per leaf.
const LEAF: usize = 4;

#[derive(Debug, Clone, Copy)]
struct Node {
    min: DVec3,
    max: DVec3,
    /// A leaf's first triangle, or an inner node's first child (the second
    /// follows it).
    first: u32,
    /// Triangles in a leaf; 0 for an inner node.
    count: u32,
}

/// The tree, with each triangle's index in the order it was given.
pub struct Bvh {
    nodes: Vec<Node>,
    tris: Vec<[DVec3; 3]>,
    ids: Vec<u32>,
}

/// The nearest triangle a ray crosses: its distance along the ray and its
/// index in the order the tree was given them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub dist: f64,
    pub tri: u32,
}

impl Bvh {
    pub fn new(tris: Vec<[DVec3; 3]>) -> Self {
        let mut items: Vec<([DVec3; 3], u32)> = tris.into_iter().zip(0..).collect();
        let mut nodes = vec![Node {
            min: DVec3::ZERO,
            max: DVec3::ZERO,
            first: 0,
            count: 0,
        }];
        let n = items.len();
        Self::split(&mut nodes, &mut items, 0, 0, n);
        let (tris, ids) = items.into_iter().unzip();
        Bvh { nodes, tris, ids }
    }

    fn split(nodes: &mut Vec<Node>, tris: &mut [([DVec3; 3], u32)], node: usize, start: usize, end: usize) {
        let (mut min, mut max) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
        let (mut cmin, mut cmax) = (min, max);
        for (t, _) in &tris[start..end] {
            for p in t {
                min = min.min(*p);
                max = max.max(*p);
            }
            let c = (t[0] + t[1] + t[2]) / 3.0;
            cmin = cmin.min(c);
            cmax = cmax.max(c);
        }
        nodes[node].min = min;
        nodes[node].max = max;
        if end - start <= LEAF {
            nodes[node].first = start as u32;
            nodes[node].count = (end - start) as u32;
            return;
        }
        let ext = cmax - cmin;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let key = |t: &[DVec3; 3]| (t[0][axis] + t[1][axis] + t[2][axis]) / 3.0;
        tris[start..end].sort_by(|a, b| key(&a.0).total_cmp(&key(&b.0)).then(a.1.cmp(&b.1)));
        let mid = (start + end) / 2;
        let left = nodes.len();
        let blank = Node {
            min: DVec3::ZERO,
            max: DVec3::ZERO,
            first: 0,
            count: 0,
        };
        nodes.push(blank);
        nodes.push(blank);
        nodes[node].first = left as u32;
        nodes[node].count = 0;
        Self::split(nodes, tris, left, start, mid);
        Self::split(nodes, tris, left + 1, mid, end);
    }

    /// The nearest triangle along the ray, within `reach`. Ties go to the
    /// lower index, so the answer does not depend on the tree's shape.
    pub fn nearest(&self, o: DVec3, d: DVec3, reach: f64) -> Option<Hit> {
        let inv = DVec3::ONE / d;
        let mut best: Option<Hit> = None;
        let mut far = reach;
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);
        while let Some(i) = stack.pop() {
            let node = self.nodes[i];
            if !slab(node.min, node.max, o, inv, far) {
                continue;
            }
            if node.count > 0 {
                let s = node.first as usize;
                for k in s..s + node.count as usize {
                    if let Some(t) = ray_triangle(o, d, &self.tris[k]) {
                        let id = self.ids[k];
                        let better = match best {
                            None => t <= far,
                            Some(b) => t < b.dist || (t == b.dist && id < b.tri),
                        };
                        if better {
                            best = Some(Hit { dist: t, tri: id });
                            far = t;
                        }
                    }
                }
            } else {
                stack.push(node.first as usize);
                stack.push(node.first as usize + 1);
            }
        }
        best
    }
}

/// Whether the ray from `o` (direction with inverse `inv`) enters the box
/// before `far`.
fn slab(min: DVec3, max: DVec3, o: DVec3, inv: DVec3, far: f64) -> bool {
    let a = (min - o) * inv;
    let b = (max - o) * inv;
    let lo = a.min(b).max_element().max(0.0);
    let hi = a.max(b).min_element().min(far);
    lo <= hi
}

/// Distance along the ray to the triangle, if it crosses it ahead.
pub fn ray_triangle(o: DVec3, d: DVec3, t: &[DVec3; 3]) -> Option<f64> {
    let e1 = t[1] - t[0];
    let e2 = t[2] - t[0];
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-14 {
        return None;
    }
    let inv = 1.0 / det;
    let s = o - t[0];
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = d.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let dist = e2.dot(q) * inv;
    (dist > 0.0).then_some(dist)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ray_hits_a_triangle_ahead_and_not_behind() {
        let tri = [DVec3::new(-1.0, -1.0, 2.0), DVec3::new(1.0, -1.0, 2.0), DVec3::new(0.0, 1.0, 2.0)];
        assert!((ray_triangle(DVec3::ZERO, DVec3::Z, &tri).unwrap() - 2.0).abs() < 1e-12);
        assert!(ray_triangle(DVec3::ZERO, -DVec3::Z, &tri).is_none());
    }

    #[test]
    fn the_nearest_of_two_triangles_is_found_with_its_index() {
        let at = |z: f64| [DVec3::new(-1.0, -1.0, z), DVec3::new(1.0, -1.0, z), DVec3::new(0.0, 1.0, z)];
        let bvh = Bvh::new(vec![at(5.0), at(2.0), at(9.0)]);
        assert_eq!(bvh.nearest(DVec3::ZERO, DVec3::Z, 100.0), Some(Hit { dist: 2.0, tri: 1 }));
        assert_eq!(bvh.nearest(DVec3::ZERO, DVec3::Z, 1.0), None);
    }
}
