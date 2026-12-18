//! Smooth skin weights: each vertex's built weights, averaged over the
//! surface around it, as far as the body is thick there.
//!
//! A sweep is built with weights that change along its spine (`chain`), and
//! a joined limb blends into the body only across its narrow fillet, so a
//! shoulder or a hip creases and folds when the limb swings. Averaging the
//! weights over a patch of surface whose radius is the local thickness
//! softens every joint over about its own size: wide across a shoulder, a
//! little at a toe. Distances are measured along the surface, so weights
//! never jump a gap to a nearby limb or a neighbouring toe.
//!
//! Measured with the bend test on the lizard, this bends better than chain
//! weights (which fold skin through itself at the hips) and than a delta
//! mush bake fitted to weights by least squares (which folded it at the
//! paws).
//!
//! Everything runs in a fixed order, and the kernel is a polynomial, so the
//! same mesh always gives the same weights.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use glam::DVec3;

use crate::skin::{self, Influence};

/// A vertex's weights are averaged over the surface within this many times
/// its local thickness (the mean of its sections' half-widths).
pub const REACH: f64 = 1.0;

/// Softens the weights of the vertices `soften` is true for.
///
/// `positions` and `rings` are the surface's vertices and each vertex's
/// neighbours; `reach` is how far, in metres along the surface, each
/// vertex's weights are averaged. Each neighbour within reach counts by
/// `(1 - (d / reach)²)²`, which falls smoothly to 0 at the edge.
pub fn soften(
    positions: &[DVec3],
    rings: &[Vec<u32>],
    initial: &[Influence],
    soften: &[bool],
    reach: &[f64],
) -> Vec<Influence> {
    let n = positions.len();
    let mut dist = vec![f64::INFINITY; n];
    let mut touched: Vec<u32> = Vec::new();
    let mut heap: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::new();
    let mut sum: Vec<(u8, f64)> = Vec::with_capacity(16);
    (0..n)
        .map(|v| {
            if !soften[v] || reach[v] <= 0.0 {
                return initial[v];
            }
            let r = reach[v];
            for &u in &touched {
                dist[u as usize] = f64::INFINITY;
            }
            touched.clear();
            sum.clear();
            dist[v] = 0.0;
            touched.push(v as u32);
            // Distances are non-negative, so their bits sort like the numbers.
            heap.push(Reverse((0.0_f64.to_bits(), v as u32)));
            while let Some(Reverse((bits, u))) = heap.pop() {
                let d = f64::from_bits(bits);
                let u = u as usize;
                if d > dist[u] {
                    continue;
                }
                let q = d / r;
                let k = (1.0 - q * q) * (1.0 - q * q);
                let inf = &initial[u];
                for s in 0..4 {
                    if inf.weights[s] > 0.0 {
                        let w = k * f64::from(inf.weights[s]);
                        match sum.iter_mut().find(|(j, _)| *j == inf.joints[s]) {
                            Some(e) => e.1 += w,
                            None => sum.push((inf.joints[s], w)),
                        }
                    }
                }
                for &x in &rings[u] {
                    let x = x as usize;
                    let nd = d + positions[u].distance(positions[x]);
                    if nd < r && nd < dist[x] {
                        if dist[x] == f64::INFINITY {
                            touched.push(x as u32);
                        }
                        dist[x] = nd;
                        heap.push(Reverse((nd.to_bits(), x as u32)));
                    }
                }
            }
            skin::normalize(sum.clone())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strip of vertices 1 apart along x, each joined to its neighbours.
    fn strip(n: usize) -> (Vec<DVec3>, Vec<Vec<u32>>) {
        let positions = (0..n).map(|i| DVec3::new(i as f64, 0.0, 0.0)).collect();
        let rings = (0..n)
            .map(|i| {
                let mut r = Vec::new();
                if i > 0 {
                    r.push(i as u32 - 1);
                }
                if i + 1 < n {
                    r.push(i as u32 + 1);
                }
                r
            })
            .collect();
        (positions, rings)
    }

    fn single(j: u8) -> Influence {
        Influence {
            joints: [j, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }

    #[test]
    fn a_hard_switch_becomes_a_ramp_as_wide_as_the_reach() {
        let (p, rings) = strip(21);
        let initial: Vec<Influence> = (0..21).map(|i| single(if i < 10 { 1 } else { 2 })).collect();
        let out = soften(&p, &rings, &initial, &[true; 21], &[4.0; 21]);
        let w2 = |i: usize| (0..4).filter(|&k| out[i].joints[k] == 2).map(|k| out[i].weights[k]).sum::<f32>();
        // Far from the switch: unchanged.
        assert_eq!(out[2], single(1));
        assert_eq!(out[18], single(2));
        // Across it: rising, and symmetric about the middle of the switch.
        for i in 6..13 {
            assert!(w2(i) < w2(i + 1), "{i}");
        }
        assert!((w2(9) + w2(10) - 1.0).abs() < 1e-6);
        for o in &out {
            assert_eq!(o.weights.iter().sum::<f32>(), 1.0);
        }
    }

    #[test]
    fn vertices_left_out_keep_their_weights() {
        let (p, rings) = strip(5);
        let initial: Vec<Influence> = (0..5).map(|i| single(i as u8)).collect();
        let mut which = [false; 5];
        which[2] = true;
        let out = soften(&p, &rings, &initial, &which, &[1.5; 5]);
        assert_eq!(out[1], initial[1]);
        assert_eq!(out[3], initial[3]);
        assert_eq!(out[2].used(), 3);
    }
}
