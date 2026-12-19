//! Skin weights. Up to 4 joint influences per vertex, as glTF allows.
//!
//! `rigid`: every vertex of a part follows one joint.
//! `chain`: weights blend linearly between neighbouring bones along the spine.
//! `segments`: each bone's stretch is rigid; weights blend only close to joints.
//! `mix`: a weighted sum of influences, for surfaces several parts built.

/// Joint indices into the skin and their weights; unused slots are 0 / 0.0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Influence {
    pub joints: [u8; 4],
    pub weights: [f32; 4],
}

impl Influence {
    /// Number of joints with a non-zero weight.
    pub fn used(&self) -> usize {
        self.weights.iter().filter(|w| **w > 0.0).count()
    }

    pub fn single(joint: usize) -> Self {
        Influence {
            joints: [skin_index(joint), 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// `a` of the way from joint `j0` to joint `j1`.
    fn blend(j0: usize, j1: usize, a: f64) -> Self {
        let w1 = a.clamp(0.0, 1.0) as f32;
        if w1 <= 0.0 || j0 == j1 {
            return Self::single(j0);
        }
        if w1 >= 1.0 {
            return Self::single(j1);
        }
        // Computed in f32 so the pair sums to exactly 1.
        Influence {
            joints: [skin_index(j0), skin_index(j1), 0, 0],
            weights: [1.0 - w1, w1, 0.0, 0.0],
        }
    }
}

/// The weighted sum of `parts`, keeping the 4 largest joint weights and
/// scaling them to sum to exactly 1. Weights below `MIX_FLOOR` are dropped.
pub fn mix(parts: &[(f64, Influence)]) -> Influence {
    let mut sum: Vec<(u8, f64)> = Vec::with_capacity(8);
    for (share, inf) in parts {
        for k in 0..4 {
            let w = share * f64::from(inf.weights[k]);
            if w <= 0.0 {
                continue;
            }
            match sum.iter_mut().find(|(j, _)| *j == inf.joints[k]) {
                Some(e) => e.1 += w,
                None => sum.push((inf.joints[k], w)),
            }
        }
    }
    normalize(sum)
}

/// Joint weights as an influence: the 4 largest, those of at least
/// [`MIX_FLOOR`], scaled to sum to exactly 1. Each joint once.
pub fn normalize(mut sum: Vec<(u8, f64)>) -> Influence {
    sum.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    sum.truncate(4);
    sum.retain(|(_, w)| *w >= MIX_FLOOR);
    let total: f64 = sum.iter().map(|(_, w)| w).sum();
    let mut out = Influence {
        joints: [0; 4],
        weights: [0.0; 4],
    };
    for (k, (j, w)) in sum.iter().enumerate() {
        out.joints[k] = *j;
        out.weights[k] = (w / total) as f32;
    }
    // The smallest takes up the rounding, so the f32 weights, summed in
    // order, come to exactly 1: the others sum to at least a half, so
    // `1 - before` is exact, and so is `before + (1 - before)`.
    let used = sum.len().max(1);
    let before: f32 = out.weights[..used - 1].iter().sum();
    out.weights[used - 1] = 1.0 - before;
    out
}

/// [`normalize`] for weights that change smoothly over a surface: when
/// more than 4 joints pull, the fifth largest weight is taken off every
/// weight first, so a vertex drops a joint gradually as it weakens rather
/// than all at once where its neighbour keeps it.
pub fn normalize_soft(mut sum: Vec<(u8, f64)>) -> Influence {
    if sum.len() > 4 {
        sum.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let cut = sum[4].1;
        for e in &mut sum {
            e.1 -= cut;
        }
        sum.retain(|(_, w)| *w > 0.0);
    }
    normalize(sum)
}

/// Smallest weight [`mix`] keeps.
pub const MIX_FLOOR: f64 = 1e-4;

/// How a sweep's stretches meet twist bones.
pub struct TwistLayout<'a> {
    /// The sweep's joints, and the joint that moves each stretch.
    pub joints: &'a [usize],
    pub bones: &'a [usize],
    /// Each joint's distance along the spine.
    pub distances: &'a [f64],
    /// For each joint of the character, its twist bones in order along its
    /// bone; empty for most.
    pub stations: &'a [Vec<usize>],
}

impl TwistLayout<'_> {
    /// Whether any stretch's bone has twist bones.
    pub fn any(&self) -> bool {
        self.bones.iter().any(|&b| !self.stations[b].is_empty())
    }

    /// Spreads each bone's weight along its twist bones by how far the
    /// vertex, at spine distance `s`, is along the bone's stretch: from the
    /// bone itself at the joint to its last twist bone, linearly between
    /// stations (twist bone `k` of `n` sits `k / (n + 1)` of the way).
    pub fn spread(&self, inf: Influence, s: f64) -> Influence {
        let mut out: Vec<(u8, f64)> = Vec::with_capacity(6);
        let mut add = |j: usize, w: f64| {
            let j = skin_index(j);
            match out.iter_mut().find(|(q, _)| *q == j) {
                Some(e) => e.1 += w,
                None => out.push((j, w)),
            }
        };
        for k in 0..4 {
            let (j, w) = (inf.joints[k] as usize, f64::from(inf.weights[k]));
            if w <= 0.0 {
                continue;
            }
            let stations = &self.stations[j];
            let Some(stretch) = self.bones.iter().position(|&b| b == j).filter(|_| !stations.is_empty()) else {
                add(j, w);
                continue;
            };
            let (d0, d1) = (self.distances[stretch], self.distances[stretch + 1]);
            // Measured from the bone's own end of the stretch: its start where
            // the sweep runs down the skeleton, its end where it runs up.
            let along = if self.joints[stretch] == j {
                (s - d0) / (d1 - d0)
            } else {
                (d1 - s) / (d1 - d0)
            };
            let n = stations.len();
            let pos = along.clamp(0.0, 1.0) * (n + 1) as f64;
            if pos >= n as f64 {
                add(stations[n - 1], w);
                continue;
            }
            let m = pos.floor() as usize;
            let a = pos - m as f64;
            let at = |m: usize| if m == 0 { j } else { stations[m - 1] };
            add(at(m), w * (1.0 - a));
            if a > 0.0 {
                add(at(m + 1), w * a);
            }
        }
        normalize(out)
    }
}

pub(crate) fn skin_index(joint: usize) -> u8 {
    u8::try_from(joint).expect("joint count is limited to 256")
}

/// Binds `count` vertices fully to `joint`.
pub fn rigid(joint: usize, count: usize) -> Vec<Influence> {
    vec![Influence::single(joint); count]
}

/// Weights for a chain-bound sweep.
///
/// Bone `k` runs from the part's joint `k` to joint `k + 1` and is moved by
/// `bones[k]`. `distances` gives each joint's distance along the spine and
/// `s` each vertex's. A vertex at the middle of a bone follows that bone
/// alone; between two bone middles it blends linearly between the two, so
/// the surface bends evenly across each joint.
pub fn chain(bones: &[usize], distances: &[f64], s: &[f64]) -> Vec<Influence> {
    let n = bones.len();
    let mids: Vec<f64> = (0..n).map(|k| 0.5 * (distances[k] + distances[k + 1])).collect();
    s.iter()
        .map(|&s| {
            if n == 1 || s <= mids[0] {
                return Influence::single(bones[0]);
            }
            if s >= mids[n - 1] {
                return Influence::single(bones[n - 1]);
            }
            let k = (0..n - 1).rfind(|&k| mids[k] <= s).unwrap_or(0);
            let a = (s - mids[k]) / (mids[k + 1] - mids[k]);
            Influence::blend(bones[k], bones[k + 1], a)
        })
        .collect()
}

/// Weights for a `segments`-bound sweep.
///
/// Bone `k` runs from the part's joint `k` to joint `k + 1` and is moved by
/// `bones[k]`. A vertex follows the bone its spine distance `s` falls on,
/// except within `gaps[k]` of inner joint `k`, where it blends linearly from
/// the bone before to the bone after.
pub fn segments(bones: &[usize], distances: &[f64], gaps: &[f64], s: &[f64]) -> Vec<Influence> {
    let n = bones.len();
    s.iter()
        .map(|&s| {
            for k in 1..n {
                let (lo, hi) = (distances[k] - gaps[k], distances[k] + gaps[k]);
                if s > lo && s < hi {
                    return Influence::blend(bones[k - 1], bones[k], (s - lo) / (hi - lo));
                }
            }
            let k = (0..n).rfind(|&k| distances[k] <= s).unwrap_or(0);
            Influence::single(bones[k])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_weights_are_rigid_but_near_joints() {
        // Joints 1..=3 at 0, 1, 2 m; the joint at 1 m bends within 0.1 m.
        let w = segments(&[1, 2], &[0.0, 1.0, 2.0], &[0.0, 0.1, 0.0], &[0.0, 0.5, 0.89, 0.95, 1.0, 1.2, 2.0, 2.5]);
        assert_eq!(w[0], Influence::single(1));
        assert_eq!(w[1], Influence::single(1));
        assert_eq!(w[2], Influence::single(1));
        assert_eq!(w[3].joints[..2], [1, 2]);
        assert!((w[3].weights[1] - 0.25).abs() < 1e-6);
        assert_eq!(w[4].weights[..2], [0.5, 0.5]);
        assert_eq!(w[5], Influence::single(2));
        assert_eq!(w[6], Influence::single(2));
        assert_eq!(w[7], Influence::single(2));
    }

    #[test]
    fn mix_sums_shares_and_keeps_the_four_largest() {
        let a = Influence::blend(1, 2, 0.25);
        let b = Influence::single(3);
        let m = mix(&[(0.5, a), (0.5, b)]);
        assert_eq!(m.joints[..3], [3, 1, 2]);
        assert!((m.weights[0] - 0.5).abs() < 1e-6 && (m.weights[1] - 0.375).abs() < 1e-6);
        assert_eq!(m.weights.iter().sum::<f32>(), 1.0);
        // Tiny shares are dropped.
        let m = mix(&[(1.0 - 1e-6, b), (1e-6, a)]);
        assert_eq!(m, Influence::single(3));
        // Five joints: the smallest goes, the rest still sum to 1.
        let parts: Vec<(f64, Influence)> = (1..=5).map(|j| (j as f64, Influence::single(j))).collect();
        let m = mix(&parts);
        assert_eq!(m.joints, [5, 4, 3, 2]);
        assert_eq!(m.weights.iter().sum::<f32>(), 1.0);
    }

    #[test]
    fn chain_weights_blend_between_bone_middles() {
        // Joints 1..=4 at 0, 1, 2, 3 m: bones 1, 2, 3 with middles 0.5, 1.5, 2.5.
        let w = chain(&[1, 2, 3], &[0.0, 1.0, 2.0, 3.0], &[0.0, 0.5, 1.0, 1.25, 2.5, 3.0]);
        assert_eq!(w[0], Influence::single(1));
        assert_eq!(w[1], Influence::single(1));
        assert_eq!(w[2].joints[..2], [1, 2]);
        assert_eq!(w[2].weights[..2], [0.5, 0.5]);
        assert_eq!(w[3].weights[..2], [0.25, 0.75]);
        assert_eq!(w[4], Influence::single(3));
        assert_eq!(w[5], Influence::single(3));
        for i in &w {
            assert_eq!(i.weights.iter().sum::<f32>(), 1.0);
            assert!(i.used() <= 2);
        }
    }

    #[test]
    fn single_bone_chain_is_rigid() {
        let w = chain(&[5], &[0.0, 2.0], &[0.0, 1.0, 2.0]);
        assert!(w.iter().all(|i| *i == Influence::single(5)));
    }

    #[test]
    fn a_chain_through_a_parent_keeps_it_across_the_turn() {
        // Tail tip 3 -> tail 2 -> hips 1 -> chest 4: the hips move both
        // middle stretches, so the turn at the hips does not blend.
        let w = chain(&[2, 1, 1], &[0.0, 1.0, 2.0, 3.0], &[0.5, 1.0, 1.5, 2.0, 2.5]);
        assert_eq!(w[0], Influence::single(2));
        assert_eq!(w[1].joints[..2], [2, 1]);
        assert_eq!(w[2], Influence::single(1));
        assert_eq!(w[3], Influence::single(1));
        assert_eq!(w[4], Influence::single(1));
    }
}
