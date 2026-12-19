//! Posing: joint rotations on top of the bind pose, and limbs solved so a
//! joint reaches a target position.
//!
//! The bind pose has no rotations: each joint sits at its parent's position
//! plus its own offset. A pose gives each joint a local rotation; a joint's
//! world rotation is its parent's world rotation times its own, and it turns
//! everything below it about its own position.

use glam::{DMat4, DQuat, DVec3};

use crate::file::Joint;

/// Positions closer than this, in metres, count as the same point.
const EPS: f64 = 1e-9;

/// Each joint's world position and rotation in a pose.
#[derive(Debug, Clone)]
pub struct World {
    pub positions: Vec<DVec3>,
    pub rotations: Vec<DQuat>,
}

/// Forward kinematics: world positions and rotations of every joint, given
/// each joint's local rotation. Parents come before their children.
pub fn world(joints: &[Joint], local: &[DQuat]) -> World {
    let mut positions = Vec::with_capacity(joints.len());
    let mut rotations = Vec::with_capacity(joints.len());
    for (j, joint) in joints.iter().enumerate() {
        let (p, r) = match joint.parent {
            Some(parent) => (positions[parent] + rotations[parent] * joint.local, rotations[parent] * local[j]),
            None => (joint.local, local[j]),
        };
        positions.push(p);
        rotations.push(r);
    }
    World { positions, rotations }
}

/// For each joint, the matrix that takes a bind-pose point to where the
/// joint carries it in the pose: `world(pose) * inverse(world(bind))`.
pub fn skinning(joints: &[Joint], local: &[DQuat]) -> Vec<DMat4> {
    let w = world(joints, local);
    joints
        .iter()
        .enumerate()
        .map(|(j, joint)| {
            DMat4::from_rotation_translation(w.rotations[j], w.positions[j]) * DMat4::from_translation(-joint.world)
        })
        .collect()
}

/// [`skinning`], with each joint also moved by `offset` from its bind
/// place, in its parent's frame, as a face bone moves in an expression.
pub fn skinning_moved(joints: &[Joint], local: &[DQuat], offset: &[DVec3]) -> Vec<DMat4> {
    let mut positions: Vec<DVec3> = Vec::with_capacity(joints.len());
    let mut rotations: Vec<DQuat> = Vec::with_capacity(joints.len());
    for (j, joint) in joints.iter().enumerate() {
        let (p, r) = match joint.parent {
            Some(parent) => (
                positions[parent] + rotations[parent] * (joint.local + offset[j]),
                rotations[parent] * local[j],
            ),
            None => (joint.local + offset[j], local[j]),
        };
        positions.push(p);
        rotations.push(r);
    }
    joints
        .iter()
        .enumerate()
        .map(|(j, joint)| DMat4::from_rotation_translation(rotations[j], positions[j]) * DMat4::from_translation(-joint.world))
        .collect()
}

/// Why a limb cannot reach its target.
#[derive(Debug, Clone, PartialEq)]
pub enum Miss {
    /// The target is farther than the two bones reach, or closer than they
    /// fold. Distances are from the limb's first joint, in metres.
    OutOfReach { distance: f64, min: f64, max: f64, root: DVec3 },
    /// The limb is straight and no pole was given, so it could bend any way.
    NoBendDirection,
    /// The pole points along the line from the limb's first joint to the target.
    PoleAlongLimb,
}

/// Turns the two joints above `end` so that `end` lands on `target`, and
/// keeps `end`'s own world rotation, so a foot stays level and a hand keeps
/// its angle.
///
/// The middle joint bends toward `pole` (a world direction), or, without
/// one, the way the limb already bends. `local` holds every joint's local
/// rotation and is updated in place. `end` must have a parent and a
/// grandparent.
pub fn reach(joints: &[Joint], local: &mut [DQuat], end: usize, target: DVec3, pole: Option<DVec3>) -> Result<(), Miss> {
    let mid = joints[end].parent.expect("end joint has a parent");
    let top = joints[mid].parent.expect("end joint has a grandparent");
    let w = world(joints, local);
    let (a, b, c) = (w.positions[top], w.positions[mid], w.positions[end]);
    let (l1, l2) = (joints[mid].local.length(), joints[end].local.length());

    let to_target = target - a;
    let d = to_target.length();
    let (min, max) = ((l1 - l2).abs(), l1 + l2);
    if d < min - EPS || d > max + EPS || d < EPS {
        return Err(Miss::OutOfReach { distance: d, min, max, root: a });
    }
    let u = to_target / d;

    // Which way the middle joint bends: across the line to the target.
    let bend = match pole {
        Some(p) => {
            let n = p - u * p.dot(u);
            if n.length() < 1e-6 * p.length().max(EPS) {
                return Err(Miss::PoleAlongLimb);
            }
            n.normalize()
        }
        None => {
            let along = (c - a).normalize_or_zero();
            let n = (b - a) - along * (b - a).dot(along);
            if n.length() < 1e-6 * l1 {
                return Err(Miss::NoBendDirection);
            }
            let n = n - u * n.dot(u);
            if n.length() < 1e-9 {
                return Err(Miss::NoBendDirection);
            }
            n.normalize()
        }
    };

    // Law of cosines for the angle at the first joint.
    let d = d.clamp(min, max);
    let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).sqrt();
    let new_b = a + l1 * (cos_a * u + sin_a * bend);

    let end_rotation = w.rotations[end];
    // Swing the first bone onto its new direction.
    let swing_top = DQuat::from_rotation_arc((b - a).normalize(), (new_b - a).normalize());
    turn(local, &w, joints, top, swing_top);
    // Then the second bone onto the target.
    let w = world(joints, local);
    let swing_mid = DQuat::from_rotation_arc((w.positions[end] - new_b).normalize(), (target - new_b).normalize());
    turn(local, &w, joints, mid, swing_mid);
    // The end joint keeps the world rotation it had.
    let w = world(joints, local);
    local[end] = (w.rotations[mid].inverse() * end_rotation).normalize();
    Ok(())
}

/// Applies a world-space rotation to joint `j` about its own position.
fn turn(local: &mut [DQuat], w: &World, joints: &[Joint], j: usize, by: DQuat) {
    let parent = joints[j].parent.map_or(DQuat::IDENTITY, |p| w.rotations[p]);
    local[j] = (parent.inverse() * by * w.rotations[j]).normalize();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joint(id: &str, parent: Option<usize>, local: DVec3, world: DVec3) -> Joint {
        Joint {
            id: id.into(),
            parent,
            local,
            world,
        }
    }

    /// root, hip at (0.1, 0.5, 0), knee 0.2 below, ankle 0.2 below that, toe ahead.
    fn leg() -> Vec<Joint> {
        vec![
            joint("root", None, DVec3::ZERO, DVec3::ZERO),
            joint("hip", Some(0), DVec3::new(0.1, 0.5, 0.0), DVec3::new(0.1, 0.5, 0.0)),
            joint("knee", Some(1), DVec3::new(0.0, -0.2, 0.0), DVec3::new(0.1, 0.3, 0.0)),
            joint("ankle", Some(2), DVec3::new(0.0, -0.2, 0.0), DVec3::new(0.1, 0.1, 0.0)),
            joint("toe", Some(3), DVec3::new(0.0, 0.0, 0.1), DVec3::new(0.1, 0.1, 0.1)),
        ]
    }

    #[test]
    fn bind_pose_world_matches_joints() {
        let js = leg();
        let w = world(&js, &vec![DQuat::IDENTITY; js.len()]);
        for (j, joint) in js.iter().enumerate() {
            assert!((w.positions[j] - joint.world).length() < 1e-15);
        }
        for m in skinning(&js, &vec![DQuat::IDENTITY; js.len()]) {
            assert!(m.abs_diff_eq(DMat4::IDENTITY, 1e-15));
        }
    }

    #[test]
    fn leg_reaches_its_target_and_the_knee_bends_toward_the_pole() {
        let js = leg();
        let mut local = vec![DQuat::IDENTITY; js.len()];
        let target = DVec3::new(0.1, 0.2, 0.1);
        reach(&js, &mut local, 3, target, Some(DVec3::Z)).unwrap();
        let w = world(&js, &local);
        assert!((w.positions[3] - target).length() < 1e-12, "{}", w.positions[3]);
        // Bones keep their lengths.
        assert!((w.positions[2].distance(w.positions[1]) - 0.2).abs() < 1e-12);
        assert!((w.positions[3].distance(w.positions[2]) - 0.2).abs() < 1e-12);
        // The knee comes forward (+Z), toward the pole.
        assert!(w.positions[2].z > 0.1, "{}", w.positions[2]);
        // The foot keeps its world rotation, so the toe stays level and ahead.
        assert!((w.rotations[3].mul_vec3(DVec3::Z) - DVec3::Z).length() < 1e-12);
        assert!((w.positions[4] - (target + DVec3::new(0.0, 0.0, 0.1))).length() < 1e-12);
    }

    #[test]
    fn a_bent_limb_keeps_bending_its_own_way() {
        let mut js = leg();
        // Knee already a little forward.
        js[2].local = DVec3::new(0.0, -0.2, 0.02);
        js[2].world = js[1].world + js[2].local;
        js[3].world = js[2].world + js[3].local;
        let mut local = vec![DQuat::IDENTITY; js.len()];
        reach(&js, &mut local, 3, DVec3::new(0.1, 0.25, 0.05), None).unwrap();
        let w = world(&js, &local);
        assert!(w.positions[2].z > 0.05);
    }

    #[test]
    fn misses_are_explained() {
        let js = leg();
        let mut local = vec![DQuat::IDENTITY; js.len()];
        match reach(&js, &mut local, 3, DVec3::new(0.1, -0.5, 0.0), Some(DVec3::Z)) {
            Err(Miss::OutOfReach { distance, min, max, .. }) => {
                assert!((distance - 1.0).abs() < 1e-12 && min.abs() < 1e-12 && (max - 0.4).abs() < 1e-12);
            }
            other => panic!("{other:?}"),
        }
        // Straight at rest and no pole.
        assert_eq!(reach(&js, &mut local, 3, DVec3::new(0.1, 0.2, 0.0), None), Err(Miss::NoBendDirection));
        // Pole straight down the leg.
        assert_eq!(reach(&js, &mut local, 3, DVec3::new(0.1, 0.2, 0.0), Some(DVec3::NEG_Y)), Err(Miss::PoleAlongLimb));
        // Nothing moved.
        assert!(local.iter().all(|q| *q == DQuat::IDENTITY));
    }

    #[test]
    fn skinning_matrices_carry_bind_points_into_the_pose() {
        let js = leg();
        let mut local = vec![DQuat::IDENTITY; js.len()];
        reach(&js, &mut local, 3, DVec3::new(0.1, 0.2, 0.1), Some(DVec3::Z)).unwrap();
        let w = world(&js, &local);
        let m = skinning(&js, &local);
        for j in 0..js.len() {
            assert!((m[j].transform_point3(js[j].world) - w.positions[j]).length() < 1e-12);
        }
    }
}
