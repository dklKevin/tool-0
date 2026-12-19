//! The face rig: bones placed on any head from its eyes and mouth, the
//! skin weighted to them, and a library of expressions.
//!
//! Every bone is placed from the face's own landmarks, not from a human
//! template: the left eye's socket, its mirror, and the mouth. Their
//! centres on the head's surface give the face's axes (out to the left
//! eye, up from the mouth to the eyes, and forward) and its sizes (the
//! eye's radius, the mouth's half-width and half-height). Each bone's spot
//! is a step from a landmark in those terms, moved onto the head's surface,
//! so the same rig fits a human head, a golem's or a moth's with eyes on
//! the sides of its head.
//!
//! A bone takes the skin round its spot, out to a reach in the same terms,
//! by a smooth bump that falls to nothing at the reach. A vertex keeps the
//! two strongest bumps, less the third, so its bones change smoothly. The
//! weight comes out of the bone that carries the face: the head's, or the
//! jaw's below the mouth, so upper lip bones never move the lower lip.
//!
//! Expressions move the bones by steps in the same terms, so a smile is the
//! same size on any face. They are written to the GLB (glTF extras on the
//! head's node) for an engine or an animator to play.

use glam::{DQuat, DVec3};

use crate::file::{Blink, Jaw, Part, Socket};
use crate::geometry::{Spine, phi_of, scale_at, surface_at, surface_normal};

/// How far below the skin, against its reach, a bone sits.
const DEPTH: f64 = 0.2;

/// A bone of the face rig.
#[derive(Debug, Clone)]
pub struct FaceBone {
    pub joint: usize,
    /// The joint whose weight it takes: the head's bone, or the jaw.
    pub carrier: usize,
    /// The skin spot it moves, and how far its pull reaches, in metres. An
    /// eye's bone, which carries its eyeball, reaches no skin.
    pub at: DVec3,
    pub reach: f64,
}

/// One bone's part in an expression: its move from the bind pose, in its
/// parent's frame.
#[derive(Debug, Clone, Copy)]
pub struct Move {
    pub joint: usize,
    pub translation: DVec3,
    pub rotation: DQuat,
}

#[derive(Debug, Clone)]
pub struct Expression {
    pub name: &'static str,
    pub moves: Vec<Move>,
}

#[derive(Debug, Clone)]
pub struct FaceRig {
    /// The sweep the face is cut into, and the bone that carries the face.
    pub host: usize,
    pub head: usize,
    /// The face's landmarks and axes.
    pub frame: Frame,
    pub bones: Vec<FaceBone>,
    pub expressions: Vec<Expression>,
}

/// A bone to make: its name (with `_l` when it has a mirror), whether it is
/// a pair, whether the jaw carries it, its spot before it is moved onto the
/// surface, and its reach.
struct Spec {
    name: &'static str,
    pair: bool,
    jaw: bool,
    at: DVec3,
    reach: f64,
}

/// The face's landmarks and axes.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    /// Out to the left eye, up from the mouth to the eyes, and forward.
    pub x: DVec3,
    pub y: DVec3,
    pub z: DVec3,
    /// The left eye's centre on the surface, and its eyeball's centre.
    pub eye: DVec3,
    pub eyeball: DVec3,
    /// Between the eyes, on the surface; the mouth's centre.
    pub mid: DVec3,
    pub mouth: DVec3,
    /// The eye socket's radius, and the mouth's half-width and half-height.
    pub r: f64,
    pub mw: f64,
    pub mh: f64,
}

/// The nearest point on `host`'s surface to `q`, and the way out there.
fn onto(host: &Part, spine: &Spine, q: DVec3) -> (DVec3, DVec3) {
    let first = host.sections[0].t;
    let last = host.sections[host.sections.len() - 1].t;
    let t = spine.nearest(q).clamp(first, last);
    let f = spine.frame(t);
    let [sx, sy] = scale_at(host, t);
    let o = q - f.centre;
    let phi = (o.dot(f.depth) / sy).atan2(o.dot(f.across) / sx);
    (surface_at(host, spine, t, phi), surface_normal(host, spine, t, phi))
}

impl Frame {
    /// The face of `eyes` (the left eye's socket) and `mouth`, cut into
    /// `host`; `eyeball` is the eyeball's centre.
    pub fn new(host: &Part, eyes: &Socket, mouth: &Socket, eyeball: DVec3) -> Frame {
        let spine = Spine::new(&host.spine);
        let at = |s: &Socket| surface_at(host, &spine, s.t, phi_of(host, &spine, s.t, s.angle_deg));
        let eye = at(eyes);
        let other = DVec3::new(-eye.x, eye.y, eye.z);
        let mouth_at = at(mouth);
        let x = (eye - other).normalize_or(DVec3::X);
        let between = 0.5 * (eye + other);
        let up = between - mouth_at;
        let y = (up - x * up.dot(x)).normalize_or(DVec3::Y);
        let z = x.cross(y);
        let (mid, _) = onto(host, &spine, between + z * eye.distance(other));
        Frame {
            x,
            y,
            z,
            eye,
            eyeball,
            mid,
            mouth: mouth_at,
            r: eyes.half[0],
            mw: mouth.half[0],
            mh: mouth.half[1],
        }
    }

    /// The left mouth corner.
    fn corner(&self) -> DVec3 {
        self.mouth + self.x * self.mw
    }

    /// The bones to make, with lid corner bones if the eyes have lids.
    fn specs(&self, lids: bool) -> Vec<Spec> {
        let (x, y, r, mw, mh) = (self.x, self.y, self.r, self.mw, self.mh);
        let h = (self.mid - self.mouth).dot(y).max(r);
        let nose_tip = self.mid - y * (0.62 * h);
        let nostril = nose_tip + x * (0.55 * mw).max(0.3 * r) - y * (0.05 * h);
        let corner = self.corner();
        let spec = |name, pair, jaw, at, reach| Spec { name, pair, jaw, at, reach };
        let mut out = vec![
            spec("forehead", false, false, self.mid + y * (2.7 * r), 1.5 * r),
            spec("brow_centre", false, false, self.mid + y * (1.15 * r), 0.8 * r),
            spec("nose_bridge", false, false, self.mid - y * (0.18 * h), 0.8 * r),
            spec("nose_tip", false, false, nose_tip, 0.75 * r),
            spec("lip_upper", false, false, self.mouth + y * mh, 0.8 * mw),
            spec("lip_lower", false, true, self.mouth - y * mh, 0.8 * mw),
            spec("chin", false, true, self.mouth - y * (mh + CHIN * mw), 1.2 * mw),
            spec("brow_inner_l", true, false, self.eye + y * (1.45 * r) - x * (0.75 * r), 0.85 * r),
            spec("brow_mid_l", true, false, self.eye + y * (1.6 * r), 0.85 * r),
            spec("brow_outer_l", true, false, self.eye + y * (1.35 * r) + x * (0.9 * r), 0.85 * r),
            spec("forehead_l", true, false, self.eye + y * (2.6 * r) + x * (0.3 * r), 1.3 * r),
            spec("temple_l", true, false, self.eye + x * (1.7 * r) + y * (0.4 * r), 1.1 * r),
            spec("squint_l", true, false, self.eye - y * (1.3 * r), 0.75 * r),
            spec("cheek_upper_l", true, false, self.eye - y * (1.45 * r) + x * (0.95 * r), 0.95 * r),
            spec("cheek_l", true, false, self.eye.lerp(corner, 0.55) + x * (0.85 * r), 1.15 * r),
            spec("jowl_l", true, true, corner + x * (0.9 * r) - y * (mh + 0.7 * r), 1.1 * r),
            spec("nostril_l", true, false, nostril, 0.55 * r),
            spec("nasolabial_l", true, false, nostril.lerp(corner, 0.5) + x * (0.35 * mw), 0.75 * r),
            spec("lip_upper_l", true, false, self.mouth + x * (0.55 * mw) + y * mh, 0.7 * mw),
            spec("lip_corner_l", true, false, corner, 0.65 * mw),
            spec("lip_lower_l", true, true, self.mouth + x * (0.55 * mw) - y * mh, 0.7 * mw),
        ];
        if lids {
            out.push(spec("lid_inner_l", true, false, self.eye - x * (1.1 * r), 0.55 * r));
            out.push(spec("lid_outer_l", true, false, self.eye + x * (1.1 * r), 0.55 * r));
        }
        out
    }
}

/// A bone the rig makes: its id, its place, its parent, and its mirror if
/// it is the right one of a pair (index into the list).
pub struct Made {
    pub id: String,
    pub world: DVec3,
    pub jaw: bool,
    pub mirror_of: Option<usize>,
    pub at: DVec3,
    pub reach: f64,
}

/// The rig's bones for `frame` on `host`: each pair's left bone directly
/// followed by its right, then, if there are eyeballs, the eyes' bones.
pub fn bones(host: &Part, frame: &Frame, lids: bool, eyeballs: bool) -> Vec<Made> {
    let spine = Spine::new(&host.spine);
    let flip = |v: DVec3| DVec3::new(-v.x, v.y, v.z);
    let mut out = Vec::new();
    for s in frame.specs(lids) {
        let (at, n) = onto(host, &spine, s.at);
        let world = at - n * (DEPTH * s.reach);
        let index = out.len();
        out.push(Made {
            id: s.name.to_string(),
            world,
            jaw: s.jaw,
            mirror_of: None,
            at,
            reach: s.reach,
        });
        if s.pair {
            out.push(Made {
                id: format!("{}_r", s.name.strip_suffix("_l").expect("pairs end in _l")),
                world: flip(world),
                jaw: s.jaw,
                mirror_of: Some(index),
                at: flip(at),
                reach: s.reach,
            });
        }
    }
    if !eyeballs {
        return out;
    }
    let index = out.len();
    out.push(Made {
        id: "eye_l".to_string(),
        world: frame.eyeball,
        jaw: false,
        mirror_of: None,
        at: frame.eyeball,
        reach: 0.0,
    });
    out.push(Made {
        id: "eye_r".to_string(),
        world: flip(frame.eyeball),
        jaw: false,
        mirror_of: Some(index),
        at: flip(frame.eyeball),
        reach: 0.0,
    });
    out
}

/// How many joints hang below `head`, at any depth: the face's bones.
pub fn descendants(joints: &[crate::file::Joint], head: usize) -> usize {
    let mut below = vec![false; joints.len()];
    let mut count = 0;
    for (j, joint) in joints.iter().enumerate() {
        if joint.parent.is_some_and(|p| p == head || below[p]) {
            below[j] = true;
            count += 1;
        }
    }
    count
}

/// The bump a bone's pull falls off by: 1 at its spot, 0 at its reach.
fn bump(d: f64, reach: f64) -> f64 {
    if reach <= 0.0 || d >= reach {
        return 0.0;
    }
    let u = 1.0 - (d / reach).powi(2);
    u * u
}

/// The face rides the head alone out to this many times each bone's reach,
/// so the mouth's lining and the eyes' rims, inside, ride it too.
const COVER: f64 = 1.6;

/// How fully the face covers `p`: the sum of every bone's bump, widened by
/// [`COVER`], up to 1; and nothing below the chin, fading out over
/// [`UNDER_CHIN`] mouth half-widths, so the neck still bends the skin under
/// the jaw and round the collar.
pub fn coverage(rig: &FaceRig, p: DVec3) -> f64 {
    let f = &rig.frame;
    let chin = f.mouth - f.y * (f.mh + CHIN * f.mw);
    let below = (p - chin).dot(f.y);
    let fade = ((below + UNDER_CHIN * f.mw) / (UNDER_CHIN * f.mw)).clamp(0.0, 1.0);
    let fade = fade * fade * (3.0 - 2.0 * fade);
    fade * rig.bones.iter().map(|b| bump(p.distance(b.at), COVER * b.reach)).sum::<f64>().min(1.0)
}

/// How far below the mouth the chin's bone sits, past the lip, in mouth
/// half-widths; and how far below it the face's hold on the skin fades.
const CHIN: f64 = 1.1;
const UNDER_CHIN: f64 = 0.6;

/// The face rig's weights at `p`, as weights to move from carrier joints
/// to face bones: (face bone joint, carrier joint, share of the carrier's
/// weight). The two strongest bumps are kept, less the third, so a vertex
/// changes bones smoothly.
pub fn pulls(rig: &FaceRig, p: DVec3) -> Vec<(usize, usize, f64)> {
    let mut k: Vec<(usize, f64)> = rig
        .bones
        .iter()
        .enumerate()
        .map(|(i, b)| (i, bump(p.distance(b.at), b.reach)))
        .filter(|(_, w)| *w > 0.0)
        .collect();
    k.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let third = k.get(2).map_or(0.0, |x| x.1);
    k.truncate(2);
    k.into_iter()
        .filter_map(|(i, w)| {
            let w = w - third;
            (w > 1e-9).then(|| (rig.bones[i].joint, rig.bones[i].carrier, w))
        })
        .collect()
}

/// How one bone moves in an expression, for the left one of a pair or a
/// bone on the middle line: steps out (away from the middle), up and
/// forward, each in units of the eye's radius (`r`) or the mouth's
/// half-width (`m`); and, for a lid or the jaw, a turn.
#[derive(Clone, Copy)]
enum Step {
    /// Out, up, forward in eye radii.
    R(f64, f64, f64),
    /// Out, up, forward in mouth half-widths.
    M(f64, f64, f64),
    /// A lid's share of its blink (negative opens it wider).
    Lid(f64),
    /// The jaw opening, in degrees.
    Jaw(f64),
}

/// The expressions, by name: each bone's step. Pair bones are named by
/// their left one; the right one moves as its mirror image.
const LIBRARY: [(&str, &[(&str, Step)]); 5] = [
    (
        "smile",
        &[
            ("lip_corner_l", Step::M(0.2, 0.45, -0.15)),
            ("lip_upper_l", Step::M(0.08, 0.15, 0.0)),
            ("lip_lower_l", Step::M(0.08, 0.06, 0.0)),
            ("cheek_l", Step::R(0.0, 0.3, 0.1)),
            ("cheek_upper_l", Step::R(0.0, 0.2, 0.06)),
            ("squint_l", Step::R(0.0, 0.18, 0.0)),
            ("nasolabial_l", Step::M(0.1, 0.18, 0.06)),
            ("jowl_l", Step::R(0.05, 0.1, 0.0)),
            ("brow_outer_l", Step::R(0.0, 0.08, 0.0)),
            ("lid_lower_l", Step::Lid(0.2)),
        ],
    ),
    (
        "frown",
        &[
            ("lip_corner_l", Step::M(-0.05, -0.4, 0.0)),
            ("lip_lower", Step::M(0.0, 0.1, 0.1)),
            ("chin", Step::M(0.0, 0.15, 0.06)),
            ("brow_inner_l", Step::R(-0.12, -0.25, 0.0)),
            ("brow_mid_l", Step::R(0.0, -0.1, 0.0)),
            ("jowl_l", Step::R(0.0, -0.08, 0.0)),
            ("nasolabial_l", Step::M(0.0, -0.05, 0.0)),
        ],
    ),
    (
        "surprise",
        &[
            ("brow_inner_l", Step::R(0.0, 0.42, 0.0)),
            ("brow_mid_l", Step::R(0.0, 0.5, 0.0)),
            ("brow_outer_l", Step::R(0.0, 0.38, 0.0)),
            ("brow_centre", Step::R(0.0, 0.3, 0.0)),
            ("forehead_l", Step::R(0.0, 0.18, 0.0)),
            ("forehead", Step::R(0.0, 0.18, 0.0)),
            ("lid_upper_l", Step::Lid(-0.12)),
            ("lip_corner_l", Step::M(-0.1, 0.0, 0.0)),
            ("jaw", Step::Jaw(12.0)),
        ],
    ),
    (
        "anger",
        &[
            ("brow_inner_l", Step::R(-0.18, -0.38, 0.05)),
            ("brow_mid_l", Step::R(0.0, -0.18, 0.0)),
            ("brow_outer_l", Step::R(0.0, 0.1, 0.0)),
            ("brow_centre", Step::R(0.0, -0.22, 0.0)),
            ("squint_l", Step::R(0.0, 0.2, 0.0)),
            ("lid_upper_l", Step::Lid(0.18)),
            ("lid_lower_l", Step::Lid(0.22)),
            ("nostril_l", Step::R(0.08, 0.1, 0.0)),
            ("lip_upper_l", Step::M(0.0, 0.18, 0.03)),
            ("lip_corner_l", Step::M(0.04, -0.1, 0.0)),
            ("jaw", Step::Jaw(4.0)),
        ],
    ),
    (
        "sad",
        &[
            ("brow_inner_l", Step::R(-0.06, 0.42, 0.0)),
            ("brow_mid_l", Step::R(0.0, 0.08, 0.0)),
            ("brow_outer_l", Step::R(0.0, -0.25, 0.0)),
            ("lid_upper_l", Step::Lid(0.25)),
            ("lip_corner_l", Step::M(-0.03, -0.32, 0.0)),
            ("lip_lower", Step::M(0.0, -0.05, 0.05)),
            ("chin", Step::M(0.0, 0.08, 0.0)),
        ],
    ),
];

/// The expression names, in the order they are written.
pub fn names() -> impl Iterator<Item = &'static str> {
    LIBRARY.iter().map(|(n, _)| *n)
}

/// Builds the expression library for a face: `joint` finds a joint by id,
/// `mirror_of` gives each joint's mirror, `blinks` the lids, and `jaw` the
/// jaw with its hinge and the mouth's centre.
pub fn expressions(
    frame: &Frame,
    joint: &dyn Fn(&str) -> Option<usize>,
    mirror_of: &[usize],
    blinks: &[Blink],
    jaw: Option<(Jaw, DVec3)>,
) -> Vec<Expression> {
    let flip = |v: DVec3| DVec3::new(-v.x, v.y, v.z);
    LIBRARY
        .iter()
        .map(|(name, steps)| {
            let mut moves = Vec::new();
            for &(id, step) in *steps {
                let Some(j) = joint(id) else { continue };
                let pair = mirror_of[j] != j;
                let mut push = |translation: DVec3, rotation: DQuat| {
                    moves.push(Move { joint: j, translation, rotation });
                    if pair {
                        let (axis, angle) = rotation.to_axis_angle();
                        let rot = if angle.abs() > 1e-12 {
                            DQuat::from_axis_angle(DVec3::new(axis.x, -axis.y, -axis.z), angle)
                        } else {
                            DQuat::IDENTITY
                        };
                        moves.push(Move {
                            joint: mirror_of[j],
                            translation: flip(translation),
                            rotation: rot,
                        });
                    }
                };
                match step {
                    Step::R(o, u, f) | Step::M(o, u, f) => {
                        let unit = if matches!(step, Step::R(..)) { frame.r } else { frame.mw };
                        push((frame.x * o + frame.y * u + frame.z * f) * unit, DQuat::IDENTITY);
                    }
                    Step::Lid(share) => {
                        if let Some(b) = blinks.iter().find(|b| b.joint == j) {
                            moves.push(Move {
                                joint: j,
                                translation: DVec3::ZERO,
                                rotation: DQuat::from_axis_angle(b.axis, share * b.close),
                            });
                        }
                        if let Some(b) = blinks.iter().find(|b| b.joint == mirror_of[j] && mirror_of[j] != j) {
                            moves.push(Move {
                                joint: b.joint,
                                translation: DVec3::ZERO,
                                rotation: DQuat::from_axis_angle(b.axis, share * b.close),
                            });
                        }
                    }
                    Step::Jaw(degrees) => {
                        if let Some((_, hinge)) = jaw.filter(|(jw, _)| jw.joint == j) {
                            let axis = (frame.mouth - hinge).cross(-frame.y).try_normalize();
                            if let Some(axis) = axis {
                                moves.push(Move {
                                    joint: j,
                                    translation: DVec3::ZERO,
                                    rotation: DQuat::from_axis_angle(axis, std::hint::black_box(degrees).to_radians()),
                                });
                            }
                        }
                    }
                }
            }
            Expression { name, moves }
        })
        .collect()
}
