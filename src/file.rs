//! The character file: TOML parsing and strict validation into a [`Character`].
//!
//! Every problem is reported with the exact path in the file and a fix.
//! Validation collects all problems it can find instead of stopping at the first.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use glam::{DQuat, DVec2, DVec3};
use serde::Deserialize;

use crate::diag::Diagnostic;
use crate::geometry::Spine;

/// The implicit joint at the origin that every skeleton hangs from.
pub const ROOT_ID: &str = "root";
/// glTF skins in tool-0 may use at most this many joints, the root included.
pub const MAX_BONES: usize = 256;
/// Largest and smallest `oval_<n>` cross-section.
pub const MIN_SIDES: usize = 3;
pub const MAX_SIDES: usize = 64;
/// Allowed range for `meta.subdivisions`.
pub const MAX_SUBDIVISIONS: u32 = 4;
/// The largest `meta.tri_budget` a character may have, and the budget of a
/// file that gives none.
pub const MAX_TRI_BUDGET: u32 = 50_000;
/// Most joints below the bone that carries a rigged face: its rig, lids and
/// jaw, and anything else hung from the head, such as antennae.
pub const MAX_FACE_BONES: usize = 70;
/// `poly = "oval"`: tool-0 picks the part's corners and rings so its smooth
/// surface strays from the true curve by at most this share of the
/// character's height.
pub const SURFACE_TOLERANCE: f64 = 1.2e-4;
/// Fewest corners tool-0 gives an `oval` part. It always gives a multiple
/// of 4, so every join, socket, mitten and hip fits.
pub const AUTO_MIN_SIDES: usize = 12;

/// How finely tool-0 builds `oval` parts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Density {
    /// Largest distance, in metres, the smooth surface may stray from the
    /// true curve.
    pub tolerance: f64,
    /// Subdivision level the cage is smoothed to.
    pub level: u32,
}

impl Density {
    /// Corners for an oval whose larger half-width is `r`: enough that the
    /// smooth ring, `2^level` facets per cage edge, stays within the
    /// tolerance where it curves most. Evenly spaced corners on an ellipse
    /// sit closest where it curves most, so its larger half-width decides.
    pub fn sides(&self, r: f64) -> usize {
        ((self.cage(r) / 4.0).ceil() as usize * 4).clamp(AUTO_MIN_SIDES, MAX_SIDES)
    }

    /// Cage corners the tolerance asks round an oval of larger half-width
    /// `r`, before rounding up to a multiple of 4 and to the minimum.
    pub fn cage(&self, r: f64) -> f64 {
        let facets = std::f64::consts::TAU * (r / (8.0 * self.tolerance)).sqrt();
        facets / f64::from(1u32 << self.level)
    }
}
/// Most twist bones one joint's bone may have.
pub const MAX_TWIST: i64 = 4;
/// Largest spring stiffness.
pub const MAX_SPRING_STIFFNESS: f64 = 4.0;
/// Sharpest crease allowed. Each level of crease halves a bevel's width.
pub const MAX_CREASE: f64 = 4.0;

// ---------------------------------------------------------------------------
// Checked model
// ---------------------------------------------------------------------------

/// A validated character, ready to build.
#[derive(Debug, Clone)]
pub struct Character {
    pub name: String,
    pub target_height_m: f64,
    pub tri_budget: u32,
    /// Detail levels exported, the full mesh first; each has about half
    /// the triangles of the one before.
    pub lods: u32,
    pub subdivisions: u32,
    /// How finely `oval` parts are built; `None` when no part uses one.
    pub density: Option<Density>,
    /// The joint that opens the mouth, and the mouth's socket: index into
    /// `sockets`.
    pub jaw: Option<Jaw>,
    /// Index 0 is the implicit root; file joints follow in file order, each
    /// mirrored joint directly followed by its mirror image.
    pub joints: Vec<Joint>,
    /// For each joint, its mirror image; a joint that is not mirrored maps
    /// to itself.
    pub mirror_of: Vec<usize>,
    pub parts: Vec<Part>,
    /// Sorted by name.
    pub materials: Vec<Material>,
    /// Each joint's local rotation in the pose the file asks for, on top of
    /// the bind pose; all identity when the file has no pose.
    pub pose: Vec<DQuat>,
    /// Pose targets, mirrored ones included: the joint and where it was sent.
    pub targets: Vec<(usize, DVec3)>,
    /// Twist bones, made by `twist` on a joint. They come after every joint
    /// of the file, in the order of the joints they lie on.
    pub twists: Vec<Twist>,
    /// Helper bones, made by `helper` on a joint: each turns by a share of
    /// its driver's turn.
    pub helpers: Vec<Helper>,
    /// Each joint's spring settings, `None` for a joint that is not springy.
    pub springs: Vec<Option<Spring>>,
    /// Sockets cut into sweeps: the face's eyes and mouth. A mirrored pair
    /// is one entry.
    pub sockets: Vec<Socket>,
    /// Bulges, ridges and noses raised on sweeps, mirrored ones included.
    pub forms: Vec<crate::forms::Form>,
    /// The finger and thumb joints of mitten hands, and how each closes.
    pub grips: Vec<Grip>,
    /// The eyelid joints, and how each closes the eye.
    pub blinks: Vec<Blink>,
    /// Baked shading, from `[palette]`; `None` without one.
    pub shading: Option<Shading>,
    /// A baked texture set: `None` without `[textures]`.
    pub textures: Option<Textures>,
    /// The face rig, from `[head] rig = true`.
    pub face: Option<crate::rig::FaceRig>,
}

/// `[textures]`: bake colour, occlusion, roughness, metal, normal and
/// emissive maps into one square atlas of `size` pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Textures {
    pub size: u32,
    /// Depth of the materials' surface detail in the normal map, as a share
    /// of each detail's own depth.
    pub normal: f64,
}

/// Texture sizes `[textures]` takes.
pub const TEXTURE_SIZES: [u32; 4] = [256, 512, 1024, 2048];

/// Most detail levels `meta.lods` asks for, the full mesh included.
pub const MAX_LODS: u32 = 4;

/// Surface detail a material's texture carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Detail {
    /// Fine woven threads.
    Cloth,
    /// Padded cloth stitched in diamonds.
    Quilted,
    /// Grained hide.
    Leather,
    /// Metal beaten into shallow dents.
    Hammered,
    /// Rows of interlocked rings.
    Chainmail,
    /// Fine hair in streaks.
    Fur,
    /// Rows of small overlapping scales, as on a moth's wing.
    Scales,
    /// A compound eye's many facets: on an eye, it takes the eye texture's
    /// facets instead of a sclera.
    Facets,
}

impl Detail {
    pub const NAMES: [&'static str; 8] = ["cloth", "quilted", "leather", "hammered", "chainmail", "fur", "scales", "facets"];

    fn parse(name: &str) -> Option<Detail> {
        Some(match name {
            "cloth" => Detail::Cloth,
            "quilted" => Detail::Quilted,
            "leather" => Detail::Leather,
            "hammered" => Detail::Hammered,
            "chainmail" => Detail::Chainmail,
            "fur" => Detail::Fur,
            "scales" => Detail::Scales,
            "facets" => Detail::Facets,
            _ => return None,
        })
    }
}

/// Shading baked into vertex colours (see [`crate::shade`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shading {
    /// Brightness at the feet and at the top of the head.
    pub gradient: [f64; 2],
    /// How dark crevices go, 0 to 1.
    pub crevices: f64,
    /// How much tight outward curves brighten, 0 to 1.
    pub edges: f64,
}

/// Palette defaults: the value gradient, the brightness clamp (HSV value,
/// 0 to 1), and the crevice and edge strengths.
pub const DEFAULT_GRADIENT: [f64; 2] = [0.82, 1.0];
pub const DEFAULT_CLAMP: [f64; 2] = [0.08, 0.95];
pub const DEFAULT_CREVICES: f64 = 0.55;
pub const DEFAULT_EDGES: f64 = 0.15;
/// The palette's colour names, which a material's base may use.
pub const PALETTE_NAMES: [&str; 3] = ["primary", "secondary", "accent"];

/// An eyelid's joint: turning it by `close` radians about `axis` (in the
/// bind pose) closes the eye. The GLB records both in the bone's extras.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Blink {
    pub joint: usize,
    pub axis: DVec3,
    pub close: f64,
}

/// Eyelids round an eye socket's eyeball.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lids {
    /// How far open the lids are at rest, 0.2 to 1.
    pub open: f64,
    /// The eyeball's radius against the socket's.
    pub size: f64,
    /// The left eye's upper and lower lid joints, which tool-0 makes; the
    /// right eye's are their mirror images.
    pub joints: [usize; 2],
}

/// Lips round a mouth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lips {
    /// How far the lips stand out from the face at their fullest, in metres.
    pub thickness: f64,
    /// Their material, or `None` for the face's.
    pub material: Option<usize>,
}

/// A joint that closes a hand: turning it by a positive angle about `axis`
/// (in the bind pose, where every joint frame is the world's) curls its
/// fingers or thumb toward the palm. The GLB records the axis in the bone's
/// extras, for a runtime or an animator to make a fist.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grip {
    pub joint: usize,
    pub axis: DVec3,
}

/// A jaw: the head's surface below the mouth follows `joint`, so the mouth
/// opens when it turns.
#[derive(Debug, Clone, Copy)]
pub struct Jaw {
    pub joint: usize,
    /// The mouth: index into [`Character::sockets`].
    pub socket: usize,
}

/// A recess cut into a sweep, such as an eye socket or a mouth: an opening
/// on the sweep's surface whose lining runs in to a rounded bottom.
#[derive(Debug, Clone)]
pub struct Socket {
    /// Where it is declared, such as `head.eyes`, for errors.
    pub path: String,
    /// The sweep it is cut into: index into [`Character::parts`].
    pub host: usize,
    /// Centre of the opening: `t` along the host's spine and an angle round
    /// it, as a sheet's `angle` (0 the character's left, 90 up, or forward
    /// on an upright sweep).
    pub t: f64,
    pub angle_deg: f64,
    /// Half-size of the opening in metres: round the host, then along it.
    pub half: [f64; 2],
    /// How far in the lining goes, in metres.
    pub depth: f64,
    /// The lining's material: index into [`Character::materials`].
    pub material: usize,
    /// Also cut its mirror image across x = 0.
    pub mirror: bool,
    /// Eyelids round its eyeball; eye sockets only.
    pub lids: Option<Lids>,
    /// Lips round its opening; mouths only.
    pub lips: Option<Lips>,
    /// How much of its eyeball's radius stands out past the head's surface,
    /// as a compound eye does; eye sockets without lids only. Without it
    /// the eyeball sits [`EYE_RECESS`] of the socket's radius in.
    pub bulge: Option<f64>,
}

impl Socket {
    /// How far in from the opening an eyeball of radius `r` has its centre.
    pub fn eye_set(&self, r: f64) -> f64 {
        match self.bulge {
            Some(b) => r * (1.0 - b),
            None => EYE_RECESS * self.half[0] + r,
        }
    }
}

/// Where a joined sweep meets its host.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JoinAt {
    /// Through a hole cut in the host's side, such as a limb from a body.
    #[default]
    Side,
    /// Out of one end of the host, beside its mirror image: legs from the
    /// bottom of an upright body, sharing a crotch between them.
    Hip,
}

/// A twist bone: it lies on the bone of joint `on`, a `share` of the way to
/// `on`'s one child, `driver`, and should turn by that share of the
/// driver's twist about the bone, so a twisted wrist turns the forearm
/// gradually instead of wringing it at the joint. glTF cannot say so; the
/// GLB records it in the bone's extras for a runtime or an animator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Twist {
    pub joint: usize,
    pub on: usize,
    pub driver: usize,
    pub share: f64,
}

/// A helper bone: a joint beside `driver`, on the same parent, that should
/// turn by `share` of the driver's turn, such as a pauldron's bone that
/// rises half as far as the arm, so armor between two parts rides between
/// them. glTF cannot say so; the GLB records it in the bone's extras.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Helper {
    pub joint: usize,
    pub driver: usize,
    pub share: f64,
}

/// A springy joint: a runtime swings it after the motion around it, as VRM
/// spring bones do. The GLB records the settings in the bone's extras.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spring {
    /// How strongly it returns to its animated rotation.
    pub stiffness: f64,
    /// How much of its swing it loses each step, 0 to 1.
    pub drag: f64,
    /// How hard it is pulled down.
    pub gravity: f64,
}

#[derive(Debug, Clone)]
pub struct Joint {
    pub id: String,
    pub parent: Option<usize>,
    /// Position relative to the parent joint, in metres.
    pub local: DVec3,
    /// Position in the bind pose, in metres.
    pub world: DVec3,
}

#[derive(Debug, Clone)]
pub struct Part {
    pub id: String,
    /// Sweep: the joints it runs along, each the parent or a child of the
    /// one before; a sweep with a path: the one joint it follows. Rigid
    /// sheet: the one joint it follows. Chain sheet: its host's joints.
    pub joints: Vec<usize>,
    /// The joint that moves each stretch between consecutive `joints`: the
    /// parent of the two. A sweep with a path and a rigid sheet: their one
    /// joint. Chain sheet: its host's.
    pub bones: Vec<usize>,
    /// A sweep's centre line in the bind pose, in metres: its joints'
    /// positions, or its one joint's position plus each `path` point.
    /// Empty for a sheet.
    pub spine: Vec<DVec3>,
    /// Cross-sections of a sweep; empty for a sheet.
    pub sections: Vec<Section>,
    /// Crease along the corners of a sweep's `rect` sections; 0 is smooth.
    pub corner_crease: f64,
    /// Shape of a `sheet_membrane`; `None` for a sweep.
    pub sheet: Option<Sheet>,
    /// Shape of an `offset_shell`; `None` for anything else.
    pub shell: Option<Shell>,
    /// Index into [`Character::materials`].
    pub material: usize,
    pub bind: BindMode,
    /// Also build the part's mirror image across x = 0, on the mirrored
    /// joints (`_l` and `_r` swap).
    pub mirror: bool,
    /// The sweep this sweep joins: index into [`Character::parts`]. A joined
    /// sweep is built into its host's mesh as one surface, through a hole cut
    /// where its centre line leaves the host. `None` for a mesh of its own.
    pub join: Option<usize>,
    /// Where a joined sweep meets its host.
    pub join_at: JoinAt,
    /// How a sweep's last end is closed.
    pub end: End,
    /// The joints tool-0 adds for a mitten or a hand, by share channel: a
    /// mitten's fingers and thumb; a hand's thumb, then each finger, three
    /// joints each from the knuckle out. Empty for any other end.
    pub hand_bones: Vec<usize>,
    /// `poly = "oval"`: tool-0 chose its corners, adds rings to match, and
    /// shapes it smoothly between sections.
    pub auto: bool,
    /// A thin `oval` part, one the tolerance asks fewer corners of than the
    /// minimum gives it: the tolerance its rings follow its shape to, at
    /// each joint, halfway along each stretch and where its sections curve,
    /// instead of as far apart as its corners.
    pub thin: Option<f64>,    /// Spine positions (as section `t`) where a ring must sit besides the
    /// sections, such as a cover's hems.
    pub rings: Vec<f64>,    /// The direction across the sweep's first ring, square to its spine;
    /// `None` to take it from the world axes. A hair chunk lies flat on
    /// the surface it grows from.
    pub across: Option<DVec3>,
    /// A `wrap_strap`'s band; `None` for anything else.
    pub strap: Option<Strap>,
    /// A cloth sheet on its bone grid; `None` for anything else.
    pub cloth: Option<Cloth>,
    /// Barbs along a sweep, such as a moth's feathered antenna.
    pub plume: Option<Plume>,
    /// Stretches of an `oval` sweep built finer than the rest: from and to
    /// (as section `t`) and how much finer. Rings there are that much closer,
    /// and each ring has 2 or 4 times the corners (the power of two nearest).
    pub zones: Vec<[f64; 3]>,
}

/// Two rows of fine barbs along a sweep, from `from` of the way along it
/// to near its tip, as on a moth's feathered antenna. Each barb follows the
/// sweep where it is rooted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plume {
    pub from: f64,
    /// Barbs in each row.
    pub count: usize,
    /// The longest barb's length and width at its root, in metres.
    pub length: f64,
    pub width: f64,
    /// Degrees each barb leans toward the sweep's tip, and between the two
    /// rows round the sweep (180 lays them flat out to either side).
    pub angle: f64,
    pub spread: f64,
}

impl Part {
    /// Whether the part is a sweep, not a sheet, shell, strap or cloth.
    pub fn is_sweep(&self) -> bool {
        self.sheet.is_none() && self.shell.is_none() && self.strap.is_none() && self.cloth.is_none()
    }
}

/// A strap: a band wrapped round a joined surface along a closed path,
/// lying on the skin and on any covers there, moving with the skin.
#[derive(Debug, Clone, PartialEq)]
pub struct Strap {
    /// The surface it lies on: the part the others join.
    pub host: usize,
    /// The sweep its path is given on.
    pub part: usize,
    /// `[t, angle]` points round the sweep, angles rising; the band runs
    /// through them and back to the first a turn later.
    pub path: Vec<[f64; 2]>,
    pub width: f64,
    pub thickness: f64,
    /// Gap above what it lies on, in metres.
    pub gap: f64,
}

/// A cloth: a sheet hung from a line on a sweep, on a grid of spring
/// bones, such as a cape. Each column of the grid is a chain of joints down
/// the cloth; the sheet between columns blends their weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Cloth {
    /// Markings painted on it when textures are baked: a wing's eyespots
    /// and stripes, mirrored ones included.
    pub marks: Vec<Mark>,
    /// The joint the cloth hangs from.
    pub anchor: usize,
    /// Each column's joints, top to bottom; the last is the chain's end.
    pub columns: Vec<Vec<usize>>,
    /// Each column's points, top to bottom, at those joints.
    pub paths: Vec<Vec<DVec3>>,
    /// The way out of the sheet at each column's top, away from the body.
    pub out: Vec<DVec3>,
    pub thickness: f64,
}

/// A marking on a wing, in the bind pose: a spot of rings or a stripe, on
/// the sheet through `centre` square to `normal`.
#[derive(Debug, Clone, PartialEq)]
pub struct Mark {
    pub normal: DVec3,
    pub shape: MarkShape,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MarkShape {
    /// Rings of equal width round `centre`, out to `radius`, their colours
    /// from the outside in.
    Spot { centre: DVec3, radius: f64, colors: Vec<[u8; 3]> },
    /// A band `width` wide from `from` to `to`.
    Stripe { from: DVec3, to: DVec3, width: f64, color: [u8; 3] },
}

/// A rigid layer over part of a sweep, such as an armor plate: the region
/// between two spine positions and two angles round it, lifted off the
/// sweep's surface and given a thickness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shell {
    /// The sweep it covers: index into [`Character::parts`].
    pub host: usize,
    /// Spine positions of its two edges along the host, as section `t`.
    pub t: [f64; 2],
    /// Angles of its two edges round the host, as a sheet's `angle`,
    /// increasing; the second may pass 360.
    pub angle_deg: [f64; 2],
    /// Gap between the host's surface and the shell's inside, in metres.
    pub offset: f64,
    /// Full thickness in metres.
    pub thickness: f64,
    /// Crease round the shell's two outlines; 0 is smooth.
    pub rim_crease: f64,
    /// A shell that covers stretches of a joined surface (`cover`), such as
    /// clothes over a body and its limbs: the stretches, in order; empty for
    /// a shell over one `region`. `host` is then the part the others join.
    pub cover: [Option<Cover>; MAX_COVER],
}

/// Most stretches one cover may list.
pub const MAX_COVER: usize = 8;

/// A stretch of a sweep a cover lies over: all the way round it, or only
/// between two angles. A mirrored sweep's mirror image is covered too,
/// unless `mirror` is false.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cover {
    /// Index into [`Character::parts`].
    pub part: usize,
    /// Where along the part, as section `t`.
    pub t: [f64; 2],
    /// Between which angles round it, in degrees as a sheet's `angle`;
    /// `None` all the way round.
    pub angle: Option<[f64; 2]>,
    /// Which side of x = 0 it covers: `None` both, `Some(1.0)` the
    /// character's left only, `Some(-1.0)` the right only.
    pub only: Option<f64>,
}

impl Shell {
    /// Whether the shell covers a joined surface (`cover`).
    pub fn is_cover(&self) -> bool {
        self.cover[0].is_some()
    }
}

/// How a sweep's last end is closed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum End {
    /// A flat cap.
    Cap,
    /// A cup: the end rolls over into a rim round a hollow, such as an
    /// ear's bowl.
    Cup,
    /// Narrows to a sharp point at the end of the spine (t = 1).
    Point,
    /// Splits into two hooked points.
    Claw(Claw),
    /// A paw: the last ring becomes a row of knuckles, each growing a digit.
    Paw(Paw),
    /// A mitten: a palm, one block for the fingers, and a thumb.
    Mitten(Mitten),
    /// A hand: a palm, a row of fingers and a thumb, each on three joints.
    Hand(Hand),
}

/// A hand of separate fingers at the end of a sweep: past the sweep's end
/// joint the ring grows into a palm, which splits at the knuckles into a
/// row of fingers; a thumb grows from the palm's side. tool-0 adds three
/// joints to each finger and to the thumb, so every finger bends at its
/// knuckles (see [`crate::hand`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hand {
    /// From the end joint to the tip of the longest finger, in metres.
    pub length: f64,
    /// Half-width across the palm and half-thickness through it, in metres.
    pub scale: [f64; 2],
    /// Share of `length` before the knuckles.
    pub palm: f64,
    /// Fingers besides the thumb.
    pub fingers: usize,
    /// Each finger's length against the longest, from the thumb's side; the
    /// first `fingers` used.
    pub lengths: [f64; MAX_FINGERS],
    /// Angle between the first and last finger, in degrees.
    pub spread_deg: f64,
    /// How far each finger bends toward the palm at rest over its three
    /// joints, in degrees.
    pub curl_deg: f64,
    /// World direction the palm faces (not normalised).
    pub toward: DVec3,
    /// The thumb's length in metres, its angle out from the hand's
    /// direction, and how far it bends toward the palm, in degrees.
    pub thumb_length: f64,
    pub thumb_spread_deg: f64,
    pub thumb_curl_deg: f64,
    /// Rings added along the palm to match its corners, on an `oval` part.
    pub dense: bool,
    /// How finely it is built: below [`HAND_LOW_DETAIL`], fingers and thumb
    /// take fewer rings; the palm's rings are this much closer.
    pub detail: f64,
}

/// A hand's `detail` below which its fingers and thumb take fewer rings.
pub const HAND_LOW_DETAIL: f64 = 0.8;
/// Least and most `detail` on a hand or a curve array.
pub const SMALL_DETAIL: (f64, f64) = (0.5, 2.0);

/// Most fingers a hand may have besides its thumb, and limits on its
/// spread and curl, in degrees.
pub const MAX_FINGERS: usize = 4;
pub const MAX_HAND_SPREAD: f64 = 60.0;
pub const MAX_HAND_CURL: f64 = 240.0;

/// A mitten hand at the end of a sweep: past the sweep's end joint the ring
/// flattens into a palm, then a block for all the fingers together, which
/// bends toward the palm side and ends round, with a thumb from the palm's
/// side. tool-0 adds a joint for the fingers at the knuckles and one for
/// the thumb at its root, so the hand can close.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mitten {
    /// From the end joint to the fingertips, in metres.
    pub length: f64,
    /// Half-width across the palm and half-thickness through it, in metres.
    pub scale: [f64; 2],
    /// Share of `length` before the knuckles.
    pub palm: f64,
    /// How far the fingers bend toward the palm side at rest, in degrees.
    pub curl_deg: f64,
    /// World direction the palm faces (not normalised).
    pub toward: DVec3,
    /// The thumb's length in metres, its angle out from the hand's
    /// direction, and how far it bends toward the palm side, in degrees.
    pub thumb_length: f64,
    pub thumb_spread_deg: f64,
    pub thumb_curl_deg: f64,
    /// Rings added along the hand to match its corners, on an `oval` part.
    pub dense: bool,
}

/// Mitten limits: the palm's share of its length, and the largest curls and
/// thumb spread, in degrees.
pub const MITTEN_PALM: (f64, f64) = (0.2, 0.8);
pub const MAX_MITTEN_CURL: f64 = 120.0;
pub const MAX_THUMB_SPREAD: f64 = 90.0;

/// Most digits a paw may have.
pub const MAX_DIGITS: usize = 6;
/// Largest paw spread and curl, in degrees.
pub const MAX_PAW_SPREAD: f64 = 150.0;
pub const MAX_PAW_CURL: f64 = 180.0;

/// A paw at the end of a sweep: its last ring, at the end joint, is the row
/// of knuckles, and each digit grows from one knuckle. Digits follow the
/// sweep's end joint, so turning it curls them all.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Paw {
    pub digits: usize,
    /// Each digit's length in metres, the first `digits` used; digits run
    /// across the paw from its left to its right, seen from above with the
    /// digits pointing away.
    pub lengths: [f64; MAX_DIGITS],
    /// Angle between the first and last digit, in degrees.
    pub spread_deg: f64,
    /// How far each digit bends toward the sole over its length, in degrees.
    pub curl_deg: f64,
    /// World direction of the sole (not normalised).
    pub toward: DVec3,
    /// Digits end in a sharp point, or round.
    pub round: bool,
}

impl Paw {
    /// The digits' mean length, in metres.
    pub fn reach(&self) -> f64 {
        self.lengths[..self.digits].iter().sum::<f64>() / self.digits as f64
    }
}

/// Two hooked points side by side at the end of a sweep, such as an
/// insect's foot claws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Claw {
    /// Length of each hook along its curve, in metres.
    pub length: f64,
    /// Angle between the two hooks, in degrees.
    pub spread_deg: f64,
    /// How far each hook bends over its length, in degrees.
    pub curl_deg: f64,
    /// World direction the hooks bend toward (not normalised).
    pub toward: DVec3,
}

/// Largest claw spread and curl, in degrees.
pub const MAX_CLAW_SPREAD: f64 = 150.0;
pub const MAX_CLAW_CURL: f64 = 180.0;

/// A thin solid sheet attached to a sweep, such as a fin.
#[derive(Debug, Clone)]
pub struct Sheet {
    /// Index into [`Character::parts`] of the sweep it is attached to.
    pub host: usize,
    /// Direction round the host's spine, in degrees: 0 is the character's
    /// left (+X), 90 is up.
    pub angle_deg: f64,
    /// Rays in order across the sheet, each `[from, to]`. A point is
    /// `[t, out]`: `t` along the host's spine (0 at its first joint, 1 at its
    /// last, and may go past either end), `out` in metres from the spine
    /// toward `angle_deg` (negative goes the opposite way).
    pub rays: Vec<[DVec2; 2]>,
    /// Full thickness in metres.
    pub thickness: f64,
}

/// Sheet rays may run from this far before the host's start to this far
/// past its end, in host lengths.
pub const SHEET_T_RANGE: (f64, f64) = (-1.0, 2.0);

/// How a part's vertices follow its joints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindMode {
    /// Every vertex follows the part's first joint.
    Rigid,
    /// Weights blend smoothly between neighbouring joints along the chain.
    Chain,
    /// Each bone's stretch of the sweep is rigid; weights blend only in a
    /// short zone round each joint, so the limb bends there like a hinge.
    Segments,
    /// Soft skin: chain weights, then averaged over the surface within the
    /// part's thickness, so joints bend over a wider zone (see `soft`).
    Smooth,
    /// Shells only: each vertex takes the weights of the skin under it, so
    /// the shell bends with the body and keeps its gap.
    Follow,
}

#[derive(Debug, Clone, Copy)]
pub struct Section {
    /// Position along the sweep's spine, 0 at the first joint, 1 at the last.
    pub t: f64,
    pub poly: Poly,
    /// Half-widths of the cross-section in metres: across, then front to back.
    pub scale: [f64; 2],
    /// Crease on the ring of edges round the sweep at this section; 0 is smooth.
    pub crease: f64,
    /// How the section departs from an oval: squared, flattened or pinched.
    pub profile: Profile,
}

/// Most flat sides, and most pinches, one section may have.
pub const MAX_PROFILE_MARKS: usize = 4;

/// A section's shape against an oval, in half-widths (an oval is the unit
/// circle). Angles are the file's: 0 the character's left, 90 up, or
/// forward on an upright spine, in radians.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Profile {
    /// 0 an oval; toward 1 its sides straighten into a rounded square.
    pub square: f64,
    /// Sides cut flat: the direction each faces and how far in, as a share
    /// of the half-width. Unused slots have amount 0.
    pub flats: [(f64, f64); MAX_PROFILE_MARKS],
    /// Pinches: where each is, how deep as a share of the radius there,
    /// and its half-width as an angle. Unused slots have depth 0.
    pub pinches: [(f64, f64, f64); MAX_PROFILE_MARKS],
}

impl Profile {
    /// Whether the section is a plain oval.
    pub fn is_plain(&self) -> bool {
        self.square == 0.0 && self.flats.iter().all(|f| f.1 == 0.0) && self.pinches.iter().all(|p| p.1 == 0.0)
    }
}

/// A cross-section's shape, as corners of the cage ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Poly {
    /// `oval_<n>`: `n` corners evenly round an ellipse, the first on the
    /// `across` axis.
    Oval(usize),
    /// `rect`: the 4 corners of a rectangle, starting across and up.
    Rect,
}

impl Poly {
    pub fn sides(self) -> usize {
        match self {
            Poly::Oval(n) => n,
            Poly::Rect => 4,
        }
    }

    /// Corner `i`, in half-widths: `x` across, `y` front to back. Corners run
    /// counter-clockwise looking back down the spine.
    pub fn corner(self, i: usize) -> DVec2 {
        match self {
            Poly::Oval(n) => {
                let angle = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                DVec2::new(angle.cos(), angle.sin())
            }
            Poly::Rect => [
                DVec2::new(1.0, 1.0),
                DVec2::new(-1.0, 1.0),
                DVec2::new(-1.0, -1.0),
                DVec2::new(1.0, -1.0),
            ][i % 4],
        }
    }

    /// Whether the shape has corners that `corner_crease` can sharpen.
    pub fn has_corners(self) -> bool {
        matches!(self, Poly::Rect)
    }

    pub fn name(self) -> String {
        match self {
            Poly::Oval(0) => AUTO_POLY.to_string(),
            Poly::Oval(n) => format!("oval_{n}"),
            Poly::Rect => "rect".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Material {
    pub name: String,
    /// sRGB base colour as written in the file.
    pub base_srgb: [u8; 3],
    pub roughness: f64,
    pub metallic: f64,
    pub pattern: Option<Pattern>,
    /// Surface detail baked into the textures.
    pub detail: Option<Detail>,
    /// How much its edges are worn bright, 0 to 1.
    pub wear: f64,
    /// sRGB colour it glows with.
    pub emissive: Option<[u8; 3]>,
}

/// A procedural pattern baked into the material's colour texture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pattern {
    /// `count` bands round the body, evenly spaced along each sweep.
    /// `width` is the fraction of each repeat that is band colour.
    Bands {
        color_srgb: [u8; 3],
        count: u32,
        width: f64,
    },
}

/// Most bands one pattern may have.
pub const MAX_BANDS: u32 = 256;

// ---------------------------------------------------------------------------
// Raw file structure
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCharacter {
    meta: RawMeta,
    skeleton: RawSkeleton,
    #[serde(default)]
    parts: Vec<RawPart>,
    #[serde(default)]
    materials: BTreeMap<String, RawMaterial>,
    head: Option<RawHead>,
    palette: Option<RawPalette>,
    textures: Option<RawTextures>,
    // Sections of the planned format that tool-0 does not build yet.
    autopods: Option<toml::Value>,
    pose: Option<RawPose>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPalette {
    primary: Option<String>,
    secondary: Option<String>,
    accent: Option<String>,
    gradient: Option<[f64; 2]>,
    clamp: Option<[f64; 2]>,
    crevices: Option<f64>,
    edges: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawHead {
    part: String,
    #[serde(default)]
    mode: FaceMode,
    eyes: Option<RawEyes>,
    mouth: Option<RawMouth>,
    nose: Option<RawNose>,
    /// A full face rig: bones placed from the eyes and mouth, and
    /// expressions.
    #[serde(default)]
    rig: bool,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FaceMode {
    #[default]
    Sockets,
    Decal,
    None,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEyes {
    t: f64,
    angle: f64,
    radius: f64,
    depth: f64,
    material: String,
    eyeball: Option<RawEyeball>,
    lids: Option<RawLids>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLids {
    #[serde(default = "default_lids_open")]
    open: f64,
}

fn default_lids_open() -> f64 {
    0.85
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLips {
    thickness: f64,
    material: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEyeball {
    material: String,
    #[serde(default = "default_eyeball_size")]
    size: f64,
    iris: Option<RawIris>,
    pupil: Option<RawIris>,
    /// How much of the eyeball's radius stands out past the head's surface.
    bulge: Option<f64>,
}

/// Most of an eyeball's radius that may stand out of the head.
pub const MAX_BULGE: f64 = 0.8;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawIris {
    material: String,
    size: Option<f64>,
}

fn default_eyeball_size() -> f64 {
    0.8
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMouth {
    t: f64,
    angle: f64,
    size: [f64; 2],
    depth: f64,
    material: String,
    jaw: Option<String>,
    lips: Option<RawLips>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPose {
    #[serde(default)]
    targets: Vec<RawTarget>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTarget {
    joint: String,
    pos: [f64; 3],
    pole: Option<[f64; 3]>,
    #[serde(default)]
    mirror_x: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMeta {
    name: String,
    target_height_m: f64,
    tri_budget: Option<u32>,
    subdivisions: Option<u32>,
    lods: Option<u32>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSkeleton {
    joints: Vec<RawJoint>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawJoint {
    id: String,
    parent: String,
    pos: [f64; 3],
    #[serde(default)]
    role: Role,
    twist: Option<i64>,
    spring: Option<RawSpring>,
    helper: Option<RawHelper>,
    #[serde(default)]
    mirror_x: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawHelper {
    joint: String,
    #[serde(default = "default_helper_share")]
    share: f64,
}

fn default_helper_share() -> f64 {
    0.5
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSpring {
    #[serde(default = "default_spring_stiffness")]
    stiffness: f64,
    #[serde(default = "default_spring_drag")]
    drag: f64,
    #[serde(default)]
    gravity: f64,
}

fn default_spring_stiffness() -> f64 {
    1.0
}

fn default_spring_drag() -> f64 {
    0.4
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Role {
    Hub,
    #[default]
    Chain,
    IkLimb,
    SpringChain,
    Head,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Role::Hub => "hub",
            Role::Chain => "chain",
            Role::IkLimb => "ik_limb",
            Role::SpringChain => "spring_chain",
            Role::Head => "head",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPart {
    id: String,
    kind: PartKind,
    #[serde(default)]
    joints: Vec<String>,
    bind: Bind,
    material: String,
    #[serde(default)]
    sections: Vec<RawSection>,
    attach: Option<RawAttach>,
    #[serde(default)]
    rays: Vec<RawRay>,
    #[serde(default)]
    mirror_x: bool,
    #[serde(default)]
    path: Vec<[f64; 3]>,
    #[serde(default)]
    corner_crease: f64,
    solidify: Option<RawSolidify>,
    seams: Option<toml::Value>,
    join: Option<RawJoin>,
    end: Option<RawEnd>,
    claw: Option<RawClaw>,
    paw: Option<RawPaw>,
    mitten: Option<RawMitten>,
    hand: Option<RawHand>,
    region: Option<RawRegion>,
    cover: Option<RawCover>,
    array: Option<RawArray>,
    strap: Option<RawStrap>,
    cloth: Option<RawCloth>,
    wing: Option<RawWing>,
    plume: Option<RawPlume>,
    #[serde(default)]
    bulges: Vec<RawBulge>,
    #[serde(default)]
    ridges: Vec<RawRidge>,
    detail: Option<f64>,
    #[serde(default)]
    zones: Vec<RawZone>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawZone {
    t: [f64; 2],
    detail: f64,
}

/// Least and most `detail` on a part.
pub const PART_DETAIL: (f64, f64) = (0.25, 4.0);
/// Least and most `detail` in a zone.
pub const ZONE_DETAIL: (f64, f64) = (1.0, 4.0);

/// A sweep's `zones`, checked: each within the sweep's sections, none
/// overlapping another. Only an `oval` sweep that is not joined to another
/// takes them.
fn check_zones(p: &str, rp: &RawPart, sections: &[Section], auto: bool, errs: &mut Vec<Diagnostic>) -> Vec<[f64; 3]> {
    if rp.zones.is_empty() {
        return Vec::new();
    }
    if !auto {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.zones"),
            "zones need a sweep whose corners tool-0 chooses",
            "use poly = \"oval\" on every section, or remove zones",
        ));
        return Vec::new();
    }
    if rp.join.is_some() {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.zones"),
            "a joined sweep keeps its corners all along, so it takes no zones",
            "put zones on the sweep it joins, or remove them",
        ));
        return Vec::new();
    }
    let (Some(first), Some(last)) = (sections.first(), sections.last()) else { return Vec::new() };
    let mut out: Vec<[f64; 3]> = Vec::new();
    for (k, z) in rp.zones.iter().enumerate() {
        let zp = format!("{p}.zones[{k}]");
        let [lo, hi] = z.t;
        if !(lo.is_finite() && hi.is_finite() && lo < hi && lo >= first.t - 1e-9 && hi <= last.t + 1e-9) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{zp}.t"),
                format!("[{lo}, {hi}] is not a stretch of the sweep, {} to {}", first.t, last.t),
                format!("use [from, to] with from below to, both from {} to {}, e.g. t = [0.7, 1.0]", first.t, last.t),
            ));
            continue;
        }
        if !(z.detail.is_finite() && (ZONE_DETAIL.0..=ZONE_DETAIL.1).contains(&z.detail)) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{zp}.detail"),
                format!("{} is outside {} to {}", z.detail, ZONE_DETAIL.0, ZONE_DETAIL.1),
                "use how many times finer the stretch is built, e.g. detail = 2 for twice the corners and rings",
            ));
            continue;
        }
        if let Some(o) = out.iter().find(|o| lo < o[1] && hi > o[0]) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{zp}.t"),
                format!("[{lo}, {hi}] overlaps the zone [{}, {}]", o[0], o[1]),
                "give each stretch one zone",
            ));
            continue;
        }
        out.push([lo, hi, z.detail]);
    }
    out
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBulge {
    t: f64,
    angle: f64,
    size: [f64; 2],
    height: f64,
    #[serde(default)]
    mirror: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRidge {
    points: Vec<[f64; 2]>,
    width: f64,
    height: f64,
    #[serde(default)]
    mirror: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawNose {
    t: f64,
    #[serde(default = "default_nose_angle")]
    angle: f64,
    length: f64,
    width: f64,
    height: f64,
}

fn default_nose_angle() -> f64 {
    90.0
}

/// Largest size of a bulge, ridge or nose, in metres.
pub const MAX_FORM_SIZE: f64 = 1.0;

/// The bulges and ridges of each sweep, and the head's nose, checked and
/// with mirrored ones added: a mirrored form is the same form at
/// `180 - angle`.
fn check_forms(raw: &RawCharacter, parts: &[Part], errs: &mut Vec<Diagnostic>) -> Vec<crate::forms::Form> {
    use crate::forms::{Form, FormKind};
    let mut out = Vec::new();
    let target = |p: &str, id: &str, errs: &mut Vec<Diagnostic>| -> Option<(usize, f64, f64)> {
        let i = parts.iter().position(|q| q.id == id)?;
        let q = &parts[i];
        if !q.is_sweep() || q.sections.is_empty() || q.sections[0].poly == Poly::Rect {
            errs.push(Diagnostic::new(
                "bad_value",
                p.to_string(),
                format!("`{id}` is not an oval sweep, so it cannot take bulges, ridges or a nose"),
                "put them on a sweep with oval sections",
            ));
            return None;
        }
        Some((i, q.sections[0].t, q.sections[q.sections.len() - 1].t))
    };
    let t_ok = |t: f64, lo: f64, hi: f64| t.is_finite() && t >= lo && t <= hi;
    let size_ok = |v: f64| v.is_finite() && v > 0.0 && v <= MAX_FORM_SIZE;
    let height_ok = |h: f64, reach: f64| h.is_finite() && h != 0.0 && h.abs() <= reach;
    for (ri, rp) in raw.parts.iter().enumerate() {
        if rp.bulges.is_empty() && rp.ridges.is_empty() {
            continue;
        }
        let p = format!("parts[{ri}]");
        let Some((part, lo, hi)) = target(&p, &rp.id, errs) else { continue };
        for (k, b) in rp.bulges.iter().enumerate() {
            let bp = format!("{p}.bulges[{k}]");
            let mut ok = true;
            if !t_ok(b.t, lo, hi) {
                errs.push(Diagnostic::new("bad_value", format!("{bp}.t"), format!("{} is outside the sweep's sections, {lo} to {hi}", b.t), format!("use a t from {lo} to {hi}")));
                ok = false;
            }
            if !b.angle.is_finite() {
                errs.push(Diagnostic::new("bad_value", format!("{bp}.angle"), "the angle is not a number", "use degrees round the sweep: 0 left, 90 up or forward"));
                ok = false;
            }
            if !b.size.iter().all(|&v| size_ok(v)) {
                errs.push(Diagnostic::new("bad_value", format!("{bp}.size"), format!("{:?} is not a size", b.size), format!("use half-extents in metres along the spine and round it, above 0 and at most {MAX_FORM_SIZE}, e.g. size = [0.06, 0.05]")));
                ok = false;
            }
            let reach = b.size[0].max(b.size[1]);
            if !height_ok(b.height, reach) {
                errs.push(Diagnostic::new("bad_value", format!("{bp}.height"), format!("{} is not a height for a bulge {reach} m across", b.height), "use metres out from the surface (below 0 to sink it), not 0 and at most the bulge's larger size"));
                ok = false;
            }
            if !ok {
                continue;
            }
            for angle in if b.mirror { vec![b.angle, 180.0 - b.angle] } else { vec![b.angle] } {
                out.push(Form { part, kind: FormKind::Bulge { t: b.t, angle, size: b.size }, height: b.height });
            }
        }
        for (k, r) in rp.ridges.iter().enumerate() {
            let rp_ = format!("{p}.ridges[{k}]");
            let mut ok = true;
            if r.points.len() < 2 || r.points.iter().any(|q| !t_ok(q[0], lo, hi) || !q[1].is_finite()) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{rp_}.points"),
                    "a ridge runs through at least 2 points on the sweep",
                    format!("use [t, angle] points with t from {lo} to {hi}, e.g. points = [[0.86, 60], [0.88, 90], [0.86, 120]]"),
                ));
                ok = false;
            }
            if !size_ok(r.width) {
                errs.push(Diagnostic::new("bad_value", format!("{rp_}.width"), format!("{} is not a width", r.width), format!("use its half-width in metres, above 0 and at most {MAX_FORM_SIZE}, e.g. width = 0.01")));
                ok = false;
            }
            if ok && !height_ok(r.height, 2.0 * r.width) {
                errs.push(Diagnostic::new("bad_value", format!("{rp_}.height"), format!("{} is not a height for a ridge {} m wide", r.height, r.width), "use metres out from the surface (below 0 for a groove), not 0 and at most twice its width"));
                ok = false;
            }
            if !ok {
                continue;
            }
            out.push(Form { part, kind: FormKind::Ridge { points: r.points.clone(), width: r.width }, height: r.height });
            if r.mirror {
                let points = r.points.iter().map(|q| [q[0], 180.0 - q[1]]).collect();
                out.push(Form { part, kind: FormKind::Ridge { points, width: r.width }, height: r.height });
            }
        }
    }
    if let Some(head) = &raw.head
        && let Some(n) = &head.nose
        && let Some((part, lo, hi)) = target("head.nose", &head.part, errs)
    {
        let mut ok = true;
        if !t_ok(n.t, lo, hi) {
            errs.push(Diagnostic::new("bad_value", "head.nose.t", format!("{} is outside the head's sections, {lo} to {hi}", n.t), "use where the bridge starts, between the eyes, e.g. the eyes' t"));
            ok = false;
        }
        if !n.angle.is_finite() {
            errs.push(Diagnostic::new("bad_value", "head.nose.angle", "the angle is not a number", "use 90 for the front of an upright head"));
            ok = false;
        }
        for (field, v) in [("length", n.length), ("width", n.width)] {
            if !size_ok(v) {
                errs.push(Diagnostic::new("bad_value", format!("head.nose.{field}"), format!("{v} is not a size"), format!("use metres, above 0 and at most {MAX_FORM_SIZE}")));
                ok = false;
            }
        }
        if !(n.height.is_finite() && n.height > 0.0 && n.height <= n.length.max(n.width)) {
            errs.push(Diagnostic::new("bad_value", "head.nose.height", format!("{} is not a height for this nose", n.height), "use how far its tip stands out, in metres, above 0 and at most its length"));
            ok = false;
        }
        if ok {
            out.push(Form { part, kind: FormKind::Nose { t: n.t, angle: n.angle, length: n.length, width: n.width }, height: n.height });
        }
    }
    out
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPlume {
    #[serde(default = "default_plume_from")]
    from: f64,
    count: i64,
    length: f64,
    width: f64,
    #[serde(default = "default_plume_angle")]
    angle: f64,
    #[serde(default = "default_plume_spread")]
    spread: f64,
}

fn default_plume_from() -> f64 {
    0.15
}

fn default_plume_angle() -> f64 {
    45.0
}

fn default_plume_spread() -> f64 {
    150.0
}

/// Most barbs in each row of a plume.
pub const MAX_PLUME_BARBS: i64 = 40;

/// A sweep's plume, checked.
fn check_plume(p: &str, rp: &RawPlume, errs: &mut Vec<Diagnostic>) -> Option<Plume> {
    let start = errs.len();
    let mut bad = |field: &str, problem: String, fix: &str| {
        errs.push(Diagnostic::new("bad_value", format!("{p}.plume.{field}"), problem, fix));
    };
    if !(rp.from.is_finite() && (0.0..=0.85).contains(&rp.from)) {
        bad("from", format!("{} is outside 0 to 0.85", rp.from), "use where along the sweep the barbs start, e.g. from = 0.15");
    }
    if !(2..=MAX_PLUME_BARBS).contains(&rp.count) {
        bad("count", format!("{} is outside 2 to {MAX_PLUME_BARBS}", rp.count), "use how many barbs each row has, e.g. count = 14");
    }
    for (field, v) in [("length", rp.length), ("width", rp.width)] {
        if !(v.is_finite() && v > 0.0) {
            bad(field, format!("{v} is not a {field} above 0 m"), "use the longest barb's size in metres, e.g. length = 0.04, width = 0.004");
        }
    }
    if !(rp.angle.is_finite() && (0.0..=80.0).contains(&rp.angle)) {
        bad("angle", format!("{} is outside 0 to 80", rp.angle), "use how far the barbs lean toward the tip, in degrees, e.g. angle = 45");
    }
    if !(rp.spread.is_finite() && (0.0..=180.0).contains(&rp.spread)) {
        bad("spread", format!("{} is outside 0 to 180", rp.spread), "use the degrees between the two rows, e.g. spread = 150");
    }
    (errs.len() == start).then_some(Plume {
        from: rp.from,
        count: rp.count as usize,
        length: rp.length,
        width: rp.width,
        angle: rp.angle,
        spread: rp.spread,
    })
}

/// A wing: a sheet fanned out from its joint on chains of spring joints,
/// one along each vein from the root to a point of its outline.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawWing {
    /// Along the leading edge from the root, and toward the trailing edge.
    span: [f64; 3],
    toward: [f64; 3],
    /// The far edge, leading edge first: each point `[along span, toward]`
    /// in metres from the root; a vein runs to each.
    outline: Vec<[f64; 2]>,
    #[serde(default = "default_wing_rows")]
    rows: i64,
    thickness: f64,
    /// How far out from the root the sheet starts, in metres.
    #[serde(default = "default_wing_base")]
    base: f64,
    /// How far the middle of each vein bows out of the sheet, as a share
    /// of its length: positive toward the side `span` × `toward` faces.
    #[serde(default)]
    camber: f64,
    spring: Option<RawSpring>,
    #[serde(default)]
    spots: Vec<RawSpot>,
    #[serde(default)]
    stripes: Vec<RawStripe>,
}

/// An eyespot on a wing: rings round `at` (in the outline's terms), their
/// colours from the outside in.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSpot {
    at: [f64; 2],
    radius: f64,
    colors: Vec<String>,
}

/// A stripe across a wing, between two points in the outline's terms.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawStripe {
    from: [f64; 2],
    to: [f64; 2],
    width: f64,
    color: String,
}

fn default_wing_rows() -> i64 {
    2
}

fn default_wing_base() -> f64 {
    0.02
}

/// Most joints along each vein of a wing.
pub const MAX_WING_ROWS: i64 = 6;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawStrap {
    part: String,
    path: Vec<[f64; 2]>,
    width: f64,
    thickness: f64,
    #[serde(default = "default_strap_gap")]
    gap: f64,
}

fn default_strap_gap() -> f64 {
    0.001
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCloth {
    part: String,
    top: Vec<[f64; 2]>,
    length: f64,
    #[serde(default = "default_cloth_columns")]
    columns: i64,
    #[serde(default = "default_cloth_rows")]
    rows: i64,
    thickness: f64,
    #[serde(default = "default_cloth_lift")]
    lift: f64,
    #[serde(default)]
    flare: f64,
    spring: Option<RawSpring>,
}

fn default_cloth_columns() -> i64 {
    7
}

fn default_cloth_rows() -> i64 {
    5
}

fn default_cloth_lift() -> f64 {
    0.03
}

/// Most columns and rows of a cloth's bone grid.
pub const MAX_CLOTH_COLUMNS: i64 = 16;
pub const MAX_CLOTH_ROWS: i64 = 12;

/// One value for every chunk, or `[first, last]` ramped along the curve.
#[derive(Debug, Deserialize, Clone, Copy)]
#[serde(untagged)]
enum RawRamp {
    One(f64),
    Two([f64; 2]),
}

impl RawRamp {
    fn ends(self) -> [f64; 2] {
        match self {
            RawRamp::One(v) => [v, v],
            RawRamp::Two(v) => v,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawArray {
    part: String,
    curve: Vec<[f64; 2]>,
    count: i64,
    length: RawRamp,
    width: RawRamp,
    thickness: f64,
    lift: Option<f64>,
    swing: Option<RawRamp>,
    detail: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCover {
    offset: f64,
    over: Vec<RawCoverPart>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCoverPart {
    part: String,
    t: [f64; 2],
    angle: Option<[f64; 2]>,
    mirror: Option<bool>,
}

/// `join = "body"`, or `join = { part = "body", at = "hip" }`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawJoin {
    Part(String),
    At(RawJoinAt),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawJoinAt {
    part: String,
    #[serde(default)]
    at: JoinAt,
}

impl RawJoin {
    fn part(&self) -> &str {
        match self {
            RawJoin::Part(p) => p,
            RawJoin::At(a) => &a.part,
        }
    }

    fn at(&self) -> JoinAt {
        match self {
            RawJoin::Part(_) => JoinAt::Side,
            RawJoin::At(a) => a.at,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMitten {
    length: f64,
    scale: [f64; 2],
    #[serde(default = "default_mitten_palm")]
    palm: f64,
    #[serde(default = "default_mitten_curl")]
    curl: f64,
    toward: Option<[f64; 3]>,
    thumb: RawThumb,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawHand {
    length: f64,
    scale: [f64; 2],
    #[serde(default = "default_mitten_palm")]
    palm: f64,
    #[serde(default = "default_fingers")]
    fingers: i64,
    lengths: Option<Vec<f64>>,
    #[serde(default = "default_hand_spread")]
    spread: f64,
    #[serde(default = "default_hand_curl")]
    curl: f64,
    toward: Option<[f64; 3]>,
    thumb: RawThumb,
    detail: Option<f64>,
}

fn default_fingers() -> i64 {
    4
}

fn default_hand_spread() -> f64 {
    12.0
}

fn default_hand_curl() -> f64 {
    30.0
}

fn default_mitten_palm() -> f64 {
    0.5
}

fn default_mitten_curl() -> f64 {
    20.0
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawThumb {
    length: f64,
    #[serde(default = "default_thumb_spread")]
    spread: f64,
    #[serde(default = "default_mitten_curl")]
    curl: f64,
}

fn default_thumb_spread() -> f64 {
    45.0
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRegion {
    part: String,
    t: [f64; 2],
    angle: [f64; 2],
    offset: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPaw {
    digits: i64,
    length: RawLengths,
    #[serde(default = "default_paw_spread")]
    spread: f64,
    #[serde(default = "default_paw_curl")]
    curl: f64,
    toward: Option<[f64; 3]>,
    #[serde(default)]
    tip: RawTip,
}

/// One length for every digit, or one per digit.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawLengths {
    One(f64),
    Each(Vec<f64>),
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RawTip {
    #[default]
    Point,
    Round,
}

fn default_paw_spread() -> f64 {
    60.0
}

fn default_paw_curl() -> f64 {
    30.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RawEnd {
    Cap,
    Point,
    Cup,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawClaw {
    length: f64,
    #[serde(default = "default_claw_spread")]
    spread: f64,
    #[serde(default = "default_claw_curl")]
    curl: f64,
    toward: Option<[f64; 3]>,
}

fn default_claw_spread() -> f64 {
    40.0
}

fn default_claw_curl() -> f64 {
    90.0
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAttach {
    part: String,
    angle: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRay {
    from: [f64; 2],
    to: [f64; 2],
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSolidify {
    thickness: f64,
    rim_crease: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum PartKind {
    Sweep,
    PatchNet,
    OffsetShell,
    SheetMembrane,
    WrapStrap,
    CurveArray,
    Autopod,
}

impl PartKind {
    fn name(self) -> &'static str {
        match self {
            PartKind::Sweep => "sweep",
            PartKind::PatchNet => "patch_net",
            PartKind::OffsetShell => "offset_shell",
            PartKind::SheetMembrane => "sheet_membrane",
            PartKind::WrapStrap => "wrap_strap",
            PartKind::CurveArray => "curve_array",
            PartKind::Autopod => "autopod",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Bind {
    Rigid,
    Chain,
    Segments,
    Smooth,
    Follow,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSection {
    t: f64,
    poly: String,
    scale: [f64; 2],
    #[serde(default)]
    crease: f64,
    #[serde(default)]
    square: f64,
    /// `[angle, amount]` pairs.
    #[serde(default)]
    flat: Vec<[f64; 2]>,
    /// `[angle, depth, width]` triples.
    #[serde(default)]
    pinch: Vec<[f64; 3]>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMaterial {
    base: String,
    #[serde(default = "default_roughness")]
    roughness: f64,
    #[serde(default)]
    metallic: f64,
    pattern: Option<RawPattern>,
    detail: Option<String>,
    #[serde(default)]
    wear: f64,
    emissive: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTextures {
    size: u32,
    #[serde(default = "default_normal")]
    normal: f64,
}

fn default_normal() -> f64 {
    1.0
}

fn default_roughness() -> f64 {
    0.5
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPattern {
    kind: PatternKind,
    color: String,
    count: u32,
    width: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum PatternKind {
    Bands,
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

/// Parses and validates a character file. On success also returns warnings.
pub fn parse(source: &str) -> Result<(Character, Vec<Diagnostic>), Vec<Diagnostic>> {
    parse_with(source, 1.0)
}

/// [`parse`], with `oval` parts built `coarsen` times as loosely as usual,
/// for fitting the triangle budget.
pub fn parse_with(source: &str, coarsen: f64) -> Result<(Character, Vec<Diagnostic>), Vec<Diagnostic>> {
    let de = toml::Deserializer::parse(source).map_err(|e| vec![syntax_error(source, &e)])?;
    let raw: RawCharacter =
        serde_path_to_error::deserialize(de).map_err(|e| vec![structure_error(source, &e)])?;
    validate(raw, coarsen)
}

fn line_col(source: &str, offset: usize) -> (usize, usize) {
    let offset = offset.min(source.len());
    let before = &source[..offset];
    let line = before.matches('\n').count() + 1;
    let col = before.rsplit('\n').next().map_or(0, |l| l.chars().count()) + 1;
    (line, col)
}

fn syntax_error(source: &str, err: &toml::de::Error) -> Diagnostic {
    let path = match err.span() {
        Some(span) => {
            let (line, col) = line_col(source, span.start);
            format!("line {line}, column {col}")
        }
        None => "file".to_string(),
    };
    Diagnostic::new(
        "syntax",
        path,
        format!("not valid TOML: {}", err.message().trim()),
        "fix the TOML syntax at that position",
    )
}

/// First `backticked` word in a serde message.
fn first_ticked(msg: &str) -> Option<&str> {
    let start = msg.find('`')? + 1;
    let len = msg[start..].find('`')?;
    Some(&msg[start..start + len])
}

fn structure_error(
    source: &str,
    err: &serde_path_to_error::Error<toml::de::Error>,
) -> Diagnostic {
    let inner = err.inner();
    let msg = inner.message().trim().to_string();
    let mut path = err.path().to_string();
    if path == "." {
        path.clear();
    }
    let at_line = inner
        .span()
        .map(|s| format!(" (line {})", line_col(source, s.start).0))
        .unwrap_or_default();
    let expected = msg.split_once("expected ").map(|(_, e)| e.to_string());
    let join = |path: &str, field: &str| {
        if path == field || path.ends_with(&format!(".{field}")) {
            path.to_string()
        } else if path.is_empty() {
            field.to_string()
        } else {
            format!("{path}.{field}")
        }
    };

    if msg.starts_with("unknown field") {
        let field = first_ticked(&msg).unwrap_or("?").to_string();
        let fix = match &expected {
            Some(e) => format!("remove `{field}`; fields allowed here: {e}"),
            None => format!("remove `{field}`"),
        };
        Diagnostic::new("unknown_field", join(&path, &field), format!("unknown field `{field}`{at_line}"), fix)
    } else if msg.starts_with("missing field") {
        let field = first_ticked(&msg).unwrap_or("?").to_string();
        Diagnostic::new(
            "missing_field",
            join(&path, &field),
            format!("required field `{field}` is missing{at_line}"),
            format!("add `{field}`"),
        )
    } else if msg.starts_with("unknown variant") {
        let value = first_ticked(&msg).unwrap_or("?");
        Diagnostic::new(
            "bad_value",
            path,
            format!("`{value}` is not a valid value{at_line}"),
            format!("use one of {}", expected.unwrap_or_default()),
        )
    } else if msg.starts_with("invalid type") || msg.starts_with("invalid length") {
        Diagnostic::new(
            "bad_type",
            path,
            format!("{msg}{at_line}"),
            match expected {
                Some(e) => format!("use {e}"),
                None => "use the type the format expects".to_string(),
            },
        )
    } else {
        Diagnostic::new("bad_value", path, format!("{msg}{at_line}"), "correct this value")
    }
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

const ID_RULE: &str = "use 1 to 64 letters, digits, `_` or `-`";

/// How far from x = 0 a mirrored joint must sit, in metres.
const SIDE_EPS: f64 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Right,
}

/// The side an id names (`_l` or `_r` at the end) and the id of its mirror
/// image, with the suffix swapped.
fn mirror_side(id: &str) -> Option<(Side, String)> {
    if let Some(stem) = id.strip_suffix("_l") {
        Some((Side::Left, format!("{stem}_r")))
    } else {
        id.strip_suffix("_r").map(|stem| (Side::Right, format!("{stem}_l")))
    }
}

fn not_built(path: String, what: &str) -> Diagnostic {
    Diagnostic::new(
        "not_supported",
        path.clone(),
        format!("{what} is part of the planned format but tool-0 does not build it yet"),
        format!("remove `{path}`"),
    )
}

fn list_ids<'a>(ids: impl Iterator<Item = &'a str>) -> String {
    let all: Vec<&str> = ids.collect();
    if all.is_empty() {
        return "none are declared".to_string();
    }
    let shown: Vec<String> = all.iter().take(12).map(|s| format!("`{s}`")).collect();
    let more = if all.len() > 12 {
        format!(" and {} more", all.len() - 12)
    } else {
        String::new()
    };
    format!("{}{more}", shown.join(", "))
}

/// The cross-section name that lets tool-0 choose an oval's corners.
pub const AUTO_POLY: &str = "oval";

/// Parses a cross-section name: `oval_<n>` or `rect`. `oval`, whose corners
/// tool-0 chooses, is resolved by [`check_sections`].
pub fn parse_poly(name: &str) -> Option<Poly> {
    if name == "rect" {
        return Some(Poly::Rect);
    }
    let digits = name.strip_prefix("oval_")?;
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let n: usize = digits.parse().ok()?;
    (MIN_SIDES..=MAX_SIDES).contains(&n).then_some(Poly::Oval(n))
}

/// A crease value: a number from 0 to [`MAX_CREASE`].
fn check_crease(path: String, value: f64, errs: &mut Vec<Diagnostic>) {
    if !(value.is_finite() && (0.0..=MAX_CREASE).contains(&value)) {
        errs.push(Diagnostic::new(
            "bad_value",
            path,
            format!("{value} is outside 0 to {MAX_CREASE}"),
            format!(
                "use 0 for smooth up to {MAX_CREASE} for a tight bevel; each step halves the bevel, e.g. 2"
            ),
        ));
    }
}

fn parse_hex(s: &str) -> Option<[u8; 3]> {
    let hex = s.strip_prefix('#')?;
    if hex.len() != 6 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).ok();
    Some([byte(0)?, byte(2)?, byte(4)?])
}

/// A sweep on one joint along its own path: the joint, and the path's
/// points in the bind pose.
fn check_path(
    p: &str,
    rp: &RawPart,
    bind: BindMode,
    joints: &[Joint],
    joint_index: &HashMap<String, usize>,
    joint_ids: &[&str],
    errs: &mut Vec<Diagnostic>,
) -> (Vec<usize>, Vec<DVec3>, bool) {
    let mut ok = true;
    let mut joint = None;
    if rp.joints.len() != 1 {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.joints"),
            format!("a sweep with a path follows one joint, got {}", rp.joints.len()),
            "set joints = [\"<the joint it moves with>\"], or remove path to run the sweep along the joints",
        ));
        ok = false;
    } else {
        match joint_index.get(rp.joints[0].as_str()) {
            Some(&ji) if ji != 0 => joint = Some(ji),
            _ => {
                errs.push(Diagnostic::new(
                    "unknown_ref",
                    format!("{p}.joints[0]"),
                    format!("no joint named `{}`", rp.joints[0]),
                    format!("use a declared joint: {}", list_ids(joint_ids.iter().copied())),
                ));
                ok = false;
            }
        }
    }
    if bind != BindMode::Rigid {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.bind"),
            "a sweep with a path follows one joint, so it is rigid",
            "use bind = \"rigid\"",
        ));
        ok = false;
    }
    if rp.path.len() < 2 {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.path"),
            format!("a path needs at least 2 points, got {}", rp.path.len()),
            "list the centre line's points relative to the joint, e.g. path = [[0, 0, 0], [0, 0.1, 0]]",
        ));
        ok = false;
    }
    let mut spine: Vec<DVec3> = Vec::with_capacity(rp.path.len());
    for (k, q) in rp.path.iter().enumerate() {
        if !q.iter().all(|v| v.is_finite()) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.path[{k}]"),
                "point has a value that is not a finite number",
                "use three numbers in metres, relative to the joint",
            ));
            ok = false;
            continue;
        }
        let point = DVec3::from_array(*q);
        if let Some(&last) = spine.last()
            && (point - last).length() < 1e-6
        {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.path[{k}]"),
                format!("point {k} sits on point {}, so the sweep has no length there", k - 1),
                "move it away from the point before, or remove it",
            ));
            ok = false;
        }
        spine.push(point);
    }
    let base = joint.map_or(DVec3::ZERO, |j| joints[j].world);
    (joint.into_iter().collect(), spine.iter().map(|q| base + *q).collect(), ok)
}

/// A sweep's joints: at least two, each the parent or a child of the one
/// before, none twice. A sweep may run up the skeleton and back down, such
/// as from a tail's tip through the hips to the head.
fn check_chain(
    p: &str,
    rp: &RawPart,
    joints: &[Joint],
    joint_index: &HashMap<String, usize>,
    joint_ids: &[&str],
    orphans: &[bool],
    errs: &mut Vec<Diagnostic>,
) -> (Vec<usize>, bool) {
    let mut chain = Vec::new();
    let mut chain_ok = true;
    if rp.joints.len() < 2 {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.joints"),
            format!("a sweep needs at least 2 joints, got {}", rp.joints.len()),
            "list the joints the sweep runs along, from start to end, e.g. joints = [\"body\", \"top\"]",
        ));
        chain_ok = false;
    }
    for (k, jid) in rp.joints.iter().enumerate() {
        match joint_index.get(jid.as_str()) {
            Some(&ji) if ji != 0 => chain.push(ji),
            _ => {
                errs.push(Diagnostic::new(
                    "unknown_ref",
                    format!("{p}.joints[{k}]"),
                    format!("no joint named `{jid}`"),
                    format!("use a declared joint: {}", list_ids(joint_ids.iter().copied())),
                ));
                chain_ok = false;
            }
        }
    }
    if chain_ok {
        for k in 1..chain.len() {
            let (a, b) = (chain[k - 1], chain[k]);
            if orphans[a] || orphans[b] {
                // Already reported at the joint's parent.
                chain_ok = false;
            } else if chain[..k].contains(&b) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.joints[{k}]"),
                    format!("`{}` is already on the sweep", joints[b].id),
                    "list each joint once; a sweep runs along a path through the skeleton without turning back",
                ));
                chain_ok = false;
            } else if joints[b].parent != Some(a) && joints[a].parent != Some(b) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.joints[{k}]"),
                    format!("`{}` is neither a child nor the parent of `{}`", joints[b].id, joints[a].id),
                    format!(
                        "a sweep runs along neighbouring joints, each the parent or a child of the one before; set parent = \"{}\" on `{}` or reorder the list",
                        joints[a].id, joints[b].id
                    ),
                ));
                chain_ok = false;
            } else if (joints[b].world - joints[a].world).length() < 1e-6 {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.joints[{k}]"),
                    format!("`{}` sits on `{}`, so the sweep has no length there", joints[b].id, joints[a].id),
                    format!("give `{}` a non-zero pos", joints[b].id),
                ));
                chain_ok = false;
            }
        }
    }
    (chain, chain_ok)
}

/// A sweep's cross-sections: at least two, in increasing t, one shape.
/// A sweep's sections, and whether tool-0 chose their corners (`oval`):
/// then each gets [`Density::sides`] for the part's widest section.
fn check_sections(p: &str, rp: &RawPart, density: &Density, errs: &mut Vec<Diagnostic>) -> (Vec<Section>, bool, Option<f64>) {
    let mut sections = Vec::new();
    if rp.sections.len() < 2 {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.sections"),
            format!("a sweep needs at least 2 sections, got {}", rp.sections.len()),
            "add sections at t = 0.0 and t = 1.0, e.g. { t = 0.0, poly = \"oval_8\", scale = [0.1, 0.1] }",
        ));
    }
    let mut first_poly: Option<Poly> = None;
    let mut prev_t: Option<f64> = None;
    for (k, s) in rp.sections.iter().enumerate() {
        let sp = format!("{p}.sections[{k}]");
        if !(s.t.is_finite() && (0.0..=1.0).contains(&s.t)) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{sp}.t"),
                format!("{} is outside 0 to 1", s.t),
                "use 0.0 for the first joint, 1.0 for the last, and values between for the rest",
            ));
        } else if let Some(pt) = prev_t
            && s.t <= pt
        {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{sp}.t"),
                format!("t = {} does not come after the previous section's t = {pt}", s.t),
                "list sections in increasing t",
            ));
        }
        if s.t.is_finite() {
            prev_t = Some(s.t);
        }
        // `oval` stands as oval_0 until its corners are chosen below.
        let poly = if s.poly == AUTO_POLY { Some(Poly::Oval(0)) } else { parse_poly(&s.poly) };
        match poly {
            None => errs.push(Diagnostic::new(
                "bad_value",
                format!("{sp}.poly"),
                format!("unknown cross-section `{}`", s.poly),
                format!(
                    "use \"oval\" and tool-0 chooses the corners, oval_<n> with n from {MIN_SIDES} to {MAX_SIDES}, or \"rect\""
                ),
            )),
            Some(q) => match first_poly {
                None => first_poly = Some(q),
                Some(f) if f != q => errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{sp}.poly"),
                    format!("`{}` differs from the first section's `{}`", s.poly, f.name()),
                    format!("use {} for every section of this part", f.name()),
                )),
                Some(_) => {}
            },
        }
        check_crease(format!("{sp}.crease"), s.crease, errs);
        if !s.scale.iter().all(|v| v.is_finite() && *v > 0.0) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{sp}.scale"),
                "scale values must be positive numbers",
                "use half-widths in metres, e.g. scale = [0.1, 0.08]",
            ));
        }
        let profile = check_profile(&sp, s, poly, errs);
        sections.push(Section {
            t: s.t,
            poly: poly.unwrap_or(Poly::Oval(0)),
            scale: s.scale,
            crease: s.crease,
            profile,
        });
    }
    let auto = !rp.sections.is_empty() && rp.sections.iter().all(|s| s.poly == AUTO_POLY);
    let widest = sections
        .iter()
        .flat_map(|s| s.scale)
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(0.0, f64::max);
    if auto && widest > 0.0 {
        let n = density.sides(widest);
        for s in &mut sections {
            s.poly = Poly::Oval(n);
        }
    }
    // Thin: the minimum's corners are more than its tolerance asks. A part
    // that joins another, or ends in a hand, mitten, paw or claw, keeps its
    // rings as far apart as its corners.
    let plain_end = rp.hand.is_none() && rp.mitten.is_none() && rp.paw.is_none() && rp.claw.is_none();
    let thin = (auto && widest > 0.0 && rp.join.is_none() && plain_end && density.cage(widest) <= (AUTO_MIN_SIDES - 4) as f64)
        .then_some(density.tolerance);
    (sections, auto, thin)
}

/// Most a flat side may cut in, as a share of the half-width.
pub const MAX_FLAT: f64 = 0.6;
/// Deepest pinch, as a share of the radius.
pub const MAX_PINCH: f64 = 0.5;
/// Narrowest and widest pinch half-width, in degrees.
pub const PINCH_WIDTH: (f64, f64) = (5.0, 120.0);

/// A section's `square`, `flat` and `pinch`, which an oval section may have.
fn check_profile(sp: &str, s: &RawSection, poly: Option<Poly>, errs: &mut Vec<Diagnostic>) -> Profile {
    let mut profile = Profile::default();
    let any = s.square != 0.0 || !s.flat.is_empty() || !s.pinch.is_empty();
    if any && poly == Some(Poly::Rect) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{sp}.poly"),
            "a `rect` section is already square, so it takes no `square`, `flat` or `pinch`",
            "use poly = \"oval\" to shape the section",
        ));
        return profile;
    }
    if !(s.square.is_finite() && (0.0..=1.0).contains(&s.square)) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{sp}.square"),
            format!("{} is outside 0 to 1", s.square),
            "use 0 for an oval, up to 1 for a rounded square",
        ));
    } else {
        profile.square = s.square;
    }
    let angle_ok = |a: f64| a.is_finite() && (-360.0..=360.0).contains(&a);
    if s.flat.len() > MAX_PROFILE_MARKS {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{sp}.flat"),
            format!("{} flat sides, more than {MAX_PROFILE_MARKS}", s.flat.len()),
            format!("keep at most {MAX_PROFILE_MARKS} flat sides on one section"),
        ));
    }
    for (k, &[angle, amount]) in s.flat.iter().take(MAX_PROFILE_MARKS).enumerate() {
        if !angle_ok(angle) || !(amount.is_finite() && amount > 0.0 && amount <= MAX_FLAT) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{sp}.flat[{k}]"),
                format!("[{angle}, {amount}] is not a side to flatten"),
                format!("use [angle, amount]: the side's direction in degrees (0 left, 90 up or forward), and how far in from above 0 to {MAX_FLAT}, e.g. [270, 0.3] for a flat back"),
            ));
            continue;
        }
        profile.flats[k] = (angle.to_radians(), amount);
    }
    if s.pinch.len() > MAX_PROFILE_MARKS {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{sp}.pinch"),
            format!("{} pinches, more than {MAX_PROFILE_MARKS}", s.pinch.len()),
            format!("keep at most {MAX_PROFILE_MARKS} pinches on one section"),
        ));
    }
    for (k, &[angle, depth, width]) in s.pinch.iter().take(MAX_PROFILE_MARKS).enumerate() {
        let ok = angle_ok(angle)
            && depth.is_finite()
            && depth > 0.0
            && depth <= MAX_PINCH
            && width.is_finite()
            && (PINCH_WIDTH.0..=PINCH_WIDTH.1).contains(&width);
        if !ok {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{sp}.pinch[{k}]"),
                format!("[{angle}, {depth}, {width}] is not a pinch"),
                format!(
                    "use [angle, depth, width]: where in degrees, how deep from above 0 to {MAX_PINCH} of the radius, and its half-width from {} to {} degrees, e.g. [270, 0.15, 25] for a groove down the back",
                    PINCH_WIDTH.0, PINCH_WIDTH.1
                ),
            ));
            continue;
        }
        profile.pinches[k] = (angle.to_radians(), depth, width.to_radians());
    }
    profile
}

/// How a sweep's last end is closed: `end` or `claw`, not both.
fn check_end(p: &str, rp: &RawPart, sections: &[Section], errs: &mut Vec<Diagnostic>) -> End {
    let last = sections.last();
    if let Some(hand) = &rp.hand {
        for (field, present) in [
            ("end", rp.end.is_some()),
            ("claw", rp.claw.is_some()),
            ("paw", rp.paw.is_some()),
            ("mitten", rp.mitten.is_some()),
        ] {
            if present {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.{field}"),
                    "a sweep ends in a cap, a point, a claw, a paw, a mitten or a hand, so it takes one of `end`, `claw`, `paw`, `mitten` and `hand`",
                    format!("remove `{field}` or `hand`"),
                ));
            }
        }
        return check_hand(p, hand, sections, errs);
    }
    if let Some(mitten) = &rp.mitten {
        for (field, present) in [("end", rp.end.is_some()), ("claw", rp.claw.is_some()), ("paw", rp.paw.is_some())] {
            if present {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.{field}"),
                    "a sweep ends in a cap, a point, a claw, a paw or a mitten, so it takes one of `end`, `claw`, `paw` and `mitten`",
                    format!("remove `{field}` or `mitten`"),
                ));
            }
        }
        return check_mitten(p, mitten, sections, errs);
    }
    if let Some(paw) = &rp.paw {
        for (field, present) in [("end", rp.end.is_some()), ("claw", rp.claw.is_some())] {
            if present {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.{field}"),
                    "a sweep ends in a cap, a point, a claw or a paw, so it takes one of `end`, `claw` and `paw`",
                    format!("remove `{field}` or `paw`"),
                ));
            }
        }
        return check_paw(p, paw, sections, errs);
    }
    match (rp.end, &rp.claw) {
        (Some(_), Some(_)) => {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.claw"),
                "a sweep ends in a cap, a point, a claw or a paw, so it takes one of `end`, `claw` and `paw`",
                "remove `end` or `claw`",
            ));
            End::Cap
        }
        (None | Some(RawEnd::Cap), None) => End::Cap,
        (Some(RawEnd::Cup), None) => End::Cup,
        (Some(RawEnd::Point), None) => {
            if let Some(s) = last
                && s.t.is_finite()
                && s.t > 1.0 - 1e-6
            {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.sections[{}].t", sections.len() - 1),
                    "with end = \"point\" the tip is at t = 1, so the last section must come before it",
                    "end the last section where the point starts to narrow, e.g. t = 0.8",
                ));
            }
            End::Point
        }
        (None, Some(c)) => {
            let cp = format!("{p}.claw");
            if !(c.length.is_finite() && c.length > 0.0) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{cp}.length"),
                    format!("{} is not a positive length", c.length),
                    "use each hook's length in metres, e.g. length = 0.004",
                ));
            }
            if !(c.spread.is_finite() && (0.0..=MAX_CLAW_SPREAD).contains(&c.spread)) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{cp}.spread"),
                    format!("{} is outside 0 to {MAX_CLAW_SPREAD}", c.spread),
                    "use the angle between the two hooks in degrees, e.g. spread = 40",
                ));
            }
            if !(c.curl.is_finite() && (0.0..=MAX_CLAW_CURL).contains(&c.curl)) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{cp}.curl"),
                    format!("{} is outside 0 to {MAX_CLAW_CURL}", c.curl),
                    "use how far each hook bends in degrees, e.g. curl = 90",
                ));
            }
            let toward = DVec3::from_array(c.toward.unwrap_or([0.0, -1.0, 0.0]));
            if !(toward.is_finite() && toward.length() > 1e-9) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{cp}.toward"),
                    "toward must be a non-zero direction",
                    "use a world direction for the hooks to bend toward, e.g. toward = [0, -1, 0] for down",
                ));
            }
            if let Some(s) = sections.first()
                && !matches!(s.poly, Poly::Oval(n) if n >= 4 && n % 2 == 0)
            {
                errs.push(Diagnostic::new(
                    "bad_value",
                    cp.clone(),
                    format!(
                        "a claw splits the end ring in two, so it needs an oval with an even number of corners, got `{}`",
                        s.poly.name()
                    ),
                    "use oval_6 or oval_8 sections",
                ));
            }
            End::Claw(Claw {
                length: c.length,
                spread_deg: c.spread,
                curl_deg: c.curl,
                toward,
            })
        }
    }
}

/// Fewest corners a mitten's sweep may have: its palm needs a block of
/// two on the thumb's side.
pub const MITTEN_MIN_SIDES: usize = 8;

/// A mitten's fields, and the sections it needs: an even oval of at least
/// [`MITTEN_MIN_SIDES`] corners, and a last section at t = 1 for the wrist.
fn check_mitten(p: &str, raw: &RawMitten, sections: &[Section], errs: &mut Vec<Diagnostic>) -> End {
    let mp = format!("{p}.mitten");
    if !(raw.length.is_finite() && raw.length > 0.0) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{mp}.length"),
            format!("{} is not a positive length", raw.length),
            "use the length from the wrist joint to the fingertips in metres, e.g. length = 0.2",
        ));
    }
    if !raw.scale.iter().all(|v| v.is_finite() && *v > 0.0) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{mp}.scale"),
            format!("[{}, {}] is not two positive half-sizes", raw.scale[0], raw.scale[1]),
            "use the palm's half-width and half-thickness in metres, e.g. scale = [0.06, 0.03]",
        ));
    }
    if !(raw.palm.is_finite() && (MITTEN_PALM.0..=MITTEN_PALM.1).contains(&raw.palm)) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{mp}.palm"),
            format!("{} is outside {} to {}", raw.palm, MITTEN_PALM.0, MITTEN_PALM.1),
            "use the share of the length before the knuckles, e.g. palm = 0.5",
        ));
    }
    let tp = format!("{mp}.thumb");
    if !(raw.thumb.length.is_finite() && raw.thumb.length > 0.0) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{tp}.length"),
            format!("{} is not a positive length", raw.thumb.length),
            "use the thumb's length in metres, e.g. length = 0.08",
        ));
    }
    for (path, v, hi, fix) in [
        (format!("{mp}.curl"), raw.curl, MAX_MITTEN_CURL, "use how far the fingers bend toward the palm in degrees, e.g. curl = 20"),
        (format!("{tp}.curl"), raw.thumb.curl, MAX_MITTEN_CURL, "use how far the thumb bends toward the palm in degrees, e.g. curl = 20"),
        (
            format!("{tp}.spread"),
            raw.thumb.spread,
            MAX_THUMB_SPREAD,
            "use the angle between the thumb and the hand's direction in degrees, e.g. spread = 45",
        ),
    ] {
        if !(v.is_finite() && (0.0..=hi).contains(&v)) {
            errs.push(Diagnostic::new("bad_value", path, format!("{v} is outside 0 to {hi}"), fix));
        }
    }
    let toward = DVec3::from_array(raw.toward.unwrap_or([0.0, -1.0, 0.0]));
    if !(toward.is_finite() && toward.length() > 1e-9) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{mp}.toward"),
            "toward must be a non-zero direction",
            "use the world direction the palm faces, e.g. toward = [0, -1, 0] for down",
        ));
    }
    if let Some(s) = sections.first()
        && !matches!(s.poly, Poly::Oval(n) if n >= MITTEN_MIN_SIDES && n % 2 == 0)
    {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.sections[0].poly"),
            format!(
                "a mitten flattens the end ring into a palm with a thumb on its side, so it needs an oval of at least {MITTEN_MIN_SIDES} corners, an even number, got `{}`",
                s.poly.name()
            ),
            "use oval_8, oval_10 or oval_12 sections",
        ));
    }
    if let Some(s) = sections.last()
        && s.t.is_finite()
        && s.t < 1.0 - 1e-9
    {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.sections[{}].t", sections.len() - 1),
            "a mitten starts at the end of the sweep, so its last section must be at t = 1",
            "end the sections at t = 1 with the wrist's half-width and half-thickness there",
        ));
    }
    End::Mitten(Mitten {
        length: raw.length,
        scale: raw.scale,
        palm: raw.palm,
        curl_deg: raw.curl,
        toward,
        thumb_length: raw.thumb.length,
        thumb_spread_deg: raw.thumb.spread,
        thumb_curl_deg: raw.thumb.curl,
        dense: false,
    })
}

/// Fewest corners the sweep ending in a hand may have.
pub const HAND_MIN_SIDES: usize = 6;

/// A hand's fields, and the sections it needs: an oval of at least
/// [`HAND_MIN_SIDES`] corners and a last section at t = 1 for the wrist.
fn check_hand(p: &str, raw: &RawHand, sections: &[Section], errs: &mut Vec<Diagnostic>) -> End {
    let hp = format!("{p}.hand");
    if !(raw.length.is_finite() && raw.length > 0.0) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{hp}.length"),
            format!("{} is not a positive length", raw.length),
            "use the length from the wrist joint to the tip of the longest finger in metres, e.g. length = 0.19",
        ));
    }
    if !raw.scale.iter().all(|v| v.is_finite() && *v > 0.0) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{hp}.scale"),
            format!("[{}, {}] is not two positive half-sizes", raw.scale[0], raw.scale[1]),
            "use the palm's half-width and half-thickness in metres, e.g. scale = [0.045, 0.015]",
        ));
    }
    if !(raw.palm.is_finite() && (MITTEN_PALM.0..=MITTEN_PALM.1).contains(&raw.palm)) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{hp}.palm"),
            format!("{} is outside {} to {}", raw.palm, MITTEN_PALM.0, MITTEN_PALM.1),
            "use the share of the length before the knuckles, e.g. palm = 0.5",
        ));
    }
    let count_ok = (2..=MAX_FINGERS as i64).contains(&raw.fingers);
    if !count_ok {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{hp}.fingers"),
            format!("{} is outside 2 to {MAX_FINGERS}", raw.fingers),
            "use the number of fingers besides the thumb, e.g. fingers = 4",
        ));
    }
    let fingers = raw.fingers.clamp(2, MAX_FINGERS as i64) as usize;
    let defaults = crate::hand::DEFAULT_LENGTHS[fingers - 2];
    let mut lengths = [1.0; MAX_FINGERS];
    match &raw.lengths {
        None => lengths[..fingers].copy_from_slice(defaults),
        Some(given) => {
            if count_ok && given.len() != fingers {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{hp}.lengths"),
                    format!("{} lengths for {fingers} fingers", given.len()),
                    format!("give one length per finger, from the thumb's side, e.g. lengths = {defaults:?}"),
                ));
            }
            for (k, &v) in given.iter().enumerate().take(fingers) {
                if !(v.is_finite() && v > 0.0 && v <= 1.0) {
                    errs.push(Diagnostic::new(
                        "bad_value",
                        format!("{hp}.lengths[{k}]"),
                        format!("{v} is outside 0 to 1"),
                        "give each finger's length against the longest finger, which is 1",
                    ));
                }
                lengths[k] = v;
            }
        }
    }
    let tp = format!("{hp}.thumb");
    if !(raw.thumb.length.is_finite() && raw.thumb.length > 0.0) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{tp}.length"),
            format!("{} is not a positive length", raw.thumb.length),
            "use the thumb's length in metres, e.g. length = 0.065",
        ));
    }
    for (path, v, hi, fix) in [
        (format!("{hp}.spread"), raw.spread, MAX_HAND_SPREAD, "use the angle between the first and last finger in degrees, e.g. spread = 12"),
        (format!("{hp}.curl"), raw.curl, MAX_HAND_CURL, "use how far each finger bends toward the palm over its three joints in degrees, e.g. curl = 30"),
        (format!("{tp}.curl"), raw.thumb.curl, MAX_MITTEN_CURL, "use how far the thumb bends toward the palm in degrees, e.g. curl = 20"),
        (
            format!("{tp}.spread"),
            raw.thumb.spread,
            MAX_THUMB_SPREAD,
            "use the angle between the thumb and the hand's direction in degrees, e.g. spread = 45",
        ),
    ] {
        if !(v.is_finite() && (0.0..=hi).contains(&v)) {
            errs.push(Diagnostic::new("bad_value", path, format!("{v} is outside 0 to {hi}"), fix));
        }
    }
    let toward = DVec3::from_array(raw.toward.unwrap_or([0.0, -1.0, 0.0]));
    if !(toward.is_finite() && toward.length() > 1e-9) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{hp}.toward"),
            "toward must be a non-zero direction",
            "use the world direction the palm faces, e.g. toward = [0, -1, 0] for down",
        ));
    }
    if let Some(s) = sections.first()
        && !matches!(s.poly, Poly::Oval(n) if n == 0 || n >= HAND_MIN_SIDES)
    {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.sections[0].poly"),
            format!(
                "a hand grows out of an oval wrist of at least {HAND_MIN_SIDES} corners, got `{}`",
                s.poly.name()
            ),
            "use \"oval\" sections, or oval_8 to oval_16",
        ));
    }
    if let Some(s) = sections.last()
        && s.t.is_finite()
        && s.t < 1.0 - 1e-9
    {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.sections[{}].t", sections.len() - 1),
            "a hand starts at the end of the sweep, so its last section must be at t = 1",
            "end the sections at t = 1 with the wrist's half-width and half-thickness there",
        ));
    }
    End::Hand(Hand {
        length: raw.length,
        scale: raw.scale,
        palm: raw.palm,
        fingers,
        lengths,
        spread_deg: raw.spread,
        curl_deg: raw.curl,
        toward,
        thumb_length: raw.thumb.length,
        thumb_spread_deg: raw.thumb.spread,
        thumb_curl_deg: raw.thumb.curl,
        dense: false,
        detail: small_detail(&hp, raw.detail, errs),
    })
}

/// A hand's or curve array's `detail`, checked; 1 when not given.
fn small_detail(p: &str, detail: Option<f64>, errs: &mut Vec<Diagnostic>) -> f64 {
    let d = detail.unwrap_or(1.0);
    if d.is_finite() && (SMALL_DETAIL.0..=SMALL_DETAIL.1).contains(&d) {
        return d;
    }
    errs.push(Diagnostic::new(
        "bad_value",
        format!("{p}.detail"),
        format!("{d} is outside {} to {}", SMALL_DETAIL.0, SMALL_DETAIL.1),
        "use how many times finer (above 1) or coarser (below 1) tool-0 builds it, e.g. detail = 0.7",
    ));
    1.0
}

/// A paw's fields, and the sections it needs: an oval of two corners per
/// digit and two more, and a last section at t = 1 for the knuckles.
fn check_paw(p: &str, raw: &RawPaw, sections: &[Section], errs: &mut Vec<Diagnostic>) -> End {
    let pp = format!("{p}.paw");
    let digits_ok = (2..=MAX_DIGITS as i64).contains(&raw.digits);
    if !digits_ok {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{pp}.digits"),
            format!("{} is outside 2 to {MAX_DIGITS}", raw.digits),
            "use the number of toes or fingers, e.g. digits = 4",
        ));
    }
    let digits = raw.digits.clamp(2, MAX_DIGITS as i64) as usize;
    let mut lengths = [0.0; MAX_DIGITS];
    match &raw.length {
        RawLengths::One(l) => lengths[..digits].fill(*l),
        RawLengths::Each(each) => {
            if each.len() != digits && digits_ok {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{pp}.length"),
                    format!("lists {} lengths for {digits} digits", each.len()),
                    format!("give one length for all digits, or {digits} lengths, one per digit"),
                ));
            }
            for (k, l) in each.iter().take(digits).enumerate() {
                lengths[k] = *l;
            }
        }
    }
    // Missing lengths are already reported as a count.
    let given = match &raw.length {
        RawLengths::One(_) => digits,
        RawLengths::Each(each) => each.len().min(digits),
    };
    if let Some(k) = lengths[..given].iter().position(|l| !(l.is_finite() && *l > 0.0)) {
        errs.push(Diagnostic::new(
            "bad_value",
            match raw.length {
                RawLengths::One(_) => format!("{pp}.length"),
                RawLengths::Each(_) => format!("{pp}.length[{k}]"),
            },
            format!("{} is not a positive length", lengths[k]),
            "use each digit's length in metres, e.g. length = 0.02",
        ));
    }
    for (field, v, hi, fix) in [
        ("spread", raw.spread, MAX_PAW_SPREAD, "use the angle between the first and last digit in degrees, e.g. spread = 60"),
        ("curl", raw.curl, MAX_PAW_CURL, "use how far each digit bends toward the sole in degrees, e.g. curl = 30"),
    ] {
        if !(v.is_finite() && (0.0..=hi).contains(&v)) {
            errs.push(Diagnostic::new("bad_value", format!("{pp}.{field}"), format!("{v} is outside 0 to {hi}"), fix));
        }
    }
    let toward = DVec3::from_array(raw.toward.unwrap_or([0.0, -1.0, 0.0]));
    if !(toward.is_finite() && toward.length() > 1e-9) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{pp}.toward"),
            "toward must be a non-zero direction",
            "use the world direction the sole faces, e.g. toward = [0, -1, 0] for a foot on the ground",
        ));
    }
    let want = Poly::Oval(2 * digits + 2);
    if digits_ok
        && let Some(s) = sections.first()
        && s.poly != want
    {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.sections[0].poly"),
            format!(
                "a paw of {digits} digits needs `{}` sections, two corners per digit and two more, got `{}`",
                want.name(),
                s.poly.name()
            ),
            format!(
                "use poly = \"{}\" in every section{}",
                want.name(),
                match s.poly {
                    Poly::Oval(n) if n >= 6 && n % 2 == 0 && (n - 2) / 2 <= MAX_DIGITS =>
                        format!(", or digits = {} for `{}`", (n - 2) / 2, s.poly.name()),
                    _ => String::new(),
                }
            ),
        ));
    }
    if let Some(s) = sections.last()
        && s.t.is_finite()
        && s.t < 1.0 - 1e-9
    {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.sections[{}].t", sections.len() - 1),
            "a paw's knuckles sit at the end of the sweep, so its last section must be at t = 1",
            "end the sections at t = 1 with the palm's half-width and half-thickness there",
        ));
    }
    End::Paw(Paw {
        digits,
        lengths,
        spread_deg: raw.spread,
        curl_deg: raw.curl,
        toward,
        round: raw.tip == RawTip::Round,
    })
}

/// A sheet's own fields. Its host is checked once every part is known; until
/// then `host` is `usize::MAX`. Returns the sheet, if its fields are sound,
/// and the joint a rigid sheet follows.
fn check_sheet_fields(
    p: &str,
    rp: &RawPart,
    bind: BindMode,
    joint_index: &HashMap<String, usize>,
    joint_ids: &[&str],
    errs: &mut Vec<Diagnostic>,
) -> (Option<Sheet>, Vec<usize>) {
    let mut ok = true;
    if !rp.sections.is_empty() {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.sections"),
            "a sheet takes rays, not sections",
            "remove sections and describe the sheet with rays",
        ));
        ok = false;
    }
    let angle = match &rp.attach {
        None => {
            errs.push(Diagnostic::new(
                "missing_field",
                format!("{p}.attach"),
                "a sheet must be attached to a sweep",
                "add attach = { part = \"body\", angle = 90 } (angle 0 is the character's left, 90 is up)",
            ));
            ok = false;
            0.0
        }
        Some(a) => {
            if !a.angle.is_finite() {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.attach.angle"),
                    "angle is not a finite number",
                    "use degrees round the host's spine: 0 is the character's left, 90 up, 180 right, 270 down",
                ));
                ok = false;
            }
            a.angle
        }
    };
    let thickness = match &rp.solidify {
        None => {
            errs.push(Diagnostic::new(
                "missing_field",
                format!("{p}.solidify"),
                "a sheet needs a thickness",
                "add solidify = { thickness = 0.003 } (metres)",
            ));
            ok = false;
            0.0
        }
        Some(s) => {
            if s.rim_crease.is_some() {
                errs.push(not_built(format!("{p}.solidify.rim_crease"), "`rim_crease`"));
            }
            if !(s.thickness.is_finite() && s.thickness > 0.0) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.solidify.thickness"),
                    format!("{} is not a positive thickness", s.thickness),
                    "use the sheet's full thickness in metres, e.g. 0.003",
                ));
                ok = false;
            }
            s.thickness
        }
    };
    if rp.rays.len() < 2 {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.rays"),
            format!("a sheet needs at least 2 rays, got {}", rp.rays.len()),
            "add rays in order across the sheet, e.g. { from = [0.3, 0.04], to = [0.35, 0.1] }",
        ));
        ok = false;
    }
    let mut rays = Vec::with_capacity(rp.rays.len());
    for (k, r) in rp.rays.iter().enumerate() {
        for (field, pt) in [("from", r.from), ("to", r.to)] {
            if !(pt.iter().all(|v| v.is_finite()) && (SHEET_T_RANGE.0..=SHEET_T_RANGE.1).contains(&pt[0])) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.rays[{k}].{field}"),
                    format!("[{}, {}] is not a usable point", pt[0], pt[1]),
                    format!(
                        "use [t, out]: t along the host's spine from {} to {} (0 at its first joint, 1 at its last), out in metres from the spine",
                        SHEET_T_RANGE.0, SHEET_T_RANGE.1
                    ),
                ));
                ok = false;
            }
        }
        rays.push([DVec2::from_array(r.from), DVec2::from_array(r.to)]);
    }

    let mut follows = Vec::new();
    match bind {
        BindMode::Segments | BindMode::Smooth | BindMode::Follow => {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.bind"),
                "a sheet is rigid or follows its host's chain",
                "use bind = \"rigid\" or \"chain\"",
            ));
            ok = false;
        }
        BindMode::Chain => {
            if !rp.joints.is_empty() {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.joints"),
                    "a chain-bound sheet follows its host's joints",
                    "remove joints, or use bind = \"rigid\" with the one joint the sheet follows",
                ));
                ok = false;
            }
        }
        BindMode::Rigid => {
            if rp.joints.len() != 1 {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.joints"),
                    format!("a rigid sheet follows exactly one joint, got {}", rp.joints.len()),
                    "list the joint it follows, e.g. joints = [\"fin_l\"]",
                ));
                ok = false;
            } else {
                match joint_index.get(rp.joints[0].as_str()) {
                    Some(&ji) if ji != 0 => follows.push(ji),
                    _ => {
                        errs.push(Diagnostic::new(
                            "unknown_ref",
                            format!("{p}.joints[0]"),
                            format!("no joint named `{}`", rp.joints[0]),
                            format!("use a declared joint: {}", list_ids(joint_ids.iter().copied())),
                        ));
                        ok = false;
                    }
                }
            }
        }
    }

    let sheet = ok.then_some(Sheet {
        host: usize::MAX,
        angle_deg: angle,
        rays,
        thickness,
    });
    (sheet, follows)
}

/// An offset shell's own fields. Its host is checked once every part is
/// known; until then `host` is `usize::MAX`. Returns the shell, if its
/// fields are sound, and the joint it follows.
fn check_shell_fields(
    p: &str,
    rp: &RawPart,
    bind: BindMode,
    joint_index: &HashMap<String, usize>,
    joint_ids: &[&str],
    errs: &mut Vec<Diagnostic>,
) -> (Option<Shell>, Vec<usize>) {
    let mut ok = true;
    for (field, present) in [
        ("sections", !rp.sections.is_empty()),
        ("path", !rp.path.is_empty()),
        ("corner_crease", rp.corner_crease != 0.0),
        ("attach", rp.attach.is_some()),
        ("rays", !rp.rays.is_empty()),
        ("join", rp.join.is_some()),
        ("end", rp.end.is_some()),
        ("claw", rp.claw.is_some()),
        ("paw", rp.paw.is_some()),
    ] {
        if present {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.{field}"),
                format!("an offset_shell does not take `{field}`"),
                format!("remove `{field}`; a shell's shape comes from region and solidify"),
            ));
            ok = false;
        }
    }
    let mut cover_offset = None;
    if let Some(c) = &rp.cover {
        if rp.region.is_some() {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.cover"),
                "a shell lies over one region or covers stretches of a joined surface, not both",
                "keep region for a plate over one sweep, or cover for clothes over a body and its limbs",
            ));
            ok = false;
        }
        if !(c.offset.is_finite() && c.offset >= 0.0) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.cover.offset"),
                format!("{} is not a gap of 0 or more", c.offset),
                "use the gap between the skin and the cover in metres, e.g. offset = 0.004",
            ));
            ok = false;
        }
        if c.over.is_empty() || c.over.len() > MAX_COVER {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.cover.over"),
                format!("{} stretches; a cover lists 1 to {MAX_COVER}", c.over.len()),
                "list what it covers, e.g. over = [{ part = \"body\", t = [0.1, 0.6] }, { part = \"arm_l\", t = [0.0, 0.4] }]",
            ));
            ok = false;
        }
        for (k, o) in c.over.iter().enumerate() {
            let [t0, t1] = o.t;
            if !(t0.is_finite() && t1.is_finite() && (0.0..1.0).contains(&t0) && t1 > t0 && t1 <= 1.0) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.cover.over[{k}].t"),
                    format!("[{t0}, {t1}] is not a span along `{}`", o.part),
                    "use [start, end] along the part's spine, 0 to 1 with start before end, e.g. t = [0.1, 0.6]",
                ));
                ok = false;
            }
            if let Some([a0, a1]) = o.angle
                && !(a0.is_finite() && a1.is_finite() && a1 > a0 && a1 - a0 < 360.0)
            {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.cover.over[{k}].angle"),
                    format!("[{a0}, {a1}] is not a span round `{}`", o.part),
                    "use [from, to] in degrees with from before to and less than 360 apart, or leave angle out to go all the way round",
                ));
                ok = false;
            }
        }
        if rp.mirror_x {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.mirror_x"),
                "a cover over a mirrored limb already covers its mirror image",
                "remove mirror_x",
            ));
            ok = false;
        }
        cover_offset = Some(c.offset);
    }
    let region = match &rp.region {
        None if cover_offset.is_some() => None,
        None => {
            errs.push(Diagnostic::new(
                "missing_field",
                format!("{p}.region"),
                "a shell must cover a region of a sweep",
                "add region = { part = \"body\", t = [0.5, 0.8], angle = [30, 150], offset = 0.01 }, or cover = { offset = 0.004, over = [...] } for clothes",
            ));
            ok = false;
            None
        }
        Some(r) => {
            let rp_ = format!("{p}.region");
            let [t0, t1] = r.t;
            if !(t0.is_finite() && t1.is_finite() && (0.0..1.0).contains(&t0) && t1 > t0 && t1 <= 1.0) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{rp_}.t"),
                    format!("[{t0}, {t1}] is not a span along the host"),
                    "use [start, end] along the host's spine, 0 to 1 with start before end, e.g. t = [0.5, 0.8]",
                ));
                ok = false;
            }
            let [a0, a1] = r.angle;
            if !(a0.is_finite() && a1.is_finite() && a1 > a0 && a1 - a0 < 360.0) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{rp_}.angle"),
                    format!("[{a0}, {a1}] is not a span round the host"),
                    "use [from, to] in degrees with from before to and less than 360 apart, e.g. angle = [30, 150]; to may pass 360, from may be negative",
                ));
                ok = false;
            }
            if !(r.offset.is_finite() && r.offset >= 0.0) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{rp_}.offset"),
                    format!("{} is not a gap of 0 or more", r.offset),
                    "use the gap between the host's surface and the shell in metres, e.g. offset = 0.01",
                ));
                ok = false;
            }
            Some(r)
        }
    };
    let (thickness, rim_crease) = match &rp.solidify {
        None => {
            errs.push(Diagnostic::new(
                "missing_field",
                format!("{p}.solidify"),
                "a shell needs a thickness",
                "add solidify = { thickness = 0.01, rim_crease = 2 } (metres; crease 0 to 4)",
            ));
            ok = false;
            (0.0, 0.0)
        }
        Some(s) => {
            if !(s.thickness.is_finite() && s.thickness > 0.0) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.solidify.thickness"),
                    format!("{} is not a positive thickness", s.thickness),
                    "use the shell's full thickness in metres, e.g. 0.01",
                ));
                ok = false;
            }
            let crease = s.rim_crease.unwrap_or(0.0);
            check_crease(format!("{p}.solidify.rim_crease"), crease, errs);
            (s.thickness, crease)
        }
    };
    let mut follows = Vec::new();
    if bind == BindMode::Follow {
        if !rp.joints.is_empty() {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.joints"),
                "a shell with bind = \"follow\" takes its bones from the skin under it",
                "remove joints, or use bind = \"rigid\" with the one joint the shell follows",
            ));
            ok = false;
        }
    } else if bind != BindMode::Rigid {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.bind"),
            "a shell is rigid on one joint, or follows the skin under it",
            "use bind = \"rigid\" with the joint it follows, or bind = \"follow\"",
        ));
        ok = false;
    } else if rp.joints.len() != 1 {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.joints"),
            format!("a rigid shell follows exactly one joint, got {}", rp.joints.len()),
            "list the joint it follows, e.g. joints = [\"chest\"]",
        ));
        ok = false;
    } else {
        match joint_index.get(rp.joints[0].as_str()) {
            Some(&ji) if ji != 0 => follows.push(ji),
            _ => {
                errs.push(Diagnostic::new(
                    "unknown_ref",
                    format!("{p}.joints[0]"),
                    format!("no joint named `{}`", rp.joints[0]),
                    format!("use a declared joint: {}", list_ids(joint_ids.iter().copied())),
                ));
                ok = false;
            }
        }
    }
    let shell = match (ok, region, cover_offset) {
        (true, Some(r), _) => Some(Shell {
            host: usize::MAX,
            t: r.t,
            angle_deg: r.angle,
            offset: r.offset,
            thickness,
            rim_crease,
            cover: [None; MAX_COVER],
        }),
        // Stretches are named here and resolved with the other parts.
        (true, None, Some(offset)) => Some(Shell {
            host: usize::MAX,
            t: [0.0, 1.0],
            angle_deg: [0.0, 360.0],
            offset,
            thickness,
            rim_crease,
            cover: [None; MAX_COVER],
        }),
        _ => None,
    };
    (shell, follows)
}

/// Most chunks in one curve_array.
pub const MAX_CHUNKS: i64 = 64;

/// The chunks of a `curve_array`: one sweep per chunk, rooted at even
/// steps along its curve on the host, each rigid on the array's one joint.
#[allow(clippy::too_many_arguments)]
fn lay_array(
    p: &str,
    rp: &RawPart,
    material: usize,
    parts: &[Part],
    part_ids: &HashMap<&str, usize>,
    joint_index: &HashMap<String, usize>,
    joint_ids: &[&str],
    errs: &mut Vec<Diagnostic>,
) -> Vec<Part> {
    let Some(a) = &rp.array else {
        errs.push(Diagnostic::new(
            "missing_field",
            format!("{p}.array"),
            "a curve_array needs an array: its host, curve and chunks",
            "add array = { part = \"body\", curve = [[0.98, 60], [0.98, 120]], count = 5, length = 0.1, width = 0.02, thickness = 0.006 }",
        ));
        return Vec::new();
    };
    let chunk_sides = crate::hair::sides(small_detail(&format!("{p}.array"), a.detail, errs));
    let start = errs.len();
    for (field, present) in [
        ("sections", !rp.sections.is_empty()),
        ("path", !rp.path.is_empty()),
        ("join", rp.join.is_some()),
        ("end", rp.end.is_some()),
        ("solidify", rp.solidify.is_some()),
        ("attach", rp.attach.is_some()),
    ] {
        if present {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.{field}"),
                format!("a curve_array does not take `{field}`"),
                format!("remove `{field}`; a curve_array's chunks come from array"),
            ));
        }
    }
    if rp.bind != Bind::Rigid || rp.joints.len() != 1 {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.joints"),
            "a curve_array's chunks are rigid on one joint",
            "use bind = \"rigid\" and joints = [\"head\"], the joint they move with",
        ));
    }
    let joint = rp.joints.first().and_then(|j| joint_index.get(j.as_str()).copied()).filter(|&j| j != 0);
    if rp.joints.len() == 1 && joint.is_none() {
        errs.push(Diagnostic::new(
            "unknown_ref",
            format!("{p}.joints[0]"),
            format!("no joint named `{}`", rp.joints[0]),
            format!("use a declared joint: {}", list_ids(joint_ids.iter().copied())),
        ));
    }
    let host = parts.iter().position(|q| q.id == a.part);
    match host {
        None if part_ids.contains_key(a.part.as_str()) => return Vec::new(),
        None => errs.push(Diagnostic::new(
            "unknown_ref",
            format!("{p}.array.part"),
            format!("no part named `{}`", a.part),
            "grow the chunks on a sweep, e.g. part = \"body\"",
        )),
        Some(h) if !parts[h].is_sweep() || !sound_sweep(&parts[h]) || !matches!(parts[h].sections[0].poly, Poly::Oval(_)) => {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.array.part"),
                format!("`{}` is not a sweep with oval sections; chunks grow on those", a.part),
                "grow the chunks on a sweep with oval sections",
            ))
        }
        Some(_) => {}
    }
    if !(1..=MAX_CHUNKS).contains(&a.count) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.array.count"),
            format!("{} is outside 1 to {MAX_CHUNKS}", a.count),
            "use how many chunks to lay along the curve, e.g. count = 6",
        ));
    }
    if a.curve.len() < 2 {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.array.curve"),
            format!("{} points; a curve needs at least 2", a.curve.len()),
            "list [t, angle] points on the host, e.g. curve = [[0.98, 60], [0.98, 120]]",
        ));
    }
    if let Some(h) = host {
        let s = &parts[h].sections;
        let (first, last) = (s[0].t, s[s.len() - 1].t);
        for (k, [t, angle]) in a.curve.iter().enumerate() {
            if !(t.is_finite() && angle.is_finite() && *t >= first && *t <= last) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.array.curve[{k}]"),
                    format!("[{t}, {angle}] is not on `{}`, whose sections run from t = {first} to {last}", a.part),
                    format!("use [t, angle] with t between {first} and {last} and angle in degrees round it"),
                ));
            }
        }
    }
    let positive = |what: &str, ends: [f64; 2], errs: &mut Vec<Diagnostic>| {
        if !ends.iter().all(|v| v.is_finite() && *v > 0.0) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.array.{what}"),
                format!("[{}, {}] is not a positive size", ends[0], ends[1]),
                format!("use the chunks' {what} in metres, one value or [first, last]"),
            ));
        }
    };
    positive("length", a.length.ends(), errs);
    positive("width", a.width.ends(), errs);
    positive("thickness", [a.thickness, a.thickness], errs);
    let lift = a.lift.unwrap_or(a.thickness);
    if !(lift.is_finite() && lift >= 0.0) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.array.lift"),
            format!("{lift} is not a gap of 0 or more"),
            "use the gap between the surface and the chunks in metres, e.g. lift = 0.004",
        ));
    }
    let swing = a.swing.map_or([0.0, 0.0], RawRamp::ends);
    if !swing.iter().all(|v| v.is_finite() && v.abs() <= 90.0) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.array.swing"),
            format!("[{}, {}] is outside -90 to 90 degrees", swing[0], swing[1]),
            "use how far each chunk turns round the host from straight down it, e.g. swing = [-20, 20]",
        ));
    }
    let (Some(h), Some(joint)) = (host, joint) else { return Vec::new() };
    if errs.len() > start {
        return Vec::new();
    }
    // Roots at even steps along the curve, by length on the surface.
    let host_part = &parts[h];
    let spine = Spine::new(&host_part.spine);
    let on = |[t, angle]: [f64; 2]| {
        let phi = crate::geometry::phi_of(host_part, &spine, t, angle);
        crate::geometry::surface_at(host_part, &spine, t, phi)
    };
    let fine: Vec<[f64; 2]> = a
        .curve
        .windows(2)
        .flat_map(|w| (0..16).map(move |k| {
            let u = k as f64 / 16.0;
            [w[0][0] + (w[1][0] - w[0][0]) * u, w[0][1] + (w[1][1] - w[0][1]) * u]
        }))
        .chain(std::iter::once(a.curve[a.curve.len() - 1]))
        .collect();
    let mut along = vec![0.0];
    for w in fine.windows(2) {
        along.push(along[along.len() - 1] + on(w[0]).distance(on(w[1])));
    }
    let total = along[along.len() - 1];
    let count = a.count as usize;
    let ramp = |e: [f64; 2], u: f64| e[0] + (e[1] - e[0]) * u;
    let (stem, side) = match rp.id.strip_suffix("_l").map(|s| (s, "_l")).or(rp.id.strip_suffix("_r").map(|s| (s, "_r"))) {
        Some((s, side)) if rp.mirror_x => (s.to_string(), side),
        _ => (rp.id.clone(), ""),
    };
    (0..count)
        .map(|k| {
            let u = if count == 1 { 0.5 } else { k as f64 / (count - 1) as f64 };
            let want = u * total;
            let j = along.partition_point(|&d| d < want).clamp(1, along.len() - 1);
            let f = if along[j] > along[j - 1] { (want - along[j - 1]) / (along[j] - along[j - 1]) } else { 0.0 };
            let root = [
                fine[j - 1][0] + (fine[j][0] - fine[j - 1][0]) * f,
                fine[j - 1][1] + (fine[j][1] - fine[j - 1][1]) * f,
            ];
            let chunk = crate::hair::Chunk {
                t: root[0],
                angle_deg: root[1],
                length: ramp(a.length.ends(), u),
                width: ramp(a.width.ends(), u),
                thickness: a.thickness,
                lift,
                swing_deg: ramp(swing, u),
            };
            let (spine_pts, across) = crate::hair::path(host_part, &chunk);
            Part {
                id: format!("{stem}_{}{side}", k + 1),
                joints: vec![joint],
                bones: vec![joint],
                spine: spine_pts,
                sections: crate::hair::sections(&chunk, chunk_sides),
                corner_crease: 0.0,
                sheet: None,
                shell: None,
                material,
                bind: BindMode::Rigid,
                mirror: rp.mirror_x,
                join: None,
                join_at: JoinAt::Side,
                end: End::Point,
                hand_bones: Vec::new(),
                auto: false,
                thin: None,
                rings: crate::hair::RINGS.to_vec(),
                across: Some(across),
                strap: None,
                cloth: None,
                plume: None,
                zones: Vec::new(),
            }
        })
        .collect()
}

/// A spring's settings, each within its range.
fn check_spring(p: &str, s: RawSpring, errs: &mut Vec<Diagnostic>) -> Option<Spring> {
    let mut fine = true;
    for (field, v, lo, hi) in [
        ("stiffness", s.stiffness, 0.0, MAX_SPRING_STIFFNESS),
        ("drag", s.drag, 0.0, 1.0),
        ("gravity", s.gravity, 0.0, 10.0),
    ] {
        if !(v.is_finite() && (lo..=hi).contains(&v)) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.{field}"),
                format!("{v} is outside {lo} to {hi}"),
                format!("use a {field} from {lo} to {hi}; leave it out for the default"),
            ));
            fine = false;
        }
    }
    fine.then_some(Spring {
        stiffness: s.stiffness,
        drag: s.drag,
        gravity: s.gravity,
    })
}

/// Fields a strap or a cloth does not take.
fn reject_fields(p: &str, rp: &RawPart, kind: &str, why: &str, errs: &mut Vec<Diagnostic>) {
    for (field, present) in [
        ("sections", !rp.sections.is_empty()),
        ("path", !rp.path.is_empty()),
        ("join", rp.join.is_some()),
        ("end", rp.end.is_some()),
        ("solidify", rp.solidify.is_some()),
        ("attach", rp.attach.is_some()),
        ("rays", !rp.rays.is_empty()),
        ("region", rp.region.is_some()),
        ("cover", rp.cover.is_some()),
    ] {
        if present {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.{field}"),
                format!("a {kind} does not take `{field}`"),
                format!("remove `{field}`; {why}"),
            ));
        }
    }
}

/// The sweep, with oval sections, that a strap or a cloth is laid on.
fn oval_sweep(p: &str, field: &str, id: &str, parts: &[Part], part_ids: &HashMap<&str, usize>, errs: &mut Vec<Diagnostic>) -> Option<usize> {
    match parts.iter().position(|q| q.id == id) {
        None if part_ids.contains_key(id) => None,
        None => {
            errs.push(Diagnostic::new(
                "unknown_ref",
                format!("{p}.{field}"),
                format!("no part named `{id}`"),
                "lay it on a sweep, e.g. part = \"body\"",
            ));
            None
        }
        Some(h) if !parts[h].is_sweep() || !sound_sweep(&parts[h]) || !matches!(parts[h].sections[0].poly, Poly::Oval(_)) => {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.{field}"),
                format!("`{id}` is not a sweep with oval sections"),
                "lay it on a sweep with oval sections",
            ));
            None
        }
        Some(h) => Some(h),
    }
}

/// `[t, angle]` points on `host`, each t within its sections.
fn points_on(p: &str, field: &str, points: &[[f64; 2]], host: &Part, errs: &mut Vec<Diagnostic>) -> bool {
    let s = &host.sections;
    let (first, last) = (s[0].t, s[s.len() - 1].t);
    let mut ok = true;
    for (k, [t, angle]) in points.iter().enumerate() {
        if !(t.is_finite() && angle.is_finite() && *t >= first && *t <= last) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.{field}[{k}]"),
                format!("[{t}, {angle}] is not on `{}`, whose sections run from t = {first} to {last}", host.id),
                format!("use [t, angle] with t between {first} and {last} and angle in degrees round it"),
            ));
            ok = false;
        }
    }
    ok
}

/// A strap: a band round the surface its sweep is joined into, along a
/// closed path of `[t, angle]` points.
fn lay_strap(p: &str, rp: &RawPart, material: usize, parts: &[Part], part_ids: &HashMap<&str, usize>, errs: &mut Vec<Diagnostic>) -> Option<Part> {
    let Some(s) = &rp.strap else {
        errs.push(Diagnostic::new(
            "missing_field",
            format!("{p}.strap"),
            "a wrap_strap needs a strap: the sweep it wraps, its path, width and thickness",
            "add strap = { part = \"body\", path = [[0.2, 0], [0.2, 120], [0.2, 240]], width = 0.04, thickness = 0.005 }",
        ));
        return None;
    };
    let start = errs.len();
    reject_fields(p, rp, "wrap_strap", "a strap's shape comes from strap", errs);
    if !rp.joints.is_empty() || rp.bind != Bind::Follow {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.bind"),
            "a strap moves with the skin under it",
            "use bind = \"follow\" and no joints",
        ));
    }
    let host = oval_sweep(p, "strap.part", &s.part, parts, part_ids, errs);
    if s.path.len() < 3 {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.strap.path"),
            format!("{} points; a strap's path needs at least 3 round the sweep", s.path.len()),
            "list [t, angle] points round the sweep, angles rising, e.g. path = [[0.2, 0], [0.2, 120], [0.2, 240]]",
        ));
    } else {
        let a: Vec<f64> = s.path.iter().map(|q| q[1]).collect();
        if a.windows(2).any(|w| w[1] <= w[0]) || a[a.len() - 1] >= a[0] + 360.0 {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.strap.path"),
                "its angles must rise, and stay within one turn of the first, so the band goes round once",
                "list the points in order round the sweep, adding 360 to angles past a full turn, e.g. [[0.2, 300], [0.2, 400]]",
            ));
        }
    }
    if let Some(h) = host {
        points_on(p, "strap.path", &s.path, &parts[h], errs);
    }
    for (field, v, min) in [("width", s.width, 1e-3), ("thickness", s.thickness, 1e-4)] {
        if !(v.is_finite() && v >= min) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.strap.{field}"),
                format!("{v} is not a {field} of at least {min} m"),
                format!("use the strap's {field} in metres"),
            ));
        }
    }
    if !(s.gap.is_finite() && s.gap >= 0.0) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.strap.gap"),
            format!("{} is not a gap of 0 or more", s.gap),
            "use the gap between the strap and what it lies on, in metres, e.g. gap = 0.001",
        ));
    }
    let h = host?;
    if errs.len() > start {
        return None;
    }
    let root = root_of(parts, h);
    Some(Part {
        id: rp.id.clone(),
        joints: parts[root].joints.clone(),
        bones: parts[root].bones.clone(),
        spine: Vec::new(),
        sections: Vec::new(),
        corner_crease: 0.0,
        sheet: None,
        shell: None,
        material,
        bind: BindMode::Follow,
        mirror: rp.mirror_x,
        join: None,
        join_at: JoinAt::Side,
        end: End::Cap,
        hand_bones: Vec::new(),
        auto: false,
        thin: None,
        rings: Vec::new(),
        across: None,
        strap: Some(Strap {
            host: root,
            part: h,
            path: s.path.clone(),
            width: s.width,
            thickness: s.thickness,
            gap: s.gap,
        }),
        cloth: None,
        plume: None,
        zones: Vec::new(),
    })
}

/// Steps along a cloth column while finding its path.
const CLOTH_STEPS: usize = 48;

/// A cloth: columns of spring joints hung from a line on a sweep, each
/// column falling straight down, fanning out by `flare`, and kept `lift`
/// clear of the sweep. Adds the joints `<id>_<column>_<row>`.
#[allow(clippy::too_many_arguments)]
fn lay_cloth(
    p: &str,
    rp: &RawPart,
    material: usize,
    parts: &[Part],
    part_ids: &HashMap<&str, usize>,
    joints: &mut Vec<Joint>,
    joint_index: &mut HashMap<String, usize>,
    mirror_of: &mut Vec<usize>,
    orphans: &mut Vec<bool>,
    springs: &mut Vec<Option<Spring>>,
    errs: &mut Vec<Diagnostic>,
) -> Option<Part> {
    let c = rp.cloth.as_ref()?;
    let start = errs.len();
    reject_fields(p, rp, "cloth", "a cloth's shape comes from cloth", errs);
    if rp.bind != Bind::Chain || rp.joints.len() != 1 {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.joints"),
            "a cloth hangs from one joint and bends along its bone grid",
            "use bind = \"chain\" and joints = [\"chest\"], the joint it hangs from",
        ));
    }
    if rp.mirror_x {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.mirror_x"),
            "a cloth is not mirrored",
            "remove mirror_x; hang one cloth across the middle, or two with their own ids",
        ));
    }
    let anchor = rp.joints.first().and_then(|j| joint_index.get(j.as_str()).copied()).filter(|&j| j != 0);
    if rp.joints.len() == 1 && anchor.is_none() {
        errs.push(Diagnostic::new(
            "unknown_ref",
            format!("{p}.joints[0]"),
            format!("no joint named `{}`", rp.joints[0]),
            "hang the cloth from a declared joint, such as the chest",
        ));
    }
    let host = oval_sweep(p, "cloth.part", &c.part, parts, part_ids, errs);
    if c.top.len() < 2 {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.cloth.top"),
            format!("{} points; the top edge needs at least 2", c.top.len()),
            "list [t, angle] points along the top edge, e.g. top = [[0.66, 200], [0.68, 270], [0.66, 340]]",
        ));
    }
    if let Some(h) = host {
        points_on(p, "cloth.top", &c.top, &parts[h], errs);
    }
    if !(2..=MAX_CLOTH_COLUMNS).contains(&c.columns) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.cloth.columns"),
            format!("{} is outside 2 to {MAX_CLOTH_COLUMNS}", c.columns),
            "use how many chains of bones run down the cloth, e.g. columns = 7",
        ));
    }
    if !(1..=MAX_CLOTH_ROWS).contains(&c.rows) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.cloth.rows"),
            format!("{} is outside 1 to {MAX_CLOTH_ROWS}", c.rows),
            "use how many bones each chain has, e.g. rows = 5",
        ));
    }
    for (field, v, min) in [("length", c.length, 0.01), ("thickness", c.thickness, 1e-4)] {
        if !(v.is_finite() && v >= min) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.cloth.{field}"),
                format!("{v} is not a {field} of at least {min} m"),
                format!("use the cloth's {field} in metres"),
            ));
        }
    }
    for (field, v, max) in [("lift", c.lift, 1.0), ("flare", c.flare, 2.0)] {
        if !(v.is_finite() && (0.0..=max).contains(&v)) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.cloth.{field}"),
                format!("{v} is outside 0 to {max}"),
                if field == "lift" {
                    "use the gap between the body and the cloth in metres, e.g. lift = 0.03".to_string()
                } else {
                    "use how far the bottom spreads past the top, as a share of the length, e.g. flare = 0.3".to_string()
                },
            ));
        }
    }
    let spring = c.spring.unwrap_or(RawSpring {
        stiffness: 0.6,
        drag: 0.3,
        gravity: 1.0,
    });
    let spring = check_spring(&format!("{p}.cloth.spring"), spring, errs);
    let (h, anchor, spring) = (host?, anchor?, spring?);
    if errs.len() > start {
        return None;
    }
    let host_part = &parts[h];
    let spine = Spine::new(&host_part.spine);
    let (first, last) = (host_part.sections[0].t, host_part.sections[host_part.sections.len() - 1].t);
    let on = |[t, angle]: [f64; 2]| {
        let phi = crate::geometry::phi_of(host_part, &spine, t, angle);
        (crate::hair::above(host_part, &spine, t, phi, c.lift), crate::geometry::surface_normal(host_part, &spine, t, phi))
    };
    // Column tops at even steps along the top edge.
    let fine: Vec<[f64; 2]> = c
        .top
        .windows(2)
        .flat_map(|w| (0..16).map(move |k| {
            let u = k as f64 / 16.0;
            [w[0][0] + (w[1][0] - w[0][0]) * u, w[0][1] + (w[1][1] - w[0][1]) * u]
        }))
        .chain(std::iter::once(c.top[c.top.len() - 1]))
        .collect();
    let mut along = vec![0.0];
    for w in fine.windows(2) {
        along.push(along[along.len() - 1] + on(w[0]).0.distance(on(w[1]).0));
    }
    let total = along[along.len() - 1];
    let columns = c.columns as usize;
    let rows = c.rows as usize;
    let tops: Vec<[f64; 2]> = (0..columns)
        .map(|k| {
            let want = total * k as f64 / (columns - 1) as f64;
            let j = along.partition_point(|&d| d < want).clamp(1, along.len() - 1);
            let f = if along[j] > along[j - 1] { (want - along[j - 1]) / (along[j] - along[j - 1]) } else { 0.0 };
            [fine[j - 1][0] + (fine[j][0] - fine[j - 1][0]) * f, fine[j - 1][1] + (fine[j][1] - fine[j - 1][1]) * f]
        })
        .collect();
    let first_top = on(tops[0]).0;
    let last_top = on(tops[columns - 1]).0;
    let across = DVec3::new(last_top.x - first_top.x, 0.0, last_top.z - first_top.z).normalize_or(DVec3::X);
    let step = c.length / CLOTH_STEPS as f64;
    let mut paths = Vec::with_capacity(columns);
    let mut outs = Vec::with_capacity(columns);
    for (k, &top) in tops.iter().enumerate() {
        let (mut q, out) = on(top);
        let fan = (k as f64 / (columns - 1) as f64 - 0.5) * 2.0 * c.flare;
        let mut pts = vec![q];
        for _ in 0..CLOTH_STEPS {
            let mut next = q + (DVec3::NEG_Y + across * fan) .normalize() * step;
            // Kept `lift` clear of the sweep it hangs on.
            let tq = spine.nearest(next).clamp(first, last);
            if tq > first + 1e-6 && tq < last - 1e-6 {
                let f = spine.frame(tq);
                let o = next - f.centre;
                let radial = o - f.tangent * o.dot(f.tangent);
                if radial.length() > 1e-9 {
                    let a = radial.dot(spine.direction(&f, 90.0)).atan2(radial.dot(spine.direction(&f, 0.0)));
                    let phi = crate::geometry::phi_of(host_part, &spine, tq, a.to_degrees());
                    let floor = crate::hair::above(host_part, &spine, tq, phi, c.lift) - f.centre;
                    let floor_r = floor - f.tangent * floor.dot(f.tangent);
                    if radial.length() < floor_r.length() {
                        next += radial.normalize() * (floor_r.length() - radial.length());
                    }
                }
            }
            // Each step keeps its length, so the cloth does not stretch.
            next = q + (next - q).normalize_or(DVec3::NEG_Y) * step;
            pts.push(next);
            q = next;
        }
        // The joints at even steps down the column.
        let path: Vec<DVec3> = (0..=rows).map(|r| pts[r * CLOTH_STEPS / rows]).collect();
        paths.push(path);
        outs.push(out);
    }
    // The joints: each column a chain under the anchor.
    let mut columns_j = Vec::with_capacity(columns);
    for (k, path) in paths.iter().enumerate() {
        let mut chain = Vec::with_capacity(rows + 1);
        let mut parent = anchor;
        for (r, &at) in path.iter().enumerate() {
            let id = format!("{}_{}_{}", rp.id, k + 1, r);
            if joint_index.contains_key(&id) {
                errs.push(Diagnostic::new(
                    "duplicate_id",
                    format!("{p}.id"),
                    format!("the cloth makes joint `{id}`, but that id is taken"),
                    format!("rename joint `{id}`, or this cloth"),
                ));
                return None;
            }
            let index = joints.len();
            joints.push(Joint {
                id: id.clone(),
                parent: Some(parent),
                local: at - joints[parent].world,
                world: at,
            });
            joint_index.insert(id, index);
            mirror_of.push(index);
            orphans.push(false);
            springs.push(Some(spring));
            chain.push(index);
            parent = index;
        }
        columns_j.push(chain);
    }
    let all: Vec<usize> = std::iter::once(anchor).chain(columns_j.iter().flatten().copied()).collect();
    Some(Part {
        id: rp.id.clone(),
        joints: all.clone(),
        bones: all,
        spine: Vec::new(),
        sections: Vec::new(),
        corner_crease: 0.0,
        sheet: None,
        shell: None,
        material,
        bind: BindMode::Chain,
        mirror: false,
        join: None,
        join_at: JoinAt::Side,
        end: End::Cap,
        hand_bones: Vec::new(),
        auto: false,
        thin: None,
        rings: Vec::new(),
        across: None,
        strap: None,
        cloth: Some(Cloth {
            marks: Vec::new(),
            anchor,
            columns: columns_j,
            paths,
            out: outs,
            thickness: c.thickness,
        }),
        plume: None,
        zones: Vec::new(),
    })
}

/// A wing: a chain of spring joints along each vein, from a little out
/// from its joint to each point of its outline, built as a cloth whose
/// columns fan out from the root. Mirrored, its joints are named like
/// `forewing_2_1_l`, so their mirrors swap the side.
#[allow(clippy::too_many_arguments)]
fn lay_wing(
    p: &str,
    rp: &RawPart,
    material: usize,
    joints: &mut Vec<Joint>,
    joint_index: &mut HashMap<String, usize>,
    mirror_of: &mut Vec<usize>,
    orphans: &mut Vec<bool>,
    springs: &mut Vec<Option<Spring>>,
    errs: &mut Vec<Diagnostic>,
) -> Option<Part> {
    let w = rp.wing.as_ref()?;
    let start = errs.len();
    reject_fields(p, rp, "wing", "a wing's shape comes from wing", errs);
    if rp.cloth.is_some() {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.cloth"),
            "a sheet is a cloth or a wing, not both",
            "remove cloth or wing",
        ));
    }
    if rp.bind != Bind::Chain || rp.joints.len() != 1 {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.joints"),
            "a wing hinges on one joint and bends along its veins",
            "use bind = \"chain\" and joints = [\"wing_l\"], the joint it hinges on",
        ));
    }
    let anchor = rp.joints.first().and_then(|j| joint_index.get(j.as_str()).copied()).filter(|&j| j != 0);
    if rp.joints.len() == 1 && anchor.is_none() {
        errs.push(Diagnostic::new(
            "unknown_ref",
            format!("{p}.joints[0]"),
            format!("no joint named `{}`", rp.joints[0]),
            "hinge the wing on a declared joint",
        ));
    }
    let base_id = if rp.mirror_x {
        match rp.id.strip_suffix("_l") {
            Some(b) => Some(b.to_string()),
            None => {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.id"),
                    format!("mirrored wing `{}` must end in _l", rp.id),
                    format!("rename it `{}_l`", rp.id),
                ));
                None
            }
        }
    } else {
        Some(rp.id.clone())
    };
    if let Some(a) = anchor
        && rp.mirror_x
        && mirror_of[a] == a
    {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.joints[0]"),
            format!("mirrored wing `{}` hinges on `{}`, which has no mirror", rp.id, joints[a].id),
            "hinge it on a joint with mirror_x = true",
        ));
    }
    let span = DVec3::from(w.span);
    let toward = DVec3::from(w.toward);
    let toward = toward - span.normalize_or_zero() * toward.dot(span.normalize_or_zero());
    if span.length() < 1e-9 || toward.length() < 1e-6 * DVec3::from(w.toward).length().max(1e-9) || !span.is_finite() || !toward.is_finite() {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.wing.toward"),
            "span and toward must be two different directions",
            "give span along the leading edge, e.g. span = [1, 0.5, -0.4], and toward the trailing edge, e.g. toward = [0, -1, 0]",
        ));
    }
    let (span, toward) = (span.normalize_or(DVec3::X), toward.normalize_or(DVec3::NEG_Y));
    let n = w.outline.len() as i64;
    if !(2..=MAX_CLOTH_COLUMNS).contains(&n) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.wing.outline"),
            format!("{n} points; a wing needs 2 to {MAX_CLOTH_COLUMNS}, one vein to each"),
            "list the far edge's points, leading edge first, e.g. outline = [[0.5, 0.0], [0.45, 0.25], [0.2, 0.35]]",
        ));
    }
    if !(1..=MAX_WING_ROWS).contains(&w.rows) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.wing.rows"),
            format!("{} is outside 1 to {MAX_WING_ROWS}", w.rows),
            "use how many bones run along each vein, e.g. rows = 2",
        ));
    }
    for (field, v, min) in [("thickness", w.thickness, 1e-4), ("base", w.base, 0.0)] {
        if !(v.is_finite() && v >= min) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.wing.{field}"),
                format!("{v} is not a {field} of at least {min} m"),
                format!("use the wing's {field} in metres"),
            ));
        }
    }
    if !(w.camber.is_finite() && w.camber.abs() <= 0.5) {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.wing.camber"),
            format!("{} is outside -0.5 to 0.5", w.camber),
            "use how far each vein bows, as a share of its length, e.g. camber = 0.05",
        ));
    }
    let mut last = f64::NEG_INFINITY;
    for (k, [u, v]) in w.outline.iter().enumerate() {
        let a = v.atan2(*u);
        let r = (u * u + v * v).sqrt();
        if !(u.is_finite() && v.is_finite()) || r <= w.base + 0.005 {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.wing.outline[{k}]"),
                format!("[{u}, {v}] is not past the wing's base ({} m from the root)", w.base),
                "put every outline point further from the root than base",
            ));
        } else if a <= last {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.wing.outline[{k}]"),
                format!("[{u}, {v}] does not turn on from the point before it, seen from the root"),
                "list the far edge in order from the leading edge round to the trailing edge, each point further round",
            ));
        }
        last = a;
    }
    let spring = w.spring.unwrap_or(RawSpring {
        stiffness: 1.5,
        drag: 0.35,
        gravity: 0.0,
    });
    let spring = check_spring(&format!("{p}.wing.spring"), spring, errs);
    let mut colour = |path: String, hex: &str| {
        let c = parse_hex(hex);
        if c.is_none() {
            errs.push(Diagnostic::new(
                "bad_value",
                path,
                format!("`{hex}` is not a colour"),
                "use \"#RRGGBB\", e.g. \"#3A2A1A\"",
            ));
        }
        c
    };
    let mut spots = Vec::new();
    for (k, sp) in w.spots.iter().enumerate() {
        let colors: Vec<Option<[u8; 3]>> = sp
            .colors
            .iter()
            .enumerate()
            .map(|(c, hex)| colour(format!("{p}.wing.spots[{k}].colors[{c}]"), hex))
            .collect();
        spots.push((sp.at, sp.radius, colors));
    }
    let stripes: Vec<(&RawStripe, Option<[u8; 3]>)> = w
        .stripes
        .iter()
        .enumerate()
        .map(|(k, st)| (st, colour(format!("{p}.wing.stripes[{k}].color"), &st.color)))
        .collect();
    for (k, (_, radius, colors)) in spots.iter().enumerate() {
        if !(radius.is_finite() && *radius > 0.0) || colors.is_empty() {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.wing.spots[{k}]"),
                "a spot needs a radius above 0 and at least one colour",
                "e.g. { at = [0.4, 0.15], radius = 0.06, colors = [\"#2A1A10\", \"#E8D2A0\"] }",
            ));
        }
    }
    for (k, (st, _)) in stripes.iter().enumerate() {
        let width = st.width;
        if !(width.is_finite() && width > 0.0) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.wing.stripes[{k}].width"),
                format!("{width} is not a width above 0"),
                "use the stripe's width in metres, e.g. width = 0.015",
            ));
        }
    }
    let (anchor, spring, base_id) = (anchor?, spring?, base_id?);
    if errs.len() > start {
        return None;
    }
    let root = joints[anchor].world;
    let out = span.cross(toward).normalize();
    let plane = |[u, v]: [f64; 2]| root + span * u + toward * v;
    let flip3 = |q: DVec3| DVec3::new(-q.x, q.y, q.z);
    let mut marks = Vec::new();
    for (at, radius, colors) in spots {
        marks.push(Mark {
            normal: out,
            shape: MarkShape::Spot {
                centre: plane(at),
                radius,
                colors: colors.into_iter().flatten().collect(),
            },
        });
    }
    for (st, color) in stripes {
        marks.push(Mark {
            normal: out,
            shape: MarkShape::Stripe {
                from: plane(st.from),
                to: plane(st.to),
                width: st.width,
                color: color.expect("checked above"),
            },
        });
    }
    if rp.mirror_x {
        let mirrored: Vec<Mark> = marks
            .iter()
            .map(|m| Mark {
                normal: flip3(m.normal),
                shape: match &m.shape {
                    MarkShape::Spot { centre, radius, colors } => MarkShape::Spot {
                        centre: flip3(*centre),
                        radius: *radius,
                        colors: colors.clone(),
                    },
                    MarkShape::Stripe { from, to, width, color } => MarkShape::Stripe {
                        from: flip3(*from),
                        to: flip3(*to),
                        width: *width,
                        color: *color,
                    },
                },
            })
            .collect();
        marks.extend(mirrored);
    }
    let rows = w.rows as usize;
    let paths: Vec<Vec<DVec3>> = w
        .outline
        .iter()
        .map(|&[u, v]| {
            let tip = root + span * u + toward * v;
            let dir = (tip - root).normalize();
            let from = root + dir * w.base;
            let len = from.distance(tip);
            (0..=rows)
                .map(|r| {
                    let f = r as f64 / rows as f64;
                    from.lerp(tip, f) + out * (4.0 * w.camber * len * f * (1.0 - f))
                })
                .collect()
        })
        .collect();
    let flip = |q: DVec3| DVec3::new(-q.x, q.y, q.z);
    let mut columns_j = Vec::with_capacity(paths.len());
    for (k, path) in paths.iter().enumerate() {
        let mut chain = Vec::with_capacity(rows + 1);
        let mut parent = anchor;
        for (r, &at) in path.iter().enumerate() {
            let id = |side: &str| format!("{base_id}_{}_{r}{side}", k + 1);
            let ids: Vec<String> = if rp.mirror_x { vec![id("_l"), id("_r")] } else { vec![id("")] };
            if let Some(taken) = ids.iter().find(|i| joint_index.contains_key(*i)) {
                errs.push(Diagnostic::new(
                    "duplicate_id",
                    format!("{p}.id"),
                    format!("the wing makes joint `{taken}`, but that id is taken"),
                    format!("rename joint `{taken}`, or this wing"),
                ));
                return None;
            }
            let index = joints.len();
            joints.push(Joint {
                id: ids[0].clone(),
                parent: Some(parent),
                local: at - joints[parent].world,
                world: at,
            });
            joint_index.insert(ids[0].clone(), index);
            mirror_of.push(index);
            orphans.push(false);
            springs.push(Some(spring));
            if rp.mirror_x {
                let mp = mirror_of[parent];
                let m = joints.len();
                joints.push(Joint {
                    id: ids[1].clone(),
                    parent: Some(mp),
                    local: flip(at) - joints[mp].world,
                    world: flip(at),
                });
                joint_index.insert(ids[1].clone(), m);
                mirror_of.push(m);
                mirror_of[index] = m;
                mirror_of[m] = index;
                orphans.push(false);
                springs.push(Some(spring));
            }
            chain.push(index);
            parent = index;
        }
        columns_j.push(chain);
    }
    let all: Vec<usize> = std::iter::once(anchor).chain(columns_j.iter().flatten().copied()).collect();
    Some(Part {
        id: rp.id.clone(),
        joints: all.clone(),
        bones: all,
        spine: Vec::new(),
        sections: Vec::new(),
        corner_crease: 0.0,
        sheet: None,
        shell: None,
        material,
        bind: BindMode::Chain,
        mirror: rp.mirror_x,
        join: None,
        join_at: JoinAt::Side,
        end: End::Cap,
        hand_bones: Vec::new(),
        auto: false,
        thin: None,
        rings: Vec::new(),
        across: None,
        strap: None,
        cloth: Some(Cloth {
            marks,
            anchor,
            columns: columns_j,
            out: vec![out; paths.len()],
            paths,
            thickness: w.thickness,
        }),
        plume: None,
        zones: Vec::new(),
    })
}

/// The part a joined sweep is built into: itself, or the host its join
/// chain ends at.
pub fn root_of(parts: &[Part], mut part: usize) -> usize {
    while let Some(h) = parts[part].join {
        part = h;
    }
    part
}

/// A cover's stretches: each a sweep with oval sections, all joined into
/// one surface, each span within the sweep's sections.
fn check_cover(
    p: &str,
    c: &RawCover,
    parts: &[Part],
    part_ids: &HashMap<&str, usize>,
    sweep_ids: &[String],
    errs: &mut Vec<Diagnostic>,
) -> Option<[Option<Cover>; MAX_COVER]> {
    let mut out = [None; MAX_COVER];
    let mut ok = true;
    let mut root: Option<(usize, &str)> = None;
    for (k, o) in c.over.iter().enumerate().take(MAX_COVER) {
        let path = format!("{p}.cover.over[{k}].part");
        let fix = || format!("cover a sweep: {}", list_ids(sweep_ids.iter().map(String::as_str)));
        // `arm_r` names the mirror image of a mirrored `arm_l`.
        let right = o.part.strip_suffix("_r").map(|stem| format!("{stem}_l")).filter(|l| parts.iter().any(|q| q.id == *l && q.mirror));
        let name = right.as_deref().unwrap_or(o.part.as_str());
        let Some(h) = parts.iter().position(|q| q.id == name) else {
            if !part_ids.contains_key(o.part.as_str()) {
                errs.push(Diagnostic::new("unknown_ref", path, format!("no part named `{}`", o.part), fix()));
            }
            ok = false;
            continue;
        };
        if !parts[h].is_sweep() || !sound_sweep(&parts[h]) || !matches!(parts[h].sections[0].poly, Poly::Oval(_)) {
            errs.push(Diagnostic::new(
                "bad_value",
                path,
                format!("`{}` is not a sweep with oval sections; covers lie over those", o.part),
                fix(),
            ));
            ok = false;
            continue;
        }
        let r = root_of(parts, h);
        match root {
            None => root = Some((r, o.part.as_str())),
            Some((r0, first)) if r0 != r => {
                errs.push(Diagnostic::new(
                    "bad_value",
                    path,
                    format!("`{}` is not joined into the same surface as `{first}`", o.part),
                    format!("cover only parts joined into `{}`, or make a second cover", parts[r0].id),
                ));
                ok = false;
                continue;
            }
            _ => {}
        }
        let s = &parts[h].sections;
        let (first, last) = (s[0].t, s[s.len() - 1].t);
        if o.t[0] < first - 1e-9 || o.t[1] > last + 1e-9 {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.cover.over[{k}].t"),
                format!("[{}, {}] runs past `{}`'s sections, which run from t = {first} to {last}", o.t[0], o.t[1], o.part),
                format!("keep t within [{first}, {last}]"),
            ));
            ok = false;
            continue;
        }
        let only = match (right.is_some(), o.mirror) {
            (true, Some(true)) => {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.cover.over[{k}].mirror"),
                    format!("`{}` is one side; it has no mirror image to cover", o.part),
                    format!("remove mirror, or name `{name}` to cover both sides"),
                ));
                ok = false;
                continue;
            }
            (true, _) => Some(-1.0),
            (false, Some(false)) if !parts[h].mirror => {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.cover.over[{k}].mirror"),
                    format!("`{}` has no mirror image to leave out", o.part),
                    "remove mirror = false, or cover a mirrored limb such as `arm_l`",
                ));
                ok = false;
                continue;
            }
            (false, Some(false)) => Some(1.0),
            (false, _) => None,
        };
        out[k] = Some(Cover {
            part: h,
            t: o.t,
            angle: o.angle,
            only,
        });
    }
    ok.then_some(out)
}

/// Shortest ray, and smallest gap between neighbouring ray starts, in metres.
const MIN_RAY_M: f64 = 1e-3;

/// A sheet against its host: rays that do not cross or fold, every ray
/// rooted inside the host, and a thickness its rays can hold.
fn check_sheet_shape(p: &str, sheet: &Sheet, host: &Part) -> Vec<Diagnostic> {
    let mut errs = Vec::new();
    let total = Spine::new(&host.spine).total();
    // Ray ends in metres: along the spine, and out from it.
    let rays: Vec<[DVec2; 2]> = sheet
        .rays
        .iter()
        .map(|r| r.map(|q| DVec2::new(q.x * total, q.y)))
        .collect();

    let mut shortest = f64::INFINITY;
    for (k, r) in rays.iter().enumerate() {
        let len = r[0].distance(r[1]);
        shortest = shortest.min(len);
        if len < MIN_RAY_M {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.rays[{k}]"),
                format!("ray {k} is {len:.4} m long"),
                "move its `to` point at least 1 mm from its `from` point",
            ));
        }
    }

    // Neighbouring rays must bound a convex quad, every quad turning the
    // same way, so the sheet between them neither folds nor overlaps.
    let mut turn: Option<f64> = None;
    for k in 0..rays.len().saturating_sub(1) {
        let q = [rays[k][0], rays[k][1], rays[k + 1][1], rays[k + 1][0]];
        if q[0].distance(q[3]) < MIN_RAY_M {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.rays[{}].from", k + 1),
                format!("rays {k} and {} start at the same point", k + 1),
                "spread their `from` points at least 1 mm apart",
            ));
            continue;
        }
        let corners: Vec<f64> = (0..4)
            .map(|c| (q[(c + 1) % 4] - q[c]).perp_dot(q[(c + 2) % 4] - q[(c + 1) % 4]))
            .collect();
        let sign = corners[0].signum();
        let convex = corners.iter().all(|c| c.abs() > 1e-12 && c.signum() == sign);
        if !convex || turn.is_some_and(|t| t != sign) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.rays[{}]", k + 1),
                format!("rays {k} and {} cross, or the sheet between them folds over", k + 1),
                "list rays in order across the sheet, each pair spreading apart without crossing",
            ));
        } else {
            turn = Some(sign);
        }
    }

    // Every ray starts inside the host, so the sheet is rooted in it.
    let first_t = host.sections[0].t;
    let last_t = host.sections[host.sections.len() - 1].t;
    // Cage-to-surface shrink of the host's ring, with a little margin. An
    // oval_<n> ring's surface passes (2 + cos(2 pi / n)) / 3 of the way out
    // at its corners; a rect ring's smooth surface stays outside 11/12 of
    // the ellipse inside the rectangle.
    let shrink = match host.sections[0].poly {
        Poly::Oval(n) => (2.0 + (std::f64::consts::TAU / n as f64).cos()) / 3.0,
        Poly::Rect => 11.0 / 12.0,
    } * 0.97;
    let theta = sheet.angle_deg.to_radians();
    for (k, r) in sheet.rays.iter().enumerate() {
        let (t, out) = (r[0].x, r[0].y);
        if t < first_t || t > last_t {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.rays[{k}].from"),
                format!("t = {t} is past the end of `{}`, so ray {k} starts outside it", host.id),
                format!("start rays at t from {first_t} to {last_t}, inside `{}`", host.id),
            ));
            continue;
        }
        let [a, b] = crate::geometry::scale_at(host, t);
        let surface = shrink / ((theta.cos() / a).powi(2) + (theta.sin() / b).powi(2)).sqrt();
        if out.abs() >= surface {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.rays[{k}].from"),
                format!(
                    "[{t}, {out}] starts outside `{}`, whose surface is about {surface:.3} m from the spine there, so the sheet would float",
                    host.id
                ),
                format!("use an out value below {:.3} at t = {t}, so the sheet is rooted inside `{}`", 0.9 * surface, host.id),
            ));
        }
    }

    if sheet.thickness * 2.0 > shortest {
        errs.push(Diagnostic::new(
            "bad_value",
            format!("{p}.solidify.thickness"),
            format!("{} m is more than half the shortest ray ({shortest:.3} m)", sheet.thickness),
            "use a thinner sheet or longer rays",
        ));
    }
    errs
}

fn validate(raw: RawCharacter, coarsen: f64) -> Result<(Character, Vec<Diagnostic>), Vec<Diagnostic>> {
    let mut errs: Vec<Diagnostic> = Vec::new();
    let mut warnings: Vec<Diagnostic> = Vec::new();

    let (palette, clamp, shading) = check_palette(raw.palette.as_ref(), &mut errs);
    let textures = raw.textures.as_ref().and_then(|t| {
        let mut fine = true;
        if !TEXTURE_SIZES.contains(&t.size) {
            errs.push(Diagnostic::new(
                "bad_value",
                "textures.size",
                format!("{} is not a texture size tool-0 bakes", t.size),
                format!("use one of: {}", TEXTURE_SIZES.map(|s| s.to_string()).join(", ")),
            ));
            fine = false;
        }
        if !(t.normal.is_finite() && (0.0..=4.0).contains(&t.normal)) {
            errs.push(Diagnostic::new(
                "bad_value",
                "textures.normal",
                format!("{} is outside 0 to 4", t.normal),
                "use how deep the surface detail is, 1 as each detail is made, 0 for flat",
            ));
            fine = false;
        }
        fine.then_some(Textures { size: t.size, normal: t.normal })
    });
    if raw.autopods.is_some() {
        errs.push(not_built("autopods".to_string(), "`autopods`"));
    }

    // meta
    let meta = &raw.meta;
    if meta.name.trim().is_empty() || meta.name.len() > 64 {
        errs.push(Diagnostic::new(
            "bad_value",
            "meta.name",
            "name must be 1 to 64 characters",
            "set a short name, e.g. name = \"slime_blob\"",
        ));
    }
    if !(meta.target_height_m.is_finite() && meta.target_height_m > 0.0) {
        errs.push(Diagnostic::new(
            "bad_value",
            "meta.target_height_m",
            format!("{} is not a positive height", meta.target_height_m),
            "use the character's height in metres, e.g. 0.6",
        ));
    }
    let tri_budget = meta.tri_budget.unwrap_or(MAX_TRI_BUDGET);
    let lods = meta.lods.unwrap_or(1);
    if !(1..=MAX_LODS).contains(&lods) {
        errs.push(Diagnostic::new(
            "bad_value",
            "meta.lods",
            format!("{lods} is outside 1 to {MAX_LODS}"),
            format!("use how many detail levels to export, the full mesh included, from 1 to {MAX_LODS}"),
        ));
    }
    if tri_budget == 0 {
        errs.push(Diagnostic::new(
            "bad_value",
            "meta.tri_budget",
            "triangle budget is 0",
            "use the most triangles allowed, e.g. 5000, or leave it out for the cap",
        ));
    } else if tri_budget > MAX_TRI_BUDGET {
        errs.push(Diagnostic::new(
            "bad_value",
            "meta.tri_budget",
            format!("{tri_budget} is over the cap of {MAX_TRI_BUDGET} triangles"),
            format!("use at most {MAX_TRI_BUDGET}, or leave it out for the cap"),
        ));
    }
    // A file whose parts let tool-0 choose their corners is smoothed once;
    // one that gives them all keeps the old default of 2.
    let any_auto = raw.parts.iter().any(|rp| rp.sections.iter().any(|s| s.poly == AUTO_POLY));
    let subdivisions = meta.subdivisions.unwrap_or(if any_auto { 1 } else { 2 });
    if !(1..=MAX_SUBDIVISIONS).contains(&subdivisions) {
        errs.push(Diagnostic::new(
            "bad_value",
            "meta.subdivisions",
            format!("{subdivisions} is outside 1 to {MAX_SUBDIVISIONS}"),
            format!("use a value from 1 to {MAX_SUBDIVISIONS}; each step gives 4 times the triangles"),
        ));
    }
    let height = if meta.target_height_m.is_finite() && meta.target_height_m > 0.0 { meta.target_height_m } else { 1.0 };
    let density = Density {
        tolerance: SURFACE_TOLERANCE * height * coarsen,
        level: subdivisions.clamp(1, MAX_SUBDIVISIONS),
    };

    // skeleton
    let mut joints = vec![Joint {
        id: ROOT_ID.to_string(),
        parent: None,
        local: DVec3::ZERO,
        world: DVec3::ZERO,
    }];
    let mut joint_index: HashMap<String, usize> = HashMap::new();
    joint_index.insert(ROOT_ID.to_string(), 0);
    // Joints whose parent is already reported as wrong; later checks skip
    // them so one mistake is not reported several times.
    let mut orphans: Vec<bool> = vec![false];
    // Per joint: whether it is in a mirrored subtree, and its mirror image.
    let mut mirrored: Vec<bool> = vec![false];
    let mut mirror_of: Vec<usize> = vec![0];
    // Joints made by mirroring: id -> the id of the joint they mirror.
    let mut made_by_mirror: HashMap<String, String> = HashMap::new();
    let declared: Vec<&str> = raw.skeleton.joints.iter().map(|j| j.id.as_str()).collect();
    // Per joint: its own spring settings and its index in the file.
    let mut declared_springs: Vec<Option<(Spring, usize)>> = vec![None];
    // (index in the file, joint, twist bones, whether it is a mirror copy)
    let mut twist_wanted: Vec<(usize, usize, i64, bool)> = Vec::new();

    if raw.skeleton.joints.is_empty() {
        errs.push(Diagnostic::new(
            "missing_field",
            "skeleton.joints",
            "the skeleton has no joints",
            "add [[skeleton.joints]] entries with id, parent and pos",
        ));
    }

    for (i, j) in raw.skeleton.joints.iter().enumerate() {
        let p = format!("skeleton.joints[{i}]");
        let mut ok = true;
        if j.id == ROOT_ID {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.id"),
                "`root` is reserved for the implicit joint at the origin",
                "pick another id and set parent = \"root\" to hang it from the origin",
            ));
            ok = false;
        } else if !valid_id(&j.id) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.id"),
                format!("`{}` is not a valid id", j.id),
                ID_RULE,
            ));
            ok = false;
        } else if let Some(src) = made_by_mirror.get(&j.id) {
            errs.push(Diagnostic::new(
                "duplicate_id",
                format!("{p}.id"),
                format!("joint `{}` is already made by mirroring `{src}`", j.id),
                format!("remove this joint; mirror_x on `{src}` makes it"),
            ));
            ok = false;
        } else if joint_index.contains_key(j.id.as_str()) {
            errs.push(Diagnostic::new(
                "duplicate_id",
                format!("{p}.id"),
                format!("joint id `{}` is used more than once", j.id),
                "give every joint its own id",
            ));
            ok = false;
        }

        let parent = match joint_index.get(j.parent.as_str()) {
            Some(_) if made_by_mirror.contains_key(&j.parent) => {
                let src = &made_by_mirror[&j.parent];
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.parent"),
                    format!("`{}` is made by mirroring `{src}`, so it cannot be given children", j.parent),
                    format!("set parent = \"{src}\"; children of a mirrored joint are mirrored with it"),
                ));
                None
            }
            Some(&pi) => Some(pi),
            None => {
                if declared.contains(&j.parent.as_str()) && j.parent != j.id {
                    errs.push(Diagnostic::new(
                        "unknown_ref",
                        format!("{p}.parent"),
                        format!("parent `{}` is declared after this joint", j.parent),
                        format!("move joint `{}` below joint `{}` in the file", j.id, j.parent),
                    ));
                } else {
                    errs.push(Diagnostic::new(
                        "unknown_ref",
                        format!("{p}.parent"),
                        format!("no joint named `{}`", j.parent),
                        format!(
                            "use \"root\" or an earlier joint: {}",
                            list_ids(declared[..i].iter().copied())
                        ),
                    ));
                }
                None
            }
        };

        if !j.pos.iter().all(|v| v.is_finite()) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.pos"),
                "position has a value that is not a finite number",
                "use three numbers in metres, e.g. [0.0, 0.3, 0.0]",
            ));
        }
        if j.role != Role::Chain {
            errs.push(Diagnostic::new(
                "not_supported",
                format!("{p}.role"),
                format!("role `{}` is not built yet", j.role.name()),
                "use role = \"chain\"",
            ));
        }
        let twist = j.twist.filter(|n| {
            let fine = (1..=MAX_TWIST).contains(n);
            if !fine {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.twist"),
                    format!("twist is the number of twist bones, from 1 to {MAX_TWIST}; got {n}"),
                    "use twist = 1 or 2 on a limb's joint, such as an elbow",
                ));
            }
            fine
        });
        let spring = j.spring.and_then(|s| check_spring(&format!("{p}.spring"), s, &mut errs));

        if ok {
            let local = DVec3::from_array(j.pos);
            let world = parent.map_or(local, |pi| joints[pi].world + local);
            let index = joints.len();
            let orphan = parent.is_none() || parent.is_some_and(|pi| orphans[pi]);
            let inherited = parent.is_some_and(|pi| mirrored[pi]);
            let mirror = j.mirror_x || inherited;
            joint_index.insert(j.id.clone(), index);
            orphans.push(orphan);
            mirrored.push(mirror);
            mirror_of.push(index);
            declared_springs.push(spring.map(|s| (s, i)));
            if let Some(n) = twist {
                twist_wanted.push((i, index, n, false));
            }
            joints.push(Joint {
                id: j.id.clone(),
                parent: Some(parent.unwrap_or(0)),
                local,
                world,
            });

            if mirror && !orphan {
                let why = if j.mirror_x {
                    "has mirror_x".to_string()
                } else {
                    format!("is mirrored with its parent `{}`", j.parent)
                };
                match mirror_side(&j.id) {
                    None => errs.push(Diagnostic::new(
                        "bad_value",
                        format!("{p}.id"),
                        format!("`{}` {why}, but its id does not end in `_l` or `_r`", j.id),
                        format!("rename it `{}_l` (left, +X) so its mirror is `{}_r`", j.id, j.id),
                    )),
                    Some((side, copy_id)) => {
                        let x = world.x;
                        let on_side = if side == Side::Left { x > SIDE_EPS } else { x < -SIDE_EPS };
                        if !on_side {
                            let (want, sign) = if side == Side::Left { ("_l", "x > 0") } else { ("_r", "x < 0") };
                            errs.push(Diagnostic::new(
                                "bad_value",
                                format!("{p}.pos"),
                                if x.abs() <= SIDE_EPS {
                                    format!("`{}` {why} but sits on the centre line (x = 0), so its mirror would land on it", j.id)
                                } else {
                                    format!("`{}` ends in `{want}` but sits at x = {x:.3}; the character's left is +X", j.id)
                                },
                                format!("put `{want}` joints at {sign} in world space, or rename the joint"),
                            ));
                        } else if joint_index.contains_key(&copy_id) {
                            errs.push(Diagnostic::new(
                                "duplicate_id",
                                format!("{p}.id"),
                                format!("mirroring `{}` makes `{copy_id}`, which is already declared", j.id),
                                format!("remove joint `{copy_id}`; mirroring makes it"),
                            ));
                        } else {
                            // The copy hangs from the parent's mirror (the parent
                            // itself when it is on the centre line).
                            let parent_copy = parent.map_or(0, |pi| mirror_of[pi]);
                            let copy_world = DVec3::new(-world.x, world.y, world.z);
                            let copy = joints.len();
                            joint_index.insert(copy_id.clone(), copy);
                            made_by_mirror.insert(copy_id.clone(), j.id.clone());
                            orphans.push(false);
                            mirrored.push(true);
                            mirror_of.push(index);
                            mirror_of[index] = copy;
                            declared_springs.push(spring.map(|s| (s, i)));
                            if let Some(n) = twist {
                                twist_wanted.push((i, copy, n, true));
                            }
                            joints.push(Joint {
                                id: copy_id,
                                parent: Some(parent_copy),
                                local: copy_world - joints[parent_copy].world,
                                world: copy_world,
                            });
                        }
                    }
                }
            }
        }
    }
    let (twists, mut springs) = add_twists_and_springs(
        &mut joints,
        &mut mirror_of,
        &mut orphans,
        &joint_index,
        &declared_springs,
        &twist_wanted,
        &mut errs,
    );
    let helpers = check_helpers(&raw.skeleton.joints, &joints, &joint_index, &mirror_of, &mut errs);

    // materials
    let material_names: Vec<&str> = raw.materials.keys().map(String::as_str).collect();
    let mut materials = Vec::new();
    for (name, m) in &raw.materials {
        let p = format!("materials.{name}");
        if !valid_id(name) {
            errs.push(Diagnostic::new(
                "bad_value",
                p.clone(),
                format!("`{name}` is not a valid material name"),
                ID_RULE,
            ));
        }
        let base = parse_hex(&m.base).or_else(|| palette.iter().find(|(n, _)| *n == m.base).map(|(_, c)| *c));
        if base.is_none() {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.base"),
                format!("`{}` is not a colour or a palette colour", m.base),
                if palette.is_empty() {
                    "use \"#RRGGBB\", e.g. base = \"#6FA36B\"".to_string()
                } else {
                    format!("use \"#RRGGBB\" or one of the palette's: {}", list_ids(palette.iter().map(|(n, _)| *n)))
                },
            ));
        }
        // The palette's brightness clamp holds every base colour.
        let base = base.map(|c| clamp_value(c, clamp));
        for (field, v) in [("roughness", m.roughness), ("metallic", m.metallic)] {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.{field}"),
                    format!("{v} is outside 0 to 1"),
                    format!("use a value from 0 to 1 for {field}"),
                ));
            }
        }
        let pattern = m.pattern.as_ref().map(|pat| {
            let pp = format!("{p}.pattern");
            let color = parse_hex(&pat.color);
            if color.is_none() {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{pp}.color"),
                    format!("`{}` is not a colour", pat.color),
                    "use \"#RRGGBB\", e.g. color = \"#D9B44A\"",
                ));
            }
            if !(1..=MAX_BANDS).contains(&pat.count) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{pp}.count"),
                    format!("{} is outside 1 to {MAX_BANDS}", pat.count),
                    "use the number of bands along the whole part, e.g. count = 12",
                ));
            }
            if !(pat.width.is_finite() && pat.width > 0.0 && pat.width < 1.0) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{pp}.width"),
                    format!("{} is not between 0 and 1", pat.width),
                    "use the fraction of each repeat covered by a band, e.g. width = 0.3",
                ));
            }
            match pat.kind {
                PatternKind::Bands => Pattern::Bands {
                    color_srgb: color.unwrap_or([0, 0, 0]),
                    count: pat.count,
                    width: pat.width,
                },
            }
        });
        let detail = m.detail.as_ref().and_then(|d| {
            let found = Detail::parse(d);
            if found.is_none() {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.detail"),
                    format!("`{d}` is not a detail tool-0 bakes"),
                    format!("use one of: {}", Detail::NAMES.join(", ")),
                ));
            }
            found
        });
        if !(m.wear.is_finite() && (0.0..=1.0).contains(&m.wear)) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.wear"),
                format!("{} is outside 0 to 1", m.wear),
                "use how bright its edges are worn, from 0 to 1, e.g. wear = 0.5",
            ));
        }
        let emissive = m.emissive.as_ref().and_then(|e| {
            let c = parse_hex(e);
            if c.is_none() {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.emissive"),
                    format!("`{e}` is not a colour"),
                    "use \"#RRGGBB\", the colour it glows, e.g. emissive = \"#40C8FF\"",
                ));
            }
            c
        });
        let baked = raw.textures.is_some();
        for (field, present) in [("detail", m.detail.is_some()), ("wear", m.wear != 0.0), ("emissive", m.emissive.is_some())] {
            if present && !baked {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.{field}"),
                    format!("`{field}` is baked into textures, and the file has no [textures]"),
                    format!("add [textures] with size = 2048, or remove `{field}`"),
                ));
            }
        }
        if baked && m.pattern.is_some() {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.pattern"),
                "a pattern bakes its own colour texture, and does not mix with [textures]",
                "remove the pattern, or [textures]",
            ));
        }
        materials.push(Material {
            name: name.clone(),
            base_srgb: base.unwrap_or([0, 0, 0]),
            roughness: m.roughness,
            metallic: m.metallic,
            pattern,
            detail,
            wear: m.wear,
            emissive,
        });
    }

    // parts
    if raw.parts.is_empty() {
        errs.push(Diagnostic::new(
            "missing_field",
            "parts",
            "the character has no parts",
            "add a [[parts]] entry with kind = \"sweep\"",
        ));
    }
    let mut part_ids: HashMap<&str, usize> = HashMap::new();
    let mut used_materials = vec![false; materials.len()];
    let mut parts: Vec<Part> = Vec::new();
    // For each checked part, its index in the file.
    let mut part_raw: Vec<usize> = Vec::new();
    let joint_ids: Vec<&str> = joints.iter().skip(1).map(|j| j.id.as_str()).collect();
    // Each curve_array, by its index in the file, with its material.
    let mut arrays: Vec<(usize, usize)> = Vec::new();
    let mut straps: Vec<(usize, usize)> = Vec::new();
    let mut cloths: Vec<(usize, usize)> = Vec::new();

    for (i, rp) in raw.parts.iter().enumerate() {
        let p = format!("parts[{i}]");
        if !valid_id(&rp.id) {
            errs.push(Diagnostic::new("bad_value", format!("{p}.id"), format!("`{}` is not a valid id", rp.id), ID_RULE));
        } else if part_ids.insert(rp.id.as_str(), i).is_some() {
            errs.push(Diagnostic::new(
                "duplicate_id",
                format!("{p}.id"),
                format!("part id `{}` is used more than once", rp.id),
                "give every part its own id",
            ));
        }
        if !matches!(
            rp.kind,
            PartKind::Sweep | PartKind::SheetMembrane | PartKind::OffsetShell | PartKind::CurveArray | PartKind::WrapStrap
        ) {
            errs.push(Diagnostic::new(
                "not_supported",
                format!("{p}.kind"),
                format!("kind `{}` is not built yet", rp.kind.name()),
                "use kind = \"sweep\", \"sheet_membrane\", \"offset_shell\", \"curve_array\" or \"wrap_strap\"",
            ));
            continue;
        }
        for (field, present, takes) in [
            ("mitten", rp.mitten.is_some(), rp.kind == PartKind::Sweep),
            ("hand", rp.hand.is_some(), rp.kind == PartKind::Sweep),
            ("region", rp.region.is_some(), rp.kind == PartKind::OffsetShell),
            ("cover", rp.cover.is_some(), rp.kind == PartKind::OffsetShell),
            ("array", rp.array.is_some(), rp.kind == PartKind::CurveArray),
            ("strap", rp.strap.is_some(), rp.kind == PartKind::WrapStrap),
            ("cloth", rp.cloth.is_some(), rp.kind == PartKind::SheetMembrane),
            ("wing", rp.wing.is_some(), rp.kind == PartKind::SheetMembrane),
            ("plume", rp.plume.is_some(), rp.kind == PartKind::Sweep),
        ] {
            if present && !takes {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.{field}"),
                    format!("a {} does not take `{field}`", rp.kind.name()),
                    format!(
                        "remove `{field}`{}",
                        match field {
                            "mitten" => "; a mitten ends a sweep",
                            "hand" => "; a hand ends a sweep",
                            _ => "; it gives an offset_shell its shape",
                        }
                    ),
                ));
            }
        }
        let bind = match rp.bind {
            Bind::Rigid => BindMode::Rigid,
            Bind::Chain => BindMode::Chain,
            Bind::Segments => BindMode::Segments,
            Bind::Smooth => BindMode::Smooth,
            Bind::Follow => BindMode::Follow,
        };
        if bind == BindMode::Follow && !matches!(rp.kind, PartKind::OffsetShell | PartKind::WrapStrap) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.bind"),
                format!("bind = \"follow\" is for offset_shell parts; a {} has its own bones", rp.kind.name()),
                "use bind = \"rigid\", \"chain\", \"segments\" or \"smooth\"",
            ));
        }
        if rp.seams.is_some() {
            errs.push(not_built(format!("{p}.seams"), "`seams`"));
        }
        if rp.mirror_x && mirror_side(&rp.id).is_none() {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.id"),
                format!("`{}` has mirror_x, but its id does not end in `_l` or `_r`", rp.id),
                format!("rename it `{}_l` so its mirror is `{}_r`", rp.id, rp.id),
            ));
        }

        // material
        let material = match material_names.iter().position(|n| *n == rp.material) {
            Some(mi) => {
                used_materials[mi] = true;
                Some(mi)
            }
            None => {
                errs.push(Diagnostic::new(
                    "unknown_ref",
                    format!("{p}.material"),
                    format!("no material named `{}`", rp.material),
                    format!(
                        "add [materials.{}] or use one of: {}",
                        rp.material,
                        list_ids(material_names.iter().copied())
                    ),
                ));
                None
            }
        };

        if rp.kind == PartKind::CurveArray {
            // Its chunks are laid once every sweep is known, below.
            if let Some(m) = material {
                arrays.push((i, m));
            }
            continue;
        }
        if rp.kind == PartKind::WrapStrap || (rp.kind == PartKind::SheetMembrane && (rp.cloth.is_some() || rp.wing.is_some())) {
            // Laid on their sweeps once every sweep and join is known, below.
            if let Some(m) = material {
                if rp.kind == PartKind::WrapStrap {
                    straps.push((i, m));
                } else {
                    cloths.push((i, m));
                }
            }
            continue;
        }

        // shape
        let mut plume = None;
        let mut thin = None;
        let mut zones: Vec<[f64; 3]> = Vec::new();
        let (part_joints, spine, sections, sheet, shell, end, shape_ok, auto) = match rp.kind {
            PartKind::Sweep => {
                for (field, present) in [("attach", rp.attach.is_some()), ("rays", !rp.rays.is_empty())] {
                    if present {
                        errs.push(Diagnostic::new(
                            "bad_value",
                            format!("{p}.{field}"),
                            format!("a sweep does not take `{field}`"),
                            format!("remove `{field}`, or use kind = \"sheet_membrane\""),
                        ));
                    }
                }
                if rp.solidify.is_some() {
                    errs.push(not_built(format!("{p}.solidify"), "`solidify` on a sweep"));
                }
                let (part_joints, spine, joints_ok) = if rp.path.is_empty() {
                    let (chain, ok) = check_chain(&p, rp, &joints, &joint_index, &joint_ids, &orphans, &mut errs);
                    let spine = chain.iter().map(|&j| joints[j].world).collect();
                    (chain, spine, ok)
                } else {
                    check_path(&p, rp, bind, &joints, &joint_index, &joint_ids, &mut errs)
                };
                let detail = rp.detail.unwrap_or(1.0);
                if !(detail.is_finite() && (PART_DETAIL.0..=PART_DETAIL.1).contains(&detail)) {
                    errs.push(Diagnostic::new(
                        "bad_value",
                        format!("{p}.detail"),
                        format!("{detail} is outside {} to {}", PART_DETAIL.0, PART_DETAIL.1),
                        "use how many times finer (above 1) or coarser (below 1) tool-0 builds this sweep, e.g. detail = 1.5",
                    ));
                }
                let part_density = Density {
                    tolerance: density.tolerance / detail.clamp(PART_DETAIL.0, PART_DETAIL.1).powi(2),
                    level: density.level,
                };
                let (sections, auto, thin_tol) = check_sections(&p, rp, &part_density, &mut errs);
                zones = check_zones(&p, rp, &sections, auto, &mut errs);
                thin = thin_tol;
                check_crease(format!("{p}.corner_crease"), rp.corner_crease, &mut errs);
                if let Some(first) = sections.first()
                    && rp.corner_crease > 0.0
                    && !first.poly.has_corners()
                {
                    errs.push(Diagnostic::new(
                        "bad_value",
                        format!("{p}.corner_crease"),
                        format!("`{}` sections have no corners to crease", first.poly.name()),
                        "use poly = \"rect\" for a part with hard corners, or remove corner_crease",
                    ));
                }
                let mut end = check_end(&p, rp, &sections, &mut errs);
                match &mut end {
                    End::Mitten(m) => m.dense = auto,
                    End::Hand(h) => h.dense = auto,
                    _ => {}
                }
                plume = rp.plume.as_ref().and_then(|pl| check_plume(&p, pl, &mut errs));
                (part_joints, spine, sections, None, None, end, joints_ok, auto)
            }
            PartKind::SheetMembrane => {
                for (field, present) in [
                    ("path", !rp.path.is_empty()),
                    ("corner_crease", rp.corner_crease != 0.0),
                    ("join", rp.join.is_some()),
                    ("end", rp.end.is_some()),
                    ("claw", rp.claw.is_some()),
                    ("paw", rp.paw.is_some()),
                ] {
                    if present {
                        errs.push(Diagnostic::new(
                            "bad_value",
                            format!("{p}.{field}"),
                            format!("a sheet does not take `{field}`"),
                            format!("remove `{field}`; a sheet's shape comes from attach and rays"),
                        ));
                    }
                }
                let (sheet, sheet_joints) = check_sheet_fields(&p, rp, bind, &joint_index, &joint_ids, &mut errs);
                let ok = sheet.is_some();
                (sheet_joints, Vec::new(), Vec::new(), sheet, None, End::Cap, ok, false)
            }
            _ => {
                let (shell, shell_joints) = check_shell_fields(&p, rp, bind, &joint_index, &joint_ids, &mut errs);
                let ok = shell.is_some();
                (shell_joints, Vec::new(), Vec::new(), None, shell, End::Cap, ok, false)
            }
        };

        if let (true, Some(material)) = (shape_ok, material) {
            // The parent end of each stretch moves it.
            let bones: Vec<usize> = if part_joints.len() < 2 {
                part_joints.clone()
            } else {
                part_joints
                    .windows(2)
                    .map(|w| if joints[w[1]].parent == Some(w[0]) { w[0] } else { w[1] })
                    .collect()
            };
            parts.push(Part {
                id: rp.id.clone(),
                bones,
                joints: part_joints,
                spine,
                sections,
                corner_crease: rp.corner_crease,
                sheet,
                shell,
                material,
                bind,
                mirror: rp.mirror_x,
                join: None,
                join_at: rp.join.as_ref().map_or(JoinAt::Side, RawJoin::at),
                end,
                hand_bones: Vec::new(),
                auto,
                thin,
                rings: Vec::new(),
                across: None,
                strap: None,
                cloth: None,
                plume,
                zones,
            });
            part_raw.push(i);
        }
    }

    // Attach each sheet to its host, now that every part is known.
    let sweep_ids: Vec<String> = parts.iter().filter(|q| q.is_sweep()).map(|q| q.id.clone()).collect();
    for pi in 0..parts.len() {
        let Some(sheet) = &parts[pi].sheet else { continue };
        let i = part_raw[pi];
        let p = format!("parts[{i}]");
        let host_id = raw.parts[i].attach.as_ref().map_or("", |a| a.part.as_str());
        let host = parts.iter().position(|q| q.id == host_id);
        let problem = match host {
            // Declared but invalid: already reported where it is declared.
            None if part_ids.contains_key(host_id) => continue,
            None => Some(Diagnostic::new(
                "unknown_ref",
                format!("{p}.attach.part"),
                format!("no part named `{host_id}`"),
                format!("attach to a sweep: {}", list_ids(sweep_ids.iter().map(String::as_str))),
            )),
            Some(h) if h == pi => Some(Diagnostic::new(
                "bad_value",
                format!("{p}.attach.part"),
                "a sheet cannot attach to itself",
                format!("attach to a sweep: {}", list_ids(sweep_ids.iter().map(String::as_str))),
            )),
            Some(h) if !parts[h].is_sweep() => Some(Diagnostic::new(
                "bad_value",
                format!("{p}.attach.part"),
                format!("`{host_id}` is not a sweep; sheets attach to sweeps"),
                format!("attach to a sweep: {}", list_ids(sweep_ids.iter().map(String::as_str))),
            )),
            Some(h) if parts[h].mirror => Some(Diagnostic::new(
                "not_supported",
                format!("{p}.attach.part"),
                format!("`{host_id}` is mirrored; attaching to a mirrored part is not built yet"),
                "attach to a sweep without mirror_x",
            )),
            Some(h) if parts[pi].bind == BindMode::Chain && parts[h].bind != BindMode::Chain => Some(Diagnostic::new(
                "bad_value",
                format!("{p}.bind"),
                format!("`{host_id}` is not chain-bound, so there is no chain for this sheet to follow"),
                format!(
                    "use bind = \"rigid\" with joints = [\"{}\"] to move with `{host_id}`",
                    joints[parts[h].joints[0]].id
                ),
            )),
            Some(_) => None,
        };
        if let Some(d) = problem {
            errs.push(d);
            continue;
        }
        let h = host.expect("checked above");
        let problems = check_sheet_shape(&p, sheet, &parts[h]);
        if problems.is_empty() {
            let host_joints = parts[h].joints.clone();
            let host_bones = parts[h].bones.clone();
            let part = &mut parts[pi];
            if let Some(sheet) = part.sheet.as_mut() {
                sheet.host = h;
            }
            if part.bind == BindMode::Chain {
                part.joints = host_joints;
                part.bones = host_bones;
            }
        } else {
            errs.extend(problems);
        }
    }

    // Lay each shell over its host.
    for pi in 0..parts.len() {
        let Some(shell) = parts[pi].shell else { continue };
        let p = format!("parts[{}]", part_raw[pi]);
        if raw.parts[part_raw[pi]].cover.is_some() {
            // Laid once joins are known, below.
            let _ = shell;
            continue;
        }
        let host_id = raw.parts[part_raw[pi]].region.as_ref().map_or("", |r| r.part.as_str());
        let host = parts.iter().position(|q| q.id == host_id);
        let fix = || format!("cover a sweep: {}", list_ids(sweep_ids.iter().map(String::as_str)));
        let problem = match host {
            None if part_ids.contains_key(host_id) => continue,
            None => Some(Diagnostic::new(
                "unknown_ref",
                format!("{p}.region.part"),
                format!("no part named `{host_id}`"),
                fix(),
            )),
            Some(h) if !parts[h].is_sweep() => Some(Diagnostic::new(
                "bad_value",
                format!("{p}.region.part"),
                format!("`{host_id}` is not a sweep; shells cover sweeps"),
                fix(),
            )),
            Some(h) if !sound_sweep(&parts[h]) => continue,
            Some(h) if !matches!(parts[h].sections[0].poly, Poly::Oval(_)) => Some(Diagnostic::new(
                "not_supported",
                format!("{p}.region.part"),
                format!(
                    "`{host_id}` has `{}` sections; shells over them are not built yet",
                    parts[h].sections[0].poly.name()
                ),
                "cover a sweep with oval sections",
            )),
            Some(h) => {
                let s = &parts[h].sections;
                let (first, last) = (s[0].t, s[s.len() - 1].t);
                (shell.t[0] < first - 1e-9 || shell.t[1] > last + 1e-9).then(|| {
                    Diagnostic::new(
                        "bad_value",
                        format!("{p}.region.t"),
                        format!(
                            "[{}, {}] runs past `{host_id}`'s sections, which run from t = {first} to {last}",
                            shell.t[0], shell.t[1]
                        ),
                        format!(
                            "keep t within [{first}, {last}], e.g. t = [{}, {}]",
                            shell.t[0].max(first),
                            shell.t[1].min(last)
                        ),
                    )
                })
            }
        };
        match (problem, host) {
            (Some(d), _) => errs.push(d),
            (None, Some(h)) => {
                if let Some(s) = parts[pi].shell.as_mut() {
                    s.host = h;
                }
                // A following shell moves with its host's bones.
                if parts[pi].bind == BindMode::Follow {
                    parts[pi].joints = parts[h].joints.clone();
                    parts[pi].bones = parts[h].bones.clone();
                }
                // A mirrored shell must lie wholly on its own side.
                if parts[pi].mirror {
                    let cage = crate::geometry::shell(&parts[pi].shell.expect("set above"), &parts[h]);
                    let side = if parts[pi].id.ends_with("_r") { -1.0 } else { 1.0 };
                    if cage.positions.iter().any(|v| v.x * side <= SIDE_EPS) {
                        errs.push(Diagnostic::new(
                            "bad_value",
                            format!("{p}.region.angle"),
                            format!("`{}` reaches the centre line (x = 0), so its mirror would overlap it", parts[pi].id),
                            "narrow the region to the shell's own side, or remove mirror_x and make one shell across the middle",
                        ));
                    }
                }
            }
            (None, None) => {}
        }
    }

    // Mirrored parts: their copies need free ids and must not land on them.
    for (pi, part) in parts.iter().enumerate() {
        if !part.mirror {
            continue;
        }
        let p = format!("parts[{}]", part_raw[pi]);
        if let Some((_, copy_id)) = mirror_side(&part.id)
            && part_ids.contains_key(copy_id.as_str())
        {
            errs.push(Diagnostic::new(
                "duplicate_id",
                format!("{p}.id"),
                format!("mirroring `{}` makes `{copy_id}`, which is already a part", part.id),
                format!("remove part `{copy_id}`; mirroring makes it"),
            ));
        }
        let on_centre = |q: &Part| on_centre(q, &mirror_of);
        match &part.sheet {
            None if part.shell.is_none() && on_centre(part) => errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.mirror_x"),
                format!("`{}` is on the centre line, so its mirror would overlap it", part.id),
                "remove mirror_x, or build the part on mirrored `_l` joints or along a path at x > 0",
            )),
            Some(s) if s.host < parts.len()
                && s.angle_deg.to_radians().cos().abs() < 1e-6
                && on_centre(&parts[s.host]) =>
            {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.attach.angle"),
                    format!("at angle {} the sheet lies on the centre plane, so its mirror would overlap it", s.angle_deg),
                    "use an angle away from 90 and 270, or remove mirror_x",
                ))
            }
            _ => {}
        }
    }

    let (mut sockets, eyeball, jaw) = match &raw.head {
        Some(head) => check_head(
            head,
            &raw,
            &part_raw,
            &parts,
            &part_ids,
            &mirror_of,
            &joints,
            &joint_index,
            &material_names,
            &mut used_materials,
            &mut errs,
        ),
        None => (Vec::new(), None, None),
    };
    check_joins(&raw, &part_raw, &part_ids, &mut parts, &joints, &mirror_of, &materials, &sockets, &mut errs);
    let forms = check_forms(&raw, &parts, &mut errs);
    // Each curve_array's chunks: sweeps rigid on its joint, over its host.
    for &(i, material) in &arrays {
        let rp = &raw.parts[i];
        let p = format!("parts[{i}]");
        let made = lay_array(&p, rp, material, &parts, &part_ids, &joint_index, &joint_ids, &mut errs);
        for part in made {
            if part_ids.contains_key(part.id.as_str()) || parts.iter().any(|q| q.id == part.id) {
                errs.push(Diagnostic::new(
                    "duplicate_id",
                    format!("{p}.id"),
                    format!("its chunks are made as parts like `{}`, but that id is taken", part.id),
                    format!("rename part `{}`, or this curve_array", part.id),
                ));
                break;
            }
            parts.push(part);
            part_raw.push(i);
        }
    }

    // Each strap round the surface its sweep is joined into.
    for &(i, material) in &straps {
        let p = format!("parts[{i}]");
        if let Some(part) = lay_strap(&p, &raw.parts[i], material, &parts, &part_ids, &mut errs) {
            parts.push(part);
            part_raw.push(i);
        }
    }

    // Lay each cover over the joined surface it covers.
    for pi in 0..parts.len() {
        let Some(c) = &raw.parts[part_raw[pi]].cover else { continue };
        if parts[pi].shell.is_none() {
            continue;
        }
        let p = format!("parts[{}]", part_raw[pi]);
        let sweep_ids: Vec<String> = parts.iter().filter(|q| q.is_sweep()).map(|q| q.id.clone()).collect();
        if let Some(cover) = check_cover(&p, c, &parts, &part_ids, &sweep_ids, &mut errs) {
            let host = cover[0].map_or(0, |c| root_of(&parts, c.part));
            // A following cover takes its bones from the skin; a rigid one
            // keeps its own joint.
            if parts[pi].bind == BindMode::Follow {
                parts[pi].joints = parts[host].joints.clone();
                parts[pi].bones = parts[host].bones.clone();
            }
            if let Some(s) = parts[pi].shell.as_mut() {
                s.host = host;
                s.cover = cover;
            }
            // A ring at each hem, so the cover ends where it says.
            for c in cover.iter().flatten() {
                let s = &parts[c.part].sections;
                let (first, last) = (s[0].t, s[s.len() - 1].t);
                for t in c.t {
                    if t > first + 1e-6 && t < last - 1e-6 {
                        parts[c.part].rings.push(t);
                    }
                }
            }
        } else if let Some(s) = parts[pi].shell.as_mut() {
            // Not laid: nothing to build.
            s.cover = [None; MAX_COVER];
            parts[pi].shell = None;
        }
    }
    // Each cloth on its grid of spring bones.
    for &(i, material) in &cloths {
        let p = format!("parts[{i}]");
        let rp = &raw.parts[i];
        let laid = if rp.wing.is_some() {
            lay_wing(&p, rp, material, &mut joints, &mut joint_index, &mut mirror_of, &mut orphans, &mut springs, &mut errs)
        } else {
            lay_cloth(&p, rp, material, &parts, &part_ids, &mut joints, &mut joint_index, &mut mirror_of, &mut orphans, &mut springs, &mut errs)
        };
        if let Some(part) = laid {
            parts.push(part);
            part_raw.push(i);
        }
    }
    let mut grips = Vec::new();
    add_mitten_bones(
        &mut parts,
        &part_raw,
        &mut joints,
        &mut joint_index,
        &mut mirror_of,
        &mut orphans,
        &mut springs,
        &mut grips,
        &mut errs,
    );
    let mut blinks = Vec::new();
    add_lid_bones(
        &mut sockets,
        &parts,
        &mut joints,
        &mut joint_index,
        &mut mirror_of,
        &mut orphans,
        &mut springs,
        &mut blinks,
        &mut errs,
    );
    if let (Some(e), Some(eyes)) = (eyeball, sockets.iter().find(|s| s.mirror)) {
        let host = &parts[eyes.host];
        let mut made = vec![("eye", e.material, None)];
        if let Some((m, iris)) = e.iris {
            made.push(("iris", m, Some((iris, IRIS_RISE))));
            if let Some((m, pupil)) = e.pupil {
                made.push(("pupil", m, Some((iris * pupil, PUPIL_RISE))));
            }
        }
        let taken = made.iter().find_map(|(what, ..)| {
            [format!("{}_{what}_l", host.id), format!("{}_{what}_r", host.id)]
                .into_iter()
                .find(|id| part_ids.contains_key(id.as_str()))
        });
        if let Some(id) = taken {
            errs.push(Diagnostic::new(
                "duplicate_id",
                "head.eyes.eyeball",
                format!("the eyeballs are made as parts named like `{id}`, but that id is taken"),
                format!("rename part `{id}`; the eyeballs take it"),
            ));
        } else {
            let new: Vec<Part> = made
                .into_iter()
                .map(|(what, material, cap)| eyeball_part(format!("{}_{what}_l", host.id), host, eyes, material, e.size, cap))
                .collect();
            parts.extend(new);
        }
    }
    let face = match raw.head.as_ref().filter(|h| h.rig) {
        Some(_) => add_face_rig(
            &sockets,
            &mut parts,
            jaw,
            &blinks,
            eyeball.map(|e| e.size),
            &mut joints,
            &mut joint_index,
            &mut mirror_of,
            &mut orphans,
            &mut springs,
            &mut errs,
        ),
        None => None,
    };
    if let Some(f) = &face {
        let n = crate::rig::descendants(&joints, f.head);
        if n > MAX_FACE_BONES {
            errs.push(Diagnostic::new(
                "over_budget",
                "head.rig",
                format!(
                    "{n} joints hang below `{}`, the bone that carries the face (its rig, lids, jaw and anything else on the head), over the limit of {MAX_FACE_BONES}",
                    joints[f.head].id
                ),
                format!("hang fewer joints from `{}`, such as shorter antenna chains", joints[f.head].id),
            ));
        }
    }
    if joints.len() > MAX_BONES {
        errs.push(Diagnostic::new(
            "over_budget",
            "skeleton.joints",
            format!(
                "{} joints, with mirrored copies, twist and mitten joints and the root, is over the limit of {MAX_BONES} bones",
                joints.len()
            ),
            format!("use at most {MAX_BONES} bones in all"),
        ));
    }

    let (pose, targets) = match &raw.pose {
        Some(rp) => check_pose(rp, &joints, &joint_index, &orphans, &mirror_of, &mut errs),
        None => (vec![DQuat::IDENTITY; joints.len()], Vec::new()),
    };
    // Helper bones take their share of their drivers' saved turns.
    let mut pose = pose;
    for h in &helpers {
        let (axis, angle) = pose[h.driver].to_axis_angle();
        if angle.abs() > 1e-12 {
            pose[h.joint] = DQuat::from_axis_angle(axis, angle * std::hint::black_box(h.share));
        }
    }

    for (mi, used) in used_materials.iter().enumerate() {
        if !used {
            warnings.push(Diagnostic::new(
                "unused_material",
                format!("materials.{}", materials[mi].name),
                format!("material `{}` is not used by any part", materials[mi].name),
                "use it in a part or remove it",
            ));
        }
    }

    if !errs.is_empty() {
        return Err(errs);
    }
    Ok((
        Character {
            name: meta.name.clone(),
            target_height_m: meta.target_height_m,
            tri_budget,
            lods,
            subdivisions,
            density: any_auto.then_some(density),
            jaw,
            joints,
            mirror_of,
            parts,
            materials,
            pose,
            targets,
            twists,
            helpers,
            springs,
            sockets,
            forms,
            grips,
            blinks,
            shading,
            textures,
            face,
        },
        warnings,
    ))
}

/// The palette's named colours that are set: name and sRGB.
type PaletteColours = Vec<(&'static str, [u8; 3])>;

/// The palette: its named colours, the brightness clamp, and the shading
/// it bakes. With no `[palette]`, no colours, no clamp and no shading.
fn check_palette(raw: Option<&RawPalette>, errs: &mut Vec<Diagnostic>) -> (PaletteColours, [f64; 2], Option<Shading>) {
    let Some(p) = raw else { return (Vec::new(), [0.0, 1.0], None) };
    let mut colours = Vec::new();
    for (name, v) in PALETTE_NAMES.into_iter().zip([&p.primary, &p.secondary, &p.accent]) {
        let Some(v) = v else { continue };
        match parse_hex(v) {
            Some(c) => colours.push((name, c)),
            None => errs.push(Diagnostic::new(
                "bad_value",
                format!("palette.{name}"),
                format!("`{v}` is not a colour"),
                "use \"#RRGGBB\", e.g. primary = \"#4E7A3A\"",
            )),
        }
    }
    let mut pair = |field: &str, v: [f64; 2], fix: &str| {
        let ok = v.iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x)) && v[0] <= v[1];
        if !ok {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("palette.{field}"),
                format!("[{}, {}] is not a low-to-high pair from 0 to 1", v[0], v[1]),
                fix,
            ));
        }
    };
    let gradient = p.gradient.unwrap_or(DEFAULT_GRADIENT);
    pair("gradient", gradient, "use [feet, head] brightness from 0 to 1, e.g. gradient = [0.82, 1.0]");
    let clamp = p.clamp.unwrap_or(DEFAULT_CLAMP);
    pair("clamp", clamp, "use the darkest and brightest colour value allowed, 0 to 1, e.g. clamp = [0.08, 0.95]");
    let mut unit = |field: &str, v: f64| {
        if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("palette.{field}"),
                format!("{v} is outside 0 to 1"),
                format!("use 0 for none up to 1, e.g. {field} = 0.5"),
            ));
        }
    };
    let crevices = p.crevices.unwrap_or(DEFAULT_CREVICES);
    unit("crevices", crevices);
    let edges = p.edges.unwrap_or(DEFAULT_EDGES);
    unit("edges", edges);
    (colours, clamp, Some(Shading { gradient, crevices, edges }))
}

/// `c` with its brightness (HSV value, the largest channel) held within
/// `[lo, hi]`, keeping its hue and saturation.
fn clamp_value(c: [u8; 3], [lo, hi]: [f64; 2]) -> [u8; 3] {
    let v = f64::from(*c.iter().max().expect("three channels")) / 255.0;
    if v > hi {
        c.map(|x| (f64::from(x) * hi / v).round() as u8)
    } else if v < lo && v > 0.0 {
        c.map(|x| (f64::from(x) * lo / v).round().min(255.0) as u8)
    } else if v <= 0.0 && lo > 0.0 {
        [(lo * 255.0).round() as u8; 3]
    } else {
        c
    }
}

/// Adds each lidded eye's upper and lower lid joints, at its eyeball's
/// centre on the bone that carries the head there, and their mirror images
/// for the other eye.
#[allow(clippy::too_many_arguments)]
fn add_lid_bones(
    sockets: &mut [Socket],
    parts: &[Part],
    joints: &mut Vec<Joint>,
    joint_index: &mut HashMap<String, usize>,
    mirror_of: &mut Vec<usize>,
    orphans: &mut Vec<bool>,
    springs: &mut Vec<Option<Spring>>,
    blinks: &mut Vec<Blink>,
    errs: &mut Vec<Diagnostic>,
) {
    for socket in sockets.iter_mut() {
        let Some(lids) = socket.lids else { continue };
        let host = &parts[socket.host];
        let lay = crate::face::eye_layout(host, socket, lids.size, lids.open);
        let spine = crate::geometry::Spine::new(&host.spine);
        let bone = crate::hub::host_bone(host, spine.distances(), socket.t * spine.total());
        let other = mirror_of[bone];
        let ids = ["lid_upper_l", "lid_lower_l", "lid_upper_r", "lid_lower_r"];
        if let Some(id) = ids.iter().find(|id| joint_index.contains_key(**id)) {
            errs.push(Diagnostic::new(
                "duplicate_id",
                format!("{}.lids", socket.path),
                format!("the lids make joint `{id}`, which is already declared"),
                format!("rename joint `{id}`; the lids make it"),
            ));
            continue;
        }
        let (axes, close) = lay.blink();
        let mut add = |id: &str, world: DVec3, parent: usize, mirror: Option<usize>, axis: DVec3, close: f64| {
            let index = joints.len();
            joints.push(Joint {
                id: id.to_string(),
                parent: Some(parent),
                local: world - joints[parent].world,
                world,
            });
            joint_index.insert(id.to_string(), index);
            mirror_of.push(index);
            if let Some(m) = mirror {
                mirror_of[index] = m;
                mirror_of[m] = index;
            }
            orphans.push(false);
            springs.push(None);
            blinks.push(Blink { joint: index, axis, close });
            index
        };
        let c = lay.centre;
        let upper = add(ids[0], c, bone, None, axes[0], close[0]);
        let lower = add(ids[1], c, bone, None, axes[1], close[1]);
        // Mirrored across x = 0: a turn's axis keeps x and flips the rest.
        let flip = |a: DVec3| DVec3::new(a.x, -a.y, -a.z);
        let mc = DVec3::new(-c.x, c.y, c.z);
        add(ids[2], mc, other, Some(upper), flip(axes[0]), close[0]);
        add(ids[3], mc, other, Some(lower), flip(axes[1]), close[1]);
        if let Some(l) = socket.lids.as_mut() {
            l.joints = [upper, lower];
        }
    }
}

/// The face rig of `[head] rig = true`: its bones, placed from the eyes and
/// the mouth, on the bone that carries the face, or on the jaw below the
/// mouth; the eyeballs moved onto the eyes' bones; and the expressions.
#[allow(clippy::too_many_arguments)]
fn add_face_rig(
    sockets: &[Socket],
    parts: &mut [Part],
    jaw: Option<Jaw>,
    blinks: &[Blink],
    eyeball: Option<f64>,
    joints: &mut Vec<Joint>,
    joint_index: &mut HashMap<String, usize>,
    mirror_of: &mut Vec<usize>,
    orphans: &mut Vec<bool>,
    springs: &mut Vec<Option<Spring>>,
    errs: &mut Vec<Diagnostic>,
) -> Option<crate::rig::FaceRig> {
    let eyes = sockets.iter().find(|s| s.mirror);
    let mouth = sockets.iter().find(|s| !s.mirror);
    let (Some(eyes), Some(mouth)) = (eyes, mouth) else {
        errs.push(Diagnostic::new(
            "bad_value",
            "head.rig",
            "the face rig is placed from the eyes and the mouth, but the head has no eyes or no mouth",
            "give [head] both eyes and a mouth, or remove rig",
        ));
        return None;
    };
    let host = &parts[eyes.host];
    let spine = crate::geometry::Spine::new(&host.spine);
    let head = crate::hub::host_bone(host, spine.distances(), eyes.t * spine.total());
    let size = eyeball.unwrap_or_else(default_eyeball_size);
    let centre = match eyes.lids {
        Some(l) => crate::face::eye_layout(host, eyes, l.size, l.open).centre,
        None => {
            let phi = crate::geometry::phi_of(host, &spine, eyes.t, eyes.angle_deg);
            let at = crate::geometry::surface_at(host, &spine, eyes.t, phi);
            let n = crate::geometry::surface_normal(host, &spine, eyes.t, phi);
            at - n * eyes.eye_set(size * eyes.half[0])
        }
    };
    let frame = crate::rig::Frame::new(host, eyes, mouth, centre);
    let made = crate::rig::bones(host, &frame, eyes.lids.is_some(), eyeball.is_some());
    if let Some(m) = made.iter().find(|m| joint_index.contains_key(&m.id)) {
        errs.push(Diagnostic::new(
            "duplicate_id",
            "head.rig",
            format!("the face rig makes joint `{}`, which is already declared", m.id),
            format!("rename joint `{}`; the face rig makes it", m.id),
        ));
        return None;
    }
    let other = mirror_of[head];
    let first = joints.len();
    let mut bones = Vec::new();
    for m in &made {
        let carrier = match (m.jaw, jaw) {
            (true, Some(jw)) => jw.joint,
            _ if m.mirror_of.is_some() || m.world.x < 0.0 => other,
            _ => head,
        };
        let index = joints.len();
        joints.push(Joint {
            id: m.id.clone(),
            parent: Some(carrier),
            local: m.world - joints[carrier].world,
            world: m.world,
        });
        joint_index.insert(m.id.clone(), index);
        mirror_of.push(index);
        if let Some(k) = m.mirror_of {
            mirror_of[index] = first + k;
            mirror_of[first + k] = index;
        }
        orphans.push(false);
        springs.push(None);
        if m.reach > 0.0 {
            bones.push(crate::rig::FaceBone {
                joint: index,
                carrier,
                at: m.at,
                reach: m.reach,
            });
        }
    }
    // The eyeballs, irises and pupils turn with the eyes' bones.
    if let Some(&eye) = joint_index.get("eye_l") {
        let prefix = format!("{}_", host.id);
        let host_index = eyes.host;
        for (i, part) in parts.iter_mut().enumerate() {
            let is_eye = i != host_index
                && ["eye_l", "iris_l", "pupil_l"]
                    .iter()
                    .any(|w| part.id.strip_prefix(&prefix) == Some(*w));
            if is_eye {
                part.joints = vec![eye];
                part.bones = vec![eye];
            }
        }
    }
    let find = |id: &str| joint_index.get(id).copied();
    let expressions = crate::rig::expressions(&frame, &find, mirror_of, blinks, jaw.map(|j| (j, joints[j.joint].world)));
    Some(crate::rig::FaceRig {
        host: eyes.host,
        head,
        frame,
        bones,
        expressions,
    })
}

/// Each joint's `helper`, and its mirror's: the driver must be another
/// joint on the same parent, so the two turn in one frame.
fn check_helpers(
    raw: &[RawJoint],
    joints: &[Joint],
    joint_index: &HashMap<String, usize>,
    mirror_of: &[usize],
    errs: &mut Vec<Diagnostic>,
) -> Vec<Helper> {
    let mut out = Vec::new();
    for (i, j) in raw.iter().enumerate() {
        let Some(h) = &j.helper else { continue };
        let p = format!("skeleton.joints[{i}].helper");
        let Some(&joint) = joint_index.get(&j.id) else { continue };
        if !(h.share.is_finite() && h.share > 0.0 && h.share <= 1.0) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.share"),
                format!("{} is outside 0 to 1", h.share),
                "use the share of the driver's turn this joint takes, e.g. share = 0.5",
            ));
            continue;
        }
        let Some(&driver) = joint_index.get(&h.joint) else {
            errs.push(Diagnostic::new(
                "unknown_id",
                format!("{p}.joint"),
                format!("no joint `{}`", h.joint),
                format!("use one of: {}", list_ids(joints.iter().skip(1).map(|j| j.id.as_str()))),
            ));
            continue;
        };
        if driver == joint || joints[driver].parent != joints[joint].parent {
            let parent = joints[joint].parent.map_or("root", |p| joints[p].id.as_str());
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.joint"),
                format!("`{}` must be another joint on `{}`'s parent `{parent}`, so the two turn in one frame", h.joint, j.id),
                format!("give `{}` the parent of `{}`, or drive it with a child of `{parent}`", j.id, h.joint),
            ));
            continue;
        }
        if out.iter().any(|o: &Helper| o.joint == driver) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.joint"),
                format!("`{}` is itself a helper", h.joint),
                "drive a helper with an ordinary joint",
            ));
            continue;
        }
        out.push(Helper { joint, driver, share: h.share });
        if mirror_of[joint] != joint {
            out.push(Helper {
                joint: mirror_of[joint],
                driver: mirror_of[driver],
                share: h.share,
            });
        }
    }
    out
}

/// The id of twist bone `k` on joint `id`: `elbow_l` gives `elbow_twist1_l`,
/// so mirroring still swaps the side; `neck` gives `neck_twist1`.
fn twist_id(id: &str, k: i64) -> String {
    match mirror_side(id) {
        Some(_) => format!("{}_twist{k}{}", &id[..id.len() - 2], &id[id.len() - 2..]),
        None => format!("{id}_twist{k}"),
    }
}

/// Adds the twist bones each `twist` asks for, after every joint of the
/// file, and spreads each `spring` to the joints below it (a joint's own
/// setting wins). Problems are reported once, on the joint in the file.
fn add_twists_and_springs(
    joints: &mut Vec<Joint>,
    mirror_of: &mut Vec<usize>,
    orphans: &mut Vec<bool>,
    joint_index: &HashMap<String, usize>,
    declared_springs: &[Option<(Spring, usize)>],
    twist_wanted: &[(usize, usize, i64, bool)],
    errs: &mut Vec<Diagnostic>,
) -> (Vec<Twist>, Vec<Option<Spring>>) {
    let n = joints.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, j) in joints.iter().enumerate().skip(1) {
        if let Some(p) = j.parent {
            children[p].push(i);
        }
    }

    let mut springs: Vec<Option<Spring>> = vec![None; n];
    for i in 1..n {
        springs[i] = match declared_springs[i] {
            Some((s, file_index)) => {
                if children[i].is_empty() && !orphans[i] && mirror_of[i] >= i {
                    errs.push(Diagnostic::new(
                        "bad_value",
                        format!("skeleton.joints[{file_index}].spring"),
                        format!("`{}` has no child joint, so there is no bone for its spring to swing", joints[i].id),
                        "put spring on the first joint of the chain that should swing, such as a tail's base",
                    ));
                }
                Some(s)
            }
            None => joints[i].parent.and_then(|p| springs[p]),
        };
    }

    let mut twists = Vec::new();
    // (joint the bones lie on, k) -> twist bone, and each twist bone's k
    let mut made: HashMap<(usize, i64), usize> = HashMap::new();
    let mut numbers: Vec<i64> = Vec::new();
    for &(file_index, on, count, copy) in twist_wanted {
        let p = format!("skeleton.joints[{file_index}].twist");
        if orphans[on] {
            continue;
        }
        if children[on].len() != 1 {
            if !copy {
                let id = &joints[on].id;
                errs.push(if children[on].is_empty() {
                    Diagnostic::new(
                        "bad_value",
                        p,
                        format!("`{id}` has no child joint, so its bone has no far end to share the twist of"),
                        format!(
                            "put twist on the joint above, `{}`, so the twist bones lie on the bone that ends at `{id}`",
                            joints[on].parent.map_or("root", |q| joints[q].id.as_str())
                        ),
                    )
                } else {
                    Diagnostic::new(
                        "bad_value",
                        p,
                        format!(
                            "`{id}` has {} child joints; twist bones share the twist of a bone's one child",
                            children[on].len()
                        ),
                        "put twist on a joint with exactly one child, such as an elbow or a knee",
                    )
                });
            }
            continue;
        }
        let driver = children[on][0];
        for k in 1..=count {
            let id = twist_id(&joints[on].id, k);
            if joint_index.contains_key(&id) {
                if !copy {
                    errs.push(Diagnostic::new(
                        "duplicate_id",
                        p.clone(),
                        format!("twist bone `{id}` would take the id of a joint already declared"),
                        format!("rename joint `{id}`; twist makes it"),
                    ));
                }
                break;
            }
            let share = k as f64 / (count + 1) as f64;
            let local = joints[driver].local * share;
            let index = joints.len();
            joints.push(Joint {
                id,
                parent: Some(on),
                local,
                world: joints[on].world + local,
            });
            mirror_of.push(index);
            orphans.push(false);
            springs.push(None);
            made.insert((on, k), index);
            numbers.push(k);
            twists.push(Twist {
                joint: index,
                on,
                driver,
                share,
            });
        }
    }
    for (t, &k) in twists.iter().zip(&numbers) {
        if let Some(&m) = made.get(&(mirror_of[t.on], k)) {
            mirror_of[t.joint] = m;
        }
    }
    (twists, springs)
}

/// A sweep on centre-line joints whose centre line is on x = 0 too.
fn on_centre(q: &Part, mirror_of: &[usize]) -> bool {
    q.joints.iter().all(|&j| mirror_of[j] == j) && q.spine.iter().all(|v| v.x.abs() <= SIDE_EPS)
}

/// A sweep whose shape passed its own checks: at least 2 sections in
/// increasing t from 0 to 1, one known shape, positive scales, and a centre
/// line with length. Joins are only planned between sound sweeps; the
/// others' problems are already reported.
fn sound_sweep(q: &Part) -> bool {
    let s = &q.sections;
    q.is_sweep()
        && s.len() >= 2
        && s.iter().all(|x| {
            x.t.is_finite() && (0.0..=1.0).contains(&x.t) && x.scale.iter().all(|v| v.is_finite() && *v > 0.0)
        })
        && s.windows(2).all(|w| w[1].t > w[0].t)
        && s.iter().all(|x| x.poly == s[0].poly && x.poly != Poly::Oval(0))
        && q.spine.len() >= 2
        && q.spine.windows(2).all(|w| w[0].distance(w[1]) > 1e-9)
}

/// A sweep whose rings can take a hole or fill one: oval, an even number
/// of corners, at least 4.
fn even_oval(q: &Part) -> bool {
    matches!(q.sections.first().map(|s| s.poly), Some(Poly::Oval(n)) if n >= 4 && n % 2 == 0)
}

/// Joins: each sweep with `join` is checked against its host, then every
/// host's joins and sockets are planned together, which finds where each
/// meets it.
#[allow(clippy::too_many_arguments)]
fn check_joins(
    raw: &RawCharacter,
    part_raw: &[usize],
    part_ids: &HashMap<&str, usize>,
    parts: &mut [Part],
    joints: &[Joint],
    mirror_of: &[usize],
    materials: &[Material],
    sockets: &[Socket],
    errs: &mut Vec<Diagnostic>,
) {
    let paths: Vec<String> = part_raw.iter().map(|i| format!("parts[{i}]")).collect();
    let joins = |pi: usize| raw.parts[part_raw[pi]].join.as_ref().map(RawJoin::part);
    let hosts_ok: Vec<String> = (0..parts.len())
        .filter(|&q| parts[q].is_sweep() && joins(q).is_none() && !parts[q].mirror)
        .map(|q| parts[q].id.clone())
        .collect();
    let corners = |q: &Part| q.sections.first().map_or(0, |s| s.poly.sides());
    // A hip leg whose corners tool-0 chose takes at least half its host's
    // end corners plus the crotch.
    for pi in 0..parts.len() {
        if !parts[pi].auto || parts[pi].join_at != JoinAt::Hip || !sound_sweep(&parts[pi]) {
            continue;
        }
        let Some(h) = joins(pi).and_then(|id| parts.iter().position(|q| q.id == id)) else { continue };
        let need = (corners(&parts[h]) / 2 + 2).next_multiple_of(4).min(MAX_SIDES);
        if corners(&parts[pi]) < need {
            for s in &mut parts[pi].sections {
                s.poly = Poly::Oval(need);
            }
        }
    }
    for pi in 0..parts.len() {
        let Some(host_id) = joins(pi) else { continue };
        if !sound_sweep(&parts[pi]) {
            // A sheet with `join`, or a sweep whose shape is already reported.
            continue;
        }
        let p = &paths[pi];
        let host = parts.iter().position(|q| q.id == host_id);
        let fix = || format!("join a sweep: {}", list_ids(hosts_ok.iter().map(String::as_str)));
        let problem = match host {
            // Declared but invalid: already reported where it is declared.
            None if part_ids.contains_key(host_id) => continue,
            Some(h) if parts[h].is_sweep() && !sound_sweep(&parts[h]) => continue,
            None => Some(Diagnostic::new(
                "unknown_ref",
                format!("{p}.join"),
                format!("no part named `{host_id}`"),
                fix(),
            )),
            Some(h) if h == pi => Some(Diagnostic::new("bad_value", format!("{p}.join"), "a part cannot join itself", fix())),
            Some(h) if !parts[h].is_sweep() => Some(Diagnostic::new(
                "bad_value",
                format!("{p}.join"),
                format!("`{host_id}` is not a sweep; parts join sweeps"),
                fix(),
            )),
            Some(h) if joins(h).is_some() => Some(Diagnostic::new(
                "not_supported",
                format!("{p}.join"),
                format!(
                    "`{host_id}` joins `{}` itself; joining a part that joins another is not built yet",
                    joins(h).unwrap_or_default()
                ),
                format!("join `{}` instead", joins(h).unwrap_or_default()),
            )),
            Some(h) if parts[h].mirror => Some(Diagnostic::new(
                "not_supported",
                format!("{p}.join"),
                format!("`{host_id}` is mirrored; joining a mirrored part is not built yet"),
                fix(),
            )),
            Some(h) if !even_oval(&parts[h]) => Some(Diagnostic::new(
                "bad_value",
                format!("{p}.join"),
                format!(
                    "`{host_id}` has `{}` sections; parts can only join a sweep whose sections are ovals with an even number of corners",
                    parts[h].sections[0].poly.name()
                ),
                format!("give `{host_id}` sections like oval_16"),
            )),
            Some(h) if parts[pi].mirror && !on_centre(&parts[h], mirror_of) => Some(Diagnostic::new(
                "bad_value",
                format!("{p}.mirror_x"),
                format!("`{host_id}` is off the centre line, so a mirror copy of `{}` would have nothing to join", parts[pi].id),
                "remove mirror_x and add the other side's part, or join a part on the centre line",
            )),
            Some(_) if !even_oval(&parts[pi]) => Some(Diagnostic::new(
                "bad_value",
                format!("{p}.sections[0].poly"),
                format!(
                    "a joined sweep's rings must fit the hole cut for them, so they need an oval with an even number of corners, got `{}`",
                    parts[pi].sections[0].poly.name()
                ),
                "use oval_6 or oval_8",
            )),
            Some(_) if parts[pi].join_at == JoinAt::Hip && !parts[pi].mirror => Some(Diagnostic::new(
                "bad_value",
                format!("{p}.mirror_x"),
                format!("a hip shares the end of its host between a pair of legs, so `{}` needs mirror_x", parts[pi].id),
                "add mirror_x = true, or join at the side",
            )),
            Some(h) if parts[pi].join_at == JoinAt::Hip && corners(&parts[h]) % 4 != 0 => Some(Diagnostic::new(
                "bad_value",
                format!("{p}.join"),
                format!(
                    "a hip splits `{host_id}`'s end ring at its front and back, so its corners must be a multiple of 4, got `{}`",
                    parts[h].sections[0].poly.name()
                ),
                format!("give `{host_id}` sections like oval_{}", corners(&parts[h]).next_multiple_of(4)),
            )),
            Some(h) if parts[pi].join_at == JoinAt::Hip && corners(&parts[pi]) < corners(&parts[h]) / 2 + 2 => {
                Some(Diagnostic::new(
                    "bad_value",
                    format!("{p}.sections[0].poly"),
                    format!(
                        "a hip leg takes half of `{host_id}`'s {} end corners plus the crotch, so it needs at least {} corners, got `{}`",
                        corners(&parts[h]),
                        corners(&parts[h]) / 2 + 2,
                        parts[pi].sections[0].poly.name()
                    ),
                    format!(
                        "use oval_{} or more for `{}`, or give `{host_id}` fewer corners",
                        corners(&parts[h]) / 2 + 2,
                        parts[pi].id
                    ),
                ))
            }
            Some(_) if materials[parts[pi].material].pattern.is_some() => Some(Diagnostic::new(
                "not_supported",
                format!("{p}.material"),
                format!("material `{}` has a pattern; patterns on joined meshes are not built yet", materials[parts[pi].material].name),
                "use a material without a pattern",
            )),
            Some(_) => None,
        };
        match (problem, host) {
            (Some(d), _) => errs.push(d),
            (None, Some(h)) => parts[pi].join = Some(h),
            (None, None) => {}
        }
    }
    let hosts: BTreeSet<usize> = parts.iter().filter_map(|q| q.join).chain(sockets.iter().map(|s| s.host)).collect();
    for h in hosts {
        let material = &materials[parts[h].material];
        if material.pattern.is_some() {
            errs.push(Diagnostic::new(
                "not_supported",
                format!("{}.material", paths[h]),
                format!(
                    "material `{}` has a pattern; patterns on joined or socketed meshes are not built yet",
                    material.name
                ),
                "use a material without a pattern",
            ));
        }
        let mut planned = crate::hub::plan(parts, joints, mirror_of, sockets, h, &paths);
        // An `oval` host built too coarsely for its holes to fit side by
        // side gets more corners (and so more rings) until they do: what
        // joins it decides how fine it must be, whatever the budget asks.
        if planned.is_err() && parts[h].auto {
            let start = parts[h].sections[0].poly.sides();
            // Hip legs whose corners tool-0 chose keep at least half the
            // host's end corners plus the crotch.
            let legs: Vec<(usize, usize)> = (0..parts.len())
                .filter(|&q| parts[q].auto && parts[q].join == Some(h) && parts[q].join_at == JoinAt::Hip)
                .map(|q| (q, parts[q].sections[0].poly.sides()))
                .collect();
            let set = |parts: &mut [Part], n: usize| {
                for s in &mut parts[h].sections {
                    s.poly = Poly::Oval(n);
                }
                for &(q, own) in &legs {
                    let need = if n == start { own } else { own.max((n / 2 + 2).next_multiple_of(4).min(MAX_SIDES)) };
                    for s in &mut parts[q].sections {
                        s.poly = Poly::Oval(need);
                    }
                }
            };
            let mut n = start + 4;
            while n <= MAX_SIDES {
                set(parts, n);
                let again = crate::hub::plan(parts, joints, mirror_of, sockets, h, &paths);
                if again.is_ok() {
                    planned = again;
                    break;
                }
                n += 4;
            }
            if planned.is_err() {
                set(parts, start);
            }
        }
        if let Err(e) = planned {
            errs.extend(e);
        }
    }
}

/// An eyeball's front sits this share of its socket's radius in from the
/// opening.
pub const EYE_RECESS: f64 = 0.15;
/// An eyeball must end this share of its socket's depth short of the bottom.
const EYE_CLEARANCE: f64 = 0.95;
/// Least rest opening of eyelids.
pub const MIN_LIDS_OPEN: f64 = 0.2;
/// Thickest lips, against the mouth's half-height.
pub const MAX_LIP_THICKNESS: f64 = 1.5;
/// Most an eyeball's radius may be, against its socket's.
pub const MAX_EYEBALL_SIZE: f64 = 0.95;
/// Fewest corners a sweep with sockets may have.
pub const SOCKET_HOST_MIN_SIDES: usize = 8;

/// An eyeball for the left eye socket: its material and its radius against
/// the socket's, and its iris and pupil: each a material and a radius, the
/// iris's against the eyeball's, the pupil's against the iris's.
#[derive(Debug, Clone, Copy)]
struct Eyeball {
    material: usize,
    size: f64,
    iris: Option<(usize, f64)>,
    pupil: Option<(usize, f64)>,
    bulge: Option<f64>,
}

/// Default iris radius against the eyeball's, and pupil against the iris's.
pub const DEFAULT_IRIS: f64 = 0.5;
pub const DEFAULT_PUPIL: f64 = 0.45;
/// Largest iris against the eyeball, and pupil against the iris.
pub const MAX_IRIS: f64 = 0.8;
pub const MAX_PUPIL: f64 = 0.9;
/// How far the iris and the pupil stand out past the eyeball's front,
/// against its radius: each is a sphere that pokes through the one under
/// it, so its edge is a crisp circle and the iris domes like a cornea.
const IRIS_RISE: f64 = 0.04;
const PUPIL_RISE: f64 = 0.055;

/// The face: eye sockets and a mouth cut into a sweep. Returns the sockets,
/// the eyes first, and the eyeball for the left eye socket, if any.
#[allow(clippy::too_many_arguments)]
fn check_head(
    head: &RawHead,
    raw: &RawCharacter,
    part_raw: &[usize],
    parts: &[Part],
    part_ids: &HashMap<&str, usize>,
    mirror_of: &[usize],
    joints: &[Joint],
    joint_index: &HashMap<String, usize>,
    material_names: &[&str],
    used_materials: &mut [bool],
    errs: &mut Vec<Diagnostic>,
) -> (Vec<Socket>, Option<Eyeball>, Option<Jaw>) {
    match head.mode {
        FaceMode::Sockets => {}
        FaceMode::Decal => {
            errs.push(not_built("head.mode".to_string(), "mode = \"decal\""));
            return (Vec::new(), None, None);
        }
        FaceMode::None => {
            if head.eyes.is_some() || head.mouth.is_some() {
                errs.push(Diagnostic::new(
                    "bad_value",
                    "head.mode",
                    "mode = \"none\" has no face, but eyes or a mouth are given",
                    "remove eyes and mouth, or use mode = \"sockets\"",
                ));
            }
            return (Vec::new(), None, None);
        }
    }
    let host = parts.iter().position(|q| q.id == head.part);
    let sweep_ids = || list_ids(parts.iter().filter(|q| q.is_sweep()).map(|q| q.id.as_str()));
    let problem = match host {
        None if part_ids.contains_key(head.part.as_str()) => return (Vec::new(), None, None),
        None => Some(Diagnostic::new(
            "unknown_ref",
            "head.part",
            format!("no part named `{}`", head.part),
            format!("cut the face into a sweep: {}", sweep_ids()),
        )),
        Some(h) if !parts[h].is_sweep() => Some(Diagnostic::new(
            "bad_value",
            "head.part",
            format!("`{}` is not a sweep; faces are cut into sweeps", head.part),
            format!("cut the face into a sweep: {}", sweep_ids()),
        )),
        Some(h) if !sound_sweep(&parts[h]) => return (Vec::new(), None, None),
        Some(h) if raw.parts[part_raw[h]].join.is_some() => Some(Diagnostic::new(
            "not_supported",
            "head.part",
            format!("`{}` joins another part; sockets in a joined sweep are not built yet", head.part),
            "cut the face into a sweep that is a mesh of its own or that others join",
        )),
        Some(h) if parts[h].mirror => Some(Diagnostic::new(
            "bad_value",
            "head.part",
            format!("`{}` is mirrored, so it would get two faces", head.part),
            "cut the face into a part on the centre line",
        )),
        Some(h) if !matches!(parts[h].sections[0].poly, Poly::Oval(n) if n >= SOCKET_HOST_MIN_SIDES && n % 2 == 0) => {
            Some(Diagnostic::new(
                "bad_value",
                "head.part",
                format!(
                    "`{}` has `{}` sections; sockets are cut into ovals of at least {SOCKET_HOST_MIN_SIDES} corners, an even number",
                    head.part,
                    parts[h].sections[0].poly.name()
                ),
                format!("give `{}` sections like oval_16", head.part),
            ))
        }
        Some(_) => None,
    };
    if let Some(d) = problem {
        errs.push(d);
        return (Vec::new(), None, None);
    }
    let h = host.expect("checked above");
    let hp = &parts[h];
    let (first, last) = (hp.sections[0].t, hp.sections[hp.sections.len() - 1].t);
    let mut material = |path: String, name: &str, errs: &mut Vec<Diagnostic>| match material_names.iter().position(|n| *n == name)
    {
        Some(mi) => {
            used_materials[mi] = true;
            Some(mi)
        }
        None => {
            errs.push(Diagnostic::new(
                "unknown_ref",
                path,
                format!("no material named `{name}`"),
                format!("add [materials.{name}] or use one of: {}", list_ids(material_names.iter().copied())),
            ));
            None
        }
    };
    let place = |path: &str, t: f64, angle: f64, errs: &mut Vec<Diagnostic>| {
        let mut ok = true;
        if !(t.is_finite() && t > first && t < last) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{path}.t"),
                format!("{t} is not inside `{}`, whose sections run from t = {first} to {last}", head.part),
                format!("use a t between {first} and {last}"),
            ));
            ok = false;
        }
        if !angle.is_finite() {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{path}.angle"),
                "angle is not a finite number",
                "use degrees round the head's spine: 0 is the character's left, 90 up, or forward on an upright head",
            ));
            ok = false;
        }
        ok
    };
    let positive = |path: String, v: f64, fix: &str, errs: &mut Vec<Diagnostic>| {
        let ok = v.is_finite() && v > 0.0;
        if !ok {
            errs.push(Diagnostic::new("bad_value", path, format!("{v} is not a positive size"), fix));
        }
        ok
    };

    let mut sockets = Vec::new();
    let mut eyeball = None;
    let mut jaw = None;
    if let Some(e) = &head.eyes {
        let mut ok = place("head.eyes", e.t, e.angle, errs);
        ok &= positive("head.eyes.radius".to_string(), e.radius, "use the socket opening's radius in metres, e.g. radius = 0.03", errs);
        ok &= positive("head.eyes.depth".to_string(), e.depth, "use how far the socket goes in, in metres, e.g. depth = 0.04", errs);
        let lining = material("head.eyes.material".to_string(), &e.material, errs);
        let ball = e.eyeball.as_ref().and_then(|b| {
            let m = material("head.eyes.eyeball.material".to_string(), &b.material, errs);
            if !(b.size.is_finite() && b.size > 0.0 && b.size <= MAX_EYEBALL_SIZE) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    "head.eyes.eyeball.size",
                    format!("{} is outside 0 to {MAX_EYEBALL_SIZE}", b.size),
                    "use the eyeball's radius against the socket's, e.g. size = 0.8",
                ));
                return None;
            }
            let mut ring = |what: &str, r: &Option<RawIris>, default: f64, max: f64, errs: &mut Vec<Diagnostic>| {
                let r = r.as_ref()?;
                let m = material(format!("head.eyes.eyeball.{what}.material"), &r.material, errs);
                let size = r.size.unwrap_or(default);
                if !(size.is_finite() && size > 0.0 && size <= max) {
                    errs.push(Diagnostic::new(
                        "bad_value",
                        format!("head.eyes.eyeball.{what}.size"),
                        format!("{size} is outside 0 to {max}"),
                        format!("use the {what}'s radius against the {}'s, e.g. size = {default}", if what == "iris" { "eyeball" } else { "iris" }),
                    ));
                    return None;
                }
                m.map(|m| (m, size))
            };
            let iris = ring("iris", &b.iris, DEFAULT_IRIS, MAX_IRIS, errs);
            let pupil = ring("pupil", &b.pupil, DEFAULT_PUPIL, MAX_PUPIL, errs);
            if b.pupil.is_some() && b.iris.is_none() {
                errs.push(Diagnostic::new(
                    "missing_field",
                    "head.eyes.eyeball.iris",
                    "a pupil sits in an iris, but the eyeball has none",
                    "add iris = { material = \"iris\" }, or remove pupil",
                ));
                return None;
            }
            if let Some(bulge) = b.bulge
                && !(bulge.is_finite() && (0.0..=MAX_BULGE).contains(&bulge))
            {
                errs.push(Diagnostic::new(
                    "bad_value",
                    "head.eyes.eyeball.bulge",
                    format!("{bulge} is outside 0 to {MAX_BULGE}"),
                    "use how much of the eyeball's radius stands out of the head, e.g. bulge = 0.4",
                ));
                return None;
            }
            m.map(|material| Eyeball {
                material,
                size: b.size,
                iris,
                pupil,
                bulge: b.bulge,
            })
        });
        if !on_centre(hp, mirror_of) {
            errs.push(Diagnostic::new(
                "bad_value",
                "head.eyes",
                format!("`{}` is off the centre line, so the eyes cannot be mirrored across it", head.part),
                "cut the face into a part on the centre line",
            ));
            ok = false;
        }
        if ok {
            let spine = crate::geometry::Spine::new(&hp.spine);
            let phi = crate::geometry::phi_of(hp, &spine, e.t, e.angle);
            let at = crate::geometry::surface_at(hp, &spine, e.t, phi);
            if at.x <= SIDE_EPS {
                errs.push(Diagnostic::new(
                    "bad_value",
                    "head.eyes.angle",
                    format!("at angle {} the eye sits at x = {:.3}; give the left eye (+X), and its mirror is made", e.angle, at.x),
                    "use an angle between -90 and 90 for the left eye, e.g. 60 on an upright head",
                ));
                ok = false;
            }
            if let Some(Eyeball { size, bulge, .. }) = ball {
                if let (Some(_), true) = (bulge, e.lids.is_some()) {
                    errs.push(Diagnostic::new(
                        "bad_value",
                        "head.eyes.eyeball.bulge",
                        "lids wrap an eyeball set into its socket, so a bulging eyeball takes no lids",
                        "remove bulge or lids",
                    ));
                    ok = false;
                }
                let reach = match (e.lids.is_some(), bulge) {
                    (true, _) => e.radius * size * (crate::face::LID_EYE_SET + 1.0),
                    (false, Some(b)) => e.radius * size * (2.0 - b),
                    (false, None) => e.radius * (EYE_RECESS + 2.0 * size),
                };
                if reach > EYE_CLEARANCE * e.depth {
                    errs.push(Diagnostic::new(
                        "bad_value",
                        "head.eyes.depth",
                        format!(
                            "the eyeball reaches {reach:.4} m in, but the socket is only {} m deep",
                            e.depth
                        ),
                        format!(
                            "use depth = {:.4} or more, or a smaller eyeball size",
                            (reach / EYE_CLEARANCE * 1e4).ceil() / 1e4
                        ),
                    ));
                    ok = false;
                }
            }
        }
        let lids = match (&e.lids, ball) {
            (None, _) => None,
            (Some(_), None) if e.eyeball.is_none() => {
                errs.push(Diagnostic::new(
                    "missing_field",
                    "head.eyes.eyeball",
                    "lids wrap an eyeball, but the eyes have none",
                    "add eyeball = { material = \"eye\" }, or remove lids",
                ));
                ok = false;
                None
            }
            (Some(_), None) => None,
            (Some(l), Some(Eyeball { size, .. })) => {
                if !(l.open.is_finite() && (MIN_LIDS_OPEN..=1.0).contains(&l.open)) {
                    errs.push(Diagnostic::new(
                        "bad_value",
                        "head.eyes.lids.open",
                        format!("{} is outside {MIN_LIDS_OPEN} to 1", l.open),
                        "use how far open the lids are at rest, 1 wide open, e.g. open = 0.85",
                    ));
                    ok = false;
                }
                Some(Lids {
                    open: l.open,
                    size,
                    joints: [0, 0],
                })
            }
        };
        if let (true, Some(m)) = (ok, lining) {
            sockets.push(Socket {
                path: "head.eyes".to_string(),
                host: h,
                t: e.t,
                angle_deg: e.angle,
                half: [e.radius, e.radius],
                depth: e.depth,
                material: m,
                mirror: true,
                lids,
                lips: None,
                bulge: ball.and_then(|b| b.bulge),
            });
            eyeball = ball;
        }
    }
    if let Some(m) = &head.mouth {
        let mut ok = place("head.mouth", m.t, m.angle, errs);
        if !m.size.iter().all(|v| v.is_finite() && *v > 0.0) {
            errs.push(Diagnostic::new(
                "bad_value",
                "head.mouth.size",
                format!("[{}, {}] is not two positive half-sizes", m.size[0], m.size[1]),
                "use the mouth's half-width round the head and half-height along it in metres, e.g. size = [0.06, 0.015]",
            ));
            ok = false;
        }
        ok &= positive("head.mouth.depth".to_string(), m.depth, "use how far the mouth goes in, in metres, e.g. depth = 0.03", errs);
        let lining = material("head.mouth.material".to_string(), &m.material, errs);
        let lips = m.lips.as_ref().map(|l| {
            if !(l.thickness.is_finite() && l.thickness > 0.0 && l.thickness <= m.size[1].abs() * MAX_LIP_THICKNESS) {
                errs.push(Diagnostic::new(
                    "bad_value",
                    "head.mouth.lips.thickness",
                    format!(
                        "{} is outside 0 to {MAX_LIP_THICKNESS} times the mouth's half-height ({})",
                        l.thickness, m.size[1]
                    ),
                    "use how far the lips stand out from the face in metres, e.g. thickness = 0.005",
                ));
                ok = false;
            }
            let material = l.material.as_ref().and_then(|name| material("head.mouth.lips.material".to_string(), name, errs));
            Lips {
                thickness: l.thickness,
                material,
            }
        });
        let jaw_joint = m.jaw.as_ref().and_then(|id| {
            let parent_ids = || list_ids(hp.joints.iter().map(|&j| joints[j].id.as_str()));
            match joint_index.get(id.as_str()) {
                None => {
                    errs.push(Diagnostic::new(
                        "unknown_ref",
                        "head.mouth.jaw",
                        format!("no joint named `{id}`"),
                        format!("add a jaw joint whose parent is one of `{}`'s joints: {}", head.part, parent_ids()),
                    ));
                    None
                }
                Some(&j) if !joints[j].parent.is_some_and(|q| hp.joints.contains(&q)) => {
                    errs.push(Diagnostic::new(
                        "bad_value",
                        "head.mouth.jaw",
                        format!("`{id}` does not hang from `{}`, so it cannot open its mouth", head.part),
                        format!("set parent to one of `{}`'s joints: {}", head.part, parent_ids()),
                    ));
                    None
                }
                Some(&j) => Some(j),
            }
        });
        if let (true, Some(mi)) = (ok, lining) {
            if let Some(joint) = jaw_joint {
                jaw = Some(Jaw { joint, socket: sockets.len() });
            }
            sockets.push(Socket {
                path: "head.mouth".to_string(),
                host: h,
                t: m.t,
                angle_deg: m.angle,
                half: m.size,
                depth: m.depth,
                material: mi,
                mirror: false,
                lids: None,
                lips,
                bulge: None,
            });
        }
    }
    (sockets, eyeball, jaw)
}

/// The left eyeball for the eye socket `socket`: a sphere of `size` times
/// the socket's radius, its front [`EYE_RECESS`] of that radius in from the
/// opening, rigid on the bone that carries the host there. Its mirror is
/// made like any mirrored part's.
///
/// With `cap = Some((a, rise))` it is instead a sphere that pokes through
/// the eyeball's front: where they meet is a circle `a` of the eyeball's
/// radius across, and it stands `rise` of that radius out past the front.
fn eyeball_part(id: String, host: &Part, socket: &Socket, material: usize, size: f64, cap: Option<(f64, f64)>) -> Part {
    let spine = crate::geometry::Spine::new(&host.spine);
    let phi = crate::geometry::phi_of(host, &spine, socket.t, socket.angle_deg);
    let at = crate::geometry::surface_at(host, &spine, socket.t, phi);
    let n = crate::geometry::surface_normal(host, &spine, socket.t, phi);
    let (centre, r) = match socket.lids {
        Some(l) => {
            let lay = crate::face::eye_layout(host, socket, l.size, l.open);
            (lay.centre, lay.radius)
        }
        None => {
            let r = size * socket.half[0];
            (at - n * socket.eye_set(r), r)
        }
    };
    let bone = crate::hub::host_bone(host, spine.distances(), socket.t * spine.total());
    let forward = match socket.lids {
        Some(l) => crate::face::eye_layout(host, socket, l.size, l.open).forward,
        None => n,
    };
    let (centre, r) = match cap {
        None => (centre, r),
        Some((a, rise)) => {
            // Spheres of radius 1 (the eyeball) and rho, d apart along the
            // way out, meet in a circle of radius a at z = sqrt(1 - a^2); the
            // small one's front is 1 + rise out.
            let z = (1.0 - a * a).sqrt();
            let d = (2.0 * rise + rise * rise) / (2.0 * (1.0 + rise - z));
            (centre + forward * (d * r), (1.0 + rise - d) * r)
        }
    };
    // An iris or pupil shows only its front: fewer corners serve.
    let sides = if cap.is_some() { 8 } else { 12 };
    let (spine_pts, sections) = crate::geometry::ball_with(centre, -forward, r, sides);
    Part {
        id,
        joints: vec![bone],
        bones: vec![bone],
        spine: spine_pts,
        sections,
        corner_crease: 0.0,
        sheet: None,
        shell: None,
        material,
        bind: BindMode::Rigid,
        mirror: true,
        join: None,
        join_at: JoinAt::Side,
        end: End::Cap,
        hand_bones: Vec::new(),
        auto: false,
        thin: None,
        rings: Vec::new(),
        across: None,
        strap: None,
        cloth: None,
        plume: None,
        zones: Vec::new(),
    }
}

/// The ids of a mitten's joints on hand joint `id`: `hand_l` gives
/// `hand_fingers_l` and `hand_thumb_l`, so mirroring still swaps the side.
fn mitten_ids(id: &str) -> [String; 2] {
    ["fingers", "thumb"].map(|what| match mirror_side(id) {
        Some(_) => format!("{}_{what}{}", &id[..id.len() - 2], &id[id.len() - 2..]),
        None => format!("{id}_{what}"),
    })
}

/// The ids of a hand's joints on hand joint `id`, by share channel: the
/// thumb's three, then each finger's, knuckle out. `hand_l` gives
/// `hand_thumb1_l` to `hand_pinky3_l`, so mirroring still swaps the side.
fn hand_ids(id: &str, fingers: usize) -> Vec<String> {
    let names = std::iter::once("thumb").chain(crate::hand::FINGER_NAMES[fingers - 2].iter().copied());
    names
        .flat_map(|what| (1..=3).map(move |k| format!("{what}{k}")))
        .map(|what| match mirror_side(id) {
            Some(_) => format!("{}_{what}{}", &id[..id.len() - 2], &id[id.len() - 2..]),
            None => format!("{id}_{what}"),
        })
        .collect()
}

/// Adds the joints of each mitten (fingers and thumb, on the sweep's end
/// joint) and each hand (three per finger and three for the thumb, each on
/// the one before), and their mirror images for a mirrored sweep.
#[allow(clippy::too_many_arguments)]
fn add_mitten_bones(
    parts: &mut [Part],
    part_raw: &[usize],
    joints: &mut Vec<Joint>,
    joint_index: &mut HashMap<String, usize>,
    mirror_of: &mut Vec<usize>,
    orphans: &mut Vec<bool>,
    springs: &mut Vec<Option<Spring>>,
    grips: &mut Vec<Grip>,
    errs: &mut Vec<Diagnostic>,
) {
    for (pi, part) in parts.iter_mut().enumerate() {
        if !matches!(part.end, End::Mitten(_) | End::Hand(_)) {
            continue;
        }
        if !sound_sweep(part) || (part.sections[part.sections.len() - 1].t - 1.0).abs() > 1e-9 {
            continue;
        }
        let hand = *part.joints.last().expect("a sound sweep has joints");
        let spine = crate::geometry::Spine::new(&part.spine);
        let wrist = part.sections[part.sections.len() - 1].scale;
        // Each new joint: id, position, parent (an index into the new
        // joints, or `None` for the hand), and the axis it closes about.
        let (ids, worlds, parents, axes): (Vec<String>, Vec<DVec3>, Vec<Option<usize>>, Vec<DVec3>) = match part.end {
            End::Mitten(m) => {
                let lay = crate::ends::mitten_layout(&spine, 1.0, part.sections[0].poly.sides(), &m, wrist);
                (
                    mitten_ids(&joints[hand].id).to_vec(),
                    vec![lay.knuckle, lay.thumb_root],
                    vec![None, None],
                    crate::ends::grip_axes(&lay).to_vec(),
                )
            }
            End::Hand(h) => {
                let lay = crate::hand::hand_layout(&spine, 1.0, &h, wrist);
                let worlds = crate::hand::joint_positions(&lay);
                let parents = (0..worlds.len()).map(|k| (k % 3 != 0).then(|| k - 1)).collect();
                (hand_ids(&joints[hand].id, h.fingers), worlds, parents, crate::hand::grip_axes(&lay))
            }
            _ => unreachable!("filtered"),
        };
        let what = if matches!(part.end, End::Hand(_)) { "hand" } else { "mitten" };
        if let Some(id) = ids.iter().find(|id| joint_index.contains_key(*id)) {
            let i = part_raw[pi];
            errs.push(Diagnostic::new(
                "duplicate_id",
                format!("parts[{i}].{what}"),
                format!("the {what} makes joint `{id}`, which is already declared"),
                format!("rename joint `{id}`; the {what} makes it"),
            ));
            continue;
        }
        let mut made: Vec<usize> = Vec::with_capacity(ids.len());
        for (k, id) in ids.iter().enumerate() {
            let parent = parents[k].map_or(hand, |p| made[p]);
            let index = joints.len();
            joints.push(Joint {
                id: id.clone(),
                parent: Some(parent),
                local: worlds[k] - joints[parent].world,
                world: worlds[k],
            });
            joint_index.insert(id.clone(), index);
            mirror_of.push(index);
            orphans.push(false);
            springs.push(None);
            grips.push(Grip { joint: index, axis: axes[k] });
            made.push(index);
        }
        let other = mirror_of[hand];
        if part.mirror && other != hand {
            let ids = match part.end {
                End::Hand(h) => hand_ids(&joints[other].id, h.fingers),
                _ => mitten_ids(&joints[other].id).to_vec(),
            };
            let mut copies: Vec<usize> = Vec::with_capacity(ids.len());
            for (k, id) in ids.iter().enumerate() {
                let parent = parents[k].map_or(other, |p| copies[p]);
                let w = joints[made[k]].world;
                let world = DVec3::new(-w.x, w.y, w.z);
                let index = joints.len();
                joints.push(Joint {
                    id: id.clone(),
                    parent: Some(parent),
                    local: world - joints[parent].world,
                    world,
                });
                joint_index.insert(id.clone(), index);
                mirror_of.push(made[k]);
                mirror_of[made[k]] = index;
                orphans.push(false);
                springs.push(None);
                // A turn's axis, mirrored across x = 0, keeps x and flips the
                // rest, so the mirrored hand closes the same way.
                let a = axes[k];
                grips.push(Grip {
                    joint: index,
                    axis: DVec3::new(a.x, -a.y, -a.z),
                });
                copies.push(index);
            }
        }
        part.hand_bones = made;
    }
}

pub(crate) fn fmt_point(v: DVec3) -> String {
    let n = |x: f64| {
        let s = format!("{x:.3}");
        let s = s.trim_end_matches('0').trim_end_matches('.');
        if s == "-0" { "0".to_string() } else { s.to_string() }
    };
    format!("[{}, {}, {}]", n(v.x), n(v.y), n(v.z))
}

/// Pose targets: checks each, then turns limbs to reach them, parents
/// first. Returns every joint's local rotation and the targets solved.
fn check_pose(
    rp: &RawPose,
    joints: &[Joint],
    joint_index: &HashMap<String, usize>,
    orphans: &[bool],
    mirror_of: &[usize],
    errs: &mut Vec<Diagnostic>,
) -> (Vec<DQuat>, Vec<(usize, DVec3)>) {
    let mut local = vec![DQuat::IDENTITY; joints.len()];
    let flip = |v: DVec3| DVec3::new(-v.x, v.y, v.z);
    let joint_ids: Vec<&str> = joints.iter().skip(1).map(|j| j.id.as_str()).collect();

    // (path, end joint, target, pole, mirrored, index in the file)
    let mut wanted: Vec<(String, usize, DVec3, Option<DVec3>, bool, usize)> = Vec::new();
    for (k, t) in rp.targets.iter().enumerate() {
        let p = format!("pose.targets[{k}]");
        let mut ok = true;
        let end = match joint_index.get(t.joint.as_str()) {
            Some(&j) if j != 0 && orphans[j] => {
                // Its parent is already reported as wrong.
                ok = false;
                None
            }
            Some(&j) if j != 0 => Some(j),
            _ => {
                errs.push(Diagnostic::new(
                    "unknown_ref",
                    format!("{p}.joint"),
                    format!("no joint named `{}`", t.joint),
                    format!("use a declared joint: {}", list_ids(joint_ids.iter().copied())),
                ));
                ok = false;
                None
            }
        };
        if let Some(e) = end {
            let mid = joints[e].parent.filter(|&m| m != 0);
            let top = mid.and_then(|m| joints[m].parent).filter(|&g| g != 0);
            match (mid, top) {
                (Some(m), Some(_)) => {
                    for j in [m, e] {
                        if joints[j].local.length() < 1e-9 {
                            errs.push(Diagnostic::new(
                                "bad_value",
                                format!("{p}.joint"),
                                format!("`{}` sits on its parent, so the limb has a bone of no length", joints[j].id),
                                format!("give `{}` a non-zero pos", joints[j].id),
                            ));
                            ok = false;
                        }
                    }
                }
                _ => {
                    errs.push(Diagnostic::new(
                        "bad_value",
                        format!("{p}.joint"),
                        format!(
                            "`{}` needs two bones above it to bend: a parent and a grandparent, neither of them root",
                            t.joint
                        ),
                        "target the end of a limb, such as a hand under an elbow under a shoulder",
                    ));
                    ok = false;
                }
            }
            if t.mirror_x && mirror_of[e] == e {
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.mirror_x"),
                    format!("`{}` has no mirror image", t.joint),
                    "remove mirror_x, or target a joint made with mirror_x in the skeleton",
                ));
                ok = false;
            }
        }
        if !t.pos.iter().all(|v| v.is_finite()) {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.pos"),
                "position has a value that is not a finite number",
                "use three numbers in metres, in world space, e.g. [0.1, 0.0, 0.05]",
            ));
            ok = false;
        }
        let pole = t.pole.map(DVec3::from_array);
        if let Some(v) = pole
            && !(v.is_finite() && v.length() > 1e-9)
        {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.pole"),
                "pole must be a direction: three finite numbers, not all 0",
                "use the way the middle joint should point, e.g. [0, 0, 1] for forward",
            ));
            ok = false;
        }
        if let (true, Some(e)) = (ok, end) {
            let pos = DVec3::from_array(t.pos);
            wanted.push((p.clone(), e, pos, pole, false, k));
            if t.mirror_x {
                wanted.push((p, mirror_of[e], flip(pos), pole.map(flip), true, k));
            }
        }
    }

    // Each limb is posed once: no two targets may turn the same joint.
    let limb = |e: usize| {
        let m = joints[e].parent.expect("checked");
        [joints[m].parent.expect("checked"), m, e]
    };
    let mut clash = false;
    for b in 0..wanted.len() {
        for a in 0..b {
            if let Some(&shared) = limb(wanted[b].1).iter().find(|j| limb(wanted[a].1).contains(j)) {
                let (pa, pb) = (&wanted[a].0, &wanted[b].0);
                let problem = if pa == pb {
                    format!(
                        "`{}` and its mirror `{}` both turn `{}`",
                        joints[wanted[a].1].id, joints[wanted[b].1].id, joints[shared].id
                    )
                } else {
                    format!("this limb and the one in {pa} both turn `{}`", joints[shared].id)
                };
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{pb}.joint"),
                    problem,
                    "pose each limb once: target joints whose two bones above do not overlap",
                ));
                clash = true;
            }
        }
    }
    if clash || wanted.is_empty() {
        return (local, Vec::new());
    }

    // Parents first, so a limb further down starts from where its parents put it.
    let depth = |mut j: usize| {
        let mut d = 0;
        while let Some(p) = joints[j].parent {
            j = p;
            d += 1;
        }
        d
    };
    wanted.sort_by_key(|w| depth(limb(w.1)[0]));
    let mut solved = Vec::new();
    // Reported in file order, though solved parents first.
    let mut misses: Vec<(usize, Diagnostic)> = Vec::new();
    for (p, end, target, pole, mirrored, k) in wanted {
        let errs = &mut Misses(&mut misses, k);
        let [top, mid, _] = limb(end);
        let (end_id, top_id, mid_id) = (&joints[end].id, &joints[top].id, &joints[mid].id);
        let side = if mirrored { format!(" (the mirror of this target, for `{end_id}`)") } else { String::new() };
        match crate::pose::reach(joints, &mut local, end, target, pole) {
            Ok(()) => solved.push((end, target)),
            Err(crate::pose::Miss::OutOfReach { distance, min, max, root }) => {
                let dir = if distance > 1e-9 {
                    (target - root) / distance
                } else {
                    (joints[end].world - joints[top].world).normalize()
                };
                let fit = root + dir * distance.clamp(min + 0.02 * (max - min), 0.98 * max);
                let fit = if mirrored { flip(fit) } else { fit };
                errs.push(Diagnostic::new(
                    "bad_value",
                    format!("{p}.pos"),
                    format!(
                        "`{end_id}` reaches {min:.3} to {max:.3} m from `{top_id}` at {}, but the target{side} is {distance:.3} m away",
                        fmt_point(root)
                    ),
                    format!("move pos within reach, e.g. pos = {}", fmt_point(fit)),
                ));
            }
            Err(crate::pose::Miss::NoBendDirection) => errs.push(Diagnostic::new(
                "missing_field",
                format!("{p}.pole"),
                format!("the limb from `{top_id}` to `{end_id}` is straight, so it could bend any way"),
                format!("add pole = [x, y, z], the way `{mid_id}` should point, e.g. [0, 0, 1] for forward"),
            )),
            Err(crate::pose::Miss::PoleAlongLimb) => errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.pole"),
                format!("the pole points along the line from `{top_id}` to the target{side}, so it gives no bend direction"),
                format!("point it across the limb, the way `{mid_id}` should bend, e.g. [0, 0, 1] for forward"),
            )),
        }
    }
    misses.sort_by_key(|m| m.0);
    errs.extend(misses.into_iter().map(|m| m.1));
    (local, solved)
}

/// Collects a pose target's problems with its index in the file.
struct Misses<'a>(&'a mut Vec<(usize, Diagnostic)>, usize);

impl Misses<'_> {
    fn push(&mut self, d: Diagnostic) {
        self.0.push((self.1, d));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = r##"
[meta]
name = "blob"
target_height_m = 0.5
tri_budget = 5000

[[skeleton.joints]]
id = "body"
parent = "root"
pos = [0, 0, 0]

[[skeleton.joints]]
id = "top"
parent = "body"
pos = [0, 0.5, 0]

[[parts]]
id = "body"
kind = "sweep"
joints = ["body", "top"]
bind = "rigid"
material = "goo"
sections = [
  { t = 0.0, poly = "oval_8", scale = [0.2, 0.2] },
  { t = 1.0, poly = "oval_8", scale = [0.05, 0.05] },
]

[materials.goo]
base = "#6FA36B"
"##;

    fn errors(src: &str) -> Vec<Diagnostic> {
        parse(src).expect_err("expected errors")
    }

    #[test]
    fn shape_marks_are_checked_with_fixes() {
        let src = GOOD
            .replace(
                r#"  { t = 0.0, poly = "oval_8", scale = [0.2, 0.2] },"#,
                r#"  { t = 0.0, poly = "oval_8", scale = [0.2, 0.2], flat = [[90, 0.9]] },"#,
            )
            .replace(
                "material = \"goo\"\nsections",
                "material = \"goo\"\nzones = [{ t = [0.2, 0.6], detail = 2 }]\n\
                 bulges = [{ t = 1.4, angle = 90, size = [0.05, 0.05], height = 0.01 }]\nsections",
            );
        let errs = errors(&src);
        let paths: Vec<&str> = errs.iter().map(|d| d.path.as_str()).collect();
        assert_eq!(paths, ["parts[0].sections[0].flat[0]", "parts[0].zones", "parts[0].bulges[0].t"], "{errs:?}");
        assert!(errs.iter().all(|d| !d.fix.is_empty()));
    }

    #[test]
    fn shape_marks_parse_onto_the_part() {
        let src = GOOD.replace("oval_8", "oval").replace(
            r#"  { t = 0.0, poly = "oval", scale = [0.2, 0.2] },"#,
            r#"  { t = 0.0, poly = "oval", scale = [0.2, 0.2], square = 0.5, flat = [[270, 0.3]], pinch = [[90, 0.2, 30]] },"#,
        );
        let src = src.replace(
            "material = \"goo\"\nsections",
            "material = \"goo\"\nzones = [{ t = [0.2, 0.6], detail = 2 }]\n\
             ridges = [{ points = [[0.3, 60], [0.5, 120]], width = 0.02, height = 0.01, mirror = true }]\nsections",
        );
        let (ch, warnings) = parse(&src).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        let p = &ch.parts[0].sections[0].profile;
        assert_eq!(p.square, 0.5);
        assert!((p.flats[0].0 - 270f64.to_radians()).abs() < 1e-12 && p.flats[0].1 == 0.3);
        assert!((p.pinches[0].0 - 90f64.to_radians()).abs() < 1e-12 && p.pinches[0].1 == 0.2);
        assert!(ch.parts[0].sections[1].profile.is_plain());
        assert_eq!(ch.parts[0].zones, vec![[0.2, 0.6, 2.0]]);
        // A mirrored ridge is two forms.
        assert_eq!(ch.forms.len(), 2);
    }

    #[test]
    fn good_file_parses() {
        let (ch, warnings) = parse(GOOD).unwrap();
        assert!(warnings.is_empty());
        assert_eq!(ch.joints.len(), 3);
        assert_eq!(ch.joints[2].world, DVec3::new(0.0, 0.5, 0.0));
        assert_eq!(ch.parts[0].joints, vec![1, 2]);
        assert_eq!(ch.parts[0].sections[0].poly, Poly::Oval(8));
        assert_eq!(ch.parts[0].spine, vec![DVec3::ZERO, DVec3::new(0.0, 0.5, 0.0)]);
        assert_eq!(ch.materials[0].base_srgb, [0x6F, 0xA3, 0x6B]);
        assert_eq!(ch.subdivisions, 2);
    }

    #[test]
    fn syntax_error_names_line() {
        let e = errors("[meta\nname = 1");
        assert_eq!(e[0].code, "syntax");
        assert!(e[0].path.starts_with("line 1"), "{:?}", e[0]);
    }

    #[test]
    fn unknown_field_has_full_path() {
        let e = errors(&GOOD.replace("base = \"#6FA36B\"", "base = \"#6FA36B\"\ncolour = 1"));
        assert_eq!(e[0].code, "unknown_field");
        assert_eq!(e[0].path, "materials.goo.colour");
        assert!(e[0].fix.contains("`base`"), "{:?}", e[0]);
    }

    #[test]
    fn missing_field_has_full_path() {
        let e = errors(&GOOD.replace("pos = [0, 0.5, 0]", ""));
        assert_eq!(e[0].code, "missing_field");
        assert_eq!(e[0].path, "skeleton.joints[1].pos");
    }

    #[test]
    fn bad_enum_lists_choices() {
        let e = errors(&GOOD.replace("kind = \"sweep\"", "kind = \"blob\""));
        assert_eq!(e[0].path, "parts[0].kind");
        assert!(e[0].fix.contains("`sweep`"), "{:?}", e[0]);
    }

    #[test]
    fn semantic_errors_are_all_reported() {
        let src = GOOD
            .replace("poly = \"oval_8\", scale = [0.05", "poly = \"oval_x\", scale = [0.05")
            .replace("material = \"goo\"", "material = \"slime\"")
            .replace("parent = \"body\"", "parent = \"nope\"");
        let e = errors(&src);
        let paths: Vec<&str> = e.iter().map(|d| d.path.as_str()).collect();
        assert!(paths.contains(&"skeleton.joints[1].parent"), "{paths:?}");
        assert!(paths.contains(&"parts[0].material"), "{paths:?}");
        assert!(paths.contains(&"parts[0].sections[1].poly"), "{paths:?}");
        // The bad parent is reported once, not again as a broken sweep chain.
        assert!(!paths.contains(&"parts[0].joints[1]"), "{paths:?}");
        assert_eq!(e.len(), 3, "{e:?}");
    }

    #[test]
    fn budget_over_the_cap_is_an_error() {
        let e = errors(&GOOD.replace("tri_budget = 5000", "tri_budget = 50001"));
        assert_eq!(e.len(), 1, "{e:?}");
        assert_eq!(e[0].path, "meta.tri_budget");
        assert!(e[0].problem.contains("cap of 50000"), "{e:?}");
        assert!(parse(&GOOD.replace("tri_budget = 5000", "tri_budget = 50000")).is_ok());
    }

    #[test]
    fn planned_sections_are_named() {
        let e = errors(&format!("{GOOD}\n[autopods]\nlegs = 4\n"));
        assert_eq!(e[0].code, "not_supported");
        assert_eq!(e[0].path, "autopods");
    }

    #[test]
    fn palette_colours_names_and_clamp() {
        let (ch, _) = parse(&format!("{GOOD}\n[palette]\nprimary = \"#FFFFFF\"\n").replace("base = \"#6FA36B\"", "base = \"primary\"")).unwrap();
        // White is held to the default clamp's brightest value.
        let top = (DEFAULT_CLAMP[1] * 255.0).round() as u8;
        assert_eq!(ch.materials[0].base_srgb, [top, top, top]);
        assert_eq!(ch.shading.map(|s| s.crevices), Some(DEFAULT_CREVICES));
        let e = errors(&GOOD.replace("base = \"#6FA36B\"", "base = \"primary\""));
        assert_eq!(e[0].path, "materials.goo.base", "{e:?}");
        let e = errors(&format!("{GOOD}\n[palette]\ngradient = [1.0, 0.5]\n"));
        assert_eq!(e[0].path, "palette.gradient", "{e:?}");
        assert_eq!(clamp_value([10, 20, 40], [0.5, 1.0]), [32, 64, 128]);
    }

    #[test]
    fn bind_modes() {
        let (ch, _) = parse(&GOOD.replace("bind = \"rigid\"", "bind = \"chain\"")).unwrap();
        assert_eq!(ch.parts[0].bind, BindMode::Chain);
        let (ch, _) = parse(&GOOD.replace("bind = \"rigid\"", "bind = \"smooth\"")).unwrap();
        assert_eq!(ch.parts[0].bind, BindMode::Smooth);
    }

    #[test]
    fn bands_pattern_parses() {
        let src = format!(
            "{GOOD}pattern = {{ kind = \"bands\", color = \"#D2B356\", count = 12, width = 0.3 }}\n"
        );
        let (ch, _) = parse(&src).unwrap();
        assert_eq!(
            ch.materials[0].pattern,
            Some(Pattern::Bands {
                color_srgb: [0xD2, 0xB3, 0x56],
                count: 12,
                width: 0.3
            })
        );
    }

    #[test]
    fn bad_pattern_values_are_all_reported() {
        let src = format!(
            "{GOOD}pattern = {{ kind = \"bands\", color = \"gold\", count = 0, width = 1.0 }}\n"
        );
        let e = errors(&src);
        let paths: Vec<&str> = e.iter().map(|d| d.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "materials.goo.pattern.color",
                "materials.goo.pattern.count",
                "materials.goo.pattern.width"
            ]
        );
        let e = errors(&format!(
            "{GOOD}pattern = {{ kind = \"spots\", color = \"#FFFFFF\", count = 1, width = 0.5 }}\n"
        ));
        assert_eq!(e[0].code, "bad_value");
        assert!(e[0].fix.contains("bands"), "{:?}", e[0]);
    }

    /// GOOD plus a mirrored side joint with a child.
    fn with_side_joints(extra: &str) -> String {
        GOOD.replace(
            "[[parts]]",
            &format!(
                "[[skeleton.joints]]\nid = \"arm_l\"\nparent = \"body\"\npos = [0.2, 0.3, 0]\nmirror_x = true\n{extra}\n\
                 [[skeleton.joints]]\nid = \"hand_l\"\nparent = \"arm_l\"\npos = [0.1, 0, 0]\n\n[[parts]]"
            ),
        )
    }

    #[test]
    fn mirrored_joints_get_copies_with_their_children() {
        let (ch, _) = parse(&with_side_joints("")).unwrap();
        let ids: Vec<&str> = ch.joints.iter().map(|j| j.id.as_str()).collect();
        assert_eq!(ids, ["root", "body", "top", "arm_l", "arm_r", "hand_l", "hand_r"]);
        assert_eq!(ch.joints[4].world, DVec3::new(-0.2, 0.3, 0.0));
        assert!(ch.joints[6].world.distance(DVec3::new(-0.3, 0.3, 0.0)) < 1e-12);
        // Exactly mirrored.
        assert_eq!(ch.joints[6].world.x, -ch.joints[5].world.x);
        // Each copy hangs from its parent's mirror.
        assert_eq!(ch.joints[4].parent, Some(1));
        assert_eq!(ch.joints[6].parent, Some(4));
        assert_eq!(ch.mirror_of, [0, 1, 2, 4, 3, 6, 5]);
    }

    #[test]
    fn mirror_names_and_sides_are_checked() {
        let e = errors(&with_side_joints("").replace("\"hand_l\"", "\"hand\""));
        assert_eq!((e[0].code, e[0].path.as_str()), ("bad_value", "skeleton.joints[3].id"));
        assert!(e[0].problem.contains("mirrored with its parent"), "{e:?}");

        let e = errors(&with_side_joints("").replace("pos = [0.2, 0.3, 0]", "pos = [-0.2, 0.3, 0]"));
        assert_eq!(e[0].path, "skeleton.joints[2].pos");

        let e = errors(&with_side_joints("").replacen(
            "[[parts]]",
            "[[skeleton.joints]]\nid = \"arm_r\"\nparent = \"body\"\npos = [-0.2, 0.3, 0]\n\n[[parts]]",
            1,
        ));
        assert_eq!(e[0].code, "duplicate_id", "{e:?}");
        assert!(e[0].problem.contains("made by mirroring `arm_l`"), "{e:?}");

        let e = errors(&with_side_joints("").replace("parent = \"arm_l\"", "parent = \"arm_r\""));
        assert_eq!(e[0].path, "skeleton.joints[3].parent", "{e:?}");
    }

    const FIN: &str = r#"
[[parts]]
id = "fin_l"
kind = "sheet_membrane"
attach = { part = "body", angle = 0 }
bind = "chain"
material = "goo"
mirror_x = true
solidify = { thickness = 0.004 }
rays = [
  { from = [0.3, 0.1], to = [0.4, 0.3] },
  { from = [0.5, 0.1], to = [0.6, 0.3] },
]
"#;

    /// GOOD with its body bound as a chain, so chain sheets can follow it.
    fn chain_body() -> String {
        GOOD.replace("bind = \"rigid\"", "bind = \"chain\"")
    }

    #[test]
    fn sheet_attaches_to_its_host() {
        let (ch, _) = parse(&format!("{}{FIN}", chain_body())).unwrap();
        let fin = &ch.parts[1];
        let sheet = fin.sheet.as_ref().unwrap();
        assert_eq!(sheet.host, 0);
        assert!(fin.mirror);
        // A chain-bound sheet follows its host's joints.
        assert_eq!(fin.joints, ch.parts[0].joints);
        assert_eq!(sheet.rays[1][1], DVec2::new(0.6, 0.3));
    }

    #[test]
    fn sheet_problems_are_reported() {
        let paths = |src: String| -> Vec<String> { errors(&src).into_iter().map(|d| d.path).collect() };
        let fin = |from: &str, to: &str| format!("{}{}", chain_body(), FIN.replace(from, to));

        assert_eq!(paths(fin("attach = { part = \"body\", angle = 0 }\n", "")), ["parts[1].attach"]);
        assert_eq!(paths(fin("solidify = { thickness = 0.004 }\n", "")), ["parts[1].solidify"]);
        assert_eq!(paths(fin("part = \"body\"", "part = \"bod\"")), ["parts[1].attach.part"]);
        // The first ray starts outside the body (its radius there is about 0.13 m).
        assert_eq!(paths(fin("from = [0.3, 0.1]", "from = [0.3, 0.2]")), ["parts[1].rays[0].from"]);
        // Crossing rays.
        assert_eq!(paths(fin("to = [0.6, 0.3]", "to = [0.2, 0.3]")), ["parts[1].rays[1]"]);
        assert_eq!(paths(fin("bind = \"chain\"", "bind = \"chain\"\njoints = [\"body\"]")), ["parts[1].joints"]);
        assert_eq!(paths(fin("bind = \"chain\"", "bind = \"rigid\"")), ["parts[1].joints"]);
        // In the centre plane, a mirror would land on the sheet itself.
        assert_eq!(paths(fin("angle = 0", "angle = 90")), ["parts[1].attach.angle"]);
        // The body runs along the centre line.
        assert_eq!(paths(GOOD.replace("id = \"body\"\nkind", "id = \"body_l\"\nmirror_x = true\nkind")), ["parts[0].mirror_x"]);
        // A rigid body has no chain for a chain sheet to follow.
        assert_eq!(paths(format!("{GOOD}{FIN}")), ["parts[1].bind"]);
    }

    #[test]
    fn sweeps_turn_through_a_parent_and_twists_and_springs_parse() {
        let (ch, _) = parse(crate::fixtures::TWIG).unwrap();
        let id = |name: &str| ch.joints.iter().position(|j| j.id == name).unwrap();
        assert_eq!(ch.parts[0].bones, [id("tail"), id("hips"), id("hips")]);
        assert_eq!(ch.parts[1].bones, [id("elbow_l")]);
        // Twist bones come last, on the bone toward the one child.
        let names: Vec<&str> = ch.twists.iter().map(|t| ch.joints[t.joint].id.as_str()).collect();
        assert_eq!(names, ["elbow_twist1_l", "elbow_twist2_l", "elbow_twist1_r", "elbow_twist2_r"]);
        let t = ch.twists[1];
        assert_eq!((t.on, t.driver), (id("elbow_l"), id("wrist_l")));
        assert!((t.share - 2.0 / 3.0).abs() < 1e-12);
        assert!(ch.joints[t.joint].world.distance(DVec3::new(0.3, 0.1, 0.2)) < 1e-12);
        assert_eq!(ch.mirror_of[t.joint], id("elbow_twist2_r"));
        assert!((ch.joints[id("elbow_twist2_r")].world.x + 0.3).abs() < 1e-12);
        // Springs reach down the tail and nowhere else.
        let spring = Some(Spring { stiffness: 0.5, drag: 0.4, gravity: 0.0 });
        assert_eq!((ch.springs[id("tail")], ch.springs[id("tip")]), (spring, spring));
        assert!(ch.springs[id("hips")].is_none() && ch.springs[id("elbow_twist1_l")].is_none());
        assert_eq!(ch.pose.len(), ch.joints.len());
    }

    #[test]
    fn twist_spring_and_path_problems_are_reported() {
        let twig = crate::fixtures::TWIG;
        let errs = |src: String| errors(&src);
        let paths = |src: String| -> Vec<String> { errs(src).into_iter().map(|d| d.path).collect() };
        assert_eq!(paths(twig.replace("twist = 2", "twist = 0")), ["skeleton.joints[4].twist"]);
        // The chest has both elbows below it; the wrist has nothing.
        let e = errs(twig.replace("twist = 2", "").replace("pos = [0, 0, 0.2]", "pos = [0, 0, 0.2]\ntwist = 1"));
        assert_eq!(e[0].path, "skeleton.joints[3].twist");
        assert!(e[0].problem.contains("2 child joints"), "{e:?}");
        let e = errs(twig.replace("twist = 2", "").replace("pos = [0.3, 0, 0]", "pos = [0.3, 0, 0]\ntwist = 1"));
        assert_eq!(e[0].path, "skeleton.joints[5].twist");
        assert!(e[0].fix.contains("`elbow_l`"), "{e:?}");
        assert_eq!(
            paths(twig.replace("pos = [0, 0, -0.2]\n\n[[skeleton.joints]]\nid = \"chest\"", "pos = [0, 0, -0.2]\nspring = {}\n\n[[skeleton.joints]]\nid = \"chest\"")),
            ["skeleton.joints[2].spring"]
        );
        assert_eq!(
            paths(twig.replace("spring = { stiffness = 0.5 }", "spring = { stiffness = 9, drag = 2 }")),
            ["skeleton.joints[1].spring.stiffness", "skeleton.joints[1].spring.drag"]
        );
        // A sweep must walk the skeleton one neighbour at a time, once.
        let e = errs(twig.replace("[\"tip\", \"tail\", \"hips\", \"chest\"]", "[\"tip\", \"hips\", \"chest\"]"));
        assert_eq!(e[0].path, "parts[0].joints[1]");
        assert!(e[0].problem.contains("neither a child nor the parent"), "{e:?}");
        let e = errs(twig.replace("[\"tip\", \"tail\", \"hips\", \"chest\"]", "[\"tip\", \"tail\", \"tip\"]"));
        assert_eq!(e[0].path, "parts[0].joints[2]");
        assert!(e[0].problem.contains("already on the sweep"), "{e:?}");
    }

    #[test]
    fn paw_problems_are_reported() {
        let paw = |p: &str| {
            crate::fixtures::TWIG
                .replace("oval_8", "oval_10")
                .replace("mirror_x = true\nsections", &format!("mirror_x = true\npaw = {p}\nsections"))
        };
        let paths = |src: String| -> Vec<String> { errors(&src).into_iter().map(|d| d.path).collect() };
        assert!(parse(&paw("{ digits = 4, length = 0.05 }")).is_ok());
        assert_eq!(
            paths(paw("{ digits = 4, length = [0.05, 0.04], spread = 200, curl = -1, toward = [0, 0, 0] }")),
            ["parts[1].paw.length", "parts[1].paw.spread", "parts[1].paw.curl", "parts[1].paw.toward"]
        );
        assert_eq!(paths(paw("{ digits = 4, length = [0.05, 0, 0.05, 0.05] }")), ["parts[1].paw.length[1]"]);
        assert_eq!(paths(paw("{ digits = 9, length = 0.05 }")), ["parts[1].paw.digits"]);
        let e = errors(&paw("{ digits = 5, length = 0.05 }"));
        assert_eq!(e[0].path, "parts[1].sections[0].poly");
        assert!(e[0].problem.contains("needs `oval_12`") && e[0].fix.contains("digits = 4"), "{e:?}");
        assert_eq!(
            paths(paw("{ digits = 4, length = 0.05 }").replace("{ t = 1.0, poly = \"oval_10\", scale = [0.02, 0.02] },\n]\n\n[materials", "{ t = 0.9, poly = \"oval_10\", scale = [0.02, 0.02] },\n]\n\n[materials")),
            ["parts[1].sections[1].t"]
        );
        assert_eq!(paths(paw("{ digits = 4, length = 0.05 }\nend = \"point\"")), ["parts[1].end"]);
    }

    #[test]
    fn joins_ends_and_segments_parse() {
        let (ch, _) = parse(crate::fixtures::BUG).unwrap();
        let leg = &ch.parts[1];
        assert_eq!(leg.join, Some(0));
        assert_eq!(leg.bind, BindMode::Segments);
        assert!(leg.mirror);
        let End::Claw(claw) = leg.end else { panic!("{:?}", leg.end) };
        assert_eq!((claw.length, claw.spread_deg, claw.curl_deg), (0.05, 40.0, 90.0));
        assert_eq!(claw.toward, DVec3::NEG_Y);
        assert_eq!(ch.parts[0].end, End::Cap);
    }

    #[test]
    fn join_end_and_claw_problems_are_reported() {
        let bug = crate::fixtures::BUG;
        let paths = |src: String| -> Vec<String> { errors(&src).into_iter().map(|d| d.path).collect() };
        let claw = |c: &str| bug.replace("claw = { length = 0.05 }", c);
        assert_eq!(
            paths(claw("claw = { length = -1, spread = 200, curl = 400, toward = [0, 0, 0] }")),
            ["parts[1].claw.length", "parts[1].claw.spread", "parts[1].claw.curl", "parts[1].claw.toward"]
        );
        assert_eq!(paths(claw("claw = { length = 0.05 }\nend = \"point\"")), ["parts[1].claw"]);
        // A point needs room past the last section.
        assert_eq!(
            paths(bug.replace("material = \"shell\"", "material = \"shell\"\nend = \"point\"")),
            ["parts[0].sections[3].t"]
        );
        assert_eq!(paths(bug.replace("join = \"body\"", "join = \"bod\"")), ["parts[1].join"]);
        assert_eq!(paths(bug.replace("join = \"body\"", "join = \"leg_l\"")), ["parts[1].join"]);
        assert_eq!(paths(bug.replace("oval_16", "rect")), ["parts[1].join"]);
        // Odd rings fit neither a hole nor a claw's split.
        let odd = paths(bug.replace("oval_8", "oval_7"));
        assert!(odd.contains(&"parts[1].claw".to_string()) && odd.contains(&"parts[1].sections[0].poly".to_string()), "{odd:?}");
        let striped = "[materials.leg]\nbase = \"#2B1710\"\npattern = { kind = \"bands\", color = \"#000000\", count = 4, width = 0.5 }";
        assert_eq!(paths(bug.replace("[materials.leg]\nbase = \"#2B1710\"", striped)), ["parts[1].material"]);
        // Shape problems on either side of a join are reported once, not planned.
        assert_eq!(paths(bug.replace("{ t = 1.0, poly = \"oval_8\"", "{ t = 1.5, poly = \"oval_8\"")), ["parts[1].sections[1].t"]);
        assert_eq!(paths(bug.replace("{ t = 0.8, poly = \"oval_16\"", "{ t = 0.1, poly = \"oval_16\"")), ["parts[0].sections[2].t"]);
        // Sheets take neither segments nor joins.
        let fin = format!("{}{FIN}", chain_body());
        assert_eq!(paths(fin.replace("bind = \"chain\"\nmaterial", "bind = \"segments\"\nmaterial")), ["parts[1].bind"]);
        assert_eq!(paths(fin.replace("mirror_x = true\nsolidify", "mirror_x = true\njoin = \"body\"\nsolidify")), ["parts[1].join"]);
    }

    const BOX: &str = r#"
[[parts]]
id = "box"
kind = "sweep"
joints = ["top"]
path = [[0, 0, 0], [0, 0, 0.2]]
bind = "rigid"
material = "goo"
corner_crease = 2
sections = [
  { t = 0.0, poly = "rect", scale = [0.1, 0.05], crease = 3 },
  { t = 1.0, poly = "rect", scale = [0.1, 0.05], crease = 3 },
]
"#;

    #[test]
    fn a_sweep_can_follow_one_joint_along_its_own_path() {
        let (ch, _) = parse(&format!("{GOOD}{BOX}")).unwrap();
        let b = &ch.parts[1];
        assert_eq!(b.joints, vec![2]);
        assert_eq!(b.spine, vec![DVec3::new(0.0, 0.5, 0.0), DVec3::new(0.0, 0.5, 0.2)]);
        assert_eq!((b.sections[0].poly, b.sections[0].crease, b.corner_crease), (Poly::Rect, 3.0, 2.0));
    }

    #[test]
    fn path_and_crease_problems_are_reported() {
        let paths = |src: String| -> Vec<String> { errors(&src).into_iter().map(|d| d.path).collect() };
        let boxed = |from: &str, to: &str| format!("{GOOD}{}", BOX.replace(from, to));
        assert_eq!(paths(boxed("bind = \"rigid\"", "bind = \"chain\"")), ["parts[1].bind"]);
        assert_eq!(paths(boxed("joints = [\"top\"]", "joints = [\"body\", \"top\"]")), ["parts[1].joints"]);
        assert_eq!(paths(boxed("[[0, 0, 0], [0, 0, 0.2]]", "[[0, 0, 0]]")), ["parts[1].path"]);
        assert_eq!(paths(boxed("[[0, 0, 0], [0, 0, 0.2]]", "[[0, 0, 0], [0, 0, 0]]")), ["parts[1].path[1]"]);
        assert_eq!(paths(boxed("\"rect\"", "\"oval_8\"")), ["parts[1].corner_crease"]);
        assert_eq!(paths(boxed("crease = 3 },\n]", "crease = 9 },\n]")), ["parts[1].sections[1].crease"]);
        assert_eq!(paths(boxed("corner_crease = 2", "corner_crease = -1")), ["parts[1].corner_crease"]);
        let mixed = errors(&boxed("poly = \"rect\", scale = [0.1, 0.05], crease = 3 },\n]", "poly = \"oval_4\", scale = [0.1, 0.05] },\n]"));
        assert_eq!(mixed[0].path, "parts[1].sections[1].poly");
        assert!(mixed[0].fix.contains("use rect for every section"), "{mixed:?}");
        // A box on the centre line cannot be mirrored; one off it can.
        assert_eq!(paths(boxed("id = \"box\"", "id = \"box_l\"\nmirror_x = true")), ["parts[1].mirror_x"]);
        let side = boxed("id = \"box\"", "id = \"box_l\"\nmirror_x = true").replace("[[0, 0, 0], [0, 0, 0.2]]", "[[0.2, 0, 0], [0.2, 0, 0.2]]");
        assert!(parse(&side).is_ok());
    }

    /// GOOD plus a straight arm along +X on each side, and a pose section.
    fn posed(targets: &str) -> String {
        GOOD.replace(
            "[[parts]]",
            &format!(
                "[[skeleton.joints]]\nid = \"shoulder_l\"\nparent = \"top\"\npos = [0.1, -0.1, 0]\nmirror_x = true\n\n\
                 [[skeleton.joints]]\nid = \"elbow_l\"\nparent = \"shoulder_l\"\npos = [0.1, 0, 0]\n\n\
                 [[skeleton.joints]]\nid = \"hand_l\"\nparent = \"elbow_l\"\npos = [0.1, 0, 0]\n\n{targets}\n[[parts]]"
            ),
        )
    }

    const WAVE: &str = "[[pose.targets]]\njoint = \"hand_l\"\npos = [0.25, 0.3, 0.05]\npole = [0, 0, -1]\nmirror_x = true\n";

    #[test]
    fn pose_targets_turn_limbs_on_both_sides() {
        let (ch, _) = parse(&posed(WAVE)).unwrap();
        let id = |name: &str| ch.joints.iter().position(|j| j.id == name).unwrap();
        let w = crate::pose::world(&ch.joints, &ch.pose);
        assert!((w.positions[id("hand_l")] - DVec3::new(0.25, 0.3, 0.05)).length() < 1e-12);
        assert!((w.positions[id("hand_r")] - DVec3::new(-0.25, 0.3, 0.05)).length() < 1e-12);
        // Elbows bend back, toward the pole.
        assert!(w.positions[id("elbow_l")].z < 0.0 && w.positions[id("elbow_r")].z < 0.0);
        assert_eq!(ch.targets.len(), 2);
        // Joints off the limbs are not turned.
        assert_eq!(ch.pose[id("top")], DQuat::IDENTITY);
    }

    #[test]
    fn pose_problems_are_reported() {
        let first = |targets: &str| errors(&posed(targets)).remove(0);
        let far = first(&WAVE.replace("[0.25, 0.3, 0.05]", "[1.0, 0.4, 0.0]"));
        assert_eq!(far.path, "pose.targets[0].pos");
        assert!(far.problem.contains("reaches 0.000 to 0.200 m from `shoulder_l`"), "{far:?}");
        assert!(far.fix.contains("pos = [0.296, 0.4, 0]"), "{far:?}");
        let straight = first(&WAVE.replace("pole = [0, 0, -1]\n", ""));
        assert_eq!((straight.code, straight.path.as_str()), ("missing_field", "pose.targets[0].pole"));
        let under_root = first("[[pose.targets]]\njoint = \"top\"\npos = [0, 0.4, 0]\n");
        assert_eq!(under_root.path, "pose.targets[0].joint");
        let unknown = first("[[pose.targets]]\njoint = \"hand\"\npos = [0, 0.4, 0]\n");
        assert_eq!(unknown.code, "unknown_ref");
        // Both arms would turn `top`.
        let shared = first("[[pose.targets]]\njoint = \"elbow_l\"\npos = [0.15, 0.3, 0]\nmirror_x = true\n");
        assert!(shared.problem.contains("its mirror `elbow_r` both turn `top`"), "{shared:?}");
        let twice = first(&format!("{WAVE}[[pose.targets]]\njoint = \"elbow_l\"\npos = [0.15, 0.3, 0]\npole = [0, 0, -1]\n"));
        assert_eq!(twice.path, "pose.targets[1].joint");
    }

    const GOLEM: &str = include_str!("../examples/golem.toml");

    #[test]
    fn golem_parses_with_hips_mittens_a_face_and_shells() {
        let (ch, warnings) = parse(GOLEM).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        let part = |id: &str| ch.parts.iter().find(|p| p.id == id).unwrap_or_else(|| panic!("no part {id}"));
        let joint = |id: &str| ch.joints.iter().position(|j| j.id == id).unwrap_or_else(|| panic!("no joint {id}"));
        assert_eq!(part("leg_l").join_at, JoinAt::Hip);
        assert_eq!(part("arm_l").join_at, JoinAt::Side);
        // Each mitten makes a finger and a thumb joint under the hand, mirrored.
        for id in ["hand_fingers_l", "hand_thumb_l", "hand_fingers_r", "hand_thumb_r"] {
            let j = joint(id);
            assert_eq!(ch.joints[j].parent, Some(joint(&format!("hand_{}", &id[id.len() - 1..]))), "{id}");
        }
        assert_eq!(ch.mirror_of[joint("hand_thumb_l")], joint("hand_thumb_r"));
        // Each closes about an axis across its hand, the mirror's mirrored.
        assert_eq!(ch.grips.len(), 4);
        let axis = |id: &str| ch.grips.iter().find(|g| g.joint == joint(id)).unwrap().axis;
        let hand = (ch.joints[joint("hand_l")].world - ch.joints[joint("elbow_l")].world).normalize();
        assert!(axis("hand_fingers_l").dot(hand).abs() < 0.3, "{:?}", axis("hand_fingers_l"));
        for id in ["fingers", "thumb"] {
            let (l, r) = (axis(&format!("hand_{id}_l")), axis(&format!("hand_{id}_r")));
            assert!((r - DVec3::new(l.x, -l.y, -l.z)).length() < 1e-12, "{id}: {l:?} {r:?}");
            assert!((l.length() - 1.0).abs() < 1e-12);
        }
        // Eyes (a mirrored pair, one entry) and a mouth cut into the head,
        // and an eyeball in each eye on the head's bone.
        assert_eq!(ch.sockets.len(), 2);
        assert!(ch.sockets.iter().all(|s| s.host == ch.parts.iter().position(|p| p.id == "head").unwrap()));
        let eye = part("head_eye_l");
        assert!(eye.mirror);
        assert_eq!(eye.joints, vec![joint("head")]);
        // Armor follows the skin of the part it covers.
        let plate = part("chest_plate");
        assert_eq!(plate.bind, BindMode::Follow);
        assert_eq!(plate.joints, part("body").joints);
        assert_eq!(plate.shell.unwrap().host, ch.parts.iter().position(|p| p.id == "body").unwrap());
    }

    #[test]
    fn shell_binding_problems_are_reported() {
        let paths = |src: String| -> Vec<String> { errors(&src).into_iter().map(|d| d.path).collect() };
        let plate = "id = \"chest_plate\"\nkind = \"offset_shell\"\nbind = \"follow\"";
        // A following shell takes no joints; other bindings are a sweep's.
        assert_eq!(
            paths(GOLEM.replace(plate, "id = \"chest_plate\"\nkind = \"offset_shell\"\njoints = [\"chest\"]\nbind = \"follow\"")),
            ["parts[4].joints"]
        );
        assert_eq!(
            paths(GOLEM.replace(plate, "id = \"chest_plate\"\nkind = \"offset_shell\"\nbind = \"smooth\"")),
            ["parts[4].bind"]
        );
        // A rigid shell follows exactly one joint.
        assert_eq!(
            paths(GOLEM.replace(plate, "id = \"chest_plate\"\nkind = \"offset_shell\"\nbind = \"rigid\"")),
            ["parts[4].joints"]
        );
        assert!(parse(&GOLEM.replace(plate, "id = \"chest_plate\"\nkind = \"offset_shell\"\njoints = [\"chest\"]\nbind = \"rigid\"")).is_ok());
        // Only shells follow the skin.
        assert_eq!(
            paths(GOLEM.replace("joints = [\"pelvis\", \"spine\", \"chest\", \"neck\"]\nbind = \"smooth\"", "joints = [\"pelvis\", \"spine\", \"chest\", \"neck\"]\nbind = \"follow\"")),
            ["parts[0].bind"]
        );
        // The region must lie on its host.
        assert_eq!(paths(GOLEM.replace("t = [0.5, 0.86], angle = [35, 145]", "t = [0.5, 1.2], angle = [35, 145]")), ["parts[4].region.t"]);
        assert_eq!(paths(GOLEM.replace("region = { part = \"body\"", "region = { part = \"bod\"")), ["parts[4].region.part"]);
    }

    #[test]
    fn face_hip_and_mitten_problems_are_reported() {
        let first = |src: String| errors(&src).remove(0);
        // Eyes facing straight ahead would overlap their mirror.
        let middle = first(GOLEM.replace("eyes = { t = 0.66, angle = 58", "eyes = { t = 0.66, angle = 88"));
        assert!(middle.problem.contains("its mirror overlap across the middle of `head`"), "{middle:?}");
        // The eyeball must fit in its socket.
        let deep = first(GOLEM.replace("depth = 0.055, material = \"socket\"", "depth = 0.02, material = \"socket\""));
        assert_eq!(deep.path, "head.eyes.depth");
        assert!(deep.fix.contains("use depth = "), "{deep:?}");
        // Left eye only: its mirror is made.
        let right = first(GOLEM.replace("eyes = { t = 0.66, angle = 58", "eyes = { t = 0.66, angle = 122"));
        assert!(right.problem.contains("give the left eye"), "{right:?}");
        // A hip shares the body's end between a pair of legs.
        let hip = "join = { part = \"body\", at = \"hip\" }\nmirror_x = true";
        let lone = first(GOLEM.replace(hip, "join = { part = \"body\", at = \"hip\" }"));
        assert_eq!(lone.path, "parts[1].mirror_x");
        // A leg given too few corners for the body's end; tool-0 sizes an
        // `oval` leg to fit by itself.
        let thin = first(with_part_poly(GOLEM, "leg_l", "oval_14"));
        assert_eq!(thin.path, "parts[1].sections[0].poly");
        assert!(thin.problem.contains("needs at least"), "{thin:?}");
        // Mitten fields are checked one by one.
        let paths: Vec<String> = errors(&GOLEM.replace("palm = 0.45, curl = 30", "palm = 0.95, curl = 300"))
            .into_iter()
            .map(|d| d.path)
            .collect();
        assert_eq!(paths, ["parts[2].mitten.palm", "parts[2].mitten.curl"]);
        assert_eq!(first(with_part_poly(GOLEM, "arm_l", "oval_7")).path, "parts[2].sections[0].poly");
    }

    /// `src` with every section of part `id` given cross-section `poly`.
    fn with_part_poly(src: &str, id: &str, poly: &str) -> String {
        let at = src.find(&format!("id = \"{id}\"")).expect("part");
        let end = src[at..].find("[[parts]]").map_or(src.len(), |e| at + e);
        format!("{}{}{}", &src[..at], src[at..end].replace("\"oval\"", &format!("\"{poly}\"")), &src[end..])
    }

    #[test]
    fn oval_parts_get_corners_from_their_size() {
        let (ch, _) = parse(GOLEM).unwrap();
        let density = ch.density.expect("the golem's parts are ovals");
        assert_eq!(ch.subdivisions, 1);
        assert_eq!(ch.tri_budget, MAX_TRI_BUDGET);
        let corners = |id: &str| ch.parts.iter().find(|p| p.id == id).unwrap().sections[0].poly.sides();
        for id in ["body", "leg_l", "arm_l", "head"] {
            assert_eq!(corners(id) % 4, 0, "{id}");
            assert!(ch.parts.iter().find(|p| p.id == id).unwrap().auto);
        }
        // Wider parts get more corners; a hip leg at least half the body's
        // end plus the crotch.
        assert!(corners("body") > corners("arm_l"), "{} {}", corners("body"), corners("arm_l"));
        assert!(corners("leg_l") >= corners("body") / 2 + 2);
        assert_eq!(corners("body"), density.sides(0.34));
        // Four times the tolerance, about half the corners.
        let (coarse, _) = parse_with(GOLEM, 4.0).unwrap();
        let body = coarse.parts.iter().find(|p| p.id == "body").unwrap().sections[0].poly.sides();
        assert!(body * 2 <= corners("body") + 4 && body * 2 >= corners("body") - 4, "{body} vs {}", corners("body"));
        // A file of fixed corners keeps the old default level.
        let (fixed, _) = parse(GOOD).unwrap();
        assert!(fixed.density.is_none());
    }

    #[test]
    fn oval_and_fixed_corners_do_not_mix_in_one_part() {
        let src = GOOD.replace("poly = \"oval_8\", scale = [0.05", "poly = \"oval\", scale = [0.05");
        let e = errors(&src);
        assert!(e.iter().any(|d| d.path.ends_with(".poly") && d.problem.contains("differs")), "{e:?}");
    }

    #[test]
    fn the_mouth_opens_with_a_jaw_that_hangs_from_the_head() {
        let (ch, _) = parse(GOLEM).unwrap();
        let jaw = ch.jaw.expect("the golem's mouth has a jaw");
        assert_eq!(ch.joints[jaw.joint].id, "jaw");
        assert_eq!(ch.sockets[jaw.socket].path, "head.mouth");
        let mouth = "material = \"mouth\", jaw = \"jaw\"";
        let e = errors(&GOLEM.replace(mouth, "material = \"mouth\", jaw = \"chin\""));
        assert_eq!(e[0].path, "head.mouth.jaw");
        assert_eq!(e[0].code, "unknown_ref");
        let e = errors(&GOLEM.replace(mouth, "material = \"mouth\", jaw = \"knee_l\""));
        assert_eq!(e[0].path, "head.mouth.jaw");
        assert!(e[0].problem.contains("does not hang from `head`"), "{e:?}");
        // Without a jaw the mouth stays a recess.
        let (still, _) = parse(&GOLEM.replace(mouth, "material = \"mouth\"")).unwrap();
        assert!(still.jaw.is_none());
    }

    #[test]
    fn poly_names() {
        assert_eq!(parse_poly("oval_8"), Some(Poly::Oval(8)));
        assert_eq!(parse_poly("oval_3"), Some(Poly::Oval(3)));
        assert_eq!(parse_poly("rect"), Some(Poly::Rect));
        assert_eq!(parse_poly("rect_4"), None);
        assert_eq!(parse_poly("oval_2"), None);
        assert_eq!(parse_poly("oval_65"), None);
        assert_eq!(parse_poly("oval_+8"), None);
        assert_eq!(parse_poly("hex_bevel"), None);
    }

    const ADVENTURER: &str = include_str!("../examples/adventurer.toml");

    #[test]
    fn adventurer_parses_with_hands_lids_lips_covers_and_chunks() {
        let (ch, warnings) = parse(ADVENTURER).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        let joint = |id: &str| ch.joints.iter().position(|j| j.id == id).unwrap_or_else(|| panic!("no joint {id}"));
        // Five-finger hands: three joints a digit, chained from the knuckle.
        assert_eq!(ch.joints[joint("hand_index2_l")].parent, Some(joint("hand_index1_l")));
        assert_eq!(ch.joints[joint("hand_thumb1_r")].parent, Some(joint("hand_r")));
        assert_eq!(ch.grips.len(), 30);
        // Lids: an upper and a lower joint at each eyeball's centre, mirrored.
        assert_eq!(ch.blinks.len(), 4);
        assert_eq!(ch.mirror_of[joint("lid_upper_l")], joint("lid_upper_r"));
        assert!(ch.blinks.iter().all(|b| b.close > 0.0 && (b.axis.length() - 1.0).abs() < 1e-9));
        assert!(ch.sockets[0].lids.is_some() && ch.sockets[0].lips.is_none());
        assert!(ch.sockets[1].lips.is_some());
        // Eyeballs, irises and pupils, each mirrored.
        for id in ["body_eye_l", "body_iris_l", "body_pupil_l"] {
            assert!(ch.parts.iter().any(|p| p.id == id && p.mirror), "{id}");
        }
        // Covers lie over the body and the limbs joined into it, with a ring
        // at each hem.
        let tunic = ch.parts.iter().find(|p| p.id == "tunic").unwrap().shell.unwrap();
        let body = ch.parts.iter().position(|p| p.id == "body").unwrap();
        assert!(tunic.is_cover() && tunic.host == body);
        assert!(ch.parts[body].rings.iter().any(|t| (t - 0.7).abs() < 1e-12));
        // Chunks: 5 fringe, 4 locks and 2 brows a side, with mirrored ids.
        let chunks = |stem: &str| ch.parts.iter().filter(|p| p.id.starts_with(stem) && p.end == End::Point).count();
        assert_eq!((chunks("fringe_"), chunks("locks_"), chunks("brow_")), (5, 4, 2));
        assert!(ch.parts.iter().any(|p| p.id == "locks_4_l" && p.mirror && p.across.is_some()));
        assert!(ch.shading.is_some());
    }

    #[test]
    fn face_feature_problems_are_reported() {
        let path = |src: String| errors(&src)[0].path.clone();
        let no_ball = ADVENTURER.replace(
            "eyeball = { material = \"eye\", size = 0.72, iris = { material = \"iris\", size = 0.52 }, pupil = { material = \"pupil\" } }, ",
            "",
        );
        assert_eq!(path(no_ball), "head.eyes.eyeball");
        assert_eq!(path(ADVENTURER.replace("lids = { open = 0.85 }", "lids = { open = 0.05 }")), "head.eyes.lids.open");
        assert_eq!(path(ADVENTURER.replace("iris = { material = \"iris\", size = 0.52 }, ", "")), "head.eyes.eyeball.iris");
        assert_eq!(path(ADVENTURER.replace("size = 0.52 }", "size = 0.95 }")), "head.eyes.eyeball.iris.size");
        assert_eq!(path(ADVENTURER.replace("thickness = 0.0065", "thickness = 0.5")), "head.mouth.lips.thickness");
    }

    #[test]
    fn cover_and_chunk_problems_are_reported() {
        let first = |src: String| errors(&src)[0].clone();
        let e = first(ADVENTURER.replace("{ part = \"arm_l\", t = [0.0, 0.42] }", "{ part = \"boot_l\", t = [0.0, 0.42] }"));
        assert!(e.problem.contains("not joined into the same surface"), "{e:?}");
        // A rigid cover names the one joint it follows.
        let e = first(ADVENTURER.replacen("bind = \"follow\"\nmaterial = \"tunic\"", "bind = \"rigid\"\nmaterial = \"tunic\"", 1));
        assert!(e.path.ends_with(".joints"), "{e:?}");
        let e = first(ADVENTURER.replace("t = [0.06, 0.70]", "t = [0.7, 0.06]"));
        assert!(e.path.ends_with(".cover.over[0].t"), "{e:?}");
        let e = first(ADVENTURER.replace("count = 5, length", "count = 0, length"));
        assert!(e.path.ends_with(".array.count"), "{e:?}");
        let e = first(ADVENTURER.replace("curve = [[0.985, 45], [0.99, 90], [0.985, 135]]", "curve = [[1.5, 45], [0.99, 90]]"));
        assert!(e.path.ends_with(".array.curve[0]"), "{e:?}");
        let e = first(ADVENTURER.replace("swing = [-30, 30]", "swing = [-30, 120]"));
        assert!(e.path.ends_with(".array.swing"), "{e:?}");
    }

    const KNIGHT: &str = include_str!("../examples/knight.toml");

    #[test]
    fn knight_parses_with_layers_helpers_straps_cloth_and_textures() {
        let (ch, warnings) = parse(KNIGHT).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        let joint = |id: &str| ch.joints.iter().position(|j| j.id == id).unwrap_or_else(|| panic!("no joint {id}"));
        let part = |id: &str| ch.parts.iter().find(|p| p.id == id).unwrap_or_else(|| panic!("no part {id}"));
        // Helper joints, mirrored, each following half its shoulder.
        assert_eq!(ch.helpers.len(), 2);
        let h = ch.helpers.iter().find(|h| h.joint == joint("pauldron_r")).unwrap();
        assert_eq!((h.driver, h.share), (joint("shoulder_r"), 0.5));
        // Pauldrons: rigid covers on those joints, one side each.
        let left = part("pauldron_left");
        assert_eq!((left.bind, left.joints.as_slice()), (BindMode::Rigid, [joint("pauldron_l")].as_slice()));
        let cover = |id: &str| part(id).shell.unwrap().cover[0].unwrap();
        assert_eq!(cover("pauldron_left").only, Some(1.0));
        assert_eq!(cover("pauldron_right").only, Some(-1.0));
        assert_eq!(cover("pauldron_right").part, ch.parts.iter().position(|p| p.id == "arm_l").unwrap());
        assert_eq!(cover("mail").only, None);
        // Straps lie on the body's surface.
        let belt = part("belt").strap.as_ref().unwrap();
        assert_eq!((belt.path.len(), belt.host), (4, ch.parts.iter().position(|p| p.id == "body").unwrap()));
        // The cape: 7 columns of 5 bones, every joint a spring under the chest.
        let cape = part("cape").cloth.as_ref().unwrap();
        assert_eq!((cape.columns.len(), cape.columns[0].len()), (7, 6));
        assert_eq!(ch.joints[cape.columns[3][0]].parent, Some(joint("chest")));
        assert!(cape.columns.iter().flatten().all(|&j| ch.springs[j].is_some()));
        assert!(cape.paths.iter().all(|p| p[0].y > p[5].y + 0.9));
        // Textures, details and glow.
        assert_eq!(ch.textures, Some(Textures { size: 2048, normal: 1.0 }));
        assert_eq!(ch.lods, 4);
        let material = |name: &str| ch.materials.iter().find(|m| m.name == name).unwrap();
        assert_eq!(material("mail").detail, Some(Detail::Chainmail));
        assert_eq!(material("gem").emissive, Some([0x40, 0xC8, 0xFF]));
        assert_eq!(material("steel").wear, 0.6);
    }

    #[test]
    fn level_9_problems_are_reported() {
        let path = |src: String| errors(&src)[0].path.clone();
        // Helpers.
        assert!(path(KNIGHT.replace("share = 0.5 }", "share = 1.5 }")).ends_with(".helper.share"));
        assert!(path(KNIGHT.replace("helper = { joint = \"shoulder_l\"", "helper = { joint = \"hip_l\"")).ends_with(".helper.joint"));
        // Covers: one side of a limb with no mirror, a right side asked to mirror.
        let first = |src: String| errors(&src)[0].clone();
        let e = first(KNIGHT.replace("t = [0.0, 0.26], angle = [-40, 220], mirror = false", "t = [0.0, 0.26], angle = [-40, 220], mirror = true }, { part = \"arm_r\", t = [0.0, 0.1], mirror = true"));
        assert!(e.path.ends_with(".mirror") && e.problem.contains("one side"), "{e:?}");
        let e = first(KNIGHT.replace("{ part = \"body\", t = [0.3, 0.62] }", "{ part = \"body\", t = [0.3, 0.62], mirror = false }"));
        assert!(e.path.ends_with(".mirror") && e.problem.contains("no mirror image"), "{e:?}");
        // Straps.
        assert!(path(KNIGHT.replace("path = [[0.15, 0], [0.15, 90], [0.15, 180], [0.15, 270]]", "path = [[0.15, 0], [0.15, 270], [0.15, 90]]")).ends_with(".strap.path"));
        assert!(path(KNIGHT.replace("width = 0.045, thickness = 0.006", "width = 0.0, thickness = 0.006")).ends_with(".strap.width"));
        assert!(path(KNIGHT.replace("path = [[0.15, 0]", "path = [[1.5, 0]")).ends_with(".strap.path[0]"));
        // Cloth.
        assert!(path(KNIGHT.replace("columns = 7, rows = 5", "columns = 1, rows = 5")).ends_with(".cloth.columns"));
        assert!(path(KNIGHT.replace("columns = 7, rows = 5", "columns = 7, rows = 40")).ends_with(".cloth.rows"));
        assert!(path(KNIGHT.replace("flare = 0.22", "flare = 9")).ends_with(".cloth.flare"));
        // Textures and what bakes into them.
        assert_eq!(path(KNIGHT.replace("size = 2048", "size = 3000")), "textures.size");
        assert!(path(KNIGHT.replace("detail = \"chainmail\"", "detail = \"lace\"")).ends_with(".detail"));
        assert!(path(KNIGHT.replace("[textures]\nsize = 2048\n", "")).ends_with(".detail"));
        assert!(path(KNIGHT.replace("emissive = \"#40C8FF\"", "emissive = \"blue\"")).ends_with(".emissive"));
        assert_eq!(path(KNIGHT.replace("lods = 4", "lods = 6")), "meta.lods");
    }

    const MOTH: &str = include_str!("../examples/moth_knight.toml");

    #[test]
    fn moth_knight_parses_with_wings_antennae_bulging_eyes_and_a_face_rig() {
        let (ch, warnings) = parse(MOTH).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        let joint = |id: &str| ch.joints.iter().position(|j| j.id == id).unwrap_or_else(|| panic!("no joint {id}"));
        let part = |id: &str| ch.parts.iter().find(|p| p.id == id).unwrap_or_else(|| panic!("no part {id}"));
        // A forewing: 6 veins of 3 spring joints from its hinge, mirrored.
        let fore = part("forewing_l").cloth.as_ref().unwrap();
        assert_eq!((fore.columns.len(), fore.columns[0].len()), (6, 3));
        assert_eq!(fore.anchor, joint("forewing_l"));
        assert_eq!(ch.joints[fore.columns[2][0]].parent, Some(joint("forewing_l")));
        assert_eq!(ch.joints[fore.columns[2][1]].parent, Some(fore.columns[2][0]));
        assert_eq!(ch.mirror_of[joint("forewing_3_2_l")], joint("forewing_3_2_r"));
        assert_eq!(ch.joints[joint("forewing_3_0_r")].parent, Some(joint("forewing_r")));
        assert!(fore.columns.iter().flatten().all(|&j| ch.springs[j].is_some()));
        // Its eyespot and two stripes, and their mirror images.
        assert_eq!(fore.marks.len(), 6);
        assert!(fore.marks.iter().any(|m| matches!(&m.shape, MarkShape::Spot { colors, .. } if colors.len() == 4)));
        // Antennae: barbs in two rows, thin rings; the body is not thin.
        let antenna = part("antenna_l");
        assert_eq!(antenna.plume.map(|p| p.count), Some(18));
        assert!(antenna.thin.is_some());
        assert!(part("body").thin.is_none());
        // Bulging compound eyes, and a full face rig under the head.
        let eyes = ch.sockets.iter().find(|s| s.mirror).unwrap();
        assert_eq!(eyes.bulge, Some(0.45));
        let face = ch.face.as_ref().unwrap();
        assert_eq!(face.head, joint("head"));
        assert_eq!(face.expressions.len(), 5);
        let material = |name: &str| ch.materials.iter().find(|m| m.name == name).unwrap();
        assert_eq!(material("compound").detail, Some(Detail::Facets));
        assert_eq!(material("wing").detail, Some(Detail::Scales));
        assert_eq!(material("fuzz").detail, Some(Detail::Fur));
    }

    #[test]
    fn level_10_problems_are_reported() {
        let path = |src: String| errors(&src)[0].path.clone();
        // Wings.
        let wing = "outline = [[0.66, 0.0], [0.7, 0.12], [0.62, 0.27], [0.46, 0.36], [0.26, 0.33], [0.09, 0.19]]";
        assert!(path(MOTH.replace(wing, "outline = [[0.66, 0.0], [0.26, 0.33], [0.7, 0.12]]")).ends_with(".wing.outline[2]"));
        assert!(path(MOTH.replace(wing, "outline = [[0.66, 0.0]]")).ends_with(".wing.outline"));
        assert!(path(MOTH.replace(wing, "outline = [[0.01, 0.0], [0.7, 0.12]]")).ends_with(".wing.outline[0]"));
        assert!(path(MOTH.replace("rows = 2, thickness = 0.004, base = 0.03, camber = 0.04, spots", "rows = 9, thickness = 0.004, base = 0.03, camber = 0.04, spots")).ends_with(".wing.rows"));
        assert!(path(MOTH.replace("span = [0.75, 0.62, -0.25], toward = [0.3, -0.6, -0.12]", "span = [0.75, 0.62, -0.25], toward = [1.5, 1.24, -0.5]")).ends_with(".wing.toward"));
        assert!(path(MOTH.replace("colors = [\"#1C1714\", \"#D8B24A\", \"#3C5C8C\", \"#151210\"] }], stripes = [{ from = [0.22", "colors = [\"black\"] }], stripes = [{ from = [0.22")).ends_with(".wing.spots[0].colors[0]"));
        let e = errors(&MOTH.replace("joints = [\"forewing_l\"]", "joints = [\"forewing_l\", \"wingtip_l\"]"));
        assert!(e.iter().any(|e| e.path.ends_with(".joints") && e.problem.contains("hinges on one joint")), "{e:?}");
        // Plumes.
        assert!(path(MOTH.replace("count = 18, length = 0.055", "count = 1, length = 0.055")).ends_with(".plume.count"));
        assert!(path(MOTH.replace("angle = 50, spread = 150", "angle = 50, spread = 200")).ends_with(".plume.spread"));
        // A bulging eye takes no lids, and bulges at most MAX_BULGE.
        assert!(path(MOTH.replace("bulge = 0.45", "bulge = 0.9")).ends_with(".eyeball.bulge"));
        assert!(path(MOTH.replace("bulge = 0.45 } }", "bulge = 0.45 }, lids = { open = 0.8 } }")).ends_with(".eyeball.bulge"));
        // The face rig is placed from eyes and a mouth.
        let no_mouth = MOTH.lines().filter(|l| !l.starts_with("mouth = ")).collect::<Vec<_>>().join("\n");
        let e = errors(&no_mouth);
        assert!(e.iter().any(|e| e.path == "head.rig"), "{e:?}");
    }
}
