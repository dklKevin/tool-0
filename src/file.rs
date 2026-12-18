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
    pub subdivisions: u32,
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
    /// Each joint's spring settings, `None` for a joint that is not springy.
    pub springs: Vec<Option<Spring>>,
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
    /// How a sweep's last end is closed.
    pub end: End,
}

/// How a sweep's last end is closed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum End {
    /// A flat cap.
    Cap,
    /// Narrows to a sharp point at the end of the spine (t = 1).
    Point,
    /// Splits into two hooked points.
    Claw(Claw),
    /// A paw: the last ring becomes a row of knuckles, each growing a digit.
    Paw(Paw),
}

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
    /// Soft skin: chain weights, then delta mush baked into standard
    /// weights, so the surface keeps its shape where joints bend.
    Smooth,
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
    // Sections of the planned format that tool-0 does not build yet.
    palette: Option<toml::Value>,
    head: Option<toml::Value>,
    autopods: Option<toml::Value>,
    pose: Option<RawPose>,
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
    tri_budget: u32,
    #[serde(default = "default_subdivisions")]
    subdivisions: u32,
}

fn default_subdivisions() -> u32 {
    2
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
    #[serde(default)]
    mirror_x: bool,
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
    join: Option<String>,
    end: Option<RawEnd>,
    claw: Option<RawClaw>,
    paw: Option<RawPaw>,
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
    rim_crease: Option<toml::Value>,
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
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSection {
    t: f64,
    poly: String,
    scale: [f64; 2],
    #[serde(default)]
    crease: f64,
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
    let de = toml::Deserializer::parse(source).map_err(|e| vec![syntax_error(source, &e)])?;
    let raw: RawCharacter =
        serde_path_to_error::deserialize(de).map_err(|e| vec![structure_error(source, &e)])?;
    validate(raw)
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

/// Parses a cross-section name: `oval_<n>` or `rect`.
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
fn check_sections(p: &str, rp: &RawPart, errs: &mut Vec<Diagnostic>) -> Vec<Section> {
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
        let poly = parse_poly(&s.poly);
        match poly {
            None => errs.push(Diagnostic::new(
                "bad_value",
                format!("{sp}.poly"),
                format!("unknown cross-section `{}`", s.poly),
                format!(
                    "use oval_<n> with n from {MIN_SIDES} to {MAX_SIDES} (e.g. poly = \"oval_8\"), or \"rect\""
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
        sections.push(Section {
            t: s.t,
            poly: poly.unwrap_or(Poly::Oval(0)),
            scale: s.scale,
            crease: s.crease,
        });
    }
    sections
}

/// How a sweep's last end is closed: `end` or `claw`, not both.
fn check_end(p: &str, rp: &RawPart, sections: &[Section], errs: &mut Vec<Diagnostic>) -> End {
    let last = sections.last();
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
        BindMode::Segments | BindMode::Smooth => {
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

fn validate(raw: RawCharacter) -> Result<(Character, Vec<Diagnostic>), Vec<Diagnostic>> {
    let mut errs: Vec<Diagnostic> = Vec::new();
    let mut warnings: Vec<Diagnostic> = Vec::new();

    for (name, present) in [
        ("palette", raw.palette.is_some()),
        ("head", raw.head.is_some()),
        ("autopods", raw.autopods.is_some()),
    ] {
        if present {
            errs.push(not_built(name.to_string(), &format!("`{name}`")));
        }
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
    if meta.tri_budget == 0 {
        errs.push(Diagnostic::new(
            "bad_value",
            "meta.tri_budget",
            "triangle budget is 0",
            "use the most triangles allowed, e.g. 5000",
        ));
    }
    if !(1..=MAX_SUBDIVISIONS).contains(&meta.subdivisions) {
        errs.push(Diagnostic::new(
            "bad_value",
            "meta.subdivisions",
            format!("{} is outside 1 to {MAX_SUBDIVISIONS}", meta.subdivisions),
            format!("use a value from 1 to {MAX_SUBDIVISIONS}; each step gives 4 times the triangles"),
        ));
    }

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
        let spring = j.spring.and_then(|s| {
            let mut fine = true;
            for (field, v, lo, hi) in [
                ("stiffness", s.stiffness, 0.0, MAX_SPRING_STIFFNESS),
                ("drag", s.drag, 0.0, 1.0),
                ("gravity", s.gravity, 0.0, 10.0),
            ] {
                if !(v.is_finite() && (lo..=hi).contains(&v)) {
                    errs.push(Diagnostic::new(
                        "bad_value",
                        format!("{p}.spring.{field}"),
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
        });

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
    let (twists, springs) = add_twists_and_springs(
        &mut joints,
        &mut mirror_of,
        &mut orphans,
        &joint_index,
        &declared_springs,
        &twist_wanted,
        &mut errs,
    );
    if joints.len() > MAX_BONES {
        errs.push(Diagnostic::new(
            "over_budget",
            "skeleton.joints",
            format!(
                "{} joints, with mirrored copies and the root, is over the limit of {MAX_BONES} bones",
                joints.len()
            ),
            format!("use at most {MAX_BONES} bones in all"),
        ));
    }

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
        let base = parse_hex(&m.base);
        if base.is_none() {
            errs.push(Diagnostic::new(
                "bad_value",
                format!("{p}.base"),
                format!("`{}` is not a colour", m.base),
                "use \"#RRGGBB\", e.g. base = \"#6FA36B\"",
            ));
        }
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
        materials.push(Material {
            name: name.clone(),
            base_srgb: base.unwrap_or([0, 0, 0]),
            roughness: m.roughness,
            metallic: m.metallic,
            pattern,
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
        if !matches!(rp.kind, PartKind::Sweep | PartKind::SheetMembrane) {
            errs.push(Diagnostic::new(
                "not_supported",
                format!("{p}.kind"),
                format!("kind `{}` is not built yet", rp.kind.name()),
                "use kind = \"sweep\" or \"sheet_membrane\"",
            ));
            continue;
        }
        let bind = match rp.bind {
            Bind::Rigid => BindMode::Rigid,
            Bind::Chain => BindMode::Chain,
            Bind::Segments => BindMode::Segments,
            Bind::Smooth => BindMode::Smooth,
        };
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

        // shape
        let (part_joints, spine, sections, sheet, end, shape_ok) = match rp.kind {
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
                let sections = check_sections(&p, rp, &mut errs);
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
                let end = check_end(&p, rp, &sections, &mut errs);
                (part_joints, spine, sections, None, end, joints_ok)
            }
            _ => {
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
                (sheet_joints, Vec::new(), Vec::new(), sheet, End::Cap, ok)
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
                material,
                bind,
                mirror: rp.mirror_x,
                join: None,
                end,
            });
            part_raw.push(i);
        }
    }

    // Attach each sheet to its host, now that every part is known.
    let sweep_ids: Vec<String> = parts.iter().filter(|q| q.sheet.is_none()).map(|q| q.id.clone()).collect();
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
            Some(h) if parts[h].sheet.is_some() => Some(Diagnostic::new(
                "bad_value",
                format!("{p}.attach.part"),
                format!("`{host_id}` is a sheet; sheets attach to sweeps"),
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
            None if on_centre(part) => errs.push(Diagnostic::new(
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

    check_joins(&raw, &part_raw, &part_ids, &mut parts, &joints, &mirror_of, &materials, &mut errs);

    let (pose, targets) = match &raw.pose {
        Some(rp) => check_pose(rp, &joints, &joint_index, &orphans, &mirror_of, &mut errs),
        None => (vec![DQuat::IDENTITY; joints.len()], Vec::new()),
    };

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
            tri_budget: meta.tri_budget,
            subdivisions: meta.subdivisions,
            joints,
            mirror_of,
            parts,
            materials,
            pose,
            targets,
            twists,
            springs,
        },
        warnings,
    ))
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
    q.sheet.is_none()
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
/// host's joins are planned together, which finds where each meets it.
#[allow(clippy::too_many_arguments)]
fn check_joins(
    raw: &RawCharacter,
    part_raw: &[usize],
    part_ids: &HashMap<&str, usize>,
    parts: &mut [Part],
    joints: &[Joint],
    mirror_of: &[usize],
    materials: &[Material],
    errs: &mut Vec<Diagnostic>,
) {
    let paths: Vec<String> = part_raw.iter().map(|i| format!("parts[{i}]")).collect();
    let joins = |pi: usize| raw.parts[part_raw[pi]].join.as_deref();
    let hosts_ok: Vec<String> = (0..parts.len())
        .filter(|&q| parts[q].sheet.is_none() && joins(q).is_none() && !parts[q].mirror)
        .map(|q| parts[q].id.clone())
        .collect();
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
            Some(h) if parts[h].sheet.is_none() && !sound_sweep(&parts[h]) => continue,
            None => Some(Diagnostic::new(
                "unknown_ref",
                format!("{p}.join"),
                format!("no part named `{host_id}`"),
                fix(),
            )),
            Some(h) if h == pi => Some(Diagnostic::new("bad_value", format!("{p}.join"), "a part cannot join itself", fix())),
            Some(h) if parts[h].sheet.is_some() => Some(Diagnostic::new(
                "bad_value",
                format!("{p}.join"),
                format!("`{host_id}` is a sheet; parts join sweeps"),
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
    let hosts: BTreeSet<usize> = parts.iter().filter_map(|q| q.join).collect();
    for h in hosts {
        let material = &materials[parts[h].material];
        if material.pattern.is_some() {
            errs.push(Diagnostic::new(
                "not_supported",
                format!("{}.material", paths[h]),
                format!("material `{}` has a pattern; patterns on joined meshes are not built yet", material.name),
                "use a material without a pattern",
            ));
        }
        if let Err(e) = crate::hub::plan(parts, joints, mirror_of, h, &paths) {
            errs.extend(e);
        }
    }
}

fn fmt_point(v: DVec3) -> String {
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
    fn planned_sections_are_named() {
        let e = errors(&format!("{GOOD}\n[palette]\nprimary = \"#FFFFFF\"\n"));
        assert_eq!(e[0].code, "not_supported");
        assert_eq!(e[0].path, "palette");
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
}
