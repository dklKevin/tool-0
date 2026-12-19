//! tool-0 command line. Output follows the AXI conventions (axi.md): TOON on
//! stdout for results and errors alike, no prompts, exit codes 0 / 1 / 2.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use tool_0::diag::Diagnostic;
use tool_0::toon::{Toon, V};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const DESCRIPTION: &str = "Compiles a TOML character file into a rigged, skinned GLB";
const COMPILE_USAGE: &str = "tool-0 compile <file.toml> [--out <file.glb>]";
const PREVIEW_USAGE: &str = "tool-0 preview <file.toml> [--out <file.png>]";

/// Exit status and stdout text.
type Outcome = (u8, String);

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (code, out) = run(&args);
    print!("{out}");
    ExitCode::from(code)
}

fn run(args: &[String]) -> Outcome {
    match args.first().map(String::as_str) {
        None => (0, home()),
        Some("-v" | "-V" | "--version") => (0, format!("{VERSION}\n")),
        Some("-h" | "--help") => (0, top_help()),
        Some("compile") => compile_cmd(&args[1..]),
        Some("preview") => preview_cmd(&args[1..]),
        Some(flag) if flag.starts_with('-') => usage_error(
            &format!("unknown flag {flag}"),
            "valid flags: --help, --version; commands: compile, preview",
        ),
        Some(other) => usage_error(
            &format!("unknown command `{other}`"),
            "valid commands: compile, preview. Run `tool-0 --help` for details",
        ),
    }
}

fn usage_error(error: &str, help: &str) -> Outcome {
    let mut t = Toon::new();
    t.kv(0, "error", error).kv(0, "help", help);
    (2, t.finish())
}

fn plain_error(error: &str, help: &str) -> Outcome {
    let mut t = Toon::new();
    t.kv(0, "error", error).kv(0, "help", help);
    (1, t.finish())
}

/// Collapses the home directory to `~`.
fn display_path(p: &Path) -> String {
    let s = p.display().to_string();
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_default();
    if !home.is_empty() && s.starts_with(&home) {
        format!("~{}", &s[home.len()..])
    } else {
        s
    }
}

/// Character files in the current directory: `*.toml` with a `meta.name`.
fn character_files() -> Vec<(String, String)> {
    let Ok(entries) = std::fs::read_dir(".") else {
        return Vec::new();
    };
    let mut found: Vec<(String, String)> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .filter_map(|p| {
            let text = std::fs::read_to_string(&p).ok()?;
            let table: toml::Table = text.parse().ok()?;
            let name = table.get("meta")?.get("name")?.as_str()?.to_string();
            Some((p.file_name()?.to_string_lossy().into_owned(), name))
        })
        .collect();
    found.sort();
    found
}

fn home() -> String {
    let mut t = Toon::new();
    let bin = std::env::current_exe()
        .map(|p| display_path(&p))
        .unwrap_or_else(|_| "tool-0".to_string());
    t.kv(0, "bin", bin)
        .kv(0, "description", DESCRIPTION)
        .kv(0, "version", VERSION);
    let files = character_files();
    if files.is_empty() {
        t.kv(0, "characters", "0 character files (*.toml with [meta]) in this directory");
        t.lines(0, "help", &["Run `tool-0 compile --help` to see the file format and examples".to_string()]);
    } else {
        let rows: Vec<Vec<V>> = files
            .iter()
            .map(|(f, n)| vec![V::from(f), V::from(n)])
            .collect();
        t.table(0, "characters", &["file", "name"], &rows);
        t.lines(
            0,
            "help",
            &[
                "Run `tool-0 compile <file>` to build a GLB next to the file".to_string(),
                "Run `tool-0 compile --help` for flags and examples".to_string(),
            ],
        );
    }
    t.finish()
}

fn top_help() -> String {
    let mut t = Toon::new();
    t.kv(0, "usage", "tool-0 <command> [flags]")
        .kv(0, "description", DESCRIPTION)
        .table(
            0,
            "commands",
            &["name", "does"],
            &[
                vec![V::from("compile"), V::from("Validate a character file and write a rigged GLB")],
                vec![
                    V::from("preview"),
                    V::from("Draw a character file as two PNG contact sheets: views and close-ups; bend poses and expressions"),
                ],
            ],
        )
        .table(
            0,
            "flags",
            &["flag", "does"],
            &[
                vec![V::from("--help"), V::from("Show help; works after any command")],
                vec![V::from("--version"), V::from("Print the version (-v, -V)")],
            ],
        );
    t.finish()
}

/// `tool-0 preview`: compiles the file and draws it, writing two PNGs.
fn preview_cmd(args: &[String]) -> Outcome {
    let mut file: Option<String> = None;
    let mut out: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--help" || a == "-h" {
            let mut t = Toon::new();
            t.kv(0, "usage", PREVIEW_USAGE)
                .kv(0, "description", "Compiles the file and draws it on the CPU: <out> holds front, side, back, three-quarter, face and hand; <out stem>.poses.png the bend test's worst poses and the face expressions. Back faces are not drawn, so a part built inside out shows as a hole.")
                .table(
                    0,
                    "flags",
                    &["flag", "does"],
                    &[vec![V::from("--out <path>"), V::from("Where to write the contact sheet (default: <file>.preview.png)")]],
                );
            return (0, t.finish());
        } else if a == "--out" {
            match args.get(i + 1) {
                Some(v) if !v.starts_with("--") && !v.is_empty() => {
                    out = Some(v.clone());
                    i += 1;
                }
                _ => return usage_error("--out needs a path", PREVIEW_USAGE),
            }
        } else if let Some(v) = a.strip_prefix("--out=") {
            if v.is_empty() {
                return usage_error("--out needs a path", PREVIEW_USAGE);
            }
            out = Some(v.to_string());
        } else if a.starts_with('-') {
            return usage_error(
                &format!("unknown flag {a} for `preview`"),
                "valid flags for `preview`: --out <path> (--help always allowed)",
            );
        } else if file.is_none() {
            file = Some(a.to_string());
        } else {
            return usage_error(&format!("unexpected argument `{a}`; preview takes one file"), PREVIEW_USAGE);
        }
        i += 1;
    }
    let Some(file) = file else {
        return usage_error("preview needs a character file", PREVIEW_USAGE);
    };
    let source = match std::fs::read_to_string(&file) {
        Ok(s) => s,
        Err(e) => {
            return plain_error(
                &format!("cannot read `{file}`: {e}"),
                "Run `tool-0` to list character files in this directory",
            );
        }
    };
    let (build, scene) = match tool_0::compile_scene(&source) {
        Ok(b) => b,
        Err(errors) => {
            let mut t = Toon::new();
            let n = errors.len();
            t.kv(0, "error", format!("{file} has {n} problem{}; nothing drawn", if n == 1 { "" } else { "s" }))
                .table(0, "errors", &DIAG_COLS, &diag_rows(&errors))
                .lines(0, "help", &[format!("Run `tool-0 preview {file}` again after fixing")]);
            return (1, t.finish());
        }
    };
    let sheet_path = out.map(PathBuf::from).unwrap_or_else(|| Path::new(&file).with_extension("preview.png"));
    let stem = sheet_path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let poses_path = sheet_path.with_file_name(format!("{}.poses.png", stem.trim_end_matches(".preview")));
    if let Some(dir) = sheet_path.parent().filter(|d| !d.as_os_str().is_empty())
        && let Err(e) = std::fs::create_dir_all(dir)
    {
        return plain_error(&format!("cannot create folder `{}`: {e}", dir.display()), "pick another --out path");
    }
    let sheet = tool_0::preview::contact_sheet(&scene);
    let poses = tool_0::preview::pose_sheet(&scene);
    for (path, img) in [(&sheet_path, &sheet), (&poses_path, &poses)] {
        if let Err(e) = std::fs::write(path, img.png()) {
            return plain_error(&format!("cannot write `{}`: {e}", path.display()), "pick another --out path");
        }
    }
    let mut t = Toon::new();
    t.kv(0, "status", if build.warnings.is_empty() { "ok" } else { "ok_with_warnings" })
        .kv(0, "character", &build.name)
        .kv(0, "contact_sheet", sheet_path.display().to_string())
        .kv(0, "contact_sheet_px", format!("{}x{}", sheet.width, sheet.height))
        .kv(0, "poses_sheet", poses_path.display().to_string())
        .kv(0, "poses_sheet_px", format!("{}x{}", poses.width, poses.height))
        .kv(0, "tris", build.report.tris);
    if !build.warnings.is_empty() {
        t.table(0, "warnings", &DIAG_COLS, &diag_rows(&build.warnings));
    }
    (0, t.finish())
}

fn compile_help() -> String {
    let mut t = Toon::new();
    t.kv(0, "usage", COMPILE_USAGE)
        .kv(
            0,
            "description",
            "Validates the character file, builds the mesh around its skeleton, binds it, checks budgets, and writes a GLB",
        )
        .table(
            0,
            "args",
            &["name", "required", "about"],
            &[vec![V::from("file"), V::from("yes"), V::from("Character file (TOML)")]],
        )
        .table(
            0,
            "flags",
            &["flag", "default", "about"],
            &[
                vec![V::from("--out <path>"), V::from("<file>.glb"), V::from("Where to write the GLB")],
                vec![V::from("--help"), V::from(""), V::from("Show this help")],
            ],
        )
        .table(
            0,
            "sections",
            &["section", "holds"],
            &[
                vec![V::from("[meta]"), V::from("name, target_height_m, tri_budget (optional, 1-50000; default 50000), subdivisions (optional, 1-4; default 1 when parts use \"oval\", else 2), lods (optional, 1-4; default 1): detail levels exported, the full mesh first, each about half the triangles of the one before (MSFT_lod)")],
                vec![V::from("[[skeleton.joints]]"), V::from("id, parent (\"root\" or an earlier joint), pos [x,y,z] in metres relative to parent; +Y up, +Z front, +X the character's left; mirror_x, twist, spring, helper (optional)")],
                vec![V::from("helper"), V::from("on a joint: { joint = a sibling joint (same parent) that drives it, share = 0-1 of its turn (default 0.5) }; a helper bone, such as one a pauldron rides on, follows its driver part of the way (glTF extras: helper)")],
                vec![V::from("twist"), V::from("on a joint with one child: 1 to 4 twist bones along its bone, named <id>_twist<k>, that turn with the child by shares; spreads a twisting forearm or shin")],
                vec![V::from("spring"), V::from("on a joint with a child: { stiffness 0-4 (default 1), drag 0-1 (default 0.4), gravity 0-10 (default 0) }; it and the joints below it swing behind motion in engines that read it (glTF extras)")],
                vec![V::from("mirror_x"), V::from("on a joint: also build its mirror across x = 0, with its children; the id ends in _l or _r and the mirror swaps it")],
                vec![V::from("[[parts]]"), V::from("id, kind = \"sweep\", \"sheet_membrane\", \"offset_shell\", \"curve_array\" or \"wrap_strap\", bind, material, mirror_x (optional), then the kind's fields")],
                vec![V::from("sweep"), V::from("joints (neighbours in the skeleton, each the parent or a child of the one before, so a body can run from a tail's tip through the hips to the head) and sections; or joints = [one joint], path = [[x,y,z], ...] in metres relative to it, and sections (rigid)")],
                vec![V::from("bind"), V::from("\"rigid\" (all follow one joint), \"chain\" (blend along the joints), \"segments\" (each bone's stretch rigid, bending only within a section's radius of each joint) or \"smooth\" (chain weights softened over the surface as far as the part is thick, so shoulders and hips bend softly where a joined limb meets the body); on an offset_shell, \"rigid\" or \"follow\"")],
                vec![V::from("join"), V::from("on a sweep: the id of a sweep (oval sections, even corners) to build it into as one surface; a hole is cut where its centre line leaves that sweep; its sections need an even oval (oval_6, oval_8) and its first joint must hang from the bone it meets; or { part = <id>, at = \"side\" (default) or \"hip\" }")],
                vec![V::from("hip"), V::from("join = { part = <body>, at = \"hip\" } on a mirrored leg: the pair leaves the end of the body that its centre line crosses, around a crotch, instead of through holes in its side; the body needs a multiple of 4 corners, the leg at least half of them plus 2")],
                vec![V::from("end"), V::from("on a sweep: \"cap\" (default) or \"point\", which narrows to a sharp tip at t = 1 (the last section must come before it)")],
                vec![V::from("claw"), V::from("on a sweep: { length = each hook in metres, spread = degrees between the two hooks (default 40), curl = degrees each bends (default 90), toward = [x,y,z] direction they bend (default down) }; splits the end into two hooked points")],
                vec![V::from("paw"), V::from("on a sweep: { digits 2-6, length = metres, or a list with one per digit, spread = degrees across the fan (default 60), curl = degrees each bends toward the sole (default 30), toward = [x,y,z] the sole faces (default down), tip = \"point\" or \"round\" (default point) }; the sections need oval_<2*digits+2> and one at t = 1, where the knuckles are")],
                vec![V::from("mitten"), V::from("on a sweep: { length = wrist to fingertips in metres, scale = [half-width, half-thickness] of the palm, palm = 0.2-0.8 share before the knuckles (default 0.5), curl = degrees the fingers bend (default 20), toward = [x,y,z] the palm faces, thumb = { length, spread = degrees out from the hand (default 45), curl (default 20) } }; makes joints <hand>_fingers and <hand>_thumb that close the hand (glTF extras: grip axis); the sections need an even oval of 8 or more and one at t = 1")],
                vec![V::from("hand"), V::from("on a sweep: { length = wrist to the longest fingertip in metres, scale = [half-width, half-thickness] of the palm, palm = 0.2-0.8 share before the knuckles (default 0.5), fingers = 1-4 (default 4), lengths = one per finger (optional), spread = degrees across the fingers (default 12), curl = degrees each bends (default 30), toward = [x,y,z] the palm faces, thumb = { length, spread, curl } }; makes three joints a digit, <hand>_index1 ... <hand>_thumb3, that close the hand (glTF extras: grip axis); the sections need an oval of 6 or more and one at t = 1")],
                vec![V::from("sections"), V::from("{ t = 0..1 along the spine, poly = \"oval\" (tool-0 picks corners and rings from the part's size), \"oval_<n>\" (n 3-64) or \"rect\", scale = [half-width, half-depth], crease (optional) }; every section of a part has the same poly")],
                vec![V::from("scale"), V::from("[0] runs along +X, or along +Z where the spine runs along X; [1] is the other axis across the spine")],
                vec![V::from("crease"), V::from("0 to 4: on a section, bevels the ring of edges round it; 0 is smooth and each step halves the bevel")],
                vec![V::from("corner_crease"), V::from("0 to 4, on a sweep of rect sections: bevels its 4 corners along the spine")],
                vec![V::from("sheet_membrane"), V::from("a thin sheet such as a fin: attach, rays, solidify; bind = \"chain\" follows its host, \"rigid\" takes joints = [one joint]; or a cloth")],
                vec![V::from("cloth"), V::from("on a sheet_membrane with bind = \"chain\" and joints = [the joint it hangs from], such as a cape: { part = a sweep, top = [[t, angle], ...] along its top edge, length in metres, columns = 2-16 (default 7), rows = 1-12 (default 5), thickness, lift = gap from the sweep (default 0.03), flare = 0-2 how far the bottom spreads, as a share of the length (default 0), spring = { stiffness, drag, gravity } (optional) }; makes columns of spring joints <id>_<column>_<row> hanging straight down, the sheet between them blending their weights")],
                vec![V::from("wing"), V::from("on a sheet_membrane with bind = \"chain\" and joints = [the joint it hinges on], such as a moth's wing: { span = [x,y,z] along its leading edge, toward = [x,y,z] the trailing edge, outline = [[along span, toward], ...] the far edge in metres from the hinge, leading edge first, each point further round (2-16), rows = 1-6 joints along each vein (default 2), thickness, base = metres out from the hinge it starts (default 0.02), camber = -0.5 to 0.5 how far each vein bows (default 0), spring (optional), spots = [{ at = [along, toward], radius, colors = [\"#RRGGBB\", ...] rings from the outside in }] and stripes = [{ from, to, width, color }] painted on with [textures] (optional) }; makes a chain of spring joints <id>_<vein>_<row> along each vein, mirrored ones <id>_<vein>_<row>_l and _r")],
                vec![V::from("plume"), V::from("on a sweep: { from = 0-0.85 where the barbs start (default 0.15), count = 2-40 barbs in each row, length and width of the longest barb in metres, angle = 0-80 degrees they lean toward the tip (default 45), spread = 0-180 degrees between the two rows (default 150) }; two rows of barbs, such as a feathered antenna, each moving with the sweep where it is rooted")],
                vec![V::from("attach"), V::from("{ part = a sweep, angle = degrees round its spine: 0 the character's left, 90 up, 180 right, 270 down }")],
                vec![V::from("rays"), V::from("[{ from = [t, out], to = [t, out] }, ...] in order across the sheet; t along the host (may pass its ends), out metres from its spine; every from inside the host")],
                vec![V::from("solidify"), V::from("{ thickness = full thickness in metres, rim_crease = 0-4 on a shell's edges (optional) }")],
                vec![V::from("offset_shell"), V::from("a plate laid over a sweep, such as armor: region, solidify; bind = \"follow\" (each vertex moves as the skin under it) or \"rigid\" with joints = [one joint]")],
                vec![V::from("cover"), V::from("on an offset_shell, instead of region: { offset = gap in metres above the skin and the covers listed before it, over = [{ part, t = [from, to], angle = [from, to] (optional), mirror (optional) }, ...] }; covers ranges of the body and limbs joined into it, such as clothes and armour; built on the finished skin, with bind = \"follow\" each vertex moving as the skin under it, or bind = \"rigid\" on one joint (its mirror on the other side); each end moves to the nearest ring built; rim_crease rounds its hem (0 round, 4 flat); a mirrored limb's mirror is covered too unless mirror = false, and naming the mirror (arm_r) covers that side only; skin, and any cover, deep under a later cover is left out")],
                vec![V::from("wrap_strap"), V::from("a band round the body, such as a belt or a baldric: bind = \"follow\", strap = { part = a sweep, path = [[t, angle], ...] (3 or more, angles rising, within one turn; the band runs through them and back to the first), width, thickness, gap = above the skin and covers there (default 0.001) }; lies on the outermost layer and moves with the skin under it")],
                vec![V::from("curve_array"), V::from("chunks such as hair or brows: joints = [one joint], bind = \"rigid\", array = { part = a sweep, curve = [[t, angle], ...] where the roots lie, count, length, width, thickness, lift = gap above the surface (default 0), swing = degrees off straight down (default 0) }; length, width and swing take one value or [first, last]")],
                vec![V::from("region"), V::from("{ part = a sweep with oval sections, t = [from, to] along it, angle = [from, to] degrees round its spine (0 the character's left, 90 up, or forward on an upright spine), offset = gap above its surface in metres }")],
                vec![V::from("[head]"), V::from("part = the head sweep, eyes and mouth (optional): sockets cut into it; rig = true adds a face rig: up to 70 bones under the head placed from the eyes and mouth (brows, forehead, cheeks, nose, lips, chin, lid corners, the eyeballs), weighted over the face, with five expressions (smile, frown, surprise, anger, sad) in the head node's glTF extras: face = { bones, expressions = { name: [{ joint, translation, rotation }] } }")],
                vec![V::from("eyes"), V::from("{ t, angle = where the left eye sits (its mirror is made), radius, depth in metres, material, eyeball = { material, size = 0-0.95 of the radius (default 0.8), iris = { material, size (default 0.5) }, pupil = { material, size = share of the iris (default 0.45) }, bulge = 0-0.8 share of the eyeball standing out of the head, as a compound eye's (optional; no lids) } (optional), lids = { open = 0.2-1 (default 0.85) } (optional; needs an eyeball; makes joints lid_upper_l and lid_lower_l and their mirrors, glTF extras: blink) }")],
                vec![V::from("mouth"), V::from("{ t, angle, size = [half-width, half-height], depth in metres, material, jaw = joint (optional, hangs from the head's joint; the head below the mouth follows it, so the mouth opens), lips = { thickness = 0-1.5 of the half-height, material (optional) } (optional) }")],
                vec![V::from("mirror_x"), V::from("on a part: also build its mirror image on the mirrored joints; the id ends in _l or _r")],
                vec![V::from("[palette]"), V::from("primary, secondary, accent = \"#RRGGBB\" (optional; a material's base may name one), gradient = [feet, head] brightness (default [0.82, 1]), clamp = [darkest, brightest] colour value (default [0.08, 0.95]), crevices = 0-1 (default 0.55), edges = 0-1 (default 0.15); bakes shading into vertex colours (COLOR_0)")],
                vec![V::from("[materials.<name>]"), V::from("base = \"#RRGGBB\" or a palette colour's name, roughness 0-1 (default 0.5), metallic 0-1 (default 0), pattern (optional); with [textures]: detail = \"cloth\", \"quilted\", \"leather\", \"hammered\", \"chainmail\", \"fur\", \"scales\" or \"facets\" (on an eyeball, a compound eye), wear = 0-1 how bright its edges are worn, emissive = \"#RRGGBB\" the colour it glows (all optional)")],
                vec![V::from("[textures]"), V::from("size = 256, 512, 1024 or 2048, normal = 0-4 depth of the detail (default 1): bakes every part into one atlas with a colour map, occlusion-roughness-metal map, normal map and, if a material glows, an emissive map; shading comes from the palette (its defaults without one); eyeballs, irises and pupils instead take one 256 eye texture, the same on every character, tinted by their material")],
                vec![V::from("pattern"), V::from("{ kind = \"bands\", color = \"#RRGGBB\", count = bands along each part (1-256), width = 0-1 of each repeat }")],
                vec![V::from("[[pose.targets]]"), V::from("joint (end of a limb, such as a hand or foot), pos [x,y,z] in world metres, pole [x,y,z] (optional), mirror_x (optional)")],
                vec![V::from("pose"), V::from("turns the two joints above the target joint so it reaches pos; the target joint keeps its world rotation; pole is the way the middle joint bends, needed if the limb is straight")],
            ],
        )
        .lines(
            0,
            "examples",
            &[
                "tool-0 compile slime_blob.toml".to_string(),
                "tool-0 compile slime_blob.toml --out build/slime_blob.glb".to_string(),
            ],
        );
    t.finish()
}

fn diag_rows(diags: &[Diagnostic]) -> Vec<Vec<V>> {
    diags
        .iter()
        .map(|d| {
            vec![
                V::from(d.code),
                V::from(&d.path),
                V::from(&d.problem),
                V::from(&d.fix),
            ]
        })
        .collect()
}

const DIAG_COLS: [&str; 4] = ["code", "path", "problem", "fix"];

fn compile_cmd(args: &[String]) -> Outcome {
    let mut file: Option<String> = None;
    let mut out: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--help" || a == "-h" {
            return (0, compile_help());
        } else if a == "--out" {
            match args.get(i + 1) {
                Some(v) if !v.starts_with("--") && !v.is_empty() => {
                    out = Some(v.clone());
                    i += 1;
                }
                _ => return usage_error("--out needs a path", COMPILE_USAGE),
            }
        } else if let Some(v) = a.strip_prefix("--out=") {
            if v.is_empty() {
                return usage_error("--out needs a path", COMPILE_USAGE);
            }
            out = Some(v.to_string());
        } else if a.starts_with('-') {
            return usage_error(
                &format!("unknown flag {a} for `compile`"),
                "valid flags for `compile`: --out <path> (--help always allowed)",
            );
        } else if file.is_none() {
            file = Some(a.to_string());
        } else {
            return usage_error(
                &format!("unexpected argument `{a}`; compile takes one file"),
                COMPILE_USAGE,
            );
        }
        i += 1;
    }
    let Some(file) = file else {
        return usage_error("compile needs a character file", COMPILE_USAGE);
    };

    let source = match std::fs::read_to_string(&file) {
        Ok(s) => s,
        Err(e) => {
            let why = match e.kind() {
                std::io::ErrorKind::NotFound => "file not found".to_string(),
                std::io::ErrorKind::InvalidData => "file is not UTF-8 text".to_string(),
                _ => e.to_string(),
            };
            return plain_error(
                &format!("cannot read `{file}`: {why}"),
                "Run `tool-0` to list character files in this directory",
            );
        }
    };

    let build = match tool_0::compile(&source) {
        Ok(b) => b,
        Err(errors) => {
            let mut t = Toon::new();
            let n = errors.len();
            t.kv(
                0,
                "error",
                format!(
                    "{file} has {n} problem{}; no GLB written",
                    if n == 1 { "" } else { "s" }
                ),
            )
            .table(0, "errors", &DIAG_COLS, &diag_rows(&errors))
            .lines(0, "help", &[format!("Run `tool-0 compile {file}` again after fixing")]);
            return (1, t.finish());
        }
    };

    let out_path = out.map(PathBuf::from).unwrap_or_else(|| Path::new(&file).with_extension("glb"));
    if let Some(dir) = out_path.parent().filter(|d| !d.as_os_str().is_empty())
        && let Err(e) = std::fs::create_dir_all(dir) {
            return plain_error(
                &format!("cannot create folder `{}`: {e}", dir.display()),
                "pick another --out path",
            );
        }
    if let Err(e) = std::fs::write(&out_path, &build.glb) {
        return plain_error(
            &format!("cannot write `{}`: {e}", out_path.display()),
            "pick another --out path",
        );
    }

    let r = &build.report;
    let mut t = Toon::new();
    t.kv(0, "status", if build.warnings.is_empty() { "ok" } else { "ok_with_warnings" })
        .kv(0, "glb", out_path.display().to_string())
        .kv(0, "glb_bytes", build.glb.len())
        .kv(0, "character", &build.name);
    t.obj(0, "budgets")
        .kv(1, "tris", r.tris)
        .kv(1, "tris_max", r.tri_budget)
        .kv(1, "bones", r.bones)
        .kv(1, "bones_max", r.bones_max)
        .kv(1, "influences", r.influences)
        .kv(1, "influences_max", r.influences_max);
    if let Some(n) = r.face_bones {
        t.kv(1, "face_bones", n).kv(1, "face_bones_max", tool_0::file::MAX_FACE_BONES);
    }
    t.obj(0, "geometry")
        .kv(1, "parts", r.parts)
        .kv(1, "vertices", r.vertices)
        .kv(1, "subdivisions", r.subdivisions);
    if let Some(mm) = r.tolerance_mm {
        t.kv(1, "surface_tolerance_mm", (mm * 1000.0).round() / 1000.0);
    }
    t.kv(1, "height_m", r.height_m)
        .kv(1, "target_height_m", r.target_height_m)
        .kv(1, "non_manifold_edges", r.non_manifold_edges)
        .kv(1, "degenerate_tris", r.degenerate_tris);
    t.obj(0, "surface")
        .kv(1, "uv_sets", 1usize)
        .kv(1, "textures", r.textures)
        .kv(1, "texture_px", if r.textures > 0 { r.texture_size } else { 0 })
        .kv(1, "texture_px_max", tool_0::file::TEXTURE_SIZES[tool_0::file::TEXTURE_SIZES.len() - 1]);
    if let Some(eye) = r.eye_texture {
        t.kv(1, "eye_texture_px", eye).kv(1, "eye_texture", "shared");
    }
    if let (Some(mm), Some((charts, projected))) = (r.texel_mm, r.charts) {
        t.kv(1, "texel_mm", (mm * 1000.0).round() / 1000.0)
            .kv(1, "charts", charts)
            .kv(1, "charts_box_projected", projected);
    }
    if !r.lod_tris.is_empty() {
        t.obj(0, "lods");
        for (k, n) in r.lod_tris.iter().enumerate() {
            t.kv(1, &format!("lod{}_tris", k + 1), *n);
        }
    }
    if let (Some(pinch), Some(overlap)) = (r.bend.worst_pinch(), r.bend.worst_overlap()) {
        let [shortest, longest] = r.bend.stretch();
        t.obj(0, "bend")
            .kv(1, "joints_tested", r.bend.joints.len())
            .kv(1, "worst_pinch", pinch.pinch)
            .kv(1, "worst_pinch_joint", &build.joint_ids[pinch.joint])
            .kv(1, "most_overlaps", overlap.overlaps);
        if overlap.overlaps > 0 {
            t.kv(1, "most_overlaps_joint", &build.joint_ids[overlap.joint]);
        }
        if let Some(shells) = r.bend.worst_shell_overlap().filter(|_| r.shells > 0) {
            t.kv(1, "most_shell_overlaps", shells.shell_overlaps);
            if shells.shell_overlaps > 0 {
                t.kv(1, "most_shell_overlaps_joint", &build.joint_ids[shells.joint]);
            }
        }
        t.kv(1, "shortest_edge", shortest)
            .kv(1, "longest_edge", longest);
    }
    {
        let worst = r.facing.iter().max_by(|a, b| {
            let share = |f: &(String, u32, u32)| if f.1 == 0 { 0.0 } else { f64::from(f.2) / f64::from(f.1) };
            share(a).total_cmp(&share(b))
        });
        t.obj(0, "facing").kv(1, "parts_checked", r.facing.len());
        if let Some(w) = worst {
            let share = if w.1 == 0 { 0.0 } else { f64::from(w.2) / f64::from(w.1) };
            t.kv(1, "most_back_faces", &w.0).kv(1, "back_face_share", (share * 10000.0).round() / 10000.0);
        }
        let rows: Vec<Vec<V>> = r
            .facing
            .iter()
            .filter(|f| f.2 > 0)
            .map(|f| vec![V::from(f.0.as_str()), V::from(f.1), V::from(f.2)])
            .collect();
        if !rows.is_empty() {
            t.table(1, "parts_with_back_faces", &["part", "hits", "back"], &rows);
        }
    }
    if !r.bend.expressions.is_empty() {
        let rows: Vec<Vec<V>> = r
            .bend
            .expressions
            .iter()
            .map(|e| vec![V::from(e.name), V::from(e.stretch[0]), V::from(e.stretch[1]), V::from(e.overlaps)])
            .collect();
        t.table(0, "expressions", &["name", "shortest_edge", "longest_edge", "overlaps"], &rows);
    }
    if r.pose_targets > 0 {
        t.obj(0, "pose")
            .kv(1, "targets", r.pose_targets)
            .kv(1, "largest_miss_m", r.pose_miss_m)
            .kv(1, "lowest_point_m", r.ground_m);
    }
    if build.warnings.is_empty() {
        t.kv(0, "warnings", 0usize);
    } else {
        t.table(0, "warnings", &DIAG_COLS, &diag_rows(&build.warnings));
    }
    (0, t.finish())
}
