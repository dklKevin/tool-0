//! tool-0 command line. Output follows the AXI conventions (axi.md): TOON on
//! stdout for results and errors alike, no prompts, exit codes 0 / 1 / 2.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use tool_0::diag::Diagnostic;
use tool_0::toon::{Toon, V};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const DESCRIPTION: &str = "Compiles a TOML character file into a rigged, skinned GLB";
const COMPILE_USAGE: &str = "tool-0 compile <file.toml> [--out <file.glb>]";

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
        Some(flag) if flag.starts_with('-') => usage_error(
            &format!("unknown flag {flag}"),
            "valid flags: --help, --version; commands: compile",
        ),
        Some(other) => usage_error(
            &format!("unknown command `{other}`"),
            "valid commands: compile. Run `tool-0 --help` for details",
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
            &[vec![
                V::from("compile"),
                V::from("Validate a character file and write a rigged GLB"),
            ]],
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
                vec![V::from("[meta]"), V::from("name, target_height_m, tri_budget, subdivisions (1-4, default 2)")],
                vec![V::from("[[skeleton.joints]]"), V::from("id, parent (\"root\" or an earlier joint), pos [x,y,z] in metres relative to parent; +Y up, +Z front, +X the character's left; mirror_x, twist, spring (optional)")],
                vec![V::from("twist"), V::from("on a joint with one child: 1 to 4 twist bones along its bone, named <id>_twist<k>, that turn with the child by shares; spreads a twisting forearm or shin")],
                vec![V::from("spring"), V::from("on a joint with a child: { stiffness 0-4 (default 1), drag 0-1 (default 0.4), gravity 0-10 (default 0) }; it and the joints below it swing behind motion in engines that read it (glTF extras)")],
                vec![V::from("mirror_x"), V::from("on a joint: also build its mirror across x = 0, with its children; the id ends in _l or _r and the mirror swaps it")],
                vec![V::from("[[parts]]"), V::from("id, kind = \"sweep\" or \"sheet_membrane\", bind, material, mirror_x (optional), then the kind's fields")],
                vec![V::from("sweep"), V::from("joints (neighbours in the skeleton, each the parent or a child of the one before, so a body can run from a tail's tip through the hips to the head) and sections; or joints = [one joint], path = [[x,y,z], ...] in metres relative to it, and sections (rigid)")],
                vec![V::from("bind"), V::from("\"rigid\" (all follow one joint), \"chain\" (blend along the joints), \"segments\" (each bone's stretch rigid, bending only within a section's radius of each joint) or \"smooth\" (chain weights softened over the surface as far as the part is thick, so shoulders and hips bend softly where a joined limb meets the body)")],
                vec![V::from("join"), V::from("on a sweep: the id of a sweep (oval sections, even corners) to build it into as one surface; a hole is cut where its centre line leaves that sweep; its sections need an even oval (oval_6, oval_8) and its first joint must hang from the bone it meets")],
                vec![V::from("end"), V::from("on a sweep: \"cap\" (default) or \"point\", which narrows to a sharp tip at t = 1 (the last section must come before it)")],
                vec![V::from("claw"), V::from("on a sweep: { length = each hook in metres, spread = degrees between the two hooks (default 40), curl = degrees each bends (default 90), toward = [x,y,z] direction they bend (default down) }; splits the end into two hooked points")],
                vec![V::from("paw"), V::from("on a sweep: { digits 2-6, length = metres, or a list with one per digit, spread = degrees across the fan (default 60), curl = degrees each bends toward the sole (default 30), toward = [x,y,z] the sole faces (default down), tip = \"point\" or \"round\" (default point) }; the sections need oval_<2*digits+2> and one at t = 1, where the knuckles are")],
                vec![V::from("sections"), V::from("{ t = 0..1 along the spine, poly = \"oval_<n>\" (n 3-64) or \"rect\", scale = [half-width, half-depth], crease (optional) }; every section of a part has the same poly")],
                vec![V::from("scale"), V::from("[0] runs along +X, or along +Z where the spine runs along X; [1] is the other axis across the spine")],
                vec![V::from("crease"), V::from("0 to 4: on a section, bevels the ring of edges round it; 0 is smooth and each step halves the bevel")],
                vec![V::from("corner_crease"), V::from("0 to 4, on a sweep of rect sections: bevels its 4 corners along the spine")],
                vec![V::from("sheet_membrane"), V::from("a thin sheet such as a fin: attach, rays, solidify; bind = \"chain\" follows its host, \"rigid\" takes joints = [one joint]")],
                vec![V::from("attach"), V::from("{ part = a sweep, angle = degrees round its spine: 0 the character's left, 90 up, 180 right, 270 down }")],
                vec![V::from("rays"), V::from("[{ from = [t, out], to = [t, out] }, ...] in order across the sheet; t along the host (may pass its ends), out metres from its spine; every from inside the host")],
                vec![V::from("solidify"), V::from("{ thickness = full thickness in metres }")],
                vec![V::from("mirror_x"), V::from("on a part: also build its mirror image on the mirrored joints; the id ends in _l or _r")],
                vec![V::from("[materials.<name>]"), V::from("base = \"#RRGGBB\", roughness 0-1 (default 0.5), metallic 0-1 (default 0), pattern (optional)")],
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
    t.obj(0, "geometry")
        .kv(1, "parts", r.parts)
        .kv(1, "vertices", r.vertices)
        .kv(1, "subdivisions", r.subdivisions)
        .kv(1, "height_m", r.height_m)
        .kv(1, "target_height_m", r.target_height_m)
        .kv(1, "non_manifold_edges", r.non_manifold_edges)
        .kv(1, "degenerate_tris", r.degenerate_tris);
    t.obj(0, "surface")
        .kv(1, "uv_sets", 1usize)
        .kv(1, "textures", r.textures)
        .kv(1, "texture_px", if r.textures > 0 { r.texture_size } else { 0 });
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
        t.kv(1, "shortest_edge", shortest)
            .kv(1, "longest_edge", longest);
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
