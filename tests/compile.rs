//! End-to-end: the example characters compile, stay in budget, and are
//! deterministic.

const SLIME: &str = include_str!("../examples/slime_blob.toml");
const SNAKE: &str = include_str!("../examples/snake.toml");
const FISH: &str = include_str!("../examples/fish.toml");
const ROBOT: &str = include_str!("../examples/robot.toml");
const BEETLE: &str = include_str!("../examples/beetle.toml");
const LIZARD: &str = include_str!("../examples/lizard.toml");

/// The GLB's JSON chunk.
fn json(glb: &[u8]) -> String {
    let len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    String::from_utf8_lossy(&glb[20..20 + len]).to_string()
}

fn assert_glb_header(glb: &[u8]) {
    // Magic, version 2, total length.
    assert_eq!(&glb[0..4], b"glTF");
    assert_eq!(u32::from_le_bytes(glb[4..8].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize, glb.len());
}

#[test]
fn beetle_compiles_as_one_jointed_surface() {
    let build = tool_0::compile(BEETLE).expect("example must compile");
    let r = &build.report;
    assert!(build.warnings.is_empty(), "{:?}", build.warnings);
    assert!(r.tris <= r.tri_budget as usize);
    assert_eq!(r.bones, 35);
    // A leg's fillet mixes its body bone, its first joint and at most two more.
    assert!(r.influences >= 2 && r.influences <= 4, "{}", r.influences);
    // Body, legs and horn are one closed surface, split only by material.
    assert_eq!(r.non_manifold_edges, 0);
    assert_eq!(r.degenerate_tris, 0);
    assert!((r.height_m - r.target_height_m).abs() / r.target_height_m < 0.05);
    assert_eq!(json(&build.glb).matches("pbrMetallicRoughness").count(), 3);
    assert_glb_header(&build.glb);
}

#[test]
fn slime_blob_compiles_within_budget() {
    let build = tool_0::compile(SLIME).expect("example must compile");
    let r = &build.report;
    assert!(build.warnings.is_empty(), "{:?}", build.warnings);
    assert!(r.tris <= r.tri_budget as usize);
    assert_eq!(r.bones, 3);
    assert_eq!(r.influences, 1);
    assert_eq!(r.non_manifold_edges, 0);
    assert_eq!(r.degenerate_tris, 0);
    assert_eq!(r.textures, 0);
    assert!((r.height_m - r.target_height_m).abs() / r.target_height_m < 0.05);
    assert_glb_header(&build.glb);
}

#[test]
fn snake_compiles_with_chain_weights_and_a_texture() {
    let build = tool_0::compile(SNAKE).expect("example must compile");
    let r = &build.report;
    assert!(build.warnings.is_empty(), "{:?}", build.warnings);
    assert!(r.tris <= r.tri_budget as usize);
    assert_eq!(r.bones, 15);
    // Chain binding blends neighbouring bones: exactly two at most.
    assert_eq!(r.influences, 2);
    assert_eq!(r.non_manifold_edges, 0);
    assert_eq!(r.degenerate_tris, 0);
    assert_eq!(r.textures, 1);
    assert!((r.height_m - r.target_height_m).abs() / r.target_height_m < 0.10);
    assert_glb_header(&build.glb);
    // The PNG is embedded in the binary chunk.
    assert!(build.glb.windows(8).any(|w| w == b"\x89PNG\r\n\x1a\n"));
}

#[test]
fn fish_compiles_with_attached_and_mirrored_fins() {
    let build = tool_0::compile(FISH).expect("example must compile");
    let r = &build.report;
    assert!(build.warnings.is_empty(), "{:?}", build.warnings);
    assert!(r.tris <= r.tri_budget as usize);
    // 8 joints, the root, and the mirrored pectoral joint.
    assert_eq!(r.bones, 10);
    // Body and 5 fins, two of them mirrored.
    assert_eq!(r.parts, 8);
    assert_eq!(r.influences, 2);
    assert_eq!(r.non_manifold_edges, 0);
    assert_eq!(r.degenerate_tris, 0);
    assert_eq!(r.textures, 1);
    assert!((r.height_m - r.target_height_m).abs() / r.target_height_m < 0.10);
    assert_glb_header(&build.glb);
    assert!(json(&build.glb).contains("\"pec_fin_r\""));
    // Not posed: no joint carries a rotation.
    assert_eq!(r.pose_targets, 0);
    assert!(!json(&build.glb).contains("\"rotation\""));
}

#[test]
fn robot_compiles_rigid_bevelled_and_posed() {
    let build = tool_0::compile(ROBOT).expect("example must compile");
    let r = &build.report;
    assert!(build.warnings.is_empty(), "{:?}", build.warnings);
    assert!(r.tris <= r.tri_budget as usize);
    // 9 joints, 6 of them mirrored, and the root.
    assert_eq!(r.bones, 16);
    // Every part is rigid on one bone.
    assert_eq!(r.influences, 1);
    assert_eq!(r.non_manifold_edges, 0);
    assert_eq!(r.degenerate_tris, 0);
    assert!((r.height_m - r.target_height_m).abs() / r.target_height_m < 0.05);
    // Two hands and a foot reach their targets; the planted foot is on the ground.
    assert_eq!(r.pose_targets, 3);
    assert!(r.pose_miss_m < 1e-9, "{}", r.pose_miss_m);
    assert!(r.ground_m.abs() < 1e-6, "{}", r.ground_m);
    assert_glb_header(&build.glb);
    let json = json(&build.glb);
    assert_eq!(json.matches("\"rotation\"").count(), 9);
    assert_eq!(json.matches("\"pbrMetallicRoughness\"").count(), 7);
}

#[test]
fn lizard_compiles_soft_with_twist_and_spring_bones() {
    let build = tool_0::compile(LIZARD).expect("example must compile");
    let r = &build.report;
    assert!(build.warnings.is_empty(), "{:?}", build.warnings);
    assert!(r.tris <= r.tri_budget as usize);
    // 21 joints, 8 of them mirrored, 4 twist bones, and the root.
    assert_eq!(r.bones, 34);
    // Smooth weights blend up to four bones where a leg meets the body.
    assert_eq!(r.influences, 4);
    assert_eq!(r.non_manifold_edges, 0);
    assert_eq!(r.degenerate_tris, 0);
    assert!((r.height_m - r.target_height_m).abs() / r.target_height_m < 0.05);
    assert_glb_header(&build.glb);
    let json = json(&build.glb);
    assert_eq!(json.matches(r#""twist":{"driver""#).count(), 4);
    // The tail's first five joints carry springs; its tip has no bone after it,
    // but carries the setting too.
    assert_eq!(json.matches(r#""spring":{"stiffness":0.8"#).count(), 6);
    // Every joint whose bend moves skin is tested; none folds skin through
    // itself at 45 degrees.
    assert_eq!(r.bend.joints.len(), 25);
    assert_eq!(r.bend.worst_overlap().unwrap().overlaps, 0);
    let [shortest, longest] = r.bend.stretch();
    assert!(shortest > 0.3 && longest < 2.0, "{shortest} {longest}");
}

#[test]
fn same_file_gives_identical_bytes() {
    for src in [SLIME, SNAKE, FISH, ROBOT, BEETLE, LIZARD] {
        let a = tool_0::compile(src).unwrap().glb;
        let b = tool_0::compile(src).unwrap().glb;
        assert_eq!(a, b);
    }
}
