//! End-to-end: the example characters compile, stay in budget, and are
//! deterministic.

const SLIME: &str = include_str!("../examples/slime_blob.toml");
const SNAKE: &str = include_str!("../examples/snake.toml");
const FISH: &str = include_str!("../examples/fish.toml");
const ROBOT: &str = include_str!("../examples/robot.toml");
const BEETLE: &str = include_str!("../examples/beetle.toml");
const LIZARD: &str = include_str!("../examples/lizard.toml");
const GOLEM: &str = include_str!("../examples/golem.toml");
const ADVENTURER: &str = include_str!("../examples/adventurer.toml");
const KNIGHT: &str = include_str!("../examples/knight.toml");
const MOTH: &str = include_str!("../examples/moth_knight.toml");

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
fn golem_compiles_with_hips_mittens_a_face_and_armor() {
    let build = tool_0::compile(GOLEM).expect("example must compile");
    let r = &build.report;
    assert!(build.warnings.is_empty(), "{:?}", build.warnings);
    assert!(r.tris <= r.tri_budget as usize);
    // 20 joints (7 of them mirrored), a twist bone in each forearm, a finger
    // and a thumb joint in each mitten, and the root.
    assert_eq!(r.bones, 27);
    assert_eq!(r.influences, 4);
    // Body, legs, arms and mittens are one closed surface; so are the head
    // with its sockets, the eyeballs and each plate.
    assert_eq!(r.non_manifold_edges, 0);
    assert_eq!(r.degenerate_tris, 0);
    assert!((r.height_m - r.target_height_m).abs() / r.target_height_m < 0.05);
    assert_glb_header(&build.glb);
    for id in ["hand_fingers_l", "hand_thumb_l", "hand_fingers_r", "hand_thumb_r", "jaw"] {
        assert!(build.joint_ids.iter().any(|j| j == id), "{id}");
    }
    let json = json(&build.glb);
    assert_eq!(json.matches(r#""grip":{"axis":["#).count(), 4);
    assert_eq!(json.matches("pbrMetallicRoughness").count(), 5);
    // A chest plate, two shoulder plates and two shin guards, each following
    // the skin it covers: bending a joint 45 degrees pushes few of their
    // triangles through that skin (rigid plates at this density: about 300).
    assert_eq!(r.shells, 5);
    let worst = r.bend.worst_shell_overlap().unwrap();
    assert!(worst.shell_overlaps <= 80, "{} at joint {}", worst.shell_overlaps, build.joint_ids[worst.joint]);
    // tool-0 chose every part's corners, within the cap.
    assert!(r.tolerance_mm.is_some());
    assert!(r.tris > 30_000 && r.tris <= 50_000, "{}", r.tris);
}

#[test]
fn adventurer_compiles_with_hands_a_face_clothes_hair_and_shading() {
    let build = tool_0::compile(ADVENTURER).expect("example must compile");
    let r = &build.report;
    assert!(build.warnings.is_empty(), "{:?}", build.warnings);
    assert!(r.tris <= r.tri_budget as usize && r.tris > 40_000, "{}", r.tris);
    // 22 joints (8 of them mirrored), a twist bone in each forearm, 15
    // finger and thumb joints in each hand, 4 lid joints, and the root.
    assert_eq!(r.bones, 58);
    assert_eq!(r.influences, 4);
    // Skin deep under the clothes is left out; every other edge is shared
    // by two triangles.
    assert_eq!(r.non_manifold_edges, 0);
    assert_eq!(r.degenerate_tris, 0);
    assert!((r.height_m - r.target_height_m).abs() / r.target_height_m < 0.05);
    assert_glb_header(&build.glb);
    for id in ["hand_thumb1_l", "hand_index3_l", "hand_pinky3_r", "lid_upper_l", "lid_lower_r", "jaw"] {
        assert!(build.joint_ids.iter().any(|j| j == id), "{id}");
    }
    let json = json(&build.glb);
    assert_eq!(json.matches(r#""grip":{"axis":["#).count(), 30);
    assert_eq!(json.matches(r#""blink":{"axis":["#).count(), 4);
    // Every material's mesh carries the baked shading.
    let materials = json.matches("pbrMetallicRoughness").count();
    assert_eq!(materials, 12);
    assert_eq!(json.matches("COLOR_0").count(), materials);
    // Tunic, trousers, belt and hair cap.
    assert_eq!(r.shells, 4);
    // Lids, fingers and the jaw are bent through their own motions: nothing
    // stretches past four times its length. A closing lid folds the skin
    // at its crease, where the finest edges squeeze most.
    let [shortest, longest] = r.bend.stretch();
    assert!(shortest > 0.02 && longest < 4.0, "{shortest} {longest}");
}

#[test]
fn knight_compiles_with_layers_straps_a_cape_textures_and_detail_levels() {
    // A smaller atlas keeps the test quick; it bakes the same way.
    let build = tool_0::compile(&KNIGHT.replace("size = 2048", "size = 512")).expect("example must compile");
    let r = &build.report;
    assert!(build.warnings.is_empty(), "{:?}", build.warnings);
    assert!(r.tris <= r.tri_budget as usize && r.tris > 40_000, "{}", r.tris);
    assert_eq!(r.influences, 4);
    assert_eq!(r.non_manifold_edges, 0);
    assert_eq!(r.degenerate_tris, 0);
    assert_glb_header(&build.glb);
    // Nine covers: hose, gambeson, mail, breastplate, vambraces, greaves,
    // helm and two pauldrons.
    assert_eq!(r.shells, 9);
    let json = json(&build.glb);
    // Helper joints, and a spring on every joint of the cape's 7 columns.
    assert_eq!(json.matches(r#""helper":{"driver":"#).count(), 2);
    assert_eq!(build.joint_ids.iter().filter(|j| j.starts_with("cape_")).count(), 42);
    assert!(json.matches(r#""spring":{"#).count() >= 42);
    // One texture set: colour, occlusion-roughness-metal, normal and glow,
    // shared by every material but the eyes, which take the shared eye
    // texture; tangents instead of vertex colours.
    assert_eq!((r.textures, r.texture_size, r.eye_texture), (5, 512, Some(256)));
    assert_eq!(json.matches(r#""mimeType":"image/png""#).count(), 5);
    assert!(json.contains(r#""name":"shared_eye""#));
    let materials = json.matches("pbrMetallicRoughness").count();
    assert_eq!(json.matches("normalTexture").count(), materials - 3);
    assert_eq!(json.matches("emissiveTexture").count(), 1);
    assert!(json.matches("TANGENT").count() >= materials);
    assert!(!json.contains("COLOR_0"));
    // Three lower detail levels, each about half the one before.
    assert!(json.contains(r#""extensionsUsed":["MSFT_lod"]"#));
    assert_eq!(r.lod_tris.len(), 3);
    let mut before = r.tris;
    for &n in &r.lod_tris {
        assert!(n <= before / 2 + 2 && n * 10 >= before / 2 * 8, "{n} after {before}");
        before = n;
    }
}

#[test]
fn moth_knight_meets_every_budget_at_once() {
    // A smaller atlas keeps the test quick; it bakes the same way.
    let src = MOTH.replace("size = 2048", "size = 512");
    let build = tool_0::compile(&src).expect("example must compile");
    let r = &build.report;
    assert!(build.warnings.is_empty(), "{:?}", build.warnings);
    // Every budget: triangles, bones, face bones, bones per vertex.
    assert!(r.tris <= r.tri_budget as usize && r.tris > 40_000, "{}", r.tris);
    assert!(r.bones <= r.bones_max && r.bones > 150, "{}", r.bones);
    let face = r.face_bones.unwrap();
    assert!((40..=tool_0::file::MAX_FACE_BONES).contains(&face), "{face}");
    assert_eq!(r.influences, 4);
    assert_eq!(r.non_manifold_edges, 0);
    assert_eq!(r.degenerate_tris, 0);
    assert_glb_header(&build.glb);
    // One texture set, and the shared eye texture for the compound eyes.
    assert_eq!((r.textures, r.eye_texture), (4, Some(256)));
    let json = json(&build.glb);
    assert!(json.contains(r#""name":"shared_eye""#));
    // Two wings a side on spring veins, feathered antennae, a face rig.
    assert_eq!(build.joint_ids.iter().filter(|j| j.starts_with("forewing_") && j.ends_with("_l")).count(), 1 + 6 * 3);
    assert_eq!(build.joint_ids.iter().filter(|j| j.starts_with("hindwing_") && j.ends_with("_r")).count(), 1 + 5 * 3);
    assert!(json.matches(r#""spring":{"#).count() >= 2 * (18 + 15) + 2);
    for e in ["smile", "frown", "surprise", "anger", "sad"] {
        assert!(json.contains(&format!(r#""{e}":["#)), "{e}");
    }
    // Every expression keeps the skin whole: nothing folds through.
    assert_eq!(r.bend.expressions.len(), 5);
    assert!(r.bend.expressions.iter().all(|e| e.overlaps == 0), "{:?}", r.bend.expressions);
    // The same file gives the same bytes.
    assert_eq!(build.glb, tool_0::compile(&src).unwrap().glb);
}

#[test]
fn every_example_faces_outward() {
    // Rays from outside land on the front of every part's faces, cover by
    // cover over each limb: arms and sleeves were once built inside out.
    for (name, src) in [
        ("slime", SLIME),
        ("snake", SNAKE),
        ("fish", FISH),
        ("robot", ROBOT),
        ("beetle", BEETLE),
        ("lizard", LIZARD),
        ("golem", GOLEM),
        ("adventurer", ADVENTURER),
        ("knight", KNIGHT),
        ("moth knight", MOTH),
    ] {
        let build = tool_0::compile(src).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let facing = &build.report.facing;
        assert!(!facing.is_empty(), "{name}");
        for (part, hits, back) in facing {
            let share = f64::from(*back) / f64::from((*hits).max(1));
            assert!(share <= tool_0::facing::MAX_BACK_SHARE || *back < tool_0::facing::MIN_BACK_HITS, "{name}: {part} {back} of {hits}");
        }
        // Every limb is seen, and from the front.
        for (part, hits, back) in facing.iter().filter(|f| f.0.starts_with("arm_") || f.0.starts_with("leg_")) {
            assert!(*hits > 100 && f64::from(*back) < 0.01 * f64::from(*hits), "{name}: {part} {back} of {hits}");
        }
    }
}

#[test]
fn characters_finer_than_the_cap_allows_fill_it() {
    // Built as finely as the surface tolerance asks, these are over the
    // cap; tool-0 coarsens them until they fit, and stops close under it.
    for (name, src) in [("golem", GOLEM), ("adventurer", ADVENTURER), ("knight", KNIGHT), ("moth knight", MOTH)] {
        let r = tool_0::compile(src).unwrap_or_else(|e| panic!("{name}: {e:?}")).report;
        let fill = r.tris as f64 / f64::from(r.tri_budget);
        assert!((0.96..=1.0).contains(&fill), "{name}: {} of {}", r.tris, r.tri_budget);
    }
}

#[test]
fn shaped_files_give_identical_bytes() {
    for src in [ADVENTURER, MOTH] {
        assert_eq!(tool_0::compile(src).unwrap().glb, tool_0::compile(src).unwrap().glb);
    }
}

#[test]
fn same_file_gives_identical_bytes() {
    for src in [SLIME, SNAKE, FISH, ROBOT, BEETLE, LIZARD, GOLEM] {
        let a = tool_0::compile(src).unwrap().glb;
        let b = tool_0::compile(src).unwrap().glb;
        assert_eq!(a, b);
    }
}
