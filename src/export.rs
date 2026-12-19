//! GLB writer: one skinned mesh, its joints, its materials and their baked
//! textures (embedded PNGs).
//!
//! Layout: node 0 is the mesh, node 1 the root joint, then the file's joints
//! in file order. The bind pose has no joint rotations, so each inverse bind
//! matrix is a translation by minus the joint's world position. A posed
//! character's joints carry the pose as node rotations, so viewers show the
//! pose while the bind pose stays in the inverse bind matrices.

use std::collections::BTreeMap;

use gltf_json as json;
use json::validation::{Checked::Valid, USize64};
use json::{Index, accessor, buffer, material, mesh};

use crate::BuiltPart;
use crate::file::Character;
use crate::surface;
use crate::texture::Maps;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

fn srgb_to_linear(c: u8) -> f32 {
    let c = c as f64 / 255.0;
    let lin = if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    };
    lin as f32
}

struct Writer {
    root: json::Root,
    bin: Vec<u8>,
    buffer: Index<json::Buffer>,
}

impl Writer {
    fn view(&mut self, bytes: &[u8], target: Option<buffer::Target>) -> Index<buffer::View> {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let offset = self.bin.len();
        self.bin.extend_from_slice(bytes);
        self.root.push(buffer::View {
            buffer: self.buffer,
            byte_length: USize64::from(bytes.len()),
            byte_offset: Some(USize64::from(offset)),
            byte_stride: None,
            name: None,
            target: target.map(Valid),
            extensions: None,
            extras: Default::default(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn accessor(
        &mut self,
        bytes: &[u8],
        target: Option<buffer::Target>,
        count: usize,
        component: accessor::ComponentType,
        type_: accessor::Type,
        min: Option<json::Value>,
        max: Option<json::Value>,
    ) -> Index<json::Accessor> {
        let view = self.view(bytes, target);
        self.root.push(json::Accessor {
            buffer_view: Some(view),
            byte_offset: None,
            count: USize64::from(count),
            component_type: Valid(accessor::GenericComponentType(component)),
            extensions: None,
            extras: Default::default(),
            type_: Valid(type_),
            min,
            max,
            name: None,
            normalized: false,
            sparse: None,
        })
    }
}

/// Screen coverage at which each lower detail level takes over.
const LOD_COVERAGE: [f64; 3] = [0.5, 0.25, 0.12];

fn f32_bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

/// One primitive per material, parts sharing a material merged.
fn build_primitives(w: &mut Writer, parts: &[BuiltPart], materials: &[Index<json::Material>]) -> Vec<mesh::Primitive> {
    let mut by_material: BTreeMap<usize, Vec<&BuiltPart>> = BTreeMap::new();
    for p in parts {
        by_material.entry(p.material).or_default().push(p);
    }
    let mut primitives = Vec::new();
    for (mat, group) in by_material {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut joints = Vec::new();
        let mut weights = Vec::new();
        let mut colors: Vec<f32> = Vec::new();
        let shaded = group.iter().all(|p| !p.colors.is_empty());
        let mut tangents: Vec<f32> = Vec::new();
        let tangent = group.iter().all(|p| !p.tangents.is_empty());
        let mut indices: Vec<u32> = Vec::new();
        for p in group {
            if shaded {
                colors.extend(p.colors.iter().flat_map(|c| [c.x as f32, c.y as f32, c.z as f32]));
            }
            if tangent {
                for t in &p.tangents {
                    let d = glam::Vec3::new(t[0] as f32, t[1] as f32, t[2] as f32).normalize();
                    tangents.extend([d.x, d.y, d.z, t[3] as f32]);
                }
            }
            let base = (positions.len() / 3) as u32;
            for (v, n) in p.positions.iter().zip(&p.normals) {
                positions.extend([v.x as f32, v.y as f32, v.z as f32]);
                let n = n.as_vec3().normalize();
                normals.extend([n.x, n.y, n.z]);
            }
            for uv in &p.uvs {
                uvs.extend([uv.x as f32, uv.y as f32]);
            }
            for i in &p.influences {
                joints.extend(i.joints);
                weights.extend(i.weights);
            }
            for t in &p.triangles {
                indices.extend(t.map(|i| base + i));
            }
        }
        let count = positions.len() / 3;
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for v in positions.as_chunks::<3>().0 {
            for k in 0..3 {
                min[k] = min[k].min(v[k]);
                max[k] = max[k].max(v[k]);
            }
        }

        let target = Some(buffer::Target::ArrayBuffer);
        let pos = w.accessor(
            &f32_bytes(positions),
            target,
            count,
            accessor::ComponentType::F32,
            accessor::Type::Vec3,
            Some(json::Value::from(min.to_vec())),
            Some(json::Value::from(max.to_vec())),
        );
        let nrm = w.accessor(
            &f32_bytes(normals),
            target,
            count,
            accessor::ComponentType::F32,
            accessor::Type::Vec3,
            None,
            None,
        );
        let tex = w.accessor(
            &f32_bytes(uvs),
            target,
            count,
            accessor::ComponentType::F32,
            accessor::Type::Vec2,
            None,
            None,
        );
        let jnt = w.accessor(
            &joints,
            target,
            count,
            accessor::ComponentType::U8,
            accessor::Type::Vec4,
            None,
            None,
        );
        let wgt = w.accessor(
            &f32_bytes(weights),
            target,
            count,
            accessor::ComponentType::F32,
            accessor::Type::Vec4,
            None,
            None,
        );
        let idx = if count <= u16::MAX as usize {
            let bytes: Vec<u8> = indices.iter().flat_map(|&i| (i as u16).to_le_bytes()).collect();
            w.accessor(
                &bytes,
                Some(buffer::Target::ElementArrayBuffer),
                indices.len(),
                accessor::ComponentType::U16,
                accessor::Type::Scalar,
                None,
                None,
            )
        } else {
            let bytes: Vec<u8> = indices.iter().flat_map(|&i| i.to_le_bytes()).collect();
            w.accessor(
                &bytes,
                Some(buffer::Target::ElementArrayBuffer),
                indices.len(),
                accessor::ComponentType::U32,
                accessor::Type::Scalar,
                None,
                None,
            )
        };

        let mut attributes = BTreeMap::new();
        attributes.insert(Valid(mesh::Semantic::Positions), pos);
        attributes.insert(Valid(mesh::Semantic::Normals), nrm);
        attributes.insert(Valid(mesh::Semantic::TexCoords(0)), tex);
        attributes.insert(Valid(mesh::Semantic::Joints(0)), jnt);
        attributes.insert(Valid(mesh::Semantic::Weights(0)), wgt);
        if shaded {
            let col = w.accessor(
                &f32_bytes(colors),
                target,
                count,
                accessor::ComponentType::F32,
                accessor::Type::Vec3,
                None,
                None,
            );
            attributes.insert(Valid(mesh::Semantic::Colors(0)), col);
        }
        if tangent {
            let tan = w.accessor(
                &f32_bytes(tangents),
                target,
                count,
                accessor::ComponentType::F32,
                accessor::Type::Vec4,
                None,
                None,
            );
            attributes.insert(Valid(mesh::Semantic::Tangents), tan);
        }
        primitives.push(mesh::Primitive {
            attributes,
            extensions: None,
            extras: Default::default(),
            indices: Some(idx),
            material: Some(materials[mat]),
            mode: Valid(mesh::Mode::Triangles),
            targets: None,
        });
    }
    primitives
}

/// Writes the character as a binary glTF.
/// What glTF cannot say about a joint, for a runtime or an animator: a
/// twist bone's driver and share, a spring joint's settings, and the axis a
/// mitten's finger or thumb joint turns about to close the hand.
fn joint_extras(ch: &Character, joint: usize) -> json::Extras {
    let mut fields = Vec::new();
    if let Some(t) = ch.twists.iter().find(|t| t.joint == joint) {
        fields.push(format!(
            "\"twist\":{{\"driver\":\"{}\",\"share\":{}}}",
            ch.joints[t.driver].id, t.share as f32
        ));
    }
    if let Some(h) = ch.helpers.iter().find(|h| h.joint == joint) {
        fields.push(format!(
            "\"helper\":{{\"driver\":\"{}\",\"share\":{}}}",
            ch.joints[h.driver].id, h.share as f32
        ));
    }
    if let Some(s) = ch.springs[joint] {
        fields.push(format!(
            "\"spring\":{{\"stiffness\":{},\"drag\":{},\"gravity\":{}}}",
            s.stiffness as f32, s.drag as f32, s.gravity as f32
        ));
    }
    if let Some(g) = ch.grips.iter().find(|g| g.joint == joint) {
        fields.push(format!(
            "\"grip\":{{\"axis\":[{},{},{}]}}",
            g.axis.x as f32, g.axis.y as f32, g.axis.z as f32
        ));
    }
    if let Some(b) = ch.blinks.iter().find(|b| b.joint == joint) {
        fields.push(format!(
            "\"blink\":{{\"axis\":[{},{},{}],\"close\":{}}}",
            b.axis.x as f32, b.axis.y as f32, b.axis.z as f32, b.close as f32
        ));
    }
    if let Some(face) = ch.face.as_ref().filter(|f| f.head == joint) {
        // The rig's bones, and each expression's moves from the bind pose
        // in the parent's frame: an engine plays an expression at weight w
        // by adding w of each translation and turning w of each rotation.
        let mut names: Vec<String> = face.bones.iter().map(|b| format!("\"{}\"", ch.joints[b.joint].id)).collect();
        names.extend(
            ["eye_l", "eye_r"]
                .iter()
                .filter(|id| ch.joints.iter().any(|j| j.id == **id))
                .map(|id| format!("\"{id}\"")),
        );
        let f = |v: f64| v as f32;
        let expressions: Vec<String> = face
            .expressions
            .iter()
            .map(|e| {
                let moves: Vec<String> = e
                    .moves
                    .iter()
                    .map(|m| {
                        format!(
                            "{{\"joint\":\"{}\",\"translation\":[{},{},{}],\"rotation\":[{},{},{},{}]}}",
                            ch.joints[m.joint].id,
                            f(m.translation.x),
                            f(m.translation.y),
                            f(m.translation.z),
                            f(m.rotation.x),
                            f(m.rotation.y),
                            f(m.rotation.z),
                            f(m.rotation.w)
                        )
                    })
                    .collect();
                format!("\"{}\":[{}]", e.name, moves.join(","))
            })
            .collect();
        fields.push(format!(
            "\"face\":{{\"bones\":[{}],\"expressions\":{{{}}}}}",
            names.join(","),
            expressions.join(",")
        ));
    }
    if fields.is_empty() {
        return None;
    }
    // Ids are letters, digits and underscores, and f32 prints as a plain
    // decimal, so the text is valid JSON.
    Some(json::extras::RawValue::from_string(format!("{{{}}}", fields.join(","))).expect("extras are valid JSON"))
}

pub fn glb(ch: &Character, parts: &[BuiltPart], maps: Option<&Maps>, lods: &[Vec<BuiltPart>]) -> Vec<u8> {
    let mut root = json::Root {
        asset: json::Asset {
            generator: Some(format!("tool-0 {}", env!("CARGO_PKG_VERSION"))),
            ..Default::default()
        },
        ..Default::default()
    };
    let buffer = root.push(json::Buffer {
        byte_length: USize64(0),
        name: None,
        uri: None,
        extensions: None,
        extras: Default::default(),
    });
    let mut w = Writer {
        root,
        bin: Vec::new(),
        buffer,
    };

    // Materials, in name order. A material with a pattern gets a baked
    // colour texture (embedded PNG) and a white colour factor.
    let used: Vec<bool> = (0..ch.materials.len())
        .map(|mi| parts.iter().any(|p| p.material == mi))
        .collect();
    let mut sampler: Option<Index<json::texture::Sampler>> = None;
    let mut materials: Vec<Index<json::Material>> = Vec::with_capacity(ch.materials.len());
    if let Some(maps) = maps {
        // One atlas for every material: colour, occlusion-roughness-metal
        // (R, G, B), normal, and glow where a material has one.
        let mut add = |w: &mut Writer, pixels: &[u8], size: u32, name: &str| {
            let png = surface::encode_png(pixels, size);
            let view = w.view(&png, None);
            let image = w.root.push(json::Image {
                buffer_view: Some(view),
                mime_type: Some(json::image::MimeType("image/png".to_string())),
                name: Some(if name.starts_with("shared") { name.to_string() } else { format!("{}_{name}", ch.name) }),
                uri: None,
                extensions: None,
                extras: Default::default(),
            });
            let sampler = *sampler.get_or_insert_with(|| {
                w.root.push(json::texture::Sampler {
                    mag_filter: Some(Valid(json::texture::MagFilter::Linear)),
                    min_filter: Some(Valid(json::texture::MinFilter::LinearMipmapLinear)),
                    name: None,
                    wrap_s: Valid(json::texture::WrappingMode::ClampToEdge),
                    wrap_t: Valid(json::texture::WrappingMode::ClampToEdge),
                    extensions: None,
                    extras: Default::default(),
                })
            });
            w.root.push(json::Texture {
                name: Some(if name.starts_with("shared") { name.to_string() } else { format!("{}_{name}", ch.name) }),
                sampler: Some(sampler),
                source: image,
                extensions: None,
                extras: Default::default(),
            })
        };
        let color = add(&mut w, &maps.color, maps.size, "color");
        let orm = add(&mut w, &maps.orm, maps.size, "orm");
        let normal = add(&mut w, &maps.normal, maps.size, "normal");
        let glow = maps.emissive.as_ref().map(|e| add(&mut w, e, maps.size, "emissive"));
        // The eye texture is the same on every character: named so an
        // engine can share it.
        let eye = maps.eye.as_ref().map(|e| add(&mut w, e, crate::texture::EYE_SIZE, "shared_eye"));
        let info = |index| json::texture::Info {
            index,
            tex_coord: 0,
            extensions: None,
            extras: Default::default(),
        };
        for (mi, m) in ch.materials.iter().enumerate() {
            let glows = m.emissive.is_some();
            if let (Some(eye), true) = (eye, maps.eye_materials.contains(&mi)) {
                // Tinted by the material's colour; glossy, with no normal map.
                let lin = |c: [u8; 3]| c.map(|v| surface::to_linear(v) as f32);
                let [r, g, b] = lin(m.base_srgb);
                materials.push(w.root.push(json::Material {
                    name: Some(m.name.clone()),
                    pbr_metallic_roughness: material::PbrMetallicRoughness {
                        base_color_factor: material::PbrBaseColorFactor([r, g, b, 1.0]),
                        base_color_texture: Some(info(eye)),
                        metallic_factor: material::StrengthFactor(m.metallic as f32),
                        roughness_factor: material::StrengthFactor(m.roughness as f32),
                        ..Default::default()
                    },
                    emissive_factor: material::EmissiveFactor(m.emissive.map_or([0.0; 3], lin)),
                    ..Default::default()
                }));
                continue;
            }
            materials.push(w.root.push(json::Material {
                name: Some(m.name.clone()),
                pbr_metallic_roughness: material::PbrMetallicRoughness {
                    base_color_factor: material::PbrBaseColorFactor([1.0, 1.0, 1.0, 1.0]),
                    base_color_texture: Some(info(color)),
                    metallic_factor: material::StrengthFactor(1.0),
                    roughness_factor: material::StrengthFactor(1.0),
                    metallic_roughness_texture: Some(info(orm)),
                    ..Default::default()
                },
                normal_texture: Some(material::NormalTexture {
                    index: normal,
                    scale: 1.0,
                    tex_coord: 0,
                    extensions: None,
                    extras: Default::default(),
                }),
                occlusion_texture: Some(material::OcclusionTexture {
                    index: orm,
                    strength: material::StrengthFactor(1.0),
                    tex_coord: 0,
                    extensions: None,
                    extras: Default::default(),
                }),
                emissive_texture: glow.filter(|_| glows).map(info),
                emissive_factor: material::EmissiveFactor(if glows { [1.0, 1.0, 1.0] } else { [0.0, 0.0, 0.0] }),
                ..Default::default()
            }));
        }
    } else {
        for (mi, m) in ch.materials.iter().enumerate() {
            let pixels = used[mi].then(|| surface::base_color_pixels(m)).flatten();
            let (factor, texture) = match pixels {
                Some(pixels) => {
                    let png = surface::encode_png(&pixels, surface::TEXTURE_SIZE);
                    let view = w.view(&png, None);
                    let image = w.root.push(json::Image {
                        buffer_view: Some(view),
                        mime_type: Some(json::image::MimeType("image/png".to_string())),
                        name: Some(format!("{}_color", m.name)),
                        uri: None,
                        extensions: None,
                        extras: Default::default(),
                    });
                    let sampler = *sampler.get_or_insert_with(|| {
                        w.root.push(json::texture::Sampler {
                            mag_filter: Some(Valid(json::texture::MagFilter::Linear)),
                            min_filter: Some(Valid(json::texture::MinFilter::LinearMipmapLinear)),
                            name: None,
                            wrap_s: Valid(json::texture::WrappingMode::ClampToEdge),
                            wrap_t: Valid(json::texture::WrappingMode::ClampToEdge),
                            extensions: None,
                            extras: Default::default(),
                        })
                    });
                    let texture = w.root.push(json::Texture {
                        name: Some(format!("{}_color", m.name)),
                        sampler: Some(sampler),
                        source: image,
                        extensions: None,
                        extras: Default::default(),
                    });
                    let info = json::texture::Info {
                        index: texture,
                        tex_coord: 0,
                        extensions: None,
                        extras: Default::default(),
                    };
                    ([1.0, 1.0, 1.0, 1.0], Some(info))
                }
                None => {
                    let [r, g, b] = m.base_srgb.map(srgb_to_linear);
                    ([r, g, b, 1.0], None)
                }
            };
            materials.push(w.root.push(json::Material {
                name: Some(m.name.clone()),
                pbr_metallic_roughness: material::PbrMetallicRoughness {
                    base_color_factor: material::PbrBaseColorFactor(factor),
                    base_color_texture: texture,
                    metallic_factor: material::StrengthFactor(m.metallic as f32),
                    roughness_factor: material::StrengthFactor(m.roughness as f32),
                    ..Default::default()
                },
                ..Default::default()
            }));
        }

    }

    let primitives = build_primitives(&mut w, parts, &materials);

    // Inverse bind matrices, column-major.
    let ibm: Vec<f32> = ch
        .joints
        .iter()
        .flat_map(|j| {
            let t = -j.world.as_vec3();
            [
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                t.x, t.y, t.z, 1.0,
            ]
        })
        .collect();
    let ibm = w.accessor(
        &f32_bytes(ibm),
        None,
        ch.joints.len(),
        accessor::ComponentType::F32,
        accessor::Type::Mat4,
        None,
        None,
    );

    let mesh_index = w.root.push(json::Mesh {
        extensions: None,
        extras: Default::default(),
        name: Some(format!("{}_mesh", ch.name)),
        primitives,
        weights: None,
    });

    // Nodes: 0 = mesh, 1.. = joints.
    let mesh_node = w.root.push(json::Node {
        name: Some(ch.name.clone()),
        mesh: Some(mesh_index),
        ..Default::default()
    });
    let first_joint = w.root.nodes.len();
    let joint_nodes: Vec<Index<json::Node>> = ch
        .joints
        .iter()
        .zip(&ch.pose)
        .enumerate()
        .map(|(i, (j, q))| {
            let t = j.local.as_vec3();
            let q = q.as_quat().normalize();
            w.root.push(json::Node {
                name: Some(j.id.clone()),
                translation: (t != glam::Vec3::ZERO).then_some([t.x, t.y, t.z]),
                rotation: (q != glam::Quat::IDENTITY).then_some(json::scene::UnitQuaternion([q.x, q.y, q.z, q.w])),
                extras: joint_extras(ch, i),
                ..Default::default()
            })
        })
        .collect();
    for (i, j) in ch.joints.iter().enumerate() {
        if let Some(parent) = j.parent {
            w.root.nodes[first_joint + parent]
                .children
                .get_or_insert_with(Vec::new)
                .push(joint_nodes[i]);
        }
    }

    let skin = w.root.push(json::Skin {
        extensions: None,
        extras: Default::default(),
        inverse_bind_matrices: Some(ibm),
        joints: joint_nodes.clone(),
        name: Some(format!("{}_skin", ch.name)),
        skeleton: Some(joint_nodes[0]),
    });
    w.root.nodes[mesh_node.value()].skin = Some(skin);

    // Lower detail levels: a mesh each, on the same skin, on nodes outside
    // the scene that the main node's MSFT_lod lists, nearest first.
    let mut lod_nodes = Vec::new();
    for (k, parts) in lods.iter().enumerate() {
        let primitives = build_primitives(&mut w, parts, &materials);
        let mesh = w.root.push(json::Mesh {
            extensions: None,
            extras: Default::default(),
            name: Some(format!("{}_mesh_lod{}", ch.name, k + 1)),
            primitives,
            weights: None,
        });
        lod_nodes.push(w.root.push(json::Node {
            name: Some(format!("{}_lod{}", ch.name, k + 1)),
            mesh: Some(mesh),
            skin: Some(skin),
            ..Default::default()
        }));
    }

    // Unnamed, so loaders that make names unique (three.js) keep the
    // character's name on the mesh node.
    let scene = w.root.push(json::Scene {
        extensions: None,
        extras: Default::default(),
        name: None,
        nodes: vec![mesh_node, joint_nodes[0]],
    });
    w.root.scene = Some(scene);

    while !w.bin.len().is_multiple_of(4) {
        w.bin.push(0);
    }
    w.root.buffers[0].byte_length = USize64::from(w.bin.len());

    let mut json_bytes = json::serialize::to_vec(&w.root).expect("glTF JSON always serializes");
    if !lod_nodes.is_empty() {
        let mut v: json::Value = json::deserialize::from_slice(&json_bytes).expect("glTF JSON reads back");
        let node = &mut v["nodes"][mesh_node.value()];
        node["extensions"] = json::Value::from_iter([(
            "MSFT_lod".to_string(),
            json::Value::from_iter([("ids".to_string(), json::Value::from(lod_nodes.iter().map(|n| n.value()).collect::<Vec<_>>()))]),
        )]);
        // The share of the screen's height below which each level gives way
        // to the next; the last is 0.
        let coverage: Vec<f64> = LOD_COVERAGE[..lod_nodes.len()].iter().copied().chain([0.0]).collect();
        node["extras"] = json::Value::from_iter([("MSFT_screencoverage".to_string(), json::Value::from(coverage))]);
        v["extensionsUsed"] = json::Value::from(vec!["MSFT_lod"]);
        json_bytes = json::serialize::to_vec(&v).expect("glTF JSON always serializes");
    }
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total = 12 + 8 + json_bytes.len() + 8 + w.bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend(GLB_MAGIC.to_le_bytes());
    out.extend(2u32.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((json_bytes.len() as u32).to_le_bytes());
    out.extend(CHUNK_JSON.to_le_bytes());
    out.extend(json_bytes);
    out.extend((w.bin.len() as u32).to_le_bytes());
    out.extend(CHUNK_BIN.to_le_bytes());
    out.extend(w.bin);
    out
}
