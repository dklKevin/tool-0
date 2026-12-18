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

fn f32_bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

/// Writes the character as a binary glTF.
/// What glTF cannot say about a joint, for a runtime or an animator: a
/// twist bone's driver and share, and a spring joint's settings.
fn joint_extras(ch: &Character, joint: usize) -> json::Extras {
    let mut fields = Vec::new();
    if let Some(t) = ch.twists.iter().find(|t| t.joint == joint) {
        fields.push(format!(
            "\"twist\":{{\"driver\":\"{}\",\"share\":{}}}",
            ch.joints[t.driver].id, t.share as f32
        ));
    }
    if let Some(s) = ch.springs[joint] {
        fields.push(format!(
            "\"spring\":{{\"stiffness\":{},\"drag\":{},\"gravity\":{}}}",
            s.stiffness as f32, s.drag as f32, s.gravity as f32
        ));
    }
    if fields.is_empty() {
        return None;
    }
    // Ids are letters, digits and underscores, and f32 prints as a plain
    // decimal, so the text is valid JSON.
    Some(json::extras::RawValue::from_string(format!("{{{}}}", fields.join(","))).expect("extras are valid JSON"))
}

pub fn glb(ch: &Character, parts: &[BuiltPart]) -> Vec<u8> {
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

    // One primitive per material, parts sharing a material merged.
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
        let mut indices: Vec<u32> = Vec::new();
        for p in group {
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
