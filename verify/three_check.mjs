// Loads a GLB with three.js, poses its bones and checks every skinned mesh
// against linear blend skinning computed here from the file's own joints,
// inverse bind matrices and weights. Exit 1 on any failure.
//
// Pose "authored": the pose the file was saved in, as loaded (a character
// file's [pose] section; the bind pose when it has none).
// Then the bones are reset to the bind pose, and:
// Pose "move": tilt one bone 30 degrees about world Z at its joint and lift it
// 0.1 m (the bone defaults to the middle of the skeleton).
// Pose "bend" (chains only): turn every interior joint 20 degrees about world
// up, so the whole skeleton curls. A face rig's bones (listed in the head
// node's extras) are left out: they pull the face, they do not bend.
// Poses "expressions" (with a face rig): each expression from the bind pose,
// its bones moved and turned as the extras give.
//
// Checks, for each pose:
//   skin_error_m   three.js vs blend skinning from JOINTS_0/WEIGHTS_0 and the
//                  inverse bind matrices (< 1e-5)
//   seam_gap_m     largest gap between copies of a vertex split at a UV seam (< 1e-6)
//   stretch        shortest and longest edge, posed / rest (bend: within 0.5..2)
// Also: bind_offset_error_m, how far the bind pose the inverse bind matrices
// give puts any bone from its node's own offset (< 1e-6).
// Usage: node three_check.mjs <file.glb> [bone]
import { readFileSync } from 'node:fs';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

const [file, boneArg] = process.argv.slice(2);
const buf = readFileSync(file);
const data = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
// three's loader decodes textures with browser APIs Node lacks; stub them out.
globalThis.self ??= globalThis;
const gltf = await new Promise((resolve, reject) => {
  const loader = new GLTFLoader();
  loader.register(() => ({ name: 'stub_textures', loadTexture: () => Promise.resolve(new THREE.Texture()) }));
  loader.parse(data, '', resolve, reject);
});

const fail = (msg) => { console.log(JSON.stringify({ ok: false, error: msg })); process.exit(1); };

// One skinned mesh per material, all on one skeleton.
const meshes = [];
gltf.scene.traverse((o) => { if (o.isSkinnedMesh) meshes.push(o); });
if (!meshes.length) fail('no SkinnedMesh in the scene');
const bones = meshes[0].skeleton.bones;
if (meshes.some((m) => m.skeleton.bones.some((b, k) => b !== bones[k]))) fail('meshes do not share one skeleton');
const named = bones.filter((b) => b.name !== 'root');
const isChain = named.length > 2;
const boneName = boneArg ?? named[isChain ? Math.floor(named.length / 2) : 0].name;
const bone = meshes[0].skeleton.getBoneByName(boneName);
if (!bone) fail(`no bone named ${boneName}`);
const boneInverses = meshes[0].skeleton.boneInverses;

// Every vertex of every mesh, numbered in one list.
const verts = []; // { mesh, i }
for (const mesh of meshes) {
  for (let i = 0; i < mesh.geometry.attributes.position.count; i++) verts.push({ mesh, i });
}
const count = verts.length;

// Bind-pose positions, straight from the file.
const rest = verts.map(({ mesh, i }) => new THREE.Vector3().fromBufferAttribute(mesh.geometry.attributes.position, i));

// Copies of one surface vertex (split at UV seams): same mesh, same rest position.
const copies = new Map();
verts.forEach(({ mesh }, v) => {
  const key = `${mesh.uuid}:${rest[v].toArray().map((x) => x.toFixed(7)).join(',')}`;
  if (!copies.has(key)) copies.set(key, []);
  copies.get(key).push(v);
});
const seamGroups = [...copies.values()].filter((g) => g.length > 1);

// Unique edges, for stretch.
const edges = [];
let base = 0;
let triangles = 0;
for (const mesh of meshes) {
  const index = mesh.geometry.index.array;
  triangles += index.length / 3;
  const seen = new Set();
  for (let t = 0; t < index.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const a = index[t + k], b = index[t + ((k + 1) % 3)];
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      if (!seen.has(key)) { seen.add(key); edges.push([base + a, base + b]); }
    }
  }
  base += mesh.geometry.attributes.position.count;
}

function measure() {
  gltf.scene.updateMatrixWorld(true);
  // Each bone's move from the bind pose, as a world-space matrix.
  const delta = bones.map((b, k) => b.matrixWorld.clone().multiply(boneInverses[k]));
  const posed = [];
  let skinError = 0, moved = 0;
  const expected = new THREE.Vector3();
  const part = new THREE.Vector3();
  verts.forEach(({ mesh, i }, v) => {
    const joints = mesh.geometry.attributes.skinIndex;
    const weights = mesh.geometry.attributes.skinWeight;
    expected.set(0, 0, 0);
    for (let k = 0; k < 4; k++) {
      const w = weights.getComponent(i, k);
      if (w === 0) continue;
      part.copy(rest[v]).applyMatrix4(delta[joints.getComponent(i, k)]).multiplyScalar(w);
      expected.add(part);
    }
    const p = mesh.getVertexPosition(i, new THREE.Vector3());
    skinError = Math.max(skinError, p.distanceTo(expected));
    moved = Math.max(moved, p.distanceTo(rest[v]));
    posed.push(p);
  });
  let seamGap = 0;
  for (const g of seamGroups) for (const v of g.slice(1)) seamGap = Math.max(seamGap, posed[v].distanceTo(posed[g[0]]));
  let grow = 0, shrink = Infinity, growAt = 0, shrinkAt = 0;
  for (const [a, b] of edges) {
    const r = posed[a].distanceTo(posed[b]) / rest[a].distanceTo(rest[b]);
    if (r > grow) { grow = r; growAt = a; }
    if (r < shrink) { shrink = r; shrinkAt = a; }
  }
  // The bone that most moves the vertex at each extreme, to say where it is.
  const mainBone = (v) => {
    const { mesh, i } = verts[v];
    const joints = mesh.geometry.attributes.skinIndex, weights = mesh.geometry.attributes.skinWeight;
    let best = 0;
    for (let k = 1; k < 4; k++) if (weights.getComponent(i, k) > weights.getComponent(i, best)) best = k;
    return mesh.skeleton.bones[joints.getComponent(i, best)].name;
  };
  return {
    skin_error_m: skinError, seam_gap_m: seamGap, largest_move_m: +moved.toFixed(4),
    stretch: [+shrink.toFixed(3), +grow.toFixed(3)], stretch_at: [mainBone(shrinkAt), mainBone(growAt)],
  };
}

// Pose "authored": as loaded.
const authored = measure();
gltf.scene.updateMatrixWorld(true);
const identity = new THREE.Matrix4().toArray();
const bonesPosed = bones.filter((b, k) =>
  b.matrixWorld.clone().multiply(boneInverses[k]).toArray().some((v, i) => Math.abs(v - identity[i]) > 1e-6)).length;

// Back to the bind pose for the rest of the checks. The inverse bind
// matrices set it; it must put every bone at the offset its node gives it
// (a pose only turns bones), or the bind matrices and joints disagree.
const loadedP = bones.map((b) => b.position.clone());
meshes[0].skeleton.pose();
gltf.scene.updateMatrixWorld(true);
const bindError = Math.max(...bones.map((b, k) => b.position.distanceTo(loadedP[k])));
let restError = 0;
verts.forEach(({ mesh, i }, v) => {
  restError = Math.max(restError, mesh.getVertexPosition(i, new THREE.Vector3()).distanceTo(rest[v]));
});
const restQ = bones.map((b) => b.quaternion.clone());
const restP = bones.map((b) => b.position.clone());
const reset = () => bones.forEach((b, k) => { b.quaternion.copy(restQ[k]); b.position.copy(restP[k]); });

// Pose "move".
const tilt = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 6);
bone.quaternion.premultiply(tilt);
bone.position.y += 0.1;
const move = measure();
reset();

// Pose "bend".
const face = bones.find((b) => b.userData.face)?.userData.face;
const faceBones = new Set(face?.bones ?? []);
const bent = named.slice(1, -1).filter((b) => !faceBones.has(b.name));
let bend = null;
if (isChain) {
  const turn = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(20));
  bent.forEach((b) => b.quaternion.premultiply(turn));
  bend = measure();
  reset();
}

// Poses "expressions".
const expressions = {};
for (const [name, moves] of Object.entries(face?.expressions ?? {})) {
  for (const m of moves) {
    const b = bones.find((x) => x.name === m.joint);
    if (!b) fail(`expression ${name} moves ${m.joint}, which is not a bone`);
    b.position.add(new THREE.Vector3(...m.translation));
    b.quaternion.multiply(new THREE.Quaternion(...m.rotation));
  }
  expressions[name] = measure();
  reset();
}

let maxInfluences = 0;
for (const { mesh, i } of verts) {
  let n = 0;
  for (let k = 0; k < 4; k++) if (mesh.geometry.attributes.skinWeight.getComponent(i, k) > 0) n++;
  maxInfluences = Math.max(maxInfluences, n);
}

const poseOk = (p) => p.skin_error_m < 1e-5 && p.seam_gap_m < 1e-6;
const box = new THREE.Box3();
for (const m of meshes) box.union(new THREE.Box3().setFromBufferAttribute(m.geometry.attributes.position));
const result = {
  ok: restError < 1e-5 && bindError < 1e-6 && poseOk(authored) && poseOk(move) && move.largest_move_m > 0.05 &&
    (!bend || (poseOk(bend) && bend.largest_move_m > 0.05 && bend.stretch[0] > 0.5 && bend.stretch[1] < 2)) &&
    Object.values(expressions).every((p) => poseOk(p) && p.largest_move_m > 0.001),
  three: `r${THREE.REVISION}`,
  meshes: meshes.length,
  vertices: count,
  triangles,
  uv_sets: Math.min(...meshes.map((m) => Object.keys(m.geometry.attributes).filter((k) => k.startsWith('uv')).length)),
  seam_vertices: seamGroups.reduce((n, g) => n + g.length, 0),
  bones: bones.length,
  max_influences: maxInfluences,
  materials: meshes.map((m) => ({
    name: m.material.name,
    color: `#${m.material.color.getHexString(THREE.SRGBColorSpace)}`,
    roughness: m.material.roughness,
    texture: m.material.map ? 'base color' : 'none',
  })),
  size_m: box.getSize(new THREE.Vector3()).toArray().map((v) => +v.toFixed(4)),
  rest_error_m: restError,
  bind_offset_error_m: bindError,
  authored_pose: { bones_posed: bonesPosed, ...authored },
  move: { bone: boneName, ...move },
  ...(bend ? { bend: { joints: bent.length, face_bones_left_out: faceBones.size, degrees_each: 20, ...bend } } : {}),
  ...(face ? { expressions } : {}),
};
console.log(JSON.stringify(result, null, 2));
process.exit(result.ok ? 0 : 1);
