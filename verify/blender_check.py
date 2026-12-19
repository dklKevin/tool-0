# Imports a GLB into Blender, checks the armature, skin, UVs and material, then
# checks the deformed mesh against linear blend skinning computed here from
# Blender's own vertex groups and the armature's rest (bind) pose: first in
# the pose the file was saved in, then with one bone moved. Lower detail
# levels (MSFT_lod nodes, which Blender imports as meshes of their own on the
# same armature) are checked the same way.
#
# The bone (default: the middle of the skeleton) is tilted 30 degrees about
# world X at its joint and lifted 0.1 m; its children follow.
# Usage: blender -b --factory-startup --python-exit-code 1 --python blender_check.py -- <file.glb> [bone]
import json
import math
import sys

import bpy
from mathutils import Matrix, Vector

args = sys.argv[sys.argv.index("--") + 1:]
path = args[0]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=path)

# The importer adds its own bone-display helper in "glTF_not_exported"; skip it.
imported = [
    o for o in bpy.data.objects
    if not any(c.name == "glTF_not_exported" for c in o.users_collection)
]
armatures = [o for o in imported if o.type == "ARMATURE"]
meshes = [o for o in imported if o.type == "MESH"]
assert len(armatures) == 1, f"expected 1 armature, got {len(armatures)}"
lods = sorted((o for o in meshes if "_lod" in o.data.name), key=lambda o: o.data.name)
main = [o for o in meshes if o not in lods]
assert len(main) == 1, f"expected 1 mesh besides detail levels, got {len(main)}"
arm, obj = armatures[0], main[0]
for o in meshes:
    # Detail-level nodes are outside the glTF scene, so the importer leaves
    # them out of Blender's; link them so they deform.
    if o.name not in bpy.context.view_layer.objects:
        bpy.context.scene.collection.objects.link(o)
    mods = [m for m in o.modifiers if m.type == "ARMATURE"]
    assert mods and mods[0].object == arm, f"{o.name} has no armature modifier pointing at the armature"

named = [b.name for b in arm.data.bones if b.name != "root"]
is_chain = len(named) > 2
bone_name = args[1] if len(args) > 1 else named[len(named) // 2 if is_chain else 0]


def world_verts(obj=obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    out = [evaluated.matrix_world @ v.co for v in mesh.vertices]
    evaluated.to_mesh_clear()
    return out


def bone_world(name):
    return arm.matrix_world @ arm.pose.bones[name].matrix


# The bind pose: each mesh's own vertices and the armature's rest bones.
rests = {o.name: [o.matrix_world @ v.co for v in o.data.vertices] for o in meshes}
rest = rests[obj.name]
rest_bones = {b.name: arm.matrix_world @ b.matrix_local for b in arm.data.bones}


def measure(obj=obj):
    """Largest gap between Blender's deformed mesh and blend skinning, and the largest move."""
    bpy.context.view_layer.update()
    rest = rests[obj.name]
    groups = {g.index: g.name for g in obj.vertex_groups}
    posed = world_verts(obj)
    delta = {name: bone_world(name) @ m.inverted() for name, m in rest_bones.items()}
    error = 0.0
    for v, r, p in zip(obj.data.vertices, rest, posed):
        expected = Vector((0.0, 0.0, 0.0))
        total = 0.0
        for g in v.groups:
            if g.weight > 0:
                expected += g.weight * (delta[groups[g.group]] @ r)
                total += g.weight
        error = max(error, (p - expected / total).length)
    return error, max((p - r).length for p, r in zip(posed, rest))


authored_error, authored_move = measure()
bones_posed = sum(
    1 for name, m in rest_bones.items()
    if any(abs(a - b) > 1e-5 for ra, rb in zip(bone_world(name), m) for a, b in zip(ra, rb))
)

pose_bone = arm.pose.bones[bone_name]
head = arm.matrix_world @ pose_bone.head
lift = Vector((0.0, 0.0, 0.1))  # Blender is Z-up
tilt = Matrix.Rotation(math.radians(30), 4, "X")
move = Matrix.Translation(head + lift) @ tilt @ Matrix.Translation(-head)
# Move the bone from where the saved pose has it.
bpy.context.view_layer.update()
saved = world_verts()
pose_bone.matrix = arm.matrix_world.inverted() @ move @ bone_world(bone_name)
skin_error, largest_move = measure()
bone_move = max((p - q).length for p, q in zip(world_verts(), saved))
lod_errors = {o.data.name: measure(o)[0] for o in lods}
max_influences = max(sum(1 for g in v.groups if g.weight > 0) for v in obj.data.vertices)
xs, ys, zs = zip(*[(v.x, v.y, v.z) for v in rest])
materials = [m for m in obj.data.materials if m]
images = [
    f"{m.name} {n.image.size[0]}x{n.image.size[1]}"
    for m in materials
    if m.use_nodes
    for n in m.node_tree.nodes
    if n.type == "TEX_IMAGE" and n.image
]

result = {
    "ok": authored_error < 1e-5 and skin_error < 1e-5 and bone_move > 0.05 and max_influences <= 4
    and all(e < 1e-5 for e in lod_errors.values()),
    "blender": bpy.app.version_string,
    "vertices": len(obj.data.vertices),
    "faces": len(obj.data.polygons),
    "bones": len(arm.data.bones),
    "vertex_groups": len(obj.vertex_groups),
    "max_influences": max_influences,
    "uv_layers": [u.name for u in obj.data.uv_layers],
    "materials": [m.name for m in materials],
    "textures": images,
    "size_m": [round(max(a) - min(a), 4) for a in (xs, ys, zs)],
    "authored_pose": {"bones_posed": bones_posed, "skin_error_m": authored_error, "largest_move_m": round(authored_move, 4)},
    "posed_bone": bone_name,
    "skin_error_m": skin_error,
    "moved_by_bone_m": round(bone_move, 4),
    "largest_move_m": round(largest_move, 4),
    **({"lods": {name: {"faces": len(o.data.polygons), "skin_error_m": lod_errors[name]} for o in lods for name in [o.data.name]}} if lods else {}),
}
print("RESULT " + json.dumps(result))
if not result["ok"]:
    sys.exit(1)
