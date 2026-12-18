# tool-0

Compiles a TOML character file into a rigged, skinned GLB. The mesh is built
around the skeleton, so the rig is correct by construction. Text in, GLB out:
no image models, no Blender at build time.

Status: level 6 of 10. For the review (results, pictures, open problems and
decisions to make), see [REVIEW.md](REVIEW.md).

| Level | Example | Adds |
|---|---|---|
| 1 | `examples/slime_blob.toml` | One rounded shape on one bone, one colour |
| 2 | `examples/snake.toml` | A tapering sweep along a chain of bones, smooth chain weights, UVs, a banded pattern |
| 3 | `examples/fish.toml` | Thin sheet parts (fins) attached to the body, left-right mirroring, two materials |
| 4 | `examples/robot.toml` | A branching skeleton of rigid, overlapping parts; bevels from crease weights; limbs posed by target position; seven materials |
| 5 | `examples/beetle.toml` | Six legs and a horn joined to the body as one surface; legs and body split into rigid segments; claw and point builders |
| 6 | `examples/lizard.toml` | A soft body from the tail's tip through the hips to the snout; smooth weights that bend the shoulders and hips; five-toed paws; twist bones; a springy tail; a jaw and eyes; the bend test |

## Build and run

```
cargo build --release
target/release/tool-0 compile examples/lizard.toml
```

`tool-0` with no arguments lists character files in the current folder;
`tool-0 compile --help` shows the file format. Output is TOON on stdout,
errors included, following [axi.md](https://axi.md). Exit codes: 0 success,
1 error, 2 usage error.

## Pipeline

| Step | Module |
|---|---|
| Parse and validate, with path-accurate errors; mirror joints | `src/file.rs` |
| Quad cages with UVs and creases: sweeps along joint chains or along a path on one joint, and sheets between rays on a sweep's spine | `src/geometry.rs` |
| Sweep ends: flat cap, sharp point, two hooked claws, a paw of digits | `src/ends.rs` |
| Joined sweeps: holes cut where they leave their host, bridged into one surface | `src/hub.rs` |
| Half-edge mesh, Catmull-Clark subdivision with semi-sharp creases, exact limit positions and normals | `src/mesh.rs` |
| Pose: forward kinematics and two-bone limbs solved to a target | `src/pose.rs` |
| Rigid, chain and segment skin weights; twist bones' shares; mixing weights across a joined surface | `src/skin.rs` |
| Smooth weights: built weights averaged over the surface as far as the part is thick | `src/soft.rs` |
| Pattern textures baked from the material | `src/surface.rs` |
| Mirror parts across x = 0; build joined surfaces and split them by material | `src/lib.rs` |
| Budgets, mesh validity, height, the posed model's lowest point | `src/checks.rs` |
| Bend test: each joint bent and twisted, measured for pinching, overlap and stretch | `src/bend.rs` |
| GLB with skin, inverse bind matrices, UVs, embedded PNGs, the pose as joint rotations, and twist and spring settings as node extras | `src/export.rs` |

How a chain-bound sweep is built: every joint and the middle of every bone
gets a ring, so the cage has geometry where it bends. Rings at a joint sit
across the bisector of its two bones. A vertex at the middle of a bone follows
that bone alone; between two bone middles it blends linearly between them, so
each joint bends smoothly and no vertex has more than two influences. UVs come
from construction: U once round the body, V along it (the side fills V 0.25 to
1, the end caps are discs above). The seam column is split on export, and the
copies share position, normal and weights.

How a sheet is built: its rays are spread across a plane that contains the
host's spine and points out at the sheet's angle, and that plane bends with
the spine. The slab is given its thickness, with holding loops just inside
the outline so subdivision keeps the outline crisp and only rounds the rim.
Rays start inside the host, so parts overlap rather than merge. A
chain-bound sheet takes the host's chain weights at each point, so it bends
exactly with the body around it; a rigid one follows its own joint.

How mirroring works: `mirror_x` on a joint copies it and everything below it
to the other side, swapping `_l` and `_r` in the ids. `mirror_x` on a part
builds it once and adds its exact mirror image, bound to the mirrored joints.

How creases work: an edge with crease `s` follows the sharp subdivision rules
for `s` levels (blending in a fractional last level), then the smooth ones
(DeRose, Kass and Truong 1998). Each step of crease halves the bevel. Where
creases outlast `meta.subdivisions`, the limit is read off a finer mesh
subdivided until every crease has relaxed, so positions and normals stay on
the exact limit surface and shading stays smooth across the bevel.

How posing works: the bind pose has no rotations. Each pose target turns the
two joints above its joint (shoulder and elbow above a hand, hip and knee
above an ankle) so the joint lands on the target, the middle joint bending
toward `pole`; the target joint keeps its world rotation, so a foot stays
level. Limbs are solved parents first. The GLB stores the pose as node
rotations and the bind pose in its inverse bind matrices, so viewers show the
pose and the rig still rests in the bind pose.

How joins work: a sweep with `join` is built into its host's mesh. Where its
centre line leaves the host, a block of the host's quads is cut out, as many
columns round the host and rows along it as make a rim with as many corners as
the joined sweep's rings (8 corners: 2 by 2). Rows are added to the host so
the hole is about square; host rings too close to it are dropped, or reported
if they carry a crease or a joint's bend. The rim is pulled toward a circle,
and a band of quads bridges it to the joined sweep's first ring, a little
outside the host, so subdivision gives a round fillet. Every edge is shared by
exactly two faces, so the whole thing is one closed surface. It is split by
material only on export; the fillet takes the host's colour.

How segments and joined weights work: a `segments`-bound sweep follows the
bone its point along the spine falls on, and blends linearly between two
bones only within the section's radius either side of a joint (at most a
quarter of the shorter bone), so segments stay rigid and joints bend like
hinges. On a joined surface each vertex belongs to the sweep that built it;
that share is carried through subdivision with the vertex's distance along
its own sweep, and on the smooth surface each sweep's weights are mixed by
share. A leg is exactly its own binding everywhere but the fillet, where it
blends into the body bone it hangs from.

How ends work: `end = "point"` adds rings that narrow along the rest of the
spine to a single tip vertex. `claw` splits the last ring in two through the
corner that points most toward `toward` and the one opposite, plus a crotch
vertex in the middle; each half and the crotch become a hook that leans away
from the other by half the spread, curls toward `toward` along an arc, and
narrows to a point.

How sweeps run through a joint: a sweep's joints may go up the skeleton as
well as down, each the parent or a child of the one before, so one body runs
from the tail's tip up to the hips and on down to the snout. Each stretch
follows its parent end: the tail's stretches follow the tail joints, and the
stretches either side of the hips both follow the hips.

How smooth weights work: a `smooth`-bound sweep gets chain weights first.
Each vertex's weights are then averaged with its neighbours' over the surface
around it, out to the part's thickness there (the mean of its section's
half-widths), each neighbour counting less with distance and nothing at the
edge. Distances run along the surface, so weights never jump to a nearby limb
or toe. On a joined surface this softens the fillet, where chain weights
switch from body to leg over a few rows, into a blend as wide as the limb.
Measured with the bend test on the lizard at 45 degrees, chain weights fold
skin through itself at the hips (16 crossing triangle pairs) and squash edges
to 0.28 of their length there, and to 0.16 at the shoulders; smooth weights
fold none and squash no edge below 0.37 anywhere. A delta mush bake fitted
to weights by least squares, tried first, folded skin at the paws. Smooth
weights keep up to four bones per vertex.

How twist bones work: `twist = n` on a joint adds n bones along its bone,
each a child of the joint, a share of the way to its child (1/(n+1),
2/(n+1), ...). The skin along the bone is split between the joint and its
twist bones by distance along it. The GLB says which joint drives each twist
bone and by what share (node extras `{"twist":{"driver":"wrist_l","share":0.5}}`);
an animation turns the twist bones by their shares as the driver twists, so
a forearm twists along its length instead of collapsing at the wrist.

How springs work: `spring` on a joint applies to it and every joint below it
(a joint's own setting wins). The GLB carries it as node extras
(`{"spring":{"stiffness":0.8,"drag":0.35,"gravity":0}}`) for engines and
viewers that simulate spring bones; the rig itself is unchanged.

How paws work: the last section of a pawed sweep, at t = 1, has 2 x digits + 2
corners. Its ring is laid out as a knuckle row: a rounded box with digits + 1
corners along the top and as many along the bottom, square to the sole. Each
pair of neighbouring top corners, with the two bottom corners below them, is
the base of a digit: a four-sided tube that fans out by `spread`, curls
toward the sole by `curl`, and ends in a point or a rounded tip. Digits follow
the sweep's last joint, through a stretch as long as the mean digit, so the
toes bend with the paw.

How the bend test works: every joint whose bend moves skin is turned 45
degrees each way about two axes across its bone, one joint at a time; a joint
that drives twist bones is also twisted a quarter turn each way. Each pose is
skinned the way engines skin a GLB (linear blending of the weights), and
measured near the joint: pinch is the smallest ratio of a blended vertex's
distance from the bones it follows, posed against rest (1 is none, 0
collapses onto the bone); overlaps are pairs of triangles where the skin
blends that cross in the pose but not at rest; stretch is the shortest and
longest edge against rest. The report gives the worst of each and the joint.
Linear blending always pinches the inside of a bend: weights that blend over
a wide stretch pinch more, weights that switch sharply overlap more.

## Character file (levels 1 and 2)

```toml
[meta]
name = "snake"
target_height_m = 0.05      # checked; warns if off by more than 10%
tri_budget = 10000          # error if exceeded
subdivisions = 2            # 1-4; each step is 4x the triangles

[[skeleton.joints]]         # "root" is implicit, at the origin
id = "tail_tip"
parent = "root"             # "root" or an earlier joint
pos = [0.074, 0.003, -0.519]   # metres, relative to parent, +Y up
# ... one joint per bone along the body ...

[[parts]]
id = "body"
kind = "sweep"              # only kind built so far
joints = ["tail_tip", "tail_04", "...", "head", "snout"]   # parent-to-child chain
bind = "chain"              # "rigid": all follow the first joint; "chain": blend along it
material = "scales"
sections = [                # t: 0 at first joint, 1 at last, by length along the chain
  { t = 0.000, poly = "oval_8", scale = [0.003, 0.003] },  # oval_<n>, n 3-64
  { t = 0.657, poly = "oval_8", scale = [0.034, 0.028] },  # half-width, half-depth
  { t = 1.000, poly = "oval_8", scale = [0.011, 0.008] },
]

[materials.scales]
base = "#3A4630"            # sRGB
roughness = 0.45
metallic = 0.0
# Optional. Bands round the body, evenly spaced along each sweep that uses
# this material; width is the fraction of each repeat that is band colour.
pattern = { kind = "bands", color = "#D2B356", count = 16, width = 0.4 }
```

A material with a pattern is exported with a 1024 x 1024 base colour texture;
one without keeps a plain colour factor.

## Sheets and mirroring (level 3)

```toml
# Joints: mirror_x copies this joint (and any children) to the other side.
# The id says the side: _l is the character's left (+X), _r the right.
[[skeleton.joints]]
id = "pec_fin_l"
parent = "spine_01"
pos = [0.021, -0.006, -0.007]
mirror_x = true             # makes pec_fin_r at x = -0.021

[[parts]]
id = "dorsal_fin"
kind = "sheet_membrane"
attach = { part = "body", angle = 90 }   # 0 left, 90 up, 180 right, 270 down
bind = "chain"              # follow the body's chain weights where it sits
material = "fins"
solidify = { thickness = 0.003 }         # metres
rays = [                    # in order across the sheet; [t along the body, metres out from its spine]
  { from = [0.22, 0.036], to = [0.27, 0.085] },   # every `from` must be inside the body
  { from = [0.32, 0.042], to = [0.38, 0.092] },
  { from = [0.60, 0.034], to = [0.65, 0.050] },
]

[[parts]]
id = "pectoral_fin_l"
kind = "sheet_membrane"
attach = { part = "body", angle = 345 }
joints = ["pec_fin_l"]      # a rigid sheet follows one joint
bind = "rigid"
material = "fins"
mirror_x = true             # makes pectoral_fin_r on pec_fin_r
solidify = { thickness = 0.003 }
rays = [ ... ]
```

`t` may run past either end of the body (the tail fin uses t up to 1.24);
the spine carries straight on there. Neighbouring rays must not cross, every
ray must start inside the host, and a mirrored sheet must not lie on the
centre plane. Each problem is reported with its path and a fix.

## Rigid parts, creases and poses (level 4)

```toml
# A part on one joint, along its own path (points relative to the joint).
# It is rigid: every vertex follows that joint.
[[parts]]
id = "head"
kind = "sweep"
joints = ["head"]
path = [[0.0, 0.005, 0.0], [0.0, 0.135, 0.0]]
bind = "rigid"
material = "cream"
corner_crease = 2           # rect only: bevel the 4 edges along the corners
sections = [                # crease bevels the ring of edges round a section
  { t = 0.0, poly = "rect", scale = [0.115, 0.095], crease = 2 },
  { t = 1.0, poly = "rect", scale = [0.115, 0.095], crease = 2 },
]

[[pose.targets]]
joint = "hand_l"            # the end of a limb
pos = [0.23, 0.46, 0.03]    # world space, metres
pole = [1.0, -1.0, 0.0]     # the way the elbow points; needed if the arm is straight
# mirror_x = true           # also pose hand_r at the mirrored position
```

`poly = "rect"` is a rectangle of 4 corners, `scale` half its width and depth.
`scale[0]` runs along +X, or along +Z where the spine runs along X. Crease runs
from 0 (smooth) to 4. Every section of a part uses the same poly. A chain
sheet needs a chain-bound host. A target out of reach is an error that gives
the limb's reach and a position that fits; so is a straight limb without a
pole, or two targets that would turn the same joint.

## Joins, segments, points and claws (level 5)

```toml
[[parts]]
id = "leg1_l"
kind = "sweep"
joints = ["coxa1_l", "femur1_l", "tibia1_l", "tarsus1_l", "foot1_l"]
bind = "segments"           # rigid per bone, bending only near each joint
material = "leg"
join = "body"               # one surface with the body; coxa1_l hangs from the body bone it meets
mirror_x = true
claw = { length = 0.005, spread = 60, curl = 100 }   # toward defaults to down
sections = [ ... oval_8 ... ]

[[parts]]
id = "horn"
kind = "sweep"
joints = ["head"]
path = [[0.0, 0.004, 0.0095], [0.0, 0.025, 0.0195], [0.0, 0.042, 0.0075]]
bind = "rigid"
material = "shell"
join = "body"
end = "point"               # the last section must come before t = 1
sections = [ ... oval_8, last at t = 0.8 ... ]
```

A joined sweep may start inside its host. The host needs oval sections with
an even number of corners (more corners make smaller holes); the joined sweep
needs an even oval too. Joins that overlap each other, cross a creased section
or a host joint's bend zone, or sit too close to the host's ends are errors
with the t values and a fix; so is a joined sweep whose first joint does not
hang from the host bone it meets. Patterns on joined meshes are not built yet.

## Smooth weights, twist and spring bones, paws (level 6)

```toml
[[skeleton.joints]]
id = "tail1"
parent = "pelvis"
pos = [0.0, -0.006, -0.07]
spring = { stiffness = 0.8, drag = 0.35 }   # this joint and every one below it

[[skeleton.joints]]
id = "elbow_l"
parent = "shoulder_l"
pos = [0.045, -0.004, 0.005]
twist = 1                   # one twist bone, elbow_twist1_l, halfway to wrist_l

[[parts]]
id = "body"
kind = "sweep"
joints = ["tail6", "tail5", "tail4", "tail3", "tail2", "tail1", "pelvis", "spine", "chest", "neck", "head", "snout"]
bind = "smooth"             # up the tail to the hips, then down to the snout
material = "skin"
sections = [ ... oval_24 ... ]

[[parts]]
id = "front_leg_l"
kind = "sweep"
joints = ["shoulder_l", "elbow_l", "wrist_l", "hand_l"]
bind = "smooth"
material = "skin"
join = "body"
mirror_x = true
paw = { digits = 5, length = [0.011, 0.019, 0.018, 0.015, 0.010], spread = 80, curl = 25 }
sections = [ ... oval_12, the last at t = 1 ... ]
```

A sweep through a joint can be bound `chain` or `smooth`. A twist joint needs
exactly one child; a spring joint needs a child to swing. A paw takes
`oval_<2 x digits + 2>` sections and one at t = 1; it cannot be combined with
`end` or `claw`. Sheets take only `rigid` or `chain`.

Planned fields from the design (`palette`, `head`, `autopods`, `seams`,
`solidify` on sweeps, `rim_crease`, other kinds, roles and pattern kinds)
are recognised and rejected as not built yet.

## Verify

`verify/` holds the acceptance checks (run `npm install` there first):

```
cargo test
node verify/validate.mjs examples/lizard.glb      # Khronos glTF Validator
node verify/three_check.mjs examples/lizard.glb   # three.js: load, pose, skinning, seams, stretch
blender -b --factory-startup --python-exit-code 1 --python verify/blender_check.py -- examples/lizard.glb [bone]
node verify/serve.mjs                             # viewer at http://127.0.0.1:5177/
```

The three.js and Blender checks compare the deformed mesh with linear blend
skinning computed from the file's own joints, bind pose and weights: first in
the pose the file was saved in, then with bones moved from the bind pose (the
three.js check also confirms the bind pose puts every bone at its node's
offset). For
chains, the three.js check also curls every interior joint and reports how far
any edge stretches. A character with several materials loads as one skinned
mesh per material on one skeleton; both checks cover all of them.

The viewer offers each body the controls and motions that fit it: a slime
tilts and lifts; a snake slithers; a fish swims and flaps; a robot walks and
waves; a beetle walks on six legs and nods; a lizard trots with its spine
swaying and snaps its jaw. A twist slider turns every twist bone's driver,
and spring bones swing behind any motion.

## Licence

MIT
