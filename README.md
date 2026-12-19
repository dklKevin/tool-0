# tool-0

Compiles a TOML character file into a rigged, skinned GLB. The mesh is built
around the skeleton, so the rig is correct by construction. Text in, GLB out:
no image models, no Blender at build time.

Status: level 10 of 10. For the review (results, pictures, open problems and
decisions to make), see [REVIEW.md](REVIEW.md).

| Level | Example | Adds |
|---|---|---|
| 1 | `examples/slime_blob.toml` | One rounded shape on one bone, one colour |
| 2 | `examples/snake.toml` | A tapering sweep along a chain of bones, smooth chain weights, UVs, a banded pattern |
| 3 | `examples/fish.toml` | Thin sheet parts (fins) attached to the body, left-right mirroring, two materials |
| 4 | `examples/robot.toml` | A branching skeleton of rigid, overlapping parts; bevels from crease weights; limbs posed by target position; seven materials |
| 5 | `examples/beetle.toml` | Six legs and a horn joined to the body as one surface; legs and body split into rigid segments; claw and point builders |
| 6 | `examples/lizard.toml` | A soft body from the tail's tip through the hips to the snout; smooth weights that bend the shoulders and hips; five-toed paws; twist bones; a springy tail; a jaw and eyes; the bend test |
| 7 | `examples/golem.toml` | An upright body whose legs leave it at the hips, around a crotch; mitten hands that close; a face with eye sockets, eyeballs and a mouth that opens with its jaw; armor plates that follow the skin; every part's density chosen by tool-0 |
| 8 | `examples/adventurer.toml` | A stylized human: five-finger hands; eyes with lids that blink, an iris and a pupil; lips round a mouth that opens with the jaw; clothes laid over the joined skin; hair chunks and brows swept along curves; a palette with baked crevice, edge and height shading |
| 9 | `examples/knight.toml` | An armoured knight: layers of covers stacked in order, only the outermost built; rigid pauldrons on helper bones, left larger than right; a belt and a baldric wrapped over the armour; a cape on a grid of spring bones; one 2048 texture set (colour, occlusion-roughness-metal, normal, emissive) with cloth, quilting, leather, hammered steel and mail; four detail levels |
| 10 | `examples/moth_knight.toml` | A four-armed moth knight: eight branches joined to one body (two legs at the hips, two pairs of arms, two wing roots); a forewing and a hindwing a side on spring veins, with eyespots and stripes painted on; feathered antennae; bulging compound eyes on the shared 256 eye texture; a face rig of 37 bones with five expressions; every budget met at once (triangles, bones, face bones, bones per vertex, one 2048 texture set) |

## Build and run

```
cargo build --release
target/release/tool-0 compile examples/adventurer.toml
```

`tool-0` with no arguments lists character files in the current folder;
`tool-0 compile --help` shows the file format. Output is TOON on stdout,
errors included, following [axi.md](https://axi.md). Exit codes: 0 success,
1 error, 2 usage error.

## Pipeline

| Step | Module |
|---|---|
| Parse and validate, with path-accurate errors; mirror joints | `src/file.rs` |
| Quad cages with UVs and creases: sweeps along joint chains or along a path on one joint, sheets between rays on a sweep's spine, shells over a region of a sweep, balls; an `oval` part's corners, rings and smooth profile | `src/file.rs`, `src/geometry.rs` |
| Sweep ends: flat cap, sharp point, two hooked claws, a paw of digits, a mitten | `src/ends.rs` |
| Joined sweeps and sockets: holes cut where limbs leave their host or a pair of legs leaves its end, bridged into one surface; recesses for eyes and mouths | `src/hub.rs` |
| Half-edge mesh, Catmull-Clark subdivision with semi-sharp creases, exact limit positions and normals | `src/mesh.rs` |
| Pose: forward kinematics and two-bone limbs solved to a target | `src/pose.rs` |
| Rigid, chain and segment skin weights; twist bones' shares; mixing weights across a joined surface | `src/skin.rs` |
| Smooth weights: built weights averaged over the surface as far as the part is thick | `src/soft.rs` |
| Pattern textures baked from the material | `src/surface.rs` |
| Mirror parts across x = 0; build joined surfaces and split them by material; give following shells the weights of the skin under them; the head below the mouth to its jaw; fit `oval` parts to the triangle budget | `src/lib.rs` |
| Budgets, mesh validity, height, the posed model's lowest point | `src/checks.rs` |
| Bend test: each joint bent and twisted, measured for pinching, overlap, armor overlap and stretch | `src/bend.rs` |
| GLB with skin, inverse bind matrices, UVs, embedded PNGs, the pose as joint rotations, and twist, spring and grip settings as node extras | `src/export.rs` |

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

How density works: a part whose sections are `poly = "oval"` gets its
corners and rings from tool-0, not from the file. Its corners are the fewest
(a multiple of 4, 12 to 64) that keep its smooth surface within 0.012% of
the character's height of the true curve where its widest section curves
most, so wide parts get more corners than thin ones. Rings are added between
its sections and joints as far apart as its corners, except close to a joint
where its spine bends, where a ring square to one bone would cross the
joint's ring; and its width runs between sections along a smooth curve that
never overshoots them (monotone cubic), so the many rings show no kink. A
mitten on an `oval` arm gets rings the same way. The triangle count follows
from the shapes: more parts, bigger parts and more curve give more. A file
whose parts are all `oval` is smoothed once (`subdivisions = 1`); if the
result is over `tri_budget` (50,000, the cap, when not given), every `oval`
part is built more coarsely, all alike, until it fits, and the report gives
the tolerance used (`surface_tolerance_mm`). `oval_<n>` still fixes the
corners, and such a part gets no added rings.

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
a wide stretch pinch more, weights that switch sharply overlap more. Shell
overlaps are the same as overlaps, between a shell and the skin it covers.
On one joined surface a limb that swings into another limb or the body also
counts as overlap. Counts are pairs of triangles, so a finer mesh gives a
larger count for the same fold. A jaw is turned shut into the head as well
as open, and opening it stretches the mouth's corners and lining most.

How hips work: `join = { part = "body", at = "hip" }` on a mirrored leg
builds the pair out of the end of the body that the leg's centre line
crosses, instead of through holes in its side. The end ring is split at its
front and back corners; each leg takes the half on its side, and a crotch
row of vertices, dropped a little below the end, runs from front to back
between them. So the body's corners must be a multiple of 4, and each leg
needs at least half of them plus 2.

How sockets work: `[head]` names the head sweep and cuts `eyes` (a mirrored
pair, given for the left eye) and a `mouth` into it, as holes like a join's,
sized from the opening. Each hole's rim is pulled to an ellipse on the head's
surface with a crease at the lip, and a lining runs in along the surface's
inward normal, narrowing to a rounded bottom `depth` deep, in the socket's
material. An `eyeball` is a ball on the head's bone, sunk into each eye
socket so that it fills `size` of the opening; the socket must be deep
enough to hold it. A mouth with `jaw = "<joint>"` opens when that joint
turns: the head's surface below the mouth line follows the jaw, above it
the head. Across the middle of the opening the change is sharper than the
lips' half-height, so the lips part; toward the corners and past them it
widens, so the cheeks stretch; behind the hinge the head keeps everything.
The mouth's lining is split the same way and stretches open. The jaw joint
must hang from the head's joint.

How mittens work: `mitten` on a sweep ends it in a hand. Past the wrist
(the last ring) the palm rings grow out of the wrist's own shape into a
squarish ring as wide and thick as `scale`, easing from one to the other,
so the hand never pinches where it meets the arm. The thumb's side is at
slot 0. At the knuckles a finger block bends toward the palm by `curl` and
ends round. The thumb grows from a hole a sixth of the way round the palm,
however many corners it has, between the first two fixed palm rings,
turned out from the hand by `spread`, and bends toward the palm by its own
`curl`. The mitten makes two joints under the hand: `<hand>_fingers` at
the knuckles and `<hand>_thumb` at the thumb's root; their shares of the
vertices rise with distance past the palm's last third and the thumb's
base, so added rings do not make the bend any sharper. The GLB says the axis each turns about to close the hand
(node extras `{"grip":{"axis":[x,y,z]}}`); turning both closes a fist.

How shells work: an `offset_shell` covers a `region` of a sweep (a range
along it and an angle range round it) with a plate a gap `offset` above its
surface and `thickness` thick, with creased rims. A `follow` shell takes
each vertex's weights from the nearest point of the skin under it, blended
from that triangle's corners, so it bends with the body and keeps its gap. A
`rigid` shell follows one joint, and suits a plate over a stretch that does
not bend. On the golem, rigid plates pushed up to 295 triangle pairs through
the skin when a joint bent 45 degrees; following plates push at most 60.

## Character file (levels 1 and 2)

```toml
[meta]
name = "snake"
target_height_m = 0.05      # checked; warns if off by more than 10%
tri_budget = 10000          # optional: at most 50000, the default; error if exceeded
subdivisions = 2            # optional, 1-4: each step is 4x the triangles;
                            # default 1 for "oval" parts, else 2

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
  { t = 0.000, poly = "oval_8", scale = [0.003, 0.003] },  # oval_<n>, n 3-64, or "oval" for tool-0 to choose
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

Planned fields from the design (`autopods`, `seams`, `solidify`
on sweeps, `rim_crease` on sheets, a decal face, other kinds, roles and
pattern kinds) are recognised and rejected as not built yet.

## Hips, mittens, a face and armor (level 7)

```toml
[[parts]]
id = "leg_l"
kind = "sweep"
joints = ["hip_l", "knee_l", "ankle_l", "sole_l"]
bind = "smooth"
material = "stone"
join = { part = "body", at = "hip" }   # the pair leaves the body's end
mirror_x = true
sections = [ ... "oval"; tool-0 gives each leg at least half the body's end corners plus 2 ... ]

[[parts]]
id = "arm_l"
kind = "sweep"
joints = ["shoulder_l", "elbow_l", "hand_l"]
bind = "smooth"
material = "stone"
join = "body"
mirror_x = true
mitten = { length = 0.3, scale = [0.11, 0.065], palm = 0.45, curl = 30, toward = [-1.0, -0.3, 0.0], thumb = { length = 0.11, spread = 50, curl = 20 } }
sections = [ ... "oval", the last at t = 1 ... ]

[head]
part = "head"
eyes = { t = 0.66, angle = 58, radius = 0.03, depth = 0.055, material = "socket", eyeball = { material = "glow", size = 0.75 } }
mouth = { t = 0.27, angle = 90, size = [0.065, 0.016], depth = 0.035, material = "mouth", jaw = "jaw" }

[[parts]]
id = "chest_plate"
kind = "offset_shell"
bind = "follow"             # or "rigid" with joints = [one joint]
material = "bronze"
region = { part = "body", t = [0.5, 0.86], angle = [35, 145], offset = 0.012 }
solidify = { thickness = 0.02, rim_crease = 2.5 }
```

Angles round a sweep count from the character's left (0) toward up (90); on
a spine that starts closer to upright than level, 90 is forward instead. A
mitten needs an even oval of at least 8 corners and a section at t = 1, and
cannot be combined with `end`, `claw` or `paw`. Eyes must sit on the left
(+X) of a head on the centre line; a pair that would overlap across the
middle is reported. A shell covers a sweep with oval sections; a mirrored
shell must stay on its own side of x = 0.

## Hands, a face with lids and lips, clothes, hair and a palette (level 8)

```toml
[palette]
primary = "#4E7A3A"          # a material's base may name a palette colour
secondary = "#6B4E33"
accent = "#8A6A2A"
gradient = [0.8, 1.0]        # brightness at the feet and at the top of the head
clamp = [0.08, 0.95]         # darkest and brightest colour value (default)
crevices = 0.6               # how dark hidden places go, 0-1 (default 0.55)
edges = 0.2                  # how much tight outward curves brighten, 0-1 (default 0.15)

[[parts]]
id = "arm_l"
kind = "sweep"
joints = ["shoulder_l", "elbow_l", "hand_l"]
bind = "smooth"
material = "skin"
join = "body"
mirror_x = true
hand = { length = 0.185, scale = [0.042, 0.015], palm = 0.5, fingers = 4, spread = 8, curl = 30, toward = [-0.75, -0.65, 0.0], thumb = { length = 0.065, spread = 40, curl = 20 } }
sections = [ ... "oval", the last at t = 1 ... ]

[head]
part = "body"
eyes = { t = 0.88, angle = 64, radius = 0.024, depth = 0.04, material = "socket", eyeball = { material = "eye", size = 0.72, iris = { material = "iris", size = 0.52 }, pupil = { material = "pupil" } }, lids = { open = 0.85 } }
mouth = { t = 0.79, angle = 90, size = [0.026, 0.011], depth = 0.02, material = "mouth", jaw = "jaw", lips = { thickness = 0.0065, material = "lips" } }

[[parts]]
id = "tunic"
kind = "offset_shell"
bind = "follow"
material = "tunic"
cover = { offset = 0.002, over = [{ part = "body", t = [0.06, 0.70] }, { part = "arm_l", t = [0.0, 0.42] }] }
solidify = { thickness = 0.004, rim_crease = 1.5 }

[[parts]]
id = "locks_l"
kind = "curve_array"
bind = "rigid"
joints = ["head"]
material = "hair"
mirror_x = true
array = { part = "body", curve = [[0.975, 35], [0.97, 0], [0.97, -40], [0.975, -85]], count = 4, length = [0.1, 0.15], width = [0.03, 0.036], thickness = 0.007, lift = 0.011, swing = [-10, 5] }
```

**Hands.** `hand` ends a sweep in a palm, 1 to 4 fingers and a thumb, each
with three joints (`hand_index1_l` ... `hand_thumb3_l`) that close the hand
(glTF extras: grip axis on each). `lengths` gives one length per finger;
otherwise they follow a human pattern. The wrist ring is the last section's
own size and the palm eases out of it.

**Lids, iris and pupil.** `lids` builds an upper and a lower lid over each
eyeball, on joints `lid_upper_l` and `lid_lower_l` (and their mirrors) at the
eyeball's centre, with the turn that closes them stored in glTF extras
(`blink`). `open` (0.2-1, default 0.85) is how wide they rest. `iris` and
`pupil` are domes on the front of the eyeball, as a share of its radius.

**Lips.** `lips` rolls a lip round the mouth's rim, `thickness` against the
mouth's half-height (up to 1.5), in their own material if given.

**Clothes.** A `cover` lays a layer `offset` above the skin over ranges of a
joined surface: the body and any limb joined into it, by `t` and optionally
by `angle`. A cover over a mirrored limb covers its mirror too. A cover
follows the skin (`bind = "follow"`), or is rigid on one joint (level 9). It
is built on the finished skin, not its cage: the
skin's triangles under the cover are raised along their normals, so the gap
holds everywhere however coarse the cage, and each vertex moves with the
weights of the skin vertex under it. tool-0 adds a ring at each hem; a hem
that falls inside a joined limb's hole moves to the hole's edge, and the
stretch's end follows it to the nearest ring that was built. The rim rolls
round in a half-ellipse, jutting half the thickness past the hem at
`rim_crease = 0` and less as it rises, to a flat band at 4. Skin deep under
a cover, where it can never show, is left out, so a clothed surface is
reported open there.

**Hair and brows.** A `curve_array` roots `count` chunks along `curve`
(points `[t, angle]` on `part`), each a short tapering sweep on one joint
that leaves the head downward, droops under its own weight and stays `lift`
above the surface. `length`, `width` and `swing` (degrees turned off
straight down) take one value or `[first, last]`. Chunks are named
`<id>_<k>`, with `_l` / `_r` when mirrored.

**Palette.** Each vertex gets a brightness (glTF `COLOR_0`, multiplying its
material's colour): ambient occlusion from 32 fixed rays, a lift on tight
convex curves, and the height gradient. Every material's base colour is held
within `clamp`.

## Layers, helper bones, straps, a cape, textures and detail levels (level 9)

```toml
[meta]
name = "knight"
target_height_m = 1.8
lods = 4                     # the full mesh, then about 1/2, 1/4 and 1/8 of it

[textures]
size = 2048

[[skeleton.joints]]
id = "pauldron_l"
parent = "chest"
pos = [0.15, 0.15, -0.01]
mirror_x = true
helper = { joint = "shoulder_l", share = 0.5 }   # turns half as far as its shoulder

[[parts]]
id = "pauldron_left"
kind = "offset_shell"
bind = "rigid"
joints = ["pauldron_l"]
material = "steel"
cover = { offset = 0.006, over = [{ part = "arm_l", t = [0.0, 0.26], angle = [-40, 220], mirror = false }] }
solidify = { thickness = 0.008, rim_crease = 3.0 }

[[parts]]
id = "belt"
kind = "wrap_strap"
bind = "follow"
material = "leather"
strap = { part = "body", path = [[0.15, 0], [0.15, 90], [0.15, 180], [0.15, 270]], width = 0.045, thickness = 0.006 }

[[parts]]
id = "cape"
kind = "sheet_membrane"
bind = "chain"
joints = ["chest"]
material = "cape"
cloth = { part = "body", top = [[0.645, 222], [0.66, 270], [0.645, 318]], length = 1.0, columns = 7, rows = 5, thickness = 0.006, lift = 0.035, flare = 0.22 }

[materials.mail]
base = "#8C9096"
roughness = 0.45
metallic = 1.0
detail = "chainmail"
wear = 0.4
```

**Layers.** Covers lie on each other in the order they are listed: each
stands its `offset` above the skin and every cover before it there. Where a
later cover lies over an earlier one all round, the earlier one is left out,
as skin is under clothes, so only the outermost layer is built and the ones
under it show only near their hems. A cover is one-sided, its hem rolled
under. With `bind = "rigid"` and one joint it moves as a plate on that joint
(its mirror image on the joint's mirror). `mirror = false` on a stretch
leaves the mirrored limb uncovered, and a stretch may name the mirror image
(`arm_r`) to cover that side only, so the two sides can differ.

**Helper bones.** `helper` on a joint makes it follow a sibling joint by a
share of its turn (glTF extras: `helper`). A plate on a helper bone lifts
with the arm without biting into the neck.

**Straps.** A `wrap_strap` is a band along a closed path round a sweep of
the joined body, on top of the skin and the covers there, its weights blended
from the skin under it.

**Cloth.** A `cloth` hangs a sheet from a line of `[t, angle]` points on a
sweep: `columns` chains of `rows` spring joints fall straight down from it,
fanning out by `flare` and kept `lift` clear of the sweep, and the sheet
between them blends their weights. The bend test bends a cloth a row at a
time.

**Textures.** `[textures]` bakes every part into one atlas. Each part's
construction UVs are cut into charts (by the way they face, so a mirrored
limb gets its own) and scaled to the same texel size; triangles whose UVs
collapse or stretch, and charts that overlap themselves, are box-projected.
Each texel takes its material's colour, the palette's shading (the height
gradient and edge light into the colour map, crevice occlusion into the
occlusion channel), worn edges, and the material's `detail`, whose height
field becomes the normal map. Detail is laid out in metres, so it is the same
size everywhere. Materials keep their names and share the four maps; meshes
carry tangents instead of vertex colours. The report gives the texel size
and how many charts were box-projected.

**Detail levels.** `lods` exports lower detail levels as nodes listed by the
main node's `MSFT_lod`, nearest first, with `MSFT_screencoverage` in its
extras. Each level collapses the cheapest edges of the one before (quadric
error, each vertex keeping its own UVs and weights) until it has half the
triangles. A collapse that would move an open edge, cross a UV seam or a
material border, make the surface non-manifold or flip a triangle is
skipped. The viewer's detail level menu switches between them.

## Wings, plumes, a face rig and every budget at once (level 10)

```toml
[[parts]]
id = "forewing_l"
kind = "sheet_membrane"
bind = "chain"
joints = ["forewing_l"]          # the hinge it fans out from
material = "wing"
mirror_x = true
wing = { span = [0.75, 0.62, -0.25], toward = [0.3, -0.6, -0.12], outline = [[0.66, 0.0], [0.7, 0.12], [0.62, 0.27], [0.46, 0.36], [0.26, 0.33], [0.09, 0.19]], rows = 2, thickness = 0.004, base = 0.03, camber = 0.04, spots = [{ at = [0.44, 0.18], radius = 0.07, colors = ["#1C1714", "#D8B24A", "#3C5C8C", "#151210"] }], stripes = [{ from = [0.22, 0.04], to = [0.2, 0.3], width = 0.02, color = "#E8D6C2" }] }

[[parts]]
id = "antenna_l"
kind = "sweep"
joints = ["antenna_l", "antenna2_l", "antenna3_l", "antenna4_l"]
bind = "chain"
material = "antenna"
mirror_x = true
end = "point"
plume = { from = 0.2, count = 18, length = 0.055, width = 0.006, angle = 50, spread = 150 }
sections = [...]

[head]
part = "body"
eyes = { t = 0.885, angle = 42, radius = 0.045, depth = 0.07, material = "socket", eyeball = { material = "compound", size = 0.95, bulge = 0.45 } }
mouth = { t = 0.785, angle = 90, size = [0.022, 0.008], depth = 0.018, material = "mouth", jaw = "jaw", lips = { thickness = 0.005, material = "lips" } }
rig = true

[materials.compound]
base = "#3C2C5A"
roughness = 0.15
detail = "facets"
```

**Eight branches.** Holes in one body that would share rows are lined up
on one grid of rows, so they can sit side by side at different columns. If
the budget would build the body too coarsely for its holes to fit, tool-0
gives it more corners (and so more rings) until they do, and raises the
corners of legs at its hips with it. Coarsening for the budget backs off
when a coarser build would break a join.

**Wings.** A `wing` fans a sheet out from its hinge joint: a chain of
`rows` spring joints runs along each vein, from `base` out from the hinge to
a point of the `outline`, and the sheet between the veins blends their
weights. `camber` bows the veins out of the sheet. With `[textures]`,
`spots` (rings from the outside in) and `stripes` are painted on both
faces, and on the mirror image. The bend test bends each side a row at a
time.

**Plumes.** `plume` on a sweep adds two rows of fine barbs along it, longest
in the middle, each leaning toward the tip and moving with the sweep where
it is rooted.

**Thin parts.** An `oval` part thinner than the minimum of 12 corners needs
(an antenna, a mandible) gets rings at its joints, halfway along each
stretch and wherever its sections stray more than the tolerance from a
straight line, instead of rings as far apart as its corners. The moth's
antennae went from 17,520 triangles to 3,696.

**Bulging eyes.** `bulge` sets how much of an eyeball stands out past the
head's surface, as a compound eye does; without it an eyeball sits back in
its socket. A bulging eye takes no lids.

**Face rig.** `rig = true` places bones under the head from the eyes and
the mouth: forehead, brows (inner, middle, outer), temples, squint, cheeks,
nose, nostrils, the lines from nose to mouth, the lips (upper, lower,
corners), the jaw's jowls and chin, the lid corners when there are lids,
and a bone for each eyeball. Each weighs on the skin near it, and on parts
held by the head or the jaw alone (brows, mandibles, a nose), within the
face, fading out under the chin. Five expressions (smile, frown, surprise,
anger, sad) are lists of bone moves in the head node's extras; the bend
report measures each. The face may have at most 70 bones under the head.

**Shared eye texture.** With `[textures]`, eyeballs, irises and pupils take
one 256 texture, the same image on every character (named `shared_eye`),
tinted by their material: a sclera, an iris, a pupil and a compound eye's
facets, each projected from in front of the eye.

**Budgets.** The report gives every budget with its limit: triangles (cap
50,000), bones (256), face bones (70), bones per vertex (4), texture size
(2048) and the shared eye texture (256).

## Verify

`verify/` holds the acceptance checks (run `npm install` there first):

```
cargo test
node verify/validate.mjs examples/golem.glb       # Khronos glTF Validator
node verify/three_check.mjs examples/golem.glb    # three.js: load, pose, skinning, seams, stretch
blender -b --factory-startup --python-exit-code 1 --python verify/blender_check.py -- examples/golem.glb [bone]
node verify/serve.mjs                             # viewer at http://127.0.0.1:5177/
```

The three.js and Blender checks compare the deformed mesh with linear blend
skinning computed from the file's own joints, bind pose and weights: first in
the pose the file was saved in, then with bones moved from the bind pose (the
three.js check also confirms the bind pose puts every bone at its node's
offset). For
chains, the three.js check also curls every interior joint but a face rig's
and reports how far any edge stretches; with a face rig it also poses each
expression. On a large skeleton, name the bone to move: the middle one may
be the end of a wing vein, which moves no skin. A character with several materials loads as one skinned
mesh per material on one skeleton; both checks cover all of them.

The viewer offers each body the controls and motions that fit it: a slime
tilts and lifts; a snake slithers; a fish swims and flaps; a robot walks and
waves; a beetle walks on six legs and nods; a lizard trots with its spine
swaying and snaps its jaw; a golem stomps, waves, makes fists and talks; an
adventurer walks, waves, makes fists, talks and blinks, and so does a knight,
its cape swaying; a moth knight walks, waves its upper arm, flaps its wings,
makes fists, talks and cycles through its expressions, its wings and
antennae trailing. Chains with spring joints (wings, antennae) are not
counted as limbs, and only limbs that end below the body count as legs. A
twist slider turns every twist bone's driver, grip closes mitten hands, jaw
opens a biped's jaw, blink closes eyelids (which also blink on their own
during any motion), and spring bones swing behind any motion. A file with
detail levels gets a menu to show each one. The Blender check also checks
each detail level's skinning.

## Licence

MIT
