# tool-0 review: status at level 6 of 10

tool-0 compiles a TOML character file into a rigged, skinned GLB, with no
image models and no Blender at build time. It was built level by level
against the owner's two design docs, copied here as
[docs/spec.md](docs/spec.md) and [docs/levels.md](docs/levels.md). Six of the
ten example characters are built. Every check below was re-run on all six on
2026-12-18, just before this repo was made.

![All renders](review/images/contact-sheet.png)

## Where things are

| Path | What |
|---|---|
| [README.md](README.md) | How the tool works, the file format by level, how to build and verify |
| [docs/spec.md](docs/spec.md), [docs/levels.md](docs/levels.md) | The owner's design docs (copies) |
| `src/` | The compiler (Rust): parse, geometry, subdivision, skinning, checks, bend test, GLB export |
| `tests/` | End-to-end tests: every example compiles, stays in budget, and gives identical bytes |
| `examples/` | The six character files and the GLBs they compile to |
| `verify/` | Acceptance checks (Khronos validator, three.js, Blender) and the browser viewer |
| [review/images/](review/images/) | Renders from the viewer |
| [review/reports/](review/reports/) | The compile report for each example, as the CLI prints it |
| [review/checks/](review/checks/) | Raw outputs: validator, three.js and Blender JSON per example; `cargo test`, clippy, debug-vs-release |
| [review/generators/](review/generators/) | The helper scripts that wrote the snake, beetle and lizard files |

## Results

| Level | Character | Triangles (budget) | Bones | Max bones per vertex | Khronos validator | three.js | Blender 5.3.1 |
|---|---|---|---|---|---|---|---|
| 1 | slime blob | 4,608 (5,000) | 3 | 1 | 0 errors, 0 warnings, 1 info | ok | ok |
| 2 | snake | 9,088 (10,000) | 15 | 2 | 0 errors, 0 warnings | ok | ok |
| 3 | fish | 15,552 (18,000) | 10 | 2 | 0 errors, 0 warnings, 1 info | ok | ok |
| 4 | round robot | 17,152 (20,000) | 16 | 1 | 0 errors, 0 warnings, 7 infos | ok | ok |
| 5 | armored beetle | 15,392 (20,000) | 35 | 3 | 0 errors, 0 warnings, 3 infos | ok | ok |
| 6 | stylized lizard | 17,024 (30,000) | 34 | 4 | 0 errors, 0 warnings, 4 infos | ok | ok |

- Every info note is the same one: UVs on a material that has no texture
  ("may be unused").
- three.js and Blender compare the skinned mesh against linear blend
  skinning computed from the file's own joints and weights: the largest
  difference is 0 in three.js and at most 1e-7 m in Blender, for every
  character.
- `cargo test`: 78 unit tests and 7 end-to-end tests pass. clippy: 0
  warnings.
- Same file, same output: each example gives identical bytes from repeated
  runs and from debug and release builds. Re-running the compiler for this
  review reproduced every committed GLB byte for byte.

### Bend test (added at level 6, run on every character)

Each joint whose bend moves skin is turned 45 degrees each way about two axes
across its bone (and twisted a quarter turn each way if it drives twist
bones), skinned as engines skin a GLB, and measured.

| Character | Joints tested | Worst pinch (joint) | Most new overlaps (joint) | Edge length range |
|---|---|---|---|---|
| snake | 12 | 0.31 (`tail_04`) | 0 | 0.22 to 1.64 |
| fish | 5 | 0.29 (`spine_01`) | **62** (`spine_02`) | **0.016** to 2.01 |
| beetle | 26 | 0.10 (`coxa3_r`) | **85** (`thorax`) | 0.09 to **4.18** |
| lizard | 25 | 0.17 (`foot_l`) | 0 | 0.37 to 1.67 |

The slime and the robot have no joint that bends skin (every vertex follows
one bone). Pinch is the smallest ratio of a blended vertex's distance from
its bones, posed against rest (1 is none). Overlaps are triangle pairs that
cross in the pose but not at rest. See open problem 1.

Chain weights against smooth weights on the lizard (same file, only `bind`
changed):

| Joint | chain: pinch / overlaps / shortest edge | smooth: pinch / overlaps / shortest edge |
|---|---|---|
| `hip_l` | 0.56 / **16** / 0.28 | 0.56 / 0 / 0.56 |
| `shoulder_l` | 0.63 / 0 / 0.16 | 0.63 / 0 / 0.46 |
| `chest` | 0.24 / 0 / 0.46 | 0.31 / 0 / 0.37 |
| `knee_l` | 0.34 / 0 / 0.59 | 0.33 / 0 / 0.78 |
| `elbow_l` | 0.47 / 0 / 0.67 | 0.47 / 0 / 0.79 |
| `hand_l` | 0.20 / 0 / 0.31 | 0.22 / 0 / 0.68 |
| `foot_l` | 0.15 / 0 / 0.25 | 0.17 / 0 / 0.69 |

## Gallery

| | |
|---|---|
| ![slime](review/images/01-slime.png) Level 1: one rounded shape on one bone | ![snake](review/images/02-snake.png) Level 2: tapering sweep on 15 bones, banded texture |
| ![snake bent](review/images/02-snake-bent.png) Level 2: every inner joint bent 25 degrees | ![fish](review/images/03-fish.png) Level 3: fins attached to the body, pectorals mirrored |
| ![fish swim](review/images/03-fish-swim.png) Level 3: mid-swim | ![robot](review/images/04-robot.png) Level 4: rigid parts, bevels, limbs posed by target |
| ![robot bind pose](review/images/04-robot-bind-pose.png) Level 4: the same robot in its bind pose | ![beetle](review/images/05-beetle.png) Level 5: six legs and a horn joined to the body as one surface |
| ![beetle legs](review/images/05-beetle-legs.png) Level 5: segmented legs, claws | ![lizard](review/images/06-lizard.png) Level 6: one soft body from tail tip to snout |
| ![lizard head](review/images/06-lizard-head.png) Level 6: lower jaw, eyes | ![jaw open](review/images/06-lizard-jaw-open.png) Level 6: jaw open, tongue and palate |
| ![walk](review/images/06-lizard-walk.png) Level 6: trot in the viewer, spring tail | ![walk top](review/images/06-lizard-walk-top.png) Level 6: trot from above, spine sway |
| ![twist](review/images/06-lizard-twist-90.png) Level 6: forearms and shins twisted 90 degrees through one twist bone each | ![paw](review/images/06-lizard-paw.png) Level 6: five-toed paw |
| ![wireframe](review/images/06-lizard-wireframe.png) Level 6: the subdivided mesh | ![viewer](review/images/viewer-ui.jpg) The viewer, with the controls it offers a four-legged body |

The motions (slither, swim, walk, wave, nod, trot, snap) and the spring tail
exist only in the viewer, `verify/viewer.html`. The GLBs carry the rig, not
animation.

## Findings for review

### Needs the owner's decision

1. **Level 6 skin weights differ from the spec.** The spec's build order
   asks for "per-part smooth weights. Then compile-time delta mush baked down
   to standard weights" (Direct Delta Mush, dem-bones; bounded biharmonic
   weights). A delta mush bake (least squares on the simplex) was built and
   measured first. In an earlier version of the bend test it folded skin
   through itself at the paws (at 60 degrees: 7 crossing pairs at each hand, 11 at each foot; 38 on
   a test paw where chain weights gave 0), so it was removed. What shipped
   instead: chain weights averaged over the surface, out to the part's
   thickness (`src/soft.rs`, `bind = "smooth"`). No bounded biharmonic
   weights were built.
2. **The bend test uses its own geometry code.** The spec names `parry3d`
   for it; the test uses a triangle-triangle test (Moller 1997) with a
   sweep-and-prune pass instead, with no new dependency.
3. **Faces.** The spec's builder row puts faces at levels 6 to 10. The
   lizard's jaw and eyes are plain parts: a jaw joint carrying a rigid
   lower-jaw sweep, and eyeball and pupil sweeps on the head. No face builder
   exists.
4. **Bend test settings:** 45 degrees each way about two axes, a quarter-turn
   twist, report only. At 60 degrees the lizard's chest also folded skin (the
   front legs swing into the flanks; measured before the legs were
   thickened). It gives no warnings, because the
   format has no joint limits and a fixed angle would flag bends an animal
   never makes.
5. **Format fields designed during the build, not taken from the spec:**
   - Level 2: `bind = "chain"`; `pattern = { kind = "bands", color, count, width }`
     on a material; a 1024 px texture; the snake's chain runs tail to snout.
   - Level 3: `kind = "sheet_membrane"` with `attach = { part, angle }`,
     `rays = [{ from = [t, out], to = [t, out] }]` and a required
     `solidify = { thickness }`; `mirror_x` on a joint mirrors its subtree
     with `_l`/`_r` ids; `mirror_x` on a part builds an exact mirror image.
   - Level 4: one-joint rigid parts as `joints = [j]` with
     `path = [[x,y,z], ...]`; `poly = "rect"`; `crease` on a section and
     `corner_crease` on a part (0 to 4, each step halves the bevel);
     `[[pose.targets]]` with `joint`, `pos`, `pole`, `mirror_x`, solved as a
     two-bone limb, stored as node rotations over the bind pose.
   - Level 5: `join = "<sweep>"`; `bind = "segments"`; `end = "cap" | "point"`;
     `claw = { length, spread, curl, toward }`.
   - Level 6: sweeps that run up and down the skeleton; `twist = n` on a
     joint; `spring = { stiffness, drag, gravity }`; `paw = { digits, length,
     spread, curl, toward, tip }`; `bind = "smooth"`. Twist and spring
     settings are written as glTF node extras in a format of tool-0's own
     (not `VRMC_springBone`), so engines ignore them unless taught to read
     them.
6. **Looks chosen during the build:** colours and proportions of all six
   characters, e.g. the robot's cream, orange and chrome, the beetle's
   mahogany shell, the lizard's plain green with amber eyes and a lower jaw
   that hangs below the head.

### Open problems

1. **The bend test flags the fish and the beetle.** The test arrived at
   level 6, after those characters were made, and during level 6 the owner
   asked not to re-check levels 1 to 5, so these have not been investigated:
   bending the fish's `spine_02` 45 degrees makes 62 new triangle crossings
   and squashes an edge to 1.6% of its length (likely the thin fins, not
   confirmed); bending the beetle's `thorax` makes 85 crossings, and an edge
   stretches to 4.2 times its length.
2. **Thin, flat paws pinch.** The lizard's worst pinch is at the paws (0.17
   at `foot_l`, 0.22 at `hand_l`): a paw 3 to 4 mm thick bent 45 degrees at
   the toes flattens under linear blend skinning, the only skinning glTF
   offers. Knees and elbows pinch to 0.3 to 0.5 on the inside of the bend for
   the same reason.
3. **Hand authoring.** The snake, beetle and lizard files were written by
   the scripts in `review/generators/`, which turn fractions along each bone
   into section `t` values. The fish and robot files were written directly.
   Whether an agent can write these files unaided is open (deferred by the
   owner).
4. **Missing detail.** The snake has no eyes and no head pattern (noted by
   the owner, deferred). Patterns on joined meshes are not built, so the
   beetle and lizard are a single flat colour each (the lizard has no belly
   colour).
5. **Determinism is only checked on one machine** (Windows x64; debug
   against release and repeated runs). Other platforms and WebAssembly are
   untested (deferred by the owner).
6. **The lizard uses 4 bones per vertex,** the glTF limit, where a leg meets
   the body.
7. **No animation in the GLBs.** All motion is viewer code; the spring tail
   is a simple simulation in the viewer, not a standard.
8. **No version history.** Version control was deferred until after level
   10; this repo starts from one commit holding the state at level 6.

### Not built yet (by the spec's build order)

| Module | Built | Not built yet (level first needed) |
|---|---|---|
| File | Parsing with exact paths and fixes; semantic errors all reported at once | Unknown or missing fields still stop at the first one |
| Mesh | Catmull-Clark with semi-sharp creases, exact limit surface, UVs carried through | Open edges for single-sided sheets |
| Skeleton | Joint tree, mirroring, posing by target, twist bones, spring settings | Helper bones (9) |
| Geometry | Sweeps (along chains, through joints, along paths), sheets, joins | Hubs of eight or more branches (10), shells, straps, arrays (7 to 9) |
| Builders | Claws, points, paws | Mitten hands (7), fingers (8), faces (7 to 10) |
| Skin | Rigid, chain, segments, smooth | Delta mush bake (see decision 1) |
| Surface | UVs from construction, banded texture | Patterns on joined meshes, colour rules, baked shading (8), 2048 texture set (9) |
| Checks | Budgets, validity, height, ground, bend test | Warnings from the bend test (see decision 4) |
| Export | GLB with skin, UVs, PNGs, pose, extras | Detail levels (9) |
| Interface | `compile`, following axi.md | `schema`, `patch`, `pose`, `preview`, `export`; MCP server; agent skill |

## Tried, dropped and fixed along the way

- Level 1: the first slime looked like an egg and was reshaped.
- Level 2: a 512 px texture gave soft band edges; raised to 1024 px. UVs
  were added to every character because the spec requires them.
- Level 3: a character with two materials loads as two meshes; the viewer,
  the three.js check and the Blender report each looked at only one, and
  were fixed.
- Level 4: fully metallic parts rendered black in the viewer (nothing to
  reflect); a room environment was added. A chain-bound fin on a rigid body
  became an error. The checks were changed to measure skinning from the bind
  pose.
- Level 5: skin overstretched at leg joints, so each joint's bend zone was
  widened to one section radius, and creases at leg joints were removed
  (they left slivers). Debug and release builds gave different bytes because
  of trigonometry on compile-time constants; replaced with exact values. A
  sheet with `join` crashed validation; now an error, with a test.
- Level 6: the delta mush bake (decision 1). The first pinch measure
  (distance from the joint) gave the same value, cos 30 degrees, at every
  joint, so it was replaced by distance from the vertex's own bones. That
  first counted the jaw swinging near the throat as pinching, so only bones
  a vertex follows count. Joints that only twist were skipped by mistake,
  and fixed. The legs were thickened (they looked spindly) and the jaw
  lowered (where it met the head it left a jagged line).

## Reproduce

Toolchain used: Rust 1.100.1, Node 24.22.3 (three.js r187, gltf-validator
2.0.0-dev.3.10), Blender 5.3.1, Python 3.12 (generators only), Windows 10.

```
cargo test
cargo build --release
target/release/tool-0 compile examples/lizard.toml
cd verify && npm install && cd ..
node verify/validate.mjs examples/lizard.glb
node verify/three_check.mjs examples/lizard.glb
blender -b --factory-startup --python-exit-code 1 --python verify/blender_check.py -- examples/lizard.glb
node verify/serve.mjs        # viewer at http://localhost:5177/
python review/generators/lizard_gen.py examples/lizard.toml smooth
```

Built with Claude Code over 2026-12-17 and 2026-12-18.
