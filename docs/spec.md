# Claude Code handoff: text-to-3D character compiler in Rust

> Copy of the owner's design doc, 2026-12-17, converted to Markdown. The byline is left out.

## Goal

Build a Rust tool that turns a text description into a rigged, posable 3D character. An AI agent writes a small character file, and the tool compiles it into a GLB.

- **Name:** not chosen. `<tool>` is a placeholder in this document.
- **Users:** AI agents (Claude Code, Codex, any MCP client) told “use `<tool>` to build a ...”.
- **Subjects:** stylized characters and creatures with any body plan.
- **End goal:** Overwatch hero quality. See Final quality bar.
- **Status:** a design from research. No code exists and the file format has never been compiled.

## Owner’s rules

These are fixed. Do not trade them away for convenience.

**Hard constraints**

- Text is the only input. No image model anywhere in generating the character: no text-to-image, no multi-view image generation, no image-to-3D.
- The core is Rust and builds to one native binary. It must not need Blender or any other 3D application running. Keep a WebAssembly build possible.
- Output is GLB with a skeleton, skin weights (at most 4 bones per vertex), UVs and materials.
- Characters stay editable. Changing one part must not change any other part.
- The same character file always produces the same output.

**Working with the owner**

- The owner chooses the example characters and the scope. Ask; do not pick.
- Do not give time estimates.
- Build only what was asked. Do not start extra modules or features unprompted.
- Keep replies short and answer only what was asked.

## How it works

The tool is a character compiler: it builds the mesh around the skeleton, so the rig is correct by construction instead of being added afterwards.

1. **Write.** The agent writes a character file in TOML: skeleton, shapes around the bones, attached parts, materials, pose.
2. **Validate.** The tool rejects bad files with errors that name the exact path and the fix.
3. **Skeleton.** Joints are built, mirrored where asked, and given extra twist and spring bones.
4. **Geometry.** Each part compiles to a low-polygon quad cage with crease weights on its edges. Crease weight controls how sharp a bevel is.
5. **Smooth.** The cage is subdivided (Catmull-Clark with semi-sharp creases) to get the detailed surface. The exported mesh is a low subdivision level, triangulated.
6. **Skin.** Weights come from which bone built which part. Rigid parts bind to a single bone.
7. **Surface.** UVs come from how each part was built. Colour and shading come from rules: lighter convex edges, darker crevices, a dark-feet to light-head gradient, no pure black or white.
8. **Check.** The tool reports triangle and bone counts, mesh errors, and what happens when every joint bends.
9. **Export.** One GLB, with lower detail levels added later.

Four kinds of geometry are needed in the end, because one generic method fails on faces, hands and armor:

| Kind | Covers | Built from |
|---|---|---|
| Body | Torso, limbs, tails, necks | Cross-sections swept along bones, joined at hubs |
| Face and extremities | Eyes, mouth, hands, feet, claws | Dedicated builders with fixed edge-loop layouts |
| Shells | Armor, clothing, straps | Separate layers over the body, rigid or following the skin |
| Strands and sheets | Hair chunks, fur tufts, capes, wings, fins | Shapes swept along curves, and thin sheets with spring bones |

## Character file format

The format is a draft in TOML that has never been compiled. Treat it as a starting point and change it when the code shows it is wrong.

**Sections**

| Section | Holds |
|---|---|
| `meta` | Name, target height in metres, triangle budget |
| `palette` | Primary, secondary and accent colours, value gradient, brightness clamp |
| `skeleton.joints[]` | `id`, `parent`, `pos` relative to the parent, `role` (hub, chain, ik_limb, spring_chain, head), optional `twist`, `spring`, `mirror_x` |
| `parts[]` | `id`, `kind`, the joints or parent joint it follows, `bind`, shape data, `material`, optional `mirror_x` |
| `head` | Face mode (organic sockets, screen decal, or none), eyes, mouth |
| `autopods[]` | Hands, feet, paws, claws, hooves at the end of a limb |
| `materials` | Base colour, roughness, metallic, edge wear, procedural pattern |
| `pose` | Position targets for limbs, ground contacts, look-at targets, expression weights |

**Part kinds**

| Kind | What it builds | Examples |
|---|---|---|
| `sweep` | Cross-sections interpolated along a spine or bone chain. Options: open arc, rigid per bone, end caps. | Torso, limbs, tails, horns, coat skirts |
| `patch_net` | Four-sided patches between named 3D points, with a crease weight per edge | Helmets, shaped armor plates |
| `offset_shell` | A layer offset from a region of another part | Fitted clothing, aprons, visors |
| `sheet_membrane` | A thin sheet with spring bones | Capes, wings, fins, sashes |
| `wrap_strap` | A band wrapped around a body. Not yet designed in detail. | Belts, harnesses, saddle girths |
| `curve_array` | A child part repeated along a curve with scale and rotation ramps | Layered plates, spikes, hair chunks, rivets |
| `autopod` | `branched_digits` or `capped_shoe` builders | Hands, paws, talons, boots |

Any part can take `solidify` (thickness and rim crease) and `seams` (grooves cut along a path).

**Syntax sketch.** This shows the shape of a file only. It is not the first character.

**Known problems**

- Raw 3D coordinates are easy for an AI to get wrong. The draft’s own hand-written helmet contained invalid patches. Validation must be strict.
- Short cross-section names such as `oval_8`, `hex_bevel` and `cyl_12` are used but not yet defined. Define each one explicitly.
- Symmetry must be per part or per joint, not one global switch.
- Missing: a rigid part that spans two joints (pistons), faces with more than two eyes, a strap that wraps a body, an inner material for two-sided shells, a material blend along a sweep, and reusable part templates.

## First target

The first character is not chosen. The owner picks a level from [Example characters by difficulty: levels 1 to 10](https://claude.ai/artifact/C8gDMx4z9wDQFNhv1qikhD). Ask before starting.

Whatever is chosen, the first run goes the whole way from character file to rigged model. It is done when:

- The tool reads the character file and rejects a broken one with a clear error
- It writes a GLB that passes the Khronos glTF Validator with zero errors
- The GLB opens in Blender and in three.js
- Moving a bone moves the mesh as expected
- Running the tool twice on the same file gives identical output

## Build order

Modules are listed in dependency order. The last column says at which difficulty level each piece is first needed, so a low-level first target needs only the top rows.

| # | Module | What it does | Build from | First needed |
|---|---|---|---|---|
| 1 | File | Parse and validate the character file with path-accurate errors | `serde`, `toml` | Level 1 |
| 2 | Mesh | Half-edge quad mesh and Catmull-Clark subdivision with semi-sharp creases | DeRose, Kass, Truong 1998. OpenSubdiv as a correctness reference only. | Level 1 |
| 3 | Skeleton | Joint graph, mirroring, twist and spring bones. Limb posing by target position comes later. | Own code, `glam` | Level 1; posing at level 4 |
| 4 | Geometry | `sweep` first, then sheets, multi-limb hubs, patch nets, shells, arrays, straps | Dust3D and meshlite for skeleton-to-mesh ideas. The 2026 sphere-quadrangulation paper for hubs. | Sweep at 1; sheets at 3; hubs at 5; the rest at 7 to 9 |
| 5 | Builders | Hands, feet, claws, then faces | Own code. OpenRigLogic for how a face rig maps controls to joints. | Claws at 5; hands at 7; faces at 6 to 10 |
| 6 | Skin | Rigid and chain weights first. Then per-part smooth weights. Then compile-time delta mush baked down to standard weights. | Bounded biharmonic weights (Jacobson 2011). Direct Delta Mush (Le and Lewis 2019). dem-bones for the bake. `faer` for the linear algebra. | Simple at 1 and 2; full at 6 |
| 7 | Surface | UVs from construction, then the texture baker and colour rules | `mikktspace` for tangents. Valve’s Dota 2 character art guide for the rules. | Simple at 2; full at 8 |
| 8 | Checks | Budgets and mesh validity first. Then the bend test for pinching and self-overlap. | `parry3d` | Validity at 1; bend test at 6 |
| 9 | Export | GLB writer with skin data. Lower detail levels later. | `gltf-json` | Level 1; detail levels at 9 |
| 10 | Interface | Command line first. MCP server and agent skill after the compiler works. | See Tool surface | Level 1 |

Use pure-Rust crates so the WebAssembly build stays possible. Crates that wrap C++ (`opensubdiv-petite`, `xatlas-rs`, `meshopt`, `ort`) do not compile to plain WebAssembly.

## Tool surface and diagnostics

The target is six commands, exposed the same way on the command line and over MCP. The first run needs only `compile`.

| Command | Takes | Returns |
|---|---|---|
| `schema` | Optional topic | The file grammar, valid values and a minimal example |
| `compile` | A character file | A build, plus structured diagnostics |
| `patch` | A list of set, add and remove edits by path | A new revision. Only changed parts are rebuilt. All edits apply or none do. |
| `pose` | Pose targets, or a request to run the bend test | Joint warnings, ground clearance, deformation results |
| `preview` | Views and a mode (clay, textured, wireframe) | Rendered images from several angles. Whether agents may use these is an open decision. |
| `export` | Output path | The GLB, after a final budget check |

**Rules for the interface**

- Every command finishes from flags alone. No interactive prompts.
- Errors are structured, name the path in the character file, and suggest the next command or the fix.
- Output is short by default, with totals included so the agent does not need a second call.
- Exit codes: 0 success, 1 error, 2 usage error.
- Follow the conventions at [axi.md](https://axi.md) for agent-facing command-line tools.

**Diagnostics.** The values below are illustrative, not measured.

**Patterns worth copying**

| Project | Pattern |
|---|---|
| [Forma](https://github.com/wrong-nebula/forma) | A small binary, a compact text language, four MCP tools, mesh checks on by default, multi-view renders after each build |
| [rust-blender-mcp](https://github.com/EL4CTEO/rust-blender-mcp) | Typed tools, each change a transaction with a diff and rollback, batching many calls in one round trip |
| [Kiln](https://github.com/instruktlabs/kiln) | Rendered review plus structural checks, editable source kept beside the export |
| OpenAI’s hatch-pet skill | Generate, validate with scripts, then repair only the part that failed |

## Final quality bar

The end goal is the budget Blizzard set for Overwatch heroes. It applies to a level 10 character, not to the first target.

| Item | Budget |
|---|---|
| Triangles, highest detail level | 30,000 per hero |
| Detail levels | 4, each half the triangles of the one above |
| Bones | 256 maximum; most heroes use 200 to 225 |
| Face bones | About 70 |
| Bones per vertex | 4 maximum |
| Hero textures | 2048 x 2048 sets: colour plus occlusion, normal, specular plus roughness, emissive |
| Eye textures | 256 x 256, shared across heroes |

Source: Scott Goffman, principal tech artist at Blizzard, on the official Overwatch forums during the first game’s beta, [reported by GosuGamers](https://www.gosugamers.net/overwatch/news/35188-interesting-insight-into-overwatch-tech-art).

glTF has no quads and no crease weights. Creases live inside the compiler and the baked textures; the exported mesh is plain triangles.

## References and licences

Licences decide what can be copied, so check each one against the project licence before reading code closely.

**Code and specifications**

| Reference | Use it for | Licence |
|---|---|---|
| [Dust3D](https://github.com/huxingyi/dust3d) | Closest prior tool: skeleton nodes to mesh with automatic UVs and rig. It stops at low-poly. | MIT |
| [meshlite](https://github.com/huxingyi/meshlite) | Dust3D’s early mesh core, written in Rust | MIT |
| [dem-bones](https://github.com/electronicarts/dem-bones) | Turning a deforming mesh into standard skin weights | BSD 3-Clause |
| [OpenRigLogic](https://github.com/EpicGames/openriglogic) | How a face rig maps controls to joint movement | MIT |
| [Direct Delta Mush](https://www.ea.com/seed/news/siggraph2019-direct-delta-mush) | Good joint deformation from a simple bind | Paper |
| [Sphere quadrangulation at skeletal joints](https://arxiv.org/abs/2610.17803) | All-quad hubs for 3 to 20 limbs. The authors’ code is Python with plantri and CP-SAT, so the Rust version needs its own solver. | Paper; code licence unverified |
| [fidget](https://github.com/mkeeter/fidget) | Optional: implicit shapes and cut-outs for rigid parts | MPL-2.0 |
| [Valve’s Dota 2 character art guide](https://help.steampowered.com/faqs/view/0688-7692-4D5A-1935) | Encodable colour and value rules | Reference |
| Pixar, *Subdivision Surfaces in Character Animation* (DeRose, Kass, Truong, 1998) | The semi-sharp crease rules | Paper; link not checked |
| Bounded Biharmonic Weights (Jacobson and others, 2011) | Smooth automatic skin weights | Paper; link not checked |

**Do not copy or ship**

| Item | Reason |
|---|---|
| [Forma](https://github.com/wrong-nebula/forma) source | GPL-3.0-or-later. Study the design, not the code, unless the project is GPL. |
| Blender source (Skin modifier, Rigify) | GPL. Concepts only. |
| UniMate motion model weights | CC BY-NC 4.0, non-commercial |
| Roblox Cube weights | Research-only licence |
| Hunyuan3D open weights | Licence excludes the EU, the UK and South Korea |
| Any image model | Breaks the owner’s first rule |

**Rust crates:** `glam`, `faer`, `parry3d`, `gltf-json`, `mikktspace`, `serde`, `toml`, and `wgpu` for preview rendering.

## Open questions and undecided items

Two things are unknown until code runs, and six decisions belong to the owner.

**Unknown until built**

- Whether building a mesh around a skeleton can reach hero quality. Every earlier tool of this kind stopped at low-poly.
- Whether an AI can write the character file well. Named presets block new shapes; raw coordinates invite errors.

**Owner decisions**

| Decision | Options |
|---|---|
| First example character | Any level from the levels document |
| Tool name | Open |
| Project licence | MIT or Apache-2.0 (no GPL code may be copied in), or GPL (GPL references become usable) |
| Agents viewing rendered previews | Allow (no image is generated, only the tool’s own mesh is drawn), or text diagnostics only |
| Face rig depth in the first full version | About 70 bones from the start, or a small face first and the full one later |
| Implicit shapes for rigid parts | Sweeps and patches only, or add `fidget` for cut-outs |

**Not verified**

- The licence of the sphere-quadrangulation authors’ code, and of DTU’s GEL library.
- Any timing, binary size or line-count figure from the research. None was measured.
