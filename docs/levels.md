# Example characters by difficulty: levels 1 to 10

> Copy of the owner's design doc, 2026-12-17, converted to Markdown. The byline is left out.

## How difficulty is judged

A character gets harder as it needs more kinds of geometry, more places where parts meet, and more surface that has to bend. The ranking is a judgment from the research; nothing has been built yet.

- **Parts:** one shape is easy; many shapes that must fit together are not.
- **Junctions:** a limb joining a body as one clean mesh is the first hard problem. More limbs at one spot make it harder.
- **Bending:** rigid parts on single bones are easy. Skin that stretches across a joint is hard.
- **Faces and hands:** these need their own builders and the most bones.
- **Layers:** armor, clothing, straps, hair and capes sit on top of the body and must move with it.
- **Budgets:** the final bar is 30,000 triangles, at most 256 bones, and about 70 bones in the face.

## The ten levels

Each level adds one or two new problems on top of the level before it.

| Level | Example | Others at this level | What makes it this level |
|---|---|---|---|
| 1 | Slime blob | Pebble creature, floating orb | One rounded shape on one bone. No branching, no bending, one colour. |
| 2 | Snake | Worm, eel, tentacle | One long tapering body on a chain of bones. First smooth bending. |
| 3 | Fish | Tadpole, manta ray | A body plus thin fins attached to it. First attached parts and left-right mirroring. |
| 4 | Round robot with stubby arms and legs | Toy mech, walking lantern | Branching skeleton, but every part is rigid and parts overlap instead of merging. First hard bevels. |
| 5 | Armored beetle | Crab, scorpion | Several legs meet the body as one mesh. Segmented rigid limbs, claws, a horn. |
| 6 | Stylized lizard | Dog, fox, wingless dragon | Soft body that bends at shoulders and hips. Paws, a springy tail, a jaw and eyes. |
| 7 | Chunky golem with mitten hands | Mascot, toy knight, stout goblin | Upright two-legged body. Simple face with eyes and jaw. First armor plates. |
| 8 | Stylized human adventurer | Elf ranger, kid explorer | Five-finger hands, eyelids, lips, brows, chunk hair, fitted clothes. |
| 9 | Armored knight with a cape | Crow-headed duelist in a long coat, dwarf blacksmith with a mechanical arm | Layered armor, straps, cloth that swings, asymmetry, full texture rules, four detail levels. |
| 10 | Four-armed moth knight | Six-eyed serpent sorceress, centaur paladin | Unusual body plan with wings and antennae, an expressive non-human face, and every final budget met at once. |

## What each level needs from the tool

A level can only be built once the tool has everything listed for it and for every level below it.

| Level | New capability the tool must have |
|---|---|
| 1 | Read the character file. Build one shape. Smooth it. Bind it to one bone. Export a GLB that opens in an engine. |
| 2 | Sweep a shape along a chain of bones. Smooth skin weights along the chain. Basic UVs and a simple pattern material. |
| 3 | Thin sheet parts. Attaching one part to another. Mirroring left to right. |
| 4 | Branching skeletons. One-bone rigid binding. Crease weights for bevels. Posing limbs by target position. Several materials. |
| 5 | Hubs where three or more limbs join a body as one clean mesh. Limbs split into rigid segments. Claw and tip builders. |
| 6 | Skin weights across bending joints. Twist bones. A bend test that reports pinching and overlap. Paw builder. Spring bones. |
| 7 | Shoulder and hip templates for upright bodies. Mitten hand builder. Basic face with eye sockets and a jaw. Separate rigid shells for armor. |
| 8 | Finger builder. Eyelid and lip loops. Hair chunks swept along curves. Clothing as an offset layer. Colour rules and baked shading. |
| 9 | Layered shells with helper bones. Straps that wrap a body. Cloth bone grids. Per-part asymmetry. Four detail levels. Full 2048 texture set. |
| 10 | Hubs with eight or more branches. Wings and antennae. A face of about 70 bones that works on non-human heads. All budgets enforced. |
