"""Writes examples/beetle.toml: joint positions from world coordinates, and
section t values from (bone, fraction along it). Run with the output path."""
import math
import sys

out_path = sys.argv[1]

# --- skeleton, world positions (metres; +Y up, +Z front, +X left) ----------
body = [
    ("abdomen", "root", (0.0, 0.034, -0.045)),
    ("thorax", "abdomen", (0.0, 0.036, 0.012)),
    ("head", "thorax", (0.0, 0.032, 0.040)),
    ("head_end", "head", (0.0, 0.028, 0.058)),
]
# Legs: (n, parent, coxa, femur, tibia, tarsus, foot)
legs = [
    (1, "thorax", (0.012, 0.025, 0.0243), (0.024, 0.021, 0.0283), (0.040, 0.026, 0.0423), (0.046, 0.004, 0.0553), (0.049, 0.003, 0.0683)),
    (2, "abdomen", (0.016, 0.025, -0.006), (0.028, 0.021, -0.006), (0.048, 0.026, -0.002), (0.059, 0.004, -0.001), (0.066, 0.003, -0.010)),
    (3, "abdomen", (0.016, 0.025, -0.024), (0.028, 0.021, -0.027), (0.046, 0.026, -0.036), (0.054, 0.004, -0.048), (0.057, 0.003, -0.062)),
]

world = {"root": (0.0, 0.0, 0.0)}
joints = []
def joint(id, parent, pos, mirror=False):
    world[id] = pos
    p = world[parent]
    local = tuple(round(pos[i] - p[i], 6) for i in range(3))
    joints.append((id, parent, local, mirror))

for id, parent, pos in body:
    joint(id, parent, pos)
for n, parent, *pts in legs:
    names = [f"{s}{n}_l" for s in ("coxa", "femur", "tibia", "tarsus", "foot")]
    prev = parent
    for k, (name, pos) in enumerate(zip(names, pts)):
        joint(name, prev, pos, mirror=(k == 0))
        prev = name

def dist(a, b):
    return math.dist(world[a], world[b])

def ts(chain, at):
    """t for (bone index, fraction) pairs along a chain of joint ids."""
    d = [0.0]
    for a, b in zip(chain, chain[1:]):
        d.append(d[-1] + dist(a, b))
    total = d[-1]
    return [round((d[k] + u * (d[k + 1] - d[k])) / total, 4) for k, u in at]

def fmt(x):
    return f"{x:.4f}".rstrip("0").rstrip(".") if x != 0 else "0.0"

def sections(chain, rows, poly):
    """rows: (bone, fraction, sx, sy, crease)"""
    t = ts(chain, [(k, u) for k, u, *_ in rows])
    lines = []
    for ti, (k, u, sx, sy, crease) in zip(t, rows):
        c = f", crease = {crease}" if crease else ""
        lines.append(f'  {{ t = {ti}, poly = "{poly}", scale = [{fmt(sx)}, {fmt(sy)}]{c} }},')
    return "\n".join(lines)

body_chain = [b[0] for b in body]
# Body: elytra (abdomen bone), pronotum (thorax bone), head (head bone).
body_rows = [
    (0, 0.0, 0.004, 0.004, 0),
    (0, 0.06, 0.015, 0.011, 0),
    (0, 0.2, 0.023, 0.016, 0),
    (0, 0.45, 0.026, 0.018, 0),
    (0, 0.75, 0.0255, 0.0175, 0),
    (0, 0.93, 0.023, 0.016, 0),
    (1, 0.0, 0.019, 0.0125, 1),
    (1, 0.12, 0.022, 0.0145, 0),
    (1, 0.55, 0.0235, 0.0155, 0),
    (1, 0.88, 0.017, 0.012, 0),
    (2, 0.0, 0.0105, 0.0085, 1),
    (2, 0.2, 0.0125, 0.0098, 0),
    (2, 0.7, 0.012, 0.0092, 0),
    (2, 1.0, 0.006, 0.0045, 0),
]
leg_rows = [
    (0, 0.0, 0.004, 0.004, 0),
    (0, 0.7, 0.0038, 0.0038, 0),
    (1, 0.0, 0.0026, 0.0026, 0),
    (1, 0.3, 0.003, 0.0044, 0),
    (1, 0.75, 0.0028, 0.0038, 0),
    (2, 0.0, 0.0019, 0.0019, 0),
    (2, 0.45, 0.0022, 0.0028, 0),
    (2, 0.9, 0.0024, 0.0033, 0),
    (3, 0.0, 0.0014, 0.0014, 0),
    (3, 0.5, 0.0014, 0.0013, 0),
    (3, 1.0, 0.0012, 0.0011, 0),
]

lines = []
w = lines.append
w("""# Level 5: armored beetle.
# Six legs and a horn meet the body as one mesh: where each leaves the body
# a hole is cut and bridged to it. Legs and body are split into rigid
# segments that bend only at their joints. Each leg ends in a pair of hooked
# claws; the horn narrows to a point.
#
# Axes: +Y up, +Z front, +X the beetle's left. Metres.
# Section t values were computed from fractions along each bone by a helper
# script, as for the snake.

[meta]
name = "beetle"
target_height_m = 0.074
tri_budget = 20000
subdivisions = 1

# --- skeleton -------------------------------------------------------------
# The body runs back to front: elytra, pronotum, head. Each leg hangs from
# the body bone it meets: front legs from the pronotum, the others from the
# elytra.
""")
for id, parent, local, mirror in joints:
    w("[[skeleton.joints]]")
    w(f'id = "{id}"')
    w(f'parent = "{parent}"')
    w(f"pos = [{', '.join(fmt(v) for v in local)}]")
    if mirror:
        w("mirror_x = true")
    w("")

w("""# --- parts ----------------------------------------------------------------

[[parts]]
id = "body"
kind = "sweep"
joints = ["abdomen", "thorax", "head", "head_end"]
bind = "segments"
material = "shell"
sections = [""")
w(sections(body_chain, body_rows, "oval_24"))
w("]\n")

for n, *_ in legs:
    chain = [f"{s}{n}_l" for s in ("coxa", "femur", "tibia", "tarsus", "foot")]
    w("[[parts]]")
    w(f'id = "leg{n}_l"')
    w('kind = "sweep"')
    w(f"joints = [{', '.join(chr(34) + c + chr(34) for c in chain)}]")
    w('bind = "segments"')
    w('material = "leg"')
    w('join = "body"')
    w("mirror_x = true")
    w("claw = { length = 0.005, spread = 60, curl = 100 }")
    w("sections = [")
    w(sections(chain, leg_rows, "oval_8"))
    w("]\n")

w("""# The horn grows from the top of the head and curls back.
[[parts]]
id = "horn"
kind = "sweep"
joints = ["head"]
path = [[0.0, 0.004, 0.0095], [0.0, 0.013, 0.0165], [0.0, 0.025, 0.0195], [0.0, 0.036, 0.0155], [0.0, 0.042, 0.0075]]
bind = "rigid"
material = "shell"
join = "body"
end = "point"
sections = [
  { t = 0.0, poly = "oval_8", scale = [0.0042, 0.0046] },
  { t = 0.3, poly = "oval_8", scale = [0.0036, 0.004] },
  { t = 0.6, poly = "oval_8", scale = [0.0026, 0.0028] },
  { t = 0.8, poly = "oval_8", scale = [0.0018, 0.0019] },
]

[[parts]]
id = "eye_l"
kind = "sweep"
joints = ["head"]
path = [[0.0112, 0.0015, 0.006], [0.0124, 0.0015, 0.0068]]
bind = "rigid"
material = "eye"
mirror_x = true
sections = [
  { t = 0.0, poly = "oval_8", scale = [0.0024, 0.0024], crease = 3 },
  { t = 1.0, poly = "oval_8", scale = [0.0024, 0.0024], crease = 3 },
]

# --- materials ------------------------------------------------------------

[materials.shell]
base = "#4A2418"
roughness = 0.28
metallic = 0.0

[materials.leg]
base = "#2B1710"
roughness = 0.4

[materials.eye]
base = "#16110F"
roughness = 0.15
""")
open(out_path, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
print("wrote", out_path)
