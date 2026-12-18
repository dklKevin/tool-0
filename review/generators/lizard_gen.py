"""Writes examples/lizard.toml: joint positions from world coordinates, and
section t values from (bone, fraction along it). Run with the output path
and the binding for the body and legs (default smooth)."""
import math
import sys

out_path = sys.argv[1]
bind = sys.argv[2] if len(sys.argv) > 2 else "smooth"

# --- skeleton, world positions (metres; +Y up, +Z front, +X left) ----------
world = {"root": (0.0, 0.0, 0.0)}
joints = []


def joint(id, parent, pos, extra=""):
    world[id] = pos
    p = world[parent]
    local = tuple(round(pos[i] - p[i], 6) for i in range(3))
    joints.append((id, parent, local, extra))


joint("pelvis", "root", (0.0, 0.072, -0.04))
joint("tail1", "pelvis", (0.0, 0.066, -0.11), 'spring = { stiffness = 0.8, drag = 0.35 }')
joint("tail2", "tail1", (0.0, 0.055, -0.19))
joint("tail3", "tail2", (0.0, 0.042, -0.27))
joint("tail4", "tail3", (0.0, 0.030, -0.35))
joint("tail5", "tail4", (0.0, 0.020, -0.43))
joint("tail6", "tail5", (0.0, 0.014, -0.50))
joint("spine", "pelvis", (0.0, 0.078, 0.04))
joint("chest", "spine", (0.0, 0.078, 0.12))
joint("neck", "chest", (0.0, 0.083, 0.175))
joint("head", "neck", (0.0, 0.092, 0.21))
joint("snout", "head", (0.0, 0.084, 0.30))
joint("jaw", "head", (0.0, 0.076, 0.212))
# Front legs: out from the chest, down at the elbow, the hand forward.
joint("shoulder_l", "chest", (0.03, 0.066, 0.125), "mirror_x = true")
joint("elbow_l", "shoulder_l", (0.075, 0.062, 0.13), "twist = 1")
joint("wrist_l", "elbow_l", (0.085, 0.014, 0.14))
joint("hand_l", "wrist_l", (0.098, 0.006, 0.165))
# Hind legs: out from the hips, down at the knee, the foot forward and out.
joint("hip_l", "pelvis", (0.03, 0.062, -0.04), "mirror_x = true")
joint("knee_l", "hip_l", (0.082, 0.058, -0.03), "twist = 1")
joint("ankle_l", "knee_l", (0.094, 0.013, -0.045))
joint("foot_l", "ankle_l", (0.114, 0.006, -0.022))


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
    """rows: (bone, fraction, sx, sy)"""
    t = ts(chain, [(k, u) for k, u, *_ in rows])
    return "\n".join(
        f'  {{ t = {ti}, poly = "{poly}", scale = [{fmt(sx)}, {fmt(sy)}] }},' for ti, (k, u, sx, sy) in zip(t, rows)
    )


body_chain = ["tail6", "tail5", "tail4", "tail3", "tail2", "tail1", "pelvis", "spine", "chest", "neck", "head", "snout"]
# Bones: 0..5 tail (tip first), 6 pelvis-spine, 7 spine-chest, 8 chest-neck,
# 9 neck-head, 10 head-snout.
body_rows = [
    (0, 0.0, 0.003, 0.003),
    (0, 0.5, 0.005, 0.005),
    (1, 0.5, 0.008, 0.0075),
    (2, 0.5, 0.011, 0.010),
    (3, 0.5, 0.015, 0.013),
    (4, 0.5, 0.019, 0.016),
    (5, 0.5, 0.025, 0.020),
    (6, 0.0, 0.031, 0.024),
    (6, 0.5, 0.036, 0.026),
    (7, 0.4, 0.038, 0.027),
    (7, 1.0, 0.034, 0.025),
    (8, 0.6, 0.024, 0.020),
    (9, 0.6, 0.026, 0.021),
    (10, 0.3, 0.027, 0.019),
    (10, 0.75, 0.019, 0.013),
    (10, 1.0, 0.008, 0.006),
]
front_chain = ["shoulder_l", "elbow_l", "wrist_l", "hand_l"]
front_rows = [
    (0, 0.0, 0.013, 0.013),
    (0, 0.5, 0.0108, 0.0105),
    (1, 0.0, 0.0094, 0.0092),
    (1, 0.5, 0.0082, 0.008),
    (1, 0.95, 0.0072, 0.007),
    (2, 0.5, 0.009, 0.0052),
    (2, 1.0, 0.012, 0.0042),
]
hind_chain = ["hip_l", "knee_l", "ankle_l", "foot_l"]
hind_rows = [
    (0, 0.0, 0.016, 0.016),
    (0, 0.5, 0.0132, 0.013),
    (1, 0.0, 0.0108, 0.0106),
    (1, 0.5, 0.0092, 0.009),
    (1, 0.95, 0.0078, 0.0076),
    (2, 0.5, 0.0098, 0.0056),
    (2, 1.0, 0.013, 0.0044),
]

out = []
out.append("""# Level 6: a stylized lizard. A soft body from the tail's tip through the
# hips to the snout, bending at the shoulders and hips; paws of five toes; a
# springy tail; a jaw that opens; and eyes.
# Section t values come from fractions along each bone, computed by a helper
# script, as for the snake and the beetle.

[meta]
name = "lizard"
target_height_m = 0.113
tri_budget = 30000
subdivisions = 1
""")
for id, parent, local, extra in joints:
    out.append("[[skeleton.joints]]")
    out.append(f'id = "{id}"')
    out.append(f'parent = "{parent}"')
    out.append(f"pos = [{fmt(local[0])}, {fmt(local[1])}, {fmt(local[2])}]")
    if extra:
        out.append(extra)
    out.append("")

out.append(f"""[[parts]]
id = "body"
kind = "sweep"
joints = [{", ".join(f'"{j}"' for j in body_chain)}]
bind = "{bind}"
material = "skin"
sections = [
{sections(body_chain, body_rows, "oval_24")}
]

[[parts]]
id = "front_leg_l"
kind = "sweep"
joints = [{", ".join(f'"{j}"' for j in front_chain)}]
bind = "{bind}"
material = "skin"
join = "body"
mirror_x = true
paw = {{ digits = 5, length = [0.011, 0.019, 0.018, 0.015, 0.010], spread = 80, curl = 25 }}
sections = [
{sections(front_chain, front_rows, "oval_12")}
]

[[parts]]
id = "hind_leg_l"
kind = "sweep"
joints = [{", ".join(f'"{j}"' for j in hind_chain)}]
bind = "{bind}"
material = "skin"
join = "body"
mirror_x = true
paw = {{ digits = 5, length = [0.012, 0.024, 0.020, 0.016, 0.010], spread = 85, curl = 25 }}
sections = [
{sections(hind_chain, hind_rows, "oval_12")}
]

# The lower jaw: a rigid shell that hangs under the head, so the mouth
# reads as a line along each side.
[[parts]]
id = "jaw"
kind = "sweep"
joints = ["jaw"]
path = [[0.0, -0.006, -0.004], [0.0, -0.0065, 0.045], [0.0, -0.004, 0.08]]
bind = "rigid"
material = "skin"
sections = [
  {{ t = 0.0, poly = "oval_16", scale = [0.017, 0.0075] }},
  {{ t = 0.5, poly = "oval_16", scale = [0.0205, 0.008] }},
  {{ t = 0.85, poly = "oval_16", scale = [0.0125, 0.0055] }},
  {{ t = 1.0, poly = "oval_16", scale = [0.004, 0.003] }},
]

# The mouth's floor and roof, hidden until the jaw opens.
[[parts]]
id = "tongue"
kind = "sweep"
joints = ["jaw"]
path = [[0.0, 0.0005, 0.002], [0.0, 0.0, 0.065]]
bind = "rigid"
material = "mouth"
sections = [
  {{ t = 0.0, poly = "oval_12", scale = [0.013, 0.0025] }},
  {{ t = 0.7, poly = "oval_12", scale = [0.012, 0.0025] }},
  {{ t = 1.0, poly = "oval_12", scale = [0.006, 0.002] }},
]

[[parts]]
id = "palate"
kind = "sweep"
joints = ["head"]
path = [[0.0, -0.0215, 0.006], [0.0, -0.019, 0.068]]
bind = "rigid"
material = "mouth"
sections = [
  {{ t = 0.0, poly = "oval_12", scale = [0.017, 0.002] }},
  {{ t = 0.7, poly = "oval_12", scale = [0.014, 0.002] }},
  {{ t = 1.0, poly = "oval_12", scale = [0.007, 0.0015] }},
]

[[parts]]
id = "eye_l"
kind = "sweep"
joints = ["head"]
path = [[0.0185, 0.004, 0.025], [0.0195, 0.016, 0.026]]
bind = "rigid"
material = "eye"
mirror_x = true
sections = [
  {{ t = 0.0, poly = "oval_12", scale = [0.004, 0.004] }},
  {{ t = 0.25, poly = "oval_12", scale = [0.0075, 0.0075] }},
  {{ t = 0.75, poly = "oval_12", scale = [0.0075, 0.0075] }},
  {{ t = 1.0, poly = "oval_12", scale = [0.004, 0.004] }},
]

[[parts]]
id = "pupil_l"
kind = "sweep"
joints = ["head"]
path = [[0.022, 0.0105, 0.0262], [0.0272, 0.0125, 0.0262]]
bind = "rigid"
material = "pupil"
mirror_x = true
sections = [
  {{ t = 0.0, poly = "oval_12", scale = [0.0034, 0.0034] }},
  {{ t = 1.0, poly = "oval_12", scale = [0.0034, 0.0034] }},
]

[materials.skin]
base = "#5FA04E"
roughness = 0.55

[materials.eye]
base = "#E3A72F"
roughness = 0.2

[materials.pupil]
base = "#16120F"
roughness = 0.15

[materials.mouth]
base = "#B65A5E"
roughness = 0.6
""")
open(out_path, "w", encoding="utf-8", newline="\n").write("\n".join(out))
print("wrote", out_path)
