"""Generates examples/snake.toml: joints on a gentle S-curve, belly on the ground."""
import math
import sys

# Joints tail-first, by distance along the body (m). The last is the snout tip.
JOINTS = [
    ("tail_tip", 0.00), ("tail_04", 0.08), ("tail_03", 0.16), ("tail_02", 0.25),
    ("tail_01", 0.35), ("body_06", 0.46), ("body_05", 0.57), ("body_04", 0.68),
    ("body_03", 0.79), ("body_02", 0.90), ("body_01", 1.00), ("neck", 1.10),
    ("head", 1.15), ("snout", 1.215),
]
# (distance, half-width, half-height)
PROFILE = [
    (0.000, 0.003, 0.003),
    (0.080, 0.008, 0.007),
    (0.200, 0.016, 0.014),
    (0.350, 0.025, 0.021),
    (0.600, 0.033, 0.027),
    (0.800, 0.034, 0.028),
    (1.000, 0.028, 0.024),
    (1.100, 0.021, 0.019),
    (1.150, 0.034, 0.020),
    (1.190, 0.026, 0.016),
    (1.215, 0.011, 0.008),
]
LIMIT_SHRINK = (2 + math.cos(2 * math.pi / 8)) / 3  # oval_8 ring on the limit surface
AMPLITUDE, WAVELENGTH = 0.13, 0.9


def curve(z, z_head):
    # Flat at the head end so the head points straight along +Z.
    return AMPLITUDE * math.cos(2 * math.pi * (z - z_head) / WAVELENGTH)


def depth_at(s):
    for (s0, _, d0), (s1, _, d1) in zip(PROFILE, PROFILE[1:]):
        if s <= s1:
            return d0 + (d1 - d0) * (s - s0) / (s1 - s0)
    return PROFILE[-1][2]


# Arc length along the curve, sampled densely from the snout back.
z_head = 0.0
samples = [(0.0, curve(0.0, z_head), 0.0)]  # (s from snout, x, z)
z, step = 0.0, 1e-4
while samples[-1][0] < JOINTS[-1][1] + 0.01:
    z -= step
    x = curve(z, z_head)
    _, px, pz = samples[-1]
    samples.append((samples[-1][0] + math.hypot(x - px, z - pz), x, z))


def at_from_snout(d):
    for (s0, x0, z0), (s1, x1, z1) in zip(samples, samples[1:]):
        if d <= s1:
            u = (d - s0) / (s1 - s0)
            return x0 + (x1 - x0) * u, z0 + (z1 - z0) * u
    raise ValueError(d)


total = JOINTS[-1][1]
world = []
for name, s in JOINTS:
    x, z = at_from_snout(total - s)
    world.append([x, LIMIT_SHRINK * depth_at(s), z])
# Centre on the origin in X and Z.
xs = [w[0] for w in world]
zs = [w[2] for w in world]
cx, cz = (max(xs) + min(xs)) / 2, (max(zs) + min(zs)) / 2
world = [[round(w[0] - cx, 3), round(w[1], 3), round(w[2] - cz, 3)] for w in world]

# Polyline distances, to turn profile distances into section t.
dist = [0.0]
for a, b in zip(world, world[1:]):
    dist.append(dist[-1] + math.dist(a, b))
joint_s = [s for _, s in JOINTS]


def t_of(s):
    for k in range(len(joint_s) - 1):
        if s <= joint_s[k + 1]:
            u = (s - joint_s[k]) / (joint_s[k + 1] - joint_s[k])
            return (dist[k] + u * (dist[k + 1] - dist[k])) / dist[-1]
    return 1.0


out = []
w = out.append
w("# Level 2: snake. One long tapering body on a chain of bones, bending smoothly,")
w("# with UVs and a banded pattern.")
w("")
w("[meta]")
w('name = "snake"')
w("target_height_m = 0.05")
w("tri_budget = 10000")
w("subdivisions = 2")
w("")
w("# The chain runs tail to snout, lying in a gentle S on the ground, head toward +Z.")
w("# The head joint sits at the back of the skull, so the head turns there;")
w("# the snout joint only marks the tip.")
prev = None
for (name, _), pos in zip(JOINTS, world):
    local = pos if prev is None else [round(a - b, 3) for a, b in zip(pos, prev)]
    local = [0.0 if abs(v) < 5e-4 else v for v in local]
    w("[[skeleton.joints]]")
    w(f'id = "{name}"')
    w(f'parent = "{"root" if prev is None else prev_name}"')
    w(f"pos = [{local[0]:.3f}, {local[1]:.3f}, {local[2]:.3f}]")
    w("")
    prev, prev_name = pos, name

w("# Thin tail, thickest mid-body, a narrow neck, then a wide flat head.")
w("[[parts]]")
w('id = "body"')
w('kind = "sweep"')
w("joints = [" + ", ".join(f'"{n}"' for n, _ in JOINTS) + "]")
w('bind = "chain"')
w('material = "scales"')
w("sections = [")
last_t = -1.0
for s, hw, hd in PROFILE:
    t = round(t_of(s), 3)
    assert t > last_t, (s, t)
    last_t = t
    w(f'  {{ t = {t:.3f}, poly = "oval_8", scale = [{hw:.3f}, {hd:.3f}] }},')
w("]")
w("")
w("[materials.scales]")
w('base = "#3A4630"')
w("roughness = 0.45")
w("metallic = 0.0")
w('pattern = { kind = "bands", color = "#D2B356", count = 16, width = 0.4 }')

text = "\n".join(out) + "\n"
open(sys.argv[1], "w", newline="\n").write(text)
print(text)
