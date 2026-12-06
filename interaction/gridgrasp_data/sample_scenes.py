"""GridGrasp v2 sampler: 1-5 large objects on a table; a gripper picks the one the prompt describes.

v1 (data/gridgrasp_test50) had up to 5x5 grids and framed a fixed table area, so objects covered only 2-5 tokens.
v2 frames the scene tightly (objects + gripper path only) and scales the gripper with the targets, so objects cover
roughly 5-14 tokens. Layouts: single, row of 2/3/4, 2x2 grid, free placement of 3-5 objects.

Every multi-object scene gives two videos: '_a' grasps A, '_b' grasps B. Same scene, camera and gripper home, so
frames 0-28 are identical (pack.py copies them from _a). The relation between A and B is the test category:
  1 same   all objects identical                         -> target named by position ("the second cube from the left")
    twin   A and B identical, the others different         -> attribute + position ("the red cube on the left")
  2 share  exactly one attribute differs (color/shape/size) -> that attribute ("the green cube", "the smallest cube")
  3 diff   shape, colour and size all differ               -> attributes ("the yellow ball")

Writes <out>/specs/<vid>.json (input to render_blender.py), <out>/index.json, <out>/sketch/*.png (2-D projection
sketch of frame 0 and the grasp frame, for checking the framing without rendering).

Conventions
  world      metres; table top z = 0; +x = image right (azimuth 0), +y = away from the camera, +z = up.
  pass_index objects 1..N: row = left to right; 2x2 = back-left, back-right, front-left, front-right;
             free = sorted by x. Table 240, wall 241, floor 242, gripper palm/wrist 250, fingers 251, rod 252.
Timeline (121 frames @ 24 fps; Wan VAE latent k <- frames 4k-3..4k, latent 0 <- frame 0), same as v1:
  0-28 hold at home (= VAE warm-up latents 0-7) | 29-72 travel at hover height, fingers pre-shape (latents 8-18)
  | 73-88 descend (19-22) | 89-96 close, contact at 96 (23-24) | 97-100 hold (25) | 101-120 lift (26-30)
"""
import argparse
import colorsys
import json
import math
import os
import zlib

import numpy as np
from shapely.geometry import MultiPoint

W, H, FPS, NF, TOK = 1280, 704, 24, 121, 32
T = dict(move0=29, move1=72, desc0=73, desc1=88, close0=89, contact=96, lift0=101, lift1=120)
VFOV_RANGE = (18.0, 24.0)   # narrow field of view: camera farther away, less perspective blow-up of the gripper
# gripper at scale 1 (metres); every scene multiplies all of it by its scale gs
G1 = dict(max_open=0.075, finger_t=0.008, finger_d=0.020, finger_top=0.045, finger_tip=0.010,
          palm_w=0.088, palm_d=0.042, palm_h=0.030, wrist_r=0.018, wrist_h=0.034, rod_r=0.013)
GS_RANGE = (0.45, 1.8)
OPEN_REL, OPEN_ABS = 1.22, 0.004   # finger gap before closing = OPEN_REL * width + OPEN_ABS * gs
CLEAR = 0.004      # minimum clearance between the gripper and objects that are not grasped

SHAPES = ["cube", "sphere", "cylinder", "cone", "hexprism"]
SHAPE_WORD = {"cube": "cube", "sphere": "ball", "cylinder": "cylinder", "cone": "cone", "hexprism": "hexagonal prism",
              "triprism": "triangular prism", "pyramid": "pyramid", "egg": "egg", "torus": "ring"}
SHAPE_PL = {"cube": "cubes", "sphere": "balls", "cylinder": "cylinders", "cone": "cones",
            "hexprism": "hexagonal prisms"}
COLORS = {  # sRGB 0-255 (CLEVR palette)
    "gray": (87, 87, 87), "red": (173, 35, 35), "blue": (42, 75, 215), "green": (29, 105, 20),
    "brown": (129, 74, 25), "purple": (129, 38, 192), "cyan": (41, 208, 208), "yellow": (255, 238, 51)}
SHAPE_PL.update({"triprism": "triangular prisms", "pyramid": "pyramids", "egg": "eggs", "torus": "rings"})
# out-of-distribution palettes (never used for the training set): see make_ood.py
OOD_SHAPES = ["triprism", "pyramid", "egg", "torus"]
OOD_COLORS = {"orange": (240, 120, 20), "pink": (235, 105, 170), "white": (225, 225, 225), "black": (28, 28, 28),
              "lime": (150, 215, 40)}
ID_SHAPES, ID_COLORS = list(SHAPES), dict(COLORS)
MATS = ["rubber", "metal"]
SIZE_CLASSES = {"small": (0.034, 0.040), "medium": (0.050, 0.058), "large": (0.072, 0.082)}
H_RATIO = {"triprism": (0.8, 1.2), "pyramid": (0.9, 1.3), "egg": (1.25, 1.45), "torus": (0.4, 0.4),
           "cube": (0.92, 1.08), "sphere": (1.0, 1.0), "cylinder": (0.8, 1.25), "cone": (0.9, 1.2),
           "hexprism": (0.8, 1.25)}
NUMW = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}
ORD = ["first", "second", "third", "fourth", "fifth"]

# (layout, n objects, category, sub) -- 26 scenes -> 2 + 24*2 = 50 videos
PLAN = [("single", 1, "single", None)] * 2 + [
    ("row", 2, "same", None), ("row", 2, "same", None), ("row", 2, "share", "color"), ("row", 2, "diff", None),
    ("row", 3, "same", None), ("row", 3, "share", "size"), ("row", 3, "share", "shape"), ("row", 3, "diff", None),
    ("row", 4, "same", None), ("row", 4, "twin", None), ("row", 4, "share", "color"), ("row", 4, "diff", None),
    ("grid", 4, "same", None), ("grid", 4, "share", "shape"), ("grid", 4, "diff", None), ("grid", 4, "diff", None),
    ("free", 3, "same", None), ("free", 5, "twin", None), ("free", 3, "share", "size"),
    ("free", 4, "share", "color"), ("free", 5, "share", "shape"), ("free", 3, "diff", None),
    ("free", 4, "diff", None), ("free", 5, "diff", None)]
GROUP = {"single": 0, "same": 1, "twin": 1, "share": 2, "diff": 3}


class Reject(Exception):
    pass


# ---------------------------------------------------------------------------------------------------- objects
def make_type(rng, shape=None, color=None, material=None, size_class=None, s=None, ratio=None, yaw=None):
    shape = shape or str(rng.choice(SHAPES))
    color = color or str(rng.choice(list(COLORS)))
    material = material or str(rng.choice(MATS))
    size_class = size_class or str(rng.choice(list(SIZE_CLASSES)))
    s = float(s if s is not None else rng.uniform(*SIZE_CLASSES[size_class]))
    ratio = 1.0 if shape == "sphere" else float(ratio if ratio is not None else rng.uniform(*H_RATIO[shape]))
    if yaw is None:
        yaw = float(rng.uniform(-10, 10)) if shape in ("cube", "hexprism", "triprism", "pyramid") else 0.0
    return dict(shape=shape, color=color, material=material, size_class=size_class, size=s, height=s * ratio,
                yaw=float(yaw), bevel=0.0 if shape in ("sphere", "egg", "torus") else 0.06 * s)


def same_type(a, b):
    return all(a[k] == b[k] for k in ("shape", "color", "material", "size", "height", "yaw"))


def half_xy(o):
    s, th = o["size"], math.radians(o["yaw"])
    if o["shape"] == "cube":
        e = 0.5 * s * (abs(math.cos(th)) + abs(math.sin(th)))
        return e, e
    if o["shape"] == "hexprism":  # Blender 6-gon: vertices at 90, 30, -30, ... deg from +x (flat faces toward +-x)
        ang = np.radians([90, 30, -30, -90, -150, 150]) + th
        return float(0.5 * s * np.abs(np.cos(ang)).max()), float(0.5 * s * np.abs(np.sin(ang)).max())
    if o["shape"] in POLY:
        ang, rad = POLY[o["shape"]](s)
        ang = ang + th
        return float(rad * np.abs(np.cos(ang)).max()), float(rad * np.abs(np.sin(ang)).max())
    return 0.5 * s, 0.5 * s


# new prism-like shapes: vertex angles (Blender n-gon starts at +y and goes clockwise) and circumradius for size s.
# The pyramid is a 4-vertex cone rendered with an extra 45 deg turn, so its base is an axis-aligned square of side s.
POLY = {"triprism": lambda s: (np.radians([90, -30, -150]), 0.5 * s),
        "pyramid": lambda s: (np.radians([135, 45, -45, -135]), s / math.sqrt(2))}


def footprint(o, pad=0.0):
    """Convex xy polygon of the object footprint (+pad)."""
    x, y = o["pos"]
    s, th = o["size"], math.radians(o["yaw"])
    if o["shape"] == "cube":
        k = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * (s / 2 + pad)
    elif o["shape"] == "hexprism":
        a = np.radians([90, 30, -30, -90, -150, 150])
        k = np.stack([np.cos(a), np.sin(a)], 1) * (s / 2 + pad / math.cos(math.pi / 6))
    elif o["shape"] in POLY:
        a, rad = POLY[o["shape"]](s)
        k = np.stack([np.cos(a), np.sin(a)], 1) * (rad + pad / math.cos(math.pi / len(a)))
    else:
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        k = np.stack([np.cos(a), np.sin(a)], 1) * (s / 2 + pad) / math.cos(math.pi / 24)
        th = 0.0
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return k @ R.T + np.array([x, y])


def rect(x0, x1, y0, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def sat_overlap(P, Q):
    for poly in (P, Q):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            ax = np.array([-e[1], e[0]])
            p, q = P @ ax, Q @ ax
            if p.max() < q.min() or q.max() < p.min():
                return False
    return True


def grasp_geom(o, g):
    """(finger gap at contact, TCP height at the grasp)."""
    s, h, sh = o["size"], o["height"], o["shape"]
    tip, ftop = g["finger_tip"], g["finger_top"]
    zg = max(0.45 * h if sh == "cone" else 0.35 * h if sh == "pyramid" else 0.5 * h, tip + 0.004, h + CLEAR - ftop)
    if sh in ("cube", "hexprism", "triprism"):
        w = 2 * half_xy(o)[0]
    elif sh == "pyramid":  # square cross-section shrinking to the apex: widest in the span = its lowest point
        w = 2 * half_xy(o)[0] * (1 - max(0.0, zg - tip) / h)
    elif sh == "egg":  # ellipsoid, equator at h/2
        zr = min(max(h / 2, zg - tip), zg + ftop)
        w = s * math.sqrt(max(1 - ((zr - h / 2) / (h / 2)) ** 2, 0.0))
    elif sh == "torus":  # lying flat, outer diameter s, tube centre at h/2
        w = s
    elif sh == "sphere":  # widest point inside the finger span [zg - tip, zg + ftop]
        zr = min(max(s / 2, zg - tip), zg + ftop)
        w = 2 * math.sqrt(max((s / 2) ** 2 - (zr - s / 2) ** 2, 0.0))
    elif sh == "cylinder":
        w = s
    else:  # frustum r1 = s/2 at z = 0, r2 = s/4 at z = h: widest in the span = its lowest point
        w = 2 * (s / 2 - (s / 4) * max(0.0, zg - tip) / h)
    return float(w), float(zg)


def gripper_dims(gs):
    g = {k: v * gs for k, v in G1.items()}
    g["scale"] = float(gs)
    return g


def open_gap(o, g):
    return min(OPEN_REL * o["grasp_width"] + OPEN_ABS * g["scale"], g["max_open"])


def grasp_clear(objs, t, g):
    """Open fingers + palm at the grasp pose of t must not touch any other object."""
    x, y = t["pos"]
    zg, gap = t["grasp_z"], open_gap(t, g)
    parts = []
    for sg in (-1, 1):
        xa, xb = x + sg * gap / 2, x + sg * (gap / 2 + g["finger_t"])
        parts.append((rect(min(xa, xb), max(xa, xb), y - g["finger_d"] / 2, y + g["finger_d"] / 2), zg - g["finger_tip"]))
    parts.append((rect(x - g["palm_w"] / 2, x + g["palm_w"] / 2, y - g["palm_d"] / 2, y + g["palm_d"] / 2),
                  zg + g["finger_top"]))
    arm = arm_pts(x, y, zg, g, length=0.4, n=40)
    for o in objs:
        if o is t:
            continue
        P = footprint(o, CLEAR)
        for R_, zlow in parts:
            if o["height"] + CLEAR > zlow and sat_overlap(P, R_):
                return False
        rad = float(np.linalg.norm(P - np.array(o["pos"]), axis=1).max())
        near = (np.hypot(arm[:, 0] - o["pos"][0], arm[:, 1] - o["pos"][1]) < rad) & (arm[:, 2] < o["height"] + CLEAR)
        if near.any():
            return False
    return True


# ---------------------------------------------------------------------------------------------------- camera
def look_at_basis(pos, tgt):
    f = tgt - pos
    f = f / np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r = r / np.linalg.norm(r)
    return r, np.cross(r, f), f


def project(P, pos, r, u, f, foc):
    d = np.asarray(P, float) - pos
    z = d @ f
    return np.stack([W / 2 + foc * (d @ r) / z, H / 2 - foc * (d @ u) / z], -1), z


def fit_camera(points, elev, az, margin, center0, vfov):
    """Orientation fixed by (elev, az); find look-at shift + distance so all points fit in the frame with margin."""
    foc = (H / 2) / math.tan(math.radians(vfov) / 2)
    e, a = math.radians(elev), math.radians(az)
    dirv = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])  # target -> camera
    tgt = np.array(center0, dtype=float)
    points = np.asarray(points, dtype=float)
    hi = 1.0
    for _ in range(14):
        lo, hi = 0.08, 8.0
        for _ in range(45):
            d = 0.5 * (lo + hi)
            pos = tgt + d * dirv
            uv, z = project(points, pos, *look_at_basis(pos, tgt), foc)
            ok = ((z > 0.05).all() and np.ptp(uv[:, 0]) <= (1 - 2 * margin) * W
                  and np.ptp(uv[:, 1]) <= (1 - 2 * margin) * H)
            hi, lo = (d, lo) if ok else (hi, d)
        pos = tgt + hi * dirv
        r, u, f = look_at_basis(pos, tgt)
        uv, z = project(points, pos, r, u, f, foc)
        du = 0.5 * (uv[:, 0].min() + uv[:, 0].max()) - W / 2
        dv = 0.5 * (uv[:, 1].min() + uv[:, 1].max()) - H / 2
        if abs(du) < 0.5 and abs(dv) < 0.5:
            break
        zc = float(np.median(z))
        tgt = tgt + (du / foc) * zc * r - (dv / foc) * zc * u
    pos = tgt + hi * dirv
    r, u, f = look_at_basis(pos, tgt)
    K = [[foc, 0.0, W / 2], [0.0, foc, H / 2], [0.0, 0.0, 1.0]]
    R_w2c = np.stack([r, -u, f])  # OpenCV camera: x right, y down, z forward
    return dict(location=pos.tolist(), look_at=tgt.tolist(), elev_deg=elev, az_deg=az, vfov_deg=vfov,
                distance=float(hi), margin=margin, K=K, R_w2c=R_w2c.tolist(), t_w2c=(-R_w2c @ pos).tolist(),
                blender_matrix_world=[[r[0], u[0], -f[0], pos[0]], [r[1], u[1], -f[1], pos[1]],
                                      [r[2], u[2], -f[2], pos[2]], [0, 0, 0, 1]])


def cam_project(cam, P, near=None):
    """Project world points; with near=d, points closer than d to the camera plane are dropped first."""
    pos = np.array(cam["location"])
    r, u, f = look_at_basis(pos, np.array(cam["look_at"]))
    P = np.asarray(P, float)
    if near is not None:
        P = P[(P - pos) @ f > near]
    return project(P, pos, r, u, f, cam["K"][0][0])


def obj_surface(o, dz=0.0, n=20):
    """Points on the object surface (convex shapes: the hull of their projection = silhouette)."""
    x, y = o["pos"]
    s, h = o["size"], o["height"]
    if o["shape"] == "sphere":
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        b = np.linspace(-np.pi / 2, np.pi / 2, 9)
        A, B = np.meshgrid(a, b)
        P = np.stack([np.cos(B) * np.cos(A), np.cos(B) * np.sin(A), np.sin(B)], -1).reshape(-1, 3) * (s / 2)
        return P + [x, y, s / 2 + dz]
    if o["shape"] == "egg":
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        b = np.linspace(-np.pi / 2, np.pi / 2, 9)
        A, B = np.meshgrid(a, b)
        P = np.stack([np.cos(B) * np.cos(A) * s / 2, np.cos(B) * np.sin(A) * s / 2, np.sin(B) * h / 2], -1).reshape(-1, 3)
        return P + [x, y, h / 2 + dz]
    if o["shape"] == "pyramid":
        fp = footprint(o)
        return np.array([[px, py, dz] for px, py in fp] + [[x, y, h + dz]])
    if o["shape"] in ("cube", "hexprism", "triprism"):
        fp = footprint(o)
        return np.array([[px, py, z + dz] for px, py in fp for z in (0.0, h)])
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r_top = s / 4 if o["shape"] == "cone" else s / 2
    return np.array([[x + rr * math.cos(t), y + rr * math.sin(t), z + dz]
                     for t in a for rr, z in ((s / 2, 0.0), (r_top, h))])


def gripper_pts(x, y, z, g, gap, palm=True):
    """Corner points of the fingers (+ palm). Framing only needs the fingers; palm, wrist and rod may leave the top."""
    if not palm:
        hw = gap / 2 + g["finger_t"]
        return [[x + a * hw, y + b * g["finger_d"] / 2, z + c] for a in (-1, 1) for b in (-1, 1)
                for c in (-g["finger_tip"], g["finger_top"])]
    hw = max(g["palm_w"] / 2, gap / 2 + g["finger_t"])
    return [[x + a * hw, y + b * g["palm_d"] / 2, z + c] for a in (-1, 1) for b in (-1, 1)
            for c in (-g["finger_tip"], g["finger_top"] + g["palm_h"])]


def arm_dir(g):
    th, ph = math.radians(g["arm_tilt"]), math.radians(g["arm_yaw"])
    return np.array([math.sin(ph) * math.sin(th), math.cos(ph) * math.sin(th), math.cos(th)])


def arm_pts(x, y, z, g, length=1.5, n=12):
    """Points on the arm: it leaves the wrist top and goes up and away from the camera (tilt from vertical)."""
    base = np.array([x, y, z + g["finger_top"] + g["palm_h"] + g["wrist_h"]])
    d = arm_dir(g)
    side = np.cross(d, [0.0, 0.0, 1.0])
    side = side / max(np.linalg.norm(side), 1e-9)
    up = np.cross(side, d)
    return np.array([base + t * d + g["rod_r"] * (a * side + b * up) for t in np.linspace(0, length, n)
                     for a in (-1, 1) for b in (-1, 1)])


def hull_area_px(uv):
    from scipy.spatial import ConvexHull
    try:
        return float(ConvexHull(uv).volume)
    except Exception:  # noqa: BLE001
        return 0.0


def clip_area(uv):
    """Area of the hull of uv clipped to the frame."""
    from shapely.geometry import MultiPoint, box
    return float(MultiPoint([tuple(p) for p in uv]).convex_hull.intersection(box(0, 0, W, H)).area)


# ---------------------------------------------------------------------------------------------------- motion
def minjerk(u):
    u = min(max(u, 0.0), 1.0)
    return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


def trajectory(home, o, g, hover, lift, gap_home):
    """Per-frame TCP position, finger inner gap and z offset of the grasped object."""
    w, zg = o["grasp_width"], o["grasp_z"]
    x, y = o["pos"]
    gap_t = open_gap(o, g)
    home = np.asarray(home, float)
    above, grasp = np.array([x, y, hover]), np.array([x, y, zg])
    tcp, gap, dz = [], [], []
    for f in range(NF):
        if f < T["move0"]:
            p, gp = home, gap_home
        elif f <= T["move1"]:
            u = minjerk((f - T["move0"] + 1) / (T["move1"] - T["move0"] + 1))
            p, gp = home + (above - home) * u, gap_home + (gap_t - gap_home) * u
        elif f <= T["desc1"]:
            p, gp = above + (grasp - above) * minjerk((f - T["desc0"] + 1) / (T["desc1"] - T["desc0"] + 1)), gap_t
        elif f < T["lift0"]:
            p = grasp
            gp = (gap_t + (w - gap_t) * minjerk((f - T["close0"] + 1) / (T["contact"] - T["close0"] + 1))
                  if f <= T["contact"] else w)
        else:
            p, gp = grasp + np.array([0, 0, lift]) * minjerk((f - T["lift0"] + 1) / (T["lift1"] - T["lift0"] + 1)), w
        tcp.append([float(v) for v in p])
        gap.append(float(gp))
        dz.append(float(p[2] - zg) if f >= T["lift0"] else 0.0)
    return dict(tcp=tcp, gap=gap, target_dz=dz)


# ---------------------------------------------------------------------------------------------------- scenes
def two_distinct(rng, n):
    a, b = rng.choice(n, 2, replace=False)
    return int(a), int(b)


def sample_types(rng, n, cat, sub, layout):
    """Object types in slot order + slot indices of A and B (None = decided after the layout)."""
    if cat == "single":
        return [make_type(rng)], 0, None
    if cat == "same":
        t = make_type(rng)
        types = [dict(t) for _ in range(n)]
        if layout == "free":
            return types, None, None
        if layout == "row" and n == 4:  # at least one interior slot ("the second cube from the left")
            while True:
                a, b = two_distinct(rng, n)
                if not {a, b} <= {0, n - 1}:
                    return types, a, b
        return (types, *two_distinct(rng, n))
    if cat == "twin":
        t = make_type(rng)
        others = []
        while len(others) < n - 2:
            o = make_type(rng)
            if (o["shape"], o["color"]) in [(t["shape"], t["color"])] + [(q["shape"], q["color"]) for q in others]:
                continue
            if o["color"] == t["color"] and o["shape"] == t["shape"]:
                continue
            others.append(o)
        slots = [int(s) for s in rng.permutation(n)]
        types = [None] * n
        types[slots[0]], types[slots[1]] = dict(t), dict(t)
        for s, o in zip(slots[2:], others):
            types[s] = o
        return types, slots[0], slots[1]
    if cat == "share":
        base = make_type(rng)
        if sub == "color":
            types = [dict(base, color=str(c)) for c in rng.choice(list(COLORS), n, replace=False)]
        elif sub == "shape":
            types = [make_type(rng, shape=str(sh), color=base["color"], material=base["material"],
                               size_class=base["size_class"], s=base["size"])
                     for sh in rng.choice(SHAPES, n, replace=False)]
        else:  # size: same shape / colour / material / proportions / yaw
            classes = ["small", "large"] if n == 2 else ["small", "medium", "large"]
            types = [make_type(rng, shape=base["shape"], color=base["color"], material=base["material"],
                               size_class=c, ratio=base["height"] / base["size"], yaw=base["yaw"]) for c in classes]
            types = [types[i] for i in rng.permutation(n)]
            sz = [t["size"] for t in types]
            a, b = int(np.argmax(sz)), int(np.argmin(sz))
            return (types, a, b) if rng.random() < 0.5 else (types, b, a)
        return (types, *two_distinct(rng, n))
    # diff: all shapes and colours distinct; sizes spread (small and large both present when n >= 3)
    shapes = rng.choice(SHAPES, n, replace=False)
    cols = rng.choice(list(COLORS), n, replace=False)
    classes = list(rng.choice(list(SIZE_CLASSES), n))
    if n >= 3:
        classes[:2] = ["small", "large"]
        classes = [classes[i] for i in rng.permutation(n)]
    types = [make_type(rng, shape=str(sh), color=str(c), size_class=str(k)) for sh, c, k in zip(shapes, cols, classes)]
    if rng.random() < 0.5:
        sz = [t["size"] for t in types]
        a, b = int(np.argmax(sz)), int(np.argmin(sz))
        return (types, a, b) if rng.random() < 0.5 else (types, b, a)
    return (types, *two_distinct(rng, n))


def gap_need(g, wmax):
    """Edge gap next to a target so that the open finger fits between it and its neighbour."""
    return (OPEN_REL - 1) * wmax / 2 + OPEN_ABS * g["scale"] / 2 + g["finger_t"] + CLEAR + 0.002


def layout_row(rng, objs, g, wmax):
    need = gap_need(g, wmax)
    sref = float(np.mean([o["size"] for o in objs]))
    gaps = [float(need + sref * (rng.uniform(0.0, 0.2) if rng.random() < 0.5 else rng.uniform(0.5, 1.1)))
            for _ in range(len(objs) - 1)]
    xs = []
    for i, o in enumerate(objs):
        hx = half_xy(o)[0]
        xs.append(hx if i == 0 else xs[-1] + half_xy(objs[i - 1])[0] + gaps[i - 1] + hx)
    c = 0.5 * ((xs[0] - half_xy(objs[0])[0]) + (xs[-1] + half_xy(objs[-1])[0]))
    for o, x in zip(objs, xs):
        o["pos"] = [float(x - c), float(rng.uniform(-0.006, 0.006))]
    return dict(gaps=gaps)


def layout_grid(rng, objs, g, wmax):  # slots: back-left, back-right, front-left, front-right
    need = gap_need(g, wmax)
    sref = float(np.mean([o["size"] for o in objs]))
    hx = [half_xy(o)[0] for o in objs]
    hy = [half_xy(o)[1] for o in objs]
    gx = float(need + sref * rng.uniform(0.0, 0.7))
    gy = float(sref * rng.uniform(0.2, 0.8))
    px = max(hx[0] + hx[1], hx[2] + hx[3]) + gx
    py = max(hy[0] + hy[2], hy[1] + hy[3]) + gy
    for k, o in enumerate(objs):
        r, c = divmod(k, 2)
        o["pos"] = [float((c - 0.5) * px + rng.uniform(-0.004, 0.004)), float((0.5 - r) * py + rng.uniform(-0.004, 0.004))]
    return dict(pitch=[px, py])


def layout_free(rng, objs, g, wmax):
    rad = [float(np.linalg.norm(footprint(dict(o, pos=[0, 0])), axis=1).max()) for o in objs]
    area = sum((2.3 * r) ** 2 for r in rad) * float(rng.uniform(1.3, 2.2))
    aspect = float(rng.uniform(1.3, 2.1))
    Rx, Ry = math.sqrt(area * aspect), math.sqrt(area / aspect)
    for _ in range(300):
        pos = []
        for i in range(len(objs)):
            for _ in range(300):
                p = [float(rng.uniform(-Rx / 2, Rx / 2)), float(rng.uniform(-Ry / 2, Ry / 2))]
                if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= rad[i] + rad[j] + 0.006 for j, q in enumerate(pos)):
                    pos.append(p)
                    break
            else:
                break
        if len(pos) == len(objs):
            break
    else:
        raise Reject("free placement")
    xs = [p[0] for p in pos]
    ys = [p[1] for p in pos]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    for o, p in zip(objs, pos):
        o["pos"] = [p[0] - cx, p[1] - cy]
    return dict(region=[Rx, Ry])


def ground_frame(o, az):
    """(u, v): u = image-right on the ground, v = away from the camera."""
    a = math.radians(az)
    x, y = o["pos"]
    return x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a)


def extremal(objs, az):
    """Object index -> list of unique extremal position words (with a clear margin)."""
    uv = [ground_frame(o, az) for o in objs]
    out = {i: [] for i in range(len(objs))}
    for i, o in enumerate(objs):
        others = [j for j in range(len(objs)) if j != i]
        m = lambda j: 0.45 * (o["size"] + objs[j]["size"])  # noqa: E731
        if all(uv[j][0] - uv[i][0] >= m(j) for j in others):
            out[i].append("left")
        if all(uv[i][0] - uv[j][0] >= m(j) for j in others):
            out[i].append("right")
        if all(uv[j][1] - uv[i][1] >= m(j) for j in others):
            out[i].append("front")
        if all(uv[i][1] - uv[j][1] >= m(j) for j in others):
            out[i].append("back")
    return out


EXTREMAL_PHRASE = {"left": "the leftmost {n}", "right": "the rightmost {n}",
                   "front": "the {n} closest to the camera", "back": "the {n} farthest from the camera"}


def row_phrase(k, n, noun, rng):
    if n == 2:
        return f"the {noun} on the {'left' if k == 0 else 'right'}"
    if k == 0:
        return f"the leftmost {noun}"
    if k == n - 1:
        return f"the rightmost {noun}"
    if n == 3:
        return f"the {noun} in the middle"
    if rng.random() < 0.5:
        return f"the {ORD[k]} {noun} from the left"
    return f"the {ORD[n - 1 - k]} {noun} from the right"


def position_phrase(layout, objs, i, noun, az, rng):
    """Position-only description of object i (None if there is no clear one)."""
    n = len(objs)
    if layout == "single":
        return f"the {noun}"
    if layout == "row":
        return row_phrase(i, n, noun, rng)
    if layout == "grid":
        r, c = divmod(i, 2)
        return f"the {'back' if r == 0 else 'front'}-{'left' if c == 0 else 'right'} {noun}"
    ex = extremal(objs, az)[i]
    if ex:
        return EXTREMAL_PHRASE[ex[0] if len(ex) == 1 else str(rng.choice(ex))].format(n=noun)
    us = [ground_frame(o, az)[0] for o in objs]
    order = list(np.argsort(us))
    k = order.index(i)
    gaps = [us[order[j + 1]] - us[order[j]] for j in range(n - 1)]
    if min(gaps[max(k - 1, 0):k + 1]) >= 0.45 * 2 * objs[i]["size"]:
        return f"the {ORD[k]} {noun} from the left"
    return None


def twin_phrase(objs, a, b, az, noun):
    """'on the left' / 'on the right' / 'in front' / 'at the back' for twin a relative to twin b."""
    ua, va = ground_frame(objs[a], az)
    ub, vb = ground_frame(objs[b], az)
    m = 0.9 * objs[a]["size"]
    if abs(ua - ub) >= m:
        return f"the {noun} on the {'left' if ua < ub else 'right'}"
    if abs(va - vb) >= m:
        return f"the {noun} {'in front' if va < vb else 'at the back'}"
    return None


def describe(o):
    return f"{o['color']} {SHAPE_WORD[o['shape']]}"


def scene_sentence(layout, cat, sub, objs):
    n = len(objs)
    arr = {"row": "are placed in a row on a table", "grid": "are arranged in a 2x2 grid on a table",
           "free": "are scattered on a table"}.get(layout)
    o = objs[0]
    if cat == "single":
        return f"A {o['color']} {o['material']} {SHAPE_WORD[o['shape']]} is placed on a table."
    N = NUMW[n]
    if cat == "same":
        return f"{N} identical {o['color']} {o['material']} {SHAPE_PL[o['shape']]} {arr}."
    if cat == "twin":
        tw = next(p for i, p in enumerate(objs) if any(same_type(p, q) for j, q in enumerate(objs) if j != i))
        return f"{N} objects {arr}, including two identical {tw['color']} {SHAPE_PL[tw['shape']]}."
    if cat == "share":
        if sub == "color":
            return f"{N} {SHAPE_PL[o['shape']]} of different colors {arr}."
        if sub == "shape":
            return f"{N} {o['color']} objects of different shapes {arr}."
        return f"{N} {o['color']} {SHAPE_PL[o['shape']]} of different sizes {arr}."
    return f"{N} different objects {arr}."


def main_phrases(layout, cat, sub, objs, az, rng):
    """Per object: main description (category rule), position-only, attribute-only (+ uniqueness flags)."""
    n = len(objs)
    all_same_shape = len({o["shape"] for o in objs}) == 1
    noun_pos = SHAPE_WORD[objs[0]["shape"]] if all_same_shape else "object"
    out = []
    for i, o in enumerate(objs):
        pos = position_phrase(layout, objs, i, noun_pos, az, rng)
        attr = f"the {describe(o)}"
        if cat == "share" and sub == "size":
            rank = sorted(range(n), key=lambda j: objs[j]["size"]).index(i)
            word = (["small", "large"] if n == 2 else ["smallest", "medium-sized", "largest"])[rank]
            attr = f"the {word} {describe(o)}"
        if cat == "diff" and rng.random() < 0.35:
            word = {"small": "small", "medium": "medium-sized", "large": "large"}[o["size_class"]]
            attr = f"the {word} {describe(o)}"
        attr_unique = sum(describe(p) == describe(o) for p in objs) == 1 or (cat == "share" and sub == "size")
        out.append(dict(pos=pos, attr=attr, attr_unique=bool(attr_unique)))
    return out


def sample_background(rng):
    kind = str(rng.choice(["wood", "wood", "solid", "speckle", "marble", "felt"]))
    hsv = lambda h, s, v: [float(x) for x in colorsys.hsv_to_rgb(h, s, v)]  # noqa: E731
    if kind == "wood":
        base = hsv(rng.uniform(0.05, 0.11), rng.uniform(0.35, 0.7), rng.uniform(0.25, 0.75))
        dark = [c * rng.uniform(0.6, 0.8) for c in base]
        table = dict(kind=kind, c1=dark, c2=base, scale=float(rng.uniform(1.0, 3.0)),
                     distortion=float(rng.uniform(4.0, 12.0)), stretch=float(rng.uniform(2.0, 4.0)),
                     rot=float(rng.uniform(0, math.pi)), rough=float(rng.uniform(0.35, 0.6)))
    elif kind == "solid":
        table = dict(kind=kind, c1=hsv(rng.uniform(0, 1), rng.uniform(0.0, 0.35), rng.uniform(0.2, 0.85)),
                     rough=float(rng.uniform(0.45, 0.9)))
    elif kind == "speckle":
        c1 = hsv(rng.uniform(0, 1), rng.uniform(0.0, 0.25), rng.uniform(0.3, 0.8))
        c2 = [min(1.0, c * rng.uniform(0.6, 1.4)) for c in c1]
        table = dict(kind=kind, c1=c1, c2=c2, scale=float(rng.uniform(150, 450)), rough=float(rng.uniform(0.4, 0.8)))
    elif kind == "marble":
        c1 = hsv(rng.uniform(0, 1), rng.uniform(0.0, 0.08), rng.uniform(0.75, 0.95))
        c2 = hsv(rng.uniform(0, 1), rng.uniform(0.0, 0.10), rng.uniform(0.55, 0.72))
        table = dict(kind=kind, c1=c1, c2=c2, scale=float(rng.uniform(2.0, 5.0)), rough=float(rng.uniform(0.15, 0.35)))
    else:
        table = dict(kind=kind, c1=hsv(rng.uniform(0, 1), rng.uniform(0.2, 0.6), rng.uniform(0.15, 0.6)),
                     scale=float(rng.uniform(300, 800)), rough=0.95)
    wall = dict(color=hsv(rng.uniform(0, 1), rng.uniform(0.0, 0.3), rng.uniform(0.35, 0.9)),
                rough=float(rng.uniform(0.6, 0.95)))
    floor = dict(color=hsv(rng.uniform(0, 1), rng.uniform(0.0, 0.2), rng.uniform(0.08, 0.35)), rough=0.8)
    tint = [[1.0, 1.0, 1.0], [1.0, 0.93, 0.82], [0.88, 0.94, 1.0]][rng.integers(3)]
    light = dict(sun_elev=float(rng.uniform(35, 70)), sun_az=float(rng.uniform(0, 360)),
                 sun_strength=float(rng.uniform(2.0, 4.0)), sun_angle=float(rng.uniform(1.0, 8.0)),
                 sun_color=tint, fill_strength=float(rng.uniform(30, 120)),
                 world_color=hsv(rng.uniform(0.5, 0.7), rng.uniform(0.0, 0.25), rng.uniform(0.6, 1.0)),
                 world_strength=float(rng.uniform(0.15, 0.5)))
    return table, wall, floor, light, float(rng.uniform(-0.3, 0.3))


def table_contrast_ok(table, objs):
    tc = [np.array(table["c1"]) * 255] + ([np.array(table["c2"]) * 255] if "c2" in table else [])
    return all(min(np.linalg.norm(np.array(COLORS[o["color"]]) - c) for c in tc) >= 75 for o in objs)


CONTRAST_MIN = 40.0  # CIE76 delta E between every object colour and the dominant table colour(s)


def srgb_to_lab(rgb01):
    c = np.asarray(rgb01, float)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = M @ c / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def min_contrast(table, objs):
    """Smallest Lab distance object <-> table. Marble veins and felt bumps are thin, so only c1 counts there."""
    tcs = [table["c1"]] + ([table["c2"]] if table["kind"] in ("wood", "speckle") else [])
    return min(float(np.linalg.norm(srgb_to_lab(np.array(COLORS[o["color"]]) / 255) - srgb_to_lab(c)))
               for o in objs for c in tcs)


def fix_contrast(sc, seed):
    """Re-sample only the table of a low-contrast scene (e.g. gray objects on a gray table). Uses its own RNG, so
    the main sampling stream, and with it every other scene, stays exactly the same."""
    if min_contrast(sc["table"], sc["objects"]) >= CONTRAST_MIN:
        return False
    rng = np.random.default_rng(seed)
    geo = {k: sc["table"][k] for k in ("x0", "x1", "y0", "y1", "thickness")}
    for _ in range(2000):
        table = sample_background(rng)[0]
        if min_contrast(table, sc["objects"]) >= CONTRAST_MIN:
            table.update(geo)
            sc["table"] = table
            return True
    raise RuntimeError(f"no contrasting table for {sc['scene']}")


def make_scene(rng, layout, n, cat, sub, sid):
    for attempt in range(3000):
        try:
            return _make_scene(rng, layout, n, cat, sub, sid)
        except Reject:
            continue
    raise RuntimeError(f"could not sample {sid}")


def _make_scene(rng, layout, n, cat, sub, sid):
    types, ia, ib = sample_types(rng, n, cat, sub, layout)
    objs = [dict(t) for t in types]
    elev, az = float(rng.uniform(40, 64)), float(rng.uniform(-8, 8))
    vfov = float(rng.uniform(*VFOV_RANGE))
    # gripper scale from the widest possible target (free 'same': all identical, so any object)
    cand = [ia, ib] if ia is not None else list(range(n))
    cand = [c for c in cand if c is not None]
    wmax = max(grasp_geom(dict(objs[c], pos=[0, 0]), gripper_dims(1.0))[0] if objs[c]["shape"] != "cone"
               else objs[c]["size"] for c in cand)
    gs = float(np.clip(OPEN_REL * wmax / (G1["max_open"] - OPEN_ABS) * 1.02, *GS_RANGE))
    g = gripper_dims(gs)
    # arm tilted back from vertical by more than the camera elevation -> it recedes from the camera
    g["arm_tilt"] = float(min(elev + rng.uniform(6, 14), 82.0))
    g["arm_yaw"] = float(rng.uniform(-15, 15))
    lay = {"single": lambda *a: (objs[0].__setitem__("pos", [0.0, 0.0]) or {}), "row": layout_row,
           "grid": layout_grid, "free": layout_free}[layout](rng, objs, g, wmax)

    # free + identical: choose A, B among objects with a clear extremal position
    if cat == "same" and layout == "free":
        ex = extremal(objs, az)
        ok = [i for i in range(n) if ex[i]]
        if len(ok) < 2:
            raise Reject("extremal")
        pairs = [(a, b) for a in ok for b in ok if a != b]
        good = [(a, b) for a, b in pairs if set(ex[a]).isdisjoint(ex[b])]
        ia, ib = (good or pairs)[rng.integers(len(good or pairs))]
    if cat == "twin" and twin_phrase(objs, ia, ib, az, "x") is None:
        raise Reject("twin position")

    # pass_index order: row left->right, grid slot order, free by x
    order = list(range(n)) if layout in ("row", "grid", "single") else list(np.argsort([o["pos"][0] for o in objs]))
    objs = [objs[i] for i in order]
    ia = order.index(ia)
    ib = order.index(ib) if ib is not None else None
    for k, o in enumerate(objs):
        o["pass_index"] = k + 1
        o["color_srgb"] = list(COLORS[o["color"]])
        o["grasp_width"], o["grasp_z"] = grasp_geom(o, g)
    for t in [ia, ib]:
        if t is not None:
            if open_gap(objs[t], g) < 1.15 * objs[t]["grasp_width"] or not grasp_clear(objs, objs[t], g):
                raise Reject("grasp clearance")
    A, B = objs[ia], (objs[ib] if ib is not None else None)
    targets = [A] + ([B] if B is not None else [])

    hmax = max(o["height"] for o in objs)
    hover = hmax + 0.010 * gs + g["finger_tip"]
    lift = 0.045 * gs
    gap_home = 0.8 * g["max_open"]

    # gripper home: several candidates around the objects, keep the one whose tight framing makes objects largest
    x0 = min(o["pos"][0] - half_xy(o)[0] for o in objs)
    x1 = max(o["pos"][0] + half_xy(o)[0] for o in objs)
    y0 = min(o["pos"][1] - half_xy(o)[1] for o in objs)
    y1 = max(o["pos"][1] + half_xy(o)[1] for o in objs)
    pw, pd = g["palm_w"] / 2, g["palm_d"] / 2
    margin = float(rng.uniform(0.012, 0.03))
    obj_pts = [obj_surface(o) for o in objs]
    best = None
    for _ in range(18):
        fam = str(rng.choice(["back", "back", "back", "left", "right", "backleft", "backright"]))
        if fam == "back":
            hxy = [rng.uniform(x0, x1), y1 + pd + rng.uniform(0.0, 0.03)]
        elif fam == "left":
            hxy = [x0 - pw - rng.uniform(0.0, 0.03), rng.uniform(y0, y1)]
        elif fam == "right":
            hxy = [x1 + pw + rng.uniform(0.0, 0.03), rng.uniform(y0, y1)]
        elif fam == "backleft":
            hxy = [x0 - pw * rng.uniform(0.2, 1.0), y1 + pd * rng.uniform(0.3, 1.0)]
        else:
            hxy = [x1 + pw * rng.uniform(0.2, 1.0), y1 + pd * rng.uniform(0.3, 1.0)]
        home = [float(hxy[0]), float(hxy[1]), float(hover)]
        if any(math.hypot(home[0] - t["pos"][0], home[1] - t["pos"][1]) < 0.05 * gs for t in targets):
            continue
        pts = [p for P in obj_pts for p in P]
        pts += gripper_pts(home[0], home[1], hover, g, gap_home, palm=False)
        for t in targets:
            x, y = t["pos"]
            gt = open_gap(t, g)
            for u in np.linspace(0, 1, 7):
                pts += gripper_pts(home[0] + (x - home[0]) * u, home[1] + (y - home[1]) * u, hover, g,
                                   gap_home + (gt - gap_home) * u, palm=False)
            pts += gripper_pts(x, y, t["grasp_z"], g, gt, palm=False)
            pts += gripper_pts(x, y, t["grasp_z"] + lift, g, t["grasp_width"], palm=False)
            pts += obj_surface(t, dz=lift).tolist()
        cam = fit_camera(pts, elev, az, margin, [0.0, 0.0, 0.03], vfov)
        areas = [hull_area_px(cam_project(cam, P)[0]) for P in obj_pts]
        # gripper (and the rod above it) at home must not hide any object; it may only be hidden by objects
        guv, gz = cam_project(cam, gripper_pts(home[0], home[1], hover, g, gap_home))
        ruv, _ = cam_project(cam, arm_pts(home[0], home[1], hover, g), near=0.03)
        ghull = MultiPoint([tuple(p) for p in guv]).convex_hull.union(MultiPoint([tuple(p) for p in ruv]).convex_hull)
        bad = False
        for P, ar in zip(obj_pts, areas):
            ouv, oz = cam_project(cam, P)
            if gz.mean() < oz.mean() and ghull.intersection(MultiPoint([tuple(p) for p in ouv]).convex_hull).area > 0.05 * ar:
                bad = True
        if bad:
            continue
        score = float(np.sum(areas))
        if best is None or score > best[0]:
            best = (score, fam, home, cam, areas)
    if best is None:
        raise Reject("home")
    _, fam, home, cam, areas = best

    # object-object occlusion at frame 0 (hull overlap with nearer objects)
    hulls, depth = [], []
    for P in obj_pts:
        uv, z = cam_project(cam, P)
        hulls.append(MultiPoint([tuple(p) for p in uv]).convex_hull)
        depth.append(float(z.mean()))
    for i in range(n):
        for j in range(n):
            if i != j and depth[j] < depth[i]:
                ov = hulls[i].intersection(hulls[j]).area / max(hulls[i].area, 1.0)
                if ov > (0.08 if objs[i] in targets else 0.2):
                    raise Reject("occlusion")
    # image-space check of the left/right order the descriptions rely on
    us = [cam_project(cam, [[o["pos"][0], o["pos"][1], o["height"] / 2]])[0][0, 0] for o in objs]
    ug = [ground_frame(o, az)[0] for o in objs]
    for i in range(n):
        for j in range(n):
            if ug[i] + 0.45 * (objs[i]["size"] + objs[j]["size"]) <= ug[j] and not us[i] < us[j]:
                raise Reject("image order")

    # descriptions
    ph = main_phrases(layout, cat, sub, objs, az, rng)
    for k, o in enumerate(objs):
        o["desc_pos"], o["desc_attr"], o["attr_unique"] = ph[k]["pos"], ph[k]["attr"], ph[k]["attr_unique"]
    for t, other in [(ia, ib), (ib, ia)]:
        if t is None:
            continue
        o = objs[t]
        if cat in ("same", "single"):
            o["desc_main"] = o["desc_pos"]
        elif cat == "twin":
            o["desc_main"] = twin_phrase(objs, t, other, az, describe(o))
        else:
            o["desc_main"] = o["desc_attr"]
        if o["desc_main"] is None:
            raise Reject("description")

    # background with enough colour contrast to every object
    for _ in range(100):
        table, wall, floor, light, exposure = sample_background(rng)
        if table_contrast_ok(table, objs):
            break
    else:
        raise Reject("contrast")
    back = max(y1, home[1] + pd) + float(rng.uniform(0.15, 0.6))
    table.update(x0=-1.5, x1=1.5, y0=y0 - 0.9, y1=back, thickness=0.04)
    wall.update(y=back + float(rng.uniform(0.05, 0.6)))
    floor.update(z=-0.75)

    for o, P, ar in zip(objs, obj_pts, areas):
        uv, _ = cam_project(cam, P)
        o["px_bbox_f0"] = [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]
        o["tokens_wh_f0"] = [float(np.ptp(uv[:, 0]) / TOK), float(np.ptp(uv[:, 1]) / TOK)]
        o["tokens_area_f0"] = float(ar / TOK ** 2)
    return dict(scene=sid, layout=layout, n_objects=n, category=cat, share=sub, group=GROUP[cat], objects=objs,
                A=A["pass_index"], B=B["pass_index"] if B is not None else None, home=home, home_family=fam,
                gripper=g, hover=float(hover), lift=float(lift), gap_home=float(gap_home), layout_params=lay,
                camera=cam, table=table, wall=wall, floor=floor, light=light, exposure=exposure)


def relation(a, b):
    if same_type(a, b):
        return "identical"
    diff = [k for k in ("shape", "color", "size") if a[k] != b[k]]
    return "differ_" + "+".join(diff)


def prompts_for(sc, t, other):
    objs = sc["objects"]
    o = objs[t - 1]
    scene = scene_sentence(sc["layout"], sc["category"], sc["share"], objs)
    act = lambda d: f"{scene} A robotic gripper moves to {d}, grasps it, and lifts it up."  # noqa: E731
    out = dict(main=act(o["desc_main"]), desc_main=o["desc_main"], scene=scene,
               pos=act(o["desc_pos"]) if o["desc_pos"] else None, desc_pos=o["desc_pos"],
               attr=act(o["desc_attr"]), desc_attr=o["desc_attr"], attr_unique=o["attr_unique"],
               generic=f"{scene} A robotic gripper picks up one of the objects.", empty="")
    if other is not None:
        out["pair"] = act(objs[other - 1]["desc_main"])
        out["desc_pair"] = objs[other - 1]["desc_main"]
    return out


# ---------------------------------------------------------------------------------------------------- sketch
def sketch(spec, path):
    import cv2
    cam = spec["camera"]
    tid = spec["target"]["pass_index"]
    pid = spec["pair_target"]["pass_index"] if spec["pair_target"] else None
    g = spec["gripper"]
    panels = []
    for f in (0, T["contact"]):
        im = np.full((H, W, 3), 200, np.uint8)
        for k in range(0, W, TOK):
            im[:, k] = 185
        for k in range(0, H, TOK):
            im[k, :] = 185
        items = []
        for o in spec["objects"]:
            dz = spec["traj"]["target_dz"][f] if o["pass_index"] == tid else 0.0
            uv, z = cam_project(cam, obj_surface(o, dz))
            items.append((float(z.mean()), uv, tuple(int(c) for c in o["color_srgb"]), o))
        x, y, zt = spec["traj"]["tcp"][f]
        gp = spec["traj"]["gap"][f]
        parts = [(arm_pts(x, y, zt, g), (150, 150, 155)),
                 ([[x + a * g["palm_w"] / 2, y + b * g["palm_d"] / 2, zt + c] for a in (-1, 1) for b in (-1, 1)
                   for c in (g["finger_top"], g["finger_top"] + g["palm_h"])], (120, 120, 125))]
        for sg in (-1, 1):
            xa = x + sg * (gp / 2 + g["finger_t"] / 2)
            parts.append(([[xa + a * g["finger_t"] / 2, y + b * g["finger_d"] / 2, zt + c] for a in (-1, 1)
                           for b in (-1, 1) for c in (-g["finger_tip"], g["finger_top"])], (30, 30, 30)))
        for P, col in parts:
            uv, z = cam_project(cam, P, near=0.03)
            if len(uv) >= 3:
                items.append((float(z.mean()) - 1e-3, uv, col, None))
        for _, uv, col, o in sorted(items, key=lambda it: -it[0]):
            hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(im, hull, col[::-1], cv2.LINE_AA)
            if o is not None:
                c = (40, 40, 255) if o["pass_index"] == tid else (255, 230, 40) if o["pass_index"] == pid else (0, 0, 0)
                cv2.polylines(im, [hull], True, c, 3 if c != (0, 0, 0) else 1, cv2.LINE_AA)
                if f == 0:
                    m = uv.mean(0).astype(int)
                    cv2.putText(im, str(o["pass_index"]), (m[0] - 8, m[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
    bar = np.zeros((40, W, 3), np.uint8)
    cv2.putText(bar, f"{spec['vid']}: {spec['prompts']['desc_main']}  | pair: {spec['prompts'].get('desc_pair', '-')}",
                (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, np.concatenate([bar, np.concatenate(panels, 1)], 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/sfs/gpfs/tardis/project/sds-rise/ethan/interaction_aware/data/gridgrasp_v2_test50")
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--no-sketch", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(f"{args.out}/specs", exist_ok=True)
    os.makedirs(f"{args.out}/sketch", exist_ok=True)
    index, counters = [], {}
    for layout, n, cat, sub in PLAN:
        code = sub if cat == "share" else cat
        key = f"{layout}{n}_{code}" if layout != "single" else "single"
        counters[key] = counters.get(key, 0) + 1
        sid = f"{key}_{counters[key]:02d}"
        sc = make_scene(rng, layout, n, cat, sub, sid)
        sc["table_resampled_for_contrast"] = fix_contrast(sc, args.seed + zlib.crc32(sid.encode()))
        sc["table_contrast_dE"] = round(min_contrast(sc["table"], sc["objects"]), 1)
        members = [("a", sc["A"], sc["B"])] + ([("b", sc["B"], sc["A"])] if sc["B"] is not None else [])
        for tag, t, other in members:
            vid = f"{sid}_{tag}" if sc["B"] is not None else sid
            o = sc["objects"][t - 1]
            twins = [p["pass_index"] for p in sc["objects"] if p["pass_index"] != t and same_type(p, o)]
            spec = dict(vid=vid, **sc, width=W, height=H, fps=FPS, num_frames=NF, timeline=T,
                        target=dict(pass_index=t, desc=o["desc_main"]),
                        pair_vid=(f"{sid}_{'b' if tag == 'a' else 'a'}" if sc["B"] is not None else None),
                        pair_target=(dict(pass_index=other, desc=sc["objects"][other - 1]["desc_main"])
                                     if other is not None else None),
                        relation_to_pair=relation(o, sc["objects"][other - 1]) if other is not None else None,
                        identical_to_target=twins,
                        traj=trajectory(sc["home"], o, sc["gripper"], sc["hover"], sc["lift"], sc["gap_home"]),
                        prompts=prompts_for(sc, t, other),
                        pass_index_other=dict(table=240, wall=241, floor=242, gripper=250, fingers=251, rod=252))
            with open(f"{args.out}/specs/{vid}.json", "w") as fh:
                json.dump(spec, fh, indent=1)
            if not args.no_sketch:
                sketch(spec, f"{args.out}/sketch/{vid}.png")
            tw = [min(p["tokens_wh_f0"]) for p in sc["objects"]]
            index.append(dict(vid=vid, scene=sid, layout=layout, n_objects=n, category=cat, share=sub,
                              group=GROUP[cat], target=t, pair_target=other, relation_to_pair=spec["relation_to_pair"],
                              n_identical_to_target=len(twins), gripper_scale=round(sc["gripper"]["scale"], 2),
                              tok_min=round(min(tw), 1), tok_max=round(max(tw), 1),
                              tok_area_target=round(o["tokens_area_f0"], 1),
                              cam_elev=round(sc["camera"]["elev_deg"], 1), home=sc["home_family"],
                              table=sc["table"]["kind"], prompt=spec["prompts"]["main"]))
    with open(f"{args.out}/index.json", "w") as fh:
        json.dump(index, fh, indent=1)
    for e in index:
        print(f"{e['vid']:18s} g{e['group']} tgt={e['target']} pair={e['pair_target']} gs={e['gripper_scale']:.2f} "
              f"tok(min side) {e['tok_min']:4.1f}-{e['tok_max']:4.1f} tgtArea={e['tok_area_target']:5.1f} "
              f"elev={e['cam_elev']} home={e['home']:9s} | {e['prompt'][-90:]}")
    print(len(index), "videos")


if __name__ == "__main__":
    main()
