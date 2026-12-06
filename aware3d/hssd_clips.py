"""HSSD clips for phase 2 (video): a moving camera AND moving objects, exact per-pixel depth, object-index masks.

Per house, --n clips of --frames frames (default 3 x 33; 33 frames = 9 Wan latent frames, 2 s at 16 fps).
The clips are rendered one after another in the same Blender session (persistent data keeps the scene BVH).

Per clip:
  camera  a random standing spot; yaw = that spot's most open direction + U(-30, 30) deg; pitch U(-25, -5) deg;
          eye U(1.2, 1.7) m above the floor. One motion, eased with smoothstep s(t) = 3t^2 - 2t^3:
            static
            dolly  forward or back 0.4-1.2 m
            pan    yaw sweep 20-45 deg, centred on the start yaw
            truck  side-step 0.4-1.0 m, eyes fixed on the point 2.5 m ahead of the start
          Every eye position keeps 0.3 m clearance, stays above the start floor, and its central ray hits nothing
          within 0.8 m.
  movers  up to 2 furniture items of the house that stand on the camera's floor (bbox bottom within 6 cm of the
          surface under it; footprint radius 0.15-0.7 m; height 0.2-1.8 m; nothing resting on top; footprint not
          overlapping another floor item). Each must be seen at frame 0 (centre inside the image with a 40 px
          margin, 1-5 m away, not occluded). It slides 0.5-1.5 m along the floor (smoothstep) in a random
          direction. Along the path the footprint rectangle stays on free floor, sweeps no wall or big furniture,
          overlaps no other floor item, stays 0.5 m from the eye and clear of the other mover, and its centre is
          still inside the image at the middle and last frames.
  flyer   with p = 0.6, a primitive (sphere or cube, 0.15-0.35 m, random colour) thrown on a parabola across the
          view: start seen by the first camera, end seen by the last one, 1.5-4.5 m deep, apex 0.3-0.9 m above the
          chord; every point keeps its radius + 5 cm from the geometry, the movers and 0.8 m from the eye.
Passes: Position (world xyz -> camera-z depth) and IndexOB (mover 1 -> 1, mover 2 -> 2, flyer -> 3, rest 0).

Runs in Blender 4.5:
  blender -b --factory-startup -P hssd_clips.py -- --scene ID --out DIR [--n 3] [--frames 33] [--plan_only]
Writes DIR/<scene>/c<k>/:
  rgb_XXXX.png;
  depth.npz, holding depth (F,480,832) float16 in metres (0 = no surface);
  idx.npz, holding idx (F,480,832) uint8;
  cams.json, holding c2w per frame (OpenGL camera, Blender world z-up), fx, cx, cy, the motion, and per mover /
  flyer its name, size and world centre per frame.
DIR/<scene>/done.json marks a finished house.
"""
import argparse
import colorsys
import hashlib
import json
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, "/project/sds-rise/ethan/world_model/dataset/hssd")
import render_hssd as R  # noqa: E402

W, H, HFOV = 832, 480, 72.0
FX = W / 2 / math.tan(math.radians(HFOV) / 2)
DIRS16 = [(math.cos(a), math.sin(a), 0.0) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]


def smooth(t):
    return t * t * (3 - 2 * t)


def world_bbox(objs):
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in objs:
        if o.type != "MESH":
            continue
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        if len(me.vertices):
            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            M = np.array(o.matrix_world)
            pts.append(co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
        ev.to_mesh_clear()
    if not pts:
        return None, None
    P = np.concatenate(pts)
    return P.min(0), P.max(0)


def items_of(group_of):
    """Top-level furniture instances: objects with an fp_name and no ancestor that has one."""
    out = []
    for o in bpy.data.objects:
        if group_of.get(o.name) != "furniture" or o.get("fp_name") is None:
            continue
        a, nested = o.parent, False
        while a is not None:
            if a.get("fp_name") is not None:
                nested = True
                break
            a = a.parent
        if nested:
            continue
        objs = [o] + list(o.children_recursive)
        lo, hi = world_bbox(objs)
        if lo is None:
            continue
        out.append(dict(root=o.name, name=str(o["fp_name"]), members=[x.name for x in objs], lo=lo, hi=hi,
                        radius=float(0.5 * math.hypot(hi[0] - lo[0], hi[1] - lo[1])), height=float(hi[2] - lo[2])))
    return out


def project(M, p):
    c = np.linalg.inv(np.array(M)) @ np.array([p[0], p[1], p[2], 1.0])
    if c[2] > -0.1:
        return None
    return FX * c[0] / -c[2] + W / 2, H / 2 - FX * c[1] / -c[2]


def unproject(M, u, v, d):
    c = np.array([(u - W / 2) / FX * d, -(v - H / 2) / FX * d, -d, 1.0])
    return (np.array(M) @ c)[:3]


def rects_overlap(a_lo, a_hi, b_lo, b_hi, pad=0.0):
    return a_lo[0] - pad < b_hi[0] and b_lo[0] - pad < a_hi[0] and a_lo[1] - pad < b_hi[1] and b_lo[1] - pad < a_hi[1]


# ---------------------------------------------------------------- camera
def plan_camera(ray, stand, yaw_best, rng, F, big=False):
    """big: 2x larger translations (dolly 1.2-2.4 m, truck 1.0-2.0 m) and an orbit (25-45 deg around the point 2.5 m
    ahead, looking at it); no static camera and no pure pan (no parallax) -- the large-parallax test set for camera control"""
    ts = [smooth(t) for t in np.linspace(0, 1, F)]
    for _ in range(400):
        i = rng.integers(len(stand))
        x, y, zf = stand[i]
        yaw0 = yaw_best[i] + math.radians(rng.uniform(-30, 30))
        pitch = math.radians(rng.uniform(-25, -5))
        eye0 = np.array([x, y, zf + rng.uniform(1.2, 1.7)])
        kinds = ["dolly", "truck", "orbit"] if big else ["static", "dolly", "pan", "truck"]  # big: parallax moves only
        motion = kinds[rng.integers(len(kinds))]
        fwd = np.array([math.cos(yaw0), math.sin(yaw0), 0.0])
        right = np.array([math.sin(yaw0), -math.cos(yaw0), 0.0])
        amount = 0.0
        if motion == "static":
            eyes, yaws, pitches = [eye0] * F, [yaw0] * F, [pitch] * F
        elif motion == "dolly":
            amount = (rng.uniform(1.2, 2.4) if big else rng.uniform(0.4, 1.2)) * rng.choice([-1, 1])
            eyes, yaws, pitches = [eye0 + amount * s * fwd for s in ts], [yaw0] * F, [pitch] * F
        elif motion == "pan":
            amount = math.radians(rng.uniform(45, 75) if big else rng.uniform(20, 45)) * rng.choice([-1, 1])
            eyes, yaws, pitches = [eye0] * F, [yaw0 + amount * (s - 0.5) for s in ts], [pitch] * F
        elif motion == "truck":
            amount = (rng.uniform(1.0, 2.0) if big else rng.uniform(0.4, 1.0)) * rng.choice([-1, 1])
            target = eye0 + 2.5 * np.array([math.cos(yaw0) * math.cos(pitch), math.sin(yaw0) * math.cos(pitch), math.sin(pitch)])
            eyes = [eye0 + amount * s * right for s in ts]
            yaws = [math.atan2((target - e)[1], (target - e)[0]) for e in eyes]
            pitches = [math.atan2((target - e)[2], math.hypot((target - e)[0], (target - e)[1])) for e in eyes]
        else:  # orbit: the eye circles (about the vertical axis) the point 2.5 m ahead and keeps looking at it
            amount = math.radians(rng.uniform(25, 45)) * rng.choice([-1, 1])
            target = eye0 + 2.5 * np.array([math.cos(yaw0) * math.cos(pitch), math.sin(yaw0) * math.cos(pitch), math.sin(pitch)])
            rel = eye0 - target
            eyes = []
            for s in ts:
                a_ = amount * s
                eyes.append(target + np.array([math.cos(a_) * rel[0] - math.sin(a_) * rel[1], math.sin(a_) * rel[0] + math.cos(a_) * rel[1], rel[2]]))
            yaws = [math.atan2((target - e)[1], (target - e)[0]) for e in eyes]
            pitches = [math.atan2((target - e)[2], math.hypot((target - e)[0], (target - e)[1])) for e in eyes]
        ok = True
        for f in list(range(0, F, 4)) + [F - 1]:
            e, yw, pt = eyes[f], yaws[f], pitches[f]
            if min(ray.cast(tuple(e), d, 1.0)[0] for d in DIRS16) < 0.3:
                ok = False
                break
            dv = (math.cos(yw) * math.cos(pt), math.sin(yw) * math.cos(pt), math.sin(pt))
            if ray.cast(tuple(e), dv, 30.0)[0] < 0.8:
                ok = False
                break
            dd, g = ray.cast(tuple(e), (0, 0, -1), 3.0)
            if g is None or abs(e[2] - dd - zf) > 0.1:
                ok = False
                break
        if not ok:
            continue
        dists = []
        for dy, dp in ((0, 0), (20, 10), (-20, 10), (20, -10), (-20, -10)):
            yy, pp = yaws[0] + math.radians(dy), pitches[0] + math.radians(dp)
            dists.append(ray.cast(tuple(eye0), (math.cos(yy) * math.cos(pp), math.sin(yy) * math.cos(pp), math.sin(pp)), 30.0)[0])
        if dists[0] < 1.0 or np.median(dists) < 1.5:
            continue
        mats = [R.look(tuple(e), yw, pt) for e, yw, pt in zip(eyes, yaws, pitches)]
        return dict(motion=motion, amount=float(amount), zf=float(zf), eyes=np.array(eyes), mats=mats)
    return None


# ---------------------------------------------------------------- movers
def free_floor(ray_free, x, y, zf):
    d, g = ray_free.cast((x, y, zf + 2.0), (0, 0, -1), 2.5)
    return g is not None and zf - 0.03 <= zf + 2.0 - d <= zf + 0.06


def plan_movers(items, cand_ids, floor_items, ray, ray_free, cam, rng, F, nmax=2):
    eyes, mats, zf = cam["eyes"], cam["mats"], cam["zf"]
    ts = [smooth(t) for t in np.linspace(0, 1, F)]
    vis = []
    for j in cand_ids:
        it = items[j]
        if abs(it["floor"] - zf) > 0.06:
            continue
        c = (it["lo"] + it["hi"]) / 2
        dist = float(np.linalg.norm(c - eyes[0]))
        if not 1.0 <= dist <= 5.0:
            continue
        uv = project(mats[0], c)
        if uv is None or not (40 < uv[0] < W - 40 and 40 < uv[1] < H - 40):
            continue
        hd, _ = ray.cast(tuple(eyes[0]), tuple((c - eyes[0]) / dist), dist)
        if hd < dist - 0.6 * float(np.max(it["hi"] - it["lo"])):
            continue
        vis.append(j)
    movers = []
    for j in [vis[k] for k in rng.permutation(len(vis))]:
        if len(movers) == nmax:
            break
        it = items[j]
        lo, hi = it["lo"], it["hi"]
        c0 = (lo + hi) / 2
        others = [k for k in floor_items if k != j]
        for _ in range(40):
            ang = rng.uniform(0, 2 * math.pi)
            L = rng.uniform(0.5, 1.5)
            u = np.array([math.cos(ang), math.sin(ang)])
            offs = [s * L * u for s in ts]
            ok = True
            # the swept volume ahead: rays along the motion from the leading face, at two heights, three offsets
            perp = np.array([-u[1], u[0]])
            half = 0.5 * (hi[:2] - lo[:2])
            ext = abs(u[0]) * half[0] + abs(u[1]) * half[1]
            wid = abs(perp[0]) * half[0] + abs(perp[1]) * half[1]
            for hz in (zf + 0.1, zf + max(0.15, 0.7 * it["height"])):
                for w in (-0.9 * wid, 0.0, 0.9 * wid):
                    o = c0[:2] + ext * u + w * perp
                    if ray_free.cast((o[0], o[1], hz), (u[0], u[1], 0.0), L + 0.05)[1] is not None:
                        ok = False
            if not ok:
                continue
            for f in range(2, F, 2):
                dlo, dhi = lo[:2] + offs[f], hi[:2] + offs[f]
                pts = [((dlo[0] + dhi[0]) / 2, (dlo[1] + dhi[1]) / 2)]
                for ax in (0.02, 0.5, 0.98):
                    for ay in (0.02, 0.5, 0.98):
                        if (ax, ay) != (0.5, 0.5):
                            pts.append((dlo[0] + ax * (dhi[0] - dlo[0]), dlo[1] + ay * (dhi[1] - dlo[1])))
                if not all(free_floor(ray_free, px, py, zf) for px, py in pts):
                    ok = False
                    break
                for k in others:
                    ot = items[k]
                    if ot["lo"][2] < zf + it["height"] and ot["hi"][2] > zf + 0.03 and \
                            rects_overlap(dlo, dhi, ot["lo"][:2], ot["hi"][:2], 0.03):
                        ok = False
                        break
                if not ok:
                    break
                e = eyes[f][:2]
                if np.linalg.norm(np.clip(e, dlo, dhi) - e) < 0.5:
                    ok = False
                    break
                for m in movers:
                    if rects_overlap(dlo, dhi, m["lo"][:2] + m["offs"][f], m["hi"][:2] + m["offs"][f], 0.05):
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                continue
            for f in (F // 2, F - 1):
                uv = project(mats[f], c0 + np.array([offs[f][0], offs[f][1], 0.0]))
                if uv is None or not (0 < uv[0] < W and 0 < uv[1] < H):
                    ok = False
            if ok:
                movers.append(dict(item=j, lo=lo, hi=hi, offs=offs, angle=float(ang), length=float(L)))
                break
    return movers


# ---------------------------------------------------------------- flyer
def plan_flyer(ray, cam, movers, items, rng, F):
    eyes, mats, zf = cam["eyes"], cam["mats"], cam["zf"]
    size = float(rng.uniform(0.15, 0.35))
    kind = ["sphere", "cube"][rng.integers(2)]
    rad = size / 2 if kind == "sphere" else size * 0.87
    for _ in range(80):
        side = rng.choice([-1, 1])
        uA, vA = W / 2 + side * rng.uniform(0.15, 0.4) * W, rng.uniform(0.3, 0.7) * H
        uB, vB = W / 2 - side * rng.uniform(0.15, 0.4) * W, rng.uniform(0.3, 0.7) * H
        dA, dB = rng.uniform(1.5, 4.5), rng.uniform(1.5, 4.5)
        A, B = unproject(mats[0], uA, vA, dA), unproject(mats[-1], uB, vB, dB)
        ok = True
        for M, P, e in ((mats[0], A, eyes[0]), (mats[-1], B, eyes[-1])):
            v = P - e
            n = float(np.linalg.norm(v))
            if ray.cast(tuple(e), tuple(v / n), n + rad + 0.05)[1] is not None:
                ok = False
        if not ok:
            continue
        apex = rng.uniform(0.3, 0.9)
        pts = [A + (B - A) * t + np.array([0.0, 0.0, apex * 4 * t * (1 - t)]) for t in np.linspace(0, 1, F)]
        for f, p in enumerate(pts):
            if p[2] < zf + rad + 0.05 or np.linalg.norm(p - eyes[f]) < 0.8:
                ok = False
                break
            if any(ray.cast(tuple(p), d, rad + 0.05)[1] is not None
                   for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))):
                ok = False
                break
            if f + 1 < F:
                v = pts[f + 1] - p
                n = float(np.linalg.norm(v))
                if n > 1e-6 and ray.cast(tuple(p), tuple(v / n), n + rad)[1] is not None:
                    ok = False
                    break
            for m in movers:
                mlo = np.array([*(m["lo"][:2] + m["offs"][f]), m["lo"][2]])
                mhi = np.array([*(m["hi"][:2] + m["offs"][f]), m["hi"][2]])
                if np.linalg.norm(np.clip(p, mlo, mhi) - p) < rad + 0.05:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        uv = project(mats[F // 2], pts[F // 2])
        if uv is None or not (0 < uv[0] < W and 0 < uv[1] < H):
            continue
        h = rng.uniform(0, 1)
        col = [float(c) for c in colorsys.hsv_to_rgb(h, rng.uniform(0.6, 1.0), rng.uniform(0.5, 1.0))]
        return dict(kind=kind, size=size, color=col, pts=pts, rot=[float(a) for a in rng.uniform(0, math.pi, 3)])
    return None


def make_flyer(fl):
    bm = bmesh.new()
    if fl["kind"] == "sphere":
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=fl["size"] / 2)
    else:
        bmesh.ops.create_cube(bm, size=fl["size"])
    me = bpy.data.meshes.new("flyer")
    bm.to_mesh(me)
    bm.free()
    if fl["kind"] == "sphere":
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    mat = bpy.data.materials.new("flyer")
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*fl["color"], 1.0)
    bsdf.inputs["Roughness"].default_value = 0.45
    me.materials.append(mat)
    o = bpy.data.objects.new("flyer", me)
    bpy.context.scene.collection.objects.link(o)
    o.rotation_euler = fl["rot"]
    o.pass_index = 3
    return o


# ---------------------------------------------------------------- passes
def setup_passes():
    sc = bpy.context.scene
    vl = sc.view_layers[0]
    vl.use_pass_position = True
    vl.use_pass_object_index = True
    sc.use_nodes = True
    nt = sc.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
    fos = []
    for slot, sock, mode in (("pos_", "Position", "RGB"), ("idx_", "IndexOB", "BW")):
        fo = nt.nodes.new("CompositorNodeOutputFile")
        fo.format.file_format, fo.format.color_depth, fo.format.color_mode, fo.format.exr_codec = "OPEN_EXR", "32", mode, "ZIP"
        fo.file_slots[0].path = slot
        nt.links.new(rl.outputs[sock], fo.inputs[0])
        fos.append(fo)
    return fos


def read_exr(path, nch):
    im = bpy.data.images.load(path)
    w, h = im.size
    a = np.empty(w * h * im.channels, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(h, w, im.channels)[::-1, :, :nch]
    bpy.data.images.remove(im)
    os.remove(path)
    return a


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--frames", type=int, default=33)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--plan_only", action="store_true")
    p.add_argument("--big", action="store_true", help="large camera moves incl. orbits (plan_camera big=True)")
    p.add_argument("--no_movers", action="store_true", help="static scenes: no sliding furniture, no thrown object")
    a = p.parse_args(argv)
    sys.argv = ["x", "--", "--scene", a.scene, "--width", str(W), "--height", str(H), "--samples", "64",
                "--device", "gpu", "--threads", str(a.threads)]
    args = R.get_args()
    od = os.path.join(a.out, a.scene)
    if os.path.exists(os.path.join(od, "done.json")) and not a.plan_only:
        print("[skip] exists", od)
        return
    os.makedirs(od, exist_ok=True)
    if not a.plan_only:
        try:  # claim the house so concurrent workers never render it twice
            os.close(os.open(os.path.join(od, ".lock"), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            print("[skip] locked", od)
            return
    t0 = time.time()
    F = a.frames
    group_of = R.load_scene(os.path.join(args.data, f"{a.scene}.glb"))
    ray = R.Ray(group_of)
    zf_med, stand, D, yaws, lamp = R.analyze(ray, args)
    yaw_best, score, _ = R.best_yaw(D, yaws, args.hfov)
    items = items_of(group_of)
    small = [j for j, it in enumerate(items) if it["radius"] <= 0.7 and it["height"] <= 1.8]
    ray_free = R.Ray(group_of, exclude=[n for j in small for n in items[j]["members"]])
    for it in items:  # the surface right under the item centre, in the BVH without small items
        c = (it["lo"] + it["hi"]) / 2
        d, g = ray_free.cast((c[0], c[1], it["lo"][2] + 0.3), (0, 0, -1), 3.0)
        it["floor"] = float(it["lo"][2] + 0.3 - d) if g is not None else -1e9
    floor_items = [j for j in small if abs(items[j]["lo"][2] - items[j]["floor"]) <= 0.06]
    floor_set = set(floor_items)
    cand = []
    for j in floor_items:
        it = items[j]
        if not (0.15 <= it["radius"] <= 0.7 and 0.2 <= it["height"] <= 1.8):
            continue
        lo, hi = it["lo"], it["hi"]
        bad = False
        for k, ot in enumerate(items):
            if k == j:
                continue
            oc = (ot["lo"] + ot["hi"]) / 2
            if hi[2] - 0.35 <= ot["lo"][2] <= hi[2] + 0.08 and lo[0] <= oc[0] <= hi[0] and lo[1] <= oc[1] <= hi[1]:
                bad = True  # something rests on top
                break
            if k in floor_set and rects_overlap(lo[:2] + 0.02, hi[:2] - 0.02, ot["lo"][:2], ot["hi"][:2]):
                bad = True  # tucked under / touching another floor item
                break
        if not bad:
            cand.append(j)
    print(f"[items] {len(items)} furniture, {len(small)} small, {len(floor_items)} on the floor, {len(cand)} movable "
          f"({time.time() - t0:.0f}s)", flush=True)

    rng = np.random.default_rng(int(hashlib.md5(a.scene.encode()).hexdigest()[:8], 16) + 1000 + a.seed)
    plans = []
    for k in range(a.n):
        best = None
        for _ in range(20):  # prefer a camera that sees a movable item; else a clip with only a flyer
            c = plan_camera(ray, stand, yaw_best, rng, F, big=a.big)
            if c is None:
                break
            if a.no_movers:
                best = (c, [], None, 1)
                break
            mv = plan_movers(items, cand, floor_items, ray, ray_free, c, rng, F)
            fl = plan_flyer(ray, c, mv, items, rng, F) if (not mv or rng.random() < 0.6) else None
            sc_ = 2 * len(mv) + (fl is not None)
            if best is None or sc_ > best[3]:
                best = (c, mv, fl, sc_)
            if mv:
                break
        if best is None or best[3] == 0:
            print(f"[clip {k}] nothing moves in view, skipped")
            continue
        c, mv, fl, _ = best
        plans.append((c, mv, fl))
        print(f"[clip {k}] {c['motion']} {c['amount']:.2f}; movers {[items[m['item']]['name'] for m in mv]} "
              f"{[round(m['length'], 2) for m in mv]}; flyer {None if fl is None else fl['kind']}", flush=True)
    if a.plan_only:
        return

    R.add_lights(lamp, args)
    R.thin_glass()
    dev = R.setup_render(args)
    sc = bpy.context.scene
    camd = bpy.data.cameras.new("cam")
    camd.sensor_fit, camd.sensor_width = "HORIZONTAL", 36.0
    camd.lens = 18.0 / math.tan(math.radians(HFOV) / 2)
    camd.clip_start, camd.clip_end = 0.05, 100.0
    co = bpy.data.objects.new("cam", camd)
    sc.collection.objects.link(co)
    sc.camera = co
    sc.cycles.samples = 64
    fos = setup_passes()
    sc.frame_start, sc.frame_end = 0, F - 1
    for k, (c, mv, fl) in enumerate(plans):
        cd = os.path.join(od, f"c{k}")
        os.makedirs(cd, exist_ok=True)
        co.animation_data_clear()
        for f, M in enumerate(c["mats"]):
            co.matrix_world = M
            co.keyframe_insert("location", frame=f)
            co.keyframe_insert("rotation_euler", frame=f)
        roots = []
        for slot, m in enumerate(mv, 1):
            it = items[m["item"]]
            o = bpy.data.objects[it["root"]]
            M0 = o.matrix_world.copy()
            for f in range(F):
                o.matrix_world = Matrix.Translation(Vector((m["offs"][f][0], m["offs"][f][1], 0.0))) @ M0
                o.keyframe_insert("location", frame=f)
            for n in it["members"]:
                if bpy.data.objects[n].type == "MESH":
                    bpy.data.objects[n].pass_index = slot
            roots.append((o, M0, it))
        fo_obj = None
        if fl is not None:
            fo_obj = make_flyer(fl)
            for f, pnt in enumerate(fl["pts"]):
                fo_obj.location = Vector(tuple(pnt))
                fo_obj.keyframe_insert("location", frame=f)
        for fo in fos:
            fo.base_path = cd
        sc.render.filepath = os.path.join(cd, "rgb_")
        for f in (0, F - 1):  # the keyframes reproduce the plan
            sc.frame_set(f)
            assert np.allclose(np.array(co.matrix_world), np.array(c["mats"][f]), atol=1e-4)
            for (o, M0, it), m in zip(roots, mv):
                assert np.allclose(np.array(o.matrix_world.translation)[:2] - np.array(M0.translation)[:2], m["offs"][f], atol=1e-4)
        t1 = time.time()
        bpy.ops.render.render(animation=True)
        deps = np.zeros((F, H, W), np.float16)
        idx = np.zeros((F, H, W), np.uint8)
        for f, M in enumerate(c["mats"]):
            P = read_exr(os.path.join(cd, f"pos_{f:04d}.exr"), 3)
            w2c = np.linalg.inv(np.array(M))
            Pc = P.reshape(-1, 3) @ w2c[:3, :3].T + w2c[:3, 3]
            d = -Pc[:, 2].reshape(H, W)
            d[(np.abs(P).sum(-1) == 0) | (d <= 0)] = 0
            deps[f] = d
            idx[f] = np.round(read_exr(os.path.join(cd, f"idx_{f:04d}.exr"), 1)[:, :, 0]).astype(np.uint8)
        np.savez_compressed(os.path.join(cd, "depth.npz"), depth=deps)
        np.savez_compressed(os.path.join(cd, "idx.npz"), idx=idx)
        movers_js = []
        for slot, ((o, M0, it), m) in enumerate(zip(roots, mv), 1):
            c0 = (it["lo"] + it["hi"]) / 2
            movers_js.append(dict(slot=slot, name=it["name"], root=it["root"], size=[float(v) for v in it["hi"] - it["lo"]],
                                  angle=m["angle"], length=m["length"],
                                  center=[[float(c0[0] + m["offs"][f][0]), float(c0[1] + m["offs"][f][1]), float(c0[2])] for f in range(F)],
                                  pixel_frac=[float((idx[f] == slot).mean()) for f in range(F)]))
            o.animation_data_clear()
            o.matrix_world = M0
            for n in it["members"]:
                if bpy.data.objects[n].type == "MESH":
                    bpy.data.objects[n].pass_index = 0
        flyer_js = None
        if fo_obj is not None:
            flyer_js = dict(slot=3, kind=fl["kind"], size=fl["size"], color=fl["color"],
                            center=[[float(v) for v in pnt] for pnt in fl["pts"]],
                            pixel_frac=[float((idx[f] == 3).mean()) for f in range(F)])
            me, mat = fo_obj.data, fo_obj.data.materials[0]
            bpy.data.objects.remove(fo_obj, do_unlink=True)
            bpy.data.meshes.remove(me)
            bpy.data.materials.remove(mat)
        json.dump(dict(scene=a.scene, clip=k, width=W, height=H, fx=FX, fy=FX, cx=W / 2, cy=H / 2, fps=16, floor_z=c["zf"],
                       motion=c["motion"], amount=c["amount"], device=dev,
                       c2w=[[list(r) for r in M] for M in c["mats"]], movers=movers_js, flyer=flyer_js,
                       convention="c2w 4x4 OpenGL camera (x right, y up, looks -z), Blender world z-up, metres; "
                                  "depth = camera-z; idx: movers 1,2, flyer 3"),
                  open(os.path.join(cd, "cams.json"), "w"))
        print(f"[clip {k}] rendered {F} frames {time.time() - t1:.0f}s; mover px {[round(100 * np.mean(m['pixel_frac']), 2) for m in movers_js]}%"
              f" flyer px {None if flyer_js is None else round(100 * np.mean(flyer_js['pixel_frac']), 2)}%", flush=True)
    json.dump(dict(clips=len(plans), sec=time.time() - t0), open(os.path.join(od, "done.json"), "w"))
    os.remove(os.path.join(od, ".lock"))
    print(f"[done] {od} {len(plans)} clips {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
