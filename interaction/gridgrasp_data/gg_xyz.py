"""Per-token 3D positions for GridGrasp30K (B/T + CKA experiment): render the STATIC scene (table, wall, floor,
objects; no gripper) with Cycles on the CPU (1 sample, Position pass), move it into the camera frame and pool it to the
DiT token grid (16 px tokens -> 12 x 20).

Before contact (frames <= 44 = latent frames 0-11) only the gripper moves, so one render per scene serves every
pre-contact frame of both videos (_a, _b). Per video and latent frame, a token is invalid if the gripper (mask
pass_index >= 250) covers > 10% of its pixels in any frame of the latent group, or if < 90% of its pixels hit a
surface. Latent frames >= 12 (contact, lift) are all invalid.

Scenes: every val scene + every 5th train scene (scene id % 5 == 0).
Runs in Blender 4.5:
  blender -b --factory-startup -P gg_xyz.py -- --worker i --nworkers n
Writes Dataset/GridGrasp30K/xyz16/<shard>/<vid>.npz: xyz (12,20,3) float32 in the camera frame (x right, y up,
z forward, metres; patch-median depth at the patch centre), valid (16,12,20) bool.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

import bpy
import numpy as np
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_blender as RB  # noqa: E402

DATA = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/GridGrasp30K"
TP = 16


def render_static(spec, tmp):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    RB._obj_mats.clear()  # render_blender caches materials per (colour, material); the reset removed them
    RB.build_scene(spec)
    RB.bake_modifiers()
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 1
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 0
    sc.render.threads_mode, sc.render.threads = "FIXED", 1
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = spec["width"], spec["height"], 100
    sc.frame_start = sc.frame_end = 0
    vl = sc.view_layers[0]
    vl.use_pass_position = True
    sc.use_nodes = True
    nt = sc.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
    fo = nt.nodes.new("CompositorNodeOutputFile")
    fo.base_path = tmp
    fo.format.file_format, fo.format.color_depth, fo.format.color_mode, fo.format.exr_codec = "OPEN_EXR", "32", "RGB", "ZIP"
    fo.file_slots[0].path = "pos_"
    nt.links.new(rl.outputs["Position"], fo.inputs[0])
    sc.render.filepath = os.path.join(tmp, "rgb_")
    sc.frame_set(0)
    bpy.ops.render.render(write_still=True)
    p = os.path.join(tmp, "pos_0000.exr")
    im = bpy.data.images.load(p)
    w, h = im.size
    a = np.empty(w * h * im.channels, np.float32)
    im.pixels.foreach_get(a)
    P = a.reshape(h, w, im.channels)[::-1, :, :3].copy()
    bpy.data.images.remove(im)
    os.remove(p)
    for f in os.listdir(tmp):
        if f.startswith("rgb_"):
            os.remove(os.path.join(tmp, f))
    return P


def token_xyz(P, spec):
    H, W = P.shape[:2]
    c2w = np.array(spec["camera"]["blender_matrix_world"], np.float64)  # OpenGL camera, looks -z
    w2c = np.linalg.inv(c2w)
    Pc = P.reshape(-1, 3) @ w2c[:3, :3].T + w2c[:3, 3]
    d = -Pc[:, 2].reshape(H, W)
    d[(np.abs(P).sum(-1) == 0) | (d <= 0)] = 0
    K = np.array(spec["camera"]["K"], np.float64)
    h, w = H // TP, W // TP
    dp = d.reshape(h, TP, w, TP).transpose(0, 2, 1, 3).reshape(h, w, -1)
    ok = (dp > 0).mean(-1) >= 0.9
    med = np.nan_to_num(np.nanmedian(np.where(dp > 0, dp, np.nan), -1), nan=0.0)
    rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    u, v = (cc + 0.5) * TP, (rr + 0.5) * TP
    xyz = np.stack([(u - K[0, 2]) / K[0, 0] * med, -(v - K[1, 2]) / K[1, 1] * med, med], -1).astype(np.float32)
    return xyz, ok & (med > 0)


def gripper_free(mask_path, T_lat=16, pre=12):
    idx = np.load(mask_path)["idx"]  # (61, H, W)
    F, H, W = idx.shape
    h, w = H // TP, W // TP
    grip = (idx >= 250).reshape(F, h, TP, w, TP).mean((2, 4))  # (F, h, w) fraction
    out = np.zeros((T_lat, h, w), bool)
    for k in range(min(pre, T_lat)):
        g = [0] if k == 0 else list(range(4 * k - 3, 4 * k + 1))
        out[k] = (grip[g] <= 0.1).all(0)
    return out


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="quick test: only this many scenes")
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in open(os.path.join(DATA, "index.jsonl"))]
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[int(r["scene"])].append(r)
    scenes = sorted(s for s, rs in by_scene.items() if rs[0]["split"] == "val" or s % 5 == 0)
    mine = scenes[a.worker :: a.nworkers]
    if a.limit:
        mine = mine[: a.limit]
    tmp = os.path.join("/tmp", f"gg_xyz_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    t0, done = time.time(), 0
    for s in mine:
        rs = by_scene[s]
        outs = [os.path.join(DATA, "xyz16", r["video"].split("/")[1], f"{r['vid']}.npz") for r in rs]
        if all(os.path.exists(o) for o in outs):
            continue
        spec = json.load(open(os.path.join(DATA, rs[0]["meta"])))
        P = render_static(spec, tmp)
        xyz, ok = token_xyz(P, spec)
        for r, o in zip(rs, outs):
            valid = gripper_free(os.path.join(DATA, r["masks"])) & ok[None]
            os.makedirs(os.path.dirname(o), exist_ok=True)
            np.savez_compressed(o + ".tmp.npz", xyz=xyz, valid=valid)
            os.replace(o + ".tmp.npz", o)
        done += 1
        if done % 25 == 0 or a.limit:
            print(f"[w{a.worker}] {done}/{len(mine)} scenes, {(time.time() - t0) / done:.2f} s/scene; scene {s} depth "
                  f"{xyz[..., 2][ok].min():.2f}-{xyz[..., 2][ok].max():.2f} m, valid f0 {valid[0].mean():.2f}", flush=True)
    print(f"[w{a.worker}] finished {done} scenes in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
