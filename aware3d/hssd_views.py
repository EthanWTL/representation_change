"""Random static views of one HSSD house with EXACT per-pixel depth (training data for "PCA top-3 = xyz").

Per house, n views:
  - a random standing spot;
  - yaw = the spot's most open direction + U(-45, 45) deg;
  - pitch U(-30, 0) deg; eye height U(1.2, 1.7) m above that floor.
  A view is rejected if the central ray hits something closer than 1.0 m, or if the median of 5 rays (centre and 4
  at +-20 deg) is under 1.5 m.
  Lights / materials / render settings come from render_hssd.py: Cycles 64 spp, 832x480, 72 deg hfov.
  Depth = camera-z from the Position pass.

Runs in Blender 4.5:
  blender -b --factory-startup -P hssd_views.py -- --scene ID --out DIR [--n 24]
Writes:
  - DIR/<scene>/rgb_XX.png;
  - DIR/<scene>/depth.npz, holding depth (n,480,832) float16 in metres (0 = no surface);
  - DIR/<scene>/cams.json, holding c2w per view (OpenGL camera, Blender world z-up) plus fx, cx, cy.
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, "/project/sds-rise/ethan/world_model/dataset/hssd")
import render_hssd as R  # noqa: E402


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    sys.argv = ["x", "--", "--scene", a.scene, "--width", "832", "--height", "480", "--samples", "64", "--device", "gpu"]
    args = R.get_args()
    od = os.path.join(a.out, a.scene)
    if os.path.exists(os.path.join(od, "cams.json")):
        print("[skip] exists", od)
        return
    os.makedirs(od, exist_ok=True)
    try:  # claim the house so concurrent workers (SLURM + local) never render it twice
        os.close(os.open(os.path.join(od, ".lock"), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        print("[skip] locked", od)
        return
    t0 = time.time()
    group_of = R.load_scene(os.path.join(args.data, f"{a.scene}.glb"))
    ray = R.Ray(group_of)
    zf, stand, D, yaws, lamp = R.analyze(ray, args)
    yaw_best, score, _ = R.best_yaw(D, yaws, args.hfov)
    R.add_lights(lamp, args)
    R.thin_glass()
    dev = R.setup_render(args)
    import hashlib
    rng = np.random.default_rng(int(hashlib.md5(a.scene.encode()).hexdigest()[:8], 16) + a.seed)
    mats = []
    tries = 0
    while len(mats) < a.n and tries < a.n * 60:
        tries += 1
        i = rng.integers(len(stand))
        x, y, z0 = stand[i]
        yaw = yaw_best[i] + math.radians(rng.uniform(-45, 45))
        pitch = math.radians(rng.uniform(-30, 0))
        eye = (x, y, z0 + rng.uniform(1.2, 1.7))
        dists = []
        for dy, dp in ((0, 0), (20, 10), (-20, 10), (20, -10), (-20, -10)):
            yy, pp = yaw + math.radians(dy), pitch + math.radians(dp)
            d = (math.cos(yy) * math.cos(pp), math.sin(yy) * math.cos(pp), math.sin(pp))
            dists.append(ray.cast(eye, d, 30.0)[0])
        if dists[0] < 1.0 or np.median(dists) < 1.5:
            continue
        mats.append(R.look(eye, yaw, pitch))
    sc = bpy.context.scene
    cam = bpy.data.cameras.new("cam")
    cam.sensor_fit, cam.sensor_width = "HORIZONTAL", 36.0
    cam.lens = 18.0 / math.tan(math.radians(args.hfov) / 2)
    cam.clip_start, cam.clip_end = 0.05, 100.0
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    sc.cycles.samples = 64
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
    fo.base_path = od
    fo.format.file_format, fo.format.color_depth, fo.format.color_mode, fo.format.exr_codec = "OPEN_EXR", "32", "RGB", "ZIP"
    fo.file_slots[0].path = "pos_"
    nt.links.new(rl.outputs["Position"], fo.inputs[0])
    W, H = args.width, args.height
    deps = np.zeros((len(mats), H, W), np.float16)
    # one animation render with a keyframed camera: the scene BVH is built once (single stills rebuilt it each time)
    for k, M in enumerate(mats):
        co.matrix_world = M
        co.keyframe_insert("location", frame=k)
        co.keyframe_insert("rotation_euler", frame=k)
    sc.frame_start, sc.frame_end = 0, len(mats) - 1
    sc.render.filepath = os.path.join(od, "rgb_")
    bpy.ops.render.render(animation=True)
    for k, M in enumerate(mats):
        f = os.path.join(od, f"pos_{k:04d}.exr")
        im = bpy.data.images.load(f)
        P = np.empty(W * H * im.channels, np.float32)
        im.pixels.foreach_get(P)
        P = P.reshape(H, W, im.channels)[::-1, :, :3]
        bpy.data.images.remove(im)
        os.remove(f)
        w2c = np.linalg.inv(np.array(M))
        Pc = P.reshape(-1, 3) @ w2c[:3, :3].T + w2c[:3, 3]
        d = -Pc[:, 2].reshape(H, W)
        d[(np.abs(P).sum(-1) == 0) | (d <= 0)] = 0
        deps[k] = d
    np.savez_compressed(os.path.join(od, "depth.npz"), depth=deps)
    fx = W / 2 / math.tan(math.radians(args.hfov) / 2)
    json.dump(dict(scene=a.scene, width=W, height=H, fx=fx, fy=fx, cx=W / 2, cy=H / 2, device=dev,
                   c2w=[[list(r) for r in M] for M in mats],
                   convention="c2w 4x4 OpenGL camera (x right, y up, looks -z), Blender world z-up, metres; depth = camera-z"),
              open(os.path.join(od, "cams.json"), "w"))
    print(f"[done] {od} {len(mats)} views ({tries} tries) {time.time() - t0:.0f}s", flush=True)
    os.remove(os.path.join(od, ".lock"))


if __name__ == "__main__":
    main()
