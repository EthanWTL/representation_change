"""GridGrasp v2 training set (default 30K videos, 320x192, 61 frames) in ethan/Dataset, rendered by many short SLURM
tasks. Same generator as data/gridgrasp_v2_test50 / data/gridgrasp_formal_demo (sample_scenes.py, render_blender.py),
sampled directly at the training size.

  python make_dataset.py plan                 # plan.json: one (layout, n, category) per scene until 30000 videos
  sbatch --array=0-199 scripts/gridgrasp_v2/slurm_dataset.sh     # workers (30 min each, claim chunks of 10 scenes)
  python make_dataset.py status               # progress
  python make_dataset.py finalize             # index.jsonl, splits.json, stats.txt, README numbers

Scene i is fully determined by (seed, i): its config comes from plan.json, its geometry from rng([seed, i]).
Every multi-object scene gives two videos (<i>_a grasps A, <i>_b grasps B; frames 0-14 shared); single-object scenes
give one (<i>). Files: videos/<shard>/<vid>.mp4 (H.264 yuv420p crf 12), masks/<shard>/<vid>.npz (idx uint8 (61,H,W)
= pass_index), meta/<shard>/<vid>.json (full spec + mask statistics + checks); shard = i // 1000.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sample_scenes as ss  # noqa: E402

OUT = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/GridGrasp30K"
BLENDER = "/sfs/gpfs/tardis/project/sds-rise/ethan/TrajDataset/blender/blender-4.5.0-linux-x64/blender"
SEED = 20261113
W, H, NF, FPS = 320, 192, 61, 12
T61 = dict(move0=15, move1=36, desc0=37, desc1=44, close0=45, contact=48, lift0=51, lift1=60)
CHUNK = 10
TOK = 32
ss.W, ss.H, ss.NF, ss.T = W, H, NF, dict(T61)  # the sampler's camera fit / trajectory use these module globals

P_SINGLE = 0.04
LAYOUTS = [("row", 2, 0.17), ("row", 3, 0.17), ("row", 4, 0.17), ("grid", 4, 0.17), ("free", 3, 0.11),
           ("free", 4, 0.11), ("free", 5, 0.10)]
CATS = {  # (category, share) -> weight; twin needs >= 3 objects, size-only differences 2-3 objects
    2: [(("same", None), 0.33), (("share", "color"), 0.17), (("share", "shape"), 0.17), (("share", "size"), 0.11),
        (("diff", None), 0.22)],
    3: [(("same", None), 0.26), (("twin", None), 0.08), (("share", "color"), 0.14), (("share", "shape"), 0.14),
        (("share", "size"), 0.10), (("diff", None), 0.28)],
    4: [(("same", None), 0.25), (("twin", None), 0.09), (("share", "color"), 0.17), (("share", "shape"), 0.17),
        (("diff", None), 0.32)],
    5: [(("same", None), 0.25), (("twin", None), 0.09), (("share", "color"), 0.17), (("share", "shape"), 0.17),
        (("diff", None), 0.32)],
}


def shard(i):
    return f"{i // 1000:03d}"


# ---------------------------------------------------------------------------------------------------------- plan
def make_plan(n_videos, seed):
    rng = np.random.default_rng(seed)
    plan, nv = [], 0
    lw = np.array([w for *_, w in LAYOUTS])
    while nv < n_videos:
        if rng.random() < P_SINGLE or n_videos - nv == 1:
            plan.append(("single", 1, "single", None))
            nv += 1
            continue
        layout, n, _ = LAYOUTS[rng.choice(len(LAYOUTS), p=lw / lw.sum())]
        opts = CATS[n]
        w = np.array([x for _, x in opts])
        (cat, sub), _ = opts[rng.choice(len(opts), p=w / w.sum())]
        plan.append((layout, n, cat, sub))
        nv += 2
    return plan


# ---------------------------------------------------------------------------------------------------------- scene
def scene_specs(i, cfg, seed):
    """All video specs of scene i (deterministic)."""
    layout, n, cat, sub = cfg
    base = f"{i:05d}"
    for attempt in range(20):
        rng = np.random.default_rng([seed, i, attempt])
        try:
            sc = ss.make_scene(rng, layout, n, cat, sub, base)
            break
        except RuntimeError:
            continue
    else:
        raise RuntimeError(f"scene {i} {cfg}: could not sample")
    sc["table_resampled_for_contrast"] = ss.fix_contrast(sc, seed * 7919 + i)
    sc["table_contrast_dE"] = round(ss.min_contrast(sc["table"], sc["objects"]), 1)
    sc["sample_attempt"] = attempt
    members = [("a", sc["A"], sc["B"])] + ([("b", sc["B"], sc["A"])] if sc["B"] is not None else [])
    specs = []
    for tag, t, other in members:
        vid = f"{base}_{tag}" if sc["B"] is not None else base
        o = sc["objects"][t - 1]
        twins = [p["pass_index"] for p in sc["objects"] if p["pass_index"] != t and ss.same_type(p, o)]
        specs.append(dict(
            vid=vid, **sc, width=W, height=H, fps=FPS, num_frames=NF, timeline=dict(T61),
            target=dict(pass_index=t, desc=o["desc_main"]),
            pair_vid=(f"{base}_{'b' if tag == 'a' else 'a'}" if sc["B"] is not None else None),
            pair_target=(dict(pass_index=other, desc=sc["objects"][other - 1]["desc_main"]) if other is not None else None),
            relation_to_pair=ss.relation(o, sc["objects"][other - 1]) if other is not None else None,
            identical_to_target=twins,
            traj=ss.trajectory(sc["home"], o, sc["gripper"], sc["hover"], sc["lift"], sc["gap_home"]),
            prompts=ss.prompts_for(sc, t, other),
            pass_index_other=dict(table=240, wall=241, floor=242, gripper=250, fingers=251, rod=252)))
    return specs


def scene_done(out, i, plan):
    base, sh = f"{i:05d}", shard(i)
    vids = [base] if plan[i][2] == "single" else [f"{base}_a", f"{base}_b"]
    return all(os.path.exists(f"{out}/meta/{sh}/{v}.json") for v in vids)


# ---------------------------------------------------------------------------------------------------------- render + pack
def blender(spec_path, frames_dir, extra, threads, samples, log):
    cmd = [BLENDER, "-b", "--factory-startup", "-t", str(threads), "-P", f"{HERE}/render_blender.py", "--",
           "--spec", spec_path, "--out", frames_dir, "--samples", str(samples),
           "--device", os.environ.get("GG_DEVICE", "CUDA")] + extra
    with open(log, "w") as fh:
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode


def load_rendered(d, f0, nf):
    import cv2
    rgb = np.stack([cv2.cvtColor(cv2.imread(f"{d}/rgb_{f:04d}.png"), cv2.COLOR_BGR2RGB) for f in range(f0, nf)])
    z = np.load(f"{d}/idx.npz")
    assert list(z["frames"]) == list(range(f0, nf))
    return rgb, z["idx"]


def video_stats(spec, idx):
    nf = spec["num_frames"]
    tgt = spec["target"]["pass_index"]
    pair = spec["pair_target"]["pass_index"] if spec["pair_target"] else None
    c = spec["timeline"]["contact"]
    fing = (idx == 251).reshape(nf, -1).sum(1)
    grip = (idx >= 250).reshape(nf, -1).sum(1)
    tgt_px = (idx == tgt).reshape(nf, -1).sum(1)
    objs = []
    for o in spec["objects"]:
        m = idx[0] == o["pass_index"]
        ys, xs = np.nonzero(m)
        tok = m.reshape(spec["height"] // TOK, TOK, spec["width"] // TOK, TOK).mean((1, 3))
        objs.append(dict(pass_index=o["pass_index"], area_px_f0=int(m.sum()),
                         bbox_f0=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if m.any() else None,
                         tokens32_ge50_f0=int((tok >= 0.5).sum()),
                         tokens16_ge50_f0=int((m.reshape(spec["height"] // 16, 16, spec["width"] // 16, 16)
                                               .mean((1, 3)) >= 0.5).sum())))
    checks = dict(fingers_visible_all_frames=bool((fing > 0).all()),
                  all_objects_visible_f0=all(o["area_px_f0"] > 0 for o in objs),
                  target_visible_f0=bool(tgt_px[0] > 0), target_visible_contact=bool(tgt_px[c] > 0),
                  target_lifted=bool(tgt_px[-1] > 0))
    per_frame = dict(target_px=tgt_px.tolist(), gripper_px=grip.tolist(), fingers_px=fing.tolist(),
                     pair_target_px=(idx == pair).reshape(nf, -1).sum(1).tolist() if pair else None)
    return objs, checks, per_frame


def do_scene(i, cfg, out, tmp, threads, samples, seed):
    from pack import write_h264
    sh = shard(i)
    specs = scene_specs(i, cfg, seed)
    work = f"{tmp}/{i:05d}"
    os.makedirs(work, exist_ok=True)
    for s in specs:
        json.dump(s, open(f"{work}/{s['vid']}.json", "w"))
    t0 = time.time()
    for k, s in enumerate(specs):
        extra = ["--frame-start", str(T61["move0"])] if k == 1 else []
        rc = blender(f"{work}/{s['vid']}.json", f"{work}/frames_{s['vid']}", extra, threads, samples,
                     f"{work}/{s['vid']}.log")
        if rc != 0:
            os.makedirs(f"{out}/failed", exist_ok=True)
            shutil.copy(f"{work}/{s['vid']}.log", f"{out}/failed/{s['vid']}.log")
            raise RuntimeError(f"blender rc={rc} for {s['vid']}")
    t1 = time.time()
    rgb_a, idx_a = load_rendered(f"{work}/frames_{specs[0]['vid']}", 0, NF)
    data = [(specs[0], rgb_a, idx_a)]
    if len(specs) == 2:
        rgb_b, idx_b = load_rendered(f"{work}/frames_{specs[1]['vid']}", T61["move0"], NF)
        data.append((specs[1], np.concatenate([rgb_a[:T61["move0"]], rgb_b], 0),
                     np.concatenate([idx_a[:T61["move0"]], idx_b], 0)))
    for d in ("videos", "masks", "meta"):
        os.makedirs(f"{out}/{d}/{sh}", exist_ok=True)
    for s, rgb, idx in data:
        v = s["vid"]
        write_h264(f"{out}/videos/{sh}/{v}.mp4", list(rgb), FPS, crf=12)
        np.savez_compressed(f"{out}/masks/{sh}/{v}.npz", idx=idx)
        objs, checks, per_frame = video_stats(s, idx)
        meta = dict(s, files=dict(video=f"videos/{sh}/{v}.mp4", masks=f"masks/{sh}/{v}.npz"),
                    object_stats=objs, checks=checks, checks_ok=all(checks.values()), per_frame=per_frame,
                    render=dict(host=socket.gethostname(), samples=samples, render_s=round(t1 - t0, 1)))
        tmpf = f"{out}/meta/{sh}/.{v}.json.part"
        json.dump(meta, open(tmpf, "w"))
        os.replace(tmpf, f"{out}/meta/{sh}/{v}.json")  # meta last: its existence means the video is complete
    shutil.rmtree(work, ignore_errors=True)
    return t1 - t0, time.time() - t1


# ---------------------------------------------------------------------------------------------------------- claims
def job_id():
    j = os.environ.get("SLURM_ARRAY_JOB_ID")
    return f"{j}_{os.environ['SLURM_ARRAY_TASK_ID']}" if j else os.environ.get("SLURM_JOB_ID", "-")


def lock_stale(path):
    try:
        if time.time() - os.path.getmtime(path) < 180:
            return False
        f = open(path).read().split()
    except OSError:
        return False
    job = f[f.index("job") + 1] if "job" in f else "-"
    if job == "-":
        return False
    r = subprocess.run(["sacct", "-n", "-X", "-j", job, "-o", "State%30"], capture_output=True, text=True)
    st = r.stdout.split()
    return r.returncode == 0 and bool(st) and st[0] not in ("RUNNING", "PENDING", "REQUEUED", "RESIZING", "SUSPENDED",
                                                            "CONFIGURING", "COMPLETING")


def claim(out, k):
    path = f"{out}/locks/chunk_{k:05d}.lock"
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if lock_stale(path):
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
                continue
            return False
        os.write(fd, f"{socket.gethostname()} pid {os.getpid()} job {job_id()} {time.strftime('%H:%M:%S')}\n".encode())
        os.close(fd)
        return True
    return False


def worker(args):
    out = args.out
    plan = json.load(open(f"{out}/plan.json"))["scenes"]
    nchunks = (len(plan) + CHUNK - 1) // CHUNK
    os.makedirs(f"{out}/locks", exist_ok=True)
    os.makedirs(f"{out}/chunks_done", exist_ok=True)
    tmp = os.path.join(os.environ.get("TMPDIR") or "/tmp", f"gg30k_{job_id()}_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    start, n_sc = time.time(), 0
    order = list(range(nchunks))
    off = (int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")) * 7 + args.lane * 3) % max(nchunks, 1)
    order = order[off:] + order[:off]  # spread the workers over the list so they rarely collide on a lock
    for k in order:
        if time.time() - start > args.max_seconds:
            break
        if os.path.exists(f"{out}/chunks_done/{k:05d}"):
            continue
        if not claim(out, k):
            continue
        ok = True
        for i in range(k * CHUNK, min((k + 1) * CHUNK, len(plan))):
            if scene_done(out, i, plan):
                continue
            try:
                tr, tp = do_scene(i, tuple(plan[i]), out, tmp, args.threads, args.samples, SEED)
                n_sc += 1
                print(f"scene {i:05d} {plan[i]} render {tr:.0f}s pack {tp:.0f}s", flush=True)
            except Exception as ex:  # noqa: BLE001
                ok = False
                print(f"scene {i:05d} FAILED: {ex}", flush=True)
        if ok:
            open(f"{out}/chunks_done/{k:05d}", "w").close()
        else:
            os.remove(f"{out}/locks/chunk_{k:05d}.lock")  # let another worker retry the failed scenes
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"lane {args.lane} done: {n_sc} scenes in {time.time() - start:.0f}s on {socket.gethostname()}", flush=True)


# ---------------------------------------------------------------------------------------------------------- status / finalize
def status(args):
    out = args.out
    plan = json.load(open(f"{out}/plan.json"))["scenes"]
    nchunks = (len(plan) + CHUNK - 1) // CHUNK
    done = len(os.listdir(f"{out}/chunks_done")) if os.path.exists(f"{out}/chunks_done") else 0
    locks = len(os.listdir(f"{out}/locks")) if os.path.exists(f"{out}/locks") else 0
    nv = sum(len([f for f in os.listdir(f"{out}/meta/{d}") if f.endswith(".json")])
             for d in (os.listdir(f"{out}/meta") if os.path.exists(f"{out}/meta") else []))
    fails = len(os.listdir(f"{out}/failed")) if os.path.exists(f"{out}/failed") else 0
    print(f"chunks done {done}/{nchunks}, claimed {locks}, videos {nv}/{json.load(open(f'{out}/plan.json'))['n_videos']}, "
          f"failed renders logged {fails}")


def finalize(args):
    out = args.out
    plan = json.load(open(f"{out}/plan.json"))["scenes"]
    rows, missing = [], []
    for i, cfg in enumerate(plan):
        sh, base = shard(i), f"{i:05d}"
        vids = [base] if cfg[2] == "single" else [f"{base}_a", f"{base}_b"]
        for v in vids:
            p = f"{out}/meta/{sh}/{v}.json"
            if not os.path.exists(p):
                missing.append(v)
                continue
            m = json.load(open(p))
            t = m["objects"][m["target"]["pass_index"] - 1]
            ts = next(o for o in m["object_stats"] if o["pass_index"] == m["target"]["pass_index"])
            rows.append(dict(
                vid=v, scene=i, video=m["files"]["video"], masks=m["files"]["masks"], meta=f"meta/{sh}/{v}.json",
                pair_vid=m["pair_vid"], layout=m["layout"], n_objects=m["n_objects"], category=m["category"],
                share=m["share"], group=m["group"], relation_to_pair=m["relation_to_pair"],
                target=m["target"]["pass_index"], target_desc=m["target"]["desc"], target_shape=t["shape"],
                target_color=t["color"], target_size_class=t["size_class"],
                target_tokens32_f0=ts["tokens32_ge50_f0"], target_tokens16_f0=ts["tokens16_ge50_f0"],
                prompt=m["prompts"]["main"], checks_ok=m["checks_ok"]))
    rng = np.random.default_rng(SEED + 1)
    scenes = sorted({r["scene"] for r in rows})
    val = set(rng.choice(scenes, size=max(1, int(round(0.03 * len(scenes)))), replace=False).tolist())
    for r in rows:
        r["split"] = "val" if r["scene"] in val else "train"
    with open(f"{out}/index.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    json.dump(dict(train=[r["vid"] for r in rows if r["split"] == "train"],
                   val=[r["vid"] for r in rows if r["split"] == "val"]), open(f"{out}/splits.json", "w"))
    lines = [f"videos {len(rows)} (missing {len(missing)}), scenes {len(scenes)}, checks_ok "
             f"{sum(r['checks_ok'] for r in rows)}, val scenes {len(val)}"]
    from collections import Counter
    for key in ("layout", "category", "share", "n_objects", "relation_to_pair"):
        lines.append(f"{key}: " + ", ".join(f"{k}={v}" for k, v in sorted(Counter(str(r[key]) for r in rows).items())))
    for k in ("target_tokens32_f0", "target_tokens16_f0"):
        x = np.array([r[k] for r in rows])
        lines.append(f"{k}: median {np.median(x):.0f}, p10 {np.percentile(x, 10):.0f}, p90 {np.percentile(x, 90):.0f}, "
                     f"zero {int((x == 0).sum())}")
    open(f"{out}/stats.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if missing:
        print("missing (first 20):", missing[:20])


def _check_video(args):
    out, i, v = args
    sh = shard(i)
    bad = []
    try:
        m = json.load(open(f"{out}/meta/{sh}/{v}.json"))
        assert m["vid"] == v
    except Exception as ex:  # noqa: BLE001
        bad.append(f"meta {type(ex).__name__}")
    try:
        import av
        c = av.open(f"{out}/videos/{sh}/{v}.mp4")
        n = sum(1 for _ in c.decode(video=0))
        c.close()
        assert n == NF, n
    except Exception as ex:  # noqa: BLE001
        bad.append(f"mp4 {type(ex).__name__} {ex}")
    try:
        assert np.load(f"{out}/masks/{sh}/{v}.npz")["idx"].shape == (NF, H, W)
    except Exception as ex:  # noqa: BLE001
        bad.append(f"mask {type(ex).__name__}")
    return i, v, bad


def verify(args):
    """Decode every video, load every mask and meta. --fix: delete the broken scenes and their chunk markers."""
    from multiprocessing import Pool
    out = args.out
    plan = json.load(open(f"{out}/plan.json"))["scenes"]
    jobs = [(out, i, v) for i, cfg in enumerate(plan)
            for v in ([f"{i:05d}"] if cfg[2] == "single" else [f"{i:05d}_a", f"{i:05d}_b"])]
    bad = []
    with Pool(args.procs) as pool:
        for n, (i, v, b) in enumerate(pool.imap_unordered(_check_video, jobs, chunksize=64)):
            if b:
                bad.append((i, v, b))
                print("BAD", v, b, flush=True)
            if (n + 1) % 5000 == 0:
                print(f"checked {n + 1}/{len(jobs)}", flush=True)
    scenes = sorted({i for i, _, _ in bad})
    print(f"{len(bad)} broken videos in {len(scenes)} scenes: {scenes[:50]}")
    if args.fix and scenes:
        for i in scenes:
            sh, base = shard(i), f"{i:05d}"
            vids = [base] if plan[i][2] == "single" else [f"{base}_a", f"{base}_b"]
            for v in vids:
                for f in (f"meta/{sh}/{v}.json", f"videos/{sh}/{v}.mp4", f"masks/{sh}/{v}.npz"):
                    if os.path.exists(f"{out}/{f}"):
                        os.remove(f"{out}/{f}")
            k = i // CHUNK
            for f in (f"chunks_done/{k:05d}", f"locks/chunk_{k:05d}.lock"):
                if os.path.exists(f"{out}/{f}"):
                    os.remove(f"{out}/{f}")
        print("removed; re-run workers to redo", len({i // CHUNK for i in scenes}), "chunks")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "worker", "status", "finalize", "test", "verify"])
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--n-videos", type=int, default=30000)
    ap.add_argument("--max-seconds", type=float, default=1380)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--lane", type=int, default=0)
    ap.add_argument("--scenes", type=int, nargs="*", default=[0, 1])
    args = ap.parse_args()
    if args.cmd == "plan":
        os.makedirs(args.out, exist_ok=True)
        plan = make_plan(args.n_videos, SEED)
        nv = sum(1 if p[2] == "single" else 2 for p in plan)
        json.dump(dict(seed=SEED, width=W, height=H, num_frames=NF, fps=FPS, timeline=T61, chunk=CHUNK,
                       n_scenes=len(plan), n_videos=nv, scenes=plan), open(f"{args.out}/plan.json", "w"))
        from collections import Counter
        print(len(plan), "scenes", nv, "videos", (len(plan) + CHUNK - 1) // CHUNK, "chunks")
        print(Counter((p[0], p[1]) for p in plan).most_common())
        print(Counter((p[2], p[3]) for p in plan).most_common())
    elif args.cmd == "worker":
        worker(args)
    elif args.cmd == "status":
        status(args)
    elif args.cmd == "finalize":
        finalize(args)
    elif args.cmd == "verify":
        verify(args)
    else:  # sample (no render) a few scenes and print their prompts
        plan = json.load(open(f"{args.out}/plan.json"))["scenes"]
        for i in args.scenes:
            t0 = time.time()
            sp = scene_specs(i, tuple(plan[i]), SEED)
            print(i, plan[i], f"{time.time() - t0:.2f}s", [s["prompts"]["main"] for s in sp])


if __name__ == "__main__":
    main()
