"""Generate GridGrasp videos with a trained checkpoint and write H.264 comparisons (run in the position_geo_obs env:
it has PyAV for H.264 and diffusers for the Wan2.1 VAE decoder).

  python gridgrasp/sample.py --ckpt /project/sds-rise/ethan/Finetune/gridgrasp/<run>/last.pt
For each picked val scene both prompts are generated from the same first frame (cond first) -- '_a' names object A,
'_b' names object B -- so a correct model grasps different objects in the two videos.
Writes <run>/samples/step_<k>/grid.mp4 (rows = scenes: GT a | generated a | GT b | generated b, prompts on top),
<vid>.mp4 (GT | generated) and samples.json.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gg_data import DATA, GridGraspDataset  # noqa: E402
from gg_model import GridGraspDiT, sample  # noqa: E402

CATS = ["same", "twin", "share", "diff", "single"]


def read_video(path):
    import av
    c = av.open(str(path))
    fr = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    c.close()
    return fr


def write_h264(path, frames, fps, crf=16):
    import av
    c = av.open(str(path), "w", options={"movflags": "faststart"})
    s = c.add_stream("libx264", rate=fps)
    s.width, s.height, s.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
    s.options = {"crf": str(crf), "preset": "medium"}
    for f in frames:
        for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()


def put(img, text, org, scale=0.4, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def pick_scenes(ds, n):
    """n val scenes with both videos, spread over the categories (deterministic)."""
    by_scene = defaultdict(dict)
    for i, r in enumerate(ds.rows):
        by_scene[r["scene"]][r["vid"][-1] if r["vid"][-2] == "_" else "s"] = i
    pairs = {s: d for s, d in by_scene.items() if "a" in d and "b" in d}
    out, cat_of = [], {s: ds.rows[d["a"]]["category"] for s, d in pairs.items()}
    k = 0
    while len(out) < min(n, len(pairs)):
        c = CATS[k % 4]
        cand = sorted(s for s in pairs if cat_of[s] == c and s not in out)
        if cand:
            out.append(cand[(k // 4) % len(cand)])
        k += 1
        if k > 10 * n:
            break
    return [(pairs[s]["a"], pairs[s]["b"]) for s in out]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=DATA)
    ap.add_argument("--weights", default="ema", choices=["ema", "model"])
    ap.add_argument("--n-scenes", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--shift", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = GridGraspDiT(dim=a["dim"], num_heads=a["dim"] // 72, ffn_dim=4 * a["dim"], num_layers=a["layers"])
    model.load_state_dict(ck[args.weights])
    model = model.cuda().eval()
    shift = args.shift or a["shift"]
    cond_first = a["cond"] == "first"
    out = Path(args.out or Path(args.ckpt).parent / "samples" / f"step_{ck['step']:06d}_{args.weights}_cfg{args.cfg:g}")
    out.mkdir(parents=True, exist_ok=True)

    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", subfolder="vae",
                                           torch_dtype=torch.float32).cuda().eval()
    mean = torch.tensor(vae.config.latents_mean, device="cuda").view(1, 16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device="cuda").view(1, 16, 1, 1, 1)

    ds = GridGraspDataset(args.root, "val", a["text_len"])
    null = ds.text("").cuda().float()[None]
    rows, records = [], []
    for ia, ib in pick_scenes(ds, args.n_scenes):
        cells = []
        for i in (ia, ib):
            r, item = ds.rows[i], ds[i]
            x0 = item["latent"].cuda().float()[None]
            ctx = item["text"].cuda().float()[None]
            z = sample(model, ctx, null, tuple(x0.shape), first=x0[:, :, :1] if cond_first else None,
                       steps=args.steps, shift=shift, cfg=args.cfg, seed=args.seed)
            gen = vae.decode(z * std + mean, return_dict=False)[0][0]
            gen = ((gen.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()
            gt = read_video(Path(args.root) / r["video"])
            n = min(len(gt), len(gen))
            pair = np.concatenate([gt[:n], gen[:n]], 2)
            frames = []
            for f in range(n):
                bar = np.zeros((40, pair.shape[2], 3), np.uint8)
                put(bar, f"{r['vid']} [{r['category']}{'/' + r['share'] if r['share'] else ''}]  GT | generated   "
                         f"frame {f}", (4, 15))
                put(bar, r["prompt"][r["prompt"].index("A robotic"):], (4, 33), 0.4, (255, 230, 120))
                frames.append(np.concatenate([bar, pair[f]], 0))
            write_h264(out / f"{r['vid']}.mp4", frames, 12)
            cells.append((r, frames))
            records.append(dict(vid=r["vid"], prompt=r["prompt"], category=r["category"], target=r["target_desc"]))
            print(f"{r['vid']}: {r['target_desc']}", flush=True)
        rows.append(np.concatenate([np.stack(c[1]) for c in cells], 2))  # [n, 40+H, 4W, 3]
    grid = np.concatenate(rows, 1)
    head = np.zeros((len(grid), 30, grid.shape[2], 3), np.uint8)
    for f in range(len(grid)):
        put(head[f], f"step {ck['step']} ({args.weights}, cfg {args.cfg:g}, {args.steps} steps) | each row: GT a | gen a | "
                     f"GT b | gen b  (same first frame, prompt names A or B) | frame {f}", (6, 20), 0.5)
    write_h264(out / "grid.mp4", list(np.concatenate([head, grid], 1)), 12, crf=20)
    json.dump(records, open(out / "samples.json", "w"), indent=1)
    print("wrote", out / "grid.mp4")


if __name__ == "__main__":
    main()
