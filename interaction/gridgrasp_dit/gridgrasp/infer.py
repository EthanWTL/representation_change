"""Inference, accuracy, group-variance (B/T) and PCA for a GridGrasp DiT checkpoint -- one rollout per video.

  python gridgrasp/infer.py --ckpt <run>/ema_020000.pt [--shard 0 --nshards 2] [--render 16]
  python gridgrasp/infer.py --ckpt <run>/ema_020000.pt --summarize      (after all shards)
Run in the position_geo_obs env (PyAV for H.264, diffusers for the Wan2.1 VAE).

Per val video (batches of scenes, a and b together):
  ro_cond / ro_uncond  the TI2V rollout itself (Euler 50 steps, shift 3, CFG 5): at the steps whose sigma is closest to
                       0.9 / 0.6 / 0.3 / 0.1 the block outputs of the two CFG branches are kept (same x_t; prompt vs "").
  fe_prompt / fe_empty the GT latent noised at sigma 0.1 / 0.3 / 0.6 / 0.9 (fixed noise per video), one forward each.
  R = B / T            between-group / total variance (doc/interaction_variance_design.txt) of the per-token LayerNorm'd
                       block outputs, inside each latent frame. Groups at 16-px tokens (Wan2.1 VAE 8x + patch 2): A =
                       target tokens (mask coverage >= 0.5), B = tokens of the other objects; gripper / table excluded.
                       fe uses the per-frame masks, ro the frame-0 masks (objects are static before contact).
                       Also d_TB = 1 - cos(target centroid, pair-target centroid).
  accuracy             pair: the generated frames 44-60 are closer (MSE) to the GT of the same video than to the GT of
                       the other video of the pair (same first frame, other target). moved: the object whose frame-0
                       region changed most from generated frame 0 to 60 (> 12 grey levels and > 2x the next).
Outputs in <run>/infer_<step>/: gen/<vid>.mp4, metrics/<vid>.json, summary.txt, and for the first --render scenes
pca/<vid>/{cond}_s{sigma}.mp4 + cmp_s{sigma}.mp4 (input | z0 | L1 L3 L5 L7 L9 L11, per-video PCA, PC1-3 -> RGB).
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
from gg_model import GridGraspDiT, sigma_schedule  # noqa: E402
from sample import put, read_video, write_h264  # noqa: E402

SIGMAS = [0.9, 0.6, 0.3, 0.1]
CONDS = ["fe_prompt", "fe_empty", "ro_cond", "ro_uncond"]
RENDER_LAYERS = [1, 3, 5, 7, 9, 11]
CMP_LAYERS = [3, 5, 7, 9]
TOK = 16
PHASES = {"hold": range(1, 4), "approach": range(4, 10), "descend": range(10, 12), "contact": range(12, 13),
          "lift": range(13, 16)}
FRAME_PHASES = [(0, 14, "hold"), (15, 36, "move"), (37, 44, "descend"), (45, 48, "close"), (49, 50, "grip"),
                (51, 60, "lift")]


def latent_of(f):
    return 0 if f == 0 else (f + 3) // 4


def token_ln(x):
    x = x.float()
    return (x - x.mean(-1, keepdim=True)) * torch.rsqrt(x.var(-1, keepdim=True, unbiased=False) + 1e-6)


def coverage(idx, ids, T):
    """idx (F,H,W) pass_index -> (T, H/16, W/16) fraction of each token covered by ids (latent k <- frames 4k-3..4k)."""
    F_, H, W = idx.shape
    m = np.isin(idx, ids).reshape(F_, H // TOK, TOK, W // TOK, TOK).mean((2, 4))
    out = np.empty((T, H // TOK, W // TOK), np.float32)
    out[0] = m[0]
    for k in range(1, T):
        out[k] = m[4 * k - 3: 4 * k + 1].mean(0)
    return out


def group_maps(idx, spec, T, static):
    """int8 (T, h, w): 1 = target, 2 = other object, 3 = pair target (also counted as 'other' for R), 0 = ignore."""
    src = idx[:1].repeat(len(idx), 0) if static else idx
    tgt = spec["target"]["pass_index"]
    pair = spec["pair_target"]["pass_index"] if spec["pair_target"] else None
    g = np.zeros((T, idx.shape[1] // TOK, idx.shape[2] // TOK), np.int8)
    for o in spec["objects"]:
        c = coverage(src, [o["pass_index"]], T) >= 0.5
        g[c] = 1 if o["pass_index"] == tgt else 3 if o["pass_index"] == pair else 2
    return g


def bt_ratio(h, g):
    """h (T, L, D) LN'd tokens, g (T, L) groups -> R = B / T per latent frame (nan if a group is empty), and
    d_TB = 1 - cos(target centroid, pair centroid) per frame."""
    T = h.shape[0]
    g = torch.as_tensor(g, device=h.device)
    R, dtb = np.full(T, np.nan), np.full(T, np.nan)
    for t in range(T):
        a, b, p = g[t] == 1, (g[t] == 2) | (g[t] == 3), g[t] == 3
        if a.any() and b.any():
            ha, hb = h[t][a], h[t][b]
            hh = torch.cat([ha, hb])
            mu = hh.mean(0)
            tot = (hh - mu).pow(2).sum(1).mean()
            pa = len(ha) / len(hh)
            btw = pa * (ha.mean(0) - mu).pow(2).sum() + (1 - pa) * (hb.mean(0) - mu).pow(2).sum()
            R[t] = float(btw / (tot + 1e-8))
        if a.any() and p.any():
            ca, cp = h[t][a].mean(0), h[t][p].mean(0)
            dtb[t] = float(1 - torch.nn.functional.cosine_similarity(ca, cp, dim=0))
    return R, dtb


def pca_proj(h, k=6):
    """h (T, L, D) LN'd -> per-frame centred, PCA fit on frames >= 1 -> (T, L, k)."""
    x = h - h.mean(1, keepdim=True)
    y = x[1:].reshape(-1, x.shape[-1])
    mu = y.mean(0)
    C = ((y - mu).T @ (y - mu)).double() / max(len(y) - 1, 1)
    ev, V = torch.linalg.eigh(C)
    V = V.flip(1)[:, :k].float()
    P = (x - mu) @ V
    sk = (P[1:].reshape(-1, k) ** 3).mean(0)
    return (P * torch.where(sk < 0, -1.0, 1.0).to(P)).cpu().numpy()


class Capture:
    def __init__(self, model):
        self.on, self.out = False, {}
        for i, b in enumerate(model.blocks):
            b.register_forward_hook(self.hook(i))

    def hook(self, i):
        def f(mod, inp, out):
            if self.on:
                self.out[i] = out.detach()
        return f


@torch.no_grad()
def run_batch(model, cap, items, null, args):
    """items: list of (spec, latent [16,T,h,w] float cuda, ctx [Lt,4096]). Returns per-item dicts."""
    dev = null.device
    x0 = torch.stack([it[1] for it in items])
    ctx = torch.stack([it[2] for it in items])
    n, T = x0.shape[0], x0.shape[2]
    res = [dict(feats={}) for _ in items]
    # ---- fe: GT latent noised at each sigma, prompt and empty
    g = torch.Generator(device=dev).manual_seed(args.seed)
    eps = torch.randn(x0.shape, generator=g, device=dev)
    for s in SIGMAS:
        xt = (1 - s) * x0 + s * eps
        xt[:, :, 0] = x0[:, :, 0]
        t = torch.full((n, T), s * 1000, device=dev)
        t[:, 0] = 0
        for cond, c in (("fe_prompt", ctx), ("fe_empty", null.expand(n, -1, -1))):
            cap.on, cap.out = True, {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(xt, t, c)
            cap.on = False
            for j in range(n):
                res[j]["feats"][(cond, s)] = {i: cap.out[i][j] for i in cap.out}
    # ---- ro: the TI2V rollout with CFG; capture both branches at the steps nearest to SIGMAS
    sig = sigma_schedule(args.steps, args.shift, dev)
    want = {int(torch.argmin((sig[:-1] - s).abs())): s for s in SIGMAS}
    x = torch.randn(x0.shape, generator=torch.Generator(device=dev).manual_seed(args.seed + 1), device=dev)
    x[:, :, :1] = x0[:, :, :1]
    nul = null.expand(n, -1, -1)
    for i in range(args.steps):
        t = torch.full((n, T), float(sig[i]) * 1000, device=dev)
        t[:, 0] = 0
        cap.on, cap.out = i in want, {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([ctx, nul])).float()
        cap.on = False
        if i in want:
            for j in range(n):
                res[j]["feats"][("ro_cond", want[i])] = {k: cap.out[k][j] for k in cap.out}
                res[j]["feats"][("ro_uncond", want[i])] = {k: cap.out[k][n + j] for k in cap.out}
        vc, vu = v.chunk(2)
        x = x + (sig[i + 1] - sig[i]) * (vu + args.cfg * (vc - vu))
        x[:, :, :1] = x0[:, :, :1]
    for j in range(n):
        res[j]["gen_latent"] = x[j]
    return res


def z0_pca(z, k=6):
    """latent [16,T,H,W] -> patchified [T, h*w, 64] -> PCA (T, h*w, k)."""
    C, T, H, W = z.shape
    p = z.float().view(C, T, H // 2, 2, W // 2, 2).permute(1, 2, 4, 0, 3, 5).reshape(T, (H // 2) * (W // 2), C * 4)
    return pca_proj(p, k)


def rgb(P, lo=None, hi=None):
    if lo is None:
        x = P[1:, ..., :3].reshape(-1, 3)
        lo, hi = np.percentile(x, 1, 0), np.percentile(x, 99, 0)
    return (np.clip((P[..., :3] - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8), lo, hi


def outlines(img, mask_t, mask_p, scale):
    for m, col in ((mask_t, (255, 50, 50)), (mask_p, (40, 230, 255))):
        if m is None or not m.any():
            continue
        mm = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, col, 2)
    return img


def render(vid, spec, frames_in, idx, pcs, z0s, out_dir, prompt):
    """pcs[(cond, s)] -> {layer: (T, h, w, k)}, z0s[cond] -> (T, h, w, k). PCA videos per cond/sigma + cmp per sigma."""
    out_dir.mkdir(parents=True, exist_ok=True)
    T, h, w = next(iter(next(iter(pcs.values())).values())).shape[:3]
    H, W = frames_in["fe"].shape[1:3]
    tgt = spec["target"]["pass_index"]
    pair = spec["pair_target"]["pass_index"] if spec["pair_target"] else None
    for s in SIGMAS:
        cols = {}
        for cond in CONDS:
            src = "fe" if cond.startswith("fe") else "ro"
            imgs = {l: rgb(pcs[(cond, s)][l])[0] for l in RENDER_LAYERS}
            z0 = rgb(z0s[src])[0]
            frames = []
            for f in range(len(frames_in[src])):
                k = latent_of(f)
                mi = idx[f] if src == "fe" else idx[0]
                mt, mp = mi == tgt, (mi == pair) if pair else None
                inp = outlines(frames_in[src][f].copy(), mt, mp, 1)
                panels = [("input video" if src == "fe" else "generated (rollout)", inp),
                          ("z0 (VAE latent)" if src == "fe" else "z0 (generated latent)",
                           outlines(cv2.resize(z0[k], (W, H), interpolation=cv2.INTER_NEAREST), mt, mp, 1))]
                panels += [(f"L{l}", outlines(cv2.resize(imgs[l][k], (W, H), interpolation=cv2.INTER_NEAREST), mt, mp, 1))
                            for l in RENDER_LAYERS]
                canvas = np.full((84 + 2 * (22 + H), 4 * W, 3), 24, np.uint8)
                ph = next(p for a, b, p in FRAME_PHASES if a <= f <= b)
                put(canvas, f"{vid} | {cond} | sigma {s} | per-video PCA (PC1-3 -> RGB) | frame {f}/60 latent {k} | {ph}",
                    (6, 22), 0.55)
                put(canvas, prompt if not cond.endswith(("empty", "uncond")) else 'EMPTY prompt ""', (6, 46), 0.42,
                    (255, 235, 150) if not cond.endswith(("empty", "uncond")) else (255, 160, 60))
                put(canvas, f"red = target: {spec['target']['desc']}" +
                    (f" | cyan = pair target: {spec['pair_target']['desc']}" if pair else ""), (6, 70), 0.42, (210, 210, 210))
                for i, (lab, img) in enumerate(panels):
                    r, c = divmod(i, 4)
                    y = 84 + r * (22 + H)
                    put(canvas, lab, (c * W + 4, y + 16), 0.45)
                    canvas[y + 22: y + 22 + H, c * W:(c + 1) * W] = img
                frames.append(canvas)
            write_h264(out_dir / f"{cond}_s{s}.mp4", frames, 12, crf=20)
            cols[cond] = (frames_in[src], z0, {l: imgs[l] for l in CMP_LAYERS})
        # cmp: rows = conditions
        frames = []
        sw, sh = W // 2, H // 2
        for f in range(61):
            k = latent_of(f)
            canvas = np.full((40 + 4 * (16 + sh), 110 + (2 + len(CMP_LAYERS)) * sw, 3), 24, np.uint8)
            put(canvas, f"{vid} | 4 conditions | sigma {s} | frame {f} latent {k}", (6, 22), 0.5)
            for r, cond in enumerate(CONDS):
                fr, z0, imgs = cols[cond]
                cells = [cv2.resize(fr[min(f, len(fr) - 1)], (sw, sh), interpolation=cv2.INTER_AREA),
                         cv2.resize(z0[k], (sw, sh), interpolation=cv2.INTER_NEAREST)]
                cells += [cv2.resize(imgs[l][k], (sw, sh), interpolation=cv2.INTER_NEAREST) for l in CMP_LAYERS]
                y = 40 + r * (16 + sh)
                put(canvas, cond, (4, y + 16 + sh // 2), 0.42)
                for j, (cell, lab) in enumerate(zip(cells, ["frames", "z0"] + [f"L{l}" for l in CMP_LAYERS])):
                    x = 110 + j * sw
                    if r == 0:
                        put(canvas, lab, (x + 4, 36), 0.4)
                    canvas[y + 16: y + 16 + sh, x:x + sw] = cell
            frames.append(canvas)
        write_h264(out_dir / f"cmp_s{s}.mp4", frames, 12, crf=20)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=DATA)
    ap.add_argument("--out", default="", help="output folder (default: <ckpt dir>/infer_<step>[_weights])")
    ap.add_argument("--weights", default="ema")
    ap.add_argument("--split", default="val")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-scenes", type=int, default=2)
    ap.add_argument("--claim", action="store_true", help="claim chunks of batch-scenes scenes via lock files")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop claiming new chunks after this long")
    ap.add_argument("--render", type=int, default=16, help="render PCA videos for the first N scenes")
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    out = Path(args.out) if args.out else \
        Path(args.ckpt).parent / (f"infer_{ck['step']:06d}" + ("" if args.weights == "ema" else f"_{args.weights}"))
    if args.summarize:
        return summarize(out)
    a = ck["args"]
    model = GridGraspDiT(dim=a["dim"], num_heads=a["dim"] // 72, ffn_dim=4 * a["dim"], num_layers=a["layers"])
    model.load_state_dict(ck[args.weights])
    model = model.cuda().eval()
    cap = Capture(model)
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", subfolder="vae",
                                           torch_dtype=torch.float32).cuda().eval()
    zm = torch.tensor(vae.config.latents_mean, device="cuda").view(1, 16, 1, 1, 1)
    zs = torch.tensor(vae.config.latents_std, device="cuda").view(1, 16, 1, 1, 1)
    ds = GridGraspDataset(args.root, args.split, a["text_len"])
    null = ds.text("").cuda().float()[None]
    scenes = defaultdict(list)
    for i, r in enumerate(ds.rows):
        scenes[r["scene"]].append(i)
    order = sorted(scenes)
    if args.max_scenes:
        order = order[:args.max_scenes]
    render_set = set(order[:args.render])
    mine = order[args.shard::args.nshards]
    for d in ("gen", "metrics", "pca"):
        (out / d).mkdir(parents=True, exist_ok=True)
    root = Path(args.root)
    def scene_done(s):
        for i in scenes[s]:
            v = ds.rows[i]["vid"]
            mp = out / "metrics" / f"{v}.json"
            if not mp.exists():
                return False
            if len(scenes[s]) == 2 and "pair_ok" not in json.load(open(mp)):
                return False
            if s in render_set and not (out / "pca" / v / "cmp_s0.1.mp4").exists():
                return False
        return True

    import time as _time
    t_start = _time.time()
    chunks = [mine[k:k + args.batch_scenes] for k in range(0, len(mine), args.batch_scenes)]
    print(f"shard {args.shard}/{args.nshards}: {len(chunks)} chunks of <= {args.batch_scenes} scenes -> {out}", flush=True)
    n_done = 0
    for ci, chunk in enumerate(chunks):
        if args.max_seconds and _time.time() - t_start > args.max_seconds:
            print("time budget used, stop claiming", flush=True)
            break
        todo_chunk = [s for s in chunk if not scene_done(s)]
        if not todo_chunk:
            continue
        if args.claim and not claim_chunk(out, ci):
            continue
        n_done += 1
        batch = [i for s in todo_chunk for i in sorted(scenes[s])]
        items = []
        for i in batch:
            r = ds.rows[i]
            spec = json.load(open(root / "meta" / r["video"].split("/")[1] / f"{r['vid']}.json"))
            it = ds[i]
            items.append((spec, it["latent"].cuda().float(), it["text"].cuda().float()))
        res = run_batch(model, cap, items, null, args)
        gen_frames = {}
        for (spec, x0, _), rr, i in zip(items, res, batch):
            z = rr["gen_latent"][None]
            g = vae.decode(z * zs + zm, return_dict=False)[0][0]
            gen_frames[ds.rows[i]["vid"]] = ((g.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()
        for (spec, x0, _), rr, i in zip(items, res, batch):
            r, vid = ds.rows[i], ds.rows[i]["vid"]  # the index name (OOD prompt subsets link the same video twice)
            sh = r["video"].split("/")[1]
            idx = np.load(root / "masks" / sh / f"{vid}.npz")["idx"]
            T = x0.shape[1]
            gm = {"fe": group_maps(idx, spec, T, static=False), "ro": group_maps(idx, spec, T, static=True)}
            m = dict(vid=vid, scene=r["scene"], category=r["category"], share=r["share"], target=spec["target"]["desc"],
                     R={}, dTB={})
            for (cond, s), fl in rr["feats"].items():
                gmap = gm["fe" if cond.startswith("fe") else "ro"].reshape(T, -1)
                for l, hh in fl.items():
                    hl = token_ln(hh).view(T, -1, hh.shape[-1])
                    R, dtb = bt_ratio(hl, gmap)
                    m["R"][f"{cond}|s{s}|L{l}"] = [None if np.isnan(v) else round(float(v), 5) for v in R]
                    m["dTB"][f"{cond}|s{s}|L{l}"] = [None if np.isnan(v) else round(float(v), 5) for v in dtb]
            gen = gen_frames[vid]
            write_h264(out / "gen" / f"{vid}.mp4", list(gen), 12, crf=14)
            gt = read_video(root / r["video"])
            m["psnr"] = float(10 * np.log10(255 ** 2 / max(((gen.astype(np.float32) - gt) ** 2).mean(), 1e-6)))
            # moved object (frame-0 masks)
            diff = np.abs(gen[-1].astype(np.int16) - gen[0].astype(np.int16)).mean(-1)
            ch = {o["pass_index"]: float(diff[idx[0] == o["pass_index"]].mean()) for o in spec["objects"]}
            best = max(ch, key=ch.get)
            rest = [v for kk, v in ch.items() if kk != best]
            m["moved"] = best if ch[best] > 12 and (not rest or ch[best] > 2 * max(rest)) else None
            m["moved_ok"] = m["moved"] == spec["target"]["pass_index"]
            m["pair_vid"] = spec["pair_vid"]
            json.dump(m, open(out / "metrics" / f"{vid}.json", "w"))
            if r["scene"] in render_set:
                np.save(out / "gen" / f"{vid}_frames.npy", gen)  # for the pair accuracy / rendering
                pcs = {}
                for (cond, s), fl in rr["feats"].items():
                    pcs[(cond, s)] = {l: pca_proj(token_ln(fl[l]).view(T, -1, fl[l].shape[-1])).reshape(T, 12, 20, -1)
                                      for l in RENDER_LAYERS + [l for l in CMP_LAYERS if l not in RENDER_LAYERS]}
                z0s = {"fe": z0_pca(x0).reshape(T, 12, 20, -1), "ro": z0_pca(rr["gen_latent"]).reshape(T, 12, 20, -1)}
                render(vid, spec, {"fe": gt, "ro": gen}, idx, pcs, z0s, out / "pca" / vid, r["prompt"])
        # pair accuracy needs both videos of a scene: computed in the same batch
        for s in todo_chunk:
            vs = sorted(scenes[s])
            if len(vs) != 2:
                continue
            gts = [read_video(root / ds.rows[i]["video"]).astype(np.float32)[44:] for i in vs]
            for k, i in enumerate(vs):
                vid = ds.rows[i]["vid"]
                g = read_video(out / "gen" / f"{vid}.mp4").astype(np.float32)[44:]
                own, other = ((g - gts[k]) ** 2).mean(), ((g - gts[1 - k]) ** 2).mean()
                mp = out / "metrics" / f"{vid}.json"
                m = json.load(open(mp))
                m.update(pair_ok=bool(own < other), mse_own=float(own), mse_other=float(other))
                json.dump(m, open(mp, "w"))
        del res, items, gen_frames
        torch.cuda.empty_cache()
        print(f"  chunk {ci + 1}/{len(chunks)} done ({len(todo_chunk)} scenes)", flush=True)
    print(f"DONE ({n_done} chunks this run)", flush=True)


def claim_chunk(out, ci):
    """O_EXCL lock per chunk; a lock is stale when its SLURM task is no longer running (and older than 3 min)."""
    import socket
    import subprocess
    import time as _time
    d = out / "locks"
    d.mkdir(exist_ok=True)
    path = d / f"chunk_{ci:04d}.lock"
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                f = path.read_text().split()
                old = _time.time() - path.stat().st_mtime > 180
            except OSError:
                return False
            job = f[f.index("job") + 1] if "job" in f else "-"
            if old and job != "-":
                r = subprocess.run(["sacct", "-n", "-X", "-j", job, "-o", "State%30"], capture_output=True, text=True)
                st = r.stdout.split()
                if r.returncode == 0 and st and st[0] not in ("RUNNING", "PENDING", "REQUEUED", "COMPLETING"):
                    path.unlink(missing_ok=True)
                    continue
            return False
        jid = os.environ.get("SLURM_ARRAY_JOB_ID")
        jid = f"{jid}_{os.environ['SLURM_ARRAY_TASK_ID']}" if jid else os.environ.get("SLURM_JOB_ID", "-")
        os.write(fd, f"{socket.gethostname()} pid {os.getpid()} job {jid}\n".encode())
        os.close(fd)
        return True
    return False


def summarize(out):
    ms = [json.load(open(p)) for p in sorted((out / "metrics").glob("*.json"))]
    lines = [f"{len(ms)} videos"]
    groups = defaultdict(list)
    for m in ms:
        key = m["category"] + (f"/{m['share']}" if m["share"] else "")
        groups[key].append(m)
        groups["ALL"].append(m)
    lines.append("accuracy: pair = generated closer to own GT than to the pair's GT (frames 44-60); moved = target moved most")
    for k, v in sorted(groups.items()):
        pv = [m["pair_ok"] for m in v if "pair_ok" in m]
        both = defaultdict(list)
        for m in v:
            if "pair_ok" in m:
                both[m["scene"]].append(m["pair_ok"])
        sb = [all(x) for x in both.values() if len(x) == 2]
        mv = [m["moved_ok"] for m in v]
        lines.append(f"  {k:14s} n={len(v):4d} | pair {np.mean(pv) if pv else float('nan'):6.1%} | both a and b {np.mean(sb) if sb else float('nan'):6.1%}"
                     f" | moved {np.mean(mv):6.1%} | PSNR {np.mean([m['psnr'] for m in v]):5.1f}")
    lines.append("")
    lines.append("R = B/T (target vs other objects), mean over videos, per phase; rows cond|sigma, columns layers")
    keys = sorted({k for m in ms for k in m["R"]})
    for ph, rng in PHASES.items():
        lines.append(f"-- {ph} (latent {rng.start}-{rng.stop - 1})")
        for cond in CONDS:
            for s in SIGMAS:
                row = []
                for l in range(12):
                    key = f"{cond}|s{s}|L{l}"
                    if key not in keys:
                        continue
                    x = [np.nanmean([v for v in m["R"][key][rng.start:rng.stop] if v is not None] or [np.nan]) for m in ms]
                    row.append(f"{np.nanmean(x):.3f}")
                lines.append(f"  {cond:9s} s{s:<4}| " + " ".join(row))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
