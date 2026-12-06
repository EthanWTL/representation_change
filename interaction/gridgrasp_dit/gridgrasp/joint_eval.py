"""Action (B/T) and 3D (CKA) together? Compare GridGrasp DiT checkpoints on val videos that have xyz16.

Features: fe_prompt as in infer.py (GT latent noised at sigma with fixed noise per video, latent frame 0 clean, the
video's prompt), block outputs of layers 5 and 7, per-token LayerNorm, pre-contact latent frames 0-11.
  R        B/T of target vs other-object tokens inside each frame (infer.py), mean over frames 0-11
  CKA      linear CKA of the usable static-scene tokens (gripper excluded) vs their camera xyz, 12 frames together
  xyz_r2   PCA top-3 of those tokens -> xyz, similarity-Procrustes R^2 (rotation / reflection + scale + shift)
  PC roles one PCA over every token of frames 0-11; for PC1..6: share of variance (all tokens), target eta^2 (between
           target and other objects / total, over object tokens) and |corr| with x, y, z (usable tokens)
Writes <out>/summary.json, <out>/table.txt and, for the first --render videos, <out>/pca_<vid>.mp4: input | per model
PC1-3 -> RGB at layer 7 (one PCA per video and model over frames 0-11, later frames projected on it).

Run in the position_geo_obs env:
  python gridgrasp/joint_eval.py --models base=<run>/ema_020000.pt:ema bt=<run>/snap_021000.pt:model ...
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gg_data import DATA, GridGraspDataset  # noqa: E402
from gg_model import GridGraspDiT  # noqa: E402
from infer import Capture, bt_ratio, latent_of, token_ln  # noqa: E402
from sample import put, read_video, write_h264  # noqa: E402

LAYERS = [5, 7]
PRE = list(range(12))


def sim_r2(Z, Y):
    mz, my = Z.mean(0), Y.mean(0)
    u, s, vt = np.linalg.svd((Z - mz).T @ (Y - my))
    A = s.sum() / ((Z - mz) ** 2).sum() * (Z - mz) @ (u @ vt) + my
    return float(1 - ((A - Y) ** 2).sum() / ((Y - my) ** 2).sum())


def cka_np(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float((X.T @ Y).pow(2).sum() / ((X.T @ X).pow(2).sum().sqrt() * (Y.T @ Y).pow(2).sum().sqrt() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=path:weights")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--sigmas", default="0.3,0.6")
    ap.add_argument("--render", type=int, default=4)
    ap.add_argument("--out", default="/sfs/gpfs/tardis/project/sds-rise/ethan/interaction_aware/outputs/gridgrasp_joint/eval")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    ds = GridGraspDataset(DATA, "val", 64, groups=True, xyz=True)
    pick = np.linspace(0, len(ds) - 1, min(args.n, len(ds))).round().astype(int)
    sigmas = [float(s) for s in args.sigmas.split(",")]
    models = {}
    for spec in args.models:
        name, rest = spec.split("=", 1)
        path, w = rest.rsplit(":", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        a = ck["args"]
        m = GridGraspDiT(dim=a["dim"], num_heads=a["dim"] // 72, ffn_dim=4 * a["dim"], num_layers=a["layers"])
        m.load_state_dict(ck[w])
        m = m.to(dev).eval()
        models[name] = (m, Capture(m))
        print("loaded", name, path, w, ck["step"], flush=True)
    rec = {(n, s, l): dict(R=[], CKA=[], xyz_r2=[], var=[], eta=[], cx=[], cy=[], cz=[]) for n in models for s in sigmas for l in LAYERS}
    rendered = 0
    for vi, i in enumerate(pick):
        smp = ds[int(i)]
        row = ds.rows[int(i)]
        x0 = smp["latent"][None].to(dev).float()
        ctx = smp["text"][None].to(dev).float()
        g = smp["groups"].numpy()
        xyz = smp["xyz"].numpy().reshape(-1, 3).astype(np.float64)
        val = smp["xyz_valid"].numpy().reshape(16, -1)
        T = x0.shape[2]
        gen = torch.Generator(device=dev).manual_seed(int(i))
        eps = torch.randn(x0.shape, generator=gen, device=dev)
        vis_feats = {}
        for s in sigmas:
            xt = (1 - s) * x0 + s * eps
            xt[:, :, 0] = x0[:, :, 0]
            t = torch.full((1, T), s * 1000, device=dev)
            t[:, 0] = 0
            for name, (m, cap) in models.items():
                cap.on, cap.out = True, {}
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    m(xt, t, ctx)
                cap.on = False
                for l in LAYERS:
                    h = token_ln(cap.out[l][0]).view(T, -1, cap.out[l].shape[-1])  # [T, 240, D]
                    r = rec[(name, s, l)]
                    R, _ = bt_ratio(h[PRE], g[PRE].reshape(len(PRE), -1))
                    r["R"].append(float(np.nanmean(R)) if np.isfinite(R).any() else np.nan)
                    vm = torch.from_numpy(val[PRE]).to(dev)
                    X = h[PRE][vm]
                    Y = torch.from_numpy(np.broadcast_to(xyz, (len(PRE), 240, 3))[val[PRE]].copy()).to(dev).float()
                    r["CKA"].append(cka_np(X, Y))
                    Xc = X - X.mean(0)
                    Vh = torch.linalg.svd(Xc, full_matrices=False)[2]
                    r["xyz_r2"].append(sim_r2((Xc @ Vh[:3].t()).double().cpu().numpy(), Y.double().cpu().numpy()))
                    A = h[PRE].reshape(-1, h.shape[-1])
                    mu = A.mean(0)
                    U, S, Vh = torch.linalg.svd(A - mu, full_matrices=False)
                    P = ((A - mu) @ Vh[:6].t()).cpu().numpy()  # [12*240, 6]
                    r["var"].append((S[:6] ** 2 / (S**2).sum()).cpu().numpy())
                    gg = g[PRE].reshape(-1)
                    obj = gg > 0
                    tgt = gg[obj] == 1
                    eta = []
                    for k in range(6):
                        p = P[obj, k]
                        if tgt.any() and (~tgt).any():
                            mu_ = p.mean()
                            eta.append((tgt.mean() * (p[tgt].mean() - mu_) ** 2 + (~tgt).mean() * (p[~tgt].mean() - mu_) ** 2) / (p.var() + 1e-12))
                        else:
                            eta.append(np.nan)
                    r["eta"].append(eta)
                    vv = val[PRE].reshape(-1)
                    Yv = np.broadcast_to(xyz, (len(PRE), 240, 3)).reshape(-1, 3)[vv]
                    for ax, key in enumerate(("cx", "cy", "cz")):
                        r[key].append([abs(np.corrcoef(P[vv, k], Yv[:, ax])[0, 1]) for k in range(6)])
                    if s == sigmas[0] and l == 7 and rendered < args.render:
                        full = (token_ln(cap.out[l][0]).view(T, -1, cap.out[l].shape[-1]) - mu) @ Vh[:3].t()
                        vis_feats[name] = full.cpu().numpy()  # [T, 240, 3]
        if vis_feats:
            frames = read_video(DATA + "/" + row["video"])
            lo = {n: np.percentile(v[PRE].reshape(-1, 3), 2, axis=0) for n, v in vis_feats.items()}
            hi = {n: np.percentile(v[PRE].reshape(-1, 3), 98, axis=0) for n, v in vis_feats.items()}
            import cv2

            canv = []
            for f, im in enumerate(frames):
                k = latent_of(f)
                tiles = [cv2.resize(im, (320, 192))]
                for n, v in vis_feats.items():
                    c = np.clip((v[k] - lo[n]) / (hi[n] - lo[n] + 1e-9), 0, 1).reshape(12, 20, 3)
                    tile = cv2.resize((c * 255).astype(np.uint8), (320, 192), interpolation=cv2.INTER_NEAREST)
                    put(tile, n, (6, 18), 0.5)
                    tiles.append(tile)
                c_ = np.concatenate(tiles, 1)
                put(c_, f"{row['vid']} frame {f} latent {k} | L7 sigma {sigmas[0]} | PC1-3 -> RGB, one PCA per model over frames 0-11 | {row['target_desc']}", (6, 186), 0.4)
                canv.append(c_)
            write_h264(str(out / f"pca_{row['vid']}.mp4"), canv, 12)
            rendered += 1
        if vi % 20 == 0:
            print(vi, row["vid"], {n: round(np.nanmean(rec[(n, sigmas[0], 7)]["R"]), 3) for n in models},
                  {n: round(np.mean(rec[(n, sigmas[0], 7)]["xyz_r2"]), 3) for n in models}, flush=True)
    summ, lines = {}, []
    lines.append(f"{len(pick)} val videos with xyz; fe_prompt; frames 0-11. R = B/T target vs other objects; CKA / xyz_r2 = 3D; "
                 "PC roles: var share | target eta^2 | max |corr| with x,y,z")
    for (n, s, l), r in rec.items():
        e = np.nanmean(np.array(r["eta"]), 0)
        cx, cy, cz = (np.mean(np.array(r[k]), 0) for k in ("cx", "cy", "cz"))
        var = np.mean(np.array(r["var"]), 0)
        summ[f"{n}|s{s}|L{l}"] = dict(R=float(np.nanmean(r["R"])), CKA=float(np.mean(r["CKA"])), xyz_r2=float(np.mean(r["xyz_r2"])),
                                      pc_var=var.round(3).tolist(), pc_target_eta2=e.round(3).tolist(),
                                      pc_corr_x=cx.round(3).tolist(), pc_corr_y=cy.round(3).tolist(), pc_corr_z=cz.round(3).tolist())
        lines.append(f"{n:6s} s{s} L{l}: R {np.nanmean(r['R']):.3f} | CKA {np.mean(r['CKA']):.3f} | xyz_r2 {np.mean(r['xyz_r2']):.3f}")
        for k in range(6):
            lines.append(f"      PC{k + 1}: var {var[k]:.3f} | target eta2 {e[k]:.2f} | |corr| x {cx[k]:.2f} y {cy[k]:.2f} z {cz[k]:.2f}")
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    open(out / "table.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
