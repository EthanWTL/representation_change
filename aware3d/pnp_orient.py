"""Label-free orientation: put the model's PCA cloud into the camera frame using only the token grid (PnP), then read
a depth map off it (up to one global scale).

For one image, Z = the PCA top-3 of the layer-L token features (the 3D-fine-tuned model, and the base model as control).
Each token's pixel centre (u, v) is known from the grid, and the intrinsics K are known.
  - Solve PnP: find R, t so that the points R Z_i + t project onto their pixels. RANSAC with a 16 px threshold, i.e.
    one token.
  - PCA axes may be mirrored, so both Z and Z with its third axis flipped are tried, and the lower reprojection error
    wins.
  - Camera-frame cloud Q = R Z + t (OpenCV axes) -> (x right, y up, z forward). Its depth map is z per token, up to scale.
  - No GT is used anywhere above.

Scores (GT only for scoring):
  - per image, the median-scaled AbsRel and delta1 of the depth map vs GT;
  - Spearman of depth vs GT depth;
  - 3D shape R^2 after one global scale (no rotation fit).
For real photos (no GT): Spearman vs Depth-Anything-V2 depth (1 / relative disparity), as a reference.
Pictures: pnp_houses.mp4 / pnp_real.mp4, with panels:
  - input;
  - the model's depth map;
  - the reference depth (GT, or DA-V2 for photos);
  - the model's cloud in the camera frame;
  - the reference cloud.
  The 3D views orbit together.

usage: CUDA_VISIBLE_DEVICES=.. python scripts/feat3d/pnp_orient.py --lora outputs/feat3d/train3d/run2/lora_2000.pt
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
PROJ = os.path.dirname(os.path.dirname(HERE))
TP = 16
rr, cc = np.meshgrid(np.arange(30), np.arange(52), indexing="ij")
UV = np.stack([(cc + 0.5) * TP, (rr + 0.5) * TP], -1).reshape(-1, 2).astype(np.float64)


def pnp(Z, uv, K):
    import cv2

    best = None
    for flip in (1.0, -1.0):
        P = Z.astype(np.float64) * np.array([1.0, 1.0, flip])
        P = P / (np.linalg.norm(P - P.mean(0), axis=1).mean() + 1e-9)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(P, uv, K, None, iterationsCount=300, reprojectionError=16.0,
                                                flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            continue
        rvec, tvec = cv2.solvePnPRefineLM(P, uv, K, None, rvec, tvec) if inl is not None and len(inl) > 6 else (rvec, tvec)
        Rm = cv2.Rodrigues(rvec)[0]
        Q = P @ Rm.T + tvec.reshape(1, 3)
        proj = Q @ K.T
        err = np.linalg.norm(proj[:, :2] / np.maximum(proj[:, 2:], 1e-6) - uv, axis=1)
        med = float(np.median(np.where(Q[:, 2] > 0, err, 1e4)))
        if best is None or med < best[0]:
            best = (med, Q, flip)
    if best is None:
        return None, None
    med, Q, flip = best
    return np.stack([Q[:, 0], -Q[:, 1], Q[:, 2]], 1), med  # (x right, y up, z forward)


def depth_scores(d, g):
    m = (g > 0) & (d > 0)
    if m.sum() < 20:
        return dict(absrel=np.nan, delta1=np.nan, spearman=np.nan)
    from scipy.stats import spearmanr

    dd = d[m] * np.median(g[m]) / np.median(d[m])
    return dict(absrel=float(np.mean(np.abs(dd - g[m]) / g[m])), delta1=float(np.mean(np.maximum(dd / g[m], g[m] / dd) < 1.25)),
                spearman=float(spearmanr(d[m], g[m]).correlation))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--stat_houses", type=int, default=8)
    args = ap.parse_args()
    import av
    import cv2
    import matplotlib
    from diffusers import AutoencoderKLWan, WanTransformer3DModel
    from transformers import AutoModelForDepthEstimation
    from extract import write_video
    from feat_graph import label, render
    from prep3d import MODEL, token_xyz
    from train3d import TEXT_CACHE, add_lora, token_ln

    dev = torch.device("cuda")
    od = os.path.join(os.path.dirname(args.lora), "pnp_" + os.path.basename(args.lora)[:-3])
    os.makedirs(od, exist_ok=True)
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    zm = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
    zs = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    text = torch.load(TEXT_CACHE).to(dev, torch.bfloat16)
    models = {}
    for tag in ("base", "ft"):
        m = WanTransformer3DModel.from_pretrained(MODEL, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev).eval()
        if tag == "ft":
            add_lora(m, args.layer, args.rank, args.rank)
            m.load_state_dict(torch.load(args.lora), strict=False)
        h = {}
        m.blocks[args.layer].register_forward_hook(lambda mod, i, o, h=h: h.__setitem__("h", o if torch.is_tensor(o) else o[0]))
        models[tag] = (m, h)
    da_dir = "/sfs/gpfs/tardis/project/sds-rise/ethan/Models/DepthAnything/Depth-Anything-V2-Large-hf"
    da = AutoModelForDepthEstimation.from_pretrained(da_dir).to(dev).eval()
    cm = matplotlib.colormaps["turbo"]

    def pca_cloud(img, valid):
        with torch.no_grad():
            x = torch.from_numpy(img).to(dev).permute(2, 0, 1).float().div(127.5).sub(1.0)[None, :, None]
            z0 = (vae.encode(x).latent_dist.mode() - zm) / zs
            g = torch.Generator(device=dev).manual_seed(0)
            zt = 0.7 * z0 + 0.3 * torch.randn(z0.shape, generator=g, device=dev)
            out = {}
            for tag, (m, h) in models.items():
                m(hidden_states=zt.to(torch.bfloat16), timestep=torch.full((1,), 300.0, device=dev),
                  encoder_hidden_states=text, return_dict=False)
                F = token_ln(h["h"][0])
                mu = F[valid].mean(0)
                Vh = torch.linalg.svd((F[valid] - mu).float(), full_matrices=False)[2]
                out[tag] = ((F - mu) @ Vh[:3].t()).cpu().numpy()
            return out

    def da_depth(img):
        with torch.no_grad():
            x = torch.from_numpy(img).to(dev).permute(2, 0, 1).float()[None] / 255.0  # manual preprocessing (no torchvision)
            x = torch.nn.functional.interpolate(x, size=(476, 826), mode="bicubic", align_corners=False)
            x = (x - torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
            disp = da(pixel_values=x).predicted_depth[0]
            disp = torch.nn.functional.interpolate(disp[None, None], size=(480, 832), mode="bilinear")[0, 0].cpu().numpy()
        disp = disp.reshape(30, TP, 52, TP).mean((1, 3))
        return 1.0 / np.maximum(disp - disp.min() + 0.05 * (disp.max() - disp.min()), 1e-6)

    def dmap(d, valid, lo, hi):
        c = (cm(np.clip((np.log(np.maximum(d, 1e-6)) - lo) / (hi - lo + 1e-9), 0, 1))[..., :3] * 255).astype(np.uint8)
        c = c.reshape(30, 52, 3)
        c[~valid.reshape(30, 52)] = 0
        return c

    def frames_for(title, img, panels2d, clouds, nfr=48):
        S = 300
        out = []
        for fi in range(nfr):
            yaw = 0.8 * np.sin(2 * np.pi * fi / nfr)
            canvas = np.zeros((40 + S, 260 * (1 + len(panels2d)) + len(clouds) * S, 3), np.uint8)
            cv2.putText(canvas, title, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            canvas[40 + 60 : 40 + 60 + 150, 0:260] = cv2.resize(img, (260, 150))
            for j, (nm, im) in enumerate(panels2d):
                x0 = 260 * (j + 1)
                canvas[40 + 60 : 40 + 60 + 150, x0 : x0 + 260] = cv2.resize(im, (260, 150), interpolation=cv2.INTER_NEAREST)
                cv2.putText(canvas, nm, (x0 + 4, 40 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            for j, (nm, P, col) in enumerate(clouds):
                c0 = np.median(P, 0)
                Q = (P - c0) / (np.percentile(np.linalg.norm(P - c0, axis=1), 90) + 1e-9)
                im3 = render(Q, np.isfinite(Q).all(1), col, yaw, S=S, elev=np.radians(15), dot=3)
                x0 = 260 * (1 + len(panels2d)) + j * S
                canvas[40 : 40 + S, x0 : x0 + S] = label(im3, nm, None)
            out.append(canvas)
        return out

    stats = {"houses": {"ft": [], "base": []}, "real": {"ft": [], "base": []}}
    frames_h, frames_r = [], []
    test_h = [l.strip() for l in open(f"{HERE}/test_houses.txt") if l.strip()]
    test_h = [h for h in test_h if os.path.exists(os.path.join(PROJ, "data", "hssd_views", h, "cams.json"))][: args.stat_houses]
    for hi_, hname in enumerate(test_h):
        sd_ = os.path.join(PROJ, "data", "hssd_views", hname)
        cams = json.load(open(os.path.join(sd_, "cams.json")))
        K = np.array([[cams["fx"], 0, cams["cx"]], [0, cams["fx"], cams["cy"]], [0, 0, 1.0]])
        depth = np.load(os.path.join(sd_, "depth.npz"))["depth"]
        xyz, valid = token_xyz(depth, cams)
        rgbs = sorted(glob.glob(os.path.join(sd_, "rgb_*.png")))
        for k in range(0, len(rgbs), 4):
            img = cv2.cvtColor(cv2.imread(rgbs[k]), cv2.COLOR_BGR2RGB)
            v = valid[k].reshape(-1)
            Z = pca_cloud(img, torch.from_numpy(v).to(dev))
            gt = xyz[k].reshape(-1, 3)
            for tag in ("ft", "base"):
                Q, err = pnp(Z[tag][v], UV[v], K)
                if Q is None:
                    continue
                sc = depth_scores(Q[:, 2], gt[v, 2])
                s = (Q * gt[v]).sum() / (Q**2).sum()
                sc["shape_r2_scale_only"] = float(1 - ((s * Q - gt[v]) ** 2).sum() / ((gt[v] - gt[v].mean(0)) ** 2).sum())
                sc["reproj_px"] = err
                stats["houses"][tag].append(sc)
                if tag == "ft" and hi_ < 3 and k in (0, 12):
                    col = img.reshape(30, TP, 52, TP, 3).mean((1, 3)).reshape(-1, 3).astype(np.uint8)[v]
                    dfull = np.zeros(1560)
                    dfull[v] = Q[:, 2] * np.median(gt[v, 2]) / np.median(Q[:, 2])
                    lg = np.log(np.maximum(gt[v, 2], 1e-3))
                    lo, hi = np.percentile(lg, 2), np.percentile(lg, 98)
                    frames_h += frames_for(f"unseen house {hname} view {k}: model cloud put in the camera by PnP on the token grid "
                                           f"(no GT); depth AbsRel {sc['absrel']:.2f}, delta1 {sc['delta1']:.2f}",
                                           img, [("model depth (PCA+PnP)", dmap(dfull, v, lo, hi)),
                                                 ("TRUE depth", dmap(gt[:, 2], v, lo, hi))],
                                           [("model: PCA cloud in camera frame", Q, col), ("TRUE xyz", gt[v], col)])
        print(hname, {t: np.nanmean([x["absrel"] for x in stats["houses"][t]]) for t in ("ft", "base")}, flush=True)
    # real photos
    for fpath in sorted(glob.glob(os.path.join(PROJ, "outputs", "feat3d", "feats", "wan21_1.3b", "*", "input.mp4"))):
        cams = json.load(open(os.path.join(os.path.dirname(fpath), "cams.json")))["K"]
        K = np.array([[cams["fx"], 0, cams["cx"]], [0, cams["fy"], cams["cy"]], [0, 0, 1.0]])
        vid = [x.to_ndarray(format="rgb24") for x in av.open(fpath).decode(video=0)]
        for fi in (10, 40, 70):
            img = vid[fi]
            allv = np.ones(1560, bool)
            Z = pca_cloud(img, torch.ones(1560, dtype=torch.bool, device=dev))
            ref = da_depth(img).reshape(-1)
            for tag in ("ft", "base"):
                Q, err = pnp(Z[tag], UV, K)
                if Q is None:
                    continue
                from scipy.stats import spearmanr

                rho = float(spearmanr(Q[:, 2], ref).correlation)
                stats["real"][tag].append(dict(spearman_vs_DA=rho, reproj_px=err))
                if tag == "ft" and fi == 40:
                    col = img.reshape(30, TP, 52, TP, 3).mean((1, 3)).reshape(-1, 3).astype(np.uint8)
                    lo, hi = np.percentile(np.log(ref), 2), np.percentile(np.log(ref), 98)
                    dd = Q[:, 2] * np.median(ref) / np.median(Q[:, 2])
                    rr_, cc_ = np.meshgrid(np.arange(30), np.arange(52), indexing="ij")
                    Pref = np.stack([(UV[:, 0] - K[0, 2]) / K[0, 0] * ref, -(UV[:, 1] - K[1, 2]) / K[1, 1] * ref, ref], 1)
                    frames_r += frames_for(f"real photo {fpath.split('/')[-2]} frame {fi}: model cloud put in the camera by PnP; "
                                           f"Spearman vs Depth-Anything {rho:.2f}",
                                           img, [("model depth (PCA+PnP)", dmap(dd, allv, lo, hi)), ("Depth-Anything-V2 (ref)", dmap(ref, allv, lo, hi))],
                                           [("model: PCA cloud in camera frame", Q, col), ("Depth-Anything cloud (ref)", Pref, col)])
    summ = {}
    for grp in stats:
        for tag in stats[grp]:
            if stats[grp][tag]:
                keys = stats[grp][tag][0].keys()
                summ[f"{grp}_{tag}"] = {k: round(float(np.nanmean([x[k] for x in stats[grp][tag]])), 3) for k in keys}
                summ[f"{grp}_{tag}"]["n"] = len(stats[grp][tag])
    print(json.dumps(summ, indent=1), flush=True)
    json.dump(summ, open(os.path.join(od, "summary.json"), "w"), indent=1)
    write_video(os.path.join(od, "pnp_houses.mp4"), frames_h, 16)
    write_video(os.path.join(od, "pnp_real.mp4"), frames_r, 16)
    for name, fr in (("house", frames_h), ("real", frames_r)):
        for i in range(0, len(fr), 48):
            cv2.imwrite(os.path.join(od, f"{name}_still_{i // 48:02d}.png"), cv2.cvtColor(fr[i + 6], cv2.COLOR_RGB2BGR))
    print("done", od)


if __name__ == "__main__":
    main()
