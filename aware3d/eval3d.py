"""Before / after the 3D fine-tune, on images the model never saw: is the PCA top-3 of the layer-L token features the
3D layout?

Read-out as everywhere: 1-frame video, sigma = 0.3 (fixed noise), empty prompt, block-L output, token LayerNorm,
then PCA over the image's tokens; the top-3 scores are xyz.

heldout_houses.mp4: unseen HSSD houses, which have GT depth. Panels:
  - input;
  - fine-tuned PCA RGB (Gen4U);
  - BASE, PCA top-3 as xyz;
  - FINE-TUNED, PCA top-3 as xyz;
  - TRUE camera xyz.
  The two PCA clouds are turned into the camera's orientation by ONE rotation + uniform scale (similarity
  Procrustes to the true xyz). Their shape is not changed. All three 3D panels share the view and orbit together.
real_photos.mp4: real DL3DV photos, which have no GT. Panels: input, fine-tuned PCA RGB, raw BASE / FINE-TUNED PCA
  top-3 as xyz (own PCA axes, no alignment).
Points are coloured with the image RGB of each token. R^2 = similarity-Procrustes fit of PCA top-3 to the true xyz.

usage: CUDA_VISIBLE_DEVICES=.. python scripts/feat3d/eval3d.py --lora outputs/feat3d/train3d/run1/lora_1000.pt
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


def pca3(F, m):
    mu = F[m].mean(0)
    U, S, Vh = torch.linalg.svd((F[m] - mu).float(), full_matrices=False)
    return ((F - mu) @ Vh[:3].t()).cpu().numpy()


def align(Z, Y):
    """similarity Procrustes Z -> Y; returns the aligned Z and R^2."""
    mz, my = Z.mean(0), Y.mean(0)
    u, s, vt = np.linalg.svd((Z - mz).T @ (Y - my))
    sc = s.sum() / ((Z - mz) ** 2).sum()
    A = sc * (Z - mz) @ (u @ vt) + my
    return A, float(1 - ((A - Y) ** 2).sum() / ((Y - my) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--houses", type=int, default=3)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import av
    import cv2
    from diffusers import AutoencoderKLWan, WanTransformer3DModel
    from extract import write_video
    from feat_graph import label, render
    from prep3d import MODEL, token_xyz
    from train3d import TEXT_CACHE, add_lora, token_ln

    dev = torch.device("cuda")
    od = args.out or os.path.join(os.path.dirname(args.lora), "eval_" + os.path.basename(args.lora)[:-3])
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

    def feats(img):
        with torch.no_grad():
            x = torch.from_numpy(img).to(dev).permute(2, 0, 1).float().div(127.5).sub(1.0)[None, :, None]
            z0 = (vae.encode(x).latent_dist.mode() - zm) / zs
            g = torch.Generator(device=dev).manual_seed(0)
            zt = 0.7 * z0 + 0.3 * torch.randn(z0.shape, generator=g, device=dev)
            out = {}
            for tag, (m, h) in models.items():
                m(hidden_states=zt.to(torch.bfloat16), timestep=torch.full((1,), 300.0, device=dev),
                  encoder_hidden_states=text, return_dict=False)
                out[tag] = token_ln(h["h"][0])
            return out

    def pca_rgb(Z):
        lo, hi = np.percentile(Z, 2, axis=0), np.percentile(Z, 98, axis=0)
        return (np.clip((Z - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8).reshape(30, 52, 3)

    def compose(title, img, prgb, clouds, nfr=72):
        S = 320
        frames = []
        for fi in range(nfr):
            yaw = 2 * np.pi * fi / nfr
            canvas = np.zeros((40 + S, 300 + len(clouds) * S, 3), np.uint8)
            cv2.putText(canvas, title, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
            canvas[40:213, 0:300] = cv2.resize(img, (300, 173))
            canvas[40 + 180 : 40 + 180 + 140, 25:275] = cv2.resize(prgb, (250, 140), interpolation=cv2.INTER_NEAREST)
            cv2.putText(canvas, "fine-tuned PCA RGB", (6, 40 + 176), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            ref = clouds[-1][1]
            c0 = np.median(ref, 0)
            rad = np.percentile(np.linalg.norm(ref - c0, axis=1), 90) + 1e-9
            for j, (nm, P, col, own) in enumerate(clouds):
                if own:  # raw PCA panel: its own centre and scale
                    cc = np.median(P, 0)
                    Q = (P - cc) / (np.percentile(np.linalg.norm(P - cc, axis=1), 90) + 1e-9)
                else:
                    Q = (P - c0) / rad
                im = render(Q, np.isfinite(Q).all(1), col, yaw, S=S, elev=np.radians(18), dot=3)
                canvas[40 : 40 + S, 300 + j * S : 300 + (j + 1) * S] = label(im, nm, None)
            frames.append(canvas)
        return frames

    # held-out houses
    test_h = [l.strip() for l in open(f"{HERE}/test_houses.txt") if l.strip()]
    test_h = [h for h in test_h if os.path.exists(os.path.join(PROJ, "data", "hssd_views", h, "cams.json"))]
    res, frames_h = [], []
    for hname in test_h[:: max(1, len(test_h) // args.houses)][: args.houses]:
        sd_ = os.path.join(PROJ, "data", "hssd_views", hname)
        cams = json.load(open(os.path.join(sd_, "cams.json")))
        depth = np.load(os.path.join(sd_, "depth.npz"))["depth"]
        xyz, valid = token_xyz(depth, cams)
        rgbs = sorted(glob.glob(os.path.join(sd_, "rgb_*.png")))
        for k in np.linspace(0, len(depth) - 1, args.views).round().astype(int):
            img = cv2.cvtColor(cv2.imread(rgbs[k]), cv2.COLOR_BGR2RGB)
            f = feats(img)
            v = valid[k].reshape(-1)
            mask = torch.from_numpy(v).to(dev)
            Y = xyz[k].reshape(-1, 3)[v]
            col = img.reshape(30, TP, 52, TP, 3).mean((1, 3)).reshape(-1, 3).astype(np.uint8)[v]
            Zb, Zf = pca3(f["base"], mask), pca3(f["ft"], mask)
            Ab, r2b = align(Zb[v], Y)
            Af, r2f = align(Zf[v], Y)
            rec = dict(name=f"{hname}_v{k}", r2_base=round(r2b, 3), r2_ft=round(r2f, 3))
            res.append(rec)
            print(rec, flush=True)
            frames_h += compose(f"unseen house {hname} view {k}:  PCA top-3 vs true xyz  R2 base {r2b:.2f} -> fine-tuned {r2f:.2f}",
                                img, pca_rgb(Zf), [(f"BASE: PCA top-3 (R2 {r2b:.2f})", Ab, col, False),
                                                   (f"FINE-TUNED: PCA top-3 (R2 {r2f:.2f})", Af, col, False),
                                                   ("TRUE xyz", Y, col, False)])
    write_video(os.path.join(od, "heldout_houses.mp4"), frames_h, 24)
    for i in range(0, len(frames_h), 72):
        cv2.imwrite(os.path.join(od, f"house_still_{i // 72:02d}.png"), cv2.cvtColor(frames_h[i + 8], cv2.COLOR_RGB2BGR))

    # real photos (no GT)
    frames_r = []
    for fpath in sorted(glob.glob(os.path.join(PROJ, "outputs", "feat3d", "feats", "wan21_1.3b", "*", "input.mp4")))[:4]:
        img = [x.to_ndarray(format="rgb24") for i, x in enumerate(av.open(fpath).decode(video=0)) if i == 40][0]
        f = feats(img)
        allm = torch.ones(1560, dtype=torch.bool, device=dev)
        col = img.reshape(30, TP, 52, TP, 3).mean((1, 3)).reshape(-1, 3).astype(np.uint8)
        Zb, Zf = pca3(f["base"], allm), pca3(f["ft"], allm)
        frames_r += compose(f"real photo (DL3DV {fpath.split('/')[-2]}), no GT: raw PCA top-3 as xyz, own axes",
                            img, pca_rgb(Zf), [("BASE: PCA top-3", Zb, col, True), ("FINE-TUNED: PCA top-3", Zf, col, True)])
    write_video(os.path.join(od, "real_photos.mp4"), frames_r, 24)
    for i in range(0, len(frames_r), 72):
        cv2.imwrite(os.path.join(od, f"real_still_{i // 72:02d}.png"), cv2.cvtColor(frames_r[i + 8], cv2.COLOR_RGB2BGR))
    json.dump(res, open(os.path.join(od, "results.json"), "w"), indent=1)
    print("done", od)


if __name__ == "__main__":
    main()
