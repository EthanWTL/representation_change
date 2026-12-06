"""Cache training data for "PCA top-3 = xyz": VAE latents of single views + per-token camera-space 3D coordinates.

Per view (832x480, T = 1 frame):
  - latent: Wan2.1 VAE encode (mode), normalised with latents_mean/std -> (16, 1, 60, 104) float16.
  - token 3D: the token grid is 30x52 (16 px). Per token, depth = median camera-z depth over its 16x16 patch;
    valid if >= 90% of the patch has depth.
    The 3D point uses the patch centre:
      x = (u - cx) / fx * d   (right)
      y = -(v - cy) / fx * d  (up)
      z = d                   (forward, metres)
Writes <views>/<scene>/train3d.npz: lat (n,16,1,60,104) f16, xyz (n,30,52,3) f32, valid (n,30,52) bool.

usage: CUDA_VISIBLE_DEVICES=.. python scripts/feat3d/prep3d.py --data data/hssd_views
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
MODEL = "/sfs/gpfs/tardis/project/sds-rise/ethan/Models/Wan/Wan2.1-T2V-1.3B-Diffusers"
TP = 16


def token_xyz(depth, cams):
    n, H, W = depth.shape
    d = depth.astype(np.float32).reshape(n, H // TP, TP, W // TP, TP).transpose(0, 1, 3, 2, 4).reshape(n, H // TP, W // TP, -1)
    valid = (d > 0).mean(-1) >= 0.9
    med = np.nanmedian(np.where(d > 0, d, np.nan), -1)
    med = np.nan_to_num(med, nan=0.0)
    rr, cc = np.meshgrid(np.arange(H // TP), np.arange(W // TP), indexing="ij")
    u, v = (cc + 0.5) * TP, (rr + 0.5) * TP
    x = (u - cams["cx"]) / cams["fx"] * med
    y = -(v - cams["cy"]) / cams["fx"] * med
    return np.stack([x, y, med], -1).astype(np.float32), valid & (med > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    import cv2
    from diffusers import AutoencoderKLWan

    dev = torch.device("cuda")
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    zm = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
    zs = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    done = 0
    for cj in sorted(glob.glob(os.path.join(args.data, "*", "cams.json"))):
        sd = os.path.dirname(cj)
        out = os.path.join(sd, "train3d.npz")
        if os.path.exists(out):
            continue
        cams = json.load(open(cj))
        depth = np.load(os.path.join(sd, "depth.npz"))["depth"]
        imgs = sorted(glob.glob(os.path.join(sd, "rgb_*.png")))
        if len(imgs) != len(depth) or len(imgs) == 0:
            print("skip", sd, len(imgs), len(depth))
            continue
        lats = []
        with torch.no_grad():
            for p in imgs:
                im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
                x = torch.from_numpy(im).to(dev).permute(2, 0, 1).float().div(127.5).sub(1.0)[None, :, None]
                z = vae.encode(x).latent_dist.mode()
                lats.append(((z - zm) / zs)[0].half().cpu().numpy())
        xyz, valid = token_xyz(depth, cams)
        np.savez(out, lat=np.stack(lats), xyz=xyz, valid=valid)
        done += 1
        print(f"{os.path.basename(sd)}: {len(imgs)} views, valid tokens {valid.mean():.2f}", flush=True)
    print("done", done)


if __name__ == "__main__":
    main()
