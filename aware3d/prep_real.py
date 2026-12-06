"""Real photos for the output-preservation term: DL3DV-960P frames -> Wan2.1 VAE latents (no depth needed).

Sampling: zips 200..200+scenes of DL3DV-960P/1K (sorted; the eval scenes are among the first 120), --per frames each, spread evenly over the scene.
Each frame is centre-cropped to 832:480 and resized to 832x480, encoded as a 1-frame video, and normalised.
Writes data/real_lat/dl3dv_lat.npz with lat (n,16,1,60,104) float16.

usage: CUDA_VISIBLE_DEVICES=.. python scripts/feat3d/prep_real.py --scenes 200 --per 10
"""
import argparse
import io
import os
import sys
import zipfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
MODEL = "/sfs/gpfs/tardis/project/sds-rise/ethan/Models/Wan/Wan2.1-T2V-1.3B-Diffusers"
DL3DV = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/DL3DV-960P/1K"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--per", type=int, default=10)
    args = ap.parse_args()
    import cv2
    from diffusers import AutoencoderKLWan

    dev = torch.device("cuda")
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    zm = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
    zs = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    lats = []
    for zname in sorted(os.listdir(DL3DV))[200 : 200 + args.scenes]:  # skip the first 200 (our eval scenes live there)
        z = zipfile.ZipFile(os.path.join(DL3DV, zname))
        imgs = sorted(x for x in z.namelist() if "/images_4/" in x and x.lower().endswith((".png", ".jpg")))
        for p in [imgs[int(i)] for i in np.linspace(0, len(imgs) - 1, args.per).round()]:
            im = cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read(p), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            h, w = im.shape[:2]
            cw = int(round(h * 832 / 480))
            x0 = (w - cw) // 2
            im = cv2.resize(im[:, x0 : x0 + cw], (832, 480), interpolation=cv2.INTER_AREA)
            with torch.no_grad():
                x = torch.from_numpy(im).to(dev).permute(2, 0, 1).float().div(127.5).sub(1.0)[None, :, None]
                lats.append((((vae.encode(x).latent_dist.mode()) - zm) / zs)[0].half().cpu().numpy())
        print(zname[:8], len(lats), flush=True)
    od = os.path.join(PROJ, "data", "real_lat")
    os.makedirs(od, exist_ok=True)
    np.savez(os.path.join(od, "dl3dv_lat.npz"), lat=np.stack(lats))
    print("saved", len(lats))


if __name__ == "__main__":
    main()
