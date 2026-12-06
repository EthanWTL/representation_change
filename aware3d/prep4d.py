"""Cache phase-2 (video) training data: Wan2.1 VAE latents of 33-frame clips + per-token 3D in the FIRST frame's camera.

--synthetic DIR (data/hssd_clips/<scene>/c<k>, from hssd_clips.py):
  latent: VAE encode (mode) of the 33 frames, normalised -> (16, 9, 60, 104) float16.
  token 3D, per frame f and 16x16 patch: median camera-z depth, valid if >= 90% of the patch has depth. The patch
    centre is lifted with that depth into frame f's camera, moved to the world with c2w_f and into frame 0's camera
    with c2w_0^-1. Convention as in prep3d: x right, y up, z forward, metres.
    Latent frame 0 = frame 0; latent frame k >= 1 = mean over frames 4k-3..4k, valid if all four are valid.
  token object id (for evaluation): over the latent frame's pixels (1 or 4 frames), the most common non-zero id
    (movers 1, 2, flyer 3) if it covers >= 50% of them; -1 if some id covers 25-50% (mixed); else 0 (static).
  Writes <clip>/train4d.npz: lat, xyz (9,30,52,3) f32, valid (9,30,52) bool, oid (9,30,52) int8.

--real N: real clips for the output-preservation term only (no labels): N DL3DV-960P scenes (zips 200.., images_4,
  33 consecutive frames from the middle) + N/2 SSv2 videos (first 33 frames, 12 fps); every frame centre-cropped to
  832:480 and resized to 832x480. Writes data/real_lat/real_clips.npz: lat (n,16,9,60,104) f16, src (n,) str.

usage: CUDA_VISIBLE_DEVICES=.. python scripts/feat3d/prep4d.py --synthetic data/hssd_clips
       CUDA_VISIBLE_DEVICES=.. python scripts/feat3d/prep4d.py --real 300
"""
import argparse
import glob
import io
import json
import os
import sys
import zipfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
MODEL = "/sfs/gpfs/tardis/project/sds-rise/ethan/Models/Wan/Wan2.1-T2V-1.3B-Diffusers"
DL3DV = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/DL3DV-960P/1K"
SSV2 = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/SSv2/20bn-something-something-v2"
TP = 16


def latent_groups(T):
    """frames covered by each latent frame of a causal Wan VAE clip of T = 4n+1 frames"""
    return [[0]] + [list(range(4 * k - 3, 4 * k + 1)) for k in range(1, (T - 1) // 4 + 1)]


def clip_xyz(depth, idx, cams):
    """depth (T,H,W) f16, idx (T,H,W) u8 -> xyz (K,30,52,3) in frame-0 camera, valid (K,30,52), oid (K,30,52)"""
    T, H, W = depth.shape
    h, w = H // TP, W // TP
    d = depth.astype(np.float32).reshape(T, h, TP, w, TP).transpose(0, 1, 3, 2, 4).reshape(T, h, w, -1)
    valid = (d > 0).mean(-1) >= 0.9
    med = np.nan_to_num(np.nanmedian(np.where(d > 0, d, np.nan), -1), nan=0.0)
    valid &= med > 0
    rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    u, v = (cc + 0.5) * TP, (rr + 0.5) * TP
    pc = np.stack([(u - cams["cx"]) / cams["fx"] * med, -(v - cams["cy"]) / cams["fx"] * med, -med, np.ones_like(med)], -1)  # OpenGL
    c2w = np.array(cams["c2w"], np.float64)
    w2c0 = np.linalg.inv(c2w[0])
    q = np.einsum("tij,tabj->tabi", w2c0[None] @ c2w, pc)[..., :3]
    q[..., 2] *= -1  # -> z forward
    groups = latent_groups(T)
    K = len(groups)
    xyz = np.zeros((K, h, w, 3), np.float32)
    val = np.zeros((K, h, w), bool)
    oid = np.zeros((K, h, w), np.int8)
    ip = idx.reshape(T, h, TP, w, TP).transpose(0, 1, 3, 2, 4).reshape(T, h, w, -1)
    for k, g in enumerate(groups):
        val[k] = valid[g].all(0)
        xyz[k] = q[g].mean(0)
        pix = ip[g].transpose(1, 2, 0, 3).reshape(h, w, -1)
        best = np.zeros((h, w), np.float32)
        for i in (1, 2, 3):
            fr = (pix == i).mean(-1)
            oid[k][fr >= 0.5] = i
            best = np.maximum(best, fr)
        oid[k][(best >= 0.25) & (best < 0.5)] = -1
    return xyz, val, oid


def crop_resize(im):
    import cv2

    h, w = im.shape[:2]
    if w / h >= 832 / 480:
        cw = int(round(h * 832 / 480))
        im = im[:, (w - cw) // 2 : (w - cw) // 2 + cw]
    else:
        ch = int(round(w * 480 / 832))
        im = im[(h - ch) // 2 : (h - ch) // 2 + ch]
    return cv2.resize(im, (832, 480), interpolation=cv2.INTER_AREA if im.shape[0] > 480 else cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default="")
    ap.add_argument("--real", type=int, default=0)
    args = ap.parse_args()
    import cv2
    from diffusers import AutoencoderKLWan

    torch.set_num_threads(1 if "SLURM_JOB_ID" not in os.environ else 8)
    dev = torch.device("cuda")
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    zm = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
    zs = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)

    @torch.no_grad()
    def encode(frames):  # list of (480,832,3) uint8 RGB
        x = torch.from_numpy(np.stack(frames)).to(dev).permute(3, 0, 1, 2).float().div(127.5).sub(1.0)[None]
        return ((vae.encode(x).latent_dist.mode() - zm) / zs)[0].half().cpu().numpy()

    if args.synthetic:
        done = 0
        for cj in sorted(glob.glob(os.path.join(args.synthetic, "*", "c*", "cams.json"))):
            cd = os.path.dirname(cj)
            out = os.path.join(cd, "train4d.npz")
            if os.path.exists(out):
                continue
            cams = json.load(open(cj))
            depth = np.load(os.path.join(cd, "depth.npz"))["depth"]
            idx = np.load(os.path.join(cd, "idx.npz"))["idx"]
            imgs = sorted(glob.glob(os.path.join(cd, "rgb_*.png")))
            if len(imgs) != len(depth) or (len(imgs) - 1) % 4:
                print("skip", cd, len(imgs), len(depth))
                continue
            lat = encode([cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in imgs])
            xyz, val, oid = clip_xyz(depth, idx, cams)
            np.savez(out, lat=lat, xyz=xyz, valid=val, oid=oid)
            done += 1
            print(f"{cd}: valid {val.mean():.2f}, mover tokens {(oid > 0).sum(axis=(1, 2)).tolist()}", flush=True)
        print("synthetic done", done)

    if args.real:
        import av

        lats, src = [], []
        for zname in sorted(os.listdir(DL3DV))[200 : 200 + args.real]:
            z = zipfile.ZipFile(os.path.join(DL3DV, zname))
            imgs = sorted(x for x in z.namelist() if "/images_4/" in x and x.lower().endswith((".png", ".jpg")))
            if len(imgs) < 33:
                continue
            s0 = (len(imgs) - 33) // 2
            fr = [crop_resize(cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read(p), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
                  for p in imgs[s0 : s0 + 33]]
            lats.append(encode(fr))
            src.append("dl3dv/" + zname)
            if len(lats) % 25 == 0:
                print("dl3dv", len(lats), flush=True)
        rng = np.random.default_rng(0)
        vids = sorted(os.listdir(SSV2))
        n_ss = 0
        for i in rng.permutation(len(vids)):
            if n_ss >= args.real // 2:
                break
            try:
                fr = []
                with av.open(os.path.join(SSV2, vids[i])) as c:
                    for f in c.decode(video=0):
                        fr.append(crop_resize(f.to_ndarray(format="rgb24")))
                        if len(fr) == 33:
                            break
            except Exception as e:  # noqa: BLE001
                print("ssv2 skip", vids[i], e)
                continue
            if len(fr) < 33:
                continue
            lats.append(encode(fr))
            src.append("ssv2/" + vids[i])
            n_ss += 1
            if n_ss % 25 == 0:
                print("ssv2", n_ss, flush=True)
        od = os.path.join(PROJ, "data", "real_lat")
        os.makedirs(od, exist_ok=True)
        np.savez(os.path.join(od, "real_clips.npz"), lat=np.stack(lats), src=np.array(src))
        print("real saved", len(lats))


if __name__ == "__main__":
    main()
