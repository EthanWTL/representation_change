"""Extract Wan2.2-5B block features (all 30 blocks x several noise levels) and PCA them.

Two PCA flavours, both on per-token-LayerNorm'd residual-stream features, fit on latent frames >= 1
(latent frame 0 is the VAE's separately-encoded first image and would otherwise eat a component):
  * per-video PCA (DINO-style): basis fit on the tokens of that video only
  * shared PCA (Gen4U-style):   basis fit on all tokens of all selected videos of the dataset (streaming covariance),
                                so colours mean the same thing across videos.
Baseline: PCA of the clean VAE latent z0 on the same 1x2x2 token grid (pure appearance, no DiT).

Outputs per video in outputs/<ds>/<vid>/ :
  meta.json, pca_video.npz (keys s{sigma}_L{l}, z0, *_evr), pca_shared.npz (keys s{sigma}_L{l})
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wanfeat import StreamCov, WanFeat, load_clevrer, load_ssv2, patchify_latent, pca_fit, token_ln  # noqa: E402

OUT = "/sfs/gpfs/tardis/project/sds-rise/ethan/interaction_aware/outputs"


def vid_list(ds):
    sel = json.load(open(f"{OUT}/selection_{ds}.json"))
    if ds == "clevrer":
        return [(str(s["idx"]), s) for s in sel]
    return [(str(s["id"]), s) for s in sel]


def load(ds, key):
    return load_clevrer(int(key)) if ds == "clevrer" else load_ssv2(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["clevrer", "ssv2"])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 0.3, 0.6, 0.9])
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--center", default="frame", choices=["none", "frame"],
                    help="frame: subtract each latent frame's mean token before PCA (removes frame-global offsets, e.g. the "
                         "VAE warm-up parity artifact in latent frames 1..7)")
    args = ap.parse_args()

    def prep(X):  # X: (T, N, D) float32
        return X - X.mean(1, keepdim=True) if args.center == "frame" else X
    torch.backends.cuda.matmul.allow_tf32 = False

    wf = WanFeat(device="cuda", text_cache=f"{OUT}/cache/text_empty.pt")
    L = wf.n_layers
    vids = vid_list(args.ds)
    stats = {(s, l): StreamCov(3072, wf.device) for s in args.sigmas for l in range(L)}

    # ---------------- pass 1: per-video PCA + accumulate shared covariance ----------------
    for n, (key, sel) in enumerate(vids):
        t0 = time.time()
        vdir = f"{OUT}/{args.ds}/{key}"
        os.makedirs(vdir, exist_ok=True)
        frames, _, fps = load(args.ds, key)
        z0 = wf.encode_video(frames)
        torch.save(z0.cpu(), f"{vdir}/z0.pt")  # fp32 so pass 2 sees exactly the same input
        T, Hp, Wp = z0.shape[2], z0.shape[3] // 2, z0.shape[4] // 2
        meta = dict(key=key, ds=args.ds, fps=fps, n_frames=int(len(frames)), H=int(frames.shape[1]),
                    W=int(frames.shape[2]), grid=[T, Hp, Wp], sigmas=args.sigmas, k=args.k, seed=args.seed,
                    selection=sel, center=args.center,
                    feature="block output (residual stream), per-token LayerNorm, "
                            f"{'per-frame mean removed, ' if args.center == 'frame' else ''}PCA fit on latent frames>=1")
        json.dump(meta, open(f"{vdir}/meta.json", "w"), indent=1)

        out = {}
        zp = prep(patchify_latent(z0.float()).reshape(T, Hp * Wp, -1)).view(T, Hp, Wp, -1)  # (T, Hp, Wp, 192)
        mu, comps, evr = pca_fit(zp[1:].reshape(-1, zp.shape[-1]), args.k)
        out["z0"] = ((zp.reshape(-1, zp.shape[-1]) - mu) @ comps).view(T, Hp, Wp, -1).half().cpu().numpy()
        out["z0_evr"] = evr.cpu().numpy()
        for s in args.sigmas:
            feats, *_ = wf.forward_feats(z0, s, seed=args.seed)
            for l in range(L):
                X = prep(token_ln(feats[l]).view(T, Hp * Wp, -1))
                Xfit = X[1:].reshape(-1, X.shape[-1])
                mu, comps, evr = pca_fit(Xfit, args.k)
                out[f"s{s}_L{l}"] = ((X.reshape(-1, X.shape[-1]) - mu) @ comps).view(T, Hp, Wp, -1).half().cpu().numpy()
                out[f"s{s}_L{l}_evr"] = evr.cpu().numpy()
                stats[(s, l)].update(Xfit)
            del feats
        np.savez_compressed(f"{vdir}/pca_video.npz", **out)
        print(f"[pass1 {n + 1}/{len(vids)}] {key} grid {T}x{Hp}x{Wp} {time.time() - t0:.1f}s", flush=True)  

    # ---------------- shared bases ----------------
    bases = {}
    for (s, l), st in stats.items():
        mu, comps, evr = st.basis(args.k)
        bases[(s, l)] = (mu, comps)
        stats[(s, l)] = None
    torch.save({f"s{s}_L{l}": (mu.cpu(), c.cpu()) for (s, l), (mu, c) in bases.items()}, f"{OUT}/{args.ds}/shared_basis.pt")
    del stats
    torch.cuda.empty_cache()

    # ---------------- pass 2: project onto shared bases ----------------
    for n, (key, sel) in enumerate(vids):
        t0 = time.time()
        vdir = f"{OUT}/{args.ds}/{key}"
        z0 = torch.load(f"{vdir}/z0.pt").to(wf.device).float()
        T, Hp, Wp = z0.shape[2], z0.shape[3] // 2, z0.shape[4] // 2
        out = {}
        for s in args.sigmas:
            feats, *_ = wf.forward_feats(z0, s, seed=args.seed)
            for l in range(L):
                mu, comps = bases[(s, l)]
                X = prep(token_ln(feats[l]).view(T, Hp * Wp, -1)).reshape(-1, 3072)
                out[f"s{s}_L{l}"] = ((X - mu) @ comps).view(T, Hp, Wp, -1).half().cpu().numpy()
            del feats
        np.savez_compressed(f"{vdir}/pca_shared.npz", **out)
        print(f"[pass2 {n + 1}/{len(vids)}] {key} {time.time() - t0:.1f}s", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
