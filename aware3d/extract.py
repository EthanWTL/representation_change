"""Frozen Wan feature extractor for the 3D/4D study (Gen4U-style read-out: no prompt, no camera input).

video (DL3DV scene zip) -> centre-crop + resize to the model's native size -> Wan VAE encode (mode) -> normalise -> z0
z_s = (1-s) z0 + s eps (fixed seed, same eps for every s) -> ONE DiT forward at timestep s*1000 with the empty-prompt
T5 embedding -> hook block outputs (residual stream) -> save (T', H', W', D) bf16 per kept layer.

Models (diffusers):
  wan21_1.3b  Wan2.1-T2V-1.3B  VAE 4x8x8 (z16),  patch 1x2x2 -> token = 4 frames x 16x16 px, 30 blocks, D=1536, 832x480
  wan22_5b    Wan2.2-TI2V-5B   VAE 4x16x16 (z48), patch 1x2x2 -> token = 4 frames x 32x32 px, 30 blocks, D=3072, 1280x704
Both repos ship the same umT5-XXL encoder (checked tensor by tensor on 2026-11-25), so the cached empty-prompt
embedding outputs/cache/text_empty.pt is valid for both.

Output: outputs/feat3d/feats/<model>/<scene>/
  meta.json               model, grids, crop, frame list, latent->frame map, sigmas, layers, sanity numbers
  feats_s{sigma}.safetensors   "L{i}": (T', H', W', D) bf16 raw block output (no normalisation)
  z0.safetensors          "z0": (T', H', W', 4C) VAE latent on the DiT's own 1x2x2 patch grid (appearance baseline)
  cams.json               DL3DV camera-to-world matrices for the used frames + intrinsics on the model's pixel grid
  input.mp4               the frames exactly as the model saw them
  pca_s{sigma}.mp4        sanity view: input | z0 | L3 L9 L15 L21 L27 L29 (per-video PCA -> RGB)

usage: python scripts/feat3d/extract.py --models wan21_1.3b wan22_5b --scenes 15 27 34 57 109 112
(several models run in ONE process so the GPU is never released in between)
"""
import argparse
import io
import json
import os
import sys
import time
import zipfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from wanfeat import WanFeat, latent_index_of_frame, patchify_latent, pca_fit, token_ln  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(HERE))
MODELS = "/sfs/gpfs/tardis/project/sds-rise/ethan/Models/Wan"
DL3DV = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/DL3DV-960P/1K"
TEXT_CACHE = f"{PROJ}/outputs/cache/text_empty.pt"
OUT_ROOT = f"{PROJ}/outputs/feat3d/feats"

SPECS = {
    "wan21_1.3b": dict(dir=f"{MODELS}/Wan2.1-T2V-1.3B-Diffusers", W=832, H=480, vae_stride=8, fps=16),
    "wan22_5b": dict(dir=f"{MODELS}/Wan2.2-TI2V-5B-Diffusers", W=1280, H=704, vae_stride=16, fps=24),
}
KEEP_LAYERS = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29]
SHOW_LAYERS = [3, 9, 15, 21, 27, 29]


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------
def scene_name(idx):
    names = sorted(os.listdir(DL3DV))
    return names[idx]


def load_dl3dv(idx, start, n, stride):
    """Returns original frames (n, 540, 960, 3) uint8, frame basenames, transforms dict (all frames), scene key."""
    zname = scene_name(idx)
    z = zipfile.ZipFile(f"{DL3DV}/{zname}")
    imgs = sorted(x for x in z.namelist() if "/images_4/" in x and x.lower().endswith((".png", ".jpg", ".jpeg")))
    sel = imgs[start : start + n * stride : stride]
    if len(sel) < n:
        raise ValueError(f"scene {idx}: only {len(sel)} frames from start={start} stride={stride}")
    import cv2

    frames = np.stack([cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read(p), np.uint8), cv2.IMREAD_COLOR),
                                    cv2.COLOR_BGR2RGB) for p in sel])
    tf = json.loads(z.read([x for x in z.namelist() if x.endswith("transforms.json")][0]))
    return frames, [os.path.basename(p) for p in sel], tf, f"{idx:03d}_{zname[:6]}"


def crop_resize(frames, W, H):
    """Centre-crop the source to the target aspect, then resize. Returns frames + the crop box (x0, y0, cw, ch)."""
    import cv2

    h0, w0 = frames.shape[1:3]
    if w0 / h0 > W / H:
        ch, cw = h0, int(round(h0 * W / H))
    else:
        cw, ch = w0, int(round(w0 * H / W))
    x0, y0 = (w0 - cw) // 2, (h0 - ch) // 2
    interp = cv2.INTER_AREA if cw > W else cv2.INTER_CUBIC
    out = np.stack([cv2.resize(f[y0 : y0 + ch, x0 : x0 + cw], (W, H), interpolation=interp) for f in frames])
    return out, (x0, y0, cw, ch)


def cams_for(tf, basenames, src_wh, crop, W, H):
    """DL3DV transforms (nerfstudio c2w, intrinsics given at 3840x2160) -> intrinsics on the model's pixel grid."""
    by_name = {os.path.basename(f["file_path"]): f for f in tf["frames"]}
    k = src_wh[0] / tf["w"]  # 960 / 3840
    x0, y0, cw, ch = crop
    sx, sy = W / cw, H / ch
    K = dict(fx=tf["fl_x"] * k * sx, fy=tf["fl_y"] * k * sy, cx=(tf["cx"] * k - x0) * sx, cy=(tf["cy"] * k - y0) * sy,
             W=W, H=H, convention="continuous pixel coords (pixel i spans [i, i+1)); c2w is nerfstudio/OpenGL")
    frames = []
    for b in basenames:
        f = by_name.get(b)
        frames.append(dict(file=b, c2w=f["transform_matrix"] if f else None))
    return dict(K=K, applied_transform=tf.get("applied_transform"), camera_model=tf.get("camera_model"),
                frames=frames)


# ----------------------------------------------------------------------------------------------
# PCA sanity video
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def pca_rgb(x):
    """x: (T', H', W', D) -> uint8 (T', H', W', 3). Token LayerNorm, per-frame centring, one PCA per video."""
    T, Hh, Ww, D = x.shape
    X = token_ln(x.reshape(T, Hh * Ww, D))
    X = X - X.mean(1, keepdim=True)
    X = X.reshape(-1, D)
    mu, comps, evr = pca_fit(X, k=3)
    P = (X - mu) @ comps
    lo, hi = torch.quantile(P[::7], 0.01, dim=0), torch.quantile(P[::7], 0.99, dim=0)
    rgb = ((P - lo) / (hi - lo + 1e-8)).clamp(0, 1).mul(255).byte()
    return rgb.reshape(T, Hh, Ww, 3).cpu().numpy(), evr.cpu().numpy()


def write_video(path, frames, fps):
    import av

    H, W = frames[0].shape[:2]
    c = av.open(path, "w", options={"movflags": "faststart"})
    s = c.add_stream("libx264", rate=int(round(fps)))
    s.width, s.height, s.pix_fmt = W, H, "yuv420p"
    s.options = {"crf": "20", "preset": "fast", "threads": "1"}
    for f in frames:
        for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()


def render_pca(path, frames, panels, labels, fps, title):
    """frames: (T, H, W, 3) model input; panels: list of (T', H', W', 3) uint8 maps. 2 rows x 4 cols."""
    import cv2

    pw = 416
    ph = int(round(pw * frames.shape[1] / frames.shape[2] / 2)) * 2
    head, lab = 30, 22
    cols, rows = 4, 2
    canvas_h, canvas_w = head + rows * (ph + lab), cols * pw
    out = []
    for f in range(len(frames)):
        k = latent_index_of_frame(f)
        cv = np.zeros((canvas_h, canvas_w, 3), np.uint8)
        cv2.putText(cv, f"{title}   frame {f}  latent {k}", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
        cells = [cv2.resize(frames[f], (pw, ph), interpolation=cv2.INTER_AREA)]
        cells += [cv2.resize(p[k], (pw, ph), interpolation=cv2.INTER_NEAREST) for p in panels]
        for i, (img, name) in enumerate(zip(cells, labels)):
            r, c = divmod(i, cols)
            y, x = head + r * (ph + lab), c * pw
            cv2.putText(cv, name, (x + 6, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            cv[y + lab : y + lab + ph, x : x + pw] = img
        out.append(cv)
    write_video(path, out, fps)


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", choices=list(SPECS), nargs="+", required=True)
    ap.add_argument("--scenes", type=int, nargs="+", required=True, help="indices into sorted DL3DV-960P/1K zips")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=81, help="4k+1 frames")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 0.3, 0.6])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    assert (args.n - 1) % 4 == 0
    torch.set_num_threads(1)
    from safetensors.torch import save_file

    for model in args.models:
        run_model(model, args, save_file)


def run_model(model, args, save_file):
    spec = SPECS[model]
    t0 = time.time()
    wf = WanFeat(model_dir=spec["dir"], text_cache=TEXT_CACHE)
    nz = int((wf.text.float().abs().sum(-1) > 0).sum())
    assert wf.text.shape == (1, 512, 4096) and nz == 1, f"text cache is not the empty prompt ({wf.text.shape}, {nz})"
    print(f"[{model}] loaded in {time.time() - t0:.0f}s, {wf.n_layers} blocks", flush=True)

    for idx in args.scenes:
        t1 = time.time()
        src, names, tf, key = load_dl3dv(idx, args.start, args.n, args.stride)
        frames, crop = crop_resize(src, spec["W"], spec["H"])
        od = f"{OUT_ROOT}/{model}/{key}"
        os.makedirs(od, exist_ok=True)
        z0 = wf.encode_video(frames)
        _, C, Tl, Hl, Wl = z0.shape
        Tp, Hp, Wp = Tl, Hl // 2, Wl // 2
        save_file({"z0": patchify_latent(z0).to(torch.bfloat16).contiguous().cpu()}, f"{od}/z0.safetensors")
        z0_rgb, _ = pca_rgb(patchify_latent(z0).float())
        meta = dict(
            model=model, model_dir=spec["dir"], scene_zip=scene_name(idx), scene_key=key,
            src_size=[int(src.shape[2]), int(src.shape[1])], crop_xywh=list(map(int, crop)),
            input_size=[spec["W"], spec["H"]], n_frames=args.n, start=args.start, stride=args.stride, frames=names,
            token_px=spec["vae_stride"] * 2, token_frames=4, grid=[Tp, Hp, Wp], latent_channels=int(C),
            latent_to_frames={str(k): ([0] if k == 0 else list(range(4 * k - 3, 4 * k + 1))) for k in range(Tp)},
            sigmas=args.sigmas, seed=args.seed, layers=KEEP_LAYERS, prompt="", dim=None, sanity={},
            note="feats are raw block outputs (residual stream), token order (T', H', W'); no LN / centring applied",
        )
        with open(f"{od}/cams.json", "w") as fh:
            json.dump(cams_for(tf, names, (src.shape[2], src.shape[1]), crop, spec["W"], spec["H"]), fh)
        if not args.no_video:
            write_video(f"{od}/input.mp4", frames, spec["fps"])
        for s in args.sigmas:
            feats, zt, eps, out = wf.forward_feats(z0, s, seed=args.seed, layers=KEEP_LAYERS)
            v = (eps - z0).float()
            cos = torch.nn.functional.cosine_similarity(out.float().flatten(), v.flatten(), dim=0).item()
            meta["sanity"][f"{s}"] = dict(v_cos=round(cos, 4))
            meta["dim"] = int(feats[KEEP_LAYERS[0]].shape[-1])
            save_file({f"L{i}": feats[i].to(torch.bfloat16).contiguous().cpu() for i in KEEP_LAYERS},
                      f"{od}/feats_s{s}.safetensors")
            if not args.no_video:
                panels, evrs = [z0_rgb], {}
                for i in SHOW_LAYERS:
                    rgb, evr = pca_rgb(feats[i].float())
                    panels.append(rgb)
                    evrs[f"L{i}"] = [round(float(e), 4) for e in evr]
                meta["sanity"][f"{s}"]["pca_evr_top3"] = evrs
                render_pca(f"{od}/pca_s{s}.mp4", frames, panels, ["input", "z0 VAE"] + [f"L{i}" for i in SHOW_LAYERS],
                           spec["fps"], f"{model}  {key}  sigma={s}")
            del feats, zt, eps, out
            torch.cuda.empty_cache()
            print(f"  {key} sigma={s} v_cos={cos:.3f}", flush=True)
        with open(f"{od}/meta.json", "w") as fh:
            json.dump(meta, fh, indent=1)
        print(f"[{model}] {key} grid {Tp}x{Hp}x{Wp} done in {time.time() - t1:.0f}s -> {od}", flush=True)
    del wf
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
