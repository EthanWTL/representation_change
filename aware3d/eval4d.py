"""Phase-2 evaluation: does ONE PCA of a whole clip place every token in ONE 3D frame (the first camera), so that
the room stands still while the camera moves and the moving objects move?

Models (one network, LoRA weights swapped): base | phase 1 (stills only, train3d run2) | phase 2 (clips, train4d).
Read-out as in training: 33-frame clip -> 9 latent frames x 30x52 tokens, sigma 0.3 with fixed noise, empty prompt,
block-L output, token LayerNorm, ONE PCA over all tokens of the clip; the top-3 scores are xyz.

A. Held-out HSSD clips (scripts/feat3d/test_houses.txt; GT from the renderer):
   - clip R^2: similarity Procrustes (one rotation/reflection + scale + shift for the whole clip) of PCA top-3 to the
     true xyz in the first camera; per-latent-frame R^2 under that same transform;
   - movers (sliding furniture, thrown ball): token centroid per latent frame under that transform -> error (m) and
     displacement R^2 (motion since the first latent frame where the object is seen);
   - label-free camera test: PnP of latent frame 0's tokens against the pixel grid puts the cloud in camera-0 axes
     (no GT). Then PnP of latent frame k's tokens against its own pixels gives camera k's pose in that cloud. Compare
     its rotation with the true camera-0 -> camera-k rotation. If the cloud were glued to the camera (per-frame
     camera coordinates), PnP would return no rotation: that "camera-locked" error = the true rotation angle.
B. Real DL3DV clips (frames 1-33 of the 6 extracted scenes; COLMAP poses): the same label-free camera test.
C. DexYCB (static camera; a hand lifts an object; the dataset's target mask): the target's token centroid in the
   label-free cloud over time, vs the object's true displacement (pose.npz), as the correlation of |displacement|.
Videos (H.264): 4D point clouds seen from a fixed viewpoint behind and above camera 0. One latent frame at a time,
  tokens coloured with the image; moving objects in solid colour (red, green; ball cyan) with their centroid trails.
  HSSD: input | phase 1 | phase 2 | TRUE, the PCA clouds placed by the one GT similarity transform per clip.
  Real: input | phase 1 | phase 2, placed label-free (PnP on frame 0, then scaled to median depth 3 m).

usage: CUDA_VISIBLE_DEVICES=.. python scripts/feat3d/eval4d.py --p2 outputs/feat3d/train4d/run3/lora_1500.pt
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
TP, GH, GW = 16, 30, 52
rr_, cc_ = np.meshgrid(np.arange(GH), np.arange(GW), indexing="ij")
UV = np.stack([(cc_ + 0.5) * TP, (rr_ + 0.5) * TP], -1).reshape(-1, 2).astype(np.float64)
CV = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL <-> OpenCV camera axes
MOVER_COL = {1: (255, 60, 60), 2: (60, 255, 60), 3: (60, 230, 255)}
BGC = np.array([18, 18, 24], np.float32)


def frame_of_latent(k):
    return 0 if k == 0 else 4 * k - 1


def latent_of_frame(f):
    return 0 if f == 0 else (f + 3) // 4


def sim_fit(Z, Y):
    """similarity transform (rotation or reflection) Z -> Y; returns a function and R^2"""
    mz, my = Z.mean(0), Y.mean(0)
    u, s, vt = np.linalg.svd((Z - mz).T @ (Y - my))
    R = u @ vt
    sc = s.sum() / ((Z - mz) ** 2).sum()
    f = lambda P: sc * (P - mz) @ R + my  # noqa: E731
    A = f(Z)
    return f, float(1 - ((A - Y) ** 2).sum() / ((Y - my) ** 2).sum())


def r2(A, Y):
    return float(1 - ((A - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def pnp_frame0(Z0, uv, K):
    """cloud -> camera-0 OpenCV axes from frame-0 tokens only; tries the mirror; returns a function on all points"""
    import cv2

    best = None
    for flip in (1.0, -1.0):
        P = Z0 * np.array([1.0, 1.0, flip])
        mu = P.mean(0)
        s = np.linalg.norm(P - mu, axis=1).mean() + 1e-9
        P = (P - mu) / s
        ok, rvec, tvec, inl = cv2.solvePnPRansac(P, uv, K, None, iterationsCount=300, reprojectionError=16.0, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            continue
        if inl is not None and len(inl) > 6:
            rvec, tvec = cv2.solvePnPRefineLM(P, uv, K, None, rvec, tvec)
        Rm = cv2.Rodrigues(rvec)[0]
        Q = P @ Rm.T + tvec.reshape(1, 3)
        pr = Q @ K.T
        err = np.linalg.norm(pr[:, :2] / np.maximum(pr[:, 2:], 1e-6) - uv, axis=1)
        med = float(np.median(np.where(Q[:, 2] > 0, err, 1e4)))
        if best is None or med < best[0]:
            best = (med, flip, mu, s, Rm, tvec.reshape(1, 3))
    if best is None:
        return None, None
    med, flip, mu, s, Rm, t = best
    return (lambda Z: ((Z * np.array([1.0, 1.0, flip]) - mu) / s) @ Rm.T + t), med


def pnp_pose(Q, uv, K):
    """camera pose (R, t) with x_cam = R Q + t, from cloud points Q (OpenCV axes) and their pixels"""
    import cv2

    ok, rvec, tvec, inl = cv2.solvePnPRansac(Q, uv, K, None, iterationsCount=300, reprojectionError=16.0, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None, None
    if inl is not None and len(inl) > 6:
        rvec, tvec = cv2.solvePnPRefineLM(Q, uv, K, None, rvec, tvec)
    return cv2.Rodrigues(rvec)[0], tvec.reshape(3)


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def cam_test(Zall, valid, K, c2w_gl, latent_frames=9):
    """label-free: PnP frame 0 -> cloud in camera-0 axes; PnP frame k -> camera k. Returns per-k rotation error and
    the camera-locked baseline (true rotation angle), plus the camera-0 cloud."""
    N = GH * GW
    v0 = valid[:N]
    f0, med = pnp_frame0(Zall[:N][v0], UV[v0], K)
    if f0 is None:
        return None
    Q = f0(Zall)
    c0 = np.asarray(c2w_gl[0]) @ CV
    out = dict(rot_err=[], rot_true=[], reproj0=med)
    for k in range(1, latent_frames):
        vk = valid[k * N : (k + 1) * N]
        R, t = pnp_pose(Q[k * N : (k + 1) * N][vk], UV[vk], K)
        ck = np.asarray(c2w_gl[frame_of_latent(k)]) @ CV
        Rgt = (np.linalg.inv(ck) @ c0)[:3, :3]
        out["rot_true"].append(rot_deg(Rgt))
        out["rot_err"].append(np.nan if R is None else rot_deg(R @ Rgt.T))
    return out, Q


def look_at(eye, target):
    f = target - eye
    f = f / np.linalg.norm(f)
    r = np.cross(f, np.array([0.0, 1.0, 0.0]))
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, u, -f])


class View:
    """fixed perspective viewer in (x right, y up, z forward) coordinates"""

    def __init__(self, center, radius, S=360, az=-35.0, el=30.0, fov=50.0):
        a, e = np.radians(az), np.radians(el)
        d = 2.4 * radius
        self.eye = center + d * np.array([np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
        self.R = look_at(self.eye, center)
        self.S, self.f = S, (S / 2) / np.tan(np.radians(fov) / 2)
        self.near, self.far = d - 1.5 * radius, d + 1.5 * radius

    def proj(self, P):
        X = (P - self.eye) @ self.R.T
        z = -X[:, 2]
        return np.stack([self.f * X[:, 0] / np.maximum(z, 1e-6) + self.S / 2, -self.f * X[:, 1] / np.maximum(z, 1e-6) + self.S / 2], 1), z

    def splat(self, P, C, dot=3):
        S = self.S
        uv, z = self.proj(P)
        fog = np.clip((z - self.near) / (self.far - self.near), 0, 1)[:, None]
        col = C.astype(np.float32) * (1 - 0.55 * fog) + BGC * 0.55 * fog
        img = np.tile(BGC, (S * S, 1))
        zb = np.full(S * S, np.inf)
        good = z > 0.05
        for pass_ in (0, 1):
            for dx in range(dot):
                for dy in range(dot):
                    xi, yi = (uv[:, 0] + dx - dot // 2).astype(int), (uv[:, 1] + dy - dot // 2).astype(int)
                    m = good & (xi >= 0) & (xi < S) & (yi >= 0) & (yi < S)
                    fi = yi[m] * S + xi[m]
                    if pass_ == 0:
                        np.minimum.at(zb, fi, z[m])
                    else:
                        w = z[m] <= zb[fi] + 1e-9
                        img[fi[w]] = col[m][w]
        return img.reshape(S, S, 3).clip(0, 255).astype(np.uint8)

    def trail(self, img, pts, col, dashed=False):
        import cv2

        if len(pts) < 2:
            return
        uv, z = self.proj(np.asarray(pts))
        for i in range(len(pts) - 1):
            if z[i] <= 0 or z[i + 1] <= 0 or (dashed and i % 2):
                continue
            cv2.line(img, tuple(int(x) for x in uv[i]), tuple(int(x) for x in uv[i + 1]), col, 2, cv2.LINE_AA)
        cv2.circle(img, tuple(int(x) for x in uv[-1]), 4, col, -1, cv2.LINE_AA)


def token_rgb(frames):
    """per latent frame, the mean image colour of each token (frames: (T,480,832,3) uint8)"""
    T = len(frames)
    out = []
    for k in range((T - 1) // 4 + 1):
        g = [0] if k == 0 else list(range(4 * k - 3, 4 * k + 1))
        out.append(np.mean([frames[f].reshape(GH, TP, GW, TP, 3).mean((1, 3)) for f in g], 0).reshape(-1, 3))
    return np.concatenate(out).astype(np.uint8)


def compose(title, frames, panels, nfr=None):
    """panels: list of (name, fn(f) -> SxS image). One output frame per input frame."""
    import cv2

    S = 360
    out = []
    width = 300 + len(panels) * S
    words, lines = title.split(" "), [""]
    for w_ in words:  # wrap the title to the canvas width (about 8.5 px per character at this font size)
        if len(lines[-1]) + len(w_) + 1 > width // 8.5:
            lines.append("")
        lines[-1] += (" " if lines[-1] else "") + w_
    for f in range(len(frames)):
        canvas = np.zeros((34 + S, width, 3), np.uint8)
        for li, line in enumerate(lines[:2]):
            cv2.putText(canvas, line, (6, 14 + 16 * li), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        canvas[34 + 90 : 34 + 90 + 173, 0:300] = cv2.resize(frames[f], (300, 173), interpolation=cv2.INTER_AREA)
        cv2.putText(canvas, f"frame {f}  (latent {latent_of_frame(f)})", (6, 34 + 84), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        for j, (nm, fn) in enumerate(panels):
            im = fn(f)
            cv2.putText(im, nm, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            canvas[34 : 34 + S, 300 + j * S : 300 + (j + 1) * S] = im
        out.append(canvas)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", default=f"{PROJ}/outputs/feat3d/train3d/run2/lora_2000.pt")
    ap.add_argument("--p2", required=True)
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--clips", default=f"{PROJ}/data/hssd_clips")
    ap.add_argument("--n_vis", type=int, default=6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import av
    import cv2
    from diffusers import AutoencoderKLWan, WanTransformer3DModel
    from extract import write_video
    from prep4d import crop_resize
    from train3d import MODEL, TEXT_CACHE, LoRALinear, add_lora, token_ln
    from train4d import forward_upto, load_clips

    torch.set_num_threads(1 if "SLURM_JOB_ID" not in os.environ else 8)
    dev = torch.device("cuda")
    od = args.out or os.path.join(os.path.dirname(args.p2), "eval4d_" + os.path.basename(args.p2)[:-3])
    os.makedirs(od, exist_ok=True)
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    zm = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
    zs = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    text = torch.load(TEXT_CACHE).to(dev, torch.bfloat16)
    model = WanTransformer3DModel.from_pretrained(MODEL, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev).eval()
    model.requires_grad_(False)
    add_lora(model, args.layer, args.rank, args.rank)
    W = {"p1": torch.load(args.p1), "p2": torch.load(args.p2)}
    TAGS = ("base", "p1", "p2")
    NAME = {"base": "base", "p1": "phase 1 (stills)", "p2": "phase 2 (clips)"}

    @torch.no_grad()
    def encode(frames):
        x = torch.from_numpy(np.stack(frames)).to(dev).permute(3, 0, 1, 2).float().div(127.5).sub(1.0)[None]
        return ((vae.encode(x).latent_dist.mode() - zm) / zs)[0]

    @torch.no_grad()
    def pcs(z0, mask):
        """joint PCA top-3 of the clip for every model; z0 (16,9,60,104) tensor; mask: tokens used to fit the PCA"""
        g = torch.Generator(device=dev).manual_seed(0)
        zt = 0.7 * z0[None].float() + 0.3 * torch.randn(z0[None].shape, generator=g, device=dev)
        out = {}
        for tag in TAGS:
            if tag == "base":
                LoRALinear.enabled = False
            else:
                LoRALinear.enabled = True
                model.load_state_dict(W[tag], strict=False)
            X = token_ln(forward_upto(model, zt.to(torch.bfloat16), torch.full((1,), 300.0, device=dev), text, args.layer, ckpt=False)[0])
            m = torch.from_numpy(mask).to(dev)
            mu = X[m].mean(0)
            Vh = torch.linalg.svd(X[m] - mu, full_matrices=False)[2]
            out[tag] = ((X - mu) @ Vh[:3].t()).double().cpu().numpy()
        LoRALinear.enabled = True
        return out

    summary = {}
    # ---------------------------------------------------------------- A. held-out HSSD clips
    test_h = [l.strip() for l in open(f"{HERE}/test_houses.txt") if l.strip()]
    te = load_clips(args.clips, [h for h in test_h if os.path.exists(os.path.join(args.clips, h, "done.json"))])
    recs = []
    vis_pick, seen_motion = [], {}
    frames_vis = []
    for ci, name in enumerate(te["names"]):
        cd = os.path.join(args.clips, name)
        cams = json.load(open(os.path.join(cd, "cams.json")))
        K = np.array([[cams["fx"], 0, cams["cx"]], [0, cams["fx"], cams["cy"]], [0, 0, 1.0]])
        valid = te["valid"][ci].reshape(-1).numpy()
        Y = te["xyz"][ci].reshape(-1, 3).numpy().astype(np.float64)
        oid = te["oid"][ci].reshape(-1).numpy()
        Z = pcs(te["lat"][ci].to(dev), valid)
        rec = dict(clip=name, motion=cams["motion"], amount=cams["amount"], n_movers=len(cams["movers"]) + (cams["flyer"] is not None))
        aligned = {}
        for tag in TAGS:
            fn, r2c = sim_fit(Z[tag][valid], Y[valid])
            A = fn(Z[tag])
            aligned[tag] = A
            rec[f"{tag}_clip_r2"] = r2c
            rec[f"{tag}_frame_r2"] = [r2(A[k * 1560 : (k + 1) * 1560][valid[k * 1560 : (k + 1) * 1560]],
                                         Y[k * 1560 : (k + 1) * 1560][valid[k * 1560 : (k + 1) * 1560]]) for k in range(9)]
            errs, num, den = [], 0.0, 0.0
            for o in (1, 2, 3):
                P, G = [], []
                for k in range(9):
                    sel = (oid[k * 1560 : (k + 1) * 1560] == o) & valid[k * 1560 : (k + 1) * 1560]
                    if sel.sum() >= 3:
                        P.append(A[k * 1560 : (k + 1) * 1560][sel].mean(0))
                        G.append(Y[k * 1560 : (k + 1) * 1560][sel].mean(0))
                if len(P) >= 3:
                    P, G = np.array(P), np.array(G)
                    errs += list(np.linalg.norm(P - G, axis=1))
                    num += float(((P - P[0] - (G - G[0])) ** 2).sum())
                    den += float(((G - G[0]) ** 2).sum())
            rec[f"{tag}_mover_err"] = float(np.mean(errs)) if errs else np.nan
            rec[f"{tag}_mover_num"], rec[f"{tag}_mover_den"] = num, den
            ct = cam_test(Z[tag], valid, K, cams["c2w"])
            if ct is not None:
                c, _ = ct
                rec[f"{tag}_rot_err"] = c["rot_err"]
                rec["rot_true"] = c["rot_true"]
        recs.append(rec)
        print(name, cams["motion"], {t: round(rec[f"{t}_clip_r2"], 3) for t in TAGS},
              {t: round(np.nanmean(rec.get(f"{t}_rot_err", [np.nan])), 1) for t in TAGS}, "true rot", round(max(rec.get("rot_true", [0])), 1), flush=True)
        # pick clips to draw: one per camera motion with a mover, then any with a flyer
        mv_tok = int((oid > 0).sum())
        if len(vis_pick) < args.n_vis and mv_tok >= 60 and (seen_motion.get(cams["motion"], 0) < 2):
            seen_motion[cams["motion"]] = seen_motion.get(cams["motion"], 0) + 1
            vis_pick.append(ci)
            rgb = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in sorted(glob.glob(os.path.join(cd, "rgb_*.png")))]
            col = token_rgb(rgb)
            idx = np.load(os.path.join(cd, "idx.npz"))["idx"]
            Yv = Y[valid]
            ctr = np.median(Yv, 0)
            rad = np.percentile(np.linalg.norm(Yv - ctr, axis=1), 90)
            view = View(ctr, rad)

            def panel(P, tag_name, f, view=view, valid=valid, oid=oid, col=col):
                k = latent_of_frame(f)
                sl = slice(k * 1560, (k + 1) * 1560)
                m = valid[sl]
                C = col[sl].copy()
                for o, c_ in MOVER_COL.items():
                    C[oid[sl] == o] = c_
                img = view.splat(P[sl][m], C[m])
                for o, c_ in MOVER_COL.items():
                    pts = []
                    for kk in range(k + 1):
                        s2 = (oid[kk * 1560 : (kk + 1) * 1560] == o) & valid[kk * 1560 : (kk + 1) * 1560]
                        if s2.sum() >= 3:
                            pts.append(P[kk * 1560 : (kk + 1) * 1560][s2].mean(0))
                    view.trail(img, pts, c_)
                return img

            ins = []
            for f, im in enumerate(rgb):
                im = im.copy()
                for o, c_ in MOVER_COL.items():
                    cnt, _ = cv2.findContours((idx[f] == o).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(im, cnt, -1, c_, 2)
                ins.append(im)
            title = (f"unseen house {name} | camera {cams['motion']} | one PCA for the whole clip, one similarity transform | "
                     f"R2 base {rec['base_clip_r2']:.2f} / phase1 {rec['p1_clip_r2']:.2f} / phase2 {rec['p2_clip_r2']:.2f}")
            frames_vis += compose(title, ins, [(f"phase 1 (stills)", lambda f, P=aligned["p1"]: panel(P, "p1", f)),
                                              (f"phase 2 (clips)", lambda f, P=aligned["p2"]: panel(P, "p2", f)),
                                              ("TRUE xyz (first camera)", lambda f, P=Y: panel(P, "gt", f))])
    write_video(os.path.join(od, "heldout_clips.mp4"), frames_vis, 8)
    for i in range(0, len(frames_vis), 33):
        cv2.imwrite(os.path.join(od, f"clip_still_{i // 33:02d}.png"), cv2.cvtColor(frames_vis[i + 32], cv2.COLOR_RGB2BGR))
    S = {}
    for tag in TAGS:
        S[tag] = dict(clip_r2=float(np.mean([r[f"{tag}_clip_r2"] for r in recs])),
                      frame_r2_by_latent=[round(float(np.mean([r[f"{tag}_frame_r2"][k] for r in recs])), 3) for k in range(9)],
                      mover_err_m=float(np.nanmean([r[f"{tag}_mover_err"] for r in recs])),
                      mover_disp_r2=float(1 - sum(r[f"{tag}_mover_num"] for r in recs) / max(sum(r[f"{tag}_mover_den"] for r in recs), 1e-9)))
        moving = [r for r in recs if r["motion"] != "static" and f"{tag}_rot_err" in r]
        S[tag]["rot_err_deg_moving_cam"] = float(np.nanmean([np.nanmean(r[f"{tag}_rot_err"]) for r in moving])) if moving else None
        for mo in ("static", "dolly", "pan", "truck"):
            rr = [r for r in recs if r["motion"] == mo]
            if rr:
                S[tag][f"clip_r2_{mo}"] = float(np.mean([r[f"{tag}_clip_r2"] for r in rr]))
    moving = [r for r in recs if r["motion"] != "static" and "rot_true" in r]
    S["camera_locked_rot_err_deg"] = float(np.mean([np.mean(r["rot_true"]) for r in moving])) if moving else None
    S["n_clips"] = len(recs)
    summary["heldout_hssd"] = S
    json.dump(recs, open(os.path.join(od, "heldout_records.json"), "w"), indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float), flush=True)

    # ---------------------------------------------------------------- B. real DL3DV clips
    frames_r, recs_r = [], []
    for fpath in sorted(glob.glob(os.path.join(PROJ, "outputs", "feat3d", "feats", "wan21_1.3b", "*", "input.mp4"))):
        cj = json.load(open(os.path.join(os.path.dirname(fpath), "cams.json")))
        K = np.array([[cj["K"]["fx"], 0, cj["K"]["cx"]], [0, cj["K"]["fy"], cj["K"]["cy"]], [0, 0, 1.0]])
        vid = [x.to_ndarray(format="rgb24") for x in av.open(fpath).decode(video=0)][:33]
        c2w = [fr["c2w"] for fr in cj["frames"][:33]]
        Z = pcs(encode(vid), np.ones(9 * 1560, bool))
        col = token_rgb(vid)
        rec = dict(scene=fpath.split("/")[-2])
        clouds = {}
        for tag in TAGS:
            ct = cam_test(Z[tag], np.ones(9 * 1560, bool), K, c2w)
            if ct is None:
                continue
            c, Q = ct
            rec[f"{tag}_rot_err"], rec["rot_true"] = c["rot_err"], c["rot_true"]
            Qy = Q * np.array([1.0, -1.0, 1.0])  # -> y up
            clouds[tag] = Qy * 3.0 / np.median(Qy[:1560, 2])
        recs_r.append(rec)
        print("dl3dv", rec["scene"], {t: round(float(np.nanmean(rec.get(f"{t}_rot_err", [np.nan]))), 1) for t in TAGS},
              "true", [round(x) for x in rec.get("rot_true", [])], flush=True)
        if "p2" in clouds and "p1" in clouds:
            ref = clouds["p2"][:1560]
            ctr = np.median(ref, 0)
            view = View(ctr, np.percentile(np.linalg.norm(ref - ctr, axis=1), 90) * 1.3)
            pan = lambda f, P, view=view, col=col: view.splat(P[latent_of_frame(f) * 1560 : (latent_of_frame(f) + 1) * 1560],  # noqa: E731
                                                              col[latent_of_frame(f) * 1560 : (latent_of_frame(f) + 1) * 1560])
            frames_r += compose(f"real DL3DV {rec['scene']} (no GT 3D): one PCA per clip, put in camera 0 by PnP on frame 0 only; "
                                f"camera rotation error from the cloud: phase1 {np.nanmean(rec['p1_rot_err']):.0f} / phase2 {np.nanmean(rec['p2_rot_err']):.0f} deg "
                                f"(camera-locked {np.mean(rec['rot_true']):.0f})",
                                vid, [("phase 1 (stills)", lambda f, P=clouds["p1"]: pan(f, P)), ("phase 2 (clips)", lambda f, P=clouds["p2"]: pan(f, P))])
    write_video(os.path.join(od, "real_dl3dv.mp4"), frames_r, 8)
    summary["real_dl3dv"] = {t: float(np.nanmean([np.nanmean(r[f"{t}_rot_err"]) for r in recs_r if f"{t}_rot_err" in r])) for t in TAGS}
    summary["real_dl3dv"]["camera_locked"] = float(np.mean([np.mean(r["rot_true"]) for r in recs_r if "rot_true" in r]))

    # ---------------------------------------------------------------- C. DexYCB lifts
    rg = os.path.join(PROJ, "data", "realgrasp_test30")
    frames_d, recs_d = [], []
    for mj in sorted(glob.glob(os.path.join(rg, "meta", "dex_*.json"))):
        meta = json.load(open(mj))
        vid = [x.to_ndarray(format="rgb24") for x in av.open(os.path.join(rg, meta["files"]["video"])).decode(video=0)]
        msk = np.load(os.path.join(rg, meta["files"]["masks"]))["idx"]
        fidx = list(range(0, 65, 2))
        if len(vid) < 65:
            continue
        tgt = meta["roles"]["target"]
        rows = np.where((msk[fidx] == tgt).any(axis=(0, 2)))[0]
        ch = int(round(928 * 480 / 832))
        top = int(np.clip((rows.mean() if len(rows) else 352) - ch / 2, 0, 704 - ch))
        fr = [cv2.resize(vid[f][top : top + ch], (832, 480), interpolation=cv2.INTER_AREA) for f in fidx]
        mk = [cv2.resize((msk[f][top : top + ch] == tgt).astype(np.uint8), (832, 480), interpolation=cv2.INTER_NEAREST) for f in fidx]
        sc = 832 / 928
        fx = 616.0 * 928 / 640 * sc  # RealSense D415 colour, 640x480 upscaled to 928x704
        K = np.array([[fx, 0, 416.0], [0, fx, (352 - top) * sc], [0, 0, 1.0]])
        Z = pcs(encode(fr), np.ones(9 * 1560, bool))
        col = token_rgb(fr)
        tok = []
        for k in range(9):
            g = [0] if k == 0 else list(range(4 * k - 3, 4 * k + 1))
            m = np.mean([mk[f].reshape(GH, TP, GW, TP).mean((1, 3)) for f in g], 0).reshape(-1) >= 0.5
            tok.append(m)
        seq = meta["source_seq"].split("/")
        pz = np.load(os.path.join(PROJ, "explore_dataset", "dexycb", "raw_cam1900", seq[0], seq[1], "pose.npz"))["pose_y"]
        import yaml

        ym = yaml.safe_load(open(os.path.join(PROJ, "explore_dataset", "dexycb", "raw_cam1900", seq[0], seq[1], "meta.yml")))
        gi = ym["ycb_ids"].index(tgt)
        gt_t = pz[:, gi, 4:7]
        gfr = [frame_of_latent(k) for k in range(9)]
        gdisp = np.array([np.linalg.norm(gt_t[fidx[f]] - gt_t[fidx[gfr[0]]]) for f in gfr])
        rec = dict(vid=meta["vid"], target=meta["target_name"], gt_disp_cm=[round(100 * x, 1) for x in gdisp])
        clouds = {}
        for tag in TAGS:
            v0 = np.ones(1560, bool)
            f0, med = pnp_frame0(Z[tag][:1560], UV, K)
            if f0 is None:
                continue
            Q = f0(Z[tag]) * np.array([1.0, -1.0, 1.0])
            Q = Q * 0.8 / np.median(Q[:1560, 2])  # DexYCB table is about 0.8 m away
            clouds[tag] = Q
            cen = [Q[k * 1560 : (k + 1) * 1560][tok[k]].mean(0) if tok[k].sum() >= 2 else np.full(3, np.nan) for k in range(9)]
            pd_ = np.array([np.linalg.norm(c - cen[0]) for c in cen])
            ok = np.isfinite(pd_)
            rec[f"{tag}_corr"] = float(np.corrcoef(pd_[ok], gdisp[ok])[0, 1]) if ok.sum() >= 4 and gdisp[ok].std() > 0 else np.nan
            rec[f"{tag}_rise"] = float(cen[-1][1] - cen[0][1]) if np.isfinite(cen[-1]).all() else np.nan
            rec[f"{tag}_trail"] = cen
        recs_d.append(rec)
        print("dexycb", rec["vid"], rec["target"], "gt cm", rec["gt_disp_cm"], {t: round(rec.get(f"{t}_corr", np.nan), 2) for t in TAGS}, flush=True)
        if "p2" in clouds and len(frames_d) < 33 * 4:
            ref = clouds["p2"][:1560]
            ctr = np.median(ref, 0)
            view = View(ctr, np.percentile(np.linalg.norm(ref - ctr, axis=1), 90) * 1.3, az=-30, el=25)

            def dpan(f, tag, view=view, col=col, tok=tok, rec=rec, clouds=clouds):
                k = latent_of_frame(f)
                sl = slice(k * 1560, (k + 1) * 1560)
                C = col[sl].copy()
                C[tok[k]] = MOVER_COL[1]
                img = view.splat(clouds[tag][sl], C)
                view.trail(img, [c for c in rec[f"{tag}_trail"][: k + 1] if np.isfinite(c).all()], MOVER_COL[1])
                return img

            ins = []
            for f, im in enumerate(fr):
                im = im.copy()
                cnt, _ = cv2.findContours(mk[f], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(im, cnt, -1, MOVER_COL[1], 2)
                ins.append(im)
            frames_d += compose(f"real DexYCB {meta['vid']}: hand lifts the {meta['target_name'][4:]} (red); cloud placed by PnP on frame 0; "
                                f"|motion| corr with true pose: phase1 {rec.get('p1_corr', np.nan):.2f} / phase2 {rec.get('p2_corr', np.nan):.2f}",
                                ins, [("phase 1 (stills)", lambda f: dpan(f, "p1")), ("phase 2 (clips)", lambda f: dpan(f, "p2"))])
    write_video(os.path.join(od, "real_dexycb.mp4"), frames_d, 8)
    summary["real_dexycb"] = {t: dict(corr=float(np.nanmean([r.get(f"{t}_corr", np.nan) for r in recs_d])),
                                     rise=float(np.nanmean([r.get(f"{t}_rise", np.nan) for r in recs_d]))) for t in TAGS}
    json.dump(summary, open(os.path.join(od, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))
    print("done", od)


if __name__ == "__main__":
    main()
