"""Feature-only 3D arrangement of ALL tokens of one video (round 1 of the "relations between features" exploration).

The construction sees ONLY the token feature vectors. It is never given image position, frame index, camera or depth.
  1. Normalise each feature: token LayerNorm (no affine), subtract the video-wide mean, L2-normalise (cosine geometry).
  2. Build a k-nearest-neighbour graph on cosine, symmetrised with max(W, W^T).
     Edge weight = exp(-d^2 / t), with d^2 = 2(1 - cos) and t = median d^2 over the kNN edges.
  3. Laplacian Eigenmaps (Belkin & Niyogi). Solve L y = lambda D y and take the 3 smallest non-trivial eigenvectors
     as (x, y, z).
  Control: PCA top-3 of the same normalised vectors.
  If the graph is disconnected, only the largest component is embedded. The other components are reported, not placed.

Only AFTER the construction are points coloured by image RGB / frame index / image column / image row. The kNN graph
is also scored then:
  - Are neighbours in the same frame? At the same image position?
  - Do they have a similar colour?
  - Are cross-frame neighbours epipolar-consistent with the DL3DV COLMAP poses? This is scoring only.

usage: python scripts/feat3d/feat_graph.py --model wan21_1.3b --scene 015_028819 --sigma 0.3
"""
import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import torch
from safetensors.torch import load_file
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FEATS = f"{PROJ}/outputs/feat3d/feats"
OUT = f"{PROJ}/outputs/feat3d/graph"


# ----------------------------------------------------------------------------------------------
# construction (features only)
# ----------------------------------------------------------------------------------------------
def normalise(x):
    x = x.float().reshape(-1, x.shape[-1])
    x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True, unbiased=False) + 1e-6)
    x = x - x.mean(0, keepdim=True)
    return torch.nn.functional.normalize(x, dim=1)


def knn(X, k, chunk=2048):
    N = X.shape[0]
    idx = torch.empty(N, k, dtype=torch.long)
    sim = torch.empty(N, k)
    for s in range(0, N, chunk):
        S = X[s : s + chunk] @ X.T
        S[torch.arange(S.shape[0]), torch.arange(s, s + S.shape[0])] = -2.0  # drop self
        v, i = S.topk(k, dim=1)
        idx[s : s + chunk], sim[s : s + chunk] = i, v
    return idx.numpy(), sim.numpy()


def laplacian_eigenmap(idx, sim, n_comp=3):
    N, k = idx.shape
    d2 = 2.0 * (1.0 - sim)
    t = float(np.median(d2))
    W = sp.csr_matrix((np.exp(-d2 / t).ravel(), (np.repeat(np.arange(N), k), idx.ravel())), shape=(N, N))
    W = W.maximum(W.T).tocsr()
    ncomp, lab = connected_components(W, directed=False)
    sizes = np.bincount(lab)
    big = sizes.argmax()
    keep = np.where(lab == big)[0]
    Wc = W[keep][:, keep]
    deg = np.asarray(Wc.sum(1)).ravel()
    Dm = sp.diags(1.0 / np.sqrt(deg))
    A = Dm @ Wc @ Dm
    v0 = np.random.default_rng(0).standard_normal(len(keep))
    vals, vecs = eigsh(A, k=n_comp + 1, which="LA", v0=v0, tol=1e-7, maxiter=20000)
    order = np.argsort(-vals)
    vals, vecs = vals[order], vecs[:, order]
    Y = vecs[:, 1 : n_comp + 1] / np.sqrt(deg)[:, None]
    Y = Y * np.sign(((Y - Y.mean(0)) ** 3).sum(0))  # deterministic sign: positive skew
    coords = np.full((N, n_comp), np.nan, np.float32)
    coords[keep] = Y
    return coords, dict(t=t, n_components=int(ncomp), largest=int(sizes[big]),
                        other_sizes=sorted([int(s) for s in sizes if s != sizes[big]], reverse=True)[:20],
                        lambdas=[round(float(1 - v), 6) for v in vals[: n_comp + 1]])


def pca3(X):
    mu = X.mean(0)
    C = ((X - mu).T @ (X - mu)).double() / (X.shape[0] - 1)
    ev, V = torch.linalg.eigh(C)
    ev, V = ev.flip(0), V.flip(1)
    P = ((X - mu) @ V[:, :3].float()).numpy()
    P = P * np.sign((P**3).sum(0))
    return P.astype(np.float32), (ev[:3] / ev.clamp_min(0).sum()).float().numpy()


# ----------------------------------------------------------------------------------------------
# scoring (uses position / frame / colour / COLMAP poses, AFTER construction)
# ----------------------------------------------------------------------------------------------
def fundamental_fn(cams):
    K = cams["K"]
    Km = np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1]])
    Ki = np.linalg.inv(Km)

    def c2w(k):
        f = 0 if k == 0 else 4 * k - 2
        M = np.array(cams["frames"][f]["c2w"], float)
        M = np.vstack([M[:3], [0, 0, 0, 1]])
        return M @ np.diag([1, -1, -1, 1])  # OpenGL -> OpenCV camera axes

    poses = {}

    def F(a, b):
        if (a, b) not in poses:
            A, B = c2w(a), c2w(b)
            R = B[:3, :3].T @ A[:3, :3]
            t = B[:3, :3].T @ (A[:3, 3] - B[:3, 3])
            tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
            poses[(a, b)] = Ki.T @ tx @ R @ Ki
        return poses[(a, b)]

    return F


def epi_inlier(F, tk, hw, ia, ib, tp, thr):
    out = np.zeros(len(ia), bool)
    pa = np.stack([(hw[ia, 1] + 0.5) * tp, (hw[ia, 0] + 0.5) * tp, np.ones(len(ia))], 1)
    pb = np.stack([(hw[ib, 1] + 0.5) * tp, (hw[ib, 0] + 0.5) * tp, np.ones(len(ib))], 1)
    for (a, b) in set(zip(tk[ia].tolist(), tk[ib].tolist())):
        m = (tk[ia] == a) & (tk[ib] == b)
        l = pa[m] @ F(a, b).T
        d = np.abs((l * pb[m]).sum(1)) / np.sqrt(l[:, 0] ** 2 + l[:, 1] ** 2 + 1e-12)
        out[m] = d < thr
    return out


def graph_stats(idx, tk, hw, rgb, F, tp):
    N, k = idx.shape
    ia = np.repeat(np.arange(N), k)
    ib = idx.ravel()
    same = tk[ia] == tk[ib]
    d_img = np.sqrt(((hw[ia] - hw[ib]) ** 2).sum(1))
    cross = ~same & (tk[ia] > 0) & (tk[ib] > 0)
    rng = np.random.default_rng(0)
    ra, rb = rng.integers(0, N, 200000), rng.integers(0, N, 200000)
    rc = (tk[ra] != tk[rb]) & (tk[ra] > 0) & (tk[rb] > 0)
    st = dict(
        same_frame=float(same.mean()),
        same_frame_img_dist_median=float(np.median(d_img[same])) if same.any() else None,
        cross_frame_same_pos=float((d_img[~same] < 0.5).mean()) if (~same).any() else None,
        cross_frame_dt_median=float(np.median(np.abs(tk[ia] - tk[ib])[~same])) if (~same).any() else None,
        cross_frame_epi_inlier=float(epi_inlier(F, tk, hw, ia[cross], ib[cross], tp, tp / 2).mean()) if cross.any() else None,
        cross_frame_epi_inlier_chance=float(epi_inlier(F, tk, hw, ra[rc], rb[rc], tp, tp / 2).mean()),
        rgb_dist_neighbours=float(np.abs(rgb[ia].astype(float) - rgb[ib]).mean()),
        rgb_dist_random=float(np.abs(rgb[ra].astype(float) - rgb[rb]).mean()),
    )
    return {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in st.items()}


# ----------------------------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------------------------
BG = np.array([16, 16, 20], np.float32)


def prep_coords(P):
    ok = np.isfinite(P).all(1)
    c = np.median(P[ok], 0)
    r = np.percentile(np.linalg.norm(P[ok] - c, axis=1), 90)
    Q = (P - c) / (r + 1e-12)
    return Q, ok


def render(Q, ok, C, yaw, S=400, elev=np.radians(22), fov=np.radians(40), dist=3.0, dot=2):
    cy, sy, ce, se = np.cos(yaw), np.sin(yaw), np.cos(elev), np.sin(elev)
    R = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    X = Q[ok] @ R.T
    col = C[ok].astype(np.float32)
    z = X[:, 2] + dist
    f = (S / 2) / np.tan(fov / 2)
    u = f * X[:, 0] / z + S / 2
    v = -f * X[:, 1] / z + S / 2
    zn = np.clip((z - (dist - 1.2)) / 2.4, 0, 1)[:, None]
    col = col * (1 - 0.6 * zn) + BG * 0.6 * zn
    img = np.tile(BG, (S * S, 1))
    zbuf = np.full(S * S, np.inf)
    good = z > 0.1
    for dx in range(dot):
        for dy in range(dot):
            xi, yi = (u + dx).astype(int), (v + dy).astype(int)
            m = good & (xi >= 0) & (xi < S) & (yi >= 0) & (yi < S)
            np.minimum.at(zbuf, yi[m] * S + xi[m], z[m])
    for dx in range(dot):
        for dy in range(dot):
            xi, yi = (u + dx).astype(int), (v + dy).astype(int)
            m = good & (xi >= 0) & (xi < S) & (yi >= 0) & (yi < S)
            fi = yi[m] * S + xi[m]
            w = z[m] <= zbuf[fi] + 1e-9
            img[fi[w]] = col[m][w]
    return img.reshape(S, S, 3).clip(0, 255).astype(np.uint8)


def cmap(vals, lo, hi, name):
    import matplotlib

    c = matplotlib.colormaps[name]((np.asarray(vals, float) - lo) / max(hi - lo, 1e-9))
    return (c[:, :3] * 255).astype(np.uint8)


def label(img, text, sub=None):
    import cv2

    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(img, sub, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def grid_video(path, cells, n_frames=144, fps=24, S=400, title=""):
    """cells: list of rows; each cell = (Q, ok, colours, label, sublabel). One full turn over the video."""
    import cv2
    from extract import write_video

    rows, cols = len(cells), len(cells[0])
    head = 34
    frames = []
    for i in range(n_frames):
        yaw = 2 * np.pi * i / n_frames
        canvas = np.zeros((head + rows * S, cols * S, 3), np.uint8)
        cv2.putText(canvas, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
        for r, row in enumerate(cells):
            for c, (Q, ok, C, lab, sub) in enumerate(row):
                canvas[head + r * S : head + (r + 1) * S, c * S : (c + 1) * S] = label(render(Q, ok, C, yaw, S=S), lab, sub)
        frames.append(canvas)
    write_video(path, frames, fps)
    return frames


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="wan21_1.3b")
    ap.add_argument("--scene", default="015_028819")
    ap.add_argument("--sigma", default="0.3")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--reps", nargs="+", default=["z0", "L3", "L9", "L15", "L21", "L27"])
    ap.add_argument("--show", nargs="+", default=["z0", "L3", "L15", "L27"])
    args = ap.parse_args()
    torch.set_num_threads(1)
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import av

    d = f"{FEATS}/{args.model}/{args.scene}"
    od = f"{OUT}/{args.model}/{args.scene}/s{args.sigma}"
    os.makedirs(od, exist_ok=True)
    meta, cams = json.load(open(f"{d}/meta.json")), json.load(open(f"{d}/cams.json"))
    T, H, W = meta["grid"]
    tp = meta["token_px"]
    tk, hh, ww = np.meshgrid(np.arange(T), np.arange(H), np.arange(W), indexing="ij")
    tk, hw = tk.ravel(), np.stack([hh.ravel(), ww.ravel()], 1)
    frames = [f.to_ndarray(format="rgb24") for f in av.open(f"{d}/input.mp4").decode(video=0)]
    rep = [0 if k == 0 else 4 * k - 2 for k in range(T)]
    rgb = np.stack([frames[f][: H * tp, : W * tp].reshape(H, tp, W, tp, 3).mean((1, 3)) for f in rep])
    rgb = rgb.reshape(-1, 3).astype(np.uint8)
    F = fundamental_fn(cams)
    feats = load_file(f"{d}/feats_s{args.sigma}.safetensors")
    feats["z0"] = load_file(f"{d}/z0.safetensors")["z0"]

    stats, emb = {}, {}
    for r in args.reps:
        t0 = time.time()
        X = normalise(feats[r])
        idx, sim = knn(X, args.k)
        le, info = laplacian_eigenmap(idx, sim)
        pc, evr = pca3(X)
        st = graph_stats(idx, tk, hw, rgb, F, tp)
        st.update(info, pca_evr=[round(float(e), 4) for e in evr])
        stats[r], emb[r] = st, (le, pc)
        np.savez_compressed(f"{od}/emb_{r}.npz", le=le, pca=pc, knn=idx.astype(np.int32), t=tk, hw=hw, rgb=rgb)
        print(f"{r}: {time.time() - t0:.0f}s  {json.dumps(st)}", flush=True)
    json.dump(dict(model=args.model, scene=args.scene, sigma=args.sigma, k=args.k, stats=stats,
                   note="construction from features only; stats use position/frame/colour/COLMAP afterwards"),
              open(f"{od}/stats.json", "w"), indent=1)

    col_frame = cmap(tk, 0, T - 1, "turbo")
    col_x = cmap(hw[:, 1], 0, W - 1, "viridis")
    col_y = cmap(hw[:, 0], 0, H - 1, "plasma")
    sub = f"{args.model} {args.scene} s={args.sigma}"
    # 1) main: L15 Laplacian eigenmap, four colourings
    Q, ok = prep_coords(emb["L15"][0])
    grid_video(f"{od}/le_L15.mp4", [[(Q, ok, rgb, "L15 eigenmap", "colour = image RGB"),
                                     (Q, ok, col_frame, "L15 eigenmap", "colour = frame (blue->red)"),
                                     (Q, ok, col_x, "L15 eigenmap", "colour = image column (L->R)"),
                                     (Q, ok, col_y, "L15 eigenmap", "colour = image row (top->bottom)")]],
               title=f"feature-only 3D (Laplacian eigenmap, k={args.k})  {sub}  - colours added afterwards")
    # 2) comparisons across representations, eigenmap and PCA
    for kind, j in (("le", 0), ("pca", 1)):
        rows = []
        for colours, cname in ((rgb, "image RGB"), (col_frame, "frame index")):
            row = []
            for r in args.show:
                Q, ok = prep_coords(emb[r][j])
                row.append((Q, ok, colours, f"{r} {'eigenmap' if kind == 'le' else 'PCA'}", f"colour = {cname}"))
            rows.append(row)
        grid_video(f"{od}/compare_{kind}.mp4", rows,
                   title=f"{'Laplacian eigenmap' if kind == 'le' else 'PCA top-3'} per representation  {sub}")
    print("done", od, flush=True)


if __name__ == "__main__":
    main()
