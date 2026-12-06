"""Render PCA->RGB visualisations produced by run_pca.py.

Per video (outputs/<ds>/<vid>/):
  event_s{sigma}_{video|shared}.png  rows = input / z0 / layers, cols = latent frames around the event
                                     (CLEVRER: first collision of the pair, or closest approach for near-miss)
  overview_s{sigma}_{video|shared}.png  same rows, 10 evenly spaced latent frames over the whole clip
  layer_noise_{video|shared}.png     rows = noise level, cols = input / z0 / layers, at one frame (event-1)
  event_s{sigma}_video_pc456.png     PCs 4-6 instead of 1-3
  pca_s{sigma}.mp4 / .webm           input | z0 | 6 layers, per-video PCA, all frames (mp4=H.264, webm=VP9 plays in VSCode)
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wanfeat import CLEVRER_DIR, display_frame_of_latent, latent_index_of_frame, load_clevrer, load_ssv2, rle_decode  # noqa

OUT = "/sfs/gpfs/tardis/project/sds-rise/ethan/interaction_aware/outputs"
LAYERS_SHOW = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29]
VID_LAYERS = [3, 9, 15, 21, 27, 29]
TOK = 8  # pixels per token in grid figures
VTOK = 12  # pixels per token in videos
FONT = cv2.FONT_HERSHEY_SIMPLEX
BOX_COLORS = [(255, 40, 40), (40, 230, 255)]  # RGB: object A red, object B cyan


# ----------------------------------------------------------------------------------------------
def rgb_ranges(P, comps):
    X = P[1:, ..., comps].reshape(-1, len(range(*comps.indices(P.shape[-1])))).astype(np.float32)
    return np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0)


def to_rgb(P, lo, hi, comps):
    return (np.clip((P[..., comps].astype(np.float32) - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)


def up(img, scale):
    return cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_NEAREST)


def put(img, text, xy, color=(255, 255, 255), scale=0.45, thick=1):
    cv2.putText(img, text, xy, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, xy, FONT, scale, color, thick, cv2.LINE_AA)


def compose(cells, row_labels, col_labels, title, col_colors=None, label_w=96, head_h=26, title_h=30, gap=2):
    """cells: list of rows, each a list of HxWx3 uint8 images of equal size."""
    ch, cw = cells[0][0].shape[:2]
    R, C = len(cells), len(cells[0])
    H = title_h + head_h + R * (ch + gap)
    W = label_w + C * (cw + gap)
    canvas = np.full((H, W, 3), 24, np.uint8)
    put(canvas, title, (6, 21), scale=0.55)
    for c, lab in enumerate(col_labels):
        col = (col_colors[c] if col_colors else None) or (255, 255, 255)
        put(canvas, lab, (label_w + c * (cw + gap) + 4, title_h + 18), color=col, scale=0.45)
    for r in range(R):
        y = title_h + head_h + r * (ch + gap)
        put(canvas, row_labels[r], (6, y + ch // 2 + 5), scale=0.5)
        for c in range(C):
            x = label_w + c * (cw + gap)
            canvas[y : y + ch, x : x + cw] = cells[r][c]
            if col_colors and col_colors[c] == (255, 60, 60):
                cv2.rectangle(canvas, (x - 1, y - 1), (x + cw, y + ch), (255, 60, 60), 1)
    return canvas


def save_png(path, img):
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def write_video(path, frames, fps, codec):
    import av

    H, W = frames[0].shape[:2]
    c = av.open(path, "w", options={"movflags": "faststart"} if path.endswith(".mp4") else {})
    s = c.add_stream(codec, rate=int(round(fps)))
    s.width, s.height, s.pix_fmt = W, H, "yuv420p"
    s.options = ({"crf": "20", "preset": "fast"} if codec == "libx264"
                 else {"crf": "34", "b": "0", "row-mt": "1", "cpu-used": "6", "deadline": "good"})
    for f in frames:
        for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()


# ----------------------------------------------------------------------------------------------
class ClevrerBoxes:
    """Per-frame boxes (in 480x320 source coords) of the two event objects, from the derendered proposals."""

    def __init__(self, sel):
        self.attrs = [sel["objects"][i] for i in sel["pair"]]
        prop = json.load(open(f"{CLEVRER_DIR}/proposals/proposal_{sel['idx']}.json"))
        self.frames = {fr["frame_index"]: fr["objects"] for fr in prop["frames"]}

    def boxes(self, f):
        out = []
        for a in self.attrs:
            best = None
            for o in self.frames.get(f, []):
                if (o["color"], o["material"], o["shape"]) == (a["color"], a["material"], a["shape"]):
                    if best is None or o["score"] > best["score"]:
                        best = o
            if best is None:
                out.append(None)
                continue
            sz = best["mask"]["size"]
            h, w = json.loads(sz) if isinstance(sz, str) else sz
            m = rle_decode(best["mask"]["counts"], h, w)
            ys, xs = np.nonzero(m)
            out.append(None if len(xs) == 0 else (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        return out


def draw_boxes(img, boxes, src_wh, thick=2, colors=BOX_COLORS):
    if boxes is None:
        return img
    img = img.copy()
    sx, sy = img.shape[1] / src_wh[0], img.shape[0] / src_wh[1]
    for b, col in zip(boxes, colors):
        if b is None:
            continue
        x0, y0, x1, y1 = b
        cv2.rectangle(img, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), col, thick)
    return img


# ----------------------------------------------------------------------------------------------
def shared_ranges(ds, keys):
    """1/99 percentiles of shared projections pooled over all videos of the dataset (per key)."""
    cache = f"{OUT}/{ds}/shared_ranges.json"
    if os.path.exists(cache):
        return {k: (np.array(v[0]), np.array(v[1])) for k, v in json.load(open(cache)).items()}
    pools = {k: [] for k in keys}
    rng = np.random.default_rng(0)
    for f in sorted(glob.glob(f"{OUT}/{ds}/*/pca_shared.npz")):
        z = np.load(f)
        for k in keys:
            X = z[k][1:, ..., :3].reshape(-1, 3).astype(np.float32)
            pools[k].append(X[rng.choice(len(X), min(len(X), 20000), replace=False)])
    out = {}
    for k in keys:
        X = np.concatenate(pools[k])
        out[k] = (np.percentile(X, 1, axis=0).tolist(), np.percentile(X, 99, axis=0).tolist())
    json.dump(out, open(cache, "w"))
    return {k: (np.array(v[0]), np.array(v[1])) for k, v in out.items()}


def render_video(ds, vdir, do_videos=True):
    meta = json.load(open(f"{vdir}/meta.json"))
    sel, sigmas = meta["selection"], meta["sigmas"]
    T, Hp, Wp = meta["grid"]
    key = meta["key"]
    frames, src, fps = load_clevrer(int(key)) if ds == "clevrer" else load_ssv2(key)
    nF = len(frames)
    pv = np.load(f"{vdir}/pca_video.npz")
    ps = np.load(f"{vdir}/pca_shared.npz") if os.path.exists(f"{vdir}/pca_shared.npz") else None
    sr = shared_ranges(ds, [f"s{s}_L{l}" for s in sigmas for l in range(30)]) if ps is not None else None
    ch, cw = Hp * TOK, Wp * TOK
    small = lambda f: cv2.resize(frames[f], (cw, ch), interpolation=cv2.INTER_AREA)  # noqa: E731

    # event definition
    boxer, ev_frame, ev_txt = None, None, ""
    if ds == "clevrer":
        boxer = ClevrerBoxes(sel)
        ev_frame = sel["frame"]
        a, b = [sel["objects"][i] for i in sel["pair"]]
        what = "COLLISION" if sel["kind"] == "collision" else "NEAR-MISS (closest approach, no contact)"
        ev_txt = f"{what} f{ev_frame}: {a['color']} {a['material']} {a['shape']} (red) x {b['color']} {b['material']} {b['shape']} (cyan)"
        others = [c for c in sel["all_collisions"] if c["frame"] != ev_frame or c["pair"] != sel["pair"]]
        if others:
            ev_txt += "  | other collisions: " + ", ".join(f"{c['pair']}@f{c['frame']}" for c in others)
    else:
        ev_txt = f"SSv2 [{sel['label']}] {sel['label_name']}"
    src_wh = (480, 320)

    def boxes_at(f):
        return boxer.boxes(f) if boxer is not None else None

    def input_cell(k, with_box=True):
        f = display_frame_of_latent(k)
        img = small(f)
        return draw_boxes(img, boxes_at(f), src_wh) if with_box else img

    def pca_cell(z, kname, k, lo, hi, comps=slice(0, 3), box_k=None):
        img = up(to_rgb(z[kname][k], lo, hi, comps), TOK)
        if box_k is not None and boxer is not None:
            img = draw_boxes(img, boxes_at(display_frame_of_latent(k)), src_wh, thick=1, colors=[(255, 255, 255)] * 2)
        return img

    # columns
    if ev_frame is not None:
        ke = latent_index_of_frame(ev_frame)
        ev_cols = [k for k in range(ke - 7, ke + 3) if 1 <= k < T]
    else:
        ke = None
        ev_cols = None
    ov_cols = sorted(set(np.linspace(1, T - 1, 10).round().astype(int).tolist()))

    def col_labels(cols):
        # '*' marks latent frames 1..7: VAE warm-up regime (frame-parity artifact shared by all videos)
        labs, colors = [], []
        for k in cols:
            f = display_frame_of_latent(k)
            star = "*" if 1 <= k <= 7 else ""
            if ke is not None:
                labs.append(f"d{k - ke:+d} (f{f}){star}")
                colors.append((255, 60, 60) if k == ke else None)
            else:
                labs.append(f"k{k} (f{f}){star}")
                colors.append(None)
        return labs, colors

    row_labels = ["input", "z0 VAE"] + [f"L{l}" for l in LAYERS_SHOW]

    def grid(z, ranges_fn, s, cols, comps=slice(0, 3), boxes_on_pca=True):
        z0lo, z0hi = rgb_ranges(pv["z0"], comps)
        rows = [[input_cell(k) for k in cols], [pca_cell(pv, "z0", k, z0lo, z0hi, comps) for k in cols]]
        for l in LAYERS_SHOW:
            kn = f"s{s}_L{l}"
            lo, hi = ranges_fn(kn, comps)
            rows.append([pca_cell(z, kn, k, lo, hi, comps, box_k=(k if boxes_on_pca else None)) for k in cols])
        return rows

    vid_rng = lambda kn, comps: rgb_ranges(pv[kn], comps)  # noqa: E731
    sh_rng = lambda kn, comps: sr[kn]  # noqa: E731

    for s in sigmas:
        for tag, z, rf in [("video", pv, vid_rng)] + ([("shared", ps, sh_rng)] if ps is not None else []):
            for name, cols in [("event", ev_cols), ("overview", ov_cols)]:
                if cols is None:
                    continue
                labs, colors = col_labels(cols)
                title = f"{ds} {key} | sigma={s} | {tag} PCA PC1-3 | {ev_txt}"
                save_png(f"{vdir}/{name}_s{s}_{tag}.png", compose(grid(z, rf, s, cols), row_labels, labs, title, colors))
        cols = ev_cols if ev_cols is not None else ov_cols
        labs, colors = col_labels(cols)
        title = f"{ds} {key} | sigma={s} | per-video PCA PC4-6 | {ev_txt}"
        save_png(f"{vdir}/{'event' if ev_cols else 'overview'}_s{s}_video_pc456.png",
                 compose(grid(pv, vid_rng, s, cols, comps=slice(3, 6)), row_labels, labs, title, colors))

    # layer x noise matrix at one frame
    kf = (ke - 1) if ke is not None else ov_cols[len(ov_cols) // 2]
    for tag, z, rf in [("video", pv, vid_rng)] + ([("shared", ps, sh_rng)] if ps is not None else []):
        rows = []
        z0lo, z0hi = rgb_ranges(pv["z0"], slice(0, 3))
        for s in sigmas:
            r = [input_cell(kf), pca_cell(pv, "z0", kf, z0lo, z0hi)]
            for l in LAYERS_SHOW:
                kn = f"s{s}_L{l}"
                lo, hi = rf(kn, slice(0, 3))
                r.append(pca_cell(z, kn, kf, lo, hi, box_k=kf))
            rows.append(r)
        title = f"{ds} {key} | latent frame {kf} (f{display_frame_of_latent(kf)}) | {tag} PCA PC1-3 | rows: noise level | {ev_txt}"
        save_png(f"{vdir}/layer_noise_{tag}.png",
                 compose(rows, [f"sig {s}" for s in sigmas], ["input", "z0 VAE"] + [f"L{l}" for l in LAYERS_SHOW], title))

    # videos (per-video PCA)
    if not do_videos:
        return
    vch, vcw = Hp * VTOK, Wp * VTOK
    for s in sigmas:
        rng = {l: rgb_ranges(pv[f"s{s}_L{l}"], slice(0, 3)) for l in VID_LAYERS}
        z0lo, z0hi = rgb_ranges(pv["z0"], slice(0, 3))
        z0rgb = [up(to_rgb(pv["z0"][k], z0lo, z0hi, slice(0, 3)), VTOK) for k in range(T)]
        lrgb = {l: [up(to_rgb(pv[f"s{s}_L{l}"][k], *rng[l], slice(0, 3)), VTOK) for k in range(T)] for l in VID_LAYERS}
        out = []
        for f in range(nF):
            k = latent_index_of_frame(f)
            bx = boxes_at(f)
            inp = draw_boxes(cv2.resize(frames[f], (vcw, vch), interpolation=cv2.INTER_AREA), bx, src_wh)
            panels = [("input", inp), ("z0 VAE latent", z0rgb[k])] + [
                (f"L{l}", draw_boxes(lrgb[l][k], bx, src_wh, 1, [(255, 255, 255)] * 2)) for l in VID_LAYERS]
            lab_h = 22
            canvas = np.full((32 + 2 * (vch + lab_h), 4 * vcw, 3), 24, np.uint8)
            msg = f"{ds} {key} | sigma={s} | per-video PCA | frame {f}/{nF - 1} latent {k}"
            col = (255, 255, 255)
            if ev_frame is not None:
                d = f - ev_frame
                msg += f" | event {'in ' + str(-d) + ' fr' if d < 0 else ('NOW' if d == 0 else str(d) + ' fr ago')}"
                col = (255, 60, 60) if abs(d) <= 2 else ((255, 200, 60) if -24 <= d < 0 else (255, 255, 255))
            put(canvas, msg, (6, 22), color=col, scale=0.6)
            for i, (lab, img) in enumerate(panels):
                r, c = divmod(i, 4)
                y = 32 + r * (vch + lab_h)
                put(canvas, lab, (c * vcw + 4, y + 16), scale=0.5)
                canvas[y + lab_h : y + lab_h + vch, c * vcw : (c + 1) * vcw] = img
            out.append(canvas[: canvas.shape[0] // 2 * 2, : canvas.shape[1] // 2 * 2])
        write_video(f"{vdir}/pca_s{s}.mp4", out, fps, "libx264")
        write_video(f"{vdir}/pca_s{s}.webm", out, fps, "libvpx-vp9")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--vids", nargs="*", default=None)
    ap.add_argument("--no_videos", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    vdirs = sorted(d for d in glob.glob(f"{OUT}/{args.ds}/*") if os.path.exists(f"{d}/pca_video.npz"))
    if args.vids:
        vdirs = [d for d in vdirs if os.path.basename(d) in args.vids]
    meta0 = json.load(open(f"{vdirs[0]}/meta.json"))
    if all(os.path.exists(f"{d}/pca_shared.npz") for d in vdirs):  # build the pooled ranges once, before forking
        shared_ranges(args.ds, [f"s{s}_L{l}" for s in meta0["sigmas"] for l in range(30)])
    from functools import partial
    from multiprocessing import Pool

    cv2.setNumThreads(1)
    with Pool(args.workers) as pool:
        for d in pool.imap_unordered(partial(_render_one, args.ds, not args.no_videos), vdirs):
            print("rendered", d, flush=True)


def _render_one(ds, do_videos, d):
    render_video(ds, d, do_videos=do_videos)
    return d


if __name__ == "__main__":
    main()
