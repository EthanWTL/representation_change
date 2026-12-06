"""Pack one rendered GridGrasp v2 scene: a single video, or the _a/_b pair.

frames/<vid>/rgb_XXXX.png + idx.npz -> videos/<vid>.mkv   lossless H.264-RGB (libx264rgb, qp 0): decoded frames are exact
                                        videos/<vid>.mp4   the same frames as ordinary H.264 (yuv420p, crf 12, faststart),
                                                           for viewing / players that cannot open the mkv
                                        masks/<vid>.npz    idx: uint8 (121, H, W), value = pass_index
                                        meta/<vid>.json    spec + per-object mask/token statistics + checks
                                        preview/<vid>.mp4  H.264 (yuv420p, faststart) with a caption bar
                                        preview/<vid>.png  frames 0/72/96/120; target red, pair target cyan,
                                                           other objects identical to the target yellow; ids on frame 0
For a pair, _b is rendered from frame 29 on; its frames 0-28 (RGB and masks) are copied from _a, so the two videos share
them exactly. Deletes frames/<vid> afterwards unless --keep.

  python pack.py <scene_id> [--root DATA]
  python pack.py <scene_id> --mp4-only      only (re)write videos/<vid>.mp4 from the mkv
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np

ROOT = "/sfs/gpfs/tardis/project/sds-rise/ethan/interaction_aware/data/gridgrasp_v2_test50"
SHARED = 29  # v2: frames 0..28 (gripper parked at home); other timelines: spec["timeline"]["move0"]
PHASES = [(0, 28, "hold"), (29, 72, "move"), (73, 88, "descend"), (89, 96, "close"), (97, 100, "grip"), (101, 120, "lift")]
TOK = 32


def phases_of(spec):
    T, nf = spec["timeline"], spec["num_frames"]
    return [(0, T["move0"] - 1, "hold"), (T["move0"], T["move1"], "move"), (T["desc0"], T["desc1"], "descend"),
            (T["close0"], T["contact"], "close"), (T["contact"] + 1, T["lift0"] - 1, "grip"), (T["lift0"], nf - 1, "lift")]


def phase_of(f, phases=PHASES):
    return next(p for a, b, p in phases if a <= f <= b)


def latent_of(f):
    return 0 if f == 0 else (f + 3) // 4


def write_lossless(path, frames, fps):
    import av
    o = av.open(path, "w")
    s = o.add_stream("libx264rgb", rate=fps)
    s.width, s.height, s.pix_fmt = frames.shape[2], frames.shape[1], "rgb24"
    s.options = {"qp": "0", "preset": "medium"}
    for f in frames:
        for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            o.mux(p)
    for p in s.encode():
        o.mux(p)
    o.close()


def read_all(path):
    import av
    c = av.open(path)
    fr = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    c.close()
    return fr


def write_h264(path, frames, fps, crf=18):
    import av
    c = av.open(path, "w", options={"movflags": "faststart"})
    s = c.add_stream("libx264", rate=fps)
    s.width, s.height, s.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
    s.options = {"crf": str(crf), "preset": "medium"}
    for f in frames:
        for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()


def put(img, text, org, scale=0.5, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def outline(img, mask, color, thick=2):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, color, thick, cv2.LINE_AA)


def load_frames(R, vid, f0, nf):
    fdir = f"{R}/frames/{vid}"
    rgb = np.stack([cv2.cvtColor(cv2.imread(f"{fdir}/rgb_{f:04d}.png"), cv2.COLOR_BGR2RGB) for f in range(f0, nf)])
    z = np.load(f"{fdir}/idx.npz")
    assert list(z["frames"]) == list(range(f0, nf)), (vid, z["frames"][:3])
    return rgb, z["idx"], json.load(open(f"{fdir}/render_info.json"))


def pack_video(R, spec, rgb, idx, render_info):
    vid, NF, W, H = spec["vid"], spec["num_frames"], spec["width"], spec["height"]
    assert rgb.shape == (NF, H, W, 3) and idx.shape == (NF, H, W), (rgb.shape, idx.shape)
    write_lossless(f"{R}/videos/{vid}.mkv", rgb, spec["fps"])
    chk = read_all(f"{R}/videos/{vid}.mkv")
    assert chk.shape == rgb.shape and (chk == rgb).all(), f"lossless check failed for {vid}"
    write_h264(f"{R}/videos/{vid}.mp4", list(rgb), spec["fps"], crf=12)
    np.savez_compressed(f"{R}/masks/{vid}.npz", idx=idx)

    tgt = spec["target"]["pass_index"]
    pair = spec["pair_target"]["pass_index"] if spec["pair_target"] else None
    PH, CONTACT = phases_of(spec), spec["timeline"]["contact"]
    small = W < 640  # e.g. the 320x192 formal-data demo: full-size panels, 3x upscaled preview video
    grip = (idx >= 250).reshape(NF, -1).sum(1)
    fing = (idx == 251).reshape(NF, -1).sum(1)
    tgt_area = (idx == tgt).reshape(NF, -1).sum(1)
    pair_area = (idx == pair).reshape(NF, -1).sum(1) if pair else None
    objs = []
    for o in spec["objects"]:
        m = idx[0] == o["pass_index"]
        ys, xs = np.nonzero(m)
        tok = m.reshape(H // TOK, TOK, W // TOK, TOK).mean((1, 3))
        objs.append(dict(pass_index=o["pass_index"], area_px_f0=int(m.sum()),
                         bbox_f0=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if m.any() else None,
                         tokens_wh_f0=([round((xs.max() - xs.min() + 1) / TOK, 2), round((ys.max() - ys.min() + 1) / TOK, 2)]
                                       if m.any() else None),
                         tokens_ge50_f0=int((tok >= 0.5).sum()), tokens_any_f0=int((tok > 0).sum())))
    checks = dict(fingers_visible_all_frames=bool((fing > 0).all()), gripper_min_px=int(grip.min()),
                  all_objects_visible_f0=all(o["area_px_f0"] > 0 for o in objs),
                  target_visible_f0=bool(tgt_area[0] > 0), target_visible_contact=bool(tgt_area[CONTACT] > 0),
                  target_lifted=bool(tgt_area[-1] > 0),
                  target_px_f0=int(tgt_area[0]), target_px_contact=int(tgt_area[CONTACT]))
    meta = dict(spec)
    meta.update(files=dict(video=f"videos/{vid}.mkv", masks=f"masks/{vid}.npz", preview=f"preview/{vid}.png",
                           preview_video=f"preview/{vid}.mp4"),
                mask_ids="masks idx = pass_index: objects 1..N; 240 table, 241 wall, 242 floor, "
                         "250 gripper palm/wrist/joint, 251 fingers, 252 arm, 0 world",
                object_stats=objs, checks=checks,
                per_frame=dict(target_px=tgt_area.tolist(), pair_target_px=pair_area.tolist() if pair else None,
                               gripper_px=grip.tolist(), fingers_px=fing.tolist()),
                render_info=render_info)
    json.dump(meta, open(f"{R}/meta/{vid}.json", "w"), indent=1)

    # preview png: 4 panels
    ident = set(spec["identical_to_target"])
    panels = []
    for f in (0, spec["timeline"]["move1"], CONTACT, NF - 1):
        im = rgb[f].copy()
        for o in spec["objects"]:
            m = idx[f] == o["pass_index"]
            if not m.any():
                continue
            p = o["pass_index"]
            col = ((255, 40, 40) if p == tgt else (40, 230, 255) if p == pair else (255, 220, 0) if p in ident else None)
            if col:
                outline(im, m, col, 3)
            if f == 0:
                ys, xs = np.nonzero(m)
                put(im, str(p), (int(xs.mean()) - 8, int(ys.mean()) + 8), 0.4 if small else 0.8, (255, 255, 255), 1 if small else 2)
        put(im, f"f{f} L{latent_of(f)} {phase_of(f, PH)}", (4, 14) if small else (10, 30), 0.4 if small else 0.9,
            (255, 255, 255), 1 if small else 2)
        panels.append(im if small else cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
    sheet = np.concatenate([np.concatenate(panels[:2], 1), np.concatenate(panels[2:], 1)], 0)
    pr = spec["prompts"]
    bar = np.zeros((60, sheet.shape[1], 3), np.uint8)
    fs = 0.4 if small else 0.55
    put(bar, f"{vid}  [{spec['category']}{'/' + spec['share'] if spec['share'] else ''}]  target {tgt} (red): "
             f"{pr['desc_main']}" + (f"   | pair {pair} (cyan): {pr['desc_pair']}" if pair else ""), (8, 24), fs)
    put(bar, pr["scene"], (8, 50), fs, (255, 230, 120))
    cv2.imwrite(f"{R}/preview/{vid}.png", cv2.cvtColor(np.concatenate([bar, sheet], 0), cv2.COLOR_RGB2BGR))

    # preview mp4: caption bar (3 lines) on top of the untouched frame
    act = pr["main"][len(pr["scene"]) + 1:]
    out = []
    up = 3 if small else 1
    for f in range(NF):
        fr = cv2.resize(rgb[f], (W * up, H * up), interpolation=cv2.INTER_NEAREST) if up > 1 else rgb[f]
        bar = np.zeros((84, W * up, 3), np.uint8)
        fs = 0.45 if small else 0.55
        put(bar, f"{vid} | {spec['category']}{'/' + spec['share'] if spec['share'] else ''} | frame {f:3d}  "
                 f"latent {latent_of(f):2d}  {phase_of(f, PH)}" + (f" | {W}x{H} shown {up}x" if up > 1 else ""),
            (8, 22), fs)
        put(bar, pr["scene"], (8, 48), fs, (255, 230, 120))
        put(bar, act, (8, 74), fs, (255, 230, 120))
        out.append(np.concatenate([bar, fr], 0))
    write_h264(f"{R}/preview/{vid}.mp4", out, spec["fps"])
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--mp4-only", action="store_true")
    args = ap.parse_args()
    R = args.root
    if args.mp4_only:
        vs = [args.scene] if os.path.exists(f"{R}/specs/{args.scene}.json") else [f"{args.scene}_a", f"{args.scene}_b"]
        for v in vs:
            fps = json.load(open(f"{R}/specs/{v}.json"))["fps"]
            write_h264(f"{R}/videos/{v}.mp4", list(read_all(f"{R}/videos/{v}.mkv")), fps, crf=12)
            print("MP4", v)
        return
    for d in ("videos", "preview", "masks", "meta"):
        os.makedirs(f"{R}/{d}", exist_ok=True)
    single = os.path.exists(f"{R}/specs/{args.scene}.json")
    vids = [args.scene] if single else [f"{args.scene}_a", f"{args.scene}_b"]
    specs = [json.load(open(f"{R}/specs/{v}.json")) for v in vids]
    NF = specs[0]["num_frames"]
    rgb_a, idx_a, info_a = load_frames(R, vids[0], 0, NF)
    res = {vids[0]: pack_video(R, specs[0], rgb_a, idx_a, info_a)}
    if not single:
        sh = specs[1]["timeline"]["move0"]  # frames before the gripper moves are shared by _a and _b
        rgb_b, idx_b, info_b = load_frames(R, vids[1], sh, NF)
        rgb_b = np.concatenate([rgb_a[:sh], rgb_b], 0)
        idx_b = np.concatenate([idx_a[:sh], idx_b], 0)
        info_b["frames_0_28_from"] = vids[0]
        res[vids[1]] = pack_video(R, specs[1], rgb_b, idx_b, info_b)
    if not args.keep:
        for v in vids:
            shutil.rmtree(f"{R}/frames/{v}", ignore_errors=True)
    for v, c in res.items():
        print("PACKED", v, json.dumps(c))


if __name__ == "__main__":
    main()
