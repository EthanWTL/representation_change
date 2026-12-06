#!/usr/bin/env python
"""Score VSI-Bench predictions of several arms (outputs/understand/qa/eval/<arm>/preds.jsonl) with the official lmms_eval
rules (MCA: exact match of the first word with '.' stripped; NA: MRA over thresholds .5:.95:.05; overall = mean of the
categories with the three object_rel_direction levels first averaged into one) on the full test set and the Debiased
subset (test_debiased.parquet ids). Groups: 'trained3' = mean of the categories present in the SIMS-VSI 3Q training data
(object_abs_distance, object_rel_direction, obj_appearance_order), 'other5' = mean of the remaining five.
Differences between arms: paired cluster bootstrap over scenes (all questions of a resampled scene come along; same
resample for every arm), 2000 replicates, 95% percentile CI and one-sided p = P(diff <= 0).
Only questions answered by every listed arm are used (the count is printed).
usage: python scripts/understand/qa/score_vsi.py --arms a0 base fmxyz fmgrid [--pairs fmxyz-base fmxyz-fmgrid base-a0]
"""
import argparse
import importlib.util
import json
import os

import numpy as np
import pandas as pd

PROJ = "/sfs/gpfs/tardis/project/sds-rise/ethan/interaction_aware"
VSI_ROOT = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/VSI-Bench"
EVAL = f"{PROJ}/outputs/understand/qa/eval"
DIRS = ["object_rel_direction_easy", "object_rel_direction_medium", "object_rel_direction_hard"]
CATS = ["object_counting", "object_abs_distance", "object_size_estimation", "room_size_estimation", "object_rel_distance",
        "object_rel_direction", "route_planning", "obj_appearance_order"]
TRAINED = ["object_abs_distance", "object_rel_direction", "obj_appearance_order"]


def vsi_utils():
    path = f"{PROJ}/external/VEGA-3D/src/lmms_eval/tasks/vsibench/utils.py"
    spec = importlib.util.spec_from_file_location("vsibench_utils", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def question_score(u, qtype, pred, gt):
    d = {"question_type": qtype, "ground_truth": gt}
    r = u.vsibench_process_results(d, [pred])["vsibench_score"]
    return float(r["accuracy"] if qtype in u.MCA_QUESTION_TYPES else r["MRA:.5:.95:.05"])


def aggregate(cat_means):
    """cat_means: dict qtype (10 raw types) -> array [...]; returns dict of the 8 categories + overall / trained3 / other5"""
    out = {c: cat_means[c] for c in CATS if c != "object_rel_direction"}
    out["object_rel_direction"] = sum(cat_means[d] for d in DIRS) / 3
    out["overall"] = sum(out[c] for c in CATS) / len(CATS)
    out["trained3"] = sum(out[c] for c in TRAINED) / len(TRAINED)
    out["other5"] = sum(out[c] for c in CATS if c not in TRAINED) / (len(CATS) - len(TRAINED))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=None, help="a-b pairs (default: every arm minus the first)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--eval_dir", default=EVAL)
    ap.add_argument("--out", default=f"{PROJ}/outputs/understand/qa/summary_vsi.txt")
    args = ap.parse_args()
    u = vsi_utils()
    docs = {d["id"]: d for d in map(json.loads, open(f"{VSI_ROOT}/test.jsonl"))}
    debiased = set(pd.read_parquet(f"{VSI_ROOT}/test_debiased.parquet")["id"].tolist())
    preds = {}
    for a in args.arms:
        fn = f"{args.eval_dir}/{a}/preds.jsonl"
        preds[a] = {r["id"]: r["prediction"] for r in map(json.loads, open(fn))} if os.path.exists(fn) else {}
    ids = sorted(set(docs).intersection(*[set(p) for p in preds.values()]))
    lines = [f"VSI-Bench, arms {args.arms}; {len(ids)} / {len(docs)} questions answered by every arm "
             f"({len([i for i in ids if i in debiased])} / {len(debiased)} of the Debiased subset)"]
    if not ids:
        print(lines[0])
        return
    qtypes = sorted({docs[i]["question_type"] for i in ids})
    score = {a: np.array([question_score(u, docs[i]["question_type"], preds[a][i], docs[i]["ground_truth"]) for i in ids])
             for a in args.arms}
    scene = np.array([f"{docs[i]['dataset']}/{docs[i]['scene_name']}" for i in ids])
    qt = np.array([docs[i]["question_type"] for i in ids])
    deb = np.array([i in debiased for i in ids])
    pairs = [p.split("-") for p in args.pairs] if args.pairs else [(a, args.arms[0]) for a in args.arms[1:]]
    rng = np.random.default_rng(0)
    for name, mask in (("full", np.ones(len(ids), bool)), ("debiased", deb)):
        if not mask.any():
            continue
        sc_names, sc_idx = np.unique(scene[mask], return_inverse=True)
        n_sc = len(sc_names)
        # per-scene sums / counts for each raw question type
        cnt = np.zeros((n_sc, len(qtypes)))
        sums = {a: np.zeros((n_sc, len(qtypes))) for a in args.arms}
        for j, t in enumerate(qtypes):
            sel = qt[mask] == t
            np.add.at(cnt[:, j], sc_idx[sel], 1)
            for a in args.arms:
                np.add.at(sums[a][:, j], sc_idx[sel], score[a][mask][sel])
        W = rng.multinomial(n_sc, np.ones(n_sc) / n_sc, size=args.n_boot).astype(float)  # [B, n_sc]
        full_w = np.ones((1, n_sc))

        def agg(a, w):
            c = w @ cnt
            m = np.where(c > 0, (w @ sums[a]) / np.maximum(c, 1e-9), np.nan)  # a type absent from a resample -> NaN
            cm = {t: m[:, j] for j, t in enumerate(qtypes)}
            for t in set(DIRS + CATS) - set(qtypes) - {"object_rel_direction"}:
                cm[t] = np.full(w.shape[0], np.nan)
            return aggregate(cm)

        point = {a: agg(a, full_w) for a in args.arms}
        boot = {a: agg(a, W) for a in args.arms}
        keys = CATS + ["overall", "trained3", "other5"]
        lines.append(f"\n=== {name} ({int(mask.sum())} questions, {n_sc} scenes) -- score x100")
        lines.append(f"{'':24s}" + "".join(f"{a:>10s}" for a in args.arms))
        for k in keys:
            lines.append(f"{k:24s}" + "".join(f"{100 * point[a][k][0]:10.2f}" for a in args.arms))
        lines.append(f"\n  paired differences (cluster bootstrap over scenes, {args.n_boot} reps): diff [95% CI] p(diff<=0)")
        for a, b in pairs:
            lines.append(f"  {a} - {b}:")
            for k in keys:
                d0 = 100 * (point[a][k][0] - point[b][k][0])
                db = 100 * (boot[a][k] - boot[b][k])
                db = db[np.isfinite(db)]
                if not len(db):
                    continue
                lo, hi = np.percentile(db, [2.5, 97.5])
                lines.append(f"    {k:24s} {d0:+7.2f} [{lo:+6.2f}, {hi:+6.2f}]  p={np.mean(db <= 0):.3f}")
    txt = "\n".join(lines)
    print(txt)
    with open(args.out, "w") as f:
        f.write(txt + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
