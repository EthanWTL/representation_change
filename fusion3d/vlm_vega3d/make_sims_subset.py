#!/usr/bin/env python
"""Fixed training subset for the VSI-Bench downstream test: N questions from SIMS-VSI 3Q (38,725), seeded, in the VEGA-3D /
VG-LLM annotation format (the leading <image> of SIMS becomes <video>, which the VEGA dataset expands into one <image> per
sampled frame). Every arm trains on exactly this list in exactly this order.
usage: python scripts/understand/qa/make_sims_subset.py --n 10000 --seed 0
"""
import argparse
import collections
import json

import numpy as np
import pandas as pd

SIMS = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/SIMS-VSI"
OUT = "/sfs/gpfs/tardis/project/sds-rise/ethan/interaction_aware/outputs/understand/qa"

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=10000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
d = pd.read_parquet(f"{SIMS}/sims_vsi_3q_40k.parquet")
rng = np.random.RandomState(args.seed)
idx = rng.permutation(len(d))[: args.n]  # the permutation order is also the training order
out = []
for i in idx:
    r = d.iloc[int(i)]
    conv = [dict(c) for c in r["conversations"]]
    assert conv[0]["from"] == "human" and conv[0]["value"].startswith("<image>"), conv[0]["value"][:40]
    conv[0]["value"] = "<video>\n" + conv[0]["value"][len("<image>"):]
    out.append(dict(id=r["id"], video=r["video"], conversations=[{"from": c["from"], "value": c["value"]} for c in conv],
                    question_type=r["question_type"], fmt=r["fmt"]))
json.dump(out, open(f"{OUT}/sims3q_{args.n // 1000}k_seed{args.seed}.json", "w"))
print(len(out), collections.Counter(o["question_type"] for o in out), len({o["video"] for o in out}), "videos")
print(out[0])
