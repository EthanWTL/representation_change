#!/usr/bin/env python
"""Train one arm of the VSI-Bench downstream test on the fixed SIMS-VSI subset; single GPU, resumable in short SLURM jobs.

Fixed before running (identical for every arm): Qwen2.5-VL-3B-Instruct, LoRA r64 on the LLM (q/k/v/o/gate/up/down), the
new Wan merger + token-gated fusion trained in full (Wan arms only), ViT / Wan frozen; data = sims3q_10k_seed0.json in its
stored order, 16 frames per video (VEGA dataset code: every frame becomes one image), micro-batch 1, gradient accumulation
16 (625 optimizer steps for 10K samples), AdamW lr 1e-4, no weight decay, 20 warm-up steps then cosine to 0, grad-norm clip
1.0, bf16 autocast, seed 0.
Resume: <out>/ckpt.pt holds trainable params + optimizer + scheduler + cursor + RNG; the job stops itself before --budget
minutes. When all samples are seen it writes <out>/final_trainable.pt and prints a line starting with 'done'.
usage: python scripts/understand/qa/train_vsi.py --arm fmxyz --out outputs/understand/qa/runs/fmxyz [--max_samples 64]
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ARMS, QWEN, SIMS_ROOT, build_model, load_trainable, trainable_state  # noqa: E402

DATA = "/sfs/gpfs/tardis/project/sds-rise/ethan/interaction_aware/outputs/understand/qa/sims3q_10k_seed0.json"


class FixedOrder(torch.utils.data.Dataset):
    """VEGA LazySupervisedDataset on our fixed list; a fresh deep copy per item (its _get_item writes decoded frames back
    into the annotation dict, which would otherwise pile up in memory)"""

    def __init__(self, vega_ds, entries, start):
        self.ds, self.entries, self.start = vega_ds, entries, start

    def __len__(self):
        return len(self.entries) - self.start

    def __getitem__(self, k):
        e = copy.deepcopy(self.entries[self.start + k])
        for attempt in range(3):
            try:
                self.ds.list_data_dict = {0: copy.deepcopy(e)}
                return self.ds._get_item(0)
            except Exception as ex:  # noqa: BLE001
                print(f"sample {self.start + k} attempt {attempt}: {ex}", flush=True)
                time.sleep(1)
        raise RuntimeError(f"cannot load sample {self.start + k}")


def build_data(data, frames, use_gen):
    """VEGA LazySupervisedDataset + collator with the fixed settings of every arm (16 frames, each frame an image)"""
    from qwen_vl.data import data_dict as REG
    from qwen_vl.data.data_qwen import DataCollatorForSupervisedDataset, LazySupervisedDataset
    from transformers import AutoProcessor, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(QWEN, model_max_length=12800, padding_side="right", use_fast=False)

    class DA:
        pass

    da = DA()
    da.dataset_use = "sims3q_fixed"
    da.video_max_frames = da.video_min_frames = frames
    da.base_interval = 2
    da.max_pixels, da.min_pixels = 576 * 28 * 28, 16 * 28 * 28
    da.video_max_frame_pixels, da.video_min_frame_pixels = 1664 * 28 * 28, 256 * 28 * 28
    da.max_samples, da.data_flatten, da.model_type = -1, False, "qwen2.5vl"
    da.image_processor = AutoProcessor.from_pretrained(QWEN).image_processor
    da.use_generative_encoder = use_gen
    REG["sims3q_fixed"] = {"annotation_path": data, "data_path": SIMS_ROOT, "tag": "3d"}
    return LazySupervisedDataset(tokenizer=tokenizer, data_args=da), DataCollatorForSupervisedDataset(tokenizer=tokenizer)


def load_entries(data):
    entries = json.load(open(data))
    for e in entries:
        e["data_path"] = SIMS_ROOT
        e["tag"] = "3d"
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--budget", type=float, default=23.0, help="minutes of wall time for this job")
    ap.add_argument("--max_samples", type=int, default=0, help="smoke test: stop after this many samples (no final save)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(f"{args.out}/final_trainable.pt"):
        print("done (already finished)")
        return
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")
    entries = load_entries(args.data)
    n_total = len(entries)
    n_steps = math.ceil(n_total / args.accum)

    # ---------------------------------------------------------------- data (VEGA preprocessing, our order)
    vega_ds, collate = build_data(args.data, args.frames, ARMS[args.arm] is not None)

    # ---------------------------------------------------------------- model + optimiser (+ resume)
    model = build_model(args.arm, lora_r=args.lora_r, grad_ckpt=True).to(dev)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        return 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, n_steps - args.warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    cursor, step, log = 0, 0, []
    ck = f"{args.out}/ckpt.pt"
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cpu", weights_only=False)
        load_trainable(model, st["trainable"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        cursor, step, log = st["cursor"], st["step"], st["log"]
        torch.set_rng_state(st["rng_cpu"])
        torch.cuda.set_rng_state(st["rng_cuda"])
        print(f"resumed at sample {cursor} / step {step}", flush=True)
    print(f"arm {args.arm}: {n_tr / 1e6:.1f}M trainable params, {n_total} samples, {n_steps} steps; "
          f"setup {time.time() - t_start:.0f}s", flush=True)

    def save(final=False):
        st = dict(trainable=trainable_state(model), opt=opt.state_dict(), sched=sched.state_dict(), cursor=cursor, step=step,
                  log=log, rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state())
        torch.save(st, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        if final:
            torch.save(st["trainable"], f"{args.out}/final_trainable.pt")
            json.dump(log, open(f"{args.out}/train_log.json", "w"))
            os.remove(ck)

    loader = torch.utils.data.DataLoader(FixedOrder(vega_ds, entries, cursor), batch_size=1, shuffle=False, num_workers=3,
                                         collate_fn=collate, prefetch_factor=2)
    t_loop, n_seen, loss_acc, n_acc, last_sample_s = time.time(), 0, 0.0, 0, 0.0
    n_bad_loss, n_bad_step = (log[-1].get("n_bad_loss", 0), log[-1].get("n_bad_step", 0)) if log else (0, 0)
    opt.zero_grad(set_to_none=True)
    for batch in loader:
        ts = time.time()
        batch.pop("tag", None)
        batch = {k: (v.to(dev) if torch.is_tensor(v) else ([x.to(dev) for x in v] if isinstance(v, list) and v and
                                                             torch.is_tensor(v[0]) else v)) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch)
        if torch.isfinite(out.loss):
            (out.loss / args.accum).backward()
            loss_acc += float(out.loss)
            n_acc += 1
        else:  # never silently: printed and counted in the log
            n_bad_loss += 1
            print(f"non-finite loss at sample {cursor}: skipped", flush=True)
        cursor += 1
        n_seen += 1
        if cursor % args.accum == 0 or cursor == n_total:
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn):
                opt.step()
            else:
                n_bad_step += 1
                print(f"non-finite grad norm at step {step + 1}: optimiser step skipped", flush=True)
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log.append(dict(step=step, loss=loss_acc / max(n_acc, 1), grad_norm=float(gn), lr=sched.get_last_lr()[0],
                            n_bad_loss=n_bad_loss, n_bad_step=n_bad_step))
            if step % 5 == 0 or step <= 3:
                el = time.time() - t_loop
                print(f"step {step}/{n_steps} sample {cursor} loss {loss_acc / max(n_acc, 1):.4f} gn {float(gn):.2f} "
                      f"lr {sched.get_last_lr()[0]:.2e}  {el / n_seen:.2f} s/sample  mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G",
                      flush=True)
            loss_acc, n_acc = 0.0, 0
        last_sample_s = time.time() - ts
        if args.max_samples and n_seen >= args.max_samples:
            print(f"smoke test: {n_seen} samples, {(time.time() - t_loop) / n_seen:.2f} s/sample, "
                  f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            return
        # stop at an optimiser-step boundary before the time budget runs out
        if cursor % args.accum == 0 and (time.time() - t_start) / 60 + args.accum * max(last_sample_s, 1.0) / 60 * 1.3 > args.budget:
            save()
            print(f"budget reached at sample {cursor} / step {step}; saved", flush=True)
            return
    save(final=True)
    print(f"done: {step} steps, {(time.time() - t_start) / 60:.1f} min in this job", flush=True)


if __name__ == "__main__":
    main()
