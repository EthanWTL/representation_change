#!/usr/bin/env python
"""VSI-Bench evaluation of one arm (VEGA-3D vgllm protocol, own resumable loop): 32 frames per video (np.linspace, all
frames if shorter), every frame preprocessed as in lmms_eval/models/vgllm.py (load_and_preprocess_images, 28-px crop),
system prompt 'You are a helpful assistant.', prompt = vsibench_doc_to_text (pre / post prompts of the default config),
greedy decoding, max_new_tokens 16. Questions are processed grouped by video (the Wan features of the 32 frames are computed
once per video); predictions are appended to <out>/preds.jsonl, so the job can be re-run until it prints 'done'.
--trainable: final_trainable.pt of train_vsi.py (omit for the untrained model).
usage: python scripts/understand/qa/eval_vsi.py --arm fmxyz --trainable outputs/understand/qa/runs/fmxyz/final_trainable.pt \
         --out outputs/understand/qa/eval/fmxyz [--limit 20]
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ARMS, QWEN, VSI_ROOT, build_model, load_trainable  # noqa: E402


def vsi_utils():
    """lmms_eval/tasks/vsibench/utils.py loaded from its file (importing the lmms_eval package pulls in openai etc.)"""
    import importlib.util

    path = f"{os.path.dirname(os.path.abspath(__file__))}/../../../external/VEGA-3D/src/lmms_eval/tasks/vsibench/utils.py"
    spec = importlib.util.spec_from_file_location("vsibench_utils", os.path.abspath(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--trainable", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--budget", type=float, default=23.0)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: number of questions")
    ap.add_argument("--lora_r", type=int, default=64)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    import decord
    vsibench_doc_to_text = vsi_utils().vsibench_doc_to_text
    from PIL import Image
    from qwen_vl.data.utils import load_and_preprocess_images  # the one lmms_eval/models/vgllm.py uses (takes PIL)
    from transformers import AutoProcessor

    docs = [json.loads(l) for l in open(f"{VSI_ROOT}/test.jsonl")]
    docs.sort(key=lambda d: (d["dataset"], str(d["scene_name"]), d["id"]))
    if args.limit:
        docs = docs[: args.limit]
    fn = f"{args.out}/preds.jsonl"
    done_ids = {json.loads(l)["id"] for l in open(fn)} if os.path.exists(fn) else set()
    todo = [d for d in docs if d["id"] not in done_ids]
    print(f"{len(docs)} questions, {len(todo)} to do", flush=True)
    if not todo:
        print("done (nothing left)")
        return
    dev = torch.device("cuda")
    model = build_model(args.arm, lora_r=args.lora_r, grad_ckpt=False)
    if args.trainable:
        n = load_trainable(model, torch.load(args.trainable, map_location="cpu"))
        print(f"loaded {n} trained tensors from {args.trainable}", flush=True)
    model = model.to(dev).eval()
    model.config.use_cache = True
    base = model.get_base_model()
    base.config.use_cache = True
    proc = AutoProcessor.from_pretrained(QWEN)
    tok = proc.tokenizer
    patch, merge = proc.image_processor.patch_size, proc.image_processor.merge_size
    # one-video memo for the Wan tower (questions are grouped by video)
    if ARMS[args.arm] is not None:
        tower = base.generative_encoder.tower
        orig = tower._forward_single_video
        memo = {}

        def cached(frames, device):
            key = (tuple(frames.shape), hashlib.md5(frames[:, :, ::7, ::7].float().cpu().numpy().tobytes()).hexdigest())
            if key not in memo:
                memo.clear()
                memo[key] = orig(frames, device)
            return memo[key]

        tower._forward_single_video = cached
    # one-video memo for the Qwen ViT as well (deterministic in eval mode; the frames are the same for every question of
    # a video, only the text differs)
    vis = base.visual
    vis_orig = vis.forward
    vmemo = {}

    def vis_cached(pixel_values, grid_thw=None, **kwargs):
        key = (tuple(pixel_values.shape), tuple(grid_thw.flatten().tolist()),
               hashlib.md5(pixel_values[::97].float().cpu().numpy().tobytes()).hexdigest())
        if key not in vmemo:
            vmemo.clear()
            vmemo[key] = vis_orig(pixel_values, grid_thw=grid_thw, **kwargs)
        return vmemo[key]

    vis.forward = vis_cached
    kw = {"pre_prompt": "", "mca_post_prompt": "Answer with the option's letter from the given choices directly.",
          "na_post_prompt": "Please answer the question using a single word or phrase."}
    cur_video, frames_pil = None, None
    f_out = open(fn, "a")
    t_loop, n_new = time.time(), 0
    for d in todo:
        ts = time.time()
        video = f"{VSI_ROOT}/{d['dataset']}/{d['scene_name']}.mp4"
        if video != cur_video:
            vr = decord.VideoReader(video)
            n = len(vr)
            idx = np.arange(n) if n < args.frames else np.linspace(0, n - 1, args.frames).astype(int)
            frames_pil = [Image.fromarray(vr[int(i)].asnumpy()).convert("RGB") for i in idx]
            imgs = []
            for im in frames_pil:
                x = load_and_preprocess_images([im])[0]
                _, h, w = x.shape
                if (w // patch) % merge > 0:
                    w = w - (w // patch) % merge * patch
                if (h // patch) % merge > 0:
                    h = h - (h // patch) % merge * patch
                imgs.append(x[:, :h, :w])
            cur_video = video
        context = vsibench_doc_to_text(d, kw)
        messages = [[{"role": "system", "content": "You are a helpful assistant."},
                     {"role": "user", "content": [{"type": "image", "image": im} for im in frames_pil] + [{"type": "text", "text": context}]}]]
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=text, images=[copy.deepcopy(x) for x in imgs], videos=None, padding=True, return_tensors="pt",
                      do_rescale=False)
        if ARMS[args.arm] is not None:
            inputs["geometry_encoder_inputs"] = [torch.stack(imgs).to(dev)]
        inputs = inputs.to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            cont = model.generate(**inputs, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, do_sample=False,
                                  num_beams=1, max_new_tokens=16, use_cache=True)
        ans = proc.batch_decode([cont[0][inputs.input_ids.shape[1]:]], skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)[0]
        rec = dict(id=d["id"], question_type=d["question_type"], dataset=d["dataset"], scene_name=str(d["scene_name"]),
                   prediction=ans, ground_truth=d["ground_truth"])
        f_out.write(json.dumps(rec) + "\n")
        f_out.flush()
        n_new += 1
        if n_new <= 3 or n_new % 100 == 0:
            print(f"[{n_new}/{len(todo)}] {d['question_type']}: pred {ans!r} gt {d['ground_truth']!r}  "
                  f"{(time.time() - t_loop) / n_new:.2f} s/q", flush=True)
        if (time.time() - t0) / 60 + 3 * (time.time() - ts) / 60 > args.budget:
            print(f"budget reached after {n_new} questions", flush=True)
            return
    print(f"done: {n_new} new predictions, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
