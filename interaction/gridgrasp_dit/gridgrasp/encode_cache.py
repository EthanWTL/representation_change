"""Cache what the GridGrasp DiT trains on, with the frozen Wan2.1 encoders (run in the position_geo_obs env: it has
diffusers, transformers, ftfy and PyAV).

  latents  <data>/latents/<shard>/<vid>.npy   float16 [16, 16, 24, 40] = (mu - latents_mean) / latents_std
           Wan2.1 VAE (diffusers, Wan-AI/Wan2.1-T2V-1.3B-Diffusers/vae from the HF cache): 4x temporal, 8x spatial,
           61 x 192 x 320 frames -> 16 x 24 x 40 latents. Same normalisation as world_model/shellgame/encode_latents.py.
  text     <data>/text_wan21/tokens.npy        float16 [N_tok, 4096], the real tokens of every unique prompt, concatenated
           <data>/text_wan21/index.json        {prompt: [offset, length]}; includes "" (the null prompt for CFG)
           Wan2.1 umT5-XXL encoder (models_t5_umt5-xxl-enc-bf16.pth + google/umt5-xxl tokenizer), loaded with the
           original Wan code (TrajCode/Wan2.1TwoTasks/wan/modules/t5.py), exactly as Wan2.1 encodes prompts.

  python encode_cache.py text
  python encode_cache.py latents [--claim]     # sbatch encode.slurm: every task claims shards of 1000 scenes
"""
import argparse
import importlib
import json
import os
import socket
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

DATA = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/GridGrasp30K"
WAN21 = "/project/sds-rise/ethan/TrajDataset/huggingface/hub/Wan2.1-T2V-1.3B"
WAN_MODULES = "/project/sds-rise/ethan/TrajCode/Wan2.1TwoTasks/wan/modules"


def read_video(path):
    import av
    c = av.open(path)
    fr = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    c.close()
    return fr


def load_t5(device):
    """Import t5.py / tokenizers.py from the Wan2.1 repo without executing wan/__init__.py (heavy imports)."""
    pkg = types.ModuleType("wan21mods")
    pkg.__path__ = [WAN_MODULES]
    sys.modules["wan21mods"] = pkg
    t5 = importlib.import_module("wan21mods.t5")
    return t5.T5EncoderModel(text_len=512, dtype=torch.bfloat16, device=device,
                             checkpoint_path=f"{WAN21}/models_t5_umt5-xxl-enc-bf16.pth",
                             tokenizer_path=f"{WAN21}/google/umt5-xxl")


@torch.no_grad()
def cache_text(args):
    rows = [json.loads(l) for l in open(f"{args.data}/index.jsonl")]
    extra = json.load(open(args.extra_prompts)) if args.extra_prompts else []
    prompts = [""] + sorted({r["prompt"] for r in rows} | set(extra))
    dev = torch.device("cuda")
    t5 = load_t5(dev)
    out = f"{args.data}/text_wan21"
    os.makedirs(out, exist_ok=True)
    chunks, index, off = [], {}, 0
    for i in range(0, len(prompts), 64):
        batch = prompts[i:i + 64]
        for p, e in zip(batch, t5(batch, dev)):
            e = e.float().cpu().numpy().astype(np.float16)
            index[p] = [off, len(e)]
            chunks.append(e)
            off += len(e)
    tokens = np.concatenate(chunks, 0)
    np.save(f"{out}/tokens.npy", tokens)
    json.dump(dict(index=index, encoder="Wan2.1 umT5-XXL (models_t5_umt5-xxl-enc-bf16.pth)", dim=4096,
                   null_prompt=""), open(f"{out}/index.json", "w"))
    lens = [v[1] for v in index.values()]
    print(f"{len(prompts)} prompts, {tokens.shape} tokens, length {min(lens)}-{max(lens)}")


def claim(d, name):
    os.makedirs(d, exist_ok=True)
    try:
        fd = os.open(f"{d}/{name}", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{socket.gethostname()} job {os.environ.get('SLURM_JOB_ID', '-')} pid {os.getpid()}\n".encode())
    os.close(fd)
    return True


@torch.no_grad()
def cache_latents(args):
    from diffusers import AutoencoderKLWan
    rows = [json.loads(l) for l in open(f"{args.data}/index.jsonl")]
    shards = sorted({r["video"].split("/")[1] for r in rows})
    vae = AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", subfolder="vae",
                                           torch_dtype=torch.float32).cuda().eval()
    mean = torch.tensor(vae.config.latents_mean, device="cuda").view(1, 16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device="cuda").view(1, 16, 1, 1, 1)
    pool = ThreadPoolExecutor(4)
    t_start = time.time()
    for sh in shards:
        if args.max_seconds and time.time() - t_start > args.max_seconds:
            break
        if args.claim and not claim(f"{args.data}/logs/latent_claims", sh):
            continue
        todo = [r for r in rows if r["video"].split("/")[1] == sh
                and not os.path.exists(f"{args.data}/latents/{sh}/{r['vid']}.npy")]
        os.makedirs(f"{args.data}/latents/{sh}", exist_ok=True)
        t0 = time.time()
        batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
        load = lambda bb: [read_video(f"{args.data}/{r['video']}") for r in bb]  # noqa: E731
        fut = pool.submit(load, batches[0]) if batches else None
        for bi, b in enumerate(batches):
            frames = fut.result()
            if bi + 1 < len(batches):
                fut = pool.submit(load, batches[bi + 1])  # decode the next batch while the GPU encodes this one
            x = torch.from_numpy(np.stack(frames)).cuda().permute(0, 4, 1, 2, 3).float().div_(127.5).sub_(1.0)
            z = (vae.encode(x).latent_dist.mean - mean) / std  # [B, 16, 16, 24, 40]
            z = z.half().cpu().numpy()
            for r, zi in zip(b, z):
                tmp = f"{args.data}/latents/{sh}/.{r['vid']}.npy"
                np.save(tmp, zi)
                os.replace(tmp, f"{args.data}/latents/{sh}/{r['vid']}.npy")
        print(f"shard {sh}: {len(todo)} videos in {time.time() - t0:.0f}s on {socket.gethostname()}", flush=True)


def _groups_one(args):
    data, r = args
    sh = r["video"].split("/")[1]
    dst = f"{data}/groups16/{sh}/{r['vid']}.npy"
    if os.path.exists(dst):
        return 0
    m = json.load(open(f"{data}/meta/{sh}/{r['vid']}.json"))
    idx = np.load(f"{data}/masks/{sh}/{r['vid']}.npz")["idx"]  # (61, 192, 320)
    F_, H, W = idx.shape
    T = (F_ - 1) // 4 + 1
    tgt = m["target"]["pass_index"]
    pair = m["pair_target"]["pass_index"] if m["pair_target"] else None
    g = np.zeros((T, H // 16, W // 16), np.int8)
    for o in m["objects"]:
        c = (idx == o["pass_index"]).reshape(F_, H // 16, 16, W // 16, 16).mean((2, 4))
        cov = np.empty((T, H // 16, W // 16), np.float32)
        cov[0] = c[0]
        for k in range(1, T):
            cov[k] = c[4 * k - 3: 4 * k + 1].mean(0)
        g[cov >= 0.5] = 1 if o["pass_index"] == tgt else 3 if o["pass_index"] == pair else 2
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.save(dst, g)
    return 1


def cache_groups(args):
    """groups16/<shard>/<vid>.npy int8 [16, 12, 20] per DiT token (16 px, latent k <- frames 4k-3..4k):
    1 = target, 2 = other object, 3 = the pair video's target (also an 'other' object), 0 = gripper / table / mixed."""
    from multiprocessing import Pool
    rows = [json.loads(l) for l in open(f"{args.data}/index.jsonl")]
    with Pool(args.procs) as pool:
        n = sum(pool.imap_unordered(_groups_one, [(args.data, r) for r in rows], chunksize=32))
    print("group maps written:", n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["text", "latents", "groups"])
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--extra-prompts", default="", help="JSON list of further prompts to encode (text)")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--claim", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=0)
    args = ap.parse_args()
    {"text": cache_text, "latents": cache_latents, "groups": cache_groups}[args.cmd](args)


if __name__ == "__main__":
    main()
