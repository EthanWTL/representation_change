"""Train the GridGrasp text(+first frame)-to-video DiT with flow matching (same recipe as ../train.py).

  torchrun --standalone --nproc_per_node N gridgrasp/train.py --out /project/sds-rise/ethan/Finetune/gridgrasp/<run>
Re-running the same command resumes from <out>/last.pt. Defaults are sized for 80 GB GPUs (H100): 16 videos per GPU
(61 x 192 x 320 -> 16 x 12 x 20 = 3840 tokens each), bf16 autocast, no activation checkpointing.
--cond first: image-to-video, latent frame 0 is the clean first frame (t = 0, no loss); --cond none: text-to-video.
"""
import argparse
import contextlib
import copy
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))
from gg_data import DATA, GridGraspDataset, infinite_loader  # noqa: E402
from gg_model import GridGraspDiT, flow_matching_loss  # noqa: E402
from normuon import NorMuon  # noqa: E402  (world_model/normuon.py)


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DATA)
    ap.add_argument("--out", default="/project/sds-rise/ethan/Finetune/gridgrasp/ti2v_normuon")
    ap.add_argument("--batch-per-gpu", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--opt", default="normuon", choices=["normuon", "adamw"])
    ap.add_argument("--cond", default="first", choices=["first", "none"])
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--p-uncond", type=float, default=0.1, help="classifier-free guidance: drop the text")
    ap.add_argument("--text-len", type=int, default=64)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--dim", type=int, default=1152)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--keep-every", type=int, default=10000)
    ap.add_argument("--max-minutes", type=float, default=0, help="save and exit after this long (SLURM time limit)")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--init", default="", help="start from this checkpoint (model, EMA, optimizer, step)")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step (1 GPU x 16 x 2 = 32)")
    # group-variance objective (doc/interaction_variance_design.txt): L = 1 - B/T, A = target tokens,
    # B = tokens of the other objects, per latent frame, on per-token LayerNorm'd block outputs
    ap.add_argument("--bt-weight", type=float, default=0.0)
    ap.add_argument("--bt-layers", default="5,7")
    ap.add_argument("--bt-frames", default="0-11", help="latent frames (pre-contact: 0-11; contact is latent 12)")
    # 3D objective (interaction_aware feat3d): L = 1 - linear CKA(LN(h), camera xyz) over the usable static-scene tokens
    # of the pre-contact frames (one xyz map per scene, gripper tokens excluded); needs Dataset/GridGrasp30K/xyz16
    ap.add_argument("--cka-weight", type=float, default=0.0)
    ap.add_argument("--cka-layers", default="5,7")
    ap.add_argument("--cka-frames", default="0-11")
    ap.add_argument("--xyz-only", action="store_true", help="train only on videos that have xyz16 (implied by --cka-weight)")
    return ap.parse_args(argv)


def setup(seed):
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if world > 1:
        dist.init_process_group("nccl")
    torch.manual_seed(seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return rank, world


def build(args, world):
    model = GridGraspDiT(dim=args.dim, num_heads=args.dim // 72, ffn_dim=4 * args.dim, num_layers=args.layers,
                         grad_ckpt=args.grad_ckpt).cuda()
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    if args.opt == "normuon":  # Linear weight matrices -> NorMuon, everything else (bias, norms, modulation, conv) -> AdamW
        mats = [m.weight for m in model.modules() if isinstance(m, nn.Linear)]
        ids = {id(w) for w in mats}
        opt = NorMuon(mats, [p for p in model.parameters() if id(p) not in ids], lr=args.lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    fwd = torch.compile(model) if args.compile else model
    if world > 1:
        fwd = DDP(fwd, device_ids=[torch.cuda.current_device()])
    return model, fwd, ema, opt


@torch.no_grad()
def update_ema(ema, model, decay):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)


def drop_text(text, null, p):
    keep = (torch.rand(text.shape[0], 1, 1, device=text.device) >= p).to(text.dtype)
    return text * keep + null * (1 - keep)


def token_ln(x):
    x = x.float()
    return (x - x.mean(-1, keepdim=True)) * torch.rsqrt(x.var(-1, keepdim=True, unbiased=False) + 1e-6)


def bt_loss(feats, groups, frames):
    """feats {layer: [B, L, D]} block outputs, groups [B, T, h, w] (1 target, 2/3 other object). Returns the loss
    mean_{layer, sample, frame}(1 - B/T) over frames where both groups are present, and the mean R."""
    Bn, T = groups.shape[:2]
    g = groups.view(Bn, T, -1)[:, frames]
    a = (g == 1).float()
    b = ((g == 2) | (g == 3)).float()
    na, nb = a.sum(-1), b.sum(-1)
    valid = ((na > 0) & (nb > 0)).float()
    n = (na + nb).clamp(min=1)
    w = a + b
    losses, rs = [], []
    for h in feats.values():
        h = token_ln(h).view(Bn, T, -1, h.shape[-1])[:, frames]  # [B, F, Lf, D]
        mu_a = (h * a[..., None]).sum(2) / na.clamp(min=1)[..., None]
        mu_b = (h * b[..., None]).sum(2) / nb.clamp(min=1)[..., None]
        mu = (h * w[..., None]).sum(2) / n[..., None]
        tot = (((h - mu[:, :, None]) ** 2).sum(-1) * w).sum(-1) / n
        pa = na / n
        btw = pa * ((mu_a - mu) ** 2).sum(-1) + (1 - pa) * ((mu_b - mu) ** 2).sum(-1)
        R = btw / (tot + 1e-6)
        k = valid.sum().clamp(min=1)
        losses.append(((1 - R) * valid).sum() / k)
        rs.append((R * valid).sum() / k)
    return sum(losses) / len(losses), (sum(rs) / len(rs)).detach()


def cka_loss(feats, xyz, valid, frames):
    """feats {layer: [B, L, D]}, xyz [B, h, w, 3], valid [B, T, h, w]. Returns mean_{layer, sample}(1 - CKA) and the
    mean CKA; CKA = linear CKA between the LN'd tokens and their xyz over the sample's usable tokens of `frames`."""
    Bn, T = valid.shape[:2]
    F_ = len(frames)
    losses, ckas = [], []
    for h in feats.values():
        h = token_ln(h).view(Bn, T, -1, h.shape[-1])[:, frames]  # [B, F, hw, D]
        for b in range(Bn):
            m = valid[b, frames].reshape(F_, -1)
            if m.sum() < 50:
                continue
            X = h[b][m]
            Y = xyz[b].reshape(1, -1, 3).expand(F_, -1, -1)[m].float()
            X, Y = X - X.mean(0), Y - Y.mean(0)
            c = (X.t() @ Y).pow(2).sum() / ((X.t() @ X).pow(2).sum().sqrt() * (Y.t() @ Y).pow(2).sum().sqrt() + 1e-12)
            losses.append(1 - c)
            ckas.append(c.detach())
    if not losses:
        z = torch.zeros((), device=valid.device)
        return z, z
    return torch.stack(losses).mean(), torch.stack(ckas).mean()


def save(path, model, ema, opt, step, args):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                "args": vars(args)}, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def val_loss(fwd, ds, null, args, n=64):
    """FM loss of the current model on a fixed val subset, fixed noise (comparable across steps)."""
    g = torch.Generator().manual_seed(1234)
    idx = torch.randperm(len(ds), generator=g)[:n].tolist()
    devs = torch.random.fork_rng(devices=[torch.cuda.current_device()])
    tot = 0.0
    with devs:
        torch.manual_seed(1234)
        for i in range(0, n, 8):
            b = [ds[j] for j in idx[i:i + 8]]
            x0 = torch.stack([s["latent"] for s in b]).cuda().float()
            ctx = torch.stack([s["text"] for s in b]).cuda().float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tot += flow_matching_loss(fwd, x0, ctx, args.shift, args.cond == "first").item() * len(b)
    return tot / n


def main():
    args = get_args()
    rank, world = setup(args.seed)
    model, fwd, ema, opt = build(args, world)
    out, step = Path(args.out), 0
    src = out / "last.pt" if (out / "last.pt").exists() else (Path(args.init) if args.init else None)
    if src is not None:
        ck = torch.load(src, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        if rank == 0:
            print(f"loaded {src} (step {step})", flush=True)
    bt_layers = [int(x) for x in args.bt_layers.split(",")] if args.bt_weight > 0 else []
    f0, f1 = (int(x) for x in args.bt_frames.split("-"))
    bt_frames = list(range(f0, f1 + 1))
    cka_layers = [int(x) for x in args.cka_layers.split(",")] if args.cka_weight > 0 else []
    f0, f1 = (int(x) for x in args.cka_frames.split("-"))
    cka_frames = list(range(f0, f1 + 1))
    feats = {}
    for l in sorted(set(bt_layers) | set(cka_layers)):  # keep the block outputs (with grad) for the extra losses
        model.blocks[l].register_forward_hook(lambda m, i, o, l=l: feats.__setitem__(l, o))
    use_xyz = args.xyz_only or args.cka_weight > 0
    ds = GridGraspDataset(args.root, "train", args.text_len, groups=args.bt_weight > 0, xyz=use_xyz)
    vds = GridGraspDataset(args.root, "val", args.text_len)
    null = ds.text("").cuda().float()[None]  # [1, text_len, 4096], the T5 embedding of ""
    batches = infinite_loader(ds, args.batch_per_gpu, args.workers, rank, world, seed=args.seed + step)
    nparams = sum(p.numel() for p in model.parameters())
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        use_wandb = not args.no_wandb
        if use_wandb:
            try:
                import wandb
                idf = out / "wandb_id"
                if not idf.exists():
                    idf.write_text(wandb.util.generate_id())
                wandb.init(project="gridgrasp", name=out.name, id=idf.read_text(), resume="allow", dir=str(out),
                           config=vars(args))
            except Exception as ex:  # noqa: BLE001
                print("wandb disabled:", ex, flush=True)
                use_wandb = False
        print(f"{world} GPU x {args.batch_per_gpu} x accum {args.accum} = batch {world * args.batch_per_gpu * args.accum}, "
              f"{len(ds)} train / {len(vds)} val "
              f"videos, {nparams / 1e6:.1f}M params, opt {args.opt}, cond {args.cond}, start at step {step}", flush=True)
    t_start, t0, losses, bt_hist, cka_hist = time.time(), time.time(), [], [], []
    while step < args.steps:
        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        fms = []
        for micro in range(args.accum):  # gradient accumulation: same optimizer step as accum x the batch
            b = next(batches)
            x0 = b["latent"].cuda(non_blocking=True).float()
            ctx = drop_text(b["text"].cuda(non_blocking=True).float(), null, args.p_uncond)
            sync = contextlib.nullcontext() if (world == 1 or micro == args.accum - 1) else fwd.no_sync()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = flow_matching_loss(fwd, x0, ctx, args.shift, args.cond == "first")
                fms.append(loss.item())
                if bt_layers:
                    lbt, rmean = bt_loss({l: feats[l] for l in bt_layers}, b["groups"].cuda(non_blocking=True), bt_frames)
                    loss = loss + args.bt_weight * lbt
                    bt_hist.append((lbt.item(), rmean.item()))
                if cka_layers:
                    lck, cmean = cka_loss({l: feats[l] for l in cka_layers}, b["xyz"].cuda(non_blocking=True),
                                          b["xyz_valid"].cuda(non_blocking=True), cka_frames)
                    loss = loss + args.cka_weight * lck
                    cka_hist.append(cmean.item())
                feats.clear()
                (loss / args.accum).backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        update_ema(ema, model, args.ema)
        losses.append(sum(fms) / len(fms))
        step += 1
        if step % args.log_every == 0:
            if rank == 0:
                dt = (time.time() - t0) / len(losses)
                l = sum(losses) / len(losses)
                mem = torch.cuda.max_memory_allocated() / 2 ** 30
                bt = ""
                log = {"loss": l, "grad_norm": gn.item(), "lr": lr, "s_per_step": dt, "peak_mem_gib": mem}
                if bt_hist:
                    lb, rb = (sum(x) / len(bt_hist) for x in zip(*bt_hist))
                    bt = f" | bt_loss {lb:.4f} R {rb:.4f}"
                    log.update(bt_loss=lb, bt_R=rb)
                if cka_hist:
                    ck_ = sum(cka_hist) / len(cka_hist)
                    bt += f" | CKA {ck_:.4f}"
                    log.update(cka=ck_)
                print(f"step {step} | loss {l:.4f}{bt} | grad_norm {gn.item():.2f} | lr {lr:.2e} | {dt:.2f} s/step | "
                      f"{world * args.batch_per_gpu * args.accum / dt:.1f} videos/s | peak mem {mem:.1f} GiB", flush=True)
                if use_wandb:
                    wandb.log(log, step=step)
            losses, t0 = [], time.time()
            bt_hist.clear()
            cka_hist.clear()
        if rank == 0 and step % args.val_every == 0:
            vl = val_loss(model, vds, null, args)
            ve = val_loss(ema, vds, null, args)
            print(f"step {step} | val loss {vl:.4f} | val loss (EMA) {ve:.4f}", flush=True)
            if use_wandb:
                wandb.log({"val_loss": vl, "val_loss_ema": ve}, step=step)
        stop = bool(args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes)
        if world > 1 and args.max_minutes:  # every rank must stop at the same step (rank 0 decides)
            flag = torch.tensor([int(stop)], device="cuda")
            dist.broadcast(flag, 0)
            stop = bool(flag.item())
        if rank == 0 and (step % args.save_every == 0 or stop or step == args.steps):
            save(out / "last.pt", model, ema, opt, step, args)
        if rank == 0 and step % args.keep_every == 0:
            torch.save({"ema": ema.state_dict(), "step": step, "args": vars(args)}, out / f"ema_{step:06d}.pt")
        if stop:
            if rank == 0:
                print(f"time budget used at step {step}, saved last.pt", flush=True)
            break
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
