"""Fine-tune Wan2.1-T2V-1.3B so that 3D position is the most prominent thing in a middle layer.
Goal: the PCA top-3 of one image's token features at layer L should match the tokens' camera-space xyz.

Model:
  - Wan2.1-T2V-1.3B, frozen.
  - LoRA (rank r) on attn1 q/k/v/out and the FFN of blocks 0..L. Blocks after L stay frozen; the FM gradient still
    flows through them.
Input: one view as a 1-frame video (T = 1 -> 30x52 tokens), empty-prompt T5 embedding (as in all our read-outs).
Loss per step:
  FM : flow matching, v = eps - z0, sigma ~ U(0, 1); keeps the generator working.
  3D : 1 - linear CKA( LN(h_L), xyz ), on the valid tokens of each sample with sigma <= 0.6.
       h_L is the block-L output (residual stream); LN is per-token LayerNorm without affine, as in the PCA read-out.
       xyz are the camera-space token coordinates. Both are centred. CKA = 1 means h_L's Gram matrix equals the xyz
       Gram up to scale, i.e. the feature geometry IS the 3D geometry (PCA top-3 = rotated, scaled xyz).
  total = FM + lam * 3D
Eval every --eval_every steps, on held-out houses (scripts/feat3d/test_houses.txt), at sigma = 0.3 with fixed noise:
  - CKA;
  - PCA top-3 -> xyz similarity-Procrustes R^2;
  - |corr| of the best PC per axis;
  - FM loss at sigma 0.1 / 0.3 / 0.6 / 0.9, to watch the generator.

usage: CUDA_VISIBLE_DEVICES=.. python scripts/feat3d/train3d.py --out outputs/feat3d/train3d/run1 --lam 1.0
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
MODEL = "/sfs/gpfs/tardis/project/sds-rise/ethan/Models/Wan/Wan2.1-T2V-1.3B-Diffusers"
TEXT_CACHE = f"{PROJ}/outputs/cache/text_empty.pt"


class LoRALinear(nn.Module):
    enabled = True  # set False to run the frozen base model (teacher for the output-preservation term)

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        if not LoRALinear.enabled:
            return self.base(x)
        return self.base(x) + ((x.float() @ self.A.t()) @ self.B.t() * self.scale).to(x.dtype)


def add_lora(model, upto, r, alpha):
    params = []
    for i in range(upto + 1):
        blk = model.blocks[i]
        for parent, name in [(blk.attn1, "to_q"), (blk.attn1, "to_k"), (blk.attn1, "to_v"), (blk.attn1.to_out, "0"),
                             (blk.ffn.net[0], "proj"), (blk.ffn.net, "2")]:
            base = getattr(parent, name) if name != "0" and name != "2" else parent[int(name)]
            lora = LoRALinear(base, r, alpha).to(base.weight.device)
            if name in ("0", "2"):
                parent[int(name)] = lora
            else:
                setattr(parent, name, lora)
            params += [lora.A, lora.B]
    return params


def lora_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B")}


def token_ln(x):
    x = x.float()
    return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True, unbiased=False) + 1e-6)


def cka(X, Y):
    """linear CKA between X (n, D) and Y (n, 3); both centred inside."""
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    xy = (X.t() @ Y).pow(2).sum()
    xx = (X.t() @ X).pow(2).sum().sqrt()
    yy = (Y.t() @ Y).pow(2).sum().sqrt()
    return xy / (xx * yy + 1e-12)


def load_split(data, houses):
    lat, xyz, val = [], [], []
    for h in houses:
        f = os.path.join(data, h, "train3d.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        lat.append(z["lat"])
        xyz.append(z["xyz"])
        val.append(z["valid"])
    return (torch.from_numpy(np.concatenate(lat)), torch.from_numpy(np.concatenate(xyz)), torch.from_numpy(np.concatenate(val)))


@torch.no_grad()
def evaluate(model, hook, text, data, dev, layer, n_max=120, seed=123):
    lat, xyz, val = data
    idx = np.linspace(0, len(lat) - 1, min(n_max, len(lat))).round().astype(int)
    g = torch.Generator(device=dev).manual_seed(seed)
    res = {"cka": [], "proc_r2": [], "corr_lat": [], "corr_up": [], "corr_depth": []}
    fm = {s: [] for s in (0.1, 0.3, 0.6, 0.9)}
    pres = {s: [] for s in fm}
    for s in fm:
        for b in range(0, len(idx), 8):
            ii = idx[b : b + 8]
            z0 = lat[ii].to(dev).float()
            eps = torch.randn(z0.shape, generator=g, device=dev)
            zt = (1 - s) * z0 + s * eps
            t = torch.full((len(ii),), s * 1000.0, device=dev)
            out = model(hidden_states=zt.to(torch.bfloat16), timestep=t, encoder_hidden_states=text.expand(len(ii), -1, -1),
                        return_dict=False)[0]
            fm[s].append(((out.float() - (eps - z0)) ** 2).mean(dim=(1, 2, 3, 4)).cpu())
            H_keep = hook["h"]
            LoRALinear.enabled = False
            base_out = model(hidden_states=zt.to(torch.bfloat16), timestep=t, encoder_hidden_states=text.expand(len(ii), -1, -1),
                             return_dict=False)[0]
            LoRALinear.enabled = True
            hook["h"] = H_keep
            pres[s].append(((out.float() - base_out.float()) ** 2).mean(dim=(1, 2, 3, 4)).cpu())
            if s != 0.3:
                continue
            H = hook["h"]
            for j, k in enumerate(ii):
                m = val[k].reshape(-1).to(dev)
                X = token_ln(H[j])[m]
                Y = xyz[k].reshape(-1, 3).to(dev)[m]
                res["cka"].append(float(cka(X, Y)))
                Xc = X - X.mean(0)
                U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
                Z = (Xc @ Vh[:3].t()).double().cpu().numpy()
                Yn = Y.double().cpu().numpy()
                Yc = Yn - Yn.mean(0)
                Zc = Z - Z.mean(0)
                u, sv, vt = np.linalg.svd(Zc.T @ Yc)
                sc = sv.sum() / (Zc**2).sum()
                A = sc * Zc @ (u @ vt)
                res["proc_r2"].append(float(1 - ((A - Yc) ** 2).sum() / (Yc**2).sum()))
                C = np.abs(np.corrcoef(np.c_[Z, Yn].T)[:3, 3:])
                res["corr_lat"].append(float(C[:, 0].max()))
                res["corr_up"].append(float(C[:, 1].max()))
                res["corr_depth"].append(float(C[:, 2].max()))
    out = {k: round(float(np.mean(v)), 4) for k, v in res.items()}
    out.update({f"fm_{s}": round(float(torch.cat(v).mean()), 5) for s, v in fm.items()})
    out.update({f"pres_{s}": round(float(torch.cat(v).mean()), 6) for s, v in pres.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=f"{PROJ}/data/hssd_views")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--sigma_max_3d", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fm_weight", type=float, default=1.0)
    ap.add_argument("--pres_weight", type=float, default=0.0, help="output preservation vs the frozen base model")
    ap.add_argument("--real", default="", help="npz of real-photo latents, used for the preservation term only")
    ap.add_argument("--real_bs", type=int, default=4)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)
    dev = torch.device("cuda")
    from diffusers import WanTransformer3DModel

    model = WanTransformer3DModel.from_pretrained(MODEL, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev)
    model.requires_grad_(False)
    params = add_lora(model, args.layer, args.rank, args.rank)
    print(f"LoRA params: {sum(p.numel() for p in params) / 1e6:.1f} M on blocks 0..{args.layer}", flush=True)
    hook = {}
    model.blocks[args.layer].register_forward_hook(lambda m, i, o: hook.__setitem__("h", o if torch.is_tensor(o) else o[0]))
    text = torch.load(TEXT_CACHE).to(dev, torch.bfloat16)
    test_h = [l.strip() for l in open(f"{HERE}/test_houses.txt") if l.strip()]
    all_h = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(args.data, "*", "train3d.npz")))
    train_h = [h for h in all_h if h not in test_h]
    tr = load_split(args.data, train_h)
    te = load_split(args.data, [h for h in all_h if h in test_h])
    print(f"train {len(tr[0])} views from {len(train_h)} houses; test {len(te[0])} views", flush=True)
    real = torch.from_numpy(np.load(args.real)["lat"]) if args.real else None
    if real is not None:
        print(f"real photos for preservation: {len(real)}", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    ev = evaluate(model, hook, text, te, dev, args.layer)
    print("eval step 0", ev, flush=True)
    log.write(json.dumps(dict(step=0, **ev)) + "\n")
    log.flush()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    for step in range(1, args.steps + 1):
        ii = rng.integers(0, len(tr[0]), args.bs)
        z0 = tr[0][ii].to(dev).float()
        if real is not None and args.pres_weight > 0:
            z0 = torch.cat([z0, real[rng.integers(0, len(real), args.real_bs)].to(dev).float()])
        nb = len(z0)
        sig = torch.rand(nb, device=dev)
        eps = torch.randn_like(z0)
        zt = (1 - sig.view(-1, 1, 1, 1, 1)) * z0 + sig.view(-1, 1, 1, 1, 1) * eps
        if args.pres_weight > 0:
            with torch.no_grad():
                LoRALinear.enabled = False
                v_teacher = model(hidden_states=zt.to(torch.bfloat16), timestep=sig * 1000.0,
                                  encoder_hidden_states=text.expand(nb, -1, -1), return_dict=False)[0].float()
                LoRALinear.enabled = True
        out = model(hidden_states=zt.to(torch.bfloat16), timestep=sig * 1000.0,
                    encoder_hidden_states=text.expand(nb, -1, -1), return_dict=False)[0]
        l_fm = ((out[: args.bs].float() - (eps - z0)[: args.bs]) ** 2).mean()
        l_pres = ((out.float() - v_teacher) ** 2).mean() if args.pres_weight > 0 else torch.zeros((), device=dev)
        H = hook["h"]
        l3, n3 = 0.0, 0
        for j, k in enumerate(ii):
            if sig[j] > args.sigma_max_3d:
                continue
            m = tr[2][k].reshape(-1).to(dev)
            if m.sum() < 50:
                continue
            l3 = l3 + (1 - cka(token_ln(H[j])[m], tr[1][k].reshape(-1, 3).to(dev)[m]))
            n3 += 1
        l3 = l3 / max(n3, 1)
        loss = args.fm_weight * l_fm + args.pres_weight * l_pres + args.lam * l3
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0:
            rec = dict(step=step, fm=round(float(l_fm), 5), pres=round(float(l_pres), 6), l3d=round(float(l3), 4), n3d=n3,
                       sec=round(time.time() - t0))
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, hook, text, te, dev, args.layer)
            print(f"eval step {step}", ev, flush=True)
            log.write(json.dumps(dict(step=step, **ev)) + "\n")
            log.flush()
            torch.save(lora_state(model), os.path.join(args.out, f"lora_{step}.pt"))
    print("done", args.out)


if __name__ == "__main__":
    main()
