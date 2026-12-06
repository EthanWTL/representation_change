"""Phase 2 (video): fine-tune Wan2.1-T2V-1.3B so that, for a whole CLIP, the PCA top-3 of the layer-L token features
is every token's 3D position in ONE frame: the first frame's camera. Then the static room stays put while the camera
moves, and moving objects move in the cloud.

Model: as in train3d.py (LoRA r on attn1 q/k/v/out + FFN of blocks 0..L), optionally started from a phase-1 LoRA.
Data:
  - synthetic clips, 33 frames -> 9 latent frames x 30x52 tokens (data/hssd_clips, prep4d.py): latents, per-token xyz
    in the first-frame camera, valid mask;
  - phase-1 stills (data/hssd_views, prep3d.py), so that single images keep working;
  - real clips (data/real_lat/real_clips.npz: DL3DV + SSv2), used only to keep the generator unchanged.
  Train/test split by house (scripts/feat3d/test_houses.txt).
Loss per step (the gradients of the parts are accumulated):
  3D clip : 1 - linear CKA( LN(h_L), xyz ) over ALL valid tokens of a clip (all latent frames together), sigma <= 0.6.
            h_L comes from a forward that stops after block L (blocks 0..L only, checkpointed).
  3D still: the same on single views (1-frame input), weight --lam_still.
  pres    : || v_LoRA - v_base ||^2 on one clip per step (alternately synthetic / real), sigma ~ U(0, 1); the base
            model is the same network with LoRA switched off.
  total = lam * 3D clip + lam_still * 3D still + pres_weight * pres
Eval every --eval_every steps on held-out clips at sigma 0.3, fixed noise:
  - clip CKA; clip R^2 = similarity-Procrustes fit of the joint PCA top-3 (all tokens of the clip) to the true xyz;
  - frame-0 R^2 (the first latent frame alone: PCA of its tokens vs its xyz);
  - movers, after the clip alignment: centroid error (m) and displacement R^2 (pred vs true motion since the first
    latent frame where the object is seen, pooled over movers and frames);
  - preservation MSE at sigma 0.1 / 0.3 / 0.6 / 0.9 on 2 synthetic + 2 real clips.
Resumable: --out/ckpt.pt holds LoRA, optimiser, scheduler, step and RNG states; a run stops after --budget minutes
(for 30-minute SLURM jobs) and the next job continues.

usage: CUDA_VISIBLE_DEVICES=.. python scripts/feat3d/train4d.py --out outputs/feat3d/train4d/run3 \
         --init outputs/feat3d/train3d/run2/lora_2000.pt
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.utils.checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PROJ = os.path.dirname(os.path.dirname(HERE))
from train3d import MODEL, TEXT_CACHE, LoRALinear, add_lora, cka, load_split, lora_state, token_ln  # noqa: E402


def forward_upto(model, zt, t, text, L, ckpt=True):
    """blocks 0..L of WanTransformer3DModel.forward (diffusers 0.40), returns the block-L output (B, N, D)"""
    rotary = model.rope(zt)
    h = model.patch_embedding(zt).flatten(2).transpose(1, 2).contiguous()
    _, tproj, enc, _ = model.condition_embedder(t, text, None, timestep_seq_len=None)
    tproj = tproj.unflatten(1, (6, -1))
    for blk in model.blocks[: L + 1]:
        if ckpt and torch.is_grad_enabled():
            h = torch.utils.checkpoint.checkpoint(blk, h, enc, tproj, rotary, use_reentrant=False)
        else:
            h = blk(h, enc, tproj, rotary)
    return h


def load_clips(data, houses):
    lat, xyz, val, oid, names = [], [], [], [], []
    for h in houses:
        for f in sorted(glob.glob(os.path.join(data, h, "c*", "train4d.npz"))):
            z = np.load(f)
            lat.append(z["lat"])
            xyz.append(z["xyz"])
            val.append(z["valid"])
            oid.append(z["oid"])
            names.append(f"{h}/{os.path.basename(os.path.dirname(f))}")
    if not lat:
        return None
    return dict(lat=torch.from_numpy(np.stack(lat)), xyz=torch.from_numpy(np.stack(xyz)), valid=torch.from_numpy(np.stack(val)),
                oid=torch.from_numpy(np.stack(oid)), names=names)


def sim_align(Z, Y):
    """similarity Procrustes Z -> Y (numpy, float64); returns aligned Z and R^2"""
    mz, my = Z.mean(0), Y.mean(0)
    u, s, vt = np.linalg.svd((Z - mz).T @ (Y - my))  # rotation or reflection: PCA signs are arbitrary
    sc = s.sum() / ((Z - mz) ** 2).sum()
    A = sc * (Z - mz) @ (u @ vt) + my
    return A, float(1 - ((A - Y) ** 2).sum() / ((Y - my) ** 2).sum())


def pca3(X):
    Xc = X - X.mean(0)
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    return (Xc @ Vh[:3].t()).double().cpu().numpy()


@torch.no_grad()
def evaluate(model, text, te, real, dev, L, n_max=24, seed=123):
    n = len(te["lat"])
    idx = np.linspace(0, n - 1, min(n_max, n)).round().astype(int)
    g = torch.Generator(device=dev).manual_seed(seed)
    res = {"cka": [], "clip_r2": [], "f0_r2": []}
    err, num, den = [], 0.0, 0.0
    for k in idx:
        z0 = te["lat"][k : k + 1].to(dev).float()
        eps = torch.randn(z0.shape, generator=g, device=dev)
        zt = 0.7 * z0 + 0.3 * eps
        h = forward_upto(model, zt.to(torch.bfloat16), torch.full((1,), 300.0, device=dev), text, L, ckpt=False)[0]
        X = token_ln(h)
        K = te["valid"].shape[1]
        m = te["valid"][k].reshape(-1).to(dev)
        Y = te["xyz"][k].reshape(-1, 3).to(dev)
        res["cka"].append(float(cka(X[m], Y[m])))
        Z = pca3(X[m])
        A, r2 = sim_align(Z, Y[m].double().cpu().numpy())
        res["clip_r2"].append(r2)
        n0 = m[:1560]
        res["f0_r2"].append(sim_align(pca3(X[:1560][n0]), Y[:1560][n0].double().cpu().numpy())[1])
        # movers: centroids per latent frame in the aligned cloud
        full = np.full((len(m), 3), np.nan)
        full[m.cpu().numpy()] = A
        Yn = Y.double().cpu().numpy()
        oid = te["oid"][k].reshape(K, -1).numpy()
        mv = te["valid"][k].reshape(K, -1).numpy()
        for o in (1, 2, 3):
            P, G = [], []
            for f in range(K):
                sel = (oid[f] == o) & mv[f]
                if sel.sum() >= 3:
                    P.append(full.reshape(K, -1, 3)[f][sel].mean(0))
                    G.append(Yn.reshape(K, -1, 3)[f][sel].mean(0))
            if len(P) >= 3:
                P, G = np.array(P), np.array(G)
                err += list(np.linalg.norm(P - G, axis=1))
                dP, dG = P - P[0], G - G[0]
                num += ((dP - dG) ** 2).sum()
                den += (dG**2).sum()
    out = {k_: round(float(np.mean(v)), 4) for k_, v in res.items()}
    out["mover_err_m"] = round(float(np.mean(err)), 3) if err else None
    out["mover_disp_r2"] = round(float(1 - num / den), 3) if den > 0 else None
    # preservation on 2 synthetic + 2 real clips
    pz = [te["lat"][idx[0]], te["lat"][idx[len(idx) // 2]]] + ([real[0], real[len(real) // 2]] if real is not None else [])
    for s in (0.1, 0.3, 0.6, 0.9):
        vals = []
        for z in pz:
            z0 = z[None].to(dev).float()
            zt = (1 - s) * z0 + s * torch.randn(z0.shape, generator=g, device=dev)
            t = torch.full((1,), s * 1000.0, device=dev)
            v = model(hidden_states=zt.to(torch.bfloat16), timestep=t, encoder_hidden_states=text, return_dict=False)[0].float()
            LoRALinear.enabled = False
            vb = model(hidden_states=zt.to(torch.bfloat16), timestep=t, encoder_hidden_states=text, return_dict=False)[0].float()
            LoRALinear.enabled = True
            vals.append(float(((v - vb) ** 2).mean()))
        out[f"pres_{s}"] = round(float(np.mean(vals)), 6)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=f"{PROJ}/data/hssd_clips")
    ap.add_argument("--stills", default=f"{PROJ}/data/hssd_views")
    ap.add_argument("--real", default=f"{PROJ}/data/real_lat/real_clips.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="", help="phase-1 LoRA to start from")
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs_clip", type=int, default=2)
    ap.add_argument("--bs_still", type=int, default=4)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--lam_still", type=float, default=0.5)
    ap.add_argument("--pres_weight", type=float, default=10.0)
    ap.add_argument("--fm_real", type=float, default=0.0, help="weight of flow matching on one real clip per step (task pilot A)")
    ap.add_argument("--real_src", default="dl3dv", help="real clips used for --fm_real: src prefix")
    ap.add_argument("--sigma_max_3d", type=float, default=0.6)
    ap.add_argument("--target", choices=["xyz", "grid"], default="xyz",
                    help="CKA target on the clips: first-camera xyz, or the placebo (column, row, 4 x latent frame) of each token")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--n_eval", type=int, default=24)
    ap.add_argument("--budget", type=float, default=0, help="minutes of training in this process (0 = no limit)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t_start = time.time()
    torch.set_num_threads(1 if "SLURM_JOB_ID" not in os.environ else 8)
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    from diffusers import WanTransformer3DModel

    model = WanTransformer3DModel.from_pretrained(MODEL, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev)
    model.requires_grad_(False)
    params = add_lora(model, args.layer, args.rank, args.rank)
    model.enable_gradient_checkpointing()
    text = torch.load(TEXT_CACHE).to(dev, torch.bfloat16)
    test_h = [l.strip() for l in open(f"{HERE}/test_houses.txt") if l.strip()]
    houses = sorted(os.path.basename(os.path.dirname(os.path.dirname(p))) for p in glob.glob(os.path.join(args.clips, "*", "c0", "train4d.npz")))
    tr = load_clips(args.clips, [h for h in houses if h not in test_h])
    te = load_clips(args.clips, [h for h in houses if h in test_h])
    st_h = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(args.stills, "*", "train3d.npz")))
    st = load_split(args.stills, [h for h in st_h if h not in test_h]) if args.bs_still > 0 else None
    real = torch.from_numpy(np.load(args.real)["lat"]) if os.path.exists(args.real) else None
    real_fm = None
    if args.fm_real > 0:
        zr = np.load(args.real)
        keep = np.array([str(x).startswith(args.real_src) for x in zr["src"]])
        real_fm = torch.from_numpy(zr["lat"][keep])
        print(f"FM on {len(real_fm)} real clips ({args.real_src})", flush=True)
    print(f"clips train {len(tr['lat'])} / test {len(te['lat'])}; stills {0 if st is None else len(st[0])}; "
          f"real clips {0 if real is None else len(real)}", flush=True)
    K_, Hh, Ww = tr["xyz"].shape[1:4]
    tt, rr, cc = torch.meshgrid(torch.arange(K_), torch.arange(Hh), torch.arange(Ww), indexing="ij")
    grid = torch.stack([cc, rr, tt * 4.0], -1).reshape(-1, 3).float().to(dev)  # placebo target (--target grid)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    rng = np.random.default_rng(args.seed)
    step = 0
    ck = os.path.join(args.out, "ckpt.pt")
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    if os.path.exists(ck):
        S = torch.load(ck, weights_only=False)
        model.load_state_dict(S["lora"], strict=False)
        opt.load_state_dict(S["opt"])
        sched.load_state_dict(S["sched"])
        rng.bit_generator.state = S["rng"]
        torch.set_rng_state(S["torch_rng"])
        torch.cuda.set_rng_state(S["cuda_rng"])
        step = S["step"]
        print(f"resumed at step {step}", flush=True)
    else:
        json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)
        torch.manual_seed(args.seed)
        if args.init:
            model.load_state_dict(torch.load(args.init), strict=False)
            print("init from", args.init, flush=True)
        ev = evaluate(model, text, te, real, dev, args.layer, n_max=args.n_eval)
        print("eval step 0", ev, flush=True)
        log.write(json.dumps(dict(step=0, **ev)) + "\n")
        log.flush()

    def save():
        torch.save(dict(lora=lora_state(model), opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), step=step), ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    t0 = time.time()
    while step < args.steps:
        if args.budget and time.time() - t_start > args.budget * 60:
            save()
            print(f"budget reached at step {step}", flush=True)
            return
        step += 1
        opt.zero_grad(set_to_none=True)
        # --- 3D, clips
        l3 = torch.zeros(())
        if args.lam > 0:
            ii = rng.integers(0, len(tr["lat"]), args.bs_clip)
            z0 = tr["lat"][ii].to(dev).float()
            sig = torch.rand(len(ii), device=dev) * args.sigma_max_3d
            zt = (1 - sig.view(-1, 1, 1, 1, 1)) * z0 + sig.view(-1, 1, 1, 1, 1) * torch.randn_like(z0)
            h = forward_upto(model, zt.to(torch.bfloat16), sig * 1000.0, text.expand(len(ii), -1, -1), args.layer)
            l3 = 0.0
            for j, k in enumerate(ii):
                m = tr["valid"][k].reshape(-1).to(dev)
                Y = tr["xyz"][k].reshape(-1, 3).to(dev) if args.target == "xyz" else grid
                l3 = l3 + (1 - cka(token_ln(h[j])[m], Y[m]))
            l3 = l3 / len(ii)
            (args.lam * l3).backward()
            del h
        # --- 3D, stills
        l3s = torch.zeros(())
        if st is not None and args.lam_still > 0:
            jj = rng.integers(0, len(st[0]), args.bs_still)
            z0 = st[0][jj].to(dev).float()
            sig = torch.rand(len(jj), device=dev) * args.sigma_max_3d
            zt = (1 - sig.view(-1, 1, 1, 1, 1)) * z0 + sig.view(-1, 1, 1, 1, 1) * torch.randn_like(z0)
            h = forward_upto(model, zt.to(torch.bfloat16), sig * 1000.0, text.expand(len(jj), -1, -1), args.layer)
            l3s = 0.0
            n3 = 0
            for j, k in enumerate(jj):
                m = st[2][k].reshape(-1).to(dev)
                if m.sum() < 50:
                    continue
                l3s = l3s + (1 - cka(token_ln(h[j])[m], st[1][k].reshape(-1, 3).to(dev)[m]))
                n3 += 1
            l3s = l3s / max(n3, 1)
            if n3:
                (args.lam_still * l3s).backward()
            del h
        # --- flow matching on one real clip (task pilot A: lets the outputs change, on real video only)
        l_fm = torch.zeros(())
        if real_fm is not None:
            z0 = real_fm[rng.integers(0, len(real_fm))][None].to(dev).float()
            s_ = torch.rand(1, device=dev)
            eps = torch.randn_like(z0)
            zt = ((1 - s_) * z0 + s_ * eps).to(torch.bfloat16)
            v = model(hidden_states=zt, timestep=s_ * 1000.0, encoder_hidden_states=text, return_dict=False)[0].float()
            l_fm = ((v - (eps - z0)) ** 2).mean()
            (args.fm_real * l_fm).backward()
            del v
        # --- preservation, one clip (alternately synthetic / real)
        l_pres = torch.zeros(())
        if args.pres_weight <= 0:
            pass
        elif real is not None and step % 2 == 0:
            zp = real[rng.integers(0, len(real))][None].to(dev).float()
        else:
            zp = tr["lat"][rng.integers(0, len(tr["lat"]))][None].to(dev).float()
        if args.pres_weight > 0:
            s = torch.rand(1, device=dev)
            zt = ((1 - s) * zp + s * torch.randn_like(zp)).to(torch.bfloat16)
            with torch.no_grad():
                LoRALinear.enabled = False
                vb = model(hidden_states=zt, timestep=s * 1000.0, encoder_hidden_states=text, return_dict=False)[0].float()
                LoRALinear.enabled = True
            v = model(hidden_states=zt, timestep=s * 1000.0, encoder_hidden_states=text, return_dict=False)[0].float()
            l_pres = ((v - vb) ** 2).mean()
            (args.pres_weight * l_pres).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0:
            rec = dict(step=step, l3d=round(float(l3), 4), l3d_still=round(float(l3s), 4), pres=round(float(l_pres), 6), fm=round(float(l_fm), 5),
                       sec=round(time.time() - t0), mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, text, te, real, dev, args.layer, n_max=args.n_eval)
            print(f"eval step {step}", ev, flush=True)
            log.write(json.dumps(dict(step=step, **ev)) + "\n")
            log.flush()
            torch.save(lora_state(model), os.path.join(args.out, f"lora_{step}.pt"))
            save()
    save()
    print("done", args.out, flush=True)


if __name__ == "__main__":
    main()
