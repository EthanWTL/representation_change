"""Gen4U-style feature extraction from Wan2.2-TI2V-5B.

Pipeline (no generation, single forward pass):
  real video -> Wan2.2 VAE encode (mode) -> normalise with latents_mean/std  -> z0
  z_sigma = (1 - sigma) * z0 + sigma * eps          (flow-matching forward process, fixed seed)
  DiT(z_sigma, timestep = sigma * 1000, text = empty prompt "")  -> hook every block output
Block outputs are the residual stream, shape (1, T'*H'*W', 3072), token order (T', H', W').
"""
import math
import os

import numpy as np
import torch

MODEL_DIR = "/sfs/gpfs/tardis/project/sds-rise/ethan/Models/Wan/Wan2.2-TI2V-5B-Diffusers"
CLEVRER_DIR = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/CLEVRER"
SSV2_DIR = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/SSv2_mteb"


# ----------------------------------------------------------------------------------------------
# video IO
# ----------------------------------------------------------------------------------------------
def read_video(path):
    import av

    c = av.open(path)
    s = c.streams.video[0]
    fps = float(s.average_rate)
    frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    c.close()
    return np.stack(frames), fps


def resize_frames(frames, W, H):
    import cv2

    out = np.empty((len(frames), H, W, 3), dtype=np.uint8)
    for i, f in enumerate(frames):
        out[i] = np.clip(cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC), 0, 255)
    return out


def largest_4k1(n):
    return ((n - 1) // 4) * 4 + 1


def load_clevrer(video_idx, n_frames=125, W=1056, H=704):
    """CLEVRER: 480x320 @25fps, 128 frames. Keep native fps, first 125 (=4*31+1) frames, upsample to 1056x704
    (3:2 like the source; 704 = Wan2.2-5B native 720p height)."""
    lo = (video_idx // 1000) * 1000
    path = f"{CLEVRER_DIR}/videos/video_{lo}-{lo + 1000}/video_{video_idx}.mp4"
    frames, fps = read_video(path)
    frames = frames[:n_frames]
    return resize_frames(frames, W, H), frames, fps


def load_ssv2(vid_id, max_frames=121, H=704):
    """SSv2 webm: 240p @12fps. Duplicate frames to 24fps ([o0, o1,o1, o2,o2, ...] so every latent frame k>=1
    covers exactly two source frames), cap at 121 frames, resize to height 704 keeping aspect (width % 32 == 0)."""
    frames, fps = read_video(f"{SSV2_DIR}/videos/{vid_id}.webm")
    src = frames
    if fps < 18:
        idx = [0] + [i for i in range(1, len(frames)) for _ in range(2)]
        frames = frames[idx]
        fps = fps * 2
    n = largest_4k1(min(len(frames), max_frames))
    frames = frames[:n]
    h0, w0 = frames.shape[1:3]
    W = int(round(H * w0 / h0 / 32.0)) * 32
    return resize_frames(frames, W, H), src, fps


def latent_index_of_frame(f):
    """Wan VAE is causal with 4x temporal compression: latent 0 <- frame 0, latent k <- frames 4k-3..4k."""
    return 0 if f <= 0 else (f + 3) // 4


def display_frame_of_latent(k):
    return 0 if k == 0 else 4 * k - 2


# ----------------------------------------------------------------------------------------------
# COCO RLE (CLEVRER derender proposals) without pycocotools
# ----------------------------------------------------------------------------------------------
def rle_decode(counts, h, w):
    s = counts.encode() if isinstance(counts, str) else counts
    cnts, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, 1
        while more:
            c = s[p] - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in cnts:
        if val:
            flat[pos : pos + c] = 1
        pos += c
        val ^= 1
    return flat.reshape(w, h).T


# ----------------------------------------------------------------------------------------------
# PCA helpers (torch, GPU)
# ----------------------------------------------------------------------------------------------
def token_ln(x):
    """Per-token LayerNorm without affine = what the next block reads (norm1). Removes per-token
    scale/offset outliers (massive activations) so PCA shows directions, not norms."""
    x = x.float()
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    return (x - mu) * torch.rsqrt(var + 1e-6)


def pca_fit(X, k=6):
    """X: (N, D) float32 (GPU). Returns mean (D,), components (D, k) sorted by variance, explained-variance ratio."""
    mu = X.mean(0)
    Xc = X - mu
    C = (Xc.T @ Xc).double() / max(X.shape[0] - 1, 1)
    evals, evecs = torch.linalg.eigh(C)
    evals, evecs = evals.flip(0), evecs.flip(1)
    comps = evecs[:, :k].float()
    # deterministic sign: make each projection positively skewed (minority structure -> bright)
    P = Xc @ comps
    sk = (P**3).mean(0)
    comps = comps * torch.where(sk < 0, -1.0, 1.0).to(comps)
    evr = (evals[:k] / evals.clamp_min(0).sum()).float()
    return mu, comps, evr


class StreamCov:
    """Numerically stable streaming mean/covariance (Chan et al. merge), float64 accumulators."""

    def __init__(self, D, device):
        self.n = 0
        self.mu = torch.zeros(D, dtype=torch.float64, device=device)
        self.M = torch.zeros(D, D, dtype=torch.float64, device=device)

    def update(self, X):
        nb = X.shape[0]
        mub = X.mean(0)
        Xc = X - mub
        Mb = (Xc.T @ Xc).double()
        mub = mub.double()
        if self.n == 0:
            self.n, self.mu, self.M = nb, mub, Mb
            return
        n = self.n + nb
        d = mub - self.mu
        self.mu = self.mu + d * (nb / n)
        self.M = self.M + Mb + torch.outer(d, d) * (self.n * nb / n)
        self.n = n

    def basis(self, k=6):
        C = self.M / (self.n - 1)
        evals, evecs = torch.linalg.eigh(C)
        evals, evecs = evals.flip(0), evecs.flip(1)
        comps = evecs[:, :k].float()
        # deterministic sign: largest-|loading| entry positive
        idx = comps.abs().argmax(0)
        sgn = torch.sign(comps[idx, torch.arange(k, device=comps.device)])
        comps = comps * sgn
        evr = (evals[:k] / evals.clamp_min(0).sum()).float()
        return self.mu.float(), comps, evr


# ----------------------------------------------------------------------------------------------
# Wan2.2-TI2V-5B wrapper
# ----------------------------------------------------------------------------------------------
class WanFeat:
    def __init__(self, model_dir=MODEL_DIR, device="cuda", text_cache=None, prompt=""):
        from diffusers import AutoencoderKLWan, WanTransformer3DModel

        self.device = torch.device(device)
        self.vae = AutoencoderKLWan.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float32)
        self.vae.to(self.device).eval()
        self.dit = WanTransformer3DModel.from_pretrained(model_dir, subfolder="transformer", torch_dtype=torch.bfloat16)
        self.dit.to(self.device).eval()
        cfg = self.vae.config
        self.z_mean = torch.tensor(cfg.latents_mean).view(1, -1, 1, 1, 1).to(self.device)
        self.z_std = torch.tensor(cfg.latents_std).view(1, -1, 1, 1, 1).to(self.device)
        self.n_layers = len(self.dit.blocks)
        self.text = self._text_embed(model_dir, text_cache, prompt)

    @torch.no_grad()
    def _text_embed(self, model_dir, cache, prompt):
        if cache and os.path.exists(cache):
            return torch.load(cache).to(self.device, torch.bfloat16)
        from transformers import AutoTokenizer, UMT5EncoderModel

        tok = AutoTokenizer.from_pretrained(model_dir, subfolder="tokenizer")
        enc = UMT5EncoderModel.from_pretrained(model_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16)
        enc.to(self.device).eval()
        ti = tok([prompt], padding="max_length", max_length=512, truncation=True, add_special_tokens=True,
                 return_attention_mask=True, return_tensors="pt")
        ids, mask = ti.input_ids.to(self.device), ti.attention_mask.to(self.device)
        n = int(mask.sum())
        e = enc(ids, mask).last_hidden_state.to(torch.bfloat16)
        out = torch.zeros_like(e)
        out[:, :n] = e[:, :n]  # same as WanPipeline._get_t5_prompt_embeds: real tokens then zero padding
        del enc
        torch.cuda.empty_cache()
        if cache:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            torch.save(out.cpu(), cache)
        return out

    @torch.no_grad()
    def encode_video(self, frames):
        """frames: uint8 (T, H, W, 3), T = 4k+1, H, W multiples of 32 -> normalised latent (1, 48, T', H/16, W/16)."""
        x = torch.from_numpy(frames).to(self.device).permute(3, 0, 1, 2).float().div_(127.5).sub_(1.0).unsqueeze(0)
        z = self.vae.encode(x).latent_dist.mode()
        return (z - self.z_mean) / self.z_std

    @torch.no_grad()
    def forward_feats(self, z0, sigma, seed=0, layers=None, text=None):
        """Returns dict layer -> (T', H', W', 3072) bf16, the noisy input latent, eps, and the model output.
        text: (1, 512, 4096) prompt embedding; None = the prompt given at construction (default "")."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        eps = torch.randn(z0.shape, generator=g, device=self.device, dtype=torch.float32)
        zt = (1.0 - sigma) * z0 + sigma * eps
        B, C, T, H, W = zt.shape
        Tp, Hp, Wp = T, H // 2, W // 2
        timestep = torch.full((B, Tp * Hp * Wp), float(sigma) * 1000.0, device=self.device, dtype=torch.float32)
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        feats, hooks = {}, []
        for i in layers:
            hooks.append(self.dit.blocks[i].register_forward_hook(
                lambda m, inp, out, i=i: feats.__setitem__(i, out[0].view(Tp, Hp, Wp, -1))))
        try:
            out = self.dit(hidden_states=zt.to(torch.bfloat16), timestep=timestep,
                           encoder_hidden_states=self.text if text is None else text, return_dict=False)[0]
        finally:
            for h in hooks:
                h.remove()
        return feats, zt, eps, out


def patchify_latent(z):
    """(1, 48, T', H, W) -> (T', H/2, W/2, 192): the DiT's own 1x2x2 patch grid, for a 'VAE-latent PCA' baseline."""
    _, C, T, H, W = z.shape
    x = z[0].view(C, T, H // 2, 2, W // 2, 2).permute(1, 2, 4, 0, 3, 5).reshape(T, H // 2, W // 2, C * 4)
    return x
