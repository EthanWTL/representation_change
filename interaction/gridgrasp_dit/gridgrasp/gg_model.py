"""Text-conditioned Wan-style DiT for GridGrasp (Wan2.1 VAE latents + Wan2.1 umT5 text embeddings).

The backbone is the Shell Game DiT (../model.py: dim 1152, 16 heads, FFN 4608, 12 layers, 3-D RoPE, AdaLN-zero
modulation), made into a plain bidirectional text-to-video model the way Wan2.1 T2V does it:
  * text_embedding: Linear(4096 -> dim) + GELU + Linear, applied to the T5 tokens (zero-padded to text_len, no mask);
  * every block: self-attention -> cross-attention to the text (LayerNorm with affine, q/k RMSNorm) -> FFN;
  * no actions, no causal chunks (full attention over all latent frames).
One timestep per latent frame (t: [B, T]), so the first frame can be given clean (t = 0) for image-to-video; the
AdaLN modulation is applied per frame by broadcasting, never materialised per token.
"""
import importlib.util
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# the Shell Game DiT pieces, loaded by path from world_model/model.py (this folder has its own module names)
_spec = importlib.util.spec_from_file_location(
    "world_model_model", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model.py"))
_wm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_wm)
WanRMSNorm, WanSelfAttention = _wm.WanRMSNorm, _wm.WanSelfAttention
rope_params, sinusoidal_embedding_1d = _wm.rope_params, _wm.sinusoidal_embedding_1d


class WanCrossAttention(nn.Module):
    """Wan2.1 T2V cross-attention: queries from the video tokens, keys / values from the text tokens."""

    def __init__(self, dim, num_heads, eps=1e-6):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm_q, self.norm_k = WanRMSNorm(dim, eps), WanRMSNorm(dim, eps)

    def forward(self, x, ctx):
        b, n, d = x.shape[0], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, -1, n, d).transpose(1, 2)
        k = self.norm_k(self.k(ctx)).view(b, -1, n, d).transpose(1, 2)
        v = self.v(ctx).view(b, -1, n, d).transpose(1, 2)
        return self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, dim, ffn_dim, num_heads, eps=1e-6):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.self_attn = WanSelfAttention(dim, num_heads)
        self.norm3 = nn.LayerNorm(dim, eps=eps, elementwise_affine=True)  # Wan2.1: cross_attn_norm=True
        self.cross_attn = WanCrossAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim ** 0.5)

    def forward(self, x, e, grid_size, freqs, ctx):
        # x [B, L, D] (frame-major tokens), e [B, T, 6, D] (one modulation per latent frame), ctx [B, Lt, D]
        B, L, D = x.shape
        T = e.shape[1]
        mod = (self.modulation.unsqueeze(0) + e).unsqueeze(3)  # [B, T, 6, 1, D]
        sh1, sc1, g1, sh2, sc2, g2 = mod.unbind(2)              # each [B, T, 1, D]

        def film(y, sc, sh):
            return (y.view(B, T, -1, D) * (1 + sc) + sh).view(B, L, D)

        def gate(y, g):
            return (y.view(B, T, -1, D) * g).view(B, L, D)

        x = x + gate(self.self_attn(film(self.norm1(x), sc1, sh1), grid_size, freqs, None), g1)
        x = x + self.cross_attn(self.norm3(x), ctx)
        x = x + gate(self.ffn(film(self.norm2(x), sc2, sh2)), g2)
        return x


class Head(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * patch_size[0] * patch_size[1] * patch_size[2])
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim ** 0.5)

    def forward(self, x, e):
        # x [B, L, D], e [B, T, D]
        B, L, D = x.shape
        T = e.shape[1]
        shift, scale = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).unsqueeze(3).unbind(2)  # [B, T, 1, D]
        return self.head((self.norm(x).view(B, T, -1, D) * (1 + scale) + shift).view(B, L, D))


class GridGraspDiT(nn.Module):
    def __init__(self, patch_size=(1, 2, 2), in_dim=16, out_dim=16, dim=1152, num_heads=16, ffn_dim=4608,
                 num_layers=12, freq_dim=256, text_dim=4096, grad_ckpt=False):
        super().__init__()
        self.patch_size, self.out_dim, self.dim, self.freq_dim = patch_size, out_dim, dim, freq_dim
        self.grad_ckpt = grad_ckpt
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([Block(dim, ffn_dim, num_heads) for _ in range(num_layers)])
        self.head = Head(dim, out_dim, patch_size)
        d = dim // num_heads
        self.freqs = torch.cat([rope_params(1024, d - (d // 6) * 4), rope_params(1024, (d // 6) * 2),
                                rope_params(1024, (d // 6) * 2)], dim=1)
        self.init_weights()

    def forward(self, x, t, ctx):
        """x [B, 16, T, H, W] noisy latent, t [B, T] timestep (sigma * 1000) per latent frame, ctx [B, Lt, 4096]."""
        if self.freqs.device != x.device:
            self.freqs = self.freqs.to(x.device)
        x = self.patch_embedding(x)                       # [B, D, T, H/2, W/2]
        grid_size = tuple(x.shape[2:])
        B, T = x.shape[0], x.shape[2]
        x = x.flatten(2).transpose(1, 2)                  # [B, L, D]
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t.flatten()).float()).view(B, T, -1)
        e0 = self.time_projection(e).unflatten(2, (6, self.dim))  # [B, T, 6, D]
        ctx = self.text_embedding(ctx)
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                x = checkpoint(blk, x, e0, grid_size, self.freqs, ctx, use_reentrant=False)
            else:
                x = blk(x, e0, grid_size, self.freqs, ctx)
        return self.unpatchify(self.head(x, e), grid_size)

    def unpatchify(self, x, grid_size):
        B = x.shape[0]
        f, h, w = grid_size
        pt, ph, pw = self.patch_size
        c = self.out_dim
        x = x.view(B, f, h, w, pt, ph, pw, c)
        x = torch.einsum("bfhwpqrc->bcfphqwr", x)
        return x.reshape(B, c, f * pt, h * ph, w * pw)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in list(self.time_embedding.modules()) + list(self.text_embedding.modules()):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.zeros_(self.head.head.weight)


def flow_matching_loss(model, x0, ctx, shift=3.0, cond_first=True):
    """Rectified flow / FM as in world_model/diffusion.py: x_t = (1 - s) x0 + s eps, target v = eps - x0.
    One sigma per sample (shifted uniform); cond_first: latent frame 0 stays clean (t = 0) and is not in the loss."""
    B, T = x0.shape[0], x0.shape[2]
    u = torch.rand(B, 1, device=x0.device)
    sigma = (shift * u / (1 + (shift - 1) * u)).expand(B, T).clone()
    if cond_first:
        sigma[:, 0] = 0.0
    noise = torch.randn_like(x0)
    s = sigma[:, None, :, None, None]
    x_t = (1 - s) * x0 + s * noise
    pred = model(x_t, sigma * 1000, ctx)
    err = (pred.float() - (noise - x0)).pow(2).mean(dim=(1, 3, 4))  # [B, T]
    return err[:, 1:].mean() if cond_first else err.mean()


def sigma_schedule(steps=50, shift=3.0, device="cuda"):
    u = torch.linspace(1, 0, steps + 1, device=device)
    return shift * u / (1 + (shift - 1) * u)


@torch.no_grad()
def sample(model, ctx, null_ctx, shape, first=None, steps=50, shift=3.0, cfg=5.0, seed=0):
    """Euler sampling of the FM ODE from sigma = 1 to 0. first [B, 16, 1, H, W]: clean first latent frame (TI2V)."""
    dev = ctx.device
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(shape, generator=g, device=dev)
    B, T = shape[0], shape[2]
    if first is not None:
        x[:, :, :1] = first
    sig = sigma_schedule(steps, shift, dev)
    null = null_ctx.expand(B, -1, -1)
    for i in range(steps):
        t = torch.full((B, T), float(sig[i]) * 1000, device=dev)
        if first is not None:
            t[:, 0] = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if cfg != 1.0:
                v = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([ctx, null])).float()
                vc, vu = v.chunk(2)
                v = vu + cfg * (vc - vu)
            else:
                v = model(x, t, ctx).float()
        x = x + (sig[i + 1] - sig[i]) * v
        if first is not None:
            x[:, :, :1] = first
    return x
