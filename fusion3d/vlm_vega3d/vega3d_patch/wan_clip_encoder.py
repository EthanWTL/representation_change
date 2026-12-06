"""Wan2.1-T2V-1.3B feature tower in CLIP mode with an optional (merged) LoRA -- added for the interaction_aware project.

Differences from WanVaceOnlineEncoder (which feeds every frame to the DiT as its own 1-frame video, with random noise at
t=300, and reads the LAST block):
  * every frame is still VAE-encoded on its own (image latents), but the DiT sees them TOGETHER: chunks of
    [frame 0] + up to `clip_chunk` later frames form one multi-frame latent sequence (same protocol as our TAP-Vid / DAVIS /
    VISOR evaluations), so tokens can attend across frames;
  * timestep `timestep` (default 20 = the clean, final denoising step) and NO noise by default;
  * features from block `feat_block_idx` (default 15), the forward stops there;
  * `lora` = path to a LoRA state dict saved by scripts/feat3d/train3d.py (diffusers names, blocks.i.attn1.to_q.A/B ...),
    merged into the original-format weights at load time (W += scale * B @ A).
Config attributes (forwarded from the Qwen config, prefix generative_vision_tower_):
  lora, lora_scale (1.0), clip_chunk (12; 0 = per-frame like the parent), timestep (20), feat_block_idx (15),
  noise ('none' | 'seeded'), noise_sigma (0.3), noise_seed (0)
"""
import logging
import math

import torch
import torch.nn as nn

from .wan_vace_encoder import WanVaceOnlineEncoder
from .wan.modules.model import sinusoidal_embedding_1d

logger = logging.getLogger(__name__)

_MAP = {"attn1.to_q": "self_attn.q", "attn1.to_k": "self_attn.k", "attn1.to_v": "self_attn.v", "attn1.to_out.0": "self_attn.o",
        "ffn.net.0.proj": "ffn.0", "ffn.net.2": "ffn.2"}


def _get(config, name, default):
    return getattr(config, f"generative_vision_tower_{name}", getattr(config, f"generative_encoder_{name}", default))


class WanClipOnlineEncoder(WanVaceOnlineEncoder):
    def __init__(self, config):
        self.lora_path = _get(config, "lora", None)
        if isinstance(self.lora_path, str) and self.lora_path.strip().lower() in {"", "none", "null"}:
            self.lora_path = None
        self.lora_scale = float(_get(config, "lora_scale", 1.0))
        super().__init__(config)
        self.clip_chunk = int(_get(config, "clip_chunk", 12))
        self.timestep = int(_get(config, "timestep", 20))
        self.feat_block_idx = int(_get(config, "feat_block_idx", 15))
        self.noise = str(_get(config, "noise", "none"))
        self.noise_sigma = float(_get(config, "noise_sigma", 0.3))
        self.noise_seed = int(_get(config, "noise_seed", 0))
        logger.info(f"WanClipOnlineEncoder: lora={self.lora_path} chunk={self.clip_chunk} t={self.timestep} "
                    f"block={self.feat_block_idx} noise={self.noise}")

    # ------------------------------------------------------------------ weights
    def _load_dit_model(self) -> nn.Module:
        model = super()._load_dit_model()
        if self.lora_path:
            sd = torch.load(self.lora_path, map_location="cpu")
            params = dict(model.named_parameters())
            n = 0
            for k in sd:
                if not k.endswith(".A"):
                    continue
                stem = k[:-2]  # blocks.i.attn1.to_q
                i = stem.split(".")[1]
                sub = ".".join(stem.split(".")[2:])
                tgt = f"blocks.{i}.{_MAP[sub]}.weight"
                A, B = sd[stem + ".A"].float(), sd[stem + ".B"].float()
                w = params[tgt]
                with torch.no_grad():
                    w.add_((self.lora_scale * (B @ A)).to(w.dtype))
                n += 1
            logger.info(f"merged {n} LoRA matrices from {self.lora_path}")
            self.n_lora_merged = n
        return model

    # ------------------------------------------------------------------ forward
    def _dit_until(self, z: torch.Tensor, t: torch.Tensor, context, last: int) -> torch.Tensor:
        """z [C, F, H, W] latent clip -> block-`last` output tokens [F * h * w, dim]"""
        m = self.model
        device = m.patch_embedding.weight.device
        if m.freqs.device != device:
            m.freqs = m.freqs.to(device)
        x = m.patch_embedding(z.unsqueeze(0).to(m.patch_embedding.weight.dtype))
        grid_sizes = torch.tensor([list(x.shape[2:])], dtype=torch.long)
        x = x.flatten(2).transpose(1, 2)
        seq_lens = torch.tensor([x.size(1)], dtype=torch.long)
        with torch.autocast(device_type=device.type, enabled=False):  # time embedding in fp32, as in WanModel.forward
            e = m.time_embedding(sinusoidal_embedding_1d(m.freq_dim, t).float())
            e0 = m.time_projection(e).unflatten(1, (6, m.dim))
        ctx = m.text_embedding(torch.stack([torch.cat([u, u.new_zeros(m.text_len - u.size(0), u.size(1))]) for u in context]))
        kw = dict(e=e0, seq_lens=seq_lens, grid_sizes=grid_sizes, freqs=m.freqs, context=ctx, context_lens=None)
        for blk in m.blocks[: last + 1]:
            x = blk(x, **kw)
        return x[0]

    def features_from_prepared(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        """x [N, 3, H, W] in [-1, 1] at the Wan size -> [N, dim, grid_h, grid_w]"""
        N = x.shape[0]
        frame_list = [x[i].unsqueeze(1) for i in range(N)]  # [C, 1, H, W]
        t = torch.tensor([self.timestep], device=device, dtype=torch.long)
        context = self._get_text_context(device=device, batch_size=1)
        grid_h = self.frame_height // (self.vae_stride[1] * self.patch_size[1])
        grid_w = self.frame_width // (self.vae_stride[2] * self.patch_size[2])
        n_tok = grid_h * grid_w
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=self.param_dtype):
            lat = torch.cat(self.vae.encode(frame_list), dim=1)  # [16, N, h, w], each frame encoded on its own
            if self.noise == "seeded":
                g = torch.Generator(device=device).manual_seed(self.noise_seed)
                eps = torch.randn(lat.shape, generator=g, device=device, dtype=lat.dtype)
                lat = (1 - self.noise_sigma) * lat + self.noise_sigma * eps
            feats = [None] * N
            chunk = self.clip_chunk if self.clip_chunk > 0 else 0
            if chunk == 0:  # per-frame (parent behaviour, but clean / block / early exit as configured)
                groups = [[i] for i in range(N)]
            else:
                groups = [[0]] if N == 1 else [[0] + list(range(c0, min(N, c0 + chunk))) for c0 in range(1, N, chunk)]
            for idx in groups:
                h = self._dit_until(lat[:, idx], t, context, self.feat_block_idx)
                h = h.view(len(idx), n_tok, -1)
                for j, fi in enumerate(idx):
                    if feats[fi] is None:
                        feats[fi] = h[j]
            f = torch.stack(feats)  # N, n_tok, dim
        return f.view(N, grid_h, grid_w, -1).permute(0, 3, 1, 2).contiguous()

    def _forward_single_video(self, frames: torch.Tensor, device: torch.device) -> torch.Tensor:
        if frames.ndim != 4:
            raise ValueError(f"Expected [N, 3, H, W], got {tuple(frames.shape)}")
        if frames.shape[0] == 0:
            gh = self.frame_height // (self.vae_stride[1] * self.patch_size[1])
            gw = self.frame_width // (self.vae_stride[2] * self.patch_size[2])
            return frames.new_zeros((0, self.cfg.dim, gh, gw))
        return self.features_from_prepared(self._prepare_frames(frames), device)
