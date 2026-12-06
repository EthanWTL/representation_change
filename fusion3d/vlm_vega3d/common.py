"""Shared pieces of the VSI-Bench downstream test (Qwen2.5-VL-3B + optional Wan2.1 features, VEGA-3D code base).
Arms: a0 (no Wan) / base (original Wan) / fmxyz / fmgrid / fm / p2 (our LoRAs merged into Wan, see wan_clip_encoder.py).
Everything an arm needs to be rebuilt identically lives here, so training and evaluation cannot drift apart."""
import os
import sys

import torch

# diffusers must be imported HERE, before any HF from_pretrained: its no_init_weights() restores torch.nn.init from a dict
# captured at import time. When it was first imported inside transformers' no_init_weights (while the Wan tower is built
# inside Qwen's from_pretrained), it captured the no-op _skip_init functions, and the later DiT reload left torch.nn.init
# patched -> peft's kaiming init of lora_A did nothing (uninitialised memory, some NaN). Found 11-28.
import diffusers.models.modeling_utils  # noqa: E402,F401

PROJ = "/sfs/gpfs/tardis/project/sds-rise/ethan/interaction_aware"
sys.path.insert(0, f"{PROJ}/external/VEGA-3D/src")
QWEN = "/sfs/gpfs/tardis/project/sds-rise/ethan/Models/Qwen/Qwen2.5-VL-3B-Instruct"
WAN_ORIG = "/sfs/gpfs/tardis/project/sds-rise/ethan/Models/Wan/Wan2.1-T2V-1.3B"
SIMS_ROOT = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/SIMS-VSI"
VSI_ROOT = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/VSI-Bench"
F3 = f"{PROJ}/outputs/feat3d"
ARMS = {
    "a0": None,  # no generative encoder
    "base": "none",
    "fmxyz": f"{F3}/pathA/pa_fm_xyz/lora_1000.pt",
    "fmgrid": f"{F3}/pathA/pa_fm_grid/lora_1000.pt",
    "fm": f"{F3}/pathA/pa_fm/lora_1000.pt",
    "p2": f"{F3}/train4d/run3/lora_1500.pt",
}
# Wan tower settings, identical for every Wan arm (fixed before running)
TOWER = dict(clip_chunk=12, timestep=20, feat_block_idx=15, noise="none", lora_scale=1.0)
ATTN = os.environ.get("QA_ATTN", "flash_attention_2")  # sdpa only for CPU checks
LORA_TARGETS = r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"  # LLM only (not ViT / Wan)


def build_model(arm, lora_r=64, grad_ckpt=True):
    """Qwen2.5-VL-3B (bf16) [+ Wan tower] with a LoRA on the LLM; the Wan merger / gate are trainable (fp32)."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, Qwen2_5_VLForConditionalGeneration

    if ARMS[arm] is None:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(QWEN, torch_dtype=torch.bfloat16,
                                                                   attn_implementation=ATTN)
    else:
        from qwen_vl.model.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGenerationWithGenerative

        cfg = AutoConfig.from_pretrained(QWEN)
        for k in ("base_model_tp_plan", "base_model_pp_plan"):
            if hasattr(cfg, k):
                setattr(cfg, k, None)
        cfg.use_generative_encoder = True
        cfg.generative_encoder_tower_type = "wan_t2v_clip"
        cfg.generative_encoder_path = WAN_ORIG
        cfg.generative_vision_tower_task = "t2v-1.3B"
        cfg.generative_encoder_freeze = True
        cfg.generative_fusion_method = "token_gated_residual"
        cfg.generative_fusion_num_layers = 1
        cfg.generative_merger_type = "mlp"
        cfg.generative_vision_tower_lora = ARMS[arm]
        for k, v in TOWER.items():
            setattr(cfg, f"generative_vision_tower_{k}", v)
        model = Qwen2_5_VLForConditionalGenerationWithGenerative.from_pretrained(
            QWEN, config=cfg, torch_dtype=torch.bfloat16, attn_implementation=ATTN,
            generative_encoder_path=WAN_ORIG)
        # HF may have re-initialised the (checkpoint-less) Wan DiT: reload it from disk (+ LoRA merge) and verify
        tower = model.generative_encoder.tower
        tower.model = tower._load_dit_model().eval().requires_grad_(False)
        verify_wan(tower, ARMS[arm])
        for m in (model.generative_merger, model.generative_fusion):
            m.float()
    model.config.use_cache = False
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    restore_torch_init()
    model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_r, lora_dropout=0.05, target_modules=LORA_TARGETS,
                                             bias="none"))
    verify_lora_init(model)
    for n, p in model.named_parameters():
        if "generative_merger" in n or "generative_fusion" in n:
            p.requires_grad = True
    return model


def restore_torch_init():
    """put the real torch.nn.init functions back (see the note at the diffusers import) and make sure diffusers' saved
    copies are the real ones too"""
    import diffusers.models.modeling_utils as dmu
    import transformers.modeling_utils as tmu

    for name, f in tmu.TORCH_INIT_FUNCTIONS.items():
        assert not f.__qualname__.endswith("_skip_init"), "transformers captured patched init functions"
        setattr(torch.nn.init, name, f)
        if name in dmu.TORCH_INIT_FUNCTIONS:
            dmu.TORCH_INIT_FUNCTIONS[name] = f


def verify_lora_init(model):
    """fresh peft LoRA: lora_A ~ kaiming_uniform(a=sqrt 5) -> std * sqrt(fan_in) = 1/sqrt(3); lora_B = 0"""
    import math

    ratios, n_b = [], 0
    for n, p in model.named_parameters():
        if "lora_A" in n:
            x = p.detach().float()
            assert torch.isfinite(x).all(), f"non-finite {n}"
            ratios.append(float(x.std()) * math.sqrt(x.shape[1]))
        elif "lora_B" in n:
            assert float(p.detach().abs().max()) == 0.0, f"{n} is not zero"
            n_b += 1
    med = sorted(ratios)[len(ratios) // 2]
    print(f"[verify_lora_init] {len(ratios)} lora_A (std*sqrt(fan_in) median {med:.4f}, min {min(ratios):.4f}, expected "
          f"{1 / math.sqrt(3):.4f}), {n_b} lora_B all zero", flush=True)
    assert 0.5 < min(ratios) and max(ratios) < 0.65, "lora_A is not kaiming-initialised"


def verify_wan(tower, lora_path):
    """the DiT weight of block 0 / q must equal file weight + scale * B @ A"""
    from safetensors import safe_open

    with safe_open(f"{WAN_ORIG}/diffusion_pytorch_model.safetensors", "pt") as f:
        w0 = f.get_tensor("blocks.0.self_attn.q.weight").float()
    w = tower.model.blocks[0].self_attn.q.weight.detach().float().cpu()
    if lora_path in (None, "none"):
        exp = w0
    else:
        sd = torch.load(lora_path, map_location="cpu")
        exp = w0 + tower.lora_scale * (sd["blocks.0.attn1.to_q.B"].float() @ sd["blocks.0.attn1.to_q.A"].float())
    err = float((w - exp).abs().max())
    print(f"[verify_wan] lora={lora_path} max|W - expected| = {err:.2e}  (|delta| = {float((exp - w0).norm()):.3f})", flush=True)
    assert err < 1e-4, "Wan weights are not the file weights (+ LoRA)"


def trainable_state(model):
    return {n: p.detach().float().cpu() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable(model, sd):
    params = dict(model.named_parameters())
    missing = [n for n in sd if n not in params]
    assert not missing, f"unknown trainable params, e.g. {missing[:3]}"
    with torch.no_grad():
        for n, v in sd.items():
            params[n].copy_(v.to(params[n].dtype))
    return len(sd)
