# GridGrasp DiT (Shell Game backbone + Wan2.1 VAE / T5)

在 GridGrasp30K（`/project/sds-rise/ethan/Dataset/GridGrasp30K`，30K 条，320×192，61 帧）上，用 flow matching 训练一个小的 Wan 风格 DiT。

| 部件 | 用的什么 |
|---|---|
| VAE | Wan2.1 VAE（diffusers `Wan-AI/Wan2.1-T2V-1.3B-Diffusers/vae`，冻结）：61×192×320 → latent 16×16×24×40，按 (mu − mean)/std 归一化 |
| 文本 | Wan2.1 umT5-XXL（`models_t5_umt5-xxl-enc-bf16.pth`，原版 Wan 代码，冻结）。真实 token 后面补零到 64，不加 mask，和 Wan 一样 |
| DiT | 杯子实验的骨架（`../model.py`：dim 1152，16 头，FFN 4608，12 层，3D RoPE，AdaLN-zero）+ 每层 Wan2.1 式的文字 cross-attention + text embedding。去掉了 action 和因果 chunk，改成双向注意力，每个 latent 帧一个 timestep。共 270.9M 参数 |
| 目标 | flow matching：x_t = (1−σ)x0 + σε，预测 v = ε − x0。σ 用 shift 3 的均匀分布，和 `../diffusion.py` 一样 |
| 条件 | `--cond first`（默认，图+文生视频）：latent 第 0 帧给干净的首帧，t = 0，不算 loss；`--cond none`：纯文生视频。10% 的样本把文字换成 "" 的 T5 embedding，用于 CFG |
| 优化 | NorMuon（`../normuon.py`：Linear 权重走 NorMuon，其余走 AdamW），lr 2e-4，warmup 1000，梯度裁剪 1.0，EMA 0.999，bf16 autocast |
| 采样 | Euler，50 步，shift 3，CFG 5；首帧固定。Wan2.1 VAE 解码 |

## 显存和速度（H200 上实测，bf16，NorMuon）

| 每卡 batch | 峰值显存 | 秒/步 | 视频/秒/卡 |
|---|---|---|---|
| 8 | 36.2 GiB | 0.45 | 18.0 |
| **16（默认，H100 80 GB 能放下）** | **68.5 GiB** | 0.81 | 19.8 |
| 24 | 101 GiB | 1.17 | 20.5 |
| 32 + `--grad-ckpt` | 20.0 GiB | 2.04 | 15.7 |

一个 epoch（29K 条 train）在一张卡上约 25 分钟。

## 用法

```bash
cd /project/sds-rise/ethan/world_model
# 1. 缓存（position_geo_obs 环境；已经跑过）
sbatch --mem=48G gridgrasp/encode.slurm text          # text_wan21/tokens.npy + index.json
sbatch --array=0-15 gridgrasp/encode.slurm latents    # latents/<shard>/<vid>.npy
# 2. 训练（world 环境；同一个命令再跑一次会从 last.pt 接着训）
GPUS=3,5 bash gridgrasp/train.sh --out /project/sds-rise/ethan/Finetune/gridgrasp/ti2v_normuon
sbatch gridgrasp/train.slurm --out /project/sds-rise/ethan/Finetune/gridgrasp/ti2v_normuon   # 4 x >=80GB，3 小时一段
# 3. 生成（position_geo_obs 环境，需要 PyAV 写 H.264）
HF_HUB_OFFLINE=1 python gridgrasp/sample.py --ckpt /project/sds-rise/ethan/Finetune/gridgrasp/ti2v_normuon/last.pt
```

`sample.py` 从 val 里挑场景（按类别轮流挑），每个场景用同一帧首帧分别生成 prompt a 和 prompt b，输出 `samples/step_*/grid.mp4`，每行是 GT a | 生成 a | GT b | 生成 b。模型如果真读懂了描述，两段生成视频抓的应该是不同的物体。

文件：`gg_model.py`（模型、FM loss、采样器），`gg_data.py`（数据），`train.py`，`sample.py`，`encode_cache.py`。
