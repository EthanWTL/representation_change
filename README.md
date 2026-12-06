# Interaction-aware / 3D-aware 视频模型表征（核心代码）

研究问题：视频扩散模型（Wan）的内部表征里，**交互**（谁要和谁发生作用）和 **3D**（东西在空间里的位置）是不是显著的结构？如果不是，能不能通过训练让它们成为 token 特征 PCA 前几维里最显著的东西？

这个仓库只放核心代码。数据、模型权重、LoRA / checkpoint、输出的图片和视频都不在这里。代码里的绝对路径（`/project/sds-rise/ethan/...`）是集群上的路径，换机器要改。

```
interaction/   交互：冻结 Wan 的 PCA 探针 → GridGrasp 合成数据 → 小 DiT + B/T 组间方差损失
aware3d/       3D-aware：LoRA + CKA(xyz)，让 Wan2.1-1.3B 第 15 层 token 的 PCA 前 3 维 = 相机坐标 xyz（单图 → 视频）
fusion3d/      3D 融合：把 3D 显著的 Wan 特征接进 Qwen2.5-VL（VEGA-3D 的门控融合），测空间问答
```

## 1. Interaction（`interaction/`）

**探针：冻结的 Wan 里有没有交互信号**（`wan_probe/`）
- Gen4U 式读出：真实视频 → Wan2.2-TI2V-5B 的 VAE → 加噪 z = (1−σ)·z0 + σ·ε → 空 prompt 跑一次 DiT → hook 每个 block 的输出 → PCA → RGB。
- `wanfeat.py` 是核心：模型加载、hook、流式 PCA、CLEVRER / SSv2 读取。`run_pca.py` 抽特征并做 PCA，`render.py` 输出 PCA 视频。
- 注意：Wan2.2 VAE 的 latent 第 1–7 帧有奇偶交替的预热伪影。每帧要先居中，事件窗口放在 latent 帧 ≥ 8。

**受控数据：GridGrasp v2**（`gridgrasp_data/`，Blender 4.5 Cycles）
- 桌上 1–5 个物体，夹爪去抓 prompt 描述的那个。三类测试：
  - 物体完全相同，按位置指认；
  - 一个属性相同、另一个不同，按描述指认；
  - 全都不同，按描述指认。
- 双胞胎视频 `_a` / `_b` 开头一段完全相同，只在抓哪个物体上不同。
- 流程：`sample_scenes.py` 采样场景和 prompt → `render_blender.py` 渲染，带精确实例 mask → `pack.py` 打包视频。`make_dataset.py` 用很多 SLURM 短任务生成 30K 训练集（320×192，61 帧）。
- `gg_xyz.py`：渲染不含夹爪的静态场景，得到每个 token 的相机坐标 xyz，给第 3 节的联合实验用。

**训练：让交互目标在 PCA 里显出来**（`gridgrasp_dit/`）
- 模型：270.9M 参数的 Wan 风格 DiT，骨架是 `model.py`，加上 Wan2.1 式的文本 cross-attention（`gridgrasp/gg_model.py`）。Wan2.1 VAE 和 umT5 冻结。用 flow matching 训练，优化器是 NorMuon（`normuon.py`），默认图+文生视频。
- 交互损失 B/T：`gridgrasp/train.py` 里的 `bt_loss`，开关是 `--bt-weight`。
  - 位置：第 5、7 层，接触前的 latent 帧 0–11，每个 token 先做 LayerNorm。
  - A 组 = 目标物体的 token，B 组 = 其他物体的 token。
  - L = 1 − 组间方差 / 总方差。只约束分组，不直接监督 PCA。
- `infer.py` 输出 DiT 特征的 PCA 视频和 B/T 比值 R。`sample.py` 生成对比视频（GT a | 生成 a | GT b | 生成 b）。`encode_cache.py` 缓存 VAE latent 和 T5 编码。用法见 `gridgrasp/README.md`。

## 2. 3D-aware（`aware3d/`）

目标：让 3D 位置成为表征里最显著的东西。新图进来后，第 15 层 token 特征的 PCA 前 3 维直接就是 xyz，可以直接摆成点云。

- **数据**：Blender 渲染的 HSSD 房屋，带逐像素的精确深度。
  - `hssd_views.py`：随机静态视角。
  - `hssd_clips.py`：33 帧片段，相机在动，物体也在动。
  - `render_hssd.py`：灯光、材质和渲染设置。
- **第一期（单图）**：`prep3d.py` 缓存 latent 和每个 token 的相机坐标，然后跑 `train3d.py`。
  - 模型：冻结的 Wan2.1-T2V-1.3B。在 block 0–15 的 attn1 q/k/v/out 和 FFN 上加 LoRA r64（自己写的 `LoRALinear`）。
  - 3D 损失 = 1 − linear CKA(LN(h15), xyz)，只在 σ ≤ 0.6 的样本上算。
  - 正式版用输出保持代替 FM：`--fm_weight 0 --pres_weight 10 --real <prep_real.py 生成的真实照片 latent>`。教师就是关掉 LoRA 的同一个网络，所以生成基本不变。
- **评测**：
  - `eval3d.py`：在没见过的房子上算 PCA → xyz 的 Procrustes R²，并画点云。
  - `pnp_orient.py`：不用标签，用 token 网格做 PnP，把 PCA 点云放进相机坐标系，再读出深度图。
- **第二期（视频）**：`prep4d.py` 缓存数据，`train4d.py` 训练（`--init` 接第一期的 LoRA）。
  - 目标：整段片段只做一次 PCA，结果就是第一帧相机坐标系下的 xyz。房间不动，动的物体在点云里动。
  - `eval4d.py` 负责评测，并输出 4D 点云视频。
- 辅助文件：
  - `extract.py`（冻结特征抽取，含 `write_video`）和 `feat_graph.py`（`label` / `render`）被上面的评测脚本 import。
  - `wanfeat.py` 是指向 `interaction/wan_probe/wanfeat.py` 的软链接。

## 3. 3D 融合

**(a) 把 3D 特征融合进多模态大模型**（`fusion3d/vlm_vega3d/`）
- 基于 VEGA-3D 的空间推理分支：Qwen2.5-VL-3B + LoRA r64，生成式视觉塔换成我们的 Wan。
  - Wan 特征先过 MLP merger，再用逐 token 的门控残差（`token_gated_residual`）融合进 Qwen 的视觉 token。
- `vega3d_patch/wan_clip_encoder.py`：Wan2.1-1.3B 的片段模式视觉塔。
  - 每帧单独做 VAE 编码，再按 [第 0 帧 + 12 帧] 一起送进 DiT。
  - t = 20，不加噪，在 block 15 取特征。
  - 加载时把 3D LoRA 合并进权重。
  - `builder.py.patch` 注册塔类型 `wan_t2v_clip`。
- `common.py`：模型构建和各组配置。a0 = 不加 Wan，base = 原版 Wan，fmxyz = 3D LoRA，fmgrid = 网格坐标安慰剂。
- 其余脚本：
  - `make_sims_subset.py`：抽 SIMS-VSI 训练子集；
  - `train_vsi.py`：训练；
  - `eval_vsi.py`：在 VSI-Bench 上评测，每段视频 32 帧；
  - `score_vsi.py`：按官方规则打分，并按场景做 bootstrap 配对比较。
- 准备：把 https://github.com/H-EmbodVis/VEGA-3D （commit `ca64583`）克隆到项目的 `external/VEGA-3D`，把 `wan_clip_encoder.py` 放进 `src/qwen_vl/model/generative_encoders/`，再执行 `git apply builder.py.patch`。

**(b) 交互和 3D 放进同一个模型**（GridGrasp DiT）
- `interaction/gridgrasp_dit/gridgrasp/train.py --bt-weight 0.1 --cka-weight 0.1`：B/T 交互损失和 CKA(xyz) 3D 损失一起训。xyz 来自 `interaction/gridgrasp_data/gg_xyz.py`。
- `joint_eval.py` 报告 R（B/T）、CKA、PCA → xyz R²，以及前几个 PC 各自代表什么。

## 没放进来的

- 数据、渲染结果，以及权重和 LoRA。
- 所有输出的图片和视频。
- SLURM 启动脚本，以及一次性的分析和探针脚本。
- proxy 视频生成（VACE）那条线，以及理解线的零样本 VOS 等评测。

需要时再从集群补。`sync_from_cluster.sh` 会从集群上的工作目录重新拷一遍这些文件，之后用 `git diff` 检查再 commit。
