# Wan VACE 视频世界模型:数据处理 + 训练流程

> 本文档记录从皇马比赛视频到 Wan VACE LoRA 微调的完整流程,可复现。
> 运行环境:DGX Spark (NVIDIA GB10, 119GB 统一内存, aarch64, CUDA 13)。
> Python venv: `~/workspace/3D-Shot-Posture-Dataset/.venv` (py3.11, torch 2.12+cu130)。

---

## 架构概览

```
SoccerNet 皇马 720p 视频 (149GB, 74场)
    │
    ├─ 1. 抽帧 (每场 5 样本 × 200 帧)
    ├─ 2. YOLOv8 检测球员 → 全员二值 mask
    │
    ▼
训练数据 (帧 + mask 配对)
    │
    ├─ 3. VAE encode (分块, 避免 OOM)
    ├─ 4. prepare_video_latents + prepare_masks → 96 通道 conditioning
    ├─ 5. flow-matching 加噪
    ├─ 6. Wan VACE Transformer (14B, LoRA) 前向 → 预测
    ├─ 7. MSE loss → 反传 → LoRA 参数更新
    │
    ▼
LoRA 权重 (adapter_model.safetensors, ~121MB-500MB)
    │
    ▼
推理: 加载 LoRA → 源比赛片段 + mask → VACE inpainting → 重生成球员
```

---

## 前置:数据下载

### SoccerNet 皇马比赛视频

```bash
# DGX 上, SoccerNet 视频需密码 s0cc3rn3t
# 720p 的 user=xNGfp1W3wPeVOmQ, password=s0cc3rn3t
# 批量下载脚本: scripts/download_soccernet_dgx.sh (在 repo 里)
# 直连 KAUST 服务器 3.4MB/s, ~13h 全量 90 场

ssh jojo@192.168.1.217 'cd ~/workspace && nohup bash download_soccernet_dgx.sh > _batch.log 2>&1 &'
```

### Wan2.1-VACE-14B 模型

```bash
# ModelScope 国内直连 (110MB/s, ~2 分钟下完 70GB)
ssh jojo@192.168.1.217 '. ~/.foodball_env; unset all_proxy https_proxy http_proxy
~/workspace/3D-Shot-Posture-Dataset/.venv/bin/python -c "
from modelscope.hub.snapshot_download import snapshot_download as ms_dl
import os
ms_dl(\"Wan-AI/Wan2.1-VACE-14B-diffusers\", local_dir=os.path.expanduser(\"~/workspace/wan_vace_14b\"))
print(\"DONE\")
"'
# 注意: HF 直连被墙, 走代理慢且不稳; ModelScope 国内直连最快。
```

---

## Step 1: 训练数据准备

### 脚本: `/tmp/prep_full_data.py`

**输入**: 74 场皇马 720p 比赛 (已下载在 `~/workspace/soccernet_cr7/`)

**输出**: `~/workspace/train_full/`
```
train_full/
  manifest.json          # [{id, match, n_frames, start}, ...]
  m000_s000/
    frames/0000.jpg      # 832×480 比赛帧 (200 个)
    frames/0001.jpg
    ...
    frames/0199.jpg
    masks/0000.png       # 832×480 二值 mask (200 个, 255=球员区域)
    masks/0001.png
    ...
```

**参数**:
- `FRAMES = 200` (每个样本 200 帧 = 8 秒 @ 25fps)
- `STRIDE = 1500` (每 60 秒抽一个样本, 减少重叠)
- `SAMPLES_PER_MATCH = 5`
- `W, H = 832, 480` (训练分辨率)

**流程**:
1. 遍历所有已下完的比赛目录 (两个半场 720p 都在)。
2. 每场取上半场 (`1_720p.mkv`), 从第 500 帧开始, 每 1500 帧抽一个 200 帧样本。
3. 每帧:
   - `cv2.resize` 到 832×480, 存 jpg。
   - YOLOv8 (`best.pt`, AutoSoccerPose 微调的足球球员检测器) 检测所有球员。
   - 画 bounding box → 二值 mask (255=球员, 0=背景), 存 png。
4. 记录 manifest.json。

**运行**:
```bash
ssh jojo@192.168.1.217 '. ~/.foodball_env
cd ~/workspace/3D-Shot-Posture-Dataset
nohup .venv/bin/python -u /tmp/prep_full_data.py > /tmp/prep_full.log 2>&1 &'
```

**耗时**: ~370 样本 × 200 帧 × YOLOv8 ≈ 30-40 分钟 (29 fps)。

---

## Step 2: VACE LoRA 训练

### 脚本: `/tmp/train_vace_full.py`

**核心设计** (经多轮调试确定):

#### 模型加载
```python
vae = AutoencoderKLWan.from_pretrained(mp, subfolder="vae", torch_dtype=torch.float32)
pipe = WanVACEPipeline.from_pretrained(mp, vae=vae, torch_dtype=torch.bfloat16)
pipe.to("cuda")  # 14B 模型 ~44.5GB
```
- VAE: **float32** (encode 精度)
- Transformer + text_encoder: **bfloat16** (省显存)
- 总加载: ~44.5GB / 119GB

#### LoRA 配置
```python
LoraConfig(
    r=32, lora_alpha=64,
    target_modules=["to_q","to_k","to_v","to_out.0","to_fc1","to_fc2"],
    lora_dropout=0.05, bias="none"
)
# 训练参数: ~125M (0.36% of 17.4B)
# 训练后 .to(torch.bfloat16) 对齐 dtype
```

#### Gradient Checkpointing
```python
pipe.transformer.gradient_checkpointing_enable()
pipe.transformer.enable_input_require_grads()
```
省 ~60% 激活值显存 (代价: ~30% 额外计算)。

#### 训练循环 (flow-matching)

每个 step:

```python
# 1. 加载样本 (200 帧 + 200 mask)
frames, masks = load_sample(sample_id, N_FRAMES)

# 2. 用 pipeline 自带函数生成 conditioning (96 通道)
#    这是关键: 不能手动 VAE encode, 必须用 pipeline 的 prepare_* 函数
video, mask, ref = pipe.preprocess_conditions(
    video=frames, mask=masks, reference_images=None,
    batch_size=1, height=480, width=832, num_frames=N_FRAMES,
    dtype=torch.float32, device="cuda")

cond_lat = pipe.prepare_video_latents(video, mask, ref, None, "cuda")
msk_prep = pipe.prepare_masks(mask, ref, None)
conditioning = torch.cat([cond_lat, msk_prep], dim=1).to(torch.bfloat16)
# conditioning shape: [1, 96, T_latent, 60, 104]

# 3. VAE encode → clean latents (分块避免 OOM)
clean = vae_encode_chunked(video)  # 每 25 帧一块, cat 起来
# clean shape: [1, 16, T_latent, 60, 104]

# 4. flow-matching 加噪
t_val = random.random()  # 均匀采样 [0, 1]
noise = torch.randn_like(clean)
noisy = ((1 - t_val) * clean + t_val * noise).to(torch.bfloat16)
t_int = torch.tensor([int(t_val * 1000)], device="cuda")

# 5. Transformer 前向 (关键参数)
pred = pipe.transformer(
    hidden_states=noisy,           # [1, 16, T, 60, 104] bf16
    timestep=t_int,                # [1]
    encoder_hidden_states=text_emb,# [1, 512, 4096] bf16
    control_hidden_states=conditioning,             # [1, 96, T, 60, 104] bf16
    control_hidden_states_scale=torch.tensor([1.0]*8, device="cuda"),  # 8 个条件通道
)
pred = pred.sample  # [1, 16, T, 60, 104]

# 6. Loss + 反传
loss = F.mse_loss(pred.float(), clean.float())  # float 计算 loss
opt.zero_grad()
loss.backward()
clip_grad_norm_(lora_params, 1.0)
opt.step()
sched.step()  # 余弦退火
```

#### 关键 dtype 规则 (踩过的坑)

| 组件 | dtype | 原因 |
|------|-------|------|
| VAE | float32 | encode 精度; bf16 输入会报 dtype 不匹配 |
| VAE 输入 | float32 | 与 VAE 参数对齐 |
| clean latents → transformer | **.to(bf16)** | transformer 是 bf16 |
| noisy latents | **.to(bf16)** | flow-matching 中 `t`(float32)会提升 dtype, 必须 cast 回 bf16 |
| LoRA 参数 | **.to(bf16)** | PEFT 默认 float32, 不转会 bias 类型不匹配 |
| conditioning | **.to(bf16)** | prepare 后 cast |
| control_hidden_states_scale | **torch.tensor([1.0]*8)** | 长度必须=8 (VACE 有 8 个条件通道), 不能是 float |

#### 分块 VAE encode

200 帧一次性 VAE encode 会 OOM。分块处理:

```python
def vae_encode_chunked(video_tensor, chunk=25):
    """每 25 帧 encode 一次, cat 起来。"""
    _, C, T, H, W = video_tensor.shape
    latents = []
    with torch.no_grad():
        for s in range(0, T, chunk):
            seg = video_tensor[:, :, s:e, :, :]
            lat = pipe.vae.encode(seg).latent_dist.sample().to(torch.bfloat16)
            latents.append(lat)
    return torch.cat(latents, dim=2)
```

#### OOM 处理

```python
except RuntimeError as e:
    if "out of memory" in str(e).lower():
        torch.cuda.empty_cache()
        gc.collect()
        continue  # 跳过这一步, 下一步重试
```

#### 训练参数

| 参数 | 值 | 说明 |
|------|-----|------|
| N_FRAMES | 200 | 每样本帧数 (125 进 + 75 出, 8 秒) |
| TOTAL_STEPS | 500 | 总训练步数 |
| SAVE_EVERY | 50 | 每 50 步存一次 LoRA |
| LR | 5e-5 | 初始学习率 (余弦退火) |
| LORA_R | 32 | LoRA 秩 (rank 16 验证过, 32 更强) |
| VAE_CHUNK | 25 | VAE 分块大小 |

#### 显存使用 (4 帧实测)

| 组件 | 显存 |
|------|------|
| 模型加载 (14B bf16) | 44.5GB |
| 推理 (4 帧) | 47.3GB |
| 训练 (4 帧, LoRA + grad ckpt) | 47.3GB |
| 训练 (200 帧, 预估) | ~90-110GB (可能 OOM) |

#### 每步耗时

| 帧数 | 秒/步 | 500 步总时 |
|------|-------|-----------|
| 4 | 3.7s | ~30 min |
| 200 | ~150-180s (预估) | ~20-25 h |

#### 运行

```bash
scp /tmp/train_vace_full.py jojo@192.168.1.217:/tmp/
ssh jojo@192.168.1.217 '. ~/.foodball_env
cd ~/workspace/3D-Shot-Posture-Dataset
nohup .venv/bin/python -u /tmp/train_vace_full.py > /tmp/train_full.log 2>&1 &'
```

#### 监控

```bash
# 实时看 loss
ssh jojo@192.168.1.217 'tail -f /tmp/train_full.log'

# 输出格式:
# step | loss    | lr     | sec  | GB   | avg10  | ETA
#    1 | 1.5234  | 5.0e-5 |  165 | 95.2 | 1.5234 | 23.0h
```

---

## Step 3: 推理 + 对比

### 加载 LoRA 推理

```python
pipe = WanVACEPipeline.from_pretrained(mp, vae=vae, torch_dtype=torch.bfloat16)
pipe.to("cuda")
pipe.transformer = PeftModel.from_pretrained(pipe.transformer, lora_path)
pipe.transformer = pipe.transformer.to(torch.bfloat16)
pipe.transformer.eval()

output = pipe(
    prompt="professional soccer match, Real Madrid in white jerseys",
    video=frames,       # 输入帧 (PIL list)
    mask=masks,         # mask (PIL list)
    num_frames=75,      # 输出帧数
    num_inference_steps=15,
    height=480, width=832,
    guidance_scale=5.0,
)
```

### 预训练 vs 微调对比

```python
# 分别跑 pretrained 和 finetuned, 存对比图 (原始 | mask | 输出)
# 脚本: /tmp/vace_compare.py
```

---

## 调试历史 (踩过的坑)

| 问题 | 原因 | 修复 |
|------|------|------|
| `TypeError: object of type 'Image' has no len()` | VACE 的 video 参数要 list 不是单 Image | `video=[img]` |
| `NameError: name 'ftfy' is not defined` | 缺 ftfy (Wan tokenizer 需要) | `pip install ftfy sentencepiece` |
| `RuntimeError: Input type (BFloat16) and bias type (float)` | VAE float32 收到 bf16 输入 | vid_tensor `.to(float32)` |
| `AttributeError: 'FrozenDict' has no attribute 'scaling_factor'` | Wan VAE 用 latents_mean/std 不是 scaling_factor | 去掉 scaling |
| `TypeError: unbind(): must be Tensor, not float` | control_hidden_states_scale 传了 float | `torch.tensor([1.0]*8)` |
| `ValueError: Length 1 should be equal to 8` | VACE 有 8 个条件通道 | scale 长度=8 |
| `RuntimeError: expected 96 channels, got 16` | control 直接传了 VAE latent (16ch) | 用 pipeline 的 prepare_video_latents + prepare_masks → concat (96ch) |
| LoRA bias dtype 不匹配 | PEFT 默认 float32 | `.to(bf16)` after get_peft_model |
| print 日志不刷新 | nohup 缓冲 stdout | `python -u` (unbuffered) |

---

## 文件清单 (DGX)

```
~/workspace/
├── soccernet_cr7/              # 149GB, 74 场皇马 720p 视频
├── wan_vace_14b/               # 70GB, Wan2.1-VACE-14B 模型
├── train_full/                 # 训练数据 (帧+mask)
│   ├── manifest.json
│   └── m000_s000/ ... m073_s004/
├── vace_lora_full/             # LoRA 训练输出
│   ├── step50/ ... step500/
│   └── final/
└── compare_out/                # 预训练 vs 微调对比图
```

---

## 下一步方向

1. **年代条件**: 当前训练不分年代; 下一步加 era embedding (2014-15/15-16/16-17)。
2. **偏离度旋钮**: 推理时控制 conditioning_scale → 怀旧(只改 C罗+球)↔ 物理(全场景级联)。
3. **球 mask**: 当前只 mask 球员; 加球检测 → mask 球 → 模型学球物理。
4. **更长序列**: 200 帧 (8s) → 500+ 帧 (20s) 完整进攻回合。
5. **更高分辨率**: 480 → 720 → 1080。
