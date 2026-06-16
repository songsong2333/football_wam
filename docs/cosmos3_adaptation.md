# Cosmos3 适配方案

## 为什么选择 Cosmos3-Nano-Policy-DROID

| 对比项 | 从零训练 DiT | Cosmos3-Nano-Policy-DROID |
|--------|-------------|--------------------------|
| 参数量 | 19M | 16B (只 LoRA ~19M 可训练) |
| 预训练知识 | 无 | 物理世界时空推理 + 动作预测 |
| 训练数据需求 | 数亿样本 | 数十万样本微调 |
| 显存需求 (训练) | <4 GB | ~46 GB (2×A100 80GB) |
| 收敛速度 | 慢，从零学起 | 快，利用预训练表征 |

## Cosmos3 架构分析

### Transformer 配置 (`transformer/config.json`)

```json
{
  "_class_name": "Cosmos3OmniTransformer",
  "hidden_size": 4096,
  "num_hidden_layers": 36,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "intermediate_size": 12288,
  "action_dim": 64,
  "action_gen": true,
  "use_moe": true,
  "vocab_size": 151936
}
```

### MoE 双塔结构

```
Input Tokens
     │
     ▼
┌─────────────────────────────────────┐
│ Shared Self-Attention (32 heads)     │  ← 跨模态交互
├──────────────┬──────────────────────┤
│ Reasoning FFN│ Generation FFN (MoE) │  ← 各自专业化
│ (文本/推理)   │ (视觉/动作/生成)      │
└──────────────┴──────────────────────┘
```

- 共享注意力层：跨模态信息交互
- 独立 FFN：reasoning tower (文本理解) + generation tower (视觉/动作生成)
- LoRA 目标：仅 `q/k/v/o_proj_moe_gen`（generation tower 的注意力层）

### 动作相关权重

| 权重名 | 形状 | 用途 |
|--------|------|------|
| `action_modality_embed` | (1, hidden_size) | 动作模态嵌入 |
| `action_proj_in.fc.weight` | (hidden_size, 64) | 64→4096 投影 |
| `action_proj_in.bias.weight` | (hidden_size,) | 偏置 |
| `action_proj_out.fc.weight` | (64, hidden_size) | 4096→64 投影 |
| `action_proj_out.bias.weight` | (64,) | 偏置 |

### 其他组件

| 组件 | 模型 | 用途 | 足球任务是否需要 |
|------|------|------|----------------|
| Vision Encoder | Qwen3-VL (27层, 1152 hidden) | 图像/视频编码 | **不需要** |
| VAE | AutoencoderKLWan | 视频编解码 | **不需要** |
| Text Tokenizer | Qwen2TokenizerFast | 文本处理 | 可选（用于条件） |
| VLM | Qwen3-VL-8B-Instruct | 视觉语言理解 | 可选（用于推理） |

## 适配器设计

### StateEncoder (5.4M params)

```
424 → pad 448 → reshape (7, 64) → shared MLP (64→1024→1024→4096)
  → + position_embed + modality_embed → LayerNorm → (7, 4096)
```

- 将 424 维状态切为 7 个 64 维 chunk（与 action_dim=64 对齐）
- 共享 MLP 编码每个 chunk，加可学习位置/模态嵌入

### StateDecoder (5.5M params)

```
(7, 4096) → LayerNorm → shared MLP (4096→1024→1024→64)
  → reshape (448) → slice 424 + 0.1*correction → (424)
```

- 与 encoder 对称的解码结构
- 保留 slice + 小残差修正，避免 padding 区域信息丢失

### ActionAdapter (0.1M params)

```
encode: (5) → MLP (5→256→256→64)     → 适配 Cosmos3 action_dim
decode: (64) → MLP (64→256→256→5)    → 还原足球动作
```

### 整体数据流

```
state (424) ──► StateEncoder ──► 7 state tokens (4096)
action (5)  ──► ActionAdapter ──► 64-dim ──► action_proj_in ──► 1 action token (4096)
                                                              │
                                                   Cosmos3 Transformer (36层, LoRA)
                                                              │
                                   state out ──► StateDecoder ──► next_state (424)
                                   action out ──► action_proj_out ──► ActionAdapter.decode ──► pred_action (5)
```

## 显存需求 (2×A100 80GB = 160GB)

| 组件 | 显存 | 备注 |
|------|------|------|
| Cosmos3 transformer (BF16) | 30.4 GB | 冻结 + LoRA |
| 新 adapter 权重 | 0.02 GB | 全部可训练 |
| LoRA 权重 | 0.04 GB | ~19M 可训练参数 |
| Optimizer (Adam, adapter+LoRA only) | 0.2 GB | 仅可训练参数有状态 |
| Gradients | 0.1 GB | 仅可训练参数 |
| Activations (bs=4) | ~15 GB | gradient checkpointing 可减半 |
| **总计** | **~46 GB** | 单卡即可，2卡并行更宽裕 |

## 下载与训练

```bash
# 1. 下载模型（仅 transformer + tokenizer，~30GB）
python scripts/download_cosmos3.py \
    --model nvidia/Cosmos3-Nano-Policy-DROID \
    --output-dir data/raw/models

# 2. 微调训练
python scripts/train_cosmos3_soccer.py \
    --model-path data/raw/models/Cosmos3-Nano-Policy-DROID \
    --data-path data/processed/training_data.npy \
    --output-dir checkpoints/cosmos3_soccer \
    --batch-size 4 \
    --num-epochs 10

# 3. 推理
# TODO: 待实现推理脚本
```

## 风险与注意事项

1. **Cosmos3 的 `action_proj_in/out` 接口假设**: 代码中假设这两个层可以直接调用，但实际 diffusers 实现可能需要通过 `Cosmos3OmniTransformer` 的 forward 方法调用，需在 GPU 上验证
2. **Flow matching 目标**: Cosmos3 使用 rectified flow (不是标准 DDPM)，训练损失函数需要匹配原始实现
3. **embodiment domain**: Cosmos3 有 `num_embodiment_domains=32`，足球任务应使用一个新的 domain ID
4. **diffusers 版本**: 需要 diffusers>=0.37.1 才支持 Cosmos3OmniTransformer
