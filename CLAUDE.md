# Soccer WAM - World-Action Model for Soccer Post-Match Analysis

## Project Overview

基于 World-Action Model (WAM) 的足球赛后智能复盘系统。通过扩散模型预测状态转移，使用反事实推理评估球员决策，为教练提供数据驱动的战术建议。

## Architecture

```
Data Layer → World Model (Cosmos3-Nano-Policy-DROID + LoRA) → Action Model → Counterfactual Engine → Analysis & Visualization
```

详细架构见 [docs/architecture.md](docs/architecture.md)。

## Quick Start

```bash
# 环境搭建
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt

# 生成合成数据（测试用）
PYTHONPATH=. python scripts/download_data.py --dataset synthetic --num-matches 50

# 下载 Cosmos3 模型（需要 GPU 机器）
python scripts/download_cosmos3.py

# 微调训练（2×A100 80GB）
python scripts/train_cosmos3_soccer.py \
    --model-path data/raw/models/Cosmos3-Nano-Policy-DROID \
    --data-path data/processed/training_data.npy

# 分析比赛
PYTHONPATH=. python scripts/analyze_match.py --match-id test_match ...

# 交互式沙盒
streamlit run src/visualization/interactive_sandbox.py
```

## Key Decisions

| 决策 | 选择 | 原因 |
|------|------|------|
| 基座模型 | nvidia/Cosmos3-Nano-Policy-DROID (16B) | 原生支持 action_dim=64，MoE 双塔，物理AI预训练 |
| 微调方式 | LoRA (rank=16, alpha=32) | 只训练 ~30M 新参数，2×A100 即可 |
| 状态表示 | 424-dim 向量 (球6 + 22球员×19) | 紧凑且保留完整信息 |
| 动作表示 | 5-dim 向量 (type, x, y, power, angle) | 连续动作空间适合扩散模型 |

## Known Issues

- `configs/world_model.yaml` 中 `state_dim: 44` 已过时，实际数据为 424
- 合成数据的球员位置分布不够真实（随机漫步）；速度与位置脱节（速度独立随机采样，非差分）
- **`src/cosmos3_adapter/state_encoder.py` 的 `from diffusers import Cosmos3OmniTransformer` 是坏的**：Cosmos3 不在 diffusers（0.38 仅 Cosmos 1/2），从未跑通。方案 2 已转向 cosmos-framework fd CLI，见 [docs/gpu_runbook.md](docs/gpu_runbook.md)。`video_world_model.py` 已废弃
- Cosmos3 fd 走 cosmos-framework，action 用 DROID `[16,10]` 控球球员位姿增量 embodiment；归一化/旋转约定待 GPU 对照源码确认

## Documentation

- [架构设计](docs/architecture.md) — 系统架构与数据流
- [数据处理 Pipeline](docs/data_pipeline.md) — 合成数据→推断 action→424/5 维向量→.npy 的完整链路
- [模型输入输出](docs/model_io.md) — State/Action 维度与编码方式
- [Cosmos3 适配方案](docs/cosmos3_adaptation.md) — 基座模型分析与适配器设计
- [GPU 操作清单](docs/gpu_runbook.md) — 方案2 fd 路径 Go/No-Go + 训练(cosmos-framework)
- [开发进度与 TODO](docs/todo.md) — 当前进度与下一步计划
