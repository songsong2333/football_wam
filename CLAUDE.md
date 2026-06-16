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
- 合成数据的球员位置分布不够真实（随机漫步）
- Cosmos3 adapter 的 `forward()` 中 `action_proj_in/out` 接口需在 GPU 上验证

## Documentation

- [架构设计](docs/architecture.md) — 系统架构与数据流
- [模型输入输出](docs/model_io.md) — State/Action 维度与编码方式
- [Cosmos3 适配方案](docs/cosmos3_adaptation.md) — 基座模型分析与适配器设计
- [开发进度与 TODO](docs/todo.md) — 当前进度与下一步计划
