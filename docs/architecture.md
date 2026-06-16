# 系统架构

## 整体数据流

```
比赛追踪数据 (SoccerNet/StatsBomb)
        │
        ▼
   DataPreprocessor
   (state=424, action=5, next_state=424, reward)
        │
        ▼
┌─────────────────────────────────────────────────┐
│              SoccerCosmos3Model                  │
│                                                  │
│  State (424) → StateEncoder → 7 tokens (4096)   │
│  Action (5)  → ActionAdapter → 1 token  (4096)  │
│                    │                             │
│        Cosmos3 Transformer (LoRA, 36层)         │
│                    │                             │
│  7 tokens → StateDecoder → Next State (424)     │
│  1 token  → action_proj_out → Pred Action (5)   │
└─────────────────────────────────────────────────┘
        │
        ▼
   CounterfactualEngine (MCTS / Beam Search)
        │
        ▼
   Analysis & Visualization
```

## 模块职责

### Data Layer (`src/data/`)

| 文件 | 职责 |
|------|------|
| `schemas.py` | 核心数据结构：GameState, PlayerState, BallState, Action |
| `soccer_net_downloader.py` | SoccerNet 追踪数据加载 + 合成数据生成 |
| `statsbomb_loader.py` | StatsBomb 事件数据加载 |
| `preprocessor.py` | 数据预处理：状态→424维向量，动作→5维向量，缓存 |

### World Model (`src/world_model/`)

从零训练的扩散世界模型（初版，已被 Cosmos3 方案替代）。

| 文件 | 职责 |
|------|------|
| `diffusion_world.py` | 条件扩散模型，GaussianDiffusion |
| `action_space.py` | 足球动作空间定义与采样 |
| `backbone.py` | DiT, Graph Transformer 骨干网络 |
| `training.py` | 训练循环、数据集 |

### Action Model (`src/action_model/`)

| 文件 | 职责 |
|------|------|
| `policy_evaluator.py` | 动作价值+风险双头评估器 |
| `value_learning.py` | 反事实 TD 学习，ReplayBuffer |
| `risk_estimation.py` | 蒙特卡洛风险估计 |

### Counterfactual Engine (`src/counterfactual/`)

| 文件 | 职责 |
|------|------|
| `engine.py` | 核心反事实推理 |
| `key_moment.py` | 关键时刻检测 |
| `search.py` | MCTS, Beam Search |

### Cosmos3 Adapter (`src/cosmos3_adapter/`)

| 文件 | 职责 |
|------|------|
| `config.py` | 适配器配置 |
| `state_encoder.py` | StateEncoder, StateDecoder, ActionAdapter, SoccerCosmos3Model |

### Analysis (`src/analysis/`)

| 文件 | 职责 |
|------|------|
| `report.py` | 赛后报告生成 |
| `metrics.py` | xG, xT, regret 等指标 |
| `explanation.py` | 自然语言解释生成 |

### Visualization (`src/visualization/`)

| 文件 | 职责 |
|------|------|
| `minimap.py` | 球场 + 球员 + 球的可视化 |
| `action_comparison.py` | 实际 vs 最优动作对比 |
| `decision_heatmap.py` | 决策质量热力图 |
| `interactive_sandbox.py` | Streamlit 交互界面 |
