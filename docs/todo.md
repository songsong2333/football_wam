# 开发进度与 TODO

## 已完成

### Phase 1: 数据层 ✅
- [x] 核心数据结构 (GameState, PlayerState, BallState, Action)
- [x] SoccerNet 数据加载器 (含合成数据生成)
- [x] StatsBomb 数据加载器
- [x] 数据预处理器 (state=424, action=5)
- [x] 合成数据生成 (50场比赛 → 2.7M 样本, 8.6GB)

### Phase 2: 从零世界模型 ✅ (初版，已被 Cosmos3 方案替代)
- [x] DiffusionWorldModel (DiT backbone, GaussianDiffusion)
- [x] ActionSpace 定义与采样
- [x] Graph Transformer / DiT backbone
- [x] 训练循环 (mixed precision, gradient checkpointing)

### Phase 3: Action Model ✅
- [x] PolicyEvaluator (Graph Transformer + 双头 value/risk)
- [x] 反事实 TD 学习 (ReplayBuffer, contrastive loss)
- [x] 风险估计 (蒙特卡洛, 反击/抢断/传球风险)

### Phase 4: Counterfactual Engine ✅
- [x] CounterfactualEngine (最优动作搜索, regret 计算)
- [x] KeyMomentDetector (关键时刻检测, 分类)
- [x] MCTS / Beam Search

### Phase 5: Analysis & Visualization ✅
- [x] 赛后报告生成 (球员评分 A-F, 战术洞察, xG 分析)
- [x] 指标计算 (xG, xT, regret, 传球成功率, 空间创造)
- [x] 解释生成 (自然语言决策解释)
- [x] Minimap / 动作对比 / 热力图
- [x] Streamlit 交互沙盒

### Phase 6: Cosmos3 适配 ✅ (代码完成，待 GPU 验证)
- [x] Cosmos3 架构分析 (transformer config, MoE 结构, action 接口)
- [x] StateEncoder (424→7×4096, 5.4M params)
- [x] StateDecoder (7×4096→424, 5.5M params)
- [x] ActionAdapter (5↔64, 0.1M params)
- [x] SoccerCosmos3Model (完整前向/训练/推理接口)
- [x] LoRA 配置 (rank=16, alpha=32, targets=q/k/v/o_proj_moe_gen)
- [x] 下载脚本 (scripts/download_cosmos3.py)
- [x] 微调脚本 (scripts/train_cosmos3_soccer.py)

### Phase 7: Bug 修复 ✅
- [x] `report.py` 缺少 `Tuple` 导入
- [x] `action_comparison.py` 缺少 `Tuple` 导入
- [x] `counterfactual/__init__.py` 导出不存在的 `identify_key_moments`
- [x] `risk_estimation.py` 重复参数 + 语法错误
- [x] h5py 依赖缺失

---

## TODO (待完成)

### P0: GPU 环境验证 (需要 A100)

- [ ] 在 A100 上运行 `scripts/download_cosmos3.py` 下载完整模型
- [ ] 验证 `Cosmos3OmniTransformer.from_pretrained()` 能正确加载
- [ ] 验证 `action_proj_in/out` 的实际调用接口 (diffusers 实现)
- [ ] 跑通 `train_cosmos3_soccer.py` 单步 forward
- [ ] 验证 LoRA (peft) 正确注入到 `q_proj_moe_gen` 等层
- [ ] 确认显存占用符合预期 (~46GB)

### P1: 训练 Pipeline 完善

- [ ] 修正 `SoccerCosmos3Model.forward()` 中 action_proj_in/out 的调用方式
- [ ] 实现 flow-matching 训练目标 (匹配 Cosmos3 原始 rectified flow)
- [ ] 添加 `embodiment_domain` 条件 (足球 = domain 32)
- [ ] 添加 text conditioning (可选：用文字描述比赛状态作为条件)
- [ ] 实现 multi-GPU 训练 (DDP / FSDP)
- [ ] 添加 WandB / TensorBoard 日志
- [ ] 添加 checkpoint 保存/恢复
- [ ] 实现推理脚本 `scripts/inference_cosmos3_soccer.py`

### P2: 数据改进

- [ ] 下载真实 SoccerNet 追踪数据
- [ ] 改进合成数据生成器 (更真实的阵型/移动模式)
- [ ] 实现 kloppy 数据适配器 (统一 SoccerNet/StatsBomb 格式)
- [ ] 数据验证脚本 (检查 state/action 范围、缺失值、分布)
- [ ] 训练/验证/测试集划分

### P3: 模型改进

- [ ] 修正 `configs/world_model.yaml` 中 state_dim: 44 → 424
- [ ] 考虑将 state chunk 维度从 64 改为 patch_latent_dim=192 (更贴近 Cosmos3 的视觉 token 设计)
- [ ] 实验：是否需要加入 timestep embedding 对齐 Cosmos3 的 diffusion 训练
- [ ] 实现 Cosmos3 的 UniPC scheduler 用于推理去噪
- [ ] 添加 gradient checkpointing 减少显存

### P4: 评估与可视化

- [ ] World Model 评估指标 (State Prediction MSE, Ball Position MSE)
- [ ] Action Model 评估 (Value Correlation, Risk Calibration)
- [ ] 关键时刻检测评估 (Precision/Recall vs 教练标注)
- [ ] 端到端评估脚本
- [ ] 可视化：Cosmos3 预测轨迹 vs 实际轨迹对比

### P5: 工程改进

- [ ] 添加 `pyproject.toml` 中的 `[tool.poetry.scripts]` 入口点
- [ ] CI/CD (lint + test)
- [ ] Docker 镜像 (含 CUDA, diffusers, peft)
- [ ] 模型推理 API 服务 (FastAPI)
- [ ] 配置统一管理 (hydra 或 dataclass)
