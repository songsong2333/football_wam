# 开发进度与 TODO

> ⚠️ **方向已转(方案3,2026-06)**:原 WAM(赛后战术反事实复盘)死穴是"外部最优动作 GT 靠规则搞不出";方案2(Cosmos3 top-down fd)卡在 cosmos-framework 重安装 + 视频预训练对 top-down 域迁移未证。两条**搁置归档**(见下方"搁置资产")。
>
> 新方向:**位置×技能轴** 的球员行为模型 `behavior = f(局面, 位置, 技能档位)`,一条主干喂三个模式——分档对比(同位置 CR7/拉什福德/萨内)/ 明星代入 / 自评(业余,拟合到学好的轴上)。**v1 分析优先**(证明技能轴非纯统计),v2 生成优先。计划见 `~/.claude/plans/cheeky-sleeping-pony.md`。
>
> **数据来源修正**:SoccerNet 不标球员身份与技能档位。身份来自 FBref/StatsBomb,档位标签来自 FIFA OVR / Transfermarkt 身价。**v1 不需要视频**。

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

### Phase 8: 方案2 视频世界模型 (Top-down fd) — CPU 部分完成 ✅

> 架构决策: 放弃 424 维手工 token 喂 Cosmos3 (绕开视频预训练先验), 改为渲染
> top-down 帧 → Cosmos3 原生 forward-dynamics 路径 (起始帧 + action → 预测下一帧)。
> 计划详见 `/Users/jojo/.claude/plans/cheeky-sleeping-pony.md`。
>
> ⚠️ 接口落实后修正: **Cosmos3 不在 diffusers** (diffusers 0.38 只有 Cosmos 1/2)。
> `state_encoder.py` 的 `from diffusers import Cosmos3OmniTransformer` 从未跑通;
> `video_world_model.py` 的 diffusers 脚手架是错误抽象, 已废弃。fd 走 cosmos-framework
> CLI (`cosmos_framework.scripts.inference`), 输入 JSONL spec {vision_path, action_path,
> model_mode: forward_dynamics}。action = 控球球员位姿增量轨迹, 填 DROID [16,10] 格式。

- [x] `src/data/topdown_renderer.py` — GameState→512² RGB (PIL/numpy, 确定性, 缓存基础球场)
  - 自然化双色草坪条纹 + 白标线 + 队伍色 + role 环 + 速度箭头 + possession 环
- [x] `scripts/render_dataset.py` — 预渲染比赛帧到 uint8 memmap + index.json (解耦渲染与训练)
- [x] 渲染正确性验证 (图分析核对: 标线/22人/role环/球/速度箭头/草坪条纹)
- [x] `scripts/download_cosmos3.py` VAE 下载默认开启
- [x] 接口落实: 读 cookbook 确认 fd 走 cosmos-framework CLI (非 diffusers); action 走 DROID [16,10] embodiment
- [x] `src/data/cosmos_fd_exporter.py` — MatchData→JSONL spec + 动作轨迹文件 (控球球员位姿增量, DROID 格式) — 已建并验证
- [x] 标记 `video_world_model.py` / `state_encoder.py` diffusers 路径废弃

---

## TODO (待完成)

### 方案3 v1 — 位置×技能轴(分析优先,当前主线) [已放弃 2026-06]

> 探针结论: FBref 单赛季统计无法预测 FIFA OVR(全模型 R²≤0)。FIFA OVR 是属性驱动、
> 与赛季统计脱钩; 不建模评分了。产品改为"选球员→看他这个赛季 FIFA 卡 + 他会如何处理(生成)"。

### 方案3 v1.5 — 球员 FIFA 卡 + 行为(当前主线)

- [x] FIFA 数据: FC24 `male_players.csv`(Overall + 6 属性 + Position + Name/Club)已下
- [ ] 多年版 FIFA 卡(2015–2024,Kaggle 数据集有 15–22 + 24): 选球员 → 看跨年能力变化
- [ ] 球员选择 UI(选偶像 + 赛季)→ 显示 FIFA 能力卡(查表, 易)
- [ ] **生成(难, 真正出彩)**: 选球员 + 情境 → "他会如何处理"。身份条件生成, 非 Cosmos3
- [ ] 情境来源定义: 真实片段(事件/视频查表, 中) vs 生成(难)

### v2(生成,后续)— 身份条件视频模型(基座 Wan2.2/Hunyuan,非 Cosmos3)

> 三场景同主干 `generate(situation_video, target_player, [era])`:
> ① 你的业余录像 → 你的偶像(某赛季)处理 ② 真实漏球 → 同球员不同年代(巅峰C罗)③ 真实漏球 → 换成另一球员(换C罗就进了)。
> **生成 ≠ 证明**: 模型产"看似合理的片段", 非真实反事实概率; 卖情绪价值, 不当证据。
> 难度: 场景2≈3 < 场景1(业余最难)。共享 per-player-per-season 风格模型主干。

- [ ] **Go/No-Go**: 强视频基座 + 球员参考图 → 生成短片段, 验"连像不像该球员都做不到"则止损
- [ ] 选基座: Wan2.2-I2V / HunyuanVideo / 视频 IP-Adapter + 球员 LoRA(非 Cosmos3)
- [ ] per-player 素材收集(C罗几十年素材最充足)+ 身份/年代适配器
- [ ] 三场景按 场景2/3 → 场景1 顺序落地

#### 关键调研发现(2026-06):动作风格 ≠ 脸部身份
> 身份保持视频(ConsisID/Phantom/ID-Animator/HunyuanCustom/Stand-In)几乎都为**脸部/特写**设计;
> 转播足球是**全身小脸**, 辨识度来自**步态/射门动作(motion style)**, 非脸。
> 现成身份工具不直接适用。

#### 用户澄清(2026-06):场景2 = 同一局面下,巅峰 vs 暮年 C罗各自如何处理球,做怀旧对比
> 不是"系统改决策"。是分别生成/展示两代 C罗的**真实处理风格**, 并排怀旧。
> 风格差异(巅峰更快等)自然流露即可, 不硬掰动作。
> 怀旧 = 视觉/情绪 → tracking 空间抽象点子不合适, 介质是视频/画面。
> v0(推荐, 真、怀旧、零生成): 检索巅峰期 vs 暮年期 C罗在可比局面下的**真实片段**并排。
> v1(前沿): era 条件视频生成(巅峰/暮年 C罗各自风格)。

- [ ] 广播集锦 + 球衣OCR×阵容 取球员身份
- [ ] 身份+档位条件生成("档位T在此局面怎么做"); 难点: 身份/技能解耦、视频时序一致性
- [ ] 自评(业余): 追"你" → 拟合到 v1 学好的轴 → 定位档位

### ⬇️ 以下为方案1/2(已搁置,仅归档参考)

### P0: GPU 环境验证 (需要 A100) [搁置]

- [ ] 在 A100 上运行 `scripts/download_cosmos3.py` 下载完整模型 (默认含 VAE)
- [ ] 验证 `Cosmos3OmniTransformer.from_pretrained()` 能正确加载
- [ ] 验证 `action_proj_in/out` 的实际调用接口 (diffusers 实现)
- [ ] 跑通 `train_cosmos3_soccer.py` 单步 forward
- [ ] 验证 LoRA (peft) 正确注入到 `q_proj_moe_gen` 等层
- [ ] 确认显存占用符合预期 (~46GB)

### P0-GPU: 方案2 fd 路径 (视频世界模型, 需 GPU) — 阻塞中

> fd 走 cosmos-framework CLI (非 diffusers)。action = 控球球员位姿增量, DROID [16,10] 格式。

- [ ] GPU 机 `git clone cosmos-framework` + `uv sync --group=cu130-train` + 下 Cosmos3-Nano checkpoint
- [ ] **Go/No-Go 闸门**: 渲染起始 PNG + 占位动作轨迹 → `cosmos_framework.scripts.inference --model_mode forward_dynamics` → 检查 `vision.mp4` 是否合理 (任何微调前)
- [ ] 对照 cosmos-framework 源码确认动作编码: 6D 旋转 identity 约定、夹爪语义、DROID 动作归一化统计量 (Go/No-Go 用预训练模型时必须匹配, 否则 action token 越界)
- [ ] VAE 往返验证 (cosmos-framework 内, encode→decode 重建无明显失真)
- [ ] cosmos-framework 训练路径接入 (起始帧, 动作轨迹, 目标视频) 数据, 小数据微调闭环 (loss 下降)
- [ ] `counterfactual/engine.py` + `analysis/`: fd rollout → 感知读回 possession/球位/比分算奖励; 424 维作 GT 监督
- [ ] 反事实冒烟: 同起始帧改动作轨迹, rollout 帧序列可区分且读回方向合理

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
- [ ] **修复 `_infer_action` 只产生 type {0,2,3}**：补充 SHOOT/CROSS/CLEARANCE 的推断规则（如球奔向球门→SHOOT，边路起球→CROSS，解围方向→CLEARANCE）
- [ ] **修复 `_calculate_reward` type 编号错位**：Shoot 应判 `type == 1`（当前写 `== 4`，射门奖励永不触发）；建议用 `ActionType` enum 而非硬编码 int
- [ ] **修正 `model_io.md` 维度描述**：Ball 实际 6 维（含 z/vz）、role 实际 13 维 one-hot（含 CAM）、球速归一化 `/20` 而非 `/10`。详见 [data_pipeline.md](data_pipeline.md#已知问题)
- [ ] 统一 `ActionType` enum（11 值）与 `action_space.ACTION_TYPES`（6 值）的编码映射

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
