# 数据处理 Pipeline

本文档记录从原始比赛数据到 WAM 训练样本的完整链路，以及 action 在当前数据中是如何产生的。

> 维度定义详见 [model_io.md](model_io.md)。本文以**代码实际行为**为准；凡与 model_io.md 不一致处，在文末「已知问题」中列出。

## 整体链路

```
scripts/download_data.py --dataset synthetic --num-matches N
        │
        ▼
SoccerNetLoader._generate_synthetic_match()        # src/data/soccer_net_downloader.py:267
   → 生成 N 场 MatchData（每场 54000 帧 @ 10Hz）
        │
        ▼
DataPreprocessor.preprocess_matches()              # src/data/preprocessor.py:396
   对每场逐帧配对 (state_t, state_{t+1})：
        │
        ├─ _state_to_features(state)      → (424,)  归一化状态向量
        ├─ _infer_action(state, next)     → dict    从状态转移反推动作
        ├─ _action_to_features(action)    → (5,)    归一化动作向量
        └─ _calculate_reward(...)         → float   奖励标量
        │
        ▼
data/processed/training_data.npy                   # dict，见下文「存储格式」
        │
        ▼
SoccerStateDataset (scripts/train_cosmos3_soccer.py:36)
   → batch['action'] (B, 5)
        │
        ▼
SoccerCosmos3Model.compute_loss(state, action, next_state)
```

## 1. 合成数据生成

入口：`scripts/download_data.py`，`--dataset synthetic` 分支调用 `SoccerNetLoader._generate_synthetic_match`。

- 每场 `duration=5400s`，`num_frames = duration * 10 = 54000` 帧（10 Hz）。
- **球**：以球场中心 (52.5, 34) 为均值做高斯随机漫步，clip 到 [0,105]×[0,68]；速度独立采样 `N(0, 0.1)`。
- **球员**：22 人（HOME/AWAY 各 11），基础位置按队伍偏移 ±35m，每帧叠加 `N(0,2)` 抖动；速度 `N(0, 0.05)`；role 由 `_infer_role(j, team)` 按 jersey 决定。
- **控球**：`_determine_possession(ball, players)` 取离球最近的球员所属队伍。
- 比分为固定 (0, 0)，无事件标注。

> 已知缺陷：球员位置是独立随机漫步，无阵型约束、无战术移动，与真实比赛分布差距大（见 `todo.md` P2）。

## 2. 状态向量 (424 维)

由 `_state_to_features` (`preprocessor.py:117`) 生成，**实际布局**如下（与 model_io.md 略有出入，以此为准）：

```
[0:6]   Ball (6 dim)
        x, y        位置，/105, /68         → [0,1]
        vx, vy      速度，/20               → [-1,1]   ← 注意是 /20，非 /10
        z, vz       高度，/10               → [0,1]
[6:424] 22 Players × 19 dim (418 dim)
        每个球员：
        [0]   team      0=HOME, 1=AWAY
        [1:3] x, y      位置 /105, /68       → [0,1]
        [3:5] vx, vy    速度 /10             → [-1,1]
        [5]   stamina   /100                 → [0,1]
        [6:19] role     13 维 one-hot        ← len(PlayerRole)=13，含 CAM
```

校验：`6 + 22 × 19 = 424` ✓（由 `DataPreprocessor.get_state_dim()` 计算）。

球员排序：`sorted(active_players, key=(team.value, player_id))`，保证帧间对齐。

## 3. 动作向量 (5 维) —— 当前数据的重点

### 3.1 action 不是标注的，是推断出来的

合成数据**没有任何动作事件标注**。每个样本的 action 由 `_infer_action(state, next_state)` (`preprocessor.py:200`) 从相邻两帧反推：

1. 计算球位移 `ball_dx, ball_dy, ball_distance`。
2. `previous_holder` = 当前帧离球最近的球员；`closest_player` = 下一帧离球最近的球员。
3. 判定 `type`：

   | 条件 | type |
   |------|------|
   | 持球人变了，且对方队伍 | 3 (Tackle) |
   | 持球人变了，同队 | 0 (Pass) |
   | 持球人没变，`ball_distance > 5` | 2 (Dribble) |
   | 持球人没变，`ball_distance > 2` | 0 (Pass，短传) |
   | 其它 | 0 (默认 Pass) |

4. `power = min(ball_distance * 5, 100)`，`angle = arctan2(ball_dy, ball_dx)`。
5. `target_position` = 下一帧球的位置。

### 3.2 向量化与归一化

`_action_to_features` (`preprocessor.py:173`) 输出 5 维：

```
[0] type       整数（0-5，但推断只产生 0/2/3）
[1] target_x   /105           → [0,1]
[2] target_y   /68            → [0,1]
[3] power      /100           → [0,1]
[4] angle      /π             → [-1,1]
```

type 编码（来自 `action_space.py` ACTION_TYPES，与 `model_io.md` 一致）：
`0=PASS 1=SHOOT 2=DRIBBLE 3=TACKLE 4=CROSS 5=CLEARANCE`。

## 4. 奖励

`_calculate_reward` (`preprocessor.py:256`)：

- 球向进攻方向推进：`ball_progress / FIELD_WIDTH`（[-1,1]）。
- `type == 4`（被当作 Shoot）：命中球门范围 +1，进球 +10，偏出 -0.5。
- `type == 3`（Tackle）：控球权翻转 +2，失败 -1。

> 见「已知问题」：type 编号错位导致射门奖励实际永不触发。

## 5. 存储格式

`create_training_samples` (`preprocessor.py:499`) 把所有样本存为单个 `.npy`（`np.save(..., allow_pickle=True)`），内容是 dict：

```python
{
    'states':      np.float32 (N, 424),
    'actions':     np.float32 (N, 5),
    'next_states': np.float32 (N, 424),
    'rewards':     np.float32 (N,),
}
```

加载方式（`train_cosmos3_soccer.py:40`）：
```python
data = np.load(data_path, allow_pickle=True).item()
states      = data['states']
actions     = data['actions']
next_states = data['next_states']
rewards     = data['rewards']
```

当前合成数据统计见 [model_io.md 数据统计](model_io.md#数据统计-当前合成数据)（~2.7M 样本，8.6 GB）。

## 6. 喂给 WAM

1. `SoccerStateDataset.__getitem__` 返回 `{'state','action','next_state','reward'}`。
2. 训练步：`model.compute_loss(state, action, next_state)`。
3. `compute_loss` (`state_encoder.py:380`) 用 flow-matching：对 `next_state` 加噪 → `forward(noisy_next_state, action, timestep)` → MSE 还原。**action 作为条件**。
4. `forward` (`state_encoder.py:303`) 内 action 路径：
   ```
   action (B,5) → ActionAdapter.encode (5→64) → unsqueeze → action_proj_in (64→4096)
                → + action_modality_embed → 1 个 action token
                → 与 7 个 state token 拼成 8 token → Cosmos3 Transformer (LoRA)
   ```

## 已知问题

1. **推断的 action 类型不完整**：`_infer_action` 只产生 `{0 Pass, 2 Dribble, 3 Tackle}`，从不产生 `1 SHOOT / 4 CROSS / 5 CLEARANCE`。合成数据里没有射门/传中/解围样本。

2. **`_calculate_reward` 的 type 编号错位**：判 Shoot 用 `type == 4`（应为 1），判 Tackle 用 `type == 3`（正确）。由于推断从不出 1，且代码判的是 4，**射门奖励永远不触发**。

3. **`model_io.md` 与代码不符**（以此文档 §2 为准）：
   - model_io.md 标 Ball 为 `[0:4] 4 维`，实际 6 维（含 z, vz）。
   - model_io.md 标 role 为 `12 维 one-hot`，实际 13 维（`PlayerRole` 含 CAM）。
   - model_io.md 标球速归一化 `/10`，实际 `/20`（球员速度仍是 `/10`）。

4. **`configs/world_model.yaml` `state_dim: 44` 过时**，实际 424（已记于 `todo.md` P3）。

5. **`ActionType` enum 与训练用编码不一致**：`schemas.py` 的 `ActionType` 有 11 个值（含 INTERCEPTION/SAVE/FOUL 等），而 `action_space.py` 的 `ACTION_TYPES` 只用其中 6 个，且 `_infer_action` 直接写死 int，未走 enum。
