# GPU 操作清单:方案 2 fd 路径(steps 2-3,Go/No-Go + 训练)

> 本机(Mac,无 N 卡)无法跑 16B Cosmos3 推理。这份清单是 steps 2-3 的精确执行步骤,
> 在 GPU 机(Linux + NVIDIA)上照着跑。前置:已建 `src/data/cosmos_fd_exporter.py`
> (产 JSONL spec + 起始帧 + DROID [16,10] 动作轨迹)。

## 0. 环境(GPU 机,一次性)

```bash
# Cosmos3 不在 diffusers, 实现在 cosmos-framework
git clone https://github.com/NVIDIA/cosmos-framework.git
cd cosmos-framework
export HF_TOKEN=<your_token>          # 需 Cosmos3 gated repo 权限
uv sync --all-extras --group=cu130-train   # CUDA 12.x 驱动改 cu128-train
# 模型 checkpoint 由框架拉取/指定; 首次下载几十 GiB
```

## 1. 产 Go/No-Go 输入(本机已能跑,也可在 GPU 机跑)

```bash
PYTHONPATH=. python -m src.data.cosmos_fd_exporter \
    --num-matches 1 --action-mode zero --max-chunks 1
# → data/processed/cosmos_fd/synthetic_0/spec.jsonl (1 行, zero 动作占位)
#   + synthetic_0_chunk0000.png (起始帧) + ..._action.json ([16,10] zero)
```
`--action-mode zero` 故意用零动作:Go/No-Go 只测**视觉通路**(起始 top-down 帧 → 预训练能否产出合理 16 帧),排除动作归一化未匹配的干扰。若这一步输出就垃圾,问题在渲染域而非动作。

## 2. Go/No-Go 闸门(预训练 fd 推理,任何微调前)

```bash
cd cosmos-framework
.venv/bin/python -m cosmos_framework.scripts.inference \
    --no-guardrails \
    -i /path/to/foodball_wam/data/processed/cosmos_fd/synthetic_0/spec.jsonl \
    -o /path/to/go_nogo_out \
    --checkpoint-path <Cosmos3-Nano checkpoint> \
    --image_size 480 \
    --seed 0
# 输出: go_nogo_out/synthetic_0_chunk0000/vision.mp4
```

**判据**:
- ✅ `vision.mp4` 16 帧看起来像合理的足球俯视图延续(球员/球连贯移动,没有爆炸/糊成色块)→ top-down 域有预训练迁移,**方案 2 成立**,继续。
- ❌ 全是垃圾 → 渲染离自然视频太远。先试:`--image_size` 与 cookbook 对齐(480);提升 `topdown_renderer` 自然度(更真实的草皮/球员纹理);仍不行则重评方案 1(纯 tracking 世界模型)。
- ⚠️ 若 `--image_size 480` 报错或不匹配,改 512(我们渲染尺寸)或查框架期望值。

## 3. 对照源码确认动作编码(过 Go/No-Go 后,微调前)

在 cosmos-framework 仓库里确认 `cosmos_fd_exporter.py` 标的 TODO(gpu-verify):
- **6D 旋转 identity 约定**:搜 `rotation` / `rot_6d` / Zhou continuous rep,确认 identity = `[1,0,0,0,1,0]`(前两列)还是其它。
- **夹爪取值/语义**:DROID gripper 是 0/1 还是连续,是否归一化。我们当前用 0/1 possession 标志。
- **DROID 动作归一化统计量**:搜 action normalize / dataset stats。我们的米制增量**未归一化**;用预训练模型时必须套框架的统计量,否则 action token 越界。微调时可自定义统计量。
- **image_size**:确认 Nano fd 期望(cookbook 用 480)。
- **prompt**:确认 fd 是否用 prompt 条件;若不用可忽略。

确认后,回来改 `build_action_trajectory` 与 spec 字段。

## 4. VAE 往返(可选,确认 VAE 接口)

cosmos-framework 内对一张渲染起始帧做 encode→decode,重建无明显失真。若失真严重,检查归一化([-1,1])与分辨率。这步主要确认我们后续读回预测帧做感知时的 VAE decode 可用。

## 5. 微调训练闭环(过 Go/No-Go + 确认动作编码后)

cosmos-framework 训练路径(`cu130-train` 组已装)。数据 = 我们的 (起始帧 PNG, 动作轨迹 JSON [16,10], 目标 16 帧视频)。目标视频可用 `render_dataset.py` 预渲染的帧序列拼成。走框架的训练脚本(非我们的 `train_cosmos3_soccer.py`,那个基于已废弃的 diffusers adapter)。小数据子集验证 loss 下降。

## 6. 反事实冒烟

同起始帧,改动作轨迹(不同控球球员跑位 → `--action-mode holder_trajectory` 换 holder,或手改动作 JSON),跑 fd 推理,对比 `vision.mp4` 是否可区分;感知读回 possession/球位方向是否合理。
