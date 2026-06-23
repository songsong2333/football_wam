"""
Cosmos3 forward-dynamics 数据导出器: MatchData -> cosmos-framework JSONL spec.

fd 真实接口 (读 cookbook 可运行 notebook 确认):
    python -m cosmos_framework.scripts.inference \
        --no-guardrails -i spec.jsonl -o out/ \
        --checkpoint-path ... --image_size 480
    spec 每行: {name, vision_path(起始图PNG), action_path(动作轨迹JSON [T,action_dim]),
                action_chunk_size, image_size, model_mode: "forward_dynamics", prompt}
    输出: out/<name>/vision.mp4 (16 帧/块, 自回归)

action embodiment 决策: 控球球员轨迹作 eef (复用 DROID 预训练)。
    每 chunk = 16 帧 @ 10Hz (1.6s, 与 Cosmos3 chunk 对齐)。
    chunk 起始控球球员 (离球最近) 作为"末端执行器", 逐帧位姿增量填 DROID [16,10]:
        [0:3]  平移增量 (Δx_m, Δy_m, 0)
        [3:9]  6D 连续旋转 = identity [1,0,0,0,1,0]
        [9]    夹爪/标志位 (该帧球员是否仍离球最近)

⚠️ TODO(gpu-verify): 以下须对照 cosmos-framework 源码确认, Go/No-Go 用预训练模型时
   必须匹配, 否则 action token 越界 / 输出垃圾:
   - 6D 旋转 identity 的精确约定 (Zhou et al. 前两列 vs 其它)
   - 夹爪取值范围与语义 (0/1? 连续? 是否归一化)
   - DROID 动作归一化统计量 (零均值单位方差, 统计量在框架内) — 我们的米制增量未归一化
   - image_size (cookbook 用 480; 我们默认 512, 需确认 Nano fd 期望值)
   - prompt 是否影响 fd 生成 (cookbook AV 用 "You are an autonomous vehicle planning system.")
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

from .schemas import GameState, MatchData, Team
from .topdown_renderer import TopDownRenderer

CHUNK_LENGTH = 16  # Cosmos3 fd chunk (DROID 16-action chunks)
# DROID 6D 连续旋转 identity (Zhou et al. 旋转矩阵前两列) — TODO(gpu-verify) 约定
ROT_6D_IDENTITY = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
DEFAULT_PROMPT = "You are a soccer match prediction system."


def _holder_at(state: GameState):
    """返回当前帧离球最近的场上球员 (控球球员)."""
    ball = np.array(state.ball.position)
    return min(state.active_players, key=lambda p: np.linalg.norm(p.position_array - ball))


def _find_player(state: GameState, player_id: str):
    for p in state.players:
        if p.player_id == player_id:
            return p
    return None


def build_action_trajectory(
    states: List[GameState],
    holder_id: str,
    action_mode: str = "holder_trajectory",
) -> np.ndarray:
    """构造 [CHUNK_LENGTH, 10] DROID 格式动作轨迹.

    Args:
        states: chunk 内 16 个 GameState。
        holder_id: chunk 起始控球球员 id (eef agent, 全 chunk 固定追踪此人)。
        action_mode: "holder_trajectory" (真实) | "zero" (Go/No-Go 占位, 测试纯视觉通路)。
    """
    traj = np.zeros((CHUNK_LENGTH, 10), dtype=np.float32)
    if action_mode == "zero":
        # 仍填 identity 旋转, 平移/夹爪为 0 — 最干净的 Go/No-Go 占位
        traj[:, 3:9] = ROT_6D_IDENTITY
        return traj

    prev_pos = None
    for f, state in enumerate(states):
        p = _find_player(state, holder_id)
        pos = np.array(p.position) if p is not None else (prev_pos if prev_pos is not None else np.zeros(2))
        if prev_pos is None:
            delta = np.zeros(2)  # chunk 首帧增量为 0
        else:
            delta = pos - prev_pos
        prev_pos = pos

        traj[f, 0] = float(delta[0])  # Δx (米)
        traj[f, 1] = float(delta[1])  # Δy (米)
        traj[f, 2] = 0.0
        traj[f, 3:9] = ROT_6D_IDENTITY
        # 夹爪/标志: 该帧 holder 是否仍离球最近 (近似 possession 持续)
        if p is not None:
            holder_now = _holder_at(state)
            traj[f, 9] = 1.0 if holder_now.player_id == holder_id else 0.0
    # TODO(gpu-verify): 归一化 — DROID 动作在框架内零均值单位方差归一化, 我们的米制
    # 增量需用对应统计量或自定义归一化, Go/No-Go 用预训练模型时尤其关键。
    return traj


def export_match(
    match: MatchData,
    out_dir: Path,
    renderer: TopDownRenderer,
    size: int = 512,
    stride: int = CHUNK_LENGTH,
    action_mode: str = "holder_trajectory",
    prompt: str = DEFAULT_PROMPT,
    max_chunks: Optional[int] = None,
) -> List[dict]:
    """把一场比赛导出为 cosmos-framework fd 的 JSONL spec + 起始帧 + 动作轨迹。

    Returns: spec 记录列表 (也已写入 out_dir/spec.jsonl)。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = match.states
    records = []
    n_chunks = (len(frames) - CHUNK_LENGTH) // stride + 1 if len(frames) >= CHUNK_LENGTH else 0
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)

    for c in range(n_chunks):
        t0 = c * stride
        chunk_states = frames[t0 : t0 + CHUNK_LENGTH]
        holder = _holder_at(chunk_states[0])

        # 起始帧 PNG (绝对路径, cosmos-framework cwd 不确定)
        png_path = (out_dir / f"{match.match_id}_chunk{c:04d}.png").resolve()
        Image.fromarray(renderer.render_uint8(chunk_states[0])).save(png_path)

        # 动作轨迹 JSON
        traj = build_action_trajectory(chunk_states, holder.player_id, action_mode)
        action_path = (out_dir / f"{match.match_id}_chunk{c:04d}_action.json").resolve()
        action_path.write_text(json.dumps(traj.tolist()))

        records.append({
            "name": f"{match.match_id}_chunk{c:04d}",
            "vision_path": str(png_path),
            "action_path": str(action_path),
            "action_chunk_size": CHUNK_LENGTH,
            "image_size": size,  # TODO(gpu-verify): 确认 Nano fd 期望 (cookbook 用 480)
            "model_mode": "forward_dynamics",
            "prompt": prompt,
        })

    spec_path = out_dir / "spec.jsonl"
    with spec_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return records


def main():
    parser = argparse.ArgumentParser(description="Export MatchData -> cosmos-framework fd JSONL spec")
    parser.add_argument("--dataset", default="synthetic", choices=["synthetic", "soccer_net", "statsbomb"])
    parser.add_argument("--num-matches", type=int, default=1)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=CHUNK_LENGTH, help="chunk 步长 (训练可减小做密集采样)")
    parser.add_argument("--action-mode", default="holder_trajectory",
                        choices=["holder_trajectory", "zero"],
                        help="zero = Go/No-Go 占位 (纯视觉通路测试)")
    parser.add_argument("--max-chunks", type=int, default=None,
                        help="每场最多导出 chunk 数 (Go/No-Go 用 1)")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/processed/cosmos_fd")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)
    if args.dataset == "synthetic":
        from .soccer_net_downloader import SoccerNetLoader
        loader = SoccerNetLoader(args.data_dir)
        matches = [loader._generate_synthetic_match(f"synthetic_{i}") for i in range(args.num_matches)]
    else:
        raise NotImplementedError(f"dataset {args.dataset} 暂未接入导出器, 先用 synthetic")

    renderer = TopDownRenderer(size=args.size)
    out_root = Path(args.output_dir)
    total = 0
    for m in matches:
        recs = export_match(m, out_root / m.match_id, renderer, args.size,
                            args.stride, args.action_mode, max_chunks=args.max_chunks)
        print(f"{m.match_id}: {len(recs)} chunks -> {out_root / m.match_id}")
        total += len(recs)
    print(f"Done. {total} chunks total. spec.jsonl per match under {out_root}")


if __name__ == "__main__":
    main()
