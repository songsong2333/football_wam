#!/usr/bin/env python3
"""
预渲染比赛帧为 top-down RGB, 供方案 2 视频世界模型 (Cosmos3 fd) 使用.

把 GameState 序列渲染成 uint8 图像序列存盘, 把渲染 (CPU) 与 VAE encode +
fd 训练 (GPU) 解耦。VAE latent 缓存在 GPU 侧另行预计算 (见 video_world_model).

输出布局:
    {output_dir}/topdown/
        {match_id}.npy          # (T, 3, H, W) uint8, CHW
        index.json              # [{match_id, num_frames, file, fps}, ...]

用法:
    PYTHONPATH=. python scripts/render_dataset.py \
        --dataset synthetic --num-matches 2 --max-frames-per-match 500 --size 512
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from src.data.topdown_renderer import TopDownRenderer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_matches(dataset: str, num_matches: int, data_dir: str):
    """复用 download_data.py 的数据加载逻辑, 返回 MatchData 列表."""
    if dataset == "synthetic":
        from src.data.soccer_net_downloader import SoccerNetLoader
        loader = SoccerNetLoader(data_dir)
        return [loader._generate_synthetic_match(f"synthetic_{i}") for i in range(num_matches)]
    elif dataset == "soccer_net":
        from src.data import SoccerNetDownloader
        downloader = SoccerNetDownloader(data_dir)
        return downloader.download_all("train", num_matches)
    elif dataset == "statsbomb":
        from src.data import StatsBombLoader
        loader = StatsBombLoader(data_dir)
        out = []
        for i in range(num_matches):
            m = loader.load_match(f"match_{i}")
            if m is not None:
                out.append(m)
        return out
    else:
        raise ValueError(f"unknown dataset: {dataset}")


def main():
    parser = argparse.ArgumentParser(description="Pre-render top-down frames")
    parser.add_argument("--dataset", type=str, default="synthetic",
                        choices=["synthetic", "soccer_net", "statsbomb"])
    parser.add_argument("--num-matches", type=int, default=2)
    parser.add_argument("--max-frames-per-match", type=int, default=500,
                        help="每场最多渲染帧数 (milestone1 小数据; 0 = 全部)")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--data-dir", type=str, default="data/raw")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)

    matches = load_matches(args.dataset, args.num_matches, args.data_dir)
    logger.info(f"loaded {len(matches)} matches")

    renderer = TopDownRenderer(size=args.size)
    out_root = Path(args.output_dir) / "topdown"
    out_root.mkdir(parents=True, exist_ok=True)

    index = []
    for m, match in enumerate(matches):
        states = match.states
        if args.max_frames_per_match and args.max_frames_per_match > 0:
            states = states[: args.max_frames_per_match]
        T = len(states)
        if T == 0:
            logger.warning(f"match {match.match_id} has no frames, skip")
            continue

        # 逐帧渲染到 memmap (uint8 CHW)
        file = out_root / f"{match.match_id}.npy"
        arr = np.lib.format.open_memmap(
            file, mode="w+", dtype=np.uint8, shape=(T, 3, args.size, args.size),
        )
        for t, state in enumerate(states):
            arr[t] = (renderer.render(state) * 255.0).round().astype(np.uint8)
        arr.flush()
        del arr

        index.append({
            "match_id": match.match_id,
            "num_frames": T,
            "file": str(file.relative_to(Path(args.output_dir))),
            "fps": 10,
            "size": args.size,
        })
        logger.info(f"[{m + 1}/{len(matches)}] {match.match_id}: {T} frames -> {file.name}")

    index_path = out_root / "index.json"
    index_path.write_text(json.dumps(index, indent=2))
    logger.info(f"index -> {index_path} ({len(index)} matches)")
    logger.info("Done.")


if __name__ == "__main__":
    main()
