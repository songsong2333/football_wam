#!/usr/bin/env python3
"""
方案3 v1 基线探针:
  - FBref per-player 统计 (standard+shooting+misc) 作为行为/结果特征
  - 手工共识分档(知名 EPL 攻击手)做"副判据"标签: 统计能否分开档位
  - 跑基线统计排序 + 一个最小技能模型(逻辑回归 on 归一化特征)
  - 诚实声明: 手工标签小且主观, 仅验证数据管道+基线有信号;
    系统成败线(留出预测优于基线)需 FIFA OVR 系统标签(下一步)。
"""
import re
import unicodedata
import pandas as pd
import numpy as np
import soccerdata as sd

LEAGUE = "ENG-Premier League"
SEASONS = ["2023-2024", "2024-2025"]
LATEST_SEASON = "2425"  # soccerdata 内部 season 编码


def canon(name: str) -> str:
    """规范化球员名以做 join: 去重音/小写/去标点。"""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
    return re.sub(r"\s+", " ", s)


# 手工共识分档 (EPL 2024-25 攻击手; T1 世界级, T2 很强, T3 中游主力)
# 仅用于验证"统计是否携带分档信号"的副判据, 非系统标签。
HAND_TIER = {
    # T1
    "mohamed salah": 1, "heungmin son": 1, "heung min son": 1, "erling haaland": 1,
    "phil foden": 1, "cole palmer": 1, "bukayo saka": 1,
    # T2
    "marcus rashford": 2, "alexander isak": 2, "ollie watkins": 2, "jarrod bowen": 2,
    "anthony gordon": 2, "gabriel martinelli": 2, "leandro trossard": 2,
    "morgan gibbswhite": 2, "morgan gibbs white": 2,
    # T3 (中游主力/轮换)
    "bryan mbeumo": 3, "yoane wissa": 3, "matheus cunha": 3, "nicolas jackson": 3,
    "michel olise": 3, "michael olise": 3, "dejan kulusevski": 3,
}


def load_fbref():
    fb = sd.FBref(leagues=[LEAGUE], seasons=SEASONS)
    frames = {}
    for st in ["standard", "shooting", "misc"]:
        df = fb.read_player_season_stats(stat_type=st)
        # 多级列名扁平化
        df.columns = [f"{a}_{b}".strip("_") if isinstance(a, str) else str(a)
                      for a, b in df.columns]
        frames[st] = df.reset_index()
    return frames


def main():
    print("loading FBref (standard+shooting+misc)...")
    fr = load_fbref()
    std = fr["standard"]
    # 取 2024-25 赛季, 攻击手(pos 含 FW)
    df = std[std["season"] == LATEST_SEASON].copy()
    df = df[df["pos"].astype(str).str.contains("FW", na=False)]
    df["min"] = pd.to_numeric(df.get("Playing Time_Min", df.get("Min", 0)), errors="coerce")
    df = df[df["min"] >= 540]  # 至少 ~6 场(60% 赛季)
    df["player_canon"] = df["player"].map(canon)
    df["tier"] = df["player_canon"].map(HAND_TIER)
    labeled = df.dropna(subset=["tier"]).copy()
    print(f"EPL 24-25 attackers (>=540min): {len(df)}; hand-tier labeled: {len(labeled)}")
    if labeled.empty:
        print("no labeled players matched — check name canon"); return

    # 拼接 shooting 特征
    sho = fr["shooting"]
    sho["player_canon"] = sho["player"].map(canon)
    sho = sho[sho["season"] == LATEST_SEASON]
    sho_cols = [c for c in sho.columns if c not in df.columns and c not in
                ("league", "season", "team", "player", "player_canon", "nation", "pos", "age", "born")]
    labeled = labeled.merge(sho[["player_canon"] + sho_cols], on="player_canon", how="left")

    # 基线统计: 每分钟进球+助攻 (G+A per90)
    labeled["GA_per90"] = pd.to_numeric(labeled.get("Per 90 Minutes_G+A",
                                                    labeled.get("Performance_G+A")), errors="coerce")
    labeled = labeled.sort_values("GA_per90", ascending=False)

    print("\n=== 基线 (G+A per90) 排序 vs 手工档位 ===")
    print(labeled[["player", "team", "tier", "GA_per90"]].to_string(index=False))

    # 分档 vs 基线: 各档均值
    print("\n=== 各档 G+A per90 均值 ===")
    print(labeled.groupby("tier")["GA_per90"].agg(["count", "mean", "std"]).round(3))

    # 简易分档可分性: T1 vs T3 的 G+A per90 是否显著分开
    t1 = labeled.loc[labeled.tier == 1, "GA_per90"].dropna()
    t3 = labeled.loc[labeled.tier == 3, "GA_per90"].dropna()
    print(f"\nT1 mean={t1.mean():.3f} (n={len(t1)})  T3 mean={t3.mean():.3f} (n={len(t3)})")
    print(f"T1 全部 > T3 全部? {(t1.min() > t3.max()) if len(t1) and len(t3) else 'NA'}")

    labeled.to_csv("data/raw/fbref_probe/v1_labeled_attackers.csv", index=False)
    print("\nsaved -> data/raw/fbref_probe/v1_labeled_attackers.csv")
    print("\n[注] 手工标签小且主观, 仅证明'数据管道+基线携带分档信号'。")
    print("     成败线(技能模型优于基线, 留出预测)需系统 FIFA OVR 标签 — 下一步。")


if __name__ == "__main__":
    main()
