#!/usr/bin/env python3
"""
方案3 v1 数据探针: 拉 FBref per-player 统计 + SoFIFA (FIFA OVR) 档位标签,
检查 schema 与 FBref↔SoFIFA 球员名字 join 可行性。

soccerdata 模块: FBref(统计), SoFIFA(FIFA OVR+位置), WhoScored/Sofascore(评分).
v1 不需要视频。
"""
import os
import pandas as pd
import soccerdata as sd

OUT = "data/raw/fbref_probe"
os.makedirs(OUT, exist_ok=True)

LEAGUE = "ENG-Premier League"
SEASONS = ["2023-2024", "2024-2025"]

print("=" * 60)
print("1) FBref per-player standard stats")
print("=" * 60)
fbref = sd.FBref(leagues=[LEAGUE], seasons=SEASONS)
try:
    std = fbref.read_player_season_stats(stat_type="standard")
    print(f"shape={std.shape}")
    print(f"index names={std.index.names}")
    print(f"columns ({len(std.columns)}):")
    print(list(std.columns))
    std.to_csv(f"{OUT}/fbref_epl_standard.csv")
    print(f"saved -> {OUT}/fbref_epl_standard.csv")
    print("\nsample (first 3 rows, key cols):")
    key = [c for c in ["player", "team", "pos", "position", "age", "minutes_90s", "games"] if c in std.columns or c in (std.index.names or [])]
    print(std.reset_index().head(3)[[c for c in key if c in std.reset_index().columns]])
except Exception as e:
    print(f"FBref standard FAILED: {e!r}")

print()
print("=" * 60)
print("2) SoFIFA (FIFA OVR + position)")
print("=" * 60)
try:
    sofifa = sd.SoFIFA(leagues=[LEAGUE], versions="latest")
    sf = sofifa.read_players()
    print(f"shape={sf.shape}; index={sf.index.names}; cols={list(sf.columns)}")
    sf.to_csv(f"{OUT}/sofifa_epl.csv")
    print(f"saved -> {OUT}/sofifa_epl.csv")
except Exception as e:
    print(f"SoFIFA FAILED: {e!r}")

print()
print("done")
