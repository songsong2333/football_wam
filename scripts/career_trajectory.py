#!/usr/bin/env python3
"""
方案3 场景2 支撑 — 球员跨年代 FIFA 能力轨迹(查表, 易)。
直接支撑"巅峰 vs 现在"叙事: 显示 OVR + 6 属性随 FIFA 版本的衰减/峰值。
数据: FIFA18 (2017) / FIFA22 (2021) / FC24 (2023)。
"""
import argparse
import pandas as pd

FILES = [
    ("FIFA18 · 2017", "data/raw/fifa/players_18.csv"),
    ("FIFA22 · 2021", "data/raw/fifa/players_22.csv"),
    ("FC24  · 2023", "data/raw/fifa/male_players.csv"),
]
# 统一到小写属性名 (FC24 是 TitleCase, FC18/22 是 lowercase)
ATTRS = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]


def load_one(path):
    df = pd.read_csv(path, low_memory=False)
    # 统一列名到小写
    df.columns = [c.lower() for c in df.columns]
    # FC24 的 compact 列名补齐 (overall/pace 等已小写)
    rename = {"physicality": "physic", "overall": "overall"}
    df = df.rename(columns=rename)
    return df


def find_player(df, name):
    m = df["long_name"].str.contains(name, case=False, na=False) if "long_name" in df else \
        df["name"].str.contains(name, case=False, na=False)
    if m.sum() == 0 and "short_name" in df:
        m = df["short_name"].str.contains(name, case=False, na=False)
    return df[m].head(1)


def trajectory(name):
    rows = []
    for label, path in FILES:
        df = load_one(path)
        r = find_player(df, name)
        if r.empty:
            rows.append((label, None)); continue
        r = r.iloc[0]
        club = r.get("club_name") or r.get("club") or "?"
        pos = r.get("player_positions") or r.get("position") or "?"
        rows.append((label, {
            "age": int(r["age"]) if "age" in r and pd.notna(r["age"]) else None,
            "club": club, "pos": pos, "overall": int(r["overall"]),
            **{a: (int(r[a]) if a in r and pd.notna(r[a]) else None) for a in ATTRS},
        }))
    return rows


def bar(v, w=20, mx=99):
    if v is None: return "░"*w + " ?"
    n = int(round(v/mx*w)); return "█"*n + "░"*(w-n) + f" {v}"


def render(name, rows):
    print(f"\n══ {name} · 跨年代 FIFA 能力轨迹 ══")
    # OVR 轨迹
    ovrs = [(lbl, d["overall"]) for lbl, d in rows if d]
    if len(ovrs) >= 2:
        print("OVR:  " + "  →  ".join(f"{lbl.split(' · ')[0]} {o}" for lbl, o in ovrs))
        delta = ovrs[-1][1] - ovrs[0][1]
        print(f"      ({'+' if delta>0 else ''}{delta} 跨 {ovrs[0][0].split(' · ')[1]}→{ovrs[-1][0].split(' · ')[1]})")
    # 属性对比表
    print("\n        " + "".join(f"{lbl.split(' · ')[0]:>9s}" for lbl, _ in rows))
    for a in ["overall"] + ATTRS:
        vals = []
        for lbl, d in rows:
            vals.append(d.get(a) if d else None)
        print(f"{a:8s} " + "".join(f"{(str(v) if v is not None else '-'):>9s}" for v in vals))
    print("\n细节条 (OVR + 速度/射门, 看衰减):")
    for a in ["overall", "pace", "shooting"]:
        print(f"  {a:9s}")
        for lbl, d in rows:
            v = d.get(a) if d else None
            print(f"    {lbl:16s} {bar(v)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="Cristiano Ronaldo")
    args = ap.parse_args()
    rows = trajectory(args.name)
    if not any(d for _, d in rows):
        print(f"未找到 {args.name}"); return
    render(args.name, rows)


if __name__ == "__main__":
    main()
