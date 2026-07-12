#!/usr/bin/env python3
"""
方案3 v1.5 — 球员 FIFA 能力卡(查表, 易):
  给定球员名(模糊匹配), 显示 FC24 的 FIFA 能力卡(OVR + 位置 + 6 主属性 + 关键子属性)。
"选偶像 → 看他这个赛季 FIFA 值" 的核心。后续接多年版(2015–2024)+ 行为生成。
"""
import sys
import argparse
import pandas as pd
from rapidfuzz import process, fuzz

FIFA_CSV = "data/raw/fifa/male_players.csv"

# 6 主属性 + 一组关键子属性(展示用)
MAIN = ["Pace", "Shooting", "Passing", "Dribbling", "Defending", "Physicality"]
SUB = ["Acceleration", "Sprint", "Finishing", "Shot", "Positioning", "Vision",
       "Crossing", "Ball", "Agility", "Balance", "Stamina", "Strength",
       "Interceptions", "Standing", "Heading"]


def load():
    df = pd.read_csv(FIFA_CSV)
    df["Name_low"] = df["Name"].str.lower()
    return df


def find(df, query, n=5):
    """模糊匹配球员名, 返回前 n 候选。"""
    matches = process.extract(query.lower(), df["Name_low"].tolist(),
                              scorer=fuzz.WRatio, limit=n)
    out = []
    for mstr, score, idx in matches:
        r = df.iloc[idx]
        out.append((score, r["Name"], r["Club"], r["Position"], r["Nation"],
                    int(r["Overall"]), int(r["Age"])))
    return out


def card(df, name):
    cand = find(df, name, n=1)
    if not cand:
        return None
    score, fname, *_ = cand[0]
    r = df[df["Name"] == fname].iloc[0]
    main = {k: int(r[k]) for k in MAIN if k in r}
    sub = {k: int(r[k]) for k in SUB if k in r}
    meta = {
        "Name": r["Name"], "Club": r["Club"], "Position": r["Position"],
        "Nation": r["Nation"], "Age": int(r["Age"]), "Overall": int(r["Overall"]),
        "Preferred foot": r.get("Preferred foot"), "Weak foot": r.get("Weak foot"),
        "Skill moves": r.get("Skill moves"),
        "Att work rate": r.get("Att work rate"), "Def work rate": r.get("Def work rate"),
        "match_score": round(score, 1),
    }
    return meta, main, sub


def bar(v, maxv=99, width=20):
    n = int(round(v / maxv * width))
    return "█" * n + "░" * (width - n)


def render(meta, main, sub):
    print(f"\n┌─ {meta['Name']}  ({meta['Nation']}, {meta['Age']}岁)")
    print(f"│  {meta['Club']} · 位置 {meta['Position']} · 惯用脚 {meta['Preferred foot']}"
          f" · 弱足 {meta['Weak foot']}★ · 技巧 {meta['Skill moves']}★")
    print(f"│  工作率 {meta['Att work rate']}/{meta['Def work rate']}")
    print(f"│")
    print(f"│   ★ OVR {meta['Overall']}")
    print(f"│")
    print("│  6 主属性")
    for k, v in main.items():
        print(f"│    {k:12s} {bar(v)} {v}")
    print("│  关键子属性")
    line = []
    for k, v in sub.items():
        line.append(f"{k} {v}")
        if len(line) == 4:
            print("│    " + "  ".join(f"{x:<18s}" for x in line)); line = []
    if line:
        print("│    " + "  ".join(f"{x:<18s}" for x in line))
    print(f"└─ (匹配度 {meta['match_score']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="球员名(可多个)")
    ap.add_argument("--search", help="只搜索候选, 不出卡")
    args = ap.parse_args()
    df = load()

    targets = args.names or ["Cristiano Ronaldo", "Marcus Rashford", "Leroy Sané"]
    for q in (args.search and [args.search] or targets):
        if args.search:
            print(f"\n搜索 '{q}' 候选:")
            for s, n, c, p, nat, ovr, age in find(df, q):
                print(f"  {ovr:>2} {n} ({c}, {p}, {nat}, {age}岁)  match={s:.0f}")
            continue
        res = card(df, q)
        if res is None:
            print(f"no match for {q}"); continue
        render(*res)


if __name__ == "__main__":
    main()
