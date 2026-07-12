#!/usr/bin/env python3
"""
RQ1 廉价 proxy(无需视频): C罗巅峰 vs 暮年"处理球 profile"在事件层是否可分。
pose 级 RQ1 的前置。Understat 抽 CR7 跨年代射门(位置/部位/情境/xG/结果)。
判据: 用射门特征做年代二分类, AUC 显著 > 0.5 → 决策层可分(给 pose 级信号)。
注意: 这是决策/结果层 proxy, 不含 biomechanical 动作技术(那要 pose)。
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import soccerdata as sd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score

# C罗: 皇马巅峰(西甲17-18, 已缓存) vs 暮年(英超21-22)。最小集, 避免多赛季全量抓取超时。
PRIME = [("ESP-La Liga", "2017-2018")]
LATE = [("ENG-Premier League", "2021-2022")]
NAME_KEYS = ["ronaldo"]


def pull(pairs):
    """逐 (联赛,赛季) 拉取并 try/except, 单个失败不拖垮全局; 成功的累加。"""
    by_league_season = {}
    for lg in sorted({p[0] for p in pairs}):
        for seas in sorted({p[1] for p in pairs if p[0] == lg}):
            try:
                u = sd.Understat(leagues=[lg], seasons=[seas])
                by_league_season[(lg, seas)] = u.read_shot_events()
                print(f"  OK  {lg} {seas}: {len(by_league_season[(lg,seas)])} shots")
            except Exception as e:
                print(f"  FAIL {lg} {seas}: {repr(e)[:80]}")
    frames = list(by_league_season.values())
    return pd.concat(frames) if frames else pd.DataFrame()


def filter_cr7(df):
    idx_player = df.index.get_level_values("player")
    m = idx_player.str.lower().str.contains("ronaldo", na=False)
    # 排除巴西 Ronaldo (已退役, 不会出现在 14-22), 保留 Cristiano
    m = m & ~idx_player.str.lower().str.contains("brazilian", na=False)
    return df[m]


def main():
    print("pulling Understat...")
    prime = filter_cr7(pull(PRIME))
    late = filter_cr7(pull(LATE))
    print(f"CR7 shots — prime(14-18): {len(prime)}  late(20-22): {len(late)}")
    if not len(prime) or not len(late):
        print("no data"); return

    FEATS = ["xg", "location_x", "location_y", "minute"]
    def mat(df):
        d = df.copy()
        # one-hot body_part / situation
        for c in ["body_part", "situation", "result"]:
            d = pd.concat([d, pd.get_dummies(d[c], prefix=c)], axis=1)
        cols = FEATS + [c for c in d.columns if c.startswith(("body_part_", "situation_"))]
        X = d[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        return X, cols

    Xp, cols = mat(prime); Xl, _ = mat(late)
    X = pd.concat([Xp, Xl]).reindex(columns=cols).fillna(0)
    y = np.array([0]*len(Xp) + [1]*len(Xl))  # 0=prime, 1=late

    print("\n=== profile 均值对比 (prime vs late) ===")
    cmp = pd.DataFrame({"prime": Xp[FEATS].mean(), "late": Xl[FEATS].mean()})
    cmp["delta"] = cmp["late"] - cmp["prime"]
    print(cmp.round(3))
    print("\n部位分布 (prime % vs late %):")
    bp = [c for c in cols if c.startswith("body_part_")]
    print(pd.DataFrame({"prime%": Xp[bp].mean()*100, "late%": Xl[bp].mean()*100}).round(1))
    print("\n情境分布:")
    sit = [c for c in cols if c.startswith("situation_")]
    print(pd.DataFrame({"prime%": Xp[sit].mean()*100, "late%": Xl[sit].mean()*100}).round(1))

    print("\n=== RQ1 proxy: 年代二分类 AUC ===")
    if len(np.unique(y)) < 2 or min(np.bincount(y)) < 5:
        print("样本太少"); return
    cv = min(5, min(np.bincount(y)))
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    aucs = cross_val_score(clf, X.values, y, cv=StratifiedKFold(cv, shuffle=True, random_state=0),
                           scoring="roc_auc")
    print(f"  AUC = {aucs.mean():.3f} ± {aucs.std():.3f}  (0.5=随机, 1.0=完美可分)")
    if aucs.mean() > 0.65:
        print("  → 决策层年代可分: 处理球 profile 随年代变化, 给 pose 级 RQ1 正信号。")
    elif aucs.mean() > 0.55:
        print("  → 弱可分: 有趋势但不强, pose 级未必可分。")
    else:
        print("  → 基本不可分: 事件层两代 profile 相近, pose 级风格可分性存疑。")

    # 看哪些特征最 discriminative
    clf.fit(X.values, y)
    imp = pd.Series(clf.coef_[0], index=cols).sort_values(key=abs, ascending=False)
    print("\n  最具区分力的特征(|coef| top):")
    print(imp.head(10).round(3).to_string())


if __name__ == "__main__":
    main()
