#!/usr/bin/env python3
"""
方案3 v1 成败线探针: FBref 特征 → 预测 FIFA FC24 OVR。
判据: 多特征"技能模型" vs 基线(G+A per90 单特征), 哪个预测 OVR 更准(R²/MAE)。
若多特征显著优于基线 → "技能轴捕捉到统计之外的东西", 论点成立;
若 ≈ 基线 → 止损/重设轴。

数据: FBref EPL 24-25 per-player (standard/shooting/misc/playing_time) + FIFA FC24 Overall。
身份: 球员名 join(去重音 canon + rapidfuzz 兜底)。
"""
import re
import unicodedata
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from rapidfuzz import process, fuzz
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

import soccerdata as sd

LEAGUE = "ENG-Premier League"
SEASONS = ["2023-2024", "2024-2025"]
LATEST = "2425"
FIFA_CSV = "data/raw/fifa/male_players.csv"
MIN_MINUTES = 540
TARGET = "Overall"


def canon(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", s.lower())).strip()


def load_fbref():
    fb = sd.FBref(leagues=[LEAGUE], seasons=SEASONS)
    out = {}
    for st in ["standard", "shooting", "misc", "playing_time"]:
        df = fb.read_player_season_stats(stat_type=st)
        df.columns = [f"{a}_{b}".strip("_") for a, b in df.columns]
        out[st] = df.reset_index()
    return out


def build_fbref_features(fr, season=LATEST, min_min=MIN_MINUTES):
    std = fr["standard"]
    df = std[std["season"] == season].copy()
    df = df[df["pos"].astype(str).str.contains("FW", na=False)]
    df["min"] = pd.to_numeric(df["Playing Time_Min"], errors="coerce")
    df = df[df["min"] >= min_min].copy()
    df["name_canon"] = df["player"].map(canon)
    # 聚合同名(转会)到一行: 数值列取和(计数类)或均值(per90 类)近似
    df = df.groupby("name_canon", as_index=False).first()
    base_cols = ["player", "team", "pos", "name_canon", "min"]
    feat = df[base_cols].copy().set_index("name_canon")
    # 每个 stat_type 去重后一次性 join(避免逐列 merge 相乘)
    for st in ["standard", "shooting", "misc", "playing_time"]:
        d = fr[st][fr[st]["season"] == season].copy()
        d["name_canon"] = d["player"].map(canon)
        d = d.drop_duplicates("name_canon").set_index("name_canon")
        numcols = [c for c in d.columns
                   if c not in base_cols and c not in {"league", "season", "nation", "age", "born"}
                   and c not in feat.columns
                   and pd.api.types.is_numeric_dtype(d[c])]
        feat = feat.join(d[numcols], how="left")
    return feat.reset_index()


def load_fifa():
    fifa = pd.read_csv(FIFA_CSV)
    fifa["name_canon"] = fifa["Name"].map(canon)
    fifa = fifa.drop_duplicates("name_canon").set_index("name_canon")
    return fifa


def join_fifa(feat, fifa, fuzzy_thresh=85):
    feat = feat.copy()
    feat[TARGET] = np.nan
    canon_to_idx = fifa.index.tolist()
    matched, fuzzy_used = 0, 0
    for i, row in feat.iterrows():
        nc = row["name_canon"]
        if nc in fifa.index:
            feat.at[i, TARGET] = fifa.at[nc, TARGET]
            matched += 1
        else:
            best = process.extractOne(nc, canon_to_idx, scorer=fuzz.WRatio)
            if best and best[1] >= fuzzy_thresh:
                feat.at[i, TARGET] = fifa.at[best[0], TARGET]
                fuzzy_used += 1
    print(f"join: exact={matched} fuzzy={fuzzy_used} unmatched={len(feat)-matched-fuzzy_used} / {len(feat)}")
    return feat


def main():
    print("loading FBref...")
    fr = load_fbref()
    feat = build_fbref_features(fr)
    print(f"FBref FW players (>= {MIN_MINUTES}min, {LATEST}): {len(feat)}; feature cols: {feat.shape[1]-5}")

    fifa = load_fifa()
    feat = join_fifa(feat, fifa)
    labeled = feat.dropna(subset=[TARGET]).copy()
    print(f"with FIFA OVR: {len(labeled)}; OVR range {labeled[TARGET].min()}-{labeled[TARGET].max()} std {labeled[TARGET].std():.2f}")

    # 排除泄漏/非特征列
    drop = {"player", "team", "pos", "name_canon", "min", TARGET}
    Xcols = [c for c in labeled.columns if c not in drop and pd.api.types.is_numeric_dtype(labeled[c])]
    X = labeled[Xcols].apply(pd.to_numeric, errors="coerce").fillna(0)
    y = labeled[TARGET].astype(float).values

    # 基线: G+A per90 单特征
    base_col = "Per 90 Minutes_G+A" if "Per 90 Minutes_G+A" in X.columns else None
    Xbase = X[[base_col]].values if base_col else None

    cv = KFold(n_splits=5, shuffle=True, random_state=0)

    def evaluate(model, Xmat, name):
        yp = cross_val_predict(model, Xmat, y, cv=cv)
        return name, r2_score(y, yp), mean_absolute_error(y, yp)

    print("\n=== 5-fold CV: predict FIFA Overall ===")
    results = []
    if Xbase is not None:
        results.append(evaluate(Ridge(alpha=1.0), Xbase, "baseline: G+A/90 (Ridge)"))
    results.append(evaluate(Ridge(alpha=1.0), X.values, "Ridge (all FBref feats)"))
    results.append(evaluate(GradientBoostingRegressor(random_state=0), X.values, "GBM (all FBref feats)"))
    for name, r2, mae in results:
        print(f"  {name:38s} R²={r2:+.3f}  MAE={mae:.2f}  (OVR std={y.std():.1f})")

    r2s = {name: r2 for name, r2, mae in results}
    baseline_r2 = r2s.get("baseline: G+A/90 (Ridge)")
    full_r2 = max((r2s.get("Ridge (all FBref feats)", -9), r2s.get("GBM (all FBref feats)", -9)))
    print("\n=== 判据 ===")
    print(f"  基线 R²={baseline_r2:+.3f}  vs  最佳多特征 R²={full_r2:+.3f}")
    if full_r2 <= 0:
        print("  → 所有模型 R²≤0, 连预测均值都打不过: FBref 单赛季聚合统计无法预测 FIFA OVR。")
        print("    可能原因: (1) FIFA OVR 是属性(速度/力量/技术)驱动, 与赛季统计脱钩;")
        print("              (2) n=78、p=52 严重过拟合; (3) 需情景级(per-action)而非赛季聚合数据。")
        print("    → 止损/重设轴定义(换目标/换特征/换数据粒度)。")
    elif full_r2 - (baseline_r2 or 0) > 0.05:
        print("  → 多特征显著优于基线: 技能轴携带统计之外信号, 论点成立(继续)。")
    elif full_r2 > 0.3:
        print("  → 有提升但不显著: 部分成立, 需更细建模/特征。")
    else:
        print("  → 提升微弱: 技能轴价值存疑(止损或重设)。")

    labeled.assign(pred_overall=cross_val_predict(
        GradientBoostingRegressor(random_state=0), X.values, y, cv=cv)
    ).sort_values(TARGET, ascending=False).to_csv(
        "data/raw/fbref_probe/v1_skill_ovr_predictions.csv", index=False)
    print("\nsaved -> data/raw/fbref_probe/v1_skill_ovr_predictions.csv")


if __name__ == "__main__":
    main()
