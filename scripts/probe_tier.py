#!/usr/bin/env python3
"""探针2: 找可用的档位标签源 + 拉丰富 FBref stat_type."""
import inspect, soccerdata as sd

LEAGUE = "ENG-Premier League"
SEASONS = ["2023-2024", "2024-2025"]

print("=== SoFIFA alt methods ===")
try:
    sf = sd.SoFIFA(leagues=[LEAGUE], versions="latest")
    for m in ["read_player_ratings", "read_team_ratings", "read_versions"]:
        try:
            r = getattr(sf, m)()
            print(f"  {m}: shape={getattr(r,'shape',None)} cols={list(r.columns)[:15] if hasattr(r,'columns') else r}")
        except Exception as e:
            print(f"  {m}: FAIL {e!r}")
except Exception as e:
    print("  SoFIFA init FAIL", e)

print("\n=== Sofascore (player season ratings?) ===")
try:
    print("  Sofascore __init__:", inspect.signature(sd.Sofascore.__init__))
    print("  methods:", [m for m in dir(sd.Sofascore) if not m.startswith('_') and callable(getattr(sd.Sofascore,m))])
except Exception as e:
    print("  Sofascore FAIL", e)

print("\n=== FBref richer stat_types ===")
fbref = sd.FBref(leagues=[LEAGUE], seasons=SEASONS)
for st in ["shooting", "passing", "gca", "possession", "defense", "passing_types", "misc"]:
    try:
        df = fbref.read_player_season_stats(stat_type=st)
        flat = ["_".join(c) if isinstance(c, tuple) else c for c in df.columns]
        print(f"  {st}: shape={df.shape} ncols={len(df.columns)} sample={flat[:6]}")
    except Exception as e:
        print(f"  {st}: FAIL {e!r}")
