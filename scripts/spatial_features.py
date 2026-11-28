"""Hand-crafted spatial features, to answer 'what does StatsBomb do that we don't?'

The CNN has to learn relational geometry (defender position relative to the
shooter and the goal) from absolute pitch coordinates. Published models like
Anzer & Bauer (2021) compute those relations directly. This script computes
three of them so we can test whether a tabular model with explicit relational
features closes the gap to StatsBomb -- which would mean the advantage is
feature engineering, not data volume.

Writes results/spatial_features.csv, one row per shot, aligned with meta.json.
Run: python -m scripts.spatial_features
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import list_360_match_ids, load_shots

GOAL_X, POST_L, POST_R, GOAL_Y = 120.0, 36.0, 44.0, 40.0


def _side(ax, ay, bx, by, px, py):
    """Which side of line AB the point P falls on."""
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def in_cone(sx, sy, px, py):
    """Is (px, py) inside the triangle shooter -> both posts?"""
    d1 = _side(sx, sy, GOAL_X, POST_L, px, py)
    d2 = _side(GOAL_X, POST_L, GOAL_X, POST_R, px, py)
    d3 = _side(GOAL_X, POST_R, sx, sy, px, py)
    neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (neg and pos)


def features_for(shot, frame):
    sx, sy = shot["location"][:2]

    opponents = [p["location"][:2] for p in frame
                 if not p.get("teammate", False) and not p.get("keeper", False)]
    keepers = [p["location"][:2] for p in frame
               if p.get("keeper", False) and not p.get("teammate", False)]

    n_cone = sum(1 for (px, py) in opponents if in_cone(sx, sy, px, py))
    d_near = min((math.hypot(px - sx, py - sy) for px, py in opponents),
                 default=np.nan)

    if keepers:
        kx, ky = keepers[0]
        k_off_line = GOAL_X - kx          # how far off his line
        k_lateral = abs(ky - GOAL_Y)      # how far from centre
        k_seen = 1.0
    else:
        k_off_line = k_lateral = np.nan   # missing in ~5% of shots
        k_seen = 0.0

    return {"n_in_cone": n_cone,
            "d_nearest_def": d_near,
            "keeper_off_line": k_off_line,
            "keeper_lateral": k_lateral,
            "keeper_seen": k_seen,
            "n_visible": len(frame)}


def main():
    meta = json.loads(Path("data/meta.json").read_text(encoding="utf-8"))
    # rebuild in the same order build_dataset used: match by match, penalties skipped
    rows, i = [], 0
    for mid in list_360_match_ids():
        for shot, frame in load_shots(mid):
            if shot["shot"]["type"]["name"] == "Penalty" or shot["period"] == 5:
                continue
            assert meta[i]["match_id"] == mid, f"row {i} out of sync"
            rows.append({"row": i, **features_for(shot, frame)})
            i += 1
        print(f"{mid}: {i} shots so far", end="\r", flush=True)

    assert i == len(meta), f"built {i} rows, meta has {len(meta)}"
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/spatial_features.csv", index=False)

    print(f"\nwrote results/spatial_features.csv  ({len(df)} rows)")
    print(df.describe().round(2).to_string())


if __name__ == "__main__":
    main()