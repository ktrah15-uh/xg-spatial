"""Build the modeling dataset: every 360 shot as a rasterized array + label."""

import numpy as np
import json

from src.data import load_shots
from src.raster import rasterize
from src.data import list_360_match_ids, competition_lookup
from pathlib import Path

def process_match(match_id, comps):
    """Return (arrays, labels, meta) for one match.

    arrays : list of (40, 32, 4) float32 grids
    labels : list of 0/1 ints -- did the shot become a goal
    meta   : list of dicts with match_id, x, y, statsbomb_xg
    """
    arrays, labels, meta = [], [], []
    n_skipped = 0

    comp, season = comps.get(match_id, ("Unknown", "Unknown"))

    for shot, frame in load_shots(match_id):
        if shot["shot"]["type"]["name"] == "Penalty" or shot["period"] == 5:
            n_skipped += 1
            continue
        arrays.append(rasterize(shot, frame))
        labels.append(int(shot["shot"]["outcome"]["name"] == "Goal"))
        meta.append(
            {
                "match_id": match_id,
                "x": shot["location"][0],
                "y": shot["location"][1],
                "statsbomb_xg": shot["shot"].get("statsbomb_xg"),
                "play_pattern": shot["play_pattern"]["name"],
                "body_part": shot["shot"]["body_part"]["name"],
                "technique": shot["shot"]["technique"]["name"],
                "shot_type": shot["shot"]["type"]["name"],
                "under_pressure": shot.get("under_pressure", False),
                "one_on_one": shot["shot"].get("one_on_one", False),
                "first_time": shot["shot"].get("first_time", False),
                "open_goal": shot["shot"].get("open_goal", False),
                "period": shot["period"],
                "minute": shot["minute"],
                "competition": comp,
                "season": season,
            }
        )
    return arrays, labels, meta

def build(match_ids=None, limit=None):
    """Process every 360 match. Returns (X, y, meta).
    
    X : (n_shots, 40, 32, 4) float32
    y : (n_shots) int8
    meta : list of dicts, one per shot
    """
    if match_ids is None:
        match_ids = list_360_match_ids()
    if limit:
        match_ids = match_ids[:limit]

    all_arrays, all_labels, all_meta = [], [], []

    comps = competition_lookup()

    for i, mid in enumerate(match_ids, 1):
        arrays, labels, meta = process_match(mid, comps)
        all_arrays.extend(arrays)
        all_labels.extend(labels)
        all_meta.extend(meta)
        print(f"[{i}/{len(match_ids)}] match {mid}: {len(arrays)} shots "
              f"({len(all_arrays)} total)", flush=True)

    X = np.stack(all_arrays).astype(np.float32)
    y = np.array(all_labels, dtype=np.int8)
    return X, y, all_meta

def save(X, y, meta, out_dir="data"):
    """Write the dataset to disk as shot.npz plus meta.json."""
    out = Path(out_dir)
    out.mkdir(exist_ok=True)

    np.savez_compressed(out / "shots.npz", X=X, y=y)
    with open(out / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh)

    size_mb = (out / "shots.npz").stat().st_size / 1e6
    print(f"wrote {out/'shots.npz'} ({size_mb:.1f} MB) and {out/'meta.json'}")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="only process the first N matches")
    args = ap.parse_args()

    X, y, meta = build(limit=args.limit)
    save(X, y, meta)
    print(f"\n{len(y)} shots, {y.sum()} goals ({100*y.mean():.1f}%)")