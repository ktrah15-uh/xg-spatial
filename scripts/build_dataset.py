"""Build the modeling dataset: every 360 shot as a rasterized array + label."""

import numpy as np
import json

from src.data import load_shots
from src.raster import rasterize
from src.data import list_360_match_ids, competition_lookup
from pathlib import Path

def process_match(match_id, comps, raster_opts=None):
    """Return (arrays, labels, meta) for one match.

    arrays : list of (40, 32, 4) float32 grids
    labels : list of 0/1 ints -- did the shot become a goal
    meta   : list of dicts with match_id, x, y, statsbomb_xg
    """
    arrays, labels, meta = [], [], []
    n_skipped = 0
    raster_opts = raster_opts or {}

    comp, season = comps.get(match_id, ("Unknown", "Unknown"))

    for shot, frame in load_shots(match_id):
        if shot["shot"]["type"]["name"] == "Penalty" or shot["period"] == 5:
            n_skipped += 1
            continue
        arrays.append(rasterize(shot, frame, **raster_opts))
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

def build(match_ids=None, limit=None, raster_opts=None):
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
        arrays, labels, meta = process_match(mid, comps, raster_opts)
        all_arrays.extend(arrays)
        all_labels.extend(labels)
        all_meta.extend(meta)
        print(f"[{i}/{len(match_ids)}] match {mid}: {len(arrays)} shots "
              f"({len(all_arrays)} total)", flush=True)

    X = np.stack(all_arrays).astype(np.float32)
    y = np.array(all_labels, dtype=np.int8)
    return X, y, all_meta

def save(X, y, meta, out_path="data/shots.npz", raster_opts=None):
    """Write the dataset. Settings are stored alongside so a file is
    self-describing -- np.load(...)['sigma'] says how it was built."""
    out = Path(out_path)
    out.parent.mkdir(exist_ok=True)

    opts = raster_opts or {}
    np.savez_compressed(
        out, X=X, y=y,
        sigma=opts.get("sigma", 0.0),
        clip=opts.get("clip") if opts.get("clip") is not None else -1,
        x_min=opts.get("x_min", 55.0),
    )

    meta_path = out.with_name(out.stem + "_meta.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh)

    size_mb = out.stat().st_size / 1e6
    print(f"wrote {out} ({size_mb:.2f} MB) and {meta_path}")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="only process the first N matches")
    ap.add_argument("--sigma", type=float, default=0.0,
                    help="Gaussian blob width in cells; 0 = single-cell counts")
    ap.add_argument("--clip", type=float, default=None,
                    help="cap every cell at this value")
    ap.add_argument("--x-min", type=float, default=55.0,
                    help="crop the pitch to x >= this")
    ap.add_argument("--width", type=int, default=32,
                    help="grid columns; keep width/height = (120-x_min)/80 for square cells")
    ap.add_argument("--height", type=int, default=40)
    ap.add_argument("--out", default="data/shots.npz")
    args = ap.parse_args()

    raster_opts = {"sigma": args.sigma, "clip": args.clip, "x_min": args.x_min,
                   "width": args.width, "height": args.height}

    cells_x = (120 - args.x_min) / args.width
    cells_y = 80 / args.height
    print(f"cells are {cells_x:.2f} x {cells_y:.2f} units"
          + ("" if abs(cells_x - cells_y) < 0.1 else "  <-- NOT square"))

    X, y, meta = build(limit=args.limit, raster_opts=raster_opts)
    save(X, y, meta, args.out, raster_opts)
    print(f"\n{len(y)} shots, {y.sum()} goals ({100*y.mean():.1f}%)")