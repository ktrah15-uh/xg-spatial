"""
Create the train/test/holdout split.

Splitting happens by MATCH, not by shot: two shots from the same passage of play
could otherwise land on opposite sides of the split, which would cause a data leakage.

Three groups:
   laliga -- every La Liga match is excluded from training, and used as a holdout set 
   so that we can test the model on a league that it hasn't seen.
   test -- 20% of the remaining matches are randomly selected for testing.
   train -- the remaining matches are used for training.

Writes results/split.json, which is committed -- all three of us have to use the indentical
split to ensure our numbers are comparable.

Run: python -m scripts.make_split
"""

import json, random
from pathlib import Path

HOLDOUT_COMPETITION = "La Liga"
TEST_FRACTION = 0.20
SEED = 4337

def main():
    meta = json.load(open("data/meta.json", encoding="utf-8"))

    comp_by_match = {m["match_id"]: m["competition"] for m in meta}

    laliga = sorted(mid for mid, c in comp_by_match.items()
                  if c == HOLDOUT_COMPETITION)
    rest = sorted(mid for mid, c in comp_by_match.items()
                  if c != HOLDOUT_COMPETITION)

    rng = random.Random(SEED)
    rng.shuffle(rest)

    n_test = round(len(rest) * TEST_FRACTION)
    test, train = rest[:n_test], rest[n_test:]

    split = {}
    for mid in train:
        split[str(mid)] = "train"
    for mid in test:
        split[str(mid)] = "test"
    for mid in laliga:
        split[str(mid)] = "laliga"

    out = Path("results")
    out.mkdir(exist_ok=True)
    with open(out / "split.json", "w", encoding="utf-8") as fh:
        json.dump(split, fh, indent=1, sort_keys=True)

    counts = {"train": 0, "test": 0, "laliga": 0}
    goals = {"train": 0, "test": 0, "laliga": 0}
    for m in meta:
        g = split[str(m["match_id"])]
        counts[g] += 1

    print(f"matches: {len(train)} train, {len(test)} test, {len(laliga)} laliga")
    for g in ("train", "test", "laliga"):
        print(f"{g:7s}: {counts[g]:6d} shots")
    print(f"\nwrote {out/'split.json'}")

if __name__ == "__main__":
    main()