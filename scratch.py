from src.data import list_360_match_ids, load_shots
import numpy as np, random
import json
from src.data import load_shots

random.seed(1)
ids = random.sample(list_360_match_ids(), 25)

shot_x, player_x = [], []
for mid in ids:
    for shot, frame in load_shots(mid):
        shot_x.append(shot["location"][0])
        player_x += [p["location"][0] for p in frame]

print("shots:", len(shot_x))
print("shot x  1st pct:", np.percentile(shot_x, 1), " min:", min(shot_x))
print("player x 1st pct:", np.percentile(player_x, 1), " min:", min(player_x))

shot, frame = load_shots(3857292)[22]

print("TOP-LEVEL KEYS:")
print(sorted(shot.keys()))
print()
print("INSIDE shot['shot']:")
print(sorted(shot["shot"].keys()))