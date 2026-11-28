"""
plot_real_freeze_frame.py
-------------------------
Finds a real shot in the StatsBomb 360 data and plots its actual freeze frame.

Downloads what it needs over HTTPS and shares the ./sb_cache folder with
count_360_shots.py, so if you've run that already this is nearly instant.

Usage:
    python plot_real_freeze_frame.py                 # auto-picks a good shot
    python plot_real_freeze_frame.py --match 3795108 # a specific match

Writes real_freeze_frame.png in the current directory.
"""

import argparse
import json
import math
import os

import requests
from mplsoccer import VerticalPitch

RAW = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
CACHE = "sb_cache"

session = requests.Session()
session.headers["User-Agent"] = "ds2-project"


def blob(rel_path):
    """Download data/<rel_path>, caching it on disk. None if it doesn't exist."""
    local = os.path.join(CACHE, rel_path.replace("/", "_"))
    if os.path.exists(local):
        with open(local, encoding="utf-8") as fh:
            return json.load(fh)

    r = session.get(f"{RAW}/{rel_path}", timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()

    os.makedirs(CACHE, exist_ok=True)
    with open(local, "w", encoding="utf-8") as fh:
        fh.write(r.text)
    return r.json()


def load_shots(match_id):
    """Return (shot_event, freeze_frame) pairs for every shot in a match."""
    events = blob(f"events/{match_id}.json")
    frames = blob(f"three-sixty/{match_id}.json")
    if events is None or frames is None:
        raise SystemExit(f"No data for match {match_id}. Check the id.")

    frame_by_event = {f["event_uuid"]: f["freeze_frame"] for f in frames}
    out = []
    for e in events:
        if e["type"]["name"] == "Shot" and e["id"] in frame_by_event:
            out.append((e, frame_by_event[e["id"]]))
    return out


def score_shot(shot, frame):
    """Rough heuristic for 'makes a clear illustration'.

    We want lots of visible players, a shot from inside the box, and ideally
    a goal -- a cluttered penalty-area shot shows why spatial context matters.
    """
    x, y = shot["location"][:2]
    if x < 100:                       # outside the penalty area
        return -1
    s = len(frame)
    if shot["shot"]["outcome"]["name"] == "Goal":
        s += 5
    if shot["shot"]["type"]["name"] == "Penalty":
        s -= 50                       # penalties are boring, everyone stands still
    return s


def plot(shot, frame, out_path=None):
    # Name the file after the shot so repeat runs don't overwrite (or collide
    # with) each other, and so you can compare candidates side by side.
    if out_path is None:
        player = shot["player"]["name"].split()[-1]
        outcome = shot["shot"]["outcome"]["name"].replace(" ", "")
        out_path = f"shot_{player}_{outcome}.png"
    # StatsBomb pitch is 120 x 80. VerticalPitch(half=True) shows the attacking
    # half with the goal at the top, which is the conventional way to draw shots.
    pitch = VerticalPitch(pitch_type="statsbomb", half=True,
                          pitch_color="#f4f6f4", line_color="#2d6a4f",
                          linewidth=1.2, pad_bottom=-18)
    fig, ax = pitch.draw(figsize=(3.4, 3.2))

    # Split the freeze frame into the three groups we'll use as CNN channels.
    teammates = [p for p in frame if p["teammate"] and not p["actor"]]
    opponents = [p for p in frame if not p["teammate"] and not p["keeper"]]
    keepers = [p for p in frame if p["keeper"]]

    def xy(players):
        return ([p["location"][0] for p in players],
                [p["location"][1] for p in players])

    for players, color, label in [(teammates, "#1f6feb", "Teammates"),
                                  (opponents, "#d1495b", "Opponents"),
                                  (keepers, "#f0a202", "Goalkeeper")]:
        if players:
            x, y = xy(players)
            pitch.scatter(x, y, ax=ax, s=48, c=color, edgecolors="white",
                          linewidth=0.8, zorder=4, label=label)

    # The shooter: 'actor' flags them in the freeze frame, but the event's own
    # location is the authoritative position, so use that.
    sx, sy = shot["location"][:2]
    pitch.scatter([sx], [sy], ax=ax, s=80, c="#1f6feb", edgecolors="black",
                  linewidth=1.4, zorder=6, label="Shooter")

    # Lines from the shooter to each post show the visible angle on goal.
    for post_y in (36, 44):
        pitch.lines(sx, sy, 120, post_y, ax=ax, lw=0.9, color="black",
                    linestyle="--", alpha=0.5, zorder=3, comet=False)

    ax.legend(loc="lower left", fontsize=7, frameon=False,
              handletextpad=0.3, borderpad=0.2)

    fig.savefig("figures/freeze_frame.png", dpi=300, bbox_inches="tight",
                facecolor="white")
    print("wrote figures/freeze_frame.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", type=int, default=3857292,
                    help="StatsBomb match id that has 360 data")
    args = ap.parse_args()

    shots = load_shots(args.match)
    print(f"match {args.match}: {len(shots)} shots with freeze frames")

    for i, (shot, frame) in enumerate(shots):
        x, y = shot["location"][:2]
        print(f"{i:3d}  {shot['player']['name']:25s} "
              f"{shot['shot']['outcome']['name']:10s} "
              f"x={x:.0f} y={y:.0f}  {len(frame)} visible")

    shot, frame = shots[22] # pick a good one, or change the index to try others

    print(f"picked: {shot['player']['name']} "
          f"({shot['shot']['outcome']['name']}), {len(frame)} players visible")
    plot(shot, frame)


if __name__ == "__main__":
    main()
