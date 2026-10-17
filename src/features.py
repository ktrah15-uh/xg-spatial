"""Tabular features for the baseline models (logistic regression, dense net).

Everything here comes from data/meta.json, one dict per shot, in the same
row order as X and y in data/shots.npz. Nothing here reads the freeze frame:
the tabular models are the "no spatial context" side of the comparison.

StatsBomb pitch coordinates: x runs 0-120 toward the goal being attacked,
y runs 0-80 across the pitch. The goal is centred at (120, 40) and is 8
units wide, so the posts sit at y = 36 and y = 44.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

GOAL_X, GOAL_Y = 120.0, 40.0
HALF_GOAL = 4.0  # half the goal width

GEOMETRY = ["distance", "angle"]
CATEGORICAL = ["body_part", "technique", "shot_type", "play_pattern"]
EVENT_FLAGS = ["under_pressure", "first_time"]
# Flags a StatsBomb analyst sets by looking at the defenders and keeper.
# They carry some of the spatial context the CNN is meant to learn, so they
# are kept separate to make it easy to run the baseline with and without them.
CONTEXT_FLAGS = ["one_on_one", "open_goal"]

FEATURE_SETS = {
    # distance and angle only: the textbook xG model
    "geometry": GEOMETRY,
    # everything an event-data model can see, minus the analyst's context flags
    "event": GEOMETRY + CATEGORICAL + EVENT_FLAGS,
    # everything in meta.json that describes the shot
    "event+context": GEOMETRY + CATEGORICAL + EVENT_FLAGS + CONTEXT_FLAGS,
}


def shot_distance(x, y):
    """Euclidean distance from the shot location to the centre of the goal."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return np.hypot(GOAL_X - x, GOAL_Y - y)


def shot_angle(x, y):
    """Angle in radians that the goal mouth subtends at the shot location.

    pi on the goal line between the posts, 0 on the goal line outside them,
    about 0.64 rad (37 degrees) from the penalty spot.

    The angle between the vectors to the two posts has
        tan(theta) = (goal width * dx) / (dx^2 + dy^2 - half width^2)
    and arctan2 picks the right quadrant when the denominator goes negative
    (shots from very close in, where theta exceeds 90 degrees).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    dx = GOAL_X - x
    dy = y - GOAL_Y
    return np.arctan2(2 * HALF_GOAL * dx, dx**2 + dy**2 - HALF_GOAL**2)


def tabular_frame(meta):
    """One row per shot, same order as meta. Columns cover every feature set.

    body_part folds "Left Foot" and "Right Foot" into "Foot": we don't know
    which foot is the shooter's stronger one, so left vs right is noise here.
    """
    df = pd.DataFrame(meta)
    out = pd.DataFrame(index=df.index)
    out["distance"] = shot_distance(df["x"], df["y"])
    out["angle"] = shot_angle(df["x"], df["y"])
    out["body_part"] = df["body_part"].replace({"Left Foot": "Foot", "Right Foot": "Foot"})
    for col in ["technique", "shot_type", "play_pattern"]:
        out[col] = df[col].astype(str)
    for col in EVENT_FLAGS + CONTEXT_FLAGS:
        out[col] = df[col].fillna(False).astype(bool).astype(float)
    return out


def make_preprocessor(feature_set="event+context", geometry="linear"):
    """ColumnTransformer that turns tabular_frame() output into a numeric matrix.

    geometry="linear"  standardises distance and angle.
    geometry="spline"  expands each into cubic B-splines, which lets a linear
                       model bend: xG falls off much faster than linearly in
                       the logit near goal.
    Fit it on training rows only.
    """
    cols = FEATURE_SETS[feature_set]
    geo = [c for c in cols if c in GEOMETRY]
    cat = [c for c in cols if c in CATEGORICAL]
    flags = [c for c in cols if c in EVENT_FLAGS + CONTEXT_FLAGS]

    if geometry == "linear":
        geo_tf = StandardScaler()
    elif geometry == "spline":
        geo_tf = make_pipeline(SplineTransformer(n_knots=6, degree=3), StandardScaler())
    else:
        raise ValueError(f"geometry must be 'linear' or 'spline', got {geometry!r}")

    parts = [("geo", geo_tf, geo)]
    if cat:
        # Categories seen fewer than 20 times in training are pooled into one
        # "infrequent" column so a handful of overhead kicks can't get their
        # own wild coefficient. Unseen categories at test time map to all zeros.
        parts.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                           min_frequency=20, sparse_output=False), cat))
    if flags:
        parts.append(("flags", "passthrough", flags))
    return ColumnTransformer(parts)
