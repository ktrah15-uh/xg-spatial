import numpy as np
import pandas as pd

from src.features import make_preprocessor, shot_angle, shot_distance, tabular_frame


def test_distance_known_points():
    assert shot_distance(120, 40) == 0
    assert np.isclose(shot_distance(108, 40), 12)       # penalty spot
    assert np.isclose(shot_distance(117, 44), 5)        # 3-4-5 triangle


def test_angle_known_points():
    # From the penalty spot each post is atan(4/12) off the centre line.
    assert np.isclose(shot_angle(108, 40), 2 * np.arctan(4 / 12))
    # On the goal line between the posts the goal fills the whole view.
    assert np.isclose(shot_angle(120, 40), np.pi)
    # On the goal line outside the posts there is nothing to aim at.
    assert np.isclose(shot_angle(120, 20), 0)


def test_angle_close_range_beyond_90_degrees():
    # Inside the 6-yard box, straight on, the angle is over 90 degrees.
    # A plain arctan (no quadrant fix) would return a negative number here.
    a = shot_angle(118, 40)
    assert np.isclose(a, 2 * np.arctan(4 / 2))
    assert a > np.pi / 2


def test_angle_symmetric_and_shrinks_with_distance():
    assert np.isclose(shot_angle(100, 30), shot_angle(100, 50))
    xs = np.array([115, 110, 100, 90, 70])
    assert np.all(np.diff(shot_angle(xs, np.full(5, 40.0))) < 0)


def _meta(n=3):
    base = {"match_id": 1, "x": 100.0, "y": 40.0, "statsbomb_xg": 0.1,
            "play_pattern": "Regular Play", "body_part": "Right Foot",
            "technique": "Normal", "shot_type": "Open Play",
            "under_pressure": False, "one_on_one": False,
            "first_time": True, "open_goal": False}
    rows = [dict(base) for _ in range(3)]
    rows[1]["body_part"] = "Left Foot"
    rows[2]["body_part"] = "Head"
    rows[2]["x"] = 110.0
    return rows[:n]


def test_tabular_frame_keeps_order_and_folds_feet():
    df = tabular_frame(_meta())
    assert list(df["body_part"]) == ["Foot", "Foot", "Head"]
    assert df.loc[2, "distance"] < df.loc[0, "distance"]
    assert df["first_time"].tolist() == [1.0, 1.0, 1.0]


def test_preprocessor_handles_unseen_category():
    train = tabular_frame(_meta() * 10)
    prep = make_preprocessor("event+context").fit(train)
    new = _meta(1)
    new[0]["technique"] = "Scorpion Kick"
    out = prep.transform(tabular_frame(new))
    assert out.shape == (1, prep.transform(train).shape[1])
    assert np.isfinite(out).all()
