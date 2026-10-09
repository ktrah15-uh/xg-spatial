import numpy as np
from src.data import load_shots
from src.raster import rasterize

def test_musiala_shot():
    shot, frame = load_shots(3857292)[22]
    g = rasterize(shot, frame)
    assert g.shape == (40, 32, 4)
    assert g.sum() == len(frame)
    assert g[:, :, 0].sum() == 1
    assert np.argwhere(g[:, :, 3] == 1).tolist() == [[19, 30]]

def test_clamping():
    """A shot from outside the crop should still land in a valid cell."""
    shot = {"location": [20.0, 40.0]}
    frame = []
    g = rasterize(shot, frame)
    assert g[:, :, 0].sum() == 1
    assert g[:, 0, 0].sum() == 1 