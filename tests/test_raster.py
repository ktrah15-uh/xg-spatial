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

def test_blob_conserves_mass():
    """A blob contributes the same total as a single-cell placement."""
    shot, frame = load_shots(3857292)[22]
    counts = rasterize(shot, frame, sigma=0.0)
    blobs = rasterize(shot, frame, sigma=0.8)
    assert abs(counts.sum() - blobs.sum()) < 0.01

def test_blob_clamps_out_of_crop():
    """A shot behind the crop should still place its shooter."""
    shot = {"location": [20.0, 40.0]}
    g = rasterize(shot, [], sigma=0.8)
    assert abs(g[:, :, 0].sum() - 1.0) < 1e-4
    assert g[:, 0, 0].sum() > 0      # landed in the first column