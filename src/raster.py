"""Convert StatsBomb 360 freeze frames into CNN-ready arrays."""

import numpy as np

# Crop to the attacking two-thirds. Shots from behind X_MIN are rare and
# would otherwise waste most of the grid on empty pitch.
X_MIN, X_MAX = 40.0, 120.0
Y_MIN, Y_MAX = 0.0, 80.0

# Channel order -- keep this stable, the CNN depends on it.
CH_SHOOTER, CH_TEAMMATE, CH_OPPONENT, CH_KEEPER = 0, 1, 2, 3
N_CHANNELS = 4


def to_cell(x, y, width, height):
    """Map pitch coordinates to (row, col) grid indices.

    Rows run along the y axis (across the pitch), columns along x (toward
    the goal at x=120). Returns None for points outside the cropped region.
    """
    if not (X_MIN <= x <= X_MAX and Y_MIN <= y <= Y_MAX):
        return None
    col = int((x - X_MIN) / (X_MAX - X_MIN) * width)
    row = int((y - Y_MIN) / (Y_MAX - Y_MIN) * height)
    # x == X_MAX or y == Y_MAX would index one past the end
    col = min(col, width - 1)
    row = min(row, height - 1)
    return row, col


def rasterize(shot, frame, width=40, height=40):
    """Return a (height, width, 4) array of player counts per cell.

    Channels: 0 shooter, 1 teammates, 2 opponents, 3 goalkeeper.
    Players outside the cropped region are dropped.
    """
    grid = np.zeros((height, width, N_CHANNELS), dtype=np.float32)

    for p in frame:
        # The shooter is placed from the event location below.
        if p.get("actor", False):
            continue
        if p.get("keeper", False):
            channel = CH_KEEPER
        elif p.get("teammate", False):
            channel = CH_TEAMMATE
        else:
            channel = CH_OPPONENT

        x, y = p["location"][:2]
        cell = to_cell(x, y, width, height)
        if cell is None:
            continue
        row, col = cell
        grid[row, col, channel] += 1

    # The event location is authoritative for the shooter.
    x, y = shot["location"][:2]
    cell = to_cell(x, y, width, height)
    if cell is not None:
        row, col = cell
        grid[row, col, CH_SHOOTER] += 1

    return grid
