"""Convert StatsBomb 360 freeze frames into CNN-ready arrays."""

import numpy as np

# Crop to the attacking two-thirds. Shots from behind X_MIN are rare and
# would otherwise waste most of the grid on empty pitch.
X_MIN, X_MAX = 55.0, 120.0
Y_MIN, Y_MAX = 0.0, 80.0

# Channel order -- keep this stable, the CNN depends on it.
CH_SHOOTER, CH_TEAMMATE, CH_OPPONENT, CH_KEEPER = 0, 1, 2, 3
N_CHANNELS = 4


def to_cell_float(x, y, width, height, x_min=X_MIN):
    """Continuous (row, col) position on the grid -- not snapped to a cell.

    Keeping the fractional position matters for blobs: snapping to a cell
    centre is exactly the distance-blurring that costs the CNN accuracy.
    """
    col = (x - x_min) / (X_MAX - x_min) * width
    row = (y - Y_MIN) / (Y_MAX - Y_MIN) * height
    return row, col

def _add_blob(grid, row_f, col_f, channel, sigma):
    """Add one player as a Gaussian centred at their exact position.

    The kernel is normalised to sum to 1, so a blob contributes the same
    total mass as a single-cell placement and channel sums stay comparable.
    """
    h, w = grid.shape[:2]
    radius = max(1, int(np.ceil(3 * sigma)))

    r0, r1 = max(0, int(row_f) - radius), min(h, int(row_f) + radius + 1)
    c0, c1 = max(0, int(col_f) - radius), min(w, int(col_f) + radius + 1)
    if r0 >= r1 or c0 >= c1:
        return

    rows = np.arange(r0, r1)[:, None] + 0.5
    cols = np.arange(c0, c1)[None, :] + 0.5
    d2 = (rows - row_f) ** 2 + (cols - col_f) ** 2
    kernel = np.exp(-d2 / (2 * sigma ** 2))

    total = kernel.sum()
    if total > 0:
        grid[r0:r1, c0:c1, channel] += kernel / total


def rasterize(shot, frame, width=32, height=40, x_min=X_MIN,
              sigma=0.0, clip=None):
    """Return a (height, width, 4) array.

    Channels: 0 shooter, 1 teammates, 2 opponents, 3 goalkeeper.

    sigma : 0 places each player in one cell (counts). Above 0 spreads them
            as a Gaussian of that many cells' standard deviation, centred on
            their exact sub-cell position.
    clip  : cap every cell at this value. Applied last, so it bounds the
            input range whichever placement mode is used.
    """
    grid = np.zeros((height, width, N_CHANNELS), dtype=np.float32)

    def place(x, y, channel):
        row_f, col_f = to_cell_float(x, y, width, height, x_min)
        # Clamp into the grid so a player outside the crop lands on the edge
        # rather than vanishing. The count path clamped already; a blob whose
        # window falls entirely off the grid would otherwise add nothing.
        row_f = min(max(row_f, 0.0), height - 1e-6)
        col_f = min(max(col_f, 0.0), width - 1e-6)

        if sigma > 0:
            _add_blob(grid, row_f, col_f, channel, sigma)
        else:
            grid[int(row_f), int(col_f), channel] += 1

    for p in frame:
        if p.get("actor", False):
            continue
        if p.get("keeper", False):
            channel = CH_KEEPER
        elif p.get("teammate", False):
            channel = CH_TEAMMATE
        else:
            channel = CH_OPPONENT
        place(*p["location"][:2], channel)

    place(*shot["location"][:2], CH_SHOOTER)

    if clip is not None:
        np.clip(grid, 0, clip, out=grid)

    return grid
