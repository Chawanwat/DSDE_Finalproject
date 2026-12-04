"""How much of the picture the detected vehicles cover: a congestion proxy.

The CCTV frames are ~10 min apart, so speed cannot be measured. A jam shows up
as vehicles packed bumper to bumper, i.e. a large share of the picture covered
by vehicle boxes. Overlapping boxes are counted once (union, not sum).

The union area is exact (no pixel grid): the box edges split the image into
cells, a cell is covered if any box contains it, and the covered cell areas are
summed. A fixed grid would round small, far-away vehicles up to whole cells
(about 2x the true area for a box 2 % of the image wide).
"""
import numpy as np


def box_occupancy(xyxyn: np.ndarray) -> float:
    """Share (0–1) of the image covered by the union of normalised boxes.

    xyxyn: (n, 4) array of x1, y1, x2, y2 in 0–1 (ultralytics `boxes.xyxyn`).
    """
    b = np.clip(np.asarray(xyxyn, dtype=float).reshape(-1, 4), 0, 1)
    b = b[(b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])]  # drop empty / inverted boxes
    if len(b) == 0:
        return 0.0
    xs = np.unique(b[:, [0, 2]])
    ys = np.unique(b[:, [1, 3]])
    covered = np.zeros((len(ys) - 1, len(xs) - 1), dtype=bool)
    for x1, y1, x2, y2 in b:
        i1, i2 = np.searchsorted(ys, [y1, y2])
        j1, j2 = np.searchsorted(xs, [x1, x2])
        covered[i1:i2, j1:j2] = True
    return float(np.diff(ys) @ covered @ np.diff(xs))
