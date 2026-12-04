"""How much of the picture the detected vehicles cover: a congestion proxy.

The CCTV frames are ~10 min apart, so speed cannot be measured. A jam shows up
as vehicles packed bumper to bumper, i.e. a large share of the picture covered
by vehicle boxes. Overlapping boxes are counted once (union, not sum).
"""
import numpy as np

GRID = (96, 128)  # rows, cols of the coverage mask (enough for a 4:3 CCTV frame)


def box_occupancy(xyxyn: np.ndarray, grid: tuple[int, int] = GRID) -> float:
    """Share (0–1) of the image covered by the union of normalised boxes.

    xyxyn: (n, 4) array of x1, y1, x2, y2 in 0–1 (ultralytics `boxes.xyxyn`).
    """
    xyxyn = np.asarray(xyxyn, dtype=float).reshape(-1, 4)
    if len(xyxyn) == 0:
        return 0.0
    rows, cols = grid
    mask = np.zeros(grid, dtype=bool)
    b = np.clip(xyxyn, 0, 1)
    x1 = np.floor(b[:, 0] * cols).astype(int)
    x2 = np.ceil(b[:, 2] * cols).astype(int)
    y1 = np.floor(b[:, 1] * rows).astype(int)
    y2 = np.ceil(b[:, 3] * rows).astype(int)
    for a, c, d, e in zip(y1, y2, x1, x2, strict=True):
        mask[a:c, d:e] = True
    return float(mask.mean())
