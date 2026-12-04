import numpy as np
import pandas as pd
import pytest

from bkk_cctv.analysis.congestion import add_congestion
from bkk_cctv.detect.occupancy import box_occupancy


def test_occupancy_empty_and_full():
    assert box_occupancy(np.empty((0, 4))) == 0.0
    assert box_occupancy([[0, 0, 1, 1]]) == pytest.approx(1.0)


def test_occupancy_counts_overlap_once():
    one = box_occupancy([[0, 0, 0.5, 0.5]])
    assert one == pytest.approx(0.25)
    assert box_occupancy([[0, 0, 0.5, 0.5], [0, 0, 0.5, 0.5]]) == pytest.approx(one)
    # partial overlap: 0.25 + 0.25 - 0.0625
    assert box_occupancy([[0, 0, 0.5, 0.5], [0.25, 0.25, 0.75, 0.75]]) == pytest.approx(0.4375)


@pytest.mark.parametrize("size", [0.02, 0.03, 0.04])
def test_occupancy_small_off_grid_boxes_are_exact(size):
    # far-away vehicles: small boxes whose edges do not sit on any grid line
    rng = np.random.default_rng(0)
    for x, y in rng.uniform(0, 1 - size, (50, 2)):
        assert box_occupancy([[x, y, x + size, y + size]]) / size**2 == pytest.approx(1.0)
    assert box_occupancy([[0.101, 0.101, 0.121, 0.121]]) == pytest.approx(0.0004)


def test_occupancy_ignores_empty_boxes_and_clips():
    assert box_occupancy([[0.3, 0.3, 0.3, 0.6]]) == 0.0
    assert box_occupancy([[-0.5, -0.5, 0.5, 0.5]]) == pytest.approx(0.25)


def test_congestion_relative_to_own_camera():
    df = pd.DataFrame({"camera_id": ["a"] * 20 + ["b"] * 20,
                       "occupancy": list(np.linspace(0, 0.1, 20)) + list(np.linspace(0, 0.5, 20))})
    out = add_congestion(df)
    # the busiest frame of each camera is "jammed" even though camera a never passes 0.1
    assert out.groupby("camera_id")["congestion_level"].last().eq("jammed").all()
    assert out["congestion_level"].iloc[0] == "free"
