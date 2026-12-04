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


def test_congestion_relative_to_own_camera():
    df = pd.DataFrame({"camera_id": ["a"] * 20 + ["b"] * 20,
                       "occupancy": list(np.linspace(0, 0.1, 20)) + list(np.linspace(0, 0.5, 20))})
    out = add_congestion(df)
    # the busiest frame of each camera is "jammed" even though camera a never passes 0.1
    assert out.groupby("camera_id")["congestion_level"].last().eq("jammed").all()
    assert out["congestion_level"].iloc[0] == "free"
