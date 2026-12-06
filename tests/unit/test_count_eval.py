import math

import pandas as pd
import pytest

from bkk_cctv.detect.count_eval import count_scores, merge_key, score_table


def test_count_scores_hand_made():
    # image 1: pred 3, true 5 -> TP 3, FN 2; image 2: pred 4, true 1 -> TP 1, FP 3;
    # image 3: pred 2, true 2 -> TP 2
    s = count_scores(pd.Series([3, 4, 2]), pd.Series([5, 1, 2]))
    assert (s["tp"], s["fp"], s["fn"]) == (6, 3, 2)
    assert (s["true"], s["pred"], s["n_frames"]) == (8, 9, 3)
    assert s["recall"] == pytest.approx(6 / 8)
    assert s["precision"] == pytest.approx(6 / 9)
    assert s["mae"] == pytest.approx((2 + 3 + 0) / 3)
    assert s["bias"] == pytest.approx(9 / 8)


def test_count_scores_zero_division_is_nan():
    none_true = count_scores(pd.Series([0, 2]), pd.Series([0, 0]))
    assert math.isnan(none_true["recall"]) and math.isnan(none_true["bias"])
    assert none_true["precision"] == 0.0 and none_true["fp"] == 2
    none_pred = count_scores(pd.Series([0, 0]), pd.Series([1, 0]))
    assert math.isnan(none_pred["precision"])
    assert none_pred["recall"] == 0.0 and none_pred["bias"] == 0.0
    empty = count_scores(pd.Series([], dtype=float), pd.Series([], dtype=float))
    assert empty["n_frames"] == 0 and math.isnan(empty["mae"]) and math.isnan(empty["recall"])


def test_count_scores_rejects_bad_input():
    with pytest.raises(ValueError):
        count_scores(pd.Series([1, 2]), pd.Series([1]))
    with pytest.raises(ValueError):
        count_scores(pd.Series([-1]), pd.Series([1]))
    with pytest.raises(ValueError):
        count_scores(pd.Series([None], dtype=float), pd.Series([1]))


def _key():
    return pd.DataFrame({"id": ["a", "b", "c"], "path": ["p1", "p2", "p3"],
                         "stratum": ["day", "rush", "night"],
                         "gt_car": [4, 2, 1], "gt_moto": [3, 0, 2],
                         "gt_bus": [0, 1, 0], "gt_truck": [1, 0, 0],
                         "gt_conf_4w": ["ok", "low", "ok"]})


def test_merge_key_drops_missing_paths():
    det = pd.DataFrame({"path": ["p1", "p3"], "car": [3, 1], "motorcycle": [3, 1],
                        "bus": [0, 0], "truck": [0, 0]})
    m = merge_key(_key(), det)
    assert m["id"].tolist() == ["a", "c"]


def test_score_table_subsets_and_total():
    det = pd.DataFrame({"path": ["p1", "p2", "p3"], "car": [3, 3, 0], "motorcycle": [3, 1, 1],
                        "bus": [0, 0, 0], "truck": [2, 0, 0]})
    t = score_table(merge_key(_key(), det)).set_index(["subset", "cls"])
    car = t.loc[("day+rush", "car")]
    # day+rush car: pred [3, 3], true [4, 2] -> TP 5, FP 1, FN 1
    assert (car["tp"], car["fp"], car["fn"], car["n_frames"]) == (5, 1, 1, 2)
    assert math.isnan(t.loc[("night", "bus"), "recall"])
    total = t.loc[("day+rush", "total")]
    # totals: image a pred 8 true 8; image b pred 4 true 3 -> TP 11, FP 1, FN 0
    assert (total["true"], total["pred"], total["tp"], total["fp"], total["fn"]) == (11, 12, 11,
                                                                                      1, 0)
    ct = t.loc[("day+rush", "car+truck")]
    # car+truck: pred [5, 3], true [5, 2] -> TP 7, FP 1
    assert (ct["tp"], ct["fp"], ct["fn"]) == (7, 1, 0)
    ok = t.loc[("day+rush, 4w ok", "car")]
    assert (ok["n_frames"], ok["true"], ok["pred"]) == (1, 4, 3)
