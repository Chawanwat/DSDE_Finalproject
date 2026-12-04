import pandas as pd

from bkk_cctv.analysis import data_prep as dp


def _quality(rows):
    """rows: (camera_id, 'HH:MM', usable, blurry, frozen)."""
    df = pd.DataFrame(rows, columns=["camera_id", "t", "is_usable", "too_blurry", "is_duplicate"])
    df["captured_at"] = pd.to_datetime("2026-08-25 " + df.pop("t")).dt.tz_localize(
        "Asia/Bangkok")
    df["path"] = [f"img{i}.jpg" for i in range(len(df))]
    df["readable"] = True
    df["too_dark"] = False
    return df


def _detections(q, totals=None):
    u = q[q["is_usable"]]
    tot = totals if totals is not None else [5] * len(u)
    return pd.DataFrame({"path": u["path"].to_numpy(), "total": tot, "motorcycle": 1,
                         "car": 4, "bus": 0, "truck": 0,
                         "captured_at": u["captured_at"].to_numpy()})


def test_night_and_dusk_masks():
    ts = pd.Series(pd.to_datetime(["2026-08-25 05:59", "2026-08-25 06:00", "2026-08-25 18:29",
                                   "2026-08-25 18:30", "2026-08-25 18:59", "2026-08-25 19:00"]))
    assert dp.night_mask(ts).tolist() == [True, False, False, False, False, True]
    assert dp.dusk_mask(ts).tolist() == [False, False, False, True, True, False]


def test_hour_complete_needs_four_usable_images():
    q = _quality([("1", f"10:{m}0", True, False, False) for m in range(4)]
                 + [("1", f"11:{m}0", True, False, False) for m in range(3)])
    assert dp.hour_complete(q).tolist() == [True] * 4 + [False] * 3


def test_build_flags_columns_and_in_analysis():
    rows = ([("1", f"10:{m}0", True, False, False) for m in range(6)]      # complete day hour
            + [("1", f"11:{m}0", True, False, False) for m in range(2)]    # incomplete hour
            + [("1", f"19:{m}0", True, False, False) for m in range(6)]    # night
            + [("1", "12:00", False, True, False)])                        # unusable
    q = _quality(rows)
    f = dp.build_flags(q, _detections(q))
    assert list(f.columns) == dp.PREP_FLAGS
    assert len(f) == 14 and f["path"].is_unique
    assert all(f[c].dtype == bool for c in dp.FLAG_COLS)
    assert f["in_analysis"].sum() == 6
    assert not f.loc[f["is_night"], "in_analysis"].any()
    assert f.loc[f["captured_at"].dt.hour.eq(11), "hour_complete"].eq(False).all()
    assert f["slot"].eq(f["captured_at"].dt.floor("10min")).all()


def test_camera_low_quality_and_outlier_are_flags_only():
    # camera 2: 8 of 10 usable -> low quality; camera 1 has one huge count
    rows = ([("1", f"10:{m}0", True, False, False) for m in range(6)]
            + [("1", f"11:{m}0", True, False, False) for m in range(6)]
            + [("2", f"10:{m}0", m < 4, False, m >= 4) for m in range(6)]
            + [("2", f"11:{m}0", True, False, False) for m in range(4)])
    q = _quality(rows)
    totals = [5, 6, 4, 5, 6, 4, 5, 6, 4, 5, 6, 80] + [3] * 8
    f = dp.build_flags(q, _detections(q, totals))
    assert f.loc[f["camera_id"].eq("2"), "camera_low_quality"].all()
    assert not f.loc[f["camera_id"].eq("1"), "camera_low_quality"].any()
    assert f["count_outlier"].sum() == 1
    assert f.loc[f["count_outlier"], "in_analysis"].all()   # flagged, not removed
    # camera 2 has a constant count (MAD 0): never an outlier
    assert not f.loc[f["camera_id"].eq("2"), "count_outlier"].any()


def test_build_flags_rejects_missing_detections():
    q = _quality([("1", "10:00", True, False, False), ("1", "10:10", True, False, False)])
    d = _detections(q).iloc[:1]
    try:
        dp.build_flags(q, d)
    except ValueError as e:
        assert "no detection row" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_funnel_counts_each_image_once():
    rows = ([("1", f"10:{m}0", True, False, False) for m in range(6)]
            + [("1", "11:00", False, True, True),     # blurry and frozen: counted as blurry
               ("1", "11:10", False, False, True),    # frozen only
               ("1", "19:00", True, False, False)])   # night, alone in its hour
    q = _quality(rows)
    f = dp.funnel(q, dp.build_flags(q, _detections(q)))
    r = f.set_index("step")
    assert r.loc["too_blurry", "removed"] == 1 and r.loc["frozen", "removed"] == 1
    assert r.loc["raw images", "images_left"] - f["removed"].sum() == r.loc[
        "in analysis", "images_left"]
    assert r.loc["usable", "images_left"] == 7 and r.loc["in analysis", "images_left"] == 6


def test_camera_hour_coverage_fills_missing_hours():
    q = _quality([("1", "06:00", True, False, False), ("2", "07:00", True, False, False)])
    cov = dp.camera_hour_coverage(q)
    assert len(cov) == 2 * 15                       # 2 cameras x 06..20 h
    assert cov["n_images"].sum() == 2
    assert not cov["hour_complete"].any()


def test_masks_convert_utc_input_to_bangkok():
    ts = pd.Series(pd.to_datetime(["2026-08-25 11:30", "2026-08-25 12:00"]).tz_localize("UTC"))
    # 18:30 and 19:00 in Bangkok
    assert dp.dusk_mask(ts).tolist() == [True, False]
    assert dp.night_mask(ts).tolist() == [False, True]


def test_hour_complete_does_not_pool_days():
    q = pd.concat([_quality([("1", f"10:{m}0", True, False, False) for m in range(4)]),
                   _quality([("1", f"10:{m}0", True, False, False) for m in range(2)])],
                  ignore_index=True)
    q.loc[4:, "captured_at"] += pd.Timedelta(days=1)
    q["path"] = [f"img{i}.jpg" for i in range(len(q))]
    assert dp.hour_complete(q).tolist() == [True] * 4 + [False] * 2


def test_coverage_frozen_follows_funnel_order():
    q = _quality([("1", "10:00", True, False, False), ("1", "10:10", False, True, True),
                  ("1", "10:20", False, False, True)])
    c = dp.coverage_by_camera(q).iloc[0]
    assert (c["n_blurry"], c["n_frozen"]) == (1, 1)
    assert c["n_images"] - c["n_usable"] == c["n_blurry"] + c["n_frozen"]


def test_gaps_split_by_outage():
    q = _quality([("1", "06:00", True, False, False), ("1", "07:30", True, False, False),
                  ("1", "12:00", True, False, False), ("1", "12:40", True, False, False)])
    g = dp.within_day_gaps(q)
    assert g["minutes"].tolist() == [90, 270, 40]
    outages = pd.DataFrame({"date": [pd.Timestamp("2026-08-25").date()], "hour": [6]})
    assert dp.in_outage(g, outages).tolist() == [True, False, False]


def test_short_camera_days_finds_frozen_day():
    rows = []
    for cam in "123":
        rows += [(cam, f"{h}:{m}0", True, False, False) for h in (10, 11) for m in range(6)]
    q = _quality(rows)
    q.loc[q["camera_id"].eq("3"), ["is_usable", "is_duplicate"]] = [False, True]
    s = dp.short_camera_days(q, dp.build_flags(q, _detections(q)))
    assert s["camera_id"].tolist() == ["3"]
    assert s.iloc[0][["n_in_analysis", "n_frozen", "frozen_from", "frozen_to"]].tolist() == [
        0, 12, "10:00", "11:50"]


def test_naive_and_utc_input_give_the_same_coverage():
    q = _quality([("1", f"06:{m}0", True, False, False) for m in range(4)]
                 + [("1", "07:30", True, False, False)])
    naive = q.assign(captured_at=q["captured_at"].dt.tz_localize(None))
    utc = q.assign(captured_at=q["captured_at"].dt.tz_convert("UTC"))
    for x in (naive, utc):
        cov = dp.camera_hour_coverage(x)
        assert cov.loc[cov["hour"].eq(6), "n_usable"].tolist() == [4]
        g = dp.within_day_gaps(x)
        out = pd.DataFrame({"date": [pd.Timestamp("2026-08-25").date()], "hour": [6]})
        assert dp.in_outage(g, out).tolist() == [True]       # 06:30 -> 07:30 gap
