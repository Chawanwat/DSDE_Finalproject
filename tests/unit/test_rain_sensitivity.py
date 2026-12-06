import numpy as np
import pandas as pd
import pytest
from scipy import stats

from bkk_cctv.analysis import rain_sensitivity
from bkk_cctv.analysis.rain_sensitivity import (
    benjamini_hochberg,
    camera_hour_table,
    camera_sensitivity,
    rain_cells,
    rain_effect_fe,
    weekend_hour_dummies,
)

TZ = "Asia/Bangkok"
COLUMNS = [
    "path", "camera_id", "captured_at", "car", "motorcycle", "bus", "truck",
    "total", "occupancy", "hour", "weekday", "is_weekend", "rain_mm",
    "is_raining", "rain_phase", "in_analysis",
]
DATES = pd.date_range("2026-08-25", periods=4, freq="D")
HOURS = range(6, 19)
DAY_EFFECT = [1.0, 1.1, 0.8, 1.05]
# phase per (cell, day index, hour); unlisted hours are dry. Cell A rains most on the
# low-traffic day 2, so a comparison without date effects would be biased.
PHASES = {
    "A": {0: {7: "before", 8: "during", 9: "during", 10: "during", 11: "after", 12: "after"},
          1: {13: "before", 14: "during", 15: "during", 16: "after"},
          2: {8: "before", 9: "during", 10: "during", 11: "during", 12: "during",
              13: "after"},
          3: {}},
    "B": {0: {},
          1: {7: "before", 8: "during", 9: "during", 10: "after"},
          2: {14: "before", 15: "during", 16: "during", 17: "during", 18: "after"},
          3: {9: "before", 10: "during", 11: "during", 12: "during", 13: "after"}},
}
CELL_OF = {"c0": "A", "c1": "A", "c2": "A", "c3": "B", "c4": "B", "c5": "B"}


def _row(i, camera, ts, total, phase, in_analysis=True):
    return {
        "path": f"{camera}_{i}.jpg", "camera_id": camera, "captured_at": ts,
        "car": total, "motorcycle": 0, "bus": 0, "truck": 0, "total": total,
        "occupancy": 0.1, "hour": ts.hour, "weekday": ts.day_name(),
        "is_weekend": ts.day_of_week >= 5, "rain_mm": 1.0 if phase == "during" else 0.0,
        "is_raining": phase == "during", "rain_phase": phase, "in_analysis": in_analysis,
    }


def _panel(rain_effect=0.20, before_effect=0.0, seed=0):
    """Synthetic camera-hour panel: camera×hour base, day effect, planted phase effects."""
    rng = np.random.default_rng(seed)
    rows = []
    for c, (camera, cell) in enumerate(CELL_OF.items()):
        for d, day in enumerate(DATES):
            for hour in HOURS:
                phase = PHASES[cell][d].get(hour, "dry")
                level = (150 + 10 * c + 5 * hour) * DAY_EFFECT[d]
                level *= {"during": 1 + rain_effect, "before": 1 + before_effect}.get(phase, 1)
                for minute in (0, 30):
                    ts = pd.Timestamp(day.date()).tz_localize(TZ) + pd.Timedelta(
                        hours=hour, minutes=minute)
                    total = int(round(level * np.exp(rng.normal(0, 0.01))))
                    rows.append(_row(len(rows), camera, ts, total, phase))
    return pd.DataFrame(rows, columns=COLUMNS)


def _cameras(*camera_ids):
    return pd.DataFrame({
        "camera_id": list(camera_ids),
        "location_en": ["Camera " + camera_id for camera_id in camera_ids],
        "latitude": [13.7] * len(camera_ids),
        "longitude": [100.5] * len(camera_ids),
    })


def _excluded_rows(features):
    """Absurd rows flagged in_analysis=False; they must not change any result."""
    ts = features["captured_at"].iloc[0]
    rows = [_row(10_000 + i, cam, ts + pd.Timedelta(minutes=5), 99_999, "during", False)
            for i, cam in enumerate(["c0", "c3", "zz"])]
    return pd.concat([features, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)


# --- input rules -----------------------------------------------------------------------

def test_missing_in_analysis_raises():
    features = _panel().drop(columns="in_analysis")
    with pytest.raises(ValueError, match="in_analysis"):
        rain_effect_fe(features)
    with pytest.raises(ValueError, match="in_analysis"):
        camera_sensitivity(features, _cameras("c0"))
    with pytest.raises(ValueError, match="in_analysis"):
        camera_hour_table(features)


def test_in_analysis_false_rows_are_excluded():
    features = _panel()
    noisy = _excluded_rows(features)
    pd.testing.assert_frame_equal(camera_hour_table(noisy), camera_hour_table(features))
    pd.testing.assert_frame_equal(rain_effect_fe(noisy), rain_effect_fe(features))
    cams = _cameras(*CELL_OF)
    pd.testing.assert_frame_equal(camera_sensitivity(noisy, cams),
                                  camera_sensitivity(features, cams))


# --- building blocks -------------------------------------------------------------------

def test_rain_cells_group_identical_rain_series_and_ignore_missing_hours():
    features = _panel()
    # c2 loses its first rainy hour: still the same cell as c0/c1
    gap = features["camera_id"].eq("c2") & features["captured_at"].dt.day.eq(25) \
        & features["hour"].eq(8)
    cells = rain_cells(features.loc[~gap])

    assert cells.index.tolist() == list(CELL_OF)
    assert cells["c0"] == cells["c1"] == cells["c2"] == 0
    assert cells["c3"] == cells["c4"] == cells["c5"] == 1


def test_rain_cells_do_not_merge_cameras_that_only_share_dry_hours():
    features = _panel()
    day, hour, cam = features["captured_at"].dt.day, features["hour"], features["camera_id"]
    # c0 (cell A): dry hours of day 25 + its rainy day 27; c3 (cell B): day 25 + its rainy
    # day 28. The only shared hours (day 25, outside A's 7-12 rain block) are all 0 mm.
    c0 = cam.eq("c0") & ((day.eq(25) & ~hour.between(7, 12)) | day.eq(27))
    c3 = cam.eq("c3") & day.isin([25, 28])
    cells = rain_cells(features.loc[c0 | c3])

    assert cells["c0"] != cells["c3"]


def test_camera_hour_table_has_one_row_per_camera_hour():
    table = camera_hour_table(_panel())

    assert table.columns.tolist() == ["camera_id", "date", "hour", "is_weekend",
                                      "rain_phase", "y", "n_images", "cell"]
    assert not table["is_weekend"].any()  # 25-28 Aug 2026 is Tue-Fri
    assert len(table) == len(CELL_OF) * len(DATES) * len(HOURS)
    assert table["n_images"].eq(2).all()
    assert not table.duplicated(["camera_id", "date", "hour"]).any()
    one = table.loc[table["camera_id"].eq("c0") & table["date"].eq(DATES[0])
                    & table["hour"].eq(9)]
    assert one["rain_phase"].item() == "during"


def test_camera_hour_table_rejects_mixed_phase_within_hour():
    features = _panel()
    features.loc[0, "rain_phase"] = "before"  # its pair (row 1) is still dry
    with pytest.raises(ValueError, match="constant within a camera-hour"):
        camera_hour_table(features)


# --- pooled fixed-effects estimate -----------------------------------------------------

def test_rain_effect_fe_recovers_planted_effect_despite_day_effects():
    result = rain_effect_fe(_panel(rain_effect=0.20)).set_index("phase")

    assert result.columns.tolist() == ["pct", "ci_low", "ci_high", "p_value", "n_cells",
                                       "n_clusters", "n_camera_hours", "df"]
    assert result.index.tolist() == ["before", "during", "after"]
    assert result.loc["during", "pct"] == pytest.approx(20, abs=2)
    assert result.loc["during", "ci_low"] < result.loc["during", "pct"] \
        < result.loc["during", "ci_high"]
    assert abs(result.loc["after", "pct"]) < 2
    assert result["n_clusters"].eq(2 * len(DATES)).all()
    assert result["n_cells"].eq(2).all()
    assert result["n_camera_hours"].eq(len(CELL_OF) * len(DATES) * len(HOURS)).all()
    assert result["df"].eq(2 * len(DATES) - 1).all()


def test_before_after_hours_are_not_in_the_dry_reference():
    # a big "before" effect: if before-hours were pooled with dry, the dry reference
    # would rise and the during estimate would fall well below +20 %
    result = rain_effect_fe(_panel(rain_effect=0.20, before_effect=0.50)).set_index("phase")
    assert result.loc["before", "pct"] == pytest.approx(50, abs=3)
    assert result.loc["during", "pct"] == pytest.approx(20, abs=2)

    scores = camera_sensitivity(_panel(before_effect=0.50), _cameras(*CELL_OF))
    table = camera_hour_table(_panel())
    counts = table.groupby("camera_id")["rain_phase"].value_counts().unstack(fill_value=0)
    assert scores.set_index("camera_id")["n_rain"].to_dict() == counts["during"].to_dict()
    assert scores.set_index("camera_id")["n_dry"].to_dict() == counts["dry"].to_dict()
    assert scores["sensitivity_pct"].between(16, 24).all()


def test_rain_effect_fe_cluster_by_date_and_invalid_option():
    by_date = rain_effect_fe(_panel(), cluster="date")
    default = rain_effect_fe(_panel())

    assert by_date["n_clusters"].eq(len(DATES)).all()
    np.testing.assert_allclose(by_date["pct"], default["pct"])
    with pytest.raises(ValueError, match="cluster"):
        rain_effect_fe(_panel(), cluster="camera")


# --- weekend × hour confound ----------------------------------------------------------

WEEK = pd.date_range("2026-08-27", periods=5, freq="D")  # Thu, Fri, Sat 29, Sun 30, Mon
PEAK = {7: 1.6, 8: 1.7, 17: 1.6, 18: 1.5}  # weekday commute peaks; weekends are flat
# rain concentrated on Saturday, in the weekday peak hours (like the real Sat 29 Aug)
WEEK_RAIN = {"A": {2: {7, 8, 9, 10, 17, 18}},
             "B": {2: {8, 9, 16, 17, 18}, 0: {11, 12, 13}}}


def _weekend_panel(rain_effect=0.20, seed=1):
    """Thu 27 - Mon 31 Aug, rain as in WEEK_RAIN (see _saturday_panel for the profile)."""
    def phase_of(cell, day, hour):
        return "during" if hour in WEEK_RAIN[cell].get(day - WEEK[0].day, set()) else "dry"

    return _saturday_panel(phase_of, days=WEEK.day, rain_effect=rain_effect, seed=seed)


def _without_weekend_term(monkeypatch):
    monkeypatch.setattr(rain_sensitivity, "weekend_hour_dummies",
                        lambda table: pd.DataFrame(index=table.index))


def test_weekend_hour_dummies_are_full_rank_and_absent_without_weekends():
    table = camera_hour_table(_weekend_panel())
    dummies = weekend_hour_dummies(table)

    assert table["is_weekend"].sum() == len(CELL_OF) * 2 * len(HOURS)
    assert dummies.columns.tolist() == [f"wk_h{h:02d}" for h in HOURS][1:]  # 06 = reference
    assert dummies.loc[~table["is_weekend"]].eq(0).all().all()
    assert weekend_hour_dummies(camera_hour_table(_panel())).shape[1] == 0


@pytest.mark.parametrize("effect", [0.20, 0.0])
def test_rain_effect_fe_recovers_effect_when_rain_falls_on_a_weekend(effect):
    result = rain_effect_fe(_weekend_panel(rain_effect=effect)).set_index("phase")

    assert result.loc["during", "pct"] == pytest.approx(100 * effect, abs=2)
    assert np.isfinite(result.loc["during", ["ci_low", "ci_high"]].astype(float)).all()
    assert result.loc["during", "ci_low"] < result.loc["during", "pct"] \
        < result.loc["during", "ci_high"]
    by_date = rain_effect_fe(_weekend_panel(rain_effect=effect), cluster="date")
    assert np.isfinite(by_date[["ci_low", "ci_high"]].dropna().to_numpy()).all()


def test_without_weekend_term_the_estimate_is_biased(monkeypatch):
    # documents why the term exists: one hourly profile for all days reads the missing
    # Saturday commute peak as a rain effect (planted +20 %, estimate far below)
    _without_weekend_term(monkeypatch)
    result = rain_effect_fe(_weekend_panel(rain_effect=0.20)).set_index("phase")
    assert result.loc["during", "pct"] < 5
    scores = camera_sensitivity(_weekend_panel(rain_effect=0.20), _cameras(*CELL_OF))
    assert (scores["sensitivity_pct"] < 10).all()  # every camera >= 10 pp too low


@pytest.mark.parametrize("effect", [0.20, 0.0])
def test_camera_sensitivity_removes_weekend_shape_before_per_camera_fit(effect):
    scores = camera_sensitivity(_weekend_panel(rain_effect=effect), _cameras(*CELL_OF))

    assert scores["sensitivity_pct"].notna().all()
    np.testing.assert_allclose(scores["sensitivity_pct"], 100 * effect, atol=2)
    assert (scores["ci_low"] < scores["sensitivity_pct"]).all()
    assert (scores["sensitivity_pct"] < scores["ci_high"]).all()


def _keep_days(features, days):
    """Rows of the given days of month only."""
    return features.loc[features["captured_at"].dt.day.isin(days)].reset_index(drop=True)


def test_weekend_only_data_fits_without_weekend_terms():
    features = _keep_days(_weekend_panel(rain_effect=0.20), [29, 30])
    table = camera_hour_table(features)

    assert table["is_weekend"].all()
    assert weekend_hour_dummies(table).shape[1] == 0
    result = rain_effect_fe(features).set_index("phase")
    assert result.loc["during", "pct"] == pytest.approx(20, abs=2)
    scores = camera_sensitivity(features, _cameras(*CELL_OF))
    np.testing.assert_allclose(scores["sensitivity_pct"], 20, atol=2)


def test_hours_seen_only_on_weekends_or_only_on_weekdays_get_no_dummy():
    # 19 h only on Sat/Sun, 05 h only on weekdays: a wk_h19 dummy would equal the sum of the
    # camera×19 h fixed effects (rank-deficient design -> ValueError if it were kept)
    base = _weekend_panel(rain_effect=0.20)
    extra = []
    for hour, weekend in ((19, True), (5, False)):
        rows = base.loc[base["hour"].eq(18) & base["is_weekend"].eq(weekend)].copy()
        rows["captured_at"] += pd.Timedelta(hours=hour - 18)
        rows["hour"] = hour
        rows["path"] = rows["path"] + f"_{hour}"
        rows["rain_phase"], rows["is_raining"], rows["rain_mm"] = "dry", False, 0.0
        extra.append(rows)
    features = pd.concat([base, *extra], ignore_index=True)
    dummies = weekend_hour_dummies(camera_hour_table(features))

    assert dummies.columns.tolist() == [f"wk_h{h:02d}" for h in HOURS][1:]
    result = rain_effect_fe(features).set_index("phase")
    assert result.loc["during", "pct"] == pytest.approx(20, abs=2)
    assert np.isfinite(result.loc["during", ["ci_low", "ci_high"]].astype(float)).all()


def test_disjoint_weekend_hours_drop_one_reference_hour_per_group():
    # Saturday only 06-12 h, Sunday only 13-18 h: each weekend day loses its first hour
    features = _weekend_panel(rain_effect=0.20)
    day, hour = features["captured_at"].dt.day, features["hour"]
    features = features.loc[~((day.eq(29) & hour.gt(12)) | (day.eq(30) & hour.le(12)))]
    dummies = weekend_hour_dummies(camera_hour_table(features))

    assert "wk_h06" not in dummies and "wk_h13" not in dummies
    assert dummies.shape[1] == len(HOURS) - 2
    result = rain_effect_fe(features).set_index("phase")
    assert result.loc["during", "pct"] == pytest.approx(20, abs=2)
    assert np.isfinite(result.loc["during", ["ci_low", "ci_high"]].astype(float)).all()
    scores = camera_sensitivity(features, _cameras(*CELL_OF))
    np.testing.assert_allclose(scores["sensitivity_pct"], 20, atol=2)


def test_single_date_raises_saturated():
    features = _keep_days(_panel(), [25])  # each camera×hour has one row: n <= k
    for cluster in ("cell_date", "date"):
        with pytest.raises(ValueError, match="pooled model is saturated"):
            rain_effect_fe(features, cluster=cluster)


def test_check_identified_branches():
    check = rain_sensitivity._check_identified
    with pytest.raises(ValueError, match="pooled model is saturated: 3 camera-hours for 3"):
        check(np.eye(3), 5)
    twins = np.repeat(np.arange(10.0)[:, None], 2, axis=1)
    with pytest.raises(ValueError, match="pooled model is not identified: design rank 1 < 2"):
        check(twins, 5)
    with pytest.raises(ValueError, match="need at least 2 clusters for clustered SE, got 1"):
        check(np.column_stack([np.ones(10), np.arange(10.0)]), 1)
    check(np.column_stack([np.ones(10), np.arange(10.0)]), 2)  # passes


def test_missing_camera_hour_does_not_break_the_fit():
    # c0 is never seen at 18 h: patsy's C(camera_id):C(hour) then has an all-zero column
    features = _panel(rain_effect=0.20)
    features = features.loc[~(features["camera_id"].eq("c0") & features["hour"].eq(18))]
    result = rain_effect_fe(features).set_index("phase")

    assert result.loc["during", "pct"] == pytest.approx(20, abs=2)
    assert np.isfinite(result.loc["during", ["ci_low", "ci_high", "p_value"]].astype(float)).all()
    scores = camera_sensitivity(features, _cameras(*CELL_OF))
    assert scores["sensitivity_pct"].between(16, 24).all()


def _saturday_panel(phase_of, days=(26, 27, 28, 29), rain_effect=0.0, seed=2):
    """Like _panel on the given August days, but weekdays have commute peaks (PEAK) and
    weekends a flat profile at 70 %; phase_of(cell, day, hour) -> phase."""
    rows = []
    rng = np.random.default_rng(seed)
    for c, (camera, cell) in enumerate(CELL_OF.items()):
        for day_no in days:
            day = pd.Timestamp(f"2026-08-{day_no}")
            weekend = day.day_of_week >= 5
            for hour in HOURS:
                phase = phase_of(cell, day_no, hour)
                level = (150 + 10 * c + 5 * hour) * (0.7 if weekend else PEAK.get(hour, 1.0))
                level *= 1 + rain_effect if phase == "during" else 1
                for minute in (0, 30):
                    ts = day.tz_localize(TZ) + pd.Timedelta(hours=hour, minutes=minute)
                    total = int(round(level * np.exp(rng.normal(0, 0.01))))
                    rows.append(_row(len(rows), camera, ts, total, phase))
    return pd.DataFrame(rows, columns=COLUMNS)


def test_phase_confounded_with_weekend_hours_raises():
    # S1: Saturday is the only weekend date and rain falls only on Sat 07/08/17 for every
    # camera, so "during" = wk_h07 + wk_h08 + wk_h17: the weekend shape and the rain effect
    # cannot be separated. Before the fix this returned about -37 % with p = 0.
    def s1(cell, day, hour):
        return "during" if day == 29 and hour in (7, 8, 17) else "dry"

    features = _saturday_panel(s1)
    with pytest.raises(ValueError, match="pooled model is not identified"):
        rain_effect_fe(features)
    with pytest.raises(ValueError, match="confounded with a rain phase"):
        camera_sensitivity(features, _cameras(*CELL_OF))


def test_before_phase_confounded_with_one_weekend_hour_raises():
    # S3: "before" only at Sat 09 for every camera (= wk_h09); during is identified elsewhere
    def s3(cell, day, hour):
        if day == 29:
            return "before" if hour == 9 else "during" if hour in (10, 11, 12) else "dry"
        if (cell, day) in (("A", 27), ("B", 28)) and hour in (11, 12, 13):
            return "during"
        return "dry"

    features = _saturday_panel(s3)
    with pytest.raises(ValueError, match="pooled model is not identified"):
        rain_effect_fe(features)
    with pytest.raises(ValueError, match="confounded with a rain phase"):
        camera_sensitivity(features, _cameras(*CELL_OF))


def test_phase_in_a_single_cluster_keeps_pct_but_no_inference():
    # S4: Sat + Sun, rain only on Sat 07/08/17 for every camera (one rain cell): the during
    # effect is identified (Sunday has the weekend shape) but lives in a single cluster
    def s4(cell, day, hour):
        return "during" if day == 29 and hour in (7, 8, 17) else "dry"

    features = _saturday_panel(s4, days=(27, 28, 29, 30, 31), rain_effect=0.20)
    result = rain_effect_fe(features).set_index("phase")

    assert result.loc["during", "n_cells"] == 1
    assert result.loc["during", "pct"] == pytest.approx(20, abs=2)
    assert result.loc["during", ["ci_low", "ci_high", "p_value"]].isna().all()
    assert result.loc[["before", "after"], "pct"].isna().all()  # phases absent from the data


def test_phase_in_a_single_cluster_with_a_finite_se_has_no_inference():
    # Same as S4 minus one dry Sunday camera-hour: the clustered SE is now small but not zero,
    # so only the "fewer than 2 clusters contain the phase" rule blanks the interval
    def s4(cell, day, hour):
        return "during" if day == 29 and hour in (7, 8, 17) else "dry"

    features = _saturday_panel(s4, days=(27, 28, 29, 30, 31), rain_effect=0.20)
    ts = features["captured_at"]
    drop = (features["camera_id"].eq(list(CELL_OF)[3]) & ts.dt.day.eq(30) & ts.dt.hour.eq(14))
    assert drop.sum() == 2
    result = rain_effect_fe(features[~drop]).set_index("phase")

    assert result.loc["during", "pct"] == pytest.approx(20, abs=2)
    assert result.loc["during", ["ci_low", "ci_high", "p_value"]].isna().all()


def test_no_dry_camera_hours_raise_value_error():
    features = _panel().assign(rain_phase="during", is_raining=True)
    with pytest.raises(ValueError, match="no dry camera-hours"):
        rain_effect_fe(features)
    with pytest.raises(ValueError, match="no dry camera-hours"):
        camera_sensitivity(features, _cameras(*CELL_OF))


def test_camera_hours_with_null_phase_or_total_are_dropped():
    features = _panel()
    features["total"] = features["total"].astype(float)
    date = features["captured_at"].dt.day
    c0_dry = features["camera_id"].eq("c0") & date.eq(28) & features["hour"].eq(6)
    c0_rain = features["camera_id"].eq("c0") & date.eq(25) & features["hour"].eq(9)
    features.loc[c0_dry, "rain_phase"] = np.nan
    features.loc[c0_rain, "total"] = np.nan
    full = len(CELL_OF) * len(DATES) * len(HOURS)

    result = rain_effect_fe(features).set_index("phase")
    assert result["n_camera_hours"].eq(full - 2).all()
    assert result.loc["during", "pct"] == pytest.approx(20, abs=2)
    scores = camera_sensitivity(features, _cameras(*CELL_OF)).set_index("camera_id")
    clean = camera_sensitivity(_panel(), _cameras(*CELL_OF)).set_index("camera_id")
    assert scores.loc["c0", "n_dry"] == clean.loc["c0", "n_dry"] - 1
    assert scores.loc["c0", "n_rain"] == clean.loc["c0", "n_rain"] - 1
    assert scores.loc["c0", "sensitivity_pct"] == pytest.approx(20, abs=3)


def test_nullable_int8_hour_gives_the_same_result():
    features = _weekend_panel()
    nullable = features.assign(hour=features["hour"].astype("Int8"))

    pd.testing.assert_frame_equal(rain_effect_fe(nullable), rain_effect_fe(features))
    cams = _cameras(*CELL_OF)
    pd.testing.assert_frame_equal(camera_sensitivity(nullable, cams),
                                  camera_sensitivity(features, cams))


# --- small-sample inference and the date×hour robustness spec ----------------------------

@pytest.mark.parametrize("cluster, n_clusters", [("date", len(DATES)),
                                                  ("cell_date", 2 * len(DATES))])
def test_ci_and_p_use_t_with_clusters_minus_one_df(cluster, n_clusters):
    rng = np.random.default_rng(5)
    features = _panel(rain_effect=0.10)
    features["total"] = (features["total"] * np.exp(rng.normal(0, 0.1, len(features)))
                         ).round().astype("int64")
    during = rain_effect_fe(features, cluster=cluster).set_index("phase").loc["during"]
    df = n_clusters - 1
    b = np.log1p(during["pct"] / 100)
    se = abs(b) / stats.t.isf(during["p_value"] / 2, df)  # SE implied by the t-test
    half_width = (np.log1p(during["ci_high"] / 100) - np.log1p(during["ci_low"] / 100)) / 2

    assert during["df"] == df
    assert half_width / se == pytest.approx(stats.t.ppf(0.975, df), rel=1e-6)
    assert half_width > 1.96 * se * 1.05  # clearly wider than the normal interval


def test_date_hour_fixed_effects_recover_effect_when_cameras_differ_within_date_hour():
    # cells A and B rain at different hours, so within a date-hour some cameras are dry
    result = rain_effect_fe(_panel(rain_effect=0.20), time_fe="date_hour").set_index("phase")
    assert result.loc["during", "pct"] == pytest.approx(20, abs=2)
    assert np.isfinite(result.loc["during", ["ci_low", "ci_high", "p_value"]].astype(float)).all()

    # the weekend shape is absorbed by the date×hour effects: no wk_h terms needed
    weekend = rain_effect_fe(_weekend_panel(rain_effect=0.20), time_fe="date_hour")
    assert weekend.set_index("phase").loc["during", "pct"] == pytest.approx(20, abs=2)


def test_date_hour_fixed_effects_not_identified_when_all_cameras_share_the_phase():
    def same_everywhere(cell, day, hour):
        return "during" if (day, hour) in ((27, 11), (27, 12), (29, 8), (29, 9)) else "dry"

    features = _saturday_panel(same_everywhere, days=(27, 28, 29, 30, 31))
    assert np.isfinite(rain_effect_fe(features).set_index("phase").loc["during", "pct"])
    with pytest.raises(ValueError, match="pooled model is not identified"):
        rain_effect_fe(features, time_fe="date_hour")
    with pytest.raises(ValueError, match="time_fe"):
        rain_effect_fe(features, time_fe="hour")


# --- per-camera sensitivity ------------------------------------------------------------

def test_camera_sensitivity_returns_every_camera_and_nan_without_rain():
    features = _panel()
    ids = [str(i) for i in range(94)] + list(CELL_OF)  # 100 cameras, 6 with data
    result = camera_sensitivity(features, _cameras(*ids))

    assert len(result) == 100
    assert result["camera_id"].tolist() == ids
    assert result.columns.tolist() == [
        "camera_id", "location_en", "latitude", "longitude", "n_rain", "n_dry",
        "sensitivity_pct", "p_value", "q_value", "ci_low", "ci_high",
    ]
    no_data = result.loc[result["camera_id"].isin([str(i) for i in range(94)])]
    assert no_data[["n_rain", "n_dry"]].eq(0).all().all()
    assert no_data[["sensitivity_pct", "p_value", "q_value"]].isna().all().all()
    with_data = result.set_index("camera_id").loc[list(CELL_OF)]
    assert with_data["sensitivity_pct"].between(17, 23).all()
    assert (with_data["ci_low"] < with_data["sensitivity_pct"]).all()
    assert (with_data["sensitivity_pct"] < with_data["ci_high"]).all()


def test_camera_sensitivity_nan_below_three_rain_or_dry_hours():
    features = _panel()
    table = camera_hour_table(features)
    # c0 keeps only 2 of its rainy camera-hours
    rain_hours = table.loc[table["camera_id"].eq("c0") & table["rain_phase"].eq("during"),
                           ["date", "hour"]].iloc[2:]
    date = features["captured_at"].dt.tz_localize(None).dt.normalize()
    drop = features["camera_id"].eq("c0") & pd.MultiIndex.from_arrays(
        [date, features["hour"]]).isin(pd.MultiIndex.from_frame(rain_hours))
    result = camera_sensitivity(features.loc[~drop], _cameras(*CELL_OF)).set_index("camera_id")

    assert result.loc["c0", "n_rain"] == 2
    assert result.loc["c0", ["sensitivity_pct", "p_value", "q_value"]].isna().all()
    assert result.loc["c1", "sensitivity_pct"] == pytest.approx(20, abs=3)


def test_camera_sensitivity_q_values_are_monotone_bh():
    rng = np.random.default_rng(3)
    features = _panel(rain_effect=0.0)
    features["total"] = (features["total"] * np.exp(rng.normal(0, 0.2, len(features)))
                         ).round().astype("int64")
    result = camera_sensitivity(features, _cameras(*CELL_OF))
    ranked = result.dropna(subset=["p_value"]).sort_values("p_value")

    assert len(ranked) == len(CELL_OF)
    assert ranked["q_value"].is_monotonic_increasing
    assert (ranked["q_value"] >= ranked["p_value"]).all()
    pd.testing.assert_series_equal(result["q_value"], benjamini_hochberg(result["p_value"]),
                                   check_names=False)


def test_benjamini_hochberg_preserves_nan_and_order():
    p_values = pd.Series([0.04, np.nan, 0.01, 0.03], index=list("abcd"))
    q_values = benjamini_hochberg(p_values)

    assert q_values.index.tolist() == list("abcd")
    assert q_values.tolist() == pytest.approx([0.04, np.nan, 0.03, 0.04], nan_ok=True)


def test_benjamini_hochberg_never_returns_q_below_p():
    # 0.7 * 3 / 3 and 0.95 * 6 / 6 round to just below the input in floating point
    for p_values in ([0.1, 0.2, 0.7], [0.1, 0.2, 0.3, 0.4, 0.5, 0.95]):
        series = pd.Series(p_values)
        q_values = benjamini_hochberg(series)
        assert (q_values >= series).all()
        assert q_values.iloc[-1] == series.iloc[-1]


def test_benjamini_hochberg_rejects_invalid_p_values():
    with pytest.raises(ValueError, match="between 0 and 1"):
        benjamini_hochberg(pd.Series([0.2, 1.1]))


def test_camera_metadata_requires_unique_ids_and_fallback_names():
    features = _panel().iloc[:0]
    with pytest.raises(ValueError, match="must be unique"):
        camera_sensitivity(features, _cameras("1", "1"))

    no_fallback = _cameras("1")
    no_fallback.loc[0, "location_en"] = "connect BMAcctv"
    with pytest.raises(ValueError, match="non-placeholder"):
        camera_sensitivity(features, no_fallback)

    with_thai = _cameras("1", "2")
    with_thai.loc[1, "location_en"] = "connect BMAcctv"
    with_thai["location"] = ["A", "B"]
    result = camera_sensitivity(features, with_thai)
    assert result["location_en"].tolist() == ["Camera 1", "B"]
    assert result["n_rain"].eq(0).all()
