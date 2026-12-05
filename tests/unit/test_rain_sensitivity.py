import numpy as np
import pandas as pd
import pytest

from bkk_cctv.analysis.rain_sensitivity import (
    add_baseline_ratio,
    benjamini_hochberg,
    camera_sensitivity,
    cluster_bootstrap_mean_intervals,
    rain_phase_summary,
)

TZ = "Asia/Bangkok"


def _features(rows):
    """Create contract-complete feature rows from (camera, hour, weekend, phase, total)."""
    data = []
    for i, (camera, hour, weekend, phase, total) in enumerate(rows):
        day = "2026-08-29" if weekend else "2026-08-28"
        data.append({
            "path": f"{camera}_{i}.jpg",
            "camera_id": camera,
            "captured_at": pd.Timestamp(f"{day} {hour:02}:00", tz=TZ),
            "car": total,
            "motorcycle": 0,
            "bus": 0,
            "truck": 0,
            "total": total,
            "occupancy": 0.1,
            "hour": hour,
            "weekday": "Saturday" if weekend else "Friday",
            "is_weekend": weekend,
            "rain_mm": 1.0 if phase == "during" else 0.0,
            "is_raining": phase == "during",
            "rain_phase": phase,
        })
    return pd.DataFrame(data, columns=[
        "path", "camera_id", "captured_at", "car", "motorcycle", "bus", "truck",
        "total", "occupancy", "hour", "weekday", "is_weekend", "rain_mm",
        "is_raining", "rain_phase",
    ])


def _cameras(*camera_ids):
    return pd.DataFrame({
        "camera_id": list(camera_ids),
        "location_en": ["Camera " + camera_id for camera_id in camera_ids],
        "latitude": [13.7] * len(camera_ids),
        "longitude": [100.5] * len(camera_ids),
    })


def test_camera_sensitivity_matches_dry_baseline_and_tests_rain_ratios():
    rows = [("1", 8, False, "dry", n) for n in [8, 10, 12, 10]]
    rows += [("1", 8, False, "during", n) for n in [13, 15, 17, 16]]
    result = camera_sensitivity(_features(rows), _cameras("1"))

    assert result.loc[0, "n_rain"] == 4
    assert result.loc[0, "n_dry"] == 4
    assert result.loc[0, "sensitivity_pct"] == pytest.approx(52.5)
    assert 0 <= result.loc[0, "p_value"] <= 1
    assert 0 <= result.loc[0, "q_value"] <= 1


def test_camera_sensitivity_keeps_cameras_without_rain_or_baseline():
    features = _features([
        ("1", 8, False, "dry", 10),
        ("1", 8, False, "during", 12),
        ("2", 9, False, "during", 20),
    ])
    cameras = _cameras("1", "2", "3")
    cameras.loc[1, "location_en"] = "connect BMAcctv"
    cameras["location"] = ["A", "B", "C"]
    result = camera_sensitivity(features, cameras).set_index("camera_id")

    assert list(result.index) == ["1", "2", "3"]
    assert result.loc["2", "location_en"] == "B"
    assert result.loc["2", ["n_rain", "n_dry"]].tolist() == [0, 0]
    assert result.loc["3", ["n_rain", "n_dry"]].tolist() == [0, 0]
    assert result.loc[["2", "3"], ["sensitivity_pct", "p_value", "q_value"]].isna().all().all()


def test_camera_sensitivity_handles_no_dry_rows_and_small_rain_samples():
    features = _features([
        ("1", 8, False, "during", 12),
        ("2", 8, False, "dry", 10),
        ("2", 8, False, "during", 11),
        ("2", 8, False, "during", 12),
    ])
    result = camera_sensitivity(features, _cameras("1", "2")).set_index("camera_id")

    assert result.loc["1", ["n_rain", "n_dry"]].tolist() == [0, 0]
    assert result.loc["1", ["sensitivity_pct", "p_value", "q_value"]].isna().all()
    assert result.loc["2", "n_rain"] == 2
    assert pd.isna(result.loc["2", "p_value"])
    assert pd.isna(result.loc["2", "q_value"])


def test_baseline_is_separate_for_weekday_weekend_and_hour():
    features = _features([
        ("1", 8, False, "dry", 10),
        ("1", 8, False, "during", 20),
        ("1", 8, True, "dry", 20),
        ("1", 8, True, "during", 20),
        ("1", 9, False, "dry", 30),
        ("1", 9, False, "during", 30),
    ])

    out = add_baseline_ratio(features)
    assert out["baseline_ratio"].tolist() == pytest.approx([1, 2, 1, 1, 1, 1])


def test_benjamini_hochberg_preserves_nan_and_order():
    p_values = pd.Series([0.04, np.nan, 0.01, 0.03], index=list("abcd"))
    q_values = benjamini_hochberg(p_values)

    assert q_values.index.tolist() == list("abcd")
    assert q_values.tolist() == pytest.approx([0.04, np.nan, 0.03, 0.04], nan_ok=True)


def test_benjamini_hochberg_rejects_invalid_p_values():
    with pytest.raises(ValueError, match="between 0 and 1"):
        benjamini_hochberg(pd.Series([0.2, 1.1]))


def test_phase_summary_uses_matched_baseline_ratios():
    features = _features([
        ("1", 8, False, "dry", 10),
        ("1", 8, False, "before", 12),
        ("1", 8, False, "during", 15),
        ("1", 8, False, "after", 11),
    ])

    summary = rain_phase_summary(features).set_index("rain_phase")
    assert summary.loc["dry", "change_pct"] == pytest.approx(0)
    assert summary.loc["before", "change_pct"] == pytest.approx(20)
    assert summary.loc["during", "change_pct"] == pytest.approx(50)
    assert summary.loc["after", "change_pct"] == pytest.approx(10)


def test_cluster_bootstrap_intervals_support_matched_phase_contrasts():
    data = pd.DataFrame({
        "camera_id": ["1"] * 4,
        "analysis_date": pd.to_datetime([
            "2026-08-28", "2026-08-28", "2026-08-29", "2026-08-29",
        ]).date,
        "rain_phase": ["dry", "during", "dry", "during"],
        "baseline_ratio": [1.0, 1.2, 1.0, 1.2],
    })

    intervals = cluster_bootstrap_mean_intervals(
        data,
        group_columns=["camera_id"],
        cluster_columns=["camera_id", "analysis_date"],
        contrast_column="rain_phase",
        contrast_values=("during", "dry"),
        n_bootstrap=100,
        random_state=4,
    )
    repeated = cluster_bootstrap_mean_intervals(
        data,
        group_columns=["camera_id"],
        cluster_columns=["camera_id", "analysis_date"],
        contrast_column="rain_phase",
        contrast_values=("during", "dry"),
        n_bootstrap=100,
        random_state=4,
    )

    assert intervals.loc[0, "ci_low"] == pytest.approx(0.2)
    assert intervals.loc[0, "ci_high"] == pytest.approx(0.2)
    pd.testing.assert_frame_equal(intervals, repeated)


def test_cluster_bootstrap_intervals_reject_invalid_settings():
    with pytest.raises(ValueError, match="n_bootstrap must be positive"):
        cluster_bootstrap_mean_intervals(
            pd.DataFrame({"group": ["a"], "cluster": ["x"], "value": [1]}),
            group_columns=["group"],
            cluster_columns=["cluster"],
            value_column="value",
            n_bootstrap=0,
        )


def test_cluster_bootstrap_skips_resamples_missing_one_contrast_level():
    data = pd.DataFrame({
        "camera_id": ["1"] * 3,
        "analysis_date": pd.to_datetime([
            "2026-08-28", "2026-08-28", "2026-08-29",
        ]).date,
        "rain_phase": ["dry", "during", "dry"],
        "baseline_ratio": [1.0, 1.2, 1.0],
    })

    intervals = cluster_bootstrap_mean_intervals(
        data,
        group_columns=["camera_id"],
        cluster_columns=["camera_id", "analysis_date"],
        contrast_column="rain_phase",
        contrast_values=("during", "dry"),
        n_bootstrap=100,
        random_state=4,
    )

    assert intervals.loc[0, "ci_low"] == pytest.approx(0.2)
    assert intervals.loc[0, "ci_high"] == pytest.approx(0.2)


def test_camera_metadata_requires_unique_ids_and_fallback_names():
    features = _features([])
    duplicated = _cameras("1", "1")
    with pytest.raises(ValueError, match="must be unique"):
        camera_sensitivity(features, duplicated)

    no_fallback = _cameras("1")
    no_fallback.loc[0, "location_en"] = "connect BMAcctv"
    with pytest.raises(ValueError, match="non-placeholder"):
        camera_sensitivity(features, no_fallback)
