"""Dashboard answer text (dashboard/core/answer.py): direction and significance come from data."""
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

COLS = ["pct", "ci_low", "ci_high", "p_value"]


@pytest.fixture
def answer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "dashboard"))
    return importlib.import_module("core.answer")


def _fx(during, before=(0.2, -1.8, 2.3, 0.79), after=(-6.2, -15.5, 4.2, 0.19), clusters=7):
    rows = [dict(zip(COLS, v, strict=True), phase=ph, n_clusters=clusters)
            for ph, v in (("before", before), ("during", during), ("after", after))]
    return pd.DataFrame(rows)


def _by_class(**vals):
    return pd.DataFrame([dict(zip(COLS, v, strict=True), outcome=o) for o, v in vals.items()])


GAUGE = {"source": "gauge", "median_km": 0.86, "max_km": 2.86, "n_gauges": 33}
DROP = (-9.8, -16.5, -2.6, 0.017)
STORMS = {"days": [pd.Timestamp("2026-08-29"), pd.Timestamp("2026-08-30"),
                   pd.Timestamp("2026-08-31")], "share": 0.97, "n_rain_dates": 5, "n_dates": 7,
          "first": pd.Timestamp("2026-08-25"), "last": pd.Timestamp("2026-08-31"),
          "lo": 13, "hi": 18, "afternoon": True, "wet_share": 0.71}


@pytest.mark.parametrize(("during", "start"), [
    (DROP, "Short answer: not in vehicle counts"),
    ((-0.5, -8.9, 8.6, 0.88), "Short answer: this week's data cannot tell"),
    ((8.0, 4.0, 12.0, 0.001), "Short answer: cameras count more vehicles in rain"),
    ((-3.0, np.nan, np.nan, np.nan), "Short answer: this week's data cannot tell"),
])
def test_verdict_follows_the_estimate(answer, during, start):
    assert answer.verdict(answer.phase_row(_fx(during), "during")).startswith(start)


def test_headline_and_within_hour_on_a_clear_drop(answer):
    row = answer.phase_row(_fx(DROP), "during")
    text = answer.headline_sentence(row, GAUGE)
    assert "nearest rain gauge" in text and "10% fewer" in text
    assert "95% CI −17% to −3%" in text and "p <" not in text
    dh = answer.phase_row(_fx((-2.3, -5.9, 1.4, 0.18)), "during")
    second = answer.within_hour_sentence(dh, row, STORMS)
    assert second.startswith("Comparing cameras with each other in the same hour shows no clear")
    assert "71% of cameras were wet" in second and "So the" not in second
    same = answer.phase_row(_fx((-5.0, -8.0, -2.0, 0.01)), "during")
    assert "also shows a drop" in answer.within_hour_sentence(same, row, STORMS)
    pos = answer.phase_row(_fx((8.0, 4.0, 12.0, 0.001)), "during")
    rise = answer.phase_row(_fx((5.0, 2.0, 8.0, 0.01)), "during")
    up = answer.within_hour_sentence(rise, pos, STORMS)
    assert "also shows a rise (+5%, CI +2% to +8%)" in up
    assert "does not match" in answer.within_hour_sentence(same, pos, STORMS)


def test_more_headline_and_near_zero_bound(answer):
    pos = answer.phase_row(_fx((8.0, 4.0, 12.0, 0.001)), "during")
    assert "about **8% more** vehicles" in answer.headline_sentence(pos, GAUGE)
    assert answer.verdict(pos).endswith("(still images cannot show whether that is a jam)")
    near = answer.phase_row(_fx((-4.3, -8.2, -0.4, 0.038)), "during")
    assert "(95% CI −8% to −0.4%)" in answer.headline_sentence(near, GAUGE)
    no_high = answer.phase_row(_fx((-4.3, -8.2, np.nan, 0.038)), "during")
    assert not answer.has_ci(no_high)


def test_unclear_estimate_and_grid_fallback(answer):
    row = answer.phase_row(_fx((-0.5, -8.9, 8.6, 0.88)), "during")
    text = answer.headline_sentence(row, {"source": "grid"})
    assert "~10 km" in text and "includes 0" in text and "fewer" not in text
    assert "gauge file not found" in answer.rain_source_line({"source": "grid"})


def test_class_sentence(answer):
    row = answer.phase_row(_fx(DROP), "during")
    bc = _by_class(car=(-4.6, -9.5, 0.5, 0.07), motorcycle=(-17.2, -26.3, -6.9, 0.008),
                   bus=(-0.2, -3.1, 2.8, 0.9), truck=(-5.3, -10.2, -0.2, 0.045),
                   occupancy=(-0.04, -6.1, 6.6, 0.98))
    text = answer.class_sentence(bc, row)
    assert text.startswith("Largest drop in the motorcycle class (−17%, CI −26% to −7%)")
    assert "trucks −5%" in text and "cars (−5%), buses (−0.2%) or road cover (0.0%)" in text
    no_ci = bc.copy()
    no_ci.loc[no_ci["outcome"].eq("occupancy"), ["ci_low", "p_value"]] = np.nan
    assert "road cover" not in answer.class_sentence(no_ci, row)
    allun = _by_class(car=(-1, -5, 3, 0.5), motorcycle=(2, -3, 7, 0.4), bus=(0, -1, 1, 0.9),
                      truck=(0.3, -2, 3, 0.8), occupancy=(-2.6, -9, 4, 0.4))
    assert answer.class_sentence(allun, row) == (
        "By vehicle class: no clear change for cars (−1%), the motorcycle class (+2%), "
        "buses (0.0%), trucks (+0.3%) or road cover (−3%).")
    pos = answer.phase_row(_fx((8.0, 4.0, 12.0, 0.001)), "during")
    opposite = _by_class(car=(6, 2, 10, 0.01), motorcycle=(-17, -26, -7, 0.008))
    assert answer.class_sentence(opposite, pos) == (
        "By vehicle class: the motorcycle class −17%, cars +6%.")


def test_pct_normalises_negative_zero(answer):
    assert answer.pct(-0.04) == "0.0%" and answer.pct(-1.25) == "−1.3%"
    assert answer.pct(-16.5, 0) == "−17%"  # half away from zero, not to even


def test_rain_impact_lines(answer):
    fx = _fx(DROP)
    cell = _fx((-9.8, -13.2, -6.3, 0.0001), clusters=231)
    assert answer.phase_line(fx, "during").endswith("p = 0.017), clear.")
    assert answer.phase_line(fx, "after").endswith("no clear change.")
    assert "optimistic" in answer.optimistic_line(fx, cell)
    assert answer.optimistic_line(fx, fx) is None  # same clustering: nothing to add
    assert answer.before_sentence(fx).startswith("Check passed: in the 2 hours before rain")
    bad = _fx(DROP, before=(3.0, 0.1, 5.9, 0.04))
    assert answer.before_sentence(bad).startswith("Warning")
    assert "three storm days (Sat 29, Sun 30 and Mon 31 Aug)" in answer.leans_line(STORMS)


def test_limits_and_source_lines(answer):
    text = answer.limits_line(STORMS, GAUGE)
    assert "three storm afternoons (Sat 29, Sun 30 and Mon 31 Aug)" in text
    assert "median 0.86 km, max 2.86 km" in text
    assert answer.rain_source_line(GAUGE).startswith("Rain: nearest BMA rain gauge, median 0.86")
    assert "mock" in answer.rain_source_line({"source": "mock"})
    assert answer.limits_line(None, GAUGE).startswith("Limits: no rain in this data. Rain: ")
    assert "not causal" not in text


def test_scope_sentence_names_the_week_and_the_storm_days(answer):
    text = answer.scope_sentence(STORMS)
    assert text.startswith("**In this dataset only:** one week (25–31 Aug 2026), with 97% of ")
    assert "three storm afternoons (Sat 29, Sun 30 and Mon 31 Aug)" in text
    assert answer.scope_sentence(None) is None  # no rain: nothing to say
    other = {**STORMS, "days": STORMS["days"][:1], "share": 0.6, "n_dates": 10,
             "afternoon": False, "last": pd.Timestamp("2026-09-03")}
    assert "10 days (25 Aug – 3 Sep 2026), with 60% of the rainy camera-hours on one storm day " \
           "(Sat 29 Aug)" in answer.scope_sentence(other)


def test_storms_from_features(answer):
    hours = ["2026-08-29 14:00", "2026-08-29 14:20", "2026-08-30 15:00", "2026-08-31 09:00",
             "2026-08-29 14:10"]
    f = pd.DataFrame({
        "camera_id": ["1", "1", "2", "1", "2"],
        "captured_at": pd.to_datetime(hours).tz_localize("Asia/Bangkok"),
        "rain_phase": ["during", "during", "during", "dry", "dry"]})
    st_ = answer.storms(f)
    assert st_["n_rain_dates"] == 2 and st_["n_dates"] == 3 and st_["afternoon"]
    assert (st_["first"], st_["last"]) == (pd.Timestamp("2026-08-29"), pd.Timestamp("2026-08-31"))
    assert st_["wet_share"] == pytest.approx((0.5 + 1.0) / 2)  # 29 Aug 14h: 1 of 2 wet
    assert answer.storms(f.assign(rain_phase="dry")) is None


def test_filtered_data_sentences(answer):
    df = pd.DataFrame({"is_weekend": [False, False, True, True], "hour": [8, 17, 8, 17],
                       "total": [10.0, 12.0, 6.0, 5.0], "car": [5, 6, 3, 2],
                       "motorcycle": [4, 5, 2, 2], "bus": [0, 0, 0, 0], "truck": [1, 1, 1, 1]})
    assert answer.daytype_sentence(df) == (
        "Weekend images average 50% fewer vehicles than weekday images; the busiest hour is "
        "17:00 on weekdays and 08:00 at the weekend.")
    assert answer.daytype_sentence(df[df["is_weekend"]]) is None
    assert answer.mix_sentence(df, ["car", "motorcycle", "bus", "truck"]).startswith(
        "What YOLO counted, per image on average: cars 4.0, motorcycles 3.2, trucks 1.0")


def test_worse_sentence_only_for_a_clear_drop_and_computed_from_classes(answer):
    drop = answer.phase_row(_fx(DROP), "during")
    bc = _by_class(car=(-4.6, -9.5, 0.5, 0.07), motorcycle=(-17.2, -26.3, -6.9, 0.008),
                   bus=(-0.2, -3.1, 2.8, 0.9), truck=(-5.3, -10.2, -0.2, 0.045),
                   occupancy=(0.05, -6.1, 6.6, 0.98))
    text = answer.worse_sentence(bc, drop)
    assert text.startswith("**Fewer vehicles counted does not mean traffic is better.** "
                           "The number of cars and the share of the road covered by vehicles "
                           "show no clear change")
    assert "cannot measure" in text
    # cars clearly down: the "roads stay as full" half must go, only road cover may stay
    cars_down = _by_class(car=(-8.0, -12.0, -4.0, 0.01), occupancy=(0.05, -6.1, 6.6, 0.98),
                          motorcycle=(-17.2, -26.3, -6.9, 0.008), bus=(-0.2, -3.1, 2.8, 0.9),
                          truck=(-5.3, -10.2, -0.2, 0.045))
    text = answer.worse_sentence(cars_down, drop)
    assert "number of cars" not in text and "covered by vehicles shows no clear" in text
    both = _by_class(car=(-8.0, -12.0, -4.0, 0.01), occupancy=(-9.0, -14.0, -4.0, 0.01),
                     motorcycle=(-17.2, -26.3, -6.9, 0.008), bus=(-0.2, -3.1, 2.8, 0.9),
                     truck=(-5.3, -10.2, -0.2, 0.045))
    assert "no clear change" not in answer.worse_sentence(both, drop)
    unclear = answer.phase_row(_fx((-0.5, -8.9, 8.5, 0.88)), "during")
    rise = answer.phase_row(_fx((8.8, 7.5, 10.1, 0.0001)), "during")
    assert answer.worse_sentence(bc, unclear) is None
    assert answer.worse_sentence(bc, rise) is None


def test_cameras_clear_line_counts_and_signs(answer):
    sens = pd.DataFrame({"sensitivity_pct": [-20.0, -15.0, 5.0, np.nan],
                         "q_value": [0.01, 0.02, 0.4, np.nan]})
    head = "2 of 3 cameras clearly different from 0 after correcting for testing 3 cameras"
    assert answer.cameras_clear_line(sens) == f"{head} (q < 0.05)."
    assert answer.cameras_clear_line(sens, signs=True) == f"{head} (q < 0.05); all 2 are decreases."
    mixed = sens.assign(sensitivity_pct=[-20.0, 15.0, 5.0, np.nan])
    assert answer.cameras_clear_line(mixed, signs=True).endswith("; 1 decreases, 1 increases.")
    one = sens.assign(q_value=[0.01, 0.4, 0.4, np.nan])
    assert answer.cameras_clear_line(one, signs=True).startswith("1 of 3 ")
    assert answer.cameras_clear_line(one, signs=True).endswith("; it is a decrease.")
    up = sens.assign(sensitivity_pct=[20.0, 15.0, 5.0, np.nan])
    assert answer.cameras_clear_line(up, signs=True).endswith("; all 2 are increases.")
    assert answer.cameras_clear_line(up.assign(q_value=[0.4, 0.01, 0.4, np.nan]),
                                     signs=True).endswith("; it is an increase.")
    none = sens.assign(q_value=[0.4, 0.4, 0.4, np.nan])
    assert answer.cameras_clear_line(none, signs=True) == answer.cameras_clear_line(none)
    assert answer.cameras_clear_line(sens.iloc[:0], signs=True).startswith("0 of 0 cameras")
