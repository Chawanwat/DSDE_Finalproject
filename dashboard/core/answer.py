"""Plain-English sentences for the rain answer, built from the model tables (no Streamlit).

Every sentence that states a direction or a significance is computed here from the
rain_effect_fe output (data.load_rain_models), never hard-coded in a page. "Clear" means
p < 0.05 with a usable 95% CI; the headline uses SEs clustered by date (t with clusters - 1
degrees of freedom). Used by the Overview answer box and the Rain impact page.
"""
import math

import pandas as pd

ALPHA = 0.05
CLASS_LABELS = {"car": "cars", "motorcycle": "the motorcycle class", "bus": "buses",
                "truck": "trucks", "occupancy": "road cover"}

# Always shown next to the answer, whatever the direction
CAVEAT = ("The motorcycle class includes people seen without a vehicle (rider proxy). "
          "Vehicles per image is not speed. Two explanations cannot be separated: a real "
          "change in two-wheelers and pedestrians, or the detector seeing less in rain.")

GRID_NOTE = ("Rain comes from a ~10 km weather grid: in a check of rainy-labelled frames only "
             "about 1 in 4 showed a wet road, so a real effect would look smaller here than "
             "it is.")

COMPARED = ("Each camera is compared with itself at the same clock hour; the usual "
            "weekday/weekend pattern and each day's overall level are removed.")


def pct(v: float, digits: int = 1) -> str:
    """+1.2% / −3.4% (true minus sign); a value that rounds to zero is '0.0%'."""
    r = math.copysign(math.floor(abs(v) * 10 ** digits + 0.5) / 10 ** digits, v)  # half up
    if r == 0:
        return f"{0:.{digits}f}%"
    return f"{r:+.{digits}f}%".replace("-", "−")


def p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def has_ci(row) -> bool:
    return (row is not None and pd.notna(row["p_value"]) and pd.notna(row["ci_low"])
            and pd.notna(row["ci_high"]))


def is_clear(row) -> bool:
    """Estimate with a usable CI and p < 0.05."""
    return has_ci(row) and row["p_value"] < ALPHA


def phase_row(fx: pd.DataFrame | None, phase: str):
    """One phase row of a rain_effect_fe table (None when missing or not estimated)."""
    if fx is None or phase not in set(fx["phase"]):
        return None
    row = fx.set_index("phase").loc[phase]
    return None if pd.isna(row["pct"]) else row


def num(v: float, digits: int = 0) -> str:
    """pct with `digits`, but 1 decimal when |v| < 1 (so a bound never prints as '0%')."""
    return pct(v, max(digits, 1) if abs(v) < 1 else digits)


def ci_text(row, digits: int = 1) -> str:
    return f"95% CI {num(row['ci_low'], digits)} to {num(row['ci_high'], digits)}"


def _about(v: float) -> str:
    return pct(abs(v), 0 if abs(v) >= 1 else 1).lstrip("+")


# ---- Facts about the rain itself (from the features rows) ---------------------------
def _wet_hours(features: pd.DataFrame) -> pd.DataFrame:
    """Distinct camera × clock hours, with the hour (_h) and whether it is 'during'."""
    ch = (features.assign(_h=features["captured_at"].dt.floor("h"))
                  .drop_duplicates(["camera_id", "_h"]))
    return ch.assign(_wet=ch["rain_phase"].eq("during"))


def storms(features: pd.DataFrame) -> dict | None:
    """When the 'during' camera-hours fall. None when there is no rain.

    days: dates holding >= 10% of the rainy camera-hours (the storm days); share: their part
    of all rainy camera-hours; n_rain_dates / n_dates; first / last: the first and last date
    in the data; lo / hi: 10th-90th percentile hour;
    afternoon: median rainy hour >= 12; wet_share: for a rainy camera-hour, the mean share
    of cameras rainy in the same date and hour (how few dry cameras remain to compare with).
    """
    ch = _wet_hours(features)
    wet = ch[ch["_wet"]]
    if wet.empty:
        return None
    by_day = wet.groupby(wet["_h"].dt.tz_localize(None).dt.normalize()).size()
    days = by_day[by_day >= 0.1 * by_day.sum()].sort_index()
    hour = wet["_h"].dt.hour
    lo, hi = (int(v) for v in hour.quantile([0.1, 0.9]))
    same_hour = ch.groupby("_h")["_wet"].mean()
    dates = ch["_h"].dt.tz_localize(None).dt.normalize()
    return {"days": list(days.index), "share": float(days.sum() / by_day.sum()),
            "n_rain_dates": int(len(by_day)), "n_dates": int(dates.nunique()),
            "first": dates.min(), "last": dates.max(),
            "lo": lo, "hi": hi + 1, "afternoon": bool(hour.median() >= 12),
            "wet_share": float(wet["_h"].map(same_hour).mean())}


_NUMBER = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def _day_list(days) -> str:
    names = [f"{d:%a} {d.day}" for d in days]
    if not names:
        return ""
    text = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return f"{text} {days[-1]:%b}"


def rain_source_line(rain: dict) -> str:
    """'Rain: ...' caption naming the rain source in use."""
    src = rain.get("source")
    if src == "gauge":
        km = ""
        if rain.get("median_km") is not None:
            km = f", median {rain['median_km']:.2f} km"
            if rain.get("max_km") is not None:
                km += f", max {rain['max_km']:.2f} km"
            km += " from the camera"
        n = rain.get("n_gauges")
        return f"Rain: nearest BMA rain gauge{km}" + (f" ({n} gauges)." if n else ".")
    if src == "grid":
        return ("Rain: Open-Meteo ~10 km grid (gauge file not found; this is the older grid "
                "estimate).")
    return "Rain: mock values (random placeholders)."


def limits_line(st_: dict | None, rain: dict) -> str:
    """One short caption: when it rained, the 'during' threshold, the rain source."""
    if st_ is None:
        head = "Limits: no rain in this data."
    else:
        k = len(st_["days"])
        when = ("afternoon" if st_["afternoon"] else "day") + ("s" if k > 1 else "")
        span = "one week" if st_["n_dates"] == 7 else f"{st_['n_dates']} days"
        head = (f"Limits: {span}, {st_['share']:.0%} of rainy camera-hours in "
                f"{_NUMBER.get(k, k)} storm {when} ({_day_list(st_['days'])}); 'during' = "
                "≥ 0.5 mm in the hour.")
    src = rain.get("source")
    if src == "gauge":
        km = (f", median {rain['median_km']:.2f} km, max {rain['max_km']:.2f} km away"
              if rain.get("median_km") is not None and rain.get("max_km") is not None else "")
        tail = f"Rain: nearest BMA gauge{km}."
    else:
        tail = rain_source_line(rain)
    return f"{head} {tail}"


def _date_span(first, last) -> str:
    """'25–31 Aug 2026', or '28 Aug – 3 Sep 2026' across months."""
    if (first.year, first.month) == (last.year, last.month):
        return f"{first.day}–{last.day} {last:%b %Y}"
    return f"{first.day} {first:%b} – {last.day} {last:%b %Y}"


def scope_sentence(st_: dict | None) -> str | None:
    """Visible reminder that the answer is about this dataset: which week, when it rained."""
    if st_ is None:
        return None
    k = len(st_["days"])
    when = ("afternoon" if st_["afternoon"] else "day") + ("s" if k > 1 else "")
    span = "one week" if st_["n_dates"] == 7 else f"{st_['n_dates']} days"
    return (f"**In this dataset only:** {span} ({_date_span(st_['first'], st_['last'])}), with "
            f"{st_['share']:.0%} of the rainy camera-hours on {_NUMBER.get(k, k)} storm {when} "
            f"({_day_list(st_['days'])}). It describes this week, not rain in Bangkok in "
            "general.")


def rain_hours_text(st_: dict | None) -> str:
    """'rain fell mostly between 13:00 and 19:00' (or a neutral phrase without rain)."""
    if st_ is None:
        return "rain is rare in this data"
    return f"rain fell mostly between {st_['lo']:02d}:00 and {st_['hi']:02d}:00"


# ---- The answer ---------------------------------------------------------------------
def verdict(during) -> str:
    """Headline of the answer box, from the 'during' row (date-clustered)."""
    if not is_clear(during):
        return "Short answer: this week's data cannot tell"
    if during["pct"] < 0:
        return ("Short answer: not in vehicle counts. Cameras count fewer vehicles in rain, "
                "not more")
    return ("Short answer: cameras count more vehicles in rain (still images cannot show "
            "whether that is a jam)")


def _lead(rain: dict) -> str:
    return {"gauge": "In hours when the nearest rain gauge recorded rain",
            "grid": "In hours when the ~10 km weather grid showed rain"
            }.get(rain.get("source"), "In hours with mock rain")


def headline_sentence(during, rain: dict) -> str:
    """Sentence 1: the estimate (rain hours vs the same clock hours on other days)."""
    lead = _lead(rain)
    if is_clear(during):
        word = "fewer" if during["pct"] < 0 else "more"
        return (f"{lead}, cameras counted about **{_about(during['pct'])} {word}** vehicles "
                "per image than at the same clock hours on other days "
                f"({ci_text(during, 0)}).")
    if has_ci(during):
        return (f"{lead}, vehicles per image changed by **{pct(during['pct'])}** compared with "
                f"the same clock hours on other days ({ci_text(during, 0)}): the interval "
                "includes 0, so one week of data cannot tell this apart from no change.")
    return (f"{lead}, vehicles per image changed by **{pct(during['pct'])}** compared with the "
            "same clock hours on other days (too little rain data to give an interval).")


def within_hour_sentence(dh, during, st_: dict | None) -> str | None:
    """Sentence 2: the date_hour fit (cameras compared with each other in the same hour)."""
    if dh is None or not has_ci(dh):
        return None
    head = "Comparing cameras with each other in the same hour"
    vals = f"({num(dh['pct'])}, CI {num(dh['ci_low'])} to {num(dh['ci_high'])})"
    if is_clear(dh):
        if is_clear(during) and (dh["pct"] < 0) == (during["pct"] < 0):
            word = "drop" if dh["pct"] < 0 else "rise"
            return f"{head} also shows a {word} {vals}."
        return f"{head} shows a clear change {vals} that the main estimate does not match."
    text = f"{head} shows no clear difference {vals}"
    if st_ is not None and st_["wet_share"] >= 0.5:
        text += (f": about {st_['wet_share']:.0%} of cameras were wet at once, leaving few "
                 "dry ones to compare with")
    return text + "."


def _class_row(by_class: pd.DataFrame | None, outcome: str):
    if by_class is None or outcome not in set(by_class["outcome"]):
        return None
    row = by_class.set_index("outcome").loc[outcome]
    return None if pd.isna(row["pct"]) else row


def class_sentence(by_class: pd.DataFrame | None, during) -> str | None:
    """Vehicle classes + road cover, e.g. 'Largest drop in the motorcycle class (−17%, ...)'.

    Road cover (occupancy) is listed only when its row has a CI.
    """
    rows = {}
    for c in CLASS_LABELS:
        r = _class_row(by_class, c)
        if r is not None and (c != "occupancy" or has_ci(r)):
            rows[c] = r
    if not rows:
        return None
    clear = sorted((c for c in rows if is_clear(rows[c])), key=lambda c: -abs(rows[c]["pct"]))
    unclear = [c for c in rows if c not in clear]
    parts = []
    if clear and is_clear(during) and (rows[clear[0]]["pct"] < 0) == (during["pct"] < 0):
        top = rows[clear[0]]
        word = "drop" if top["pct"] < 0 else "rise"
        parts.append(f"Largest {word} in {CLASS_LABELS[clear[0]]} ({num(top['pct'])}, "
                     f"CI {num(top['ci_low'])} to {num(top['ci_high'])})")
        clear = clear[1:]
    if clear:
        parts.append(", ".join(f"{CLASS_LABELS[c]} {num(rows[c]['pct'])}" for c in clear))
    if unclear:
        items = [f"{CLASS_LABELS[c]} ({num(rows[c]['pct'])})" for c in unclear]
        listed = items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]
        parts.append(f"no clear change for {listed}")
    text = "; ".join(parts)
    return f"{text}." if text.startswith("Largest") else f"By vehicle class: {text}."


def tiles(during, by_class: pd.DataFrame | None) -> list[tuple[str, str, str]]:
    """(label, value, note) for the three numbers of the answer box, all computed."""
    out = []
    if has_ci(during):
        out.append(("All vehicles, during rain", num(during["pct"]),
                    f"95% CI {num(during['ci_low'])} to {num(during['ci_high'])}"))
    for c, name in (("motorcycle", "Motorcycle class"), ("car", "Cars")):
        r = _class_row(by_class, c)
        if r is not None and has_ci(r):
            out.append((name, num(r["pct"]),
                        "clear change" if is_clear(r) else "no clear change"))
    return out


def worse_sentence(by_class: pd.DataFrame | None, during) -> str | None:
    """Why fewer vehicles per image is not better traffic (only for a clear drop).

    The first half is computed (cars / road cover without a clear change); the second half
    names ways rain can slow traffic that still images cannot measure, and says so.
    """
    if not (is_clear(during) and during["pct"] < 0):
        return None
    car, cover = _class_row(by_class, "car"), _class_row(by_class, "occupancy")
    same = [name for name, r in (("the number of cars", car), ("the share of the road covered "
            "by vehicles", cover)) if r is not None and has_ci(r) and not is_clear(r)]
    lead = "**Fewer vehicles counted does not mean traffic is better.** "
    if same:
        verb = "show" if len(same) > 1 else "shows"
        lead += f"{' and '.join(same).capitalize()} {verb} no clear change, so roads stay "
        lead += "about as full of four-wheelers. "
    return (lead + "Rain can still make traffic worse in ways these images cannot measure: "
            "slower driving in poor visibility, flooded lanes, and riders sheltering at the "
            "roadside.")


# ---- Rain impact page lines -----------------------------------------------------------
_PHASE_NAMES = {"during": "During rain", "after": "After rain", "before": "Before rain"}


def phase_line(fx: pd.DataFrame | None, phase: str) -> str | None:
    """'During rain: −9.8% (95% CI ..., p = 0.017), clear.' (date-clustered table)."""
    row = phase_row(fx, phase)
    if row is None:
        return None
    if not has_ci(row):
        return f"{_PHASE_NAMES[phase]}: {pct(row['pct'])} (no interval: too little data)."
    verdict_ = "clear" if is_clear(row) else "no clear change"
    return (f"{_PHASE_NAMES[phase]}: {pct(row['pct'])} ({ci_text(row)}, "
            f"{p_text(row['p_value'])}), {verdict_}.")


def optimistic_line(fx: pd.DataFrame | None, cell: pd.DataFrame | None) -> str | None:
    """The cell × date clustering, mentioned once as optimistic. None when it adds nothing."""
    row, alt = phase_row(fx, "during"), phase_row(cell, "during")
    if row is None or alt is None or not has_ci(alt):
        return None
    if row["n_clusters"] == alt["n_clusters"]:
        return None
    return (f"Computing the uncertainty per rain area and day instead ({int(alt['n_clusters'])} "
            f"groups) gives a narrower interval for 'during' ({pct(alt['ci_low'])} to "
            f"{pct(alt['ci_high'])}), but that is optimistic: areas wet on the same afternoon "
            "are not independent.")


def before_sentence(fx: pd.DataFrame | None) -> str | None:
    """Placebo check: the 2 hours before rain should show no change."""
    row = phase_row(fx, "before")
    if row is None or not has_ci(row):
        return None
    if is_clear(row):
        return (f"Warning: in the 2 hours before rain the estimate is {pct(row['pct'])} "
                f"({ci_text(row)}), different from 0, although traffic cannot react to rain "
                "that has not started: read it as a sign of how uncertain the model still is.")
    return (f"Check passed: in the 2 hours before rain the estimate is {pct(row['pct'])} "
            f"({ci_text(row)}), no clear change, as expected because traffic cannot react to "
            "rain that has not started.")


def leans_line(st_: dict | None) -> str | None:
    """Pointer to the drop-each-date check (no number: it is computed in notebook 04)."""
    if st_ is None or len(st_["days"]) < 2:
        return None
    return (f"The estimate rests on {_NUMBER.get(len(st_['days']), len(st_['days']))} storm "
            f"days ({_day_list(st_['days'])}); notebook 04 shows it without each of them.")


def cameras_clear_line(sens: pd.DataFrame, signs: bool = False) -> str:
    """'6 of 100 cameras clearly different from 0 after correcting ... (q < 0.05)'.

    signs=True adds the direction of the clear cameras ('; all 6 are decreases').
    """
    n_est = int(sens["sensitivity_pct"].notna().sum())
    clear = sens.loc[sens["q_value"].lt(ALPHA), "sensitivity_pct"]
    k, sign = len(clear), ""
    if signs and k > 1 and clear.lt(0).all():
        sign = f"; all {k} are decreases"
    elif signs and k > 1 and clear.gt(0).all():
        sign = f"; all {k} are increases"
    elif signs and k == 1:
        sign = "; it is " + ("a decrease" if clear.iat[0] < 0 else "an increase")
    elif signs and k > 1:
        sign = f"; {int(clear.lt(0).sum())} decreases, {int(clear.gt(0).sum())} increases"
    return (f"{k} of {n_est} cameras clearly different from 0 after correcting for testing "
            f"{n_est} cameras (q < 0.05){sign}.")


# ---- Sentences about the filtered images (Overview charts) ---------------------------
_PLURAL = {"car": "cars", "motorcycle": "motorcycles", "bus": "buses", "truck": "trucks"}


def daytype_sentence(df: pd.DataFrame) -> str | None:
    """Weekend vs weekday level and busiest hour; None unless both day types are present."""
    if df.empty or df["is_weekend"].nunique() < 2:
        return None
    mean = df.groupby("is_weekend")["total"].mean()
    diff = (mean[True] / mean[False] - 1) * 100
    prof = df.groupby(["is_weekend", "hour"])["total"].mean()
    wd, we = int(prof[False].idxmax()), int(prof[True].idxmax())
    word = "fewer" if diff < 0 else "more"
    return (f"Weekend images average {_about(diff)} {word} vehicles than weekday images; the "
            f"busiest hour is {wd:02d}:00 on weekdays and {we:02d}:00 at the weekend.")


def mix_sentence(df: pd.DataFrame, cols: list[str]) -> str | None:
    """Vehicle classes ordered by their mean count per image in the filtered images."""
    if df.empty:
        return None
    mean = df[cols].mean().sort_values(ascending=False)
    listed = ", ".join(f"{_PLURAL.get(c, c)} {v:.1f}" for c, v in mean.items())
    return f"What YOLO counted, per image on average: {listed}."
