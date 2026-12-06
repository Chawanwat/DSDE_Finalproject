"""Rain vs traffic: pooled fixed-effects estimate and per-camera sensitivity (task 4).

Unit of analysis is the camera-hour (mean vehicles per usable image), built from the
`in_analysis` rows only. Cameras that share an identical hourly rain series (same Open-Meteo
grid cell, or same BMA rain gauge) form one "rain cell"; standard errors are clustered on
rain cell × date (or on date) because rain hits a whole cell on a given day at once.

Weekend hours have a different daily profile (no morning/evening commute peak), and most
rain camera-hours fall on the weekend (grid rain: Saturday 29 Aug had 828 "during" and 3 dry
camera-hours; gauge rain: 690 of 923 "during" camera-hours on Sat 29 / Sun 30 Aug), so a
model with one hourly profile for all days reads the quieter weekend shape as a rain effect.
Both estimators therefore remove an hour × weekend pattern (see `weekend_hour_dummies`).
"""
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import sparse, stats

from bkk_cctv.schemas import CAMERA_SENSITIVITY, DASHBOARD_FEATURES, check_columns

EFFECT_PHASES = ["before", "during", "after"]
CAMERA_HOUR_COLUMNS = ["camera_id", "date", "hour", "is_weekend", "rain_phase", "y",
                       "n_images", "cell"]
RAIN_EFFECT_COLUMNS = ["phase", "pct", "ci_low", "ci_high", "p_value",
                       "n_cells", "n_clusters", "n_camera_hours", "df"]
TIME_FE = {"date": "C(date_key)", "date_hour": "C(date_hour)"}
SENSITIVITY_EXTRA = ["ci_low", "ci_high"]  # returned after the CAMERA_SENSITIVITY columns
MIN_HOURS = 3  # camera needs >= 3 rain and >= 3 dry camera-hours for a sensitivity
PHASE_TERM = "C(rain_phase, Treatment('dry'))"
# one factor per observed camera×hour (same span as C(camera_id):C(hour), but patsy's coding
# of that interaction is rank-deficient when a camera is never seen at some hour)
FE_TERMS = "C(cam_hour) + C(date_key)"
BASE_TERMS = f"{PHASE_TERM} + {FE_TERMS}"


def _analysis_features(features: pd.DataFrame) -> pd.DataFrame:
    """Return the in_analysis rows with str camera_id; the flag is required."""
    check_columns(features, DASHBOARD_FEATURES, "traffic_features")
    if "in_analysis" not in features.columns:
        raise ValueError("traffic_features: missing column 'in_analysis' "
                         "(build it with analysis/build_features)")
    if features["camera_id"].isna().any():
        raise ValueError("traffic_features.camera_id cannot be null")
    out = features.loc[features["in_analysis"].astype(bool)].copy()
    out["camera_id"] = out["camera_id"].astype(str)
    return out


def rain_cells(features: pd.DataFrame) -> pd.Series:
    """Map camera_id -> rain cell id (int) for cameras sharing one hourly rain series.

    Two cameras share a cell when their rain_mm agrees on every hour both observe
    (hours missing for one camera are ignored) and at least one of those shared hours
    has rain_mm > 0; cameras that only overlap on dry hours stay in separate cells.
    Cell ids are numbered by the smallest camera_id in the cell, so they are deterministic.
    """
    df = _analysis_features(features)
    hourly = (df.assign(_hour=df["captured_at"].dt.floor("h"))
              .groupby(["camera_id", "_hour"])["rain_mm"].first().unstack())
    # most complete cameras first so each cell's representative series fills up early
    order = hourly.notna().sum(axis=1).sort_values(ascending=False, kind="stable").index
    reps: list[np.ndarray] = []
    members: list[list[str]] = []
    for camera_id in order:
        series = hourly.loc[camera_id].to_numpy(dtype=float)
        for i, rep in enumerate(reps):
            both = ~np.isnan(series) & ~np.isnan(rep)
            # agree on every shared hour, and at least one shared hour is rainy:
            # matching only on 0 mm hours says nothing about being the same cell
            if (both.any() and np.allclose(series[both], rep[both])
                    and (series[both] > 0).any()):
                reps[i] = np.where(np.isnan(rep), series, rep)
                members[i].append(camera_id)
                break
        else:
            reps.append(series.copy())
            members.append([camera_id])
    members.sort(key=min)
    mapping = {cam: cell for cell, cams in enumerate(members) for cam in cams}
    return pd.Series(mapping, name="cell", dtype="int64").rename_axis("camera_id").sort_index()


def camera_hour_table(features: pd.DataFrame) -> pd.DataFrame:
    """One row per camera × date × hour: mean total vehicles (y), image count, phase, cell.

    is_weekend is True for Saturday/Sunday of the (Bangkok local) date.
    """
    df = _analysis_features(features)
    if df.empty:
        return pd.DataFrame(columns=CAMERA_HOUR_COLUMNS)
    if df["hour"].isna().any():
        raise ValueError("traffic_features.hour cannot be null in in_analysis rows")
    df["hour"] = df["hour"].astype("int64")  # nullable Int8 etc. break patsy / groupby
    df["date"] = df["captured_at"].dt.tz_localize(None).dt.normalize()
    keys = ["camera_id", "date", "hour"]
    phases = df.groupby(keys)["rain_phase"].nunique()
    if phases.gt(1).any():
        raise ValueError("rain_phase must be constant within a camera-hour")
    out = (df.groupby(keys)
           .agg(rain_phase=("rain_phase", "first"), y=("total", "mean"),
                n_images=("total", "size"))
           .reset_index())
    out["cell"] = out["camera_id"].map(rain_cells(features)).astype("int64")
    out["is_weekend"] = out["date"].dt.day_of_week >= 5
    return out[CAMERA_HOUR_COLUMNS]


def _gram(exog: np.ndarray) -> np.ndarray:
    """X'X via a sparse product (fixed-effect designs are almost all zeros: fast)."""
    x = sparse.csc_matrix(exog)
    return (x.T @ x).toarray()


def _rank(gram: np.ndarray) -> int:
    """Column rank of X from its Gram matrix X'X (same rank, much smaller)."""
    return int(np.linalg.matrix_rank(gram, hermitian=True))


def _pinv_gram(gram: np.ndarray) -> np.ndarray:
    """Pseudo-inverse of X'X, cutting eigenvalues at the same tolerance as `_rank`."""
    values, vectors = np.linalg.eigh(gram)
    tol = values.max(initial=0.0) * gram.shape[0] * np.finfo(float).eps
    inv = np.zeros_like(values)
    big = values > tol
    inv[big] = 1 / values[big]
    return (vectors * inv) @ vectors.T


def _design(table: pd.DataFrame, terms: str) -> pd.DataFrame:
    """patsy design for `terms` without all-zero columns.

    An all-zero column (a factor level absent from `table`) carries no information and
    would make the rank check fail. With FE_TERMS there are none in practice; kept as a
    safety net.
    """
    x = patsy.dmatrix(terms, table, NA_action="raise", return_type="dataframe")
    return x.loc[:, x.ne(0).any()]


def _partialled_gram(base: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Gram matrix of `other`'s columns after projecting out the columns of `base`."""
    gram = _gram(np.hstack([base, other]))
    k = base.shape[1]
    bo = gram[:k, k:]
    return gram[k:, k:] - bo.T @ _pinv_gram(gram[:k, :k]) @ bo


def _independent(resid: np.ndarray, scale: np.ndarray) -> list[int]:
    """Columns kept going from last to first, each independent of base and those kept.

    `resid` is the partialled Gram matrix, `scale` the raw squared norms of the columns.
    """
    kept: list[int] = []
    for j in reversed(range(resid.shape[0])):
        left = resid[j, j]
        if kept:
            left -= resid[j, kept] @ np.linalg.solve(resid[np.ix_(kept, kept)], resid[kept, j])
        if left > 1e-8 * max(1.0, scale[j]):
            kept.append(j)
    return sorted(kept)


def _with_keys(table: pd.DataFrame) -> pd.DataFrame:
    """Add the fixed-effect keys date_key (YYYY-MM-DD) and cam_hour (camera_id|hour)."""
    return table.assign(
        date_key=pd.to_datetime(table["date"]).dt.strftime("%Y-%m-%d"),
        cam_hour=table["camera_id"].astype(str) + "|" + table["hour"].astype(int).astype(str),
    )


def weekend_hour_dummies(table: pd.DataFrame) -> pd.DataFrame:
    """Hour × weekend dummy columns `wk_hHH` (1.0 on weekend rows of hour HH), full rank.

    Candidates are the hours seen on a weekend date. A candidate is kept only if it is
    linearly independent of the camera×hour + date fixed effects and of the dummies already
    kept, going from the last hour to the first. This drops hours not seen on both a weekend
    and a weekday date for the same camera (the dummy is then a sum of camera×hour fixed
    effects) and, because the full set adds up to the weekend dates (already in the date
    fixed effects), the first hour as reference; when weekend dates have disjoint hours
    (e.g. Saturday 06-12 only, Sunday 13-18 only) each such group of dates loses its own
    first hour. The rain phases are deliberately NOT in this check: a dummy collinear with
    a phase must stay, so that the confounding makes the model fail (rank check in
    `rain_effect_fe`, explicit check in `weekend_hour_offset`) instead of the phase
    silently absorbing the weekend shape.
    Empty (no columns) when the data has no weekend or no weekday camera-hours.
    """
    weekend = table["is_weekend"].astype(bool)
    if weekend.all() or not weekend.any():
        return pd.DataFrame(index=table.index)
    hours = sorted(int(h) for h in table.loc[weekend, "hour"].unique())
    candidates = pd.DataFrame({f"wk_h{h:02d}": (weekend & table["hour"].eq(h)).astype(float)
                               for h in hours}, index=table.index)
    data = _with_keys(table)
    dummies = candidates.to_numpy()
    resid = _partialled_gram(_design(data, FE_TERMS).to_numpy(), dummies)
    return candidates.iloc[:, _independent(resid, (dummies ** 2).sum(axis=0))]


def _model_table(features: pd.DataFrame,
                 weekend: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Camera-hour table with log_y, the FE keys and the weekend-hour dummies (+ their names).

    weekend=False skips the dummies (date×hour fixed effects absorb them).

    Camera-hours with a null rain_phase or null y are dropped (both estimators use this).
    Raises ValueError when rows remain but none is dry (no reference phase).
    """
    table = camera_hour_table(features)
    table = table.loc[table["rain_phase"].notna() & table["y"].notna()].reset_index(drop=True)
    if table.empty:
        return table, []
    if not table["rain_phase"].eq("dry").any():
        raise ValueError("no dry camera-hours: the rain model needs a dry reference")
    table = _with_keys(table).assign(log_y=np.log1p(table["y"].astype(float)))
    # date×hour key; the first date of each hour shares one reference level, because the
    # camera×hour effects already carry each hour's level (else one collinearity per hour)
    first = table.groupby("hour")["date_key"].transform("min")
    table["date_hour"] = (table["date_key"] + "|" + table["hour"].astype(str)).where(
        table["date_key"].ne(first), "0000-ref")
    if not weekend:
        return table, []
    dummies = weekend_hour_dummies(table)
    return pd.concat([table, dummies], axis=1), dummies.columns.tolist()


def _pooled_design(table: pd.DataFrame, weekend_terms: list[str],
                   time_fe: str = "date") -> pd.DataFrame:
    """Pooled design: phase + camera×hour + time FE (+ hour×weekend), no all-zero columns."""
    terms = f"{PHASE_TERM} + C(cam_hour) + {TIME_FE[time_fe]}"
    return pd.concat([_design(table, terms), table[weekend_terms]], axis=1)


def _check_identified(exog: np.ndarray, n_clusters: int) -> None:
    """Raise ValueError unless the design has full column rank, n > k and >= 2 clusters."""
    n, k = exog.shape
    if n <= k:
        raise ValueError(f"pooled model is saturated: {n} camera-hours for {k} parameters")
    rank = _rank(_gram(exog))
    if rank < k:
        raise ValueError(f"pooled model is not identified: design rank {rank} < {k} columns "
                         "(e.g. a phase confounded with the time or hour×weekend effects)")
    if n_clusters < 2:
        raise ValueError(f"need at least 2 clusters for clustered SE, got {n_clusters}")


def rain_effect_fe(features: pd.DataFrame, cluster: str = "cell_date",
                   time_fe: str = "date") -> pd.DataFrame:
    """Pooled % change in mean vehicles per image in a camera-hour, per phase vs dry.

    OLS on camera-hours, default spec (time_fe="date"):
        log1p(y) ~ phase (dry = reference) + C(camera×hour) + C(date)
                   + sum_h wk_h  (hour × weekend dummies, one reference hour dropped)
    i.e. each camera has its own hourly profile, each date its own level, and weekend hours
    their own shape relative to weekdays. The wk_h terms are added only when the data has
    both weekend and weekday camera-hours (`weekend_hour_dummies`); otherwise the model is
    the same without them. Robustness spec time_fe="date_hour":
        log1p(y) ~ phase + C(camera×hour) + C(date×hour)
    so each camera-hour is compared only with other cameras in the same date and clock hour;
    the wk_h terms are not added (date×hour effects absorb them), and the phase is only
    identified where cameras differ in phase within a date-hour.

    Interpretation: the default spec compares rain hours with the same camera's same clock
    hour on other days (plus the citywide weekend shape), not with other cameras at the same
    moment (that is time_fe="date_hour"). Clustering by rain cell × date treats each
    cell-day as independent, which is optimistic when one storm covers the whole city:
    prefer cluster="date" for the headline when the rain comes from a few storms.

    Inference: cluster-robust SE by rain cell × date (default) or by date (cluster="date"),
    with statsmodels' small-sample factor G/(G-1) × (N-1)/(N-K) on the covariance, and CIs
    and p-values from a t distribution with G - 1 degrees of freedom (G = number of
    clusters; column `df`). pct = (exp(b) - 1) * 100 with a 95 % CI.

    Camera-hours with a null rain_phase or null y are dropped; all-zero columns (a factor
    level absent from the data) are dropped from the design. Raises ValueError when the
    design is rank-deficient or saturated (e.g. one date), has fewer than 2 clusters, or
    has no dry camera-hours. For a phase whose clustered SE is ~0 or that occurs in fewer
    than 2 clusters, pct is kept but ci_low, ci_high and p_value are NaN. That rule is only
    a floor: a phase seen in just a few clusters still gets an interval that is too narrow
    (grid rain, real week: each phase is in at least 54 of the 63 cell×date clusters).

    n_cells is per phase (rain cells with any camera-hour in that phase); n_clusters,
    n_camera_hours and df are model totals over ALL phases (dry included), repeated on each
    row.
    """
    if cluster not in ("cell_date", "date"):
        raise ValueError("cluster must be 'cell_date' or 'date'")
    if time_fe not in TIME_FE:
        raise ValueError("time_fe must be 'date' or 'date_hour'")
    table, weekend_terms = _model_table(features, weekend=time_fe == "date")
    if table.empty:
        raise ValueError("no in_analysis camera-hours to model")
    groups_key = (table["cell"].astype(str) + "|" + table["date_key"]
                  if cluster == "cell_date" else table["date_key"])
    groups = pd.factorize(groups_key)[0]
    n_clusters = int(len(np.unique(groups)))
    exog = _pooled_design(table, weekend_terms, time_fe)
    _check_identified(exog.to_numpy(), n_clusters)
    fit = sm.OLS(table["log_y"], exog).fit(cov_type="cluster", cov_kwds={"groups": groups})
    with np.errstate(invalid="ignore"):  # a ~0 variance can come out slightly negative
        bse = fit.bse
    df = n_clusters - 1
    t_crit = stats.t.ppf(0.975, df)

    rows = []
    for phase in EFFECT_PHASES:
        term = f"{PHASE_TERM}[T.{phase}]"
        in_phase = table["rain_phase"].eq(phase)
        pct = ci_low = ci_high = p_value = np.nan
        if term in fit.params.index:
            b, se = fit.params[term], bse[term]
            pct = (np.exp(b) - 1) * 100
            # a zero SE or a phase seen in a single cluster gives no usable inference
            if se > 1e-10 and len(np.unique(groups[in_phase.to_numpy()])) >= 2:
                ci_low, ci_high = ((np.exp(b + sign * t_crit * se) - 1) * 100
                                   for sign in (-1, 1))
                p_value = float(2 * stats.t.sf(abs(b / se), df))
        rows.append({
            "phase": phase, "pct": pct, "ci_low": ci_low, "ci_high": ci_high,
            "p_value": p_value,
            "n_cells": int(table.loc[in_phase, "cell"].nunique()),
            "n_clusters": n_clusters,
            "n_camera_hours": int(len(table)),
            "df": df,
        })
    return pd.DataFrame(rows, columns=RAIN_EFFECT_COLUMNS)


def weekend_hour_offset(table: pd.DataFrame, weekend_terms: list[str]) -> pd.Series:
    """Citywide hour × weekend effect (log scale) per row, from the pooled model.

    0 on weekday rows and on the reference hour; 0 everywhere when there are no terms.
    The wk_h coefficients are computed by partialling out the phase + camera×hour + date
    design (Frisch-Waugh), so they do not depend on how a pseudo-inverse treats other,
    unidentified parameters. Raises ValueError when the wk_h columns are not independent
    of that design, i.e. the weekend shape is confounded with a rain phase.
    """
    if not weekend_terms:
        return pd.Series(0.0, index=table.index)
    base = _design(table, BASE_TERMS).to_numpy()
    dummies = table[weekend_terms].to_numpy()
    y = table[["log_y"]].to_numpy()
    resid = _partialled_gram(base, np.hstack([dummies, y]))
    m = len(weekend_terms)
    if len(_independent(resid[:m, :m], (dummies ** 2).sum(axis=0))) < m:
        raise ValueError("hour × weekend shape is confounded with a rain phase "
                         "(e.g. rain only at some weekend hours): cannot remove it")
    params = np.linalg.solve(resid[:m, :m], resid[:m, m])
    return pd.Series(dummies @ params, index=table.index)


def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    """Return BH-adjusted q-values, preserving index and NaNs."""
    values = pd.to_numeric(p_values, errors="raise").to_numpy(dtype=float)
    if np.isinf(values).any() or ((values < 0) | (values > 1)).any():
        raise ValueError("p_values must be between 0 and 1, or NaN")

    valid_positions = np.flatnonzero(~np.isnan(values))
    q_values = np.full(values.shape, np.nan, dtype=float)
    if len(valid_positions):
        order = np.argsort(values[valid_positions], kind="stable")
        sorted_positions = valid_positions[order]
        ranked = values[sorted_positions]
        # p * (n / rank), not p * n / rank: the factor is exactly 1.0 for the largest p, so
        # rounding can never give q < p
        adjusted = ranked * (len(ranked) / np.arange(1, len(ranked) + 1))
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
        q_values[sorted_positions] = np.minimum(adjusted, 1.0)
    return pd.Series(q_values, index=p_values.index, name="q_value")


def _camera_fit(rows: pd.DataFrame) -> dict:
    """HC3 fit of log_y_adj ~ is_during + C(hour) + C(date) for one camera's camera-hours."""
    n_rain = int(rows["is_during"].sum())
    n_dry = int(len(rows) - n_rain)
    out = {"n_rain": n_rain, "n_dry": n_dry, "sensitivity_pct": np.nan,
           "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    if n_rain < MIN_HOURS or n_dry < MIN_HOURS:
        return out
    model = smf.ols("log_y_adj ~ is_during + C(hour) + C(date_key)", data=rows)
    exog = model.exog
    if np.linalg.matrix_rank(exog) < exog.shape[1] or exog.shape[0] <= exog.shape[1]:
        return out
    fit = model.fit(cov_type="HC3", use_t=True)
    term = "is_during"
    b, se, p_value = fit.params[term], fit.bse[term], fit.pvalues[term]
    if not (np.isfinite(b) and np.isfinite(se) and np.isfinite(p_value)):
        return out
    low, high = fit.conf_int().loc[term]
    out.update(sensitivity_pct=(np.exp(b) - 1) * 100, p_value=float(p_value),
               ci_low=(np.exp(low) - 1) * 100, ci_high=(np.exp(high) - 1) * 100)
    return out


def camera_sensitivity(features: pd.DataFrame, cameras: pd.DataFrame) -> pd.DataFrame:
    """Per-camera % change in mean vehicles per image in a camera-hour, rain vs dry.

    Exploratory.

    The citywide hour × weekend shape is first estimated with the pooled model of
    `rain_effect_fe` (all cameras, all phases) and subtracted from log1p(y) (an offset:
    one camera has too few camera-hours for 12 extra parameters). Then for each camera,
    on its dry and during camera-hours: log_y_adj ~ is_during + C(hour) + C(date), HC3 SE.
    Without both weekend and weekday data there is no offset. The offset is treated as
    known: HC3 at this size (grid rain: ~21 parameters on ~55 rows) is conservative (about
    2.5 % false positives at the 0.05 level in a null simulation on the grid-rain design,
    600 camera fits), so few significant cameras partly reflects low power; the estimates
    share the offset's error, so they are positively correlated and q_value is indicative
    only.
    Camera-hours with null rain_phase or y are dropped; raises ValueError when there are
    camera-hours but none is dry, or when the weekend shape is confounded with a rain
    phase (`weekend_hour_offset`). A camera gets NaN when it has < 3 rain or < 3 dry
    camera-hours or its design is rank-deficient. q_value is BH over cameras with a
    p-value; ci_low/ci_high are the 95 % CI of sensitivity_pct. Left-merged onto all
    cameras (one row each).

    `cameras` must contain camera_id, location_en, latitude, longitude. If available,
    its Thai `location` replaces missing or placeholder English names.
    """
    check_columns(cameras, ["camera_id", "location_en", "latitude", "longitude"], "cameras")
    cams = cameras.copy()
    if cams["camera_id"].isna().any():
        raise ValueError("cameras.camera_id cannot be null")
    cams["camera_id"] = cams["camera_id"].astype(str)
    if cams["camera_id"].duplicated().any():
        raise ValueError("cameras.camera_id must be unique")
    bad_name = cams["location_en"].isna() | cams["location_en"].eq("connect BMAcctv")
    if bad_name.any() and "location" in cams:
        cams.loc[bad_name, "location_en"] = cams.loc[bad_name, "location"]
    if cams["location_en"].isna().any() or cams["location_en"].eq("connect BMAcctv").any():
        raise ValueError("cameras.location_en must be populated with a non-placeholder name")

    table, weekend_terms = _model_table(features)
    if not table.empty:
        table["log_y_adj"] = table["log_y"] - weekend_hour_offset(table, weekend_terms)
    keep = table["rain_phase"].isin(["dry", "during"]) & table["camera_id"].isin(cams["camera_id"])
    table = table.loc[keep].assign(
        is_during=lambda t: t["rain_phase"].eq("during").astype(float))
    score_columns = ["camera_id", "n_rain", "n_dry", "sensitivity_pct", "p_value",
                     "ci_low", "ci_high"]
    rows = [{"camera_id": cam, **_camera_fit(group)}
            for cam, group in table.groupby("camera_id", sort=True)]
    scores = pd.DataFrame(rows, columns=score_columns)
    scores["q_value"] = benjamini_hochberg(scores["p_value"].astype(float))

    out = cams[["camera_id", "location_en", "latitude", "longitude"]].merge(
        scores, on="camera_id", how="left", validate="one_to_one",
    )
    out[["n_rain", "n_dry"]] = out[["n_rain", "n_dry"]].fillna(0).astype("int64")
    for column in ["sensitivity_pct", "p_value", "q_value", "ci_low", "ci_high"]:
        out[column] = out[column].astype(float)
    check_columns(out, CAMERA_SENSITIVITY, "camera_sensitivity")
    return out[CAMERA_SENSITIVITY + SENSITIVITY_EXTRA]
