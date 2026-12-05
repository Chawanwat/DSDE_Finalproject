"""Rain sensitivity scores and phase-level comparisons."""
import numpy as np
import pandas as pd
from scipy import stats

from bkk_cctv.schemas import CAMERA_SENSITIVITY, DASHBOARD_FEATURES, check_columns

BASELINE_KEYS = ["camera_id", "hour", "is_weekend"]
RAIN_PHASES = ["dry", "before", "during", "after"]


def _analysis_features(features: pd.DataFrame) -> pd.DataFrame:
    check_columns(features, DASHBOARD_FEATURES, "traffic_features")
    out = features.copy()
    if out["camera_id"].isna().any():
        raise ValueError("traffic_features.camera_id cannot be null")
    out["camera_id"] = out["camera_id"].astype(str)
    if "in_analysis" in out:
        out = out.loc[out["in_analysis"].astype(bool)].copy()
    return out


def add_baseline_ratio(features: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with a positive dry baseline for the same camera, hour and weekend flag."""
    df = _analysis_features(features)
    dry = df.loc[df["rain_phase"].eq("dry")]
    baseline = (dry.groupby(BASELINE_KEYS, observed=True)["total"].mean()
                .rename("dry_baseline").reset_index())
    out = df.merge(baseline, on=BASELINE_KEYS, how="left", validate="many_to_one")
    out = out.loc[out["dry_baseline"].gt(0)].copy()
    out["baseline_ratio"] = out["total"] / out["dry_baseline"]
    return out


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
        adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
        q_values[sorted_positions] = np.minimum(adjusted, 1.0)
    return pd.Series(q_values, index=p_values.index, name="q_value")


def camera_sensitivity(features: pd.DataFrame, cameras: pd.DataFrame) -> pd.DataFrame:
    """Calculate per-camera rain sensitivity against matched dry baseline ratios.

    `cameras` must contain the camera metadata columns in CAMERA_SENSITIVITY. If
    available, its Thai `location` is used to replace missing or placeholder English names.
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

    ratios = add_baseline_ratio(features)
    rows = []
    for camera_id in cams["camera_id"]:
        camera_rows = ratios.loc[ratios["camera_id"].eq(camera_id)]
        rainy = camera_rows.loc[camera_rows["rain_phase"].eq("during"), "baseline_ratio"]
        dry = camera_rows.loc[camera_rows["rain_phase"].eq("dry"), "baseline_ratio"]
        score = ((rainy.mean() - dry.mean()) * 100
                 if len(rainy) and len(dry) else np.nan)
        p_value = (stats.ttest_ind(rainy, dry, equal_var=False).pvalue
                   if len(rainy) > 2 and len(dry) > 1 else np.nan)
        rows.append({
            "camera_id": camera_id,
            "n_rain": len(rainy),
            "n_dry": len(dry),
            "sensitivity_pct": score,
            "p_value": p_value,
        })

    scores = pd.DataFrame(rows, columns=[
        "camera_id", "n_rain", "n_dry", "sensitivity_pct", "p_value",
    ])
    scores["q_value"] = benjamini_hochberg(scores["p_value"])
    out = cams[["camera_id", "location_en", "latitude", "longitude"]].merge(
        scores, on="camera_id", how="left", validate="one_to_one",
    )
    out[["n_rain", "n_dry"]] = out[["n_rain", "n_dry"]].fillna(0).astype("int64")
    check_columns(out, CAMERA_SENSITIVITY, "camera_sensitivity")
    return out[CAMERA_SENSITIVITY + ["q_value"]]


def rain_phase_summary(features: pd.DataFrame) -> pd.DataFrame:
    """Summarize each rain phase as percent change from matched dry baselines."""
    ratios = add_baseline_ratio(features)
    summary = (ratios.groupby("rain_phase", observed=True)["baseline_ratio"]
               .agg(mean_ratio="mean", n_images="size")
               .reindex(RAIN_PHASES))
    summary["change_pct"] = (summary["mean_ratio"] - 1) * 100
    summary.index.name = "rain_phase"
    return summary.reset_index()


def cluster_bootstrap_mean_intervals(
    data: pd.DataFrame,
    group_columns: list[str],
    cluster_columns: list[str],
    *,
    value_column: str = "baseline_ratio",
    contrast_column: str | None = None,
    contrast_values: tuple[str, str] | None = None,
    n_bootstrap: int = 500,
    confidence_level: float = 0.95,
    random_state: int = 0,
) -> pd.DataFrame:
    """Return two-way cluster-bootstrap intervals for grouped means or contrasts.

    Cluster dimensions are resampled independently (pigeonhole bootstrap), which
    preserves repeated observations within each camera and calendar day.
    """
    if not group_columns or not cluster_columns:
        raise ValueError("group_columns and cluster_columns must not be empty")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if contrast_column is None and contrast_values is not None:
        raise ValueError("contrast_values require contrast_column")
    if contrast_column is not None:
        if contrast_column in group_columns:
            raise ValueError("contrast_column must not be in group_columns")
        if contrast_values is None or len(contrast_values) != 2:
            raise ValueError("contrast_values must contain the two levels to compare")

    required = list(dict.fromkeys([
        *group_columns,
        *cluster_columns,
        value_column,
        *([contrast_column] if contrast_column else []),
    ]))
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"bootstrap data is missing columns {missing}")

    sample = data[required].copy()
    sample[value_column] = pd.to_numeric(sample[value_column], errors="raise")
    sample = sample.dropna(subset=[value_column])
    output_columns = [*group_columns, "ci_low", "ci_high"]
    if sample.empty:
        return pd.DataFrame(columns=output_columns)
    if sample[[*group_columns, *cluster_columns,
               *([contrast_column] if contrast_column else [])]].isna().any().any():
        raise ValueError("bootstrap grouping and cluster columns cannot be null")

    cluster_indices = []
    cluster_sizes = []
    for index, column in enumerate(cluster_columns):
        codes, uniques = pd.factorize(sample[column], sort=False)
        cluster_key = f"_bootstrap_cluster_{index}"
        sample[cluster_key] = codes
        cluster_indices.append(cluster_key)
        cluster_sizes.append(len(uniques))

    aggregation_columns = [
        *group_columns,
        *([contrast_column] if contrast_column else []),
    ]
    aggregated = (sample.groupby(
        [*cluster_indices, *aggregation_columns], observed=True, dropna=False
    )[value_column].agg(["sum", "count"]).reset_index())

    rng = np.random.default_rng(random_state)
    samples: dict[tuple[object, ...], list[float]] = {}
    for _ in range(n_bootstrap):
        weights = np.ones(len(aggregated), dtype=np.int64)
        for column, size in zip(cluster_indices, cluster_sizes, strict=True):
            draws = rng.integers(0, size, size=size)
            multiplicity = np.bincount(draws, minlength=size)
            weights *= multiplicity[aggregated[column].to_numpy()]

        selected = aggregated.loc[weights > 0].copy()
        if selected.empty:
            continue
        selected["weighted_sum"] = selected["sum"].to_numpy() * weights[weights > 0]
        selected["weighted_count"] = selected["count"].to_numpy() * weights[weights > 0]
        means = selected.groupby(
            aggregation_columns, observed=True, dropna=False
        ).agg(
            weighted_sum=("weighted_sum", "sum"),
            weighted_count=("weighted_count", "sum"),
        )
        means["mean"] = means["weighted_sum"] / means["weighted_count"]

        if contrast_column is not None:
            contrast = means["mean"].unstack(contrast_column)
            first, second = contrast_values
            if first not in contrast or second not in contrast:
                continue
            effects = contrast[first] - contrast[second]
            rows = effects.items()
        else:
            rows = means["mean"].items()

        for key, value in rows:
            if pd.isna(value):
                continue
            key = key if isinstance(key, tuple) else (key,)
            samples.setdefault(key, []).append(float(value))

    alpha = (1 - confidence_level) / 2
    intervals = []
    for key, values in samples.items():
        low, high = np.quantile(values, [alpha, 1 - alpha])
        intervals.append({
            **dict(zip(group_columns, key, strict=True)),
            "ci_low": low,
            "ci_high": high,
        })
    return pd.DataFrame(intervals, columns=output_columns)
