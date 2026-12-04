"""Data preparation after detection: coverage, analysis flags, slide figures.

Inputs : data/interim/quality.parquet, data/processed/detections.parquet
Outputs: data/interim/prep_flags.parquet   one row per usable image (same paths as detections)
         reports/data_prep/                coverage tables, short_camera_days.csv, summary.md
         reports/figures/03_data_funnel.png, 04_coverage_heatmap.png, 05_hourly_profile.png
                                           (+ a .csv with the plotted numbers next to each)

Flags (all bool). Only two of them remove images from the analysis:
  is_night           hour >= 19 or < 6 (team decision: detection is unreliable in the dark)
  hour_complete      the camera-hour has >= MIN_IMAGES_PER_HOUR usable images
  in_analysis        not is_night and hour_complete
The others are kept for transparency / sensitivity checks and do not remove rows:
  is_dusk            18:30-18:59, light falls and counts drop (see 05_hourly_profile.png)
  camera_low_quality camera has < MIN_CAMERA_USABLE share of usable images (frozen feeds)
  count_outlier      per-camera robust z-score of `total` > OUTLIER_Z

Run: python -m bkk_cctv.analysis.data_prep
"""
import numpy as np
import pandas as pd

from bkk_cctv.config import ROOT, load_config
from bkk_cctv.log import get_logger

log = get_logger("data_prep")

NIGHT_START, NIGHT_END = 19, 6          # night = hour >= 19 or hour < 6
DUSK_START = (18, 30)                   # 18:30-18:59
MIN_IMAGES_PER_HOUR = 4                 # of 6 expected (one image per 10 min)
MIN_CAMERA_USABLE = 0.90
OUTLIER_Z = 8.0
GAP_MIN = 20                            # a within-day gap longer than this is a real gap
TZ = "Asia/Bangkok"
SHORT_DAY_SHARE = 0.5                   # camera-day with < half the median in_analysis images
FLAG_COLS = ["is_night", "is_dusk", "hour_complete", "camera_low_quality",
             "count_outlier", "in_analysis"]
PREP_FLAGS = ["path", "camera_id", "captured_at", "slot", *FLAG_COLS]
REMOVAL_ORDER = [("unreadable", "~readable"), ("too_dark", "too_dark"),
                 ("too_blurry", "too_blurry"), ("frozen", "is_duplicate")]
ACCENT, GREY, LIGHT = "#2563eb", "#9ca3af", "#dbeafe"


# ---------------------------------------------------------------- flags
def local(ts: pd.Series) -> pd.Series:
    """Timestamps in Bangkok time: tz-aware input is converted, naive input is taken
    as Bangkok wall-clock time."""
    return ts.dt.tz_convert(TZ) if ts.dt.tz is not None else ts.dt.tz_localize(TZ)


def night_mask(ts: pd.Series) -> pd.Series:
    h = local(ts).dt.hour
    return (h >= NIGHT_START) | (h < NIGHT_END)


def dusk_mask(ts: pd.Series) -> pd.Series:
    ts = local(ts)
    return ts.dt.hour.eq(DUSK_START[0]) & (ts.dt.minute >= DUSK_START[1])


def hour_complete(usable: pd.DataFrame) -> pd.Series:
    """True when the image's camera-hour has >= MIN_IMAGES_PER_HOUR usable images.
    `usable` holds usable images only (camera_id, captured_at)."""
    key = local(usable["captured_at"]).dt.floor("h")
    n = usable.groupby([usable["camera_id"], key])["camera_id"].transform("size")
    return n >= MIN_IMAGES_PER_HOUR


def camera_usable_rate(quality: pd.DataFrame) -> pd.Series:
    return quality.groupby("camera_id")["is_usable"].mean()


def robust_z(values: pd.Series, groups: pd.Series) -> pd.Series:
    """(x - median) / (1.4826 * MAD) within each group; NaN where MAD is 0."""
    med = values.groupby(groups).transform("median")
    mad = (values - med).abs().groupby(groups).transform("median")
    return (values - med) / (1.4826 * mad.replace(0, np.nan))


def build_flags(quality: pd.DataFrame, detections: pd.DataFrame) -> pd.DataFrame:
    """One row per usable image with the PREP_FLAGS columns."""
    usable = quality.loc[quality["is_usable"], ["path", "camera_id", "captured_at"]]
    df = usable.merge(detections[["path", "total"]], on="path", how="left", validate="1:1")
    if df["total"].isna().any():
        raise ValueError(f"{int(df['total'].isna().sum())} usable images have no detection row")
    df = df.sort_values(["camera_id", "captured_at"]).reset_index(drop=True)
    df["slot"] = df["captured_at"].dt.floor("10min")
    df["is_night"] = night_mask(df["captured_at"])
    df["is_dusk"] = dusk_mask(df["captured_at"])
    df["hour_complete"] = hour_complete(df)
    rate = camera_usable_rate(quality)
    df["camera_low_quality"] = df["camera_id"].map(rate).lt(MIN_CAMERA_USABLE)
    df["count_outlier"] = robust_z(df["total"].astype(float), df["camera_id"]).gt(OUTLIER_Z)
    df["in_analysis"] = ~df["is_night"] & df["hour_complete"]
    df[FLAG_COLS] = df[FLAG_COLS].astype(bool)
    return df[PREP_FLAGS]


# ---------------------------------------------------------------- tables
def funnel(quality: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Images left after each step. Quality reasons are counted once each, in
    REMOVAL_ORDER (an unreadable image is not also counted as dark, a blurry
    frozen frame counts as blurry), so the removed counts add up exactly."""
    rows, left = [("raw images", "kept", len(quality), 0)], quality
    for reason, expr in REMOVAL_ORDER:
        bad = ~left["readable"] if expr == "~readable" else left[expr]
        left = left[~bad]
        rows.append((reason, "removed", len(left), int(bad.sum())))
    if len(left) != len(flags):
        raise ValueError(f"funnel: {len(left):,} images pass the quality rules but "
                         f"{len(flags):,} are usable; is_usable has a rule not in REMOVAL_ORDER")
    rows.append(("usable", "kept", len(flags), 0))
    day = flags[~flags["is_night"]]
    rows.append(("night (19:00-21:01)", "removed", len(day), int(flags["is_night"].sum())))
    keep = day[day["hour_complete"]]
    rows.append(("incomplete camera-hour", "removed", len(keep), len(day) - len(keep)))
    rows.append(("in analysis", "kept", int(flags["in_analysis"].sum()), 0))
    return pd.DataFrame(rows, columns=["step", "kind", "images_left", "removed"])


def within_day_gaps(quality: pd.DataFrame) -> pd.DataFrame:
    """Every within-day gap between consecutive images of a camera longer than GAP_MIN."""
    q = quality.sort_values(["camera_id", "captured_at"])
    t = local(q["captured_at"])
    prev = t.groupby([q["camera_id"], t.dt.date]).shift()
    g = pd.DataFrame({"camera_id": q["camera_id"], "start": prev, "end": t,
                      "minutes": (t - prev).dt.total_seconds() / 60})
    return g[g["minutes"] > GAP_MIN].reset_index(drop=True)


def in_outage(gaps: pd.DataFrame, outages: pd.DataFrame) -> pd.Series:
    """True when a gap overlaps a city-wide outage date-hour."""
    hit = pd.Series(False, index=gaps.index)
    for _, o in outages.iterrows():
        h0 = pd.Timestamp(f"{o['date']} {int(o['hour']):02d}:00", tz=TZ)
        hit |= (gaps["start"] < h0 + pd.Timedelta(hours=1)) & (gaps["end"] > h0)
    return hit


def coverage_by_camera(quality: pd.DataFrame) -> pd.DataFrame:
    """Per camera. n_blurry / n_frozen follow the funnel order (a blurry frozen frame
    counts as blurry only), so n_images - n_usable is split exactly."""
    q = quality.sort_values(["camera_id", "captured_at"])
    t = local(q["captured_at"])
    gap = q.groupby(["camera_id", t.dt.date])["captured_at"].diff().dt.total_seconds() / 60
    ok = q["readable"] & ~q["too_dark"]
    q = q.assign(gap=gap, blurry=ok & q["too_blurry"],
                 frozen=ok & ~q["too_blurry"] & q["is_duplicate"])
    out = q.groupby("camera_id").agg(
        n_images=("path", "size"), n_usable=("is_usable", "sum"),
        n_blurry=("blurry", "sum"), n_frozen=("frozen", "sum"),
        n_gaps_over_20min=("gap", lambda g: int((g > GAP_MIN).sum())),
        max_gap_min=("gap", "max"))
    out["usable_rate"] = (out["n_usable"] / out["n_images"]).round(3)
    out["max_gap_min"] = out["max_gap_min"].round(1)
    cols = ["n_images", "n_usable", "usable_rate", "n_blurry", "n_frozen",
            "n_gaps_over_20min", "max_gap_min"]
    return out[cols].reset_index().sort_values("usable_rate")


def camera_hour_coverage(quality: pd.DataFrame) -> pd.DataFrame:
    """Every camera x date x hour in the capture window (06-20 h), zeros included."""
    t = local(quality["captured_at"])
    q = quality.assign(date=t.dt.date, hour=t.dt.hour)
    q = q[q["hour"].between(NIGHT_END, 20)]  # 21:01 is a single last frame, not an hour
    grid = pd.MultiIndex.from_product(
        [sorted(q["camera_id"].unique()), sorted(q["date"].unique()), range(NIGHT_END, 21)],
        names=["camera_id", "date", "hour"])
    agg = q.groupby(["camera_id", "date", "hour"]).agg(
        n_images=("path", "size"), n_usable=("is_usable", "sum"))
    out = agg.reindex(grid, fill_value=0).reset_index()
    out["hour_complete"] = out["n_usable"] >= MIN_IMAGES_PER_HOUR
    return out


def short_camera_days(quality: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Camera-days with < SHORT_DAY_SHARE of the median number of in_analysis images.
    n_frozen follows the funnel order (a blurry frozen frame counts as blurry);
    frozen_from / frozen_to are the first and last frozen frame of the day (there may be
    several frozen stretches in between)."""
    q = quality.assign(date=local(quality["captured_at"]).dt.date)
    q["frozen"] = q["readable"] & ~q["too_dark"] & ~q["too_blurry"] & q["is_duplicate"]
    f = flags.assign(date=local(flags["captured_at"]).dt.date)
    kept = f[f["in_analysis"]].groupby(["camera_id", "date"]).size()
    grid = q.groupby(["camera_id", "date"]).agg(
        n_images=("path", "size"), n_frozen=("frozen", "sum"))
    grid["n_in_analysis"] = kept.reindex(grid.index, fill_value=0)
    fz = q[q["frozen"]].groupby(["camera_id", "date"])["captured_at"]
    grid["frozen_from"] = local(fz.min()).dt.strftime("%H:%M").reindex(grid.index)
    grid["frozen_to"] = local(fz.max()).dt.strftime("%H:%M").reindex(grid.index)
    limit = grid["n_in_analysis"].median() * SHORT_DAY_SHARE
    out = grid[grid["n_in_analysis"] < limit].reset_index()
    return out.fillna({"frozen_from": "-", "frozen_to": "-"}).sort_values("n_in_analysis")


def missing_hours(cov: pd.DataFrame, min_cameras_short: int = 50) -> pd.DataFrame:
    """Date-hours where most cameras have an incomplete hour (city-wide outages)."""
    short = cov[~cov["hour_complete"]].groupby(["date", "hour"]).size()
    return short[short >= min_cameras_short].rename("cameras_incomplete").reset_index()


def hourly_profile(detections: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    d = detections.merge(quality[["path", "brightness"]], on="path", how="left")
    t = local(d["captured_at"])
    tod = t.dt.hour * 60 + t.dt.minute // 10 * 10
    out = d.groupby(tod).agg(mean_vehicles=("total", "mean"),
                             mean_motorcycle=("motorcycle", "mean"),
                             mean_brightness=("brightness", "mean"), n_images=("path", "size"))
    out.index.name = "minute_of_day"
    out = out.reset_index()
    out.insert(0, "time", [f"{m // 60:02d}:{m % 60:02d}" for m in out["minute_of_day"]])
    return out.round(2)


# ---------------------------------------------------------------- figures
def _fig(height_in: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 20, "axes.labelsize": 16,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt, 1920 / 160, height_in  # 12 in x 160 dpi = 1920 px


def plot_funnel(f: pd.DataFrame, path) -> None:
    plt, w, h = _fig(6.75)
    fig, ax = plt.subplots(figsize=(w, h), dpi=160)
    kept = f["kind"].eq("kept")
    y = np.arange(len(f))[::-1]
    ax.barh(y[kept], f.loc[kept, "images_left"], color=ACCENT, height=0.65)
    ax.barh(y[~kept], f.loc[~kept, "removed"], color=GREY, height=0.65)
    top = f["images_left"].max()
    for yi, (_, r) in zip(y, f.iterrows(), strict=True):
        if r["kind"] == "kept":
            txt, x = f"{r['images_left']:,}", r["images_left"]
        else:
            txt, x = f"-{r['removed']:,}", r["removed"]
        ax.text(x + top * 0.01, yi, txt, va="center", fontsize=14)
    labels = [s if k == "kept" else f"  - {s.replace('_', ' ')}"
              for s, k in zip(f["step"], f["kind"], strict=True)]
    ax.set_yticks(y, labels)
    for t, k in zip(ax.get_yticklabels(), f["kind"], strict=True):
        t.set_fontweight("bold" if k == "kept" else "normal")
    ax.set_xlim(0, top * 1.12)
    ax.set_xlabel("Images")
    fig.suptitle("From raw CCTV images to the analysis set (25-31 Aug 2026, 100 cameras)",
                 x=0.01, ha="left", fontsize=20)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
    fig.text(0.01, 0.01, "Blue = images kept after the step, grey = images removed by it "
             "(each image counted once, in this order).", fontsize=12, color="#4b5563")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_coverage(cov: pd.DataFrame, path) -> None:
    plt, w, h = _fig(9)
    piv = cov.pivot_table(index="camera_id", columns=["date", "hour"], values="n_usable")
    piv = piv.loc[piv.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(w, h), dpi=160)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("cov", ["#ffffff", LIGHT, ACCENT])
    im = ax.imshow(piv.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=6,
                   interpolation="nearest")
    dates = piv.columns.get_level_values(0)
    starts = [i for i in range(len(dates)) if i == 0 or dates[i] != dates[i - 1]]
    for s in starts[1:]:
        ax.axvline(s - 0.5, color="#374151", lw=0.8)
    hours_per_day = len(piv.columns) // len(starts)
    ax.set_xticks([s + hours_per_day / 2 - 0.5 for s in starts],
                  [pd.Timestamp(dates[s]).strftime("%a %d %b") for s in starts])
    ax.set_yticks([])
    ax.set_ylabel("100 cameras (sorted by total usable images)")
    ax.set_xlabel("Date (each block = 06:00-20:59, one column per hour)")
    ax.set_title("Usable images per camera-hour (6 expected; white = none)", loc="left")
    outage = [i for i, (dt, hr) in enumerate(piv.columns)
              if str(dt) == "2026-08-27" and hr == NIGHT_END]
    if outage:
        ax.annotate("27 Aug 06:00-08:59: few images (all cameras),\n"
                    "almost none usable before 08:00",
                    xy=(outage[0] + 1, len(piv) * 0.5), xytext=(outage[0] + 4, len(piv) * 0.35),
                    fontsize=13, arrowprops={"arrowstyle": "->", "color": "#111827"},
                    bbox={"boxstyle": "round", "fc": "white", "ec": "#111827"})
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Usable images in the hour")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_profile(p: pd.DataFrame, path) -> None:
    plt, w, h = _fig(7.5)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(w, h), dpi=160, sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.3]})
    x = p["minute_of_day"] / 60
    for a in (ax, bx):
        a.axvspan(18.5, 19, color="#fde68a", alpha=0.6, lw=0)
        a.axvspan(19, x.max() + 1 / 6, color="#e5e7eb", alpha=0.8, lw=0)
    ax.plot(x, p["mean_vehicles"], color=ACCENT, lw=2.5, label="All vehicles")
    ax.plot(x, p["mean_motorcycle"], color=ACCENT, lw=1.8, ls="--", label="Motorcycles")
    ax.set_ylabel("Vehicles per image (mean)")
    ax.set_ylim(0, p["mean_vehicles"].max() * 1.15)
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.text(18.75, ax.get_ylim()[1] * 0.95, "dusk", ha="center", va="top", fontsize=13)
    ax.text(20, ax.get_ylim()[1] * 0.95, "night\n(excluded)", ha="center", va="top",
            fontsize=13)
    ax.set_title("Vehicles per image by time of day, all cameras and days "
                 "(10-minute slots)", loc="left")
    bx.plot(x, p["mean_brightness"], color="#374151", lw=2)
    bx.set_ylabel("Brightness\n(0-255)")
    bx.set_xlabel("Time of day (Asia/Bangkok)")
    bx.set_xticks(range(6, 22), [f"{h:02d}:00" for h in range(6, 22)], rotation=0,
                  fontsize=12)
    bx.set_xlim(6, x.max() + 1 / 6)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- summary
def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    def cell(v):
        return f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def write_summary(path, f, flags, cov_cam, cov_hour, outages, detections, gaps,
                  short_days) -> None:
    veh = ["car", "motorcycle", "bus", "truck"]
    day = detections[~night_mask(detections["captured_at"])]
    moto = day["motorcycle"].sum() / day[veh].sum().sum()
    low = cov_cam[cov_cam["usable_rate"] < MIN_CAMERA_USABLE]
    hit = in_outage(gaps, outages)
    other = gaps[~hit]
    other_max = f"{other['minutes'].max():.0f}" if len(other) else "0"
    n_cam_hours = len(cov_hour)
    inc = int((~cov_hour["hour_complete"]).sum())
    lines = [
        "# Data preparation summary", "",
        "Generated by `python -m bkk_cctv.analysis.data_prep` from `quality.parquet` and "
        "`detections.parquet`.", "",
        "## Funnel", "",
        "Quality reasons are counted once each, in this order: unreadable, too dark, "
        "too blurry, frozen (a blurry frozen frame counts as blurry).", "",
        md_table(f), "",
        "## Coverage", "",
        "- Images exist only from 06:00 to 21:01 each day (the 21:01 frame is the last of the "
        "day); about 630 images per camera are expected, each camera has "
        f"{cov_cam['n_images'].min()}-{cov_cam['n_images'].max()}.",
        f"- Within-day gaps longer than {GAP_MIN} min: {len(gaps)} in total (longest "
        f"{gaps['minutes'].max():.0f} min). {int(hit.sum())} of them fall in the city-wide "
        f"outage below; the other {len(other)} are at most {other_max} min.",
        "- Gaps count missing images only. A frozen feed still delivers an image every "
        "10 min, so frozen runs do not show up as gaps: see the short camera-days below.",
        f"- Camera-hours (06-20 h): {n_cam_hours:,}; with fewer than {MIN_IMAGES_PER_HOUR} "
        f"usable images: {inc:,} ({inc / n_cam_hours:.1%}).", "",
        "City-wide outages (date-hours where at least 50 of 100 cameras are incomplete):", "",
        md_table(outages) if len(outages) else "none", "",
        f"Cameras with less than {MIN_CAMERA_USABLE:.0%} usable images (mostly frozen feeds; "
        "flagged `camera_low_quality`, kept in the analysis):", "",
        md_table(low), "",
        f"Camera-days with less than {SHORT_DAY_SHARE:.0%} of the median number of "
        "`in_analysis` images. In each case the camera feed froze: the server kept "
        "returning one identical frame (same perceptual hash) for hours, saved every 10 min "
        "under a new timestamp. `frozen_from` / `frozen_to` are the first and last frozen "
        "frame of the day; some days have several frozen stretches in between. "
        "The frozen-frame check removed all of them, so no stale "
        "image was counted, but these cameras have no observation in that window "
        "(e.g. camera 150 on 27 Aug shows the previous evening's frame, with its on-screen "
        "clock at 26 Aug 19:41, all day). Daily or camera-day baselines should drop or "
        "down-weight these days.", "",
        md_table(short_days) if len(short_days) else "none", "",
        "## Flags in `data/interim/prep_flags.parquet`", "",
        "| flag | images | effect |", "|---|---|---|",
        f"| is_night (19:00-21:01) | {int(flags['is_night'].sum()):,} | excluded |",
        f"| not hour_complete (< {MIN_IMAGES_PER_HOUR} usable images in the camera-hour) | "
        f"{int((~flags['hour_complete']).sum()):,} (of which daytime "
        f"{int((~flags['hour_complete'] & ~flags['is_night']).sum()):,}) | excluded |",
        f"| is_dusk (18:30-18:59) | {int(flags['is_dusk'].sum()):,} | flag only |",
        f"| camera_low_quality | {int(flags['camera_low_quality'].sum()):,} | flag only |",
        f"| count_outlier (robust z > {OUTLIER_Z:g}) | {int(flags['count_outlier'].sum()):,} "
        "| flag only |",
        f"| **in_analysis** | **{int(flags['in_analysis'].sum()):,}** | kept |", "",
        "Why: night is excluded by team decision (rider and car recall drop in the dark). "
        "Incomplete hours are excluded so hourly means are not driven by one or two frames. "
        "Dusk, low-quality cameras and count outliers are only flagged: the top outliers are "
        "real rush-hour scenes, so removing them would bias the results down.", "",
        "## Caveats", "",
        "- Brightness starts to fall around 18:10 and counts follow (`05_hourly_profile.png`), "
        "steepest from 18:30 (`is_dusk`): part of the evening drop is detection, not "
        "traffic. Check rain results with and without `is_dusk` images.",
        f"- Motorcycles are {moto:.0%} of detected vehicles in daytime, far below the ~60% "
        "share quoted for Bangkok roads. Motorcycle recall was checked on 30 hand-counted "
        "images (0.83); car counts were not checked and include parked cars. Do not report "
        "absolute vehicle shares: compare each camera with its own baseline "
        "(same camera, hour, weekday/weekend).",
        "- Ground truth for the detector check was counted by one person.", "",
    ]
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------- main
def main() -> pd.DataFrame:
    cfg = load_config()
    p = cfg["paths"]
    quality = pd.read_parquet(p["interim"] / "quality.parquet")
    detections = pd.read_parquet(p["processed"] / "detections.parquet")
    flags = build_flags(quality, detections)
    flags.to_parquet(p["interim"] / "prep_flags.parquet", index=False)

    rep = ROOT / "reports" / "data_prep"
    figs = ROOT / "reports" / "figures"
    rep.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    f = funnel(quality, flags)
    cov_cam = coverage_by_camera(quality)
    cov_hour = camera_hour_coverage(quality)
    outages = missing_hours(cov_hour)
    gaps = within_day_gaps(quality)
    short_days = short_camera_days(quality, flags)
    short_days.to_csv(rep / "short_camera_days.csv", index=False)
    prof = hourly_profile(detections, quality)
    cov_cam.to_csv(rep / "coverage_by_camera.csv", index=False)
    cov_hour.to_csv(rep / "camera_hour_coverage.csv", index=False)
    f.to_csv(figs / "03_data_funnel.csv", index=False)
    cov_hour.to_csv(figs / "04_coverage_heatmap.csv", index=False)
    prof.to_csv(figs / "05_hourly_profile.csv", index=False)
    plot_funnel(f, figs / "03_data_funnel.png")
    plot_coverage(cov_hour, figs / "04_coverage_heatmap.png")
    plot_profile(prof, figs / "05_hourly_profile.png")
    write_summary(rep / "summary.md", f, flags, cov_cam, cov_hour, outages, detections,
                  gaps, short_days)
    log.info(f"prep_flags: {len(flags):,} rows, in_analysis {int(flags['in_analysis'].sum()):,}")
    log.info("\n" + f.to_string(index=False))
    return flags


if __name__ == "__main__":
    main()
