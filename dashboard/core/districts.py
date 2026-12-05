"""Bangkok's 50 districts drawn as a hexagon tile map (one hexagon per district).

No boundary file is needed: each district has an approximate centre point, and the
hexagons are laid out on a grid as close as possible to those centres. The shape is
stylised (every district the same size), so it reads like a schematic, not a survey map.

Cameras are put in the district whose centre is nearest. This is an approximation:
for big districts next to small ones a camera near the edge can land in the wrong
one. Replace `assign_districts` with a point-in-polygon join if a boundary file is
added later.
"""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.maps import SENS_LEVELS, level_code, level_color

# code, English name, Thai name, zone, approx. centre (lat, lon)
DISTRICTS = [
    # Central
    ("PNK", "Phra Nakhon", "พระนคร", "Central", 13.757, 100.497),
    ("PPS", "Pom Prap", "ป้อมปราบศัตรูพ่าย", "Central", 13.752, 100.511),
    ("SPW", "Samphanthawong", "สัมพันธวงศ์", "Central", 13.738, 100.513),
    ("PTW", "Pathum Wan", "ปทุมวัน", "Central", 13.744, 100.533),
    ("BRK", "Bang Rak", "บางรัก", "Central", 13.727, 100.525),
    ("RTW", "Ratchathewi", "ราชเทวี", "Central", 13.760, 100.534),
    ("PYT", "Phaya Thai", "พญาไท", "Central", 13.780, 100.545),
    ("DST", "Dusit", "ดุสิต", "Central", 13.777, 100.513),
    ("HKW", "Huai Khwang", "ห้วยขวาง", "Central", 13.776, 100.579),
    ("DDG", "Din Daeng", "ดินแดง", "Central", 13.770, 100.555),
    # South
    ("STN", "Sathon", "สาทร", "South", 13.708, 100.526),
    ("BKL", "Bang Kho Laem", "บางคอแหลม", "South", 13.693, 100.503),
    ("YNW", "Yan Nawa", "ยานนาวา", "South", 13.687, 100.539),
    ("KTO", "Khlong Toei", "คลองเตย", "South", 13.708, 100.584),
    ("WTN", "Watthana", "วัฒนา", "South", 13.742, 100.586),
    ("PKN", "Phra Khanong", "พระโขนง", "South", 13.702, 100.601),
    ("BNA", "Bang Na", "บางนา", "South", 13.668, 100.604),
    ("PRW", "Prawet", "ประเวศ", "South", 13.717, 100.694),
    ("SNL", "Suan Luang", "สวนหลวง", "South", 13.730, 100.651),
    # North
    ("CTC", "Chatuchak", "จตุจักร", "North", 13.828, 100.560),
    ("BSE", "Bang Sue", "บางซื่อ", "North", 13.809, 100.537),
    ("LPR", "Lat Phrao", "ลาดพร้าว", "North", 13.803, 100.607),
    ("LKS", "Lak Si", "หลักสี่", "North", 13.887, 100.579),
    ("DMG", "Don Mueang", "ดอนเมือง", "North", 13.914, 100.590),
    ("SMI", "Sai Mai", "สายไหม", "North", 13.895, 100.646),
    ("BKN", "Bang Khen", "บางเขน", "North", 13.873, 100.596),
    # East
    ("BKM", "Bueng Kum", "บึงกุ่ม", "East", 13.785, 100.669),
    ("BKP", "Bang Kapi", "บางกะปิ", "East", 13.766, 100.648),
    ("WTL", "Wang Thonglang", "วังทองหลาง", "East", 13.765, 100.606),
    ("SPS", "Saphan Sung", "สะพานสูง", "East", 13.770, 100.684),
    ("KNY", "Khan Na Yao", "คันนายาว", "East", 13.827, 100.680),
    ("KSW", "Khlong Sam Wa", "คลองสามวา", "East", 13.860, 100.704),
    ("MBR", "Min Buri", "มีนบุรี", "East", 13.814, 100.748),
    ("NCK", "Nong Chok", "หนองจอก", "East", 13.855, 100.862),
    ("LKB", "Lat Krabang", "ลาดกระบัง", "East", 13.722, 100.759),
    # Thonburi north
    ("TBR", "Thon Buri", "ธนบุรี", "Thonburi N", 13.725, 100.486),
    ("KSN", "Khlong San", "คลองสาน", "Thonburi N", 13.730, 100.509),
    ("BYI", "Bangkok Yai", "บางกอกใหญ่", "Thonburi N", 13.723, 100.476),
    ("BNI", "Bangkok Noi", "บางกอกน้อย", "Thonburi N", 13.770, 100.468),
    ("BPL", "Bang Phlat", "บางพลัด", "Thonburi N", 13.794, 100.505),
    ("TLC", "Taling Chan", "ตลิ่งชัน", "Thonburi N", 13.777, 100.456),
    ("TWW", "Thawi Watthana", "ทวีวัฒนา", "Thonburi N", 13.773, 100.352),
    ("PSC", "Phasi Charoen", "ภาษีเจริญ", "Thonburi N", 13.715, 100.437),
    # Thonburi south
    ("CTG", "Chom Thong", "จอมทอง", "Thonburi S", 13.677, 100.484),
    ("RBN", "Rat Burana", "ราษฎร์บูรณะ", "Thonburi S", 13.682, 100.506),
    ("TKR", "Thung Khru", "ทุ่งครุ", "Thonburi S", 13.611, 100.509),
    ("BKT", "Bang Khun Thian", "บางขุนเทียน", "Thonburi S", 13.660, 100.435),
    ("BBN", "Bang Bon", "บางบอน", "Thonburi S", 13.659, 100.399),
    ("NKM", "Nong Khaem", "หนองแขม", "Thonburi S", 13.705, 100.349),
    ("BKE", "Bang Khae", "บางแค", "Thonburi S", 13.710, 100.404),
]
ZONES = ["Central", "North", "East", "South", "Thonburi N", "Thonburi S"]
MIN_CAMERAS = 3          # fewer cameras: the district is drawn grey ("not enough data")
FEW_CAMERAS = (f"1–{MIN_CAMERAS - 1} cameras (too few)", "#ffffff")
FEW_PATTERN = dict(shape="/", fgcolor="#94a3b8", size=6, solidity=0.2)  # hatched
NO_CAMERA = ("No camera", "#f6f7f9")
_CELL = 0.045            # hexagon width in degrees of longitude (sets the grid size)
_ROW = math.sqrt(3) / 2  # row spacing of a pointy-top hexagon grid (width = 1)

TABLE = pd.DataFrame(DISTRICTS, columns=["district", "name_en", "name_th", "zone",
                                         "lat", "lon"])


def _neighbours(c: int, r: int) -> list[tuple[int, int]]:
    """The 6 cells around (c, r) on an "odd rows shifted right" pointy-top grid."""
    d = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1)] if r % 2 \
        else [(1, 0), (-1, 0), (0, 1), (0, -1), (-1, 1), (-1, -1)]
    return [(c + dc, r + dr) for dc, dr in d]


def _layout() -> pd.DataFrame:
    """Grid position (x, y) of each district, as one solid block of hexagons.

    Districts nearest the city centre are placed first; each next one takes the
    free cell *touching the block* that is nearest its real position. So the map
    is one connected shape (no island tiles; small gaps can stay at the edges) and
    every district keeps roughly its compass direction.
    """
    t = TABLE.copy()
    lat0, lon0 = t["lat"].mean(), t["lon"].mean()
    k = math.cos(math.radians(lat0))
    gx = ((t["lon"] - lon0) * k / _CELL).to_numpy()         # target, in hex widths
    gy = ((t["lat"] - lat0) / _CELL).to_numpy()             # target, same units
    order = np.argsort(np.hypot(gx, gy), kind="stable")  # (0, 0) = mean of the centres
    taken: dict[tuple[int, int], int] = {}
    for i in order:
        if taken:
            cand = {n for cell in taken for n in _neighbours(*cell) if n not in taken}
        else:
            cand = {(round(gx[i]), round(gy[i] / _ROW))}

        def dist(cell, i=i):
            c, r = cell
            return (c + 0.5 * (r % 2) - gx[i]) ** 2 + (r * _ROW - gy[i]) ** 2
        taken[min(sorted(cand), key=dist)] = i
    pos = {i: (c + 0.5 * (r % 2), r * _ROW) for (c, r), i in taken.items()}
    t["x"] = [pos[i][0] for i in t.index]
    t["y"] = [pos[i][1] for i in t.index]
    return t


LAYOUT = _layout()


def assign_districts(cameras: pd.DataFrame) -> pd.DataFrame:
    """Add district / district_en / zone to the camera table (nearest district centre)."""
    k = math.cos(math.radians(TABLE["lat"].mean()))
    dlat = cameras["latitude"].to_numpy()[:, None] - TABLE["lat"].to_numpy()[None, :]
    dlon = (cameras["longitude"].to_numpy()[:, None] - TABLE["lon"].to_numpy()[None, :]) * k
    nearest = np.argmin(dlat ** 2 + dlon ** 2, axis=1)
    out = cameras.copy()
    out["district"] = TABLE["district"].to_numpy()[nearest]
    out["district_en"] = TABLE["name_en"].to_numpy()[nearest]
    out["zone"] = TABLE["zone"].to_numpy()[nearest]
    return out


def summarise(sens: pd.DataFrame, cameras: pd.DataFrame) -> pd.DataFrame:
    """One row per district (all 50): cameras, mean Δ %, share of cameras busier in rain."""
    s = sens if "district" in sens else sens.merge(cameras[["camera_id", "district"]],
                                                    on="camera_id", how="left")
    s = s.dropna(subset=["sensitivity_pct"])  # same cameras as zone_table (n_rain = 0 is NaN)
    g = s.groupby("district").agg(n_cams=("camera_id", "size"),
                                  mean_pct=("sensitivity_pct", "mean"),
                                  share_up=("sensitivity_pct", lambda v: (v > 0).mean()))
    out = LAYOUT.join(g, on="district")
    out["n_cams"] = out["n_cams"].fillna(0).astype(int)
    out.loc[out["n_cams"] < MIN_CAMERAS, ["mean_pct", "share_up"]] = np.nan
    return out


def _hexagon(x: float, y: float, r: float = 0.5 / math.cos(math.pi / 6) * 0.96):
    a = [math.pi / 6 + i * math.pi / 3 for i in range(7)]  # pointy top, closed ring
    return [x + r * math.cos(t) for t in a], [y + r * math.sin(t) for t in a]


def hex_map(summary: pd.DataFrame, ink: str, height: int = 560) -> go.Figure:
    """Hexagon tile map: each district coloured by the level of its mean Δ % (SENS_LEVELS).

    Districts with fewer than MIN_CAMERAS cameras are hatched ("not enough data"),
    districts with no camera are a flat very light grey.
    customdata = district code on the label trace, for click-through.
    """
    fig = go.Figure()
    codes = level_code(summary["mean_pct"], SENS_LEVELS)
    for row, code in zip(summary.itertuples(), codes, strict=True):
        xs, ys = _hexagon(row.x, row.y)
        few = code == 0 and row.n_cams > 0
        fill = (FEW_CAMERAS[1] if few else NO_CAMERA[1]) if code == 0 \
            else level_color(code, SENS_LEVELS, FEW_CAMERAS)
        fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", fillcolor=fill, mode="lines",
                                 line=dict(color="white", width=2), hoverinfo="skip",
                                 fillpattern=FEW_PATTERN if few else None, showlegend=False))

    hover = np.where(
        summary["mean_pct"].isna(),
        "<b>" + summary["name_en"] + "</b> · " + summary["name_th"] + "<br>" + summary["zone"]
        + "<br>" + summary["n_cams"].astype(str)
        + f" camera(s): not enough data (needs {MIN_CAMERAS})",
        "<b>" + summary["name_en"] + "</b> · " + summary["name_th"] + "<br>" + summary["zone"]
        + "<br>" + summary["n_cams"].astype(str) + " cameras · mean Δ "
        + summary["mean_pct"].map("{:+.1f}%".format) + "<br>"
        + (summary["share_up"] * 100).map("{:.0f}% of cameras with estimate > 0".format))
    dark = codes >= len(SENS_LEVELS) - 1  # the two strongest colours: white label
    fig.add_trace(go.Scatter(
        x=summary["x"], y=summary["y"], mode="markers+text", showlegend=False,
        text=summary["district"], customdata=summary["district"], hovertext=hover,
        hoverinfo="text",
        textfont=dict(size=11, color=np.where(dark, "white",
                                              np.where(summary["n_cams"] > 0, ink, "#9aa5b1"))),
        marker=dict(size=38, color="rgba(255,255,255,0.01)"),
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1))))
    # Legend: one square per level (the hexagons are shapes, not a colour axis)
    def swatch(label: str, color: str) -> go.Scatter:
        return go.Scatter(x=[None], y=[None], mode="markers", name=label,
                          marker=dict(size=12, symbol="square", color=color,
                                      line=dict(color="#cbd5e1", width=1)))

    for _, label, color in SENS_LEVELS:
        fig.add_trace(swatch(label, color))
    # "too few" is hatched (not a flat grey) so it cannot be mistaken for "Little change"
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", fill="toself", name=FEW_CAMERAS[0],
                             fillcolor=FEW_CAMERAS[1], fillpattern=FEW_PATTERN,
                             line=dict(color="#cbd5e1", width=1)))
    fig.add_trace(swatch(*NO_CAMERA))
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, font=dict(size=12)),
        xaxis=dict(visible=False, fixedrange=True),
        yaxis=dict(visible=False, fixedrange=True, scaleanchor="x"))
    return fig


def zone_table(sens: pd.DataFrame, cameras: pd.DataFrame) -> pd.DataFrame:
    """Per zone: cameras, mean Δ %, % of cameras busier in rain, t-test of camera means vs 0."""
    from scipy import stats

    s = sens if "zone" in sens else sens.merge(cameras[["camera_id", "zone"]],
                                                on="camera_id", how="left")
    rows = []
    for z in ZONES:
        v = s.loc[s["zone"].eq(z), "sensitivity_pct"].dropna()
        p = stats.ttest_1samp(v, 0).pvalue if len(v) >= MIN_CAMERAS else np.nan
        rows.append({"zone": z, "n_cams": len(v), "mean_pct": v.mean() if len(v) else np.nan,
                     "share_up": (v > 0).mean() * 100 if len(v) else np.nan, "p_value": p})
    return pd.DataFrame(rows)
