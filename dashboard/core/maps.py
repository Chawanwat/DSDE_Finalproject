"""Map building blocks: a few colour levels instead of a continuous scale.

Two scales, used by the Rain impact maps:

* TRAFFIC_LEVELS: vehicles in an hour as a ratio of the camera's normal (dry
  baseline, same hour and day type), for the "Traffic vs normal" map.
* SENS_LEVELS: rain sensitivity (% change in rain), for the camera and district maps.

Each point gets an integer code: 0 = the grey "no data" class, 1…n = the levels.
A stepped colour scale over the codes gives every class one flat colour and a
labelled colour bar, and works with plotly animation frames (one trace, no
per-class traces that come and go between frames).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

OUTLINE = "#475569"

# (upper bound, label, colour); the last bound is open-ended
TRAFFIC_LEVELS = [
    (0.85, "Below normal (< −15%)", "#93c5fd"),
    (1.15, "Normal (±15%)", "#cbd5e1"),
    (1.40, "Busier (+15 to +40%)", "#fdba74"),
    (np.inf, "Much busier (> +40%)", "#ea580c"),
]
TRAFFIC_NONE = ("No data / filtered out", "#f1f3f5")

SENS_LEVELS = [
    (-5, "Fewer in rain (< −5%)", "#60a5fa"),
    (5, "Little change (±5%)", "#cbd5e1"),
    (15, "+5 to +15%", "#fdba74"),
    (30, "+15 to +30%", "#f97316"),
    (np.inf, "More than +30%", "#b91c1c"),
]
SENS_NONE = ("Not significant (p ≥ 0.05)", "#e2e6ea")


def level_code(values, levels) -> np.ndarray:
    """0 for NaN, else 1…len(levels) by the levels' upper bounds (upper bound exclusive)."""
    v = np.asarray(values, dtype=float)
    edges = np.array([b for b, _, _ in levels[:-1]])
    code = np.searchsorted(edges, v, side="right") + 1
    return np.where(np.isnan(v), 0, code)


def level_color(code: int, levels, none) -> str:
    return none[1] if code == 0 else levels[code - 1][2]


def _scale(levels, none) -> tuple[list, dict]:
    """Stepped colour scale over codes 0…n and the matching colour bar."""
    colors = [none[1]] + [c for _, _, c in levels]
    labels = [none[0]] + [lab for _, lab, _ in levels]
    n = len(colors)
    scale = []
    for k, c in enumerate(colors):
        scale += [[k / n, c], [(k + 1) / n, c]]
    bar = dict(tickvals=list(range(n)), ticktext=labels, thickness=12, len=0.75,
               outlinewidth=0, title=dict(text=""))
    return scale, bar


def point_traces(df: pd.DataFrame, code, levels, none, text, size: int = 13,
                 none_size: int = 7, customdata=None) -> list:
    """Two Scattermap traces: a dark outline ring under a flat-coloured dot.

    Every camera has the same size (the "no data" class is smaller), so colour is
    the only thing to read. customdata (default camera_id) is for click-through.
    """
    code = np.asarray(code)
    sizes = np.where(code == 0, none_size, size)
    scale, bar = _scale(levels, none)
    n = len(levels)
    # A click selects a camera; keep every dot at full strength (no dimming of the rest)
    keep = dict(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    common = dict(lat=df["latitude"], lon=df["longitude"], mode="markers", **keep,
                  customdata=df["camera_id"] if customdata is None else customdata,
                  showlegend=False)
    ring = go.Scattermap(**common, marker=dict(size=sizes + 3, color=OUTLINE), hoverinfo="skip")
    dot = go.Scattermap(**common, text=text, hoverinfo="text",
                        marker=dict(size=sizes, color=code, cmin=-0.5, cmax=n + 0.5,
                                    colorscale=scale, showscale=True, colorbar=bar))
    return [ring, dot]


# ---- Road segments (the ±300 m of road each camera watches, from OpenStreetMap) ----
ROAD_NONE_COLOR = "#3b4658"   # no data / filtered out: a dim line on the dark basemap
ROAD_COLORS = ["#38bdf8", "#94a3b8", "#fbbf24", "#f97316"]  # TRAFFIC_LEVELS, tuned for dark


def _line_coords(segments: pd.DataFrame, cams, core: bool) -> tuple[list, list]:
    """lat / lon lists of the given cameras' road pieces, pieces separated by None."""
    lat, lon = [], []
    sub = segments[segments["camera_id"].isin(cams) & segments["core"].eq(core)]
    # 5 decimals (~1 m) is plenty for a drawn line and keeps the 16-frame figure ~10 % smaller
    for _, piece in sub.groupby(["camera_id", "part"], sort=False):
        lat += piece["latitude"].round(5).tolist() + [None]
        lon += piece["longitude"].round(5).tolist() + [None]
    return lat or [None], lon or [None]


def road_traces(segments: pd.DataFrame, cams: pd.DataFrame, code, text, customdata) -> list:
    """Line traces per traffic level, then a small camera marker per camera on top.

    Per level two traces (always all of them, so animation frames line up):
    the stretch the camera sees (solid) and the "nearest camera" extension up to
    where the next camera on the road takes over (faint). Thin lines, like roads.

    segments: camera_id, part, seq, latitude, longitude, core (data/reference/camera_roads.csv)
    cams: camera_id, latitude, longitude, in the same order as code / text / customdata
    """
    code = np.asarray(code)
    names = [TRAFFIC_NONE[0]] + [lab for _, lab, _ in TRAFFIC_LEVELS]
    colors = [ROAD_NONE_COLOR] + ROAD_COLORS
    traces = []
    for core in (False, True):  # extensions first, so the seen stretch is drawn on top
        for k, (name, color) in enumerate(zip(names, colors, strict=True)):
            lat, lon = _line_coords(segments, cams["camera_id"][code == k], core)
            traces.append(go.Scattermap(
                lat=lat, lon=lon, mode="lines", name=name, hoverinfo="skip",
                legendgroup=name, showlegend=core, legendrank=10 - k,
                opacity=0.6 if core else 0.28,  # see-through, the basemap road shows below
                line=dict(color=color, width=(2 if k == 0 else 4) if core else 3)))
    keep = dict(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    traces.append(go.Scattermap(
        lat=cams["latitude"], lon=cams["longitude"], mode="markers", showlegend=False,
        marker=dict(size=6, color="#f8fafc", opacity=0.95), text=text, hoverinfo="text",
        customdata=customdata, **keep))
    return traces


# ---- Animated dark map (one frame per hour) ----------------------------------------
_NOTE = dict(x=0.01, y=0.98, xref="paper", yref="paper", xanchor="left", yanchor="top",
             showarrow=False, bgcolor="rgba(15,23,42,0.85)", borderpad=6,
             font=dict(size=14, color="#f1f5f9"))


def hourly_map(traces_at, title_at, hours: list[int], start: int, lat: pd.Series,
               lon: pd.Series, height: int = 580, pad: float = 0.35) -> go.Figure:
    """Dark basemap with Play / Pause and an hour slider.

    traces_at(h) -> the traces for hour h (same number and order for every hour);
    title_at(h) -> the text of the box in the top-left corner.
    The view is fitted in the browser (map.fitbounds="locations", no center / zoom), so
    every camera is in view at any chart width (checked at 900 / 1280 / 1440 px); frames
    change only the traces and the note, so a user's zoom survives Play and the slider.
    map.bounds keeps panning / zooming inside the camera area ± pad degrees.
    """
    def note(h: int) -> dict:
        return dict(_NOTE, text=title_at(h))

    fig = go.Figure(
        data=traces_at(start),
        frames=[go.Frame(name=str(h), data=traces_at(h), layout=dict(annotations=[note(h)]))
                for h in hours])
    anim = dict(frame=dict(duration=900, redraw=True), transition=dict(duration=0),
                mode="immediate")
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=0, b=70),
        map=dict(style="carto-darkmatter", fitbounds="locations",
                 bounds=dict(west=lon.min() - pad, east=lon.max() + pad,
                             south=lat.min() - pad, north=lat.max() + pad)),
        legend=dict(orientation="h", y=1, yanchor="bottom", x=0),
        # zoom buttons in a column on the map's right edge, so they never cover the legend
        modebar=dict(orientation="v", bgcolor="rgba(15,23,42,0.7)", color="#94a3b8",
                     activecolor="#f8fafc"),
        annotations=[note(start)],
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.02, xanchor="left",
                          yanchor="top", showactive=False, pad=dict(t=8, r=8),
                          buttons=[dict(label="Play", method="animate",
                                        args=[None, dict(anim, fromcurrent=True)]),
                                   dict(label="Pause", method="animate",
                                        args=[[None], dict(anim, frame=dict(duration=0))])])],
        sliders=[dict(active=hours.index(start), x=0.14, len=0.86, y=-0.02, yanchor="top",
                      pad=dict(t=8), currentvalue=dict(visible=False),
                      steps=[dict(label=f"{h:02d}", method="animate", args=[[str(h)], anim])
                             for h in hours])])
    return fig
