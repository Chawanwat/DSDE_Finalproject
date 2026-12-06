"""Draws reports/figures/01_architecture.png: how the project's components connect.

Run from the project root (matplotlib only, no data files needed):
    docker compose run --rm --no-deps detect python reports/figures/01_architecture.py

The numbers written in the boxes are copied from docs/METHODS.md and
reports/figures/03_data_funnel.csv; change them here when those change.
The script exits with an error when a text does not fit inside its box.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

W, H = 1920, 1080                      # pixels (figure is 19.2 x 10.8 in at 100 dpi)
OUT = Path(__file__).with_name("01_architecture.png")

INK, MUTED = "#0f172a", "#475569"
BLUE, BLUE_BG, BLUE_BOX = "#2563eb", "#eff6ff", "#dbeafe"       # component 1 (dashboard accent)
TEAL, TEAL_BG, TEAL_BOX = "#0f766e", "#f0fdfa", "#ccfbf1"       # required task: scraping
PURPLE, PURPLE_BG = "#6d28d9", "#f5f3ff"                        # component 2
ORANGE, ORANGE_BG = "#c2410c", "#fff7ed"                        # component 3
GREEN, GREEN_BG = "#15803d", "#f0fdf4"                          # component 4
GREY_BG, GREY_EDGE = "#f1f5f9", "#94a3b8"

fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
fitted = []                            # (text artist, (x0, y0, x1, y1)) pairs checked at the end


def box(x, y, w, h, face, edge, lw=1.6, radius=12, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=face, edgecolor=edge, linewidth=lw, zorder=z))
    return (x, y, x + w, y + h)


def text(x, y, s, size=11.5, color=INK, weight="normal", ha="center", va="center", inside=None,
         style="normal", z=5):
    t = ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
                fontstyle=style, linespacing=1.3, zorder=z)
    if inside is not None:
        fitted.append((t, inside))
    return t


MAIN, SIDE = 3.4, 1.8                   # line widths: main path / supporting connections


def arrow(points, color=MUTED, lw=SIDE, z=3, dashed=False):
    """Polyline through the points with an arrowhead at the last one."""
    xs, ys = zip(*points[:-1], strict=True)
    if len(points) > 2:
        ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round",
                solid_joinstyle="round", zorder=z, linestyle="--" if dashed else "-")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                 mutation_scale=13 + 3 * lw, color=color, linewidth=lw,
                                 shrinkA=0, shrinkB=0, zorder=z))


def stage(x, y, w, h, title, what, file_line, count, edge=BLUE, face=BLUE_BOX):
    b = box(x, y, w, h, "white", edge)
    cx = x + w / 2
    text(cx, y + h - 36, title, 15, edge, "bold", va="baseline", inside=b)
    text(cx, y + h - 102, what, 12.5, INK, inside=b)
    chip = box(x + 7, y + 48, w - 14, 54, face, face, lw=0, radius=8, z=2)
    text(cx, y + 70, file_line, 12, INK, "bold", va="baseline", inside=chip)
    text(cx, y + 24, count, 12, MUTED, inside=b)
    return b


# ---- title --------------------------------------------------------------------------------
text(20, 1046, "How the components connect", 27, INK, "bold", ha="left")
text(20, 1004, "Batch pipeline: each stage writes one Parquet table that later stages read; the "
     "notebook and the dashboard read the final tables.", 14, MUTED, ha="left")

# ---- component 1: data engineering ----------------------------------------------------------
P1 = box(240, 650, 1135, 322, BLUE_BG, BLUE, lw=2)
text(256, 950, "COMPONENT 1 · DATA ENGINEERING", 13.5, BLUE, "bold", ha="left", inside=P1)

SY, SH = 668, 258
stages = [
    (255, 172, "1  Ingest", "download;\ncamera and time\nfrom file names",
     "manifest", "61,319 images"),
    (461, 172, "2  Clean", "quality checks:\nblurred frames,\nfrozen feeds",
     "quality", "60,168 usable"),
    (667, 190, "3  Detect", "YOLO26s counts\ncars, motorcycles,\nbuses, trucks",
     "detections", "60,168 images"),
    (891, 190, "4  Data prep", "flag night images\nand incomplete\ncamera-hours",
     "prep_flags", "51,398 images kept"),
    (1115, 245, "5  Build features", "join counts + rain\n+ holidays + flags;\nrain phase "
     "per image", "traffic_features_gauge", "+ a grid-rain table"),
]
mid = SY + SH / 2
for i, (x, w, title, what, file_line, count) in enumerate(stages):
    stage(x, SY, w, SH, title, what, file_line, count)
    if i:
        prev_x, prev_w = stages[i - 1][0], stages[i - 1][1]
        arrow([(prev_x + prev_w, mid), (x, mid)], BLUE, MAIN)

SRC = box(20, 700, 205, 194, GREY_BG, GREY_EDGE)
text(122.5, 862, "CCTV images", 13.5, INK, "bold", inside=SRC)
for k, line in enumerate(["course Google Drive", "61,319 images", "100 BMA cameras",
                          "25–31 Aug 2026"]):
    text(122.5, 816 - 22 * k, line, 12, INK, va="baseline", inside=SRC)
text(122.5, 720, "+ cctv_info.csv", 11.5, MUTED, inside=SRC)
arrow([(225, mid), (255, mid)], BLUE, MAIN)

# ---- required task: scraping --------------------------------------------------------------------
P2 = box(240, 108, 1135, 502, TEAL_BG, TEAL, lw=2)
text(256, 588, "REQUIRED TASK · ADDITIONAL DATA (4 SOURCES)", 13.5, TEAL, "bold", ha="left",
     inside=P2)
text(1290, 588, "camera positions come from cctv_info.csv", 12, MUTED, ha="right", inside=P2)

rows = [  # y, source title, source how, module, module what, file title, file what, main?
    (462, "BMA rain gauges", "weather.bangkok.go.th\nweb form, no API",
     "bma_rain.py", "5-min readings, 46 gauges;\nnearest working gauge",
     "weather_gauge.parquet — main rain source",
     "hourly rain at each camera's nearest working gauge\n"
     "33 gauges used, median 0.86 km from the camera",
     True),
    (350, "Open-Meteo", "historical\nweather API",
     "weather.py", "hourly rain, temperature,\ncloud for every camera",
     "weather.parquet",
     "rain on a ~10 km model grid (100 cameras in 9 cells)\n"
     "its rain is kept as a comparison only", False),
    (238, "Google Calendar", "Thai holidays\niCal feed",
     "holidays.py", "public holidays\nin the image week",
     "holidays.parquet",
     "0 rows: no public holiday on 25–31 Aug 2026,\nso only weekday / weekend is used", False),
    (126, "OpenStreetMap", "Overpass API",
     "osm_roads.py", "the road each\ncamera watches",
     "camera_roads.csv", "road lines for the dashboard map", False),
]
RH = 96
FX, FW = 560, 730                       # file boxes
BUS = 1330                              # vertical line into stage 5
for y, s_title, s_how, mod, mod_what, file_name, file_what, main in rows:
    cy = y + RH / 2
    s = box(20, y, 205, RH, GREY_BG, GREY_EDGE)
    text(122.5, y + RH - 28, s_title, 13, INK, "bold", va="baseline", inside=s)
    text(122.5, y + 33, s_how, 11.5, MUTED, inside=s)
    m = box(255, y, 265, RH, "white", TEAL)
    text(387.5, y + RH - 28, mod, 13.5, TEAL, "bold", va="baseline", inside=m)
    text(387.5, y + 33, mod_what, 12, INK, inside=m)
    f = box(FX, y, FW, RH, TEAL_BOX if main else "white", TEAL, lw=3 if main else 1.6)
    text(FX + FW / 2, y + RH - 28, file_name, 13.5, INK, "bold", va="baseline", inside=f)
    text(FX + FW / 2, y + 33, file_what, 12, INK, inside=f)
    arrow([(225, cy), (255, cy)], TEAL)
    arrow([(520, cy), (FX, cy)], TEAL)

# files that feed "build features": the gauge rain is the thick line, the other two are thin
gauge_y, grid_y, holi_y = (r[0] + RH / 2 for r in rows[:3])
ax.plot([FX + FW, BUS, BUS], [holi_y, holi_y, gauge_y], color=TEAL, linewidth=SIDE,
        linestyle="--", zorder=3)
ax.plot([FX + FW, BUS], [grid_y, grid_y], color=TEAL, linewidth=SIDE, linestyle="--", zorder=3)
arrow([(FX + FW, gauge_y), (BUS, gauge_y), (BUS, SY)], TEAL, MAIN)
text(BUS - 14, 630, "rain + holidays", 12, TEAL, ha="right", weight="bold")

# ---- component 2: data science -------------------------------------------------------------------
RX, RW = 1427, 423                      # right column
RC = RX + RW / 2
P3 = box(RX, 650, RW, 322, PURPLE_BG, PURPLE, lw=2)
text(RX + 16, 950, "COMPONENT 2 · DATA SCIENCE", 13.5, PURPLE, "bold", ha="left", inside=P3)
D = box(RX + 15, 668, RW - 30, 258, "white", PURPLE)
text(RC, 890, "Rain analysis", 15, PURPLE, "bold", va="baseline", inside=D)
text(RC, 826, "8,720 camera-hours\nfixed-effects regression: camera × hour,\n"
     "date, weekend hours", 12.5, INK, inside=D)
chip = box(RX + 22, 716, RW - 44, 56, "#ede9fe", "#ede9fe", lw=0, radius=8, z=2)
text(RC, 744, "% change in rain hours vs dry hours\ncamera_sensitivity (100 cameras)", 12, INK,
     "bold", inside=chip)
text(RC, 692, "rain_sensitivity.py · notebook 04", 12, MUTED, inside=D)

# ---- component 3: dashboard ----------------------------------------------------------------------
P4 = box(RX, 366, RW, 244, ORANGE_BG, ORANGE, lw=2)
text(RX + 16, 588, "COMPONENT 3 · BI DASHBOARD", 13.5, ORANGE, "bold", ha="left", inside=P4)
B = box(RX + 15, 381, RW - 30, 185, "white", ORANGE)
text(RC, 534, "Streamlit + Plotly", 15, ORANGE, "bold", va="baseline", inside=B)
for k, line in enumerate(["Overview · Rain impact · Image explorer",
                          "same model code as the notebook",
                          "click a chart point or camera → its images"]):
    text(RC, 497 - 23 * k, line, 12.5, INK, va="baseline", inside=B)
text(RC, 412, "also reads quality, weather_gauge,\ncctv_info.csv and the raw images", 12, MUTED,
     inside=B)

# ---- component 4: insights -----------------------------------------------------------------------
P5 = box(RX, 108, RW, 218, GREEN_BG, GREEN, lw=2)
text(RX + 16, 304, "COMPONENT 4 · INSIGHTS", 13.5, GREEN, "bold", ha="left", inside=P5)
text(RC, 252, "About 10% fewer vehicles\nper image in rain hours", 15, GREEN, "bold", inside=P5)
text(RC, 164, "95% CI about −17% to −3%, vs the same\nclock hours on other days. Camera vs camera\n"
     "in the same hour: no clear change (−2%).\nNot more vehicles; speed is not measured.",
     12, INK, inside=P5)

# ---- connections between the components ----------------------------------------------------------
JX = 1393                               # corridor between the left panels and the right column
arrow([(1360, mid), (RX, mid)], BLUE, MAIN)                               # features -> analysis
ax.plot([JX], [mid], marker="o", markersize=9, color=BLUE, zorder=4)
arrow([(JX, mid), (JX, 520), (RX, 520)], BLUE, MAIN)                      # features -> dashboard
arrow([(FX + FW, 174), (JX, 174), (JX, 440), (RX, 440)], TEAL)            # roads -> dashboard
arrow([(RC, 650), (RC, 610)], PURPLE, MAIN)                               # analysis -> dashboard
arrow([(RC, 366), (RC, 326)], ORANGE, MAIN)                               # dashboard -> insights
arrow([(RX + RW, 800), (1884, 800), (1884, 217), (RX + RW, 217)], PURPLE)  # analysis -> insights

# ---- what holds it together ----------------------------------------------------------------------
X = box(20, 22, 1880, 64, GREY_BG, GREY_EDGE)
cells = [
    ("Prefect flow", "1–5 + 3 scrapers; gauge steps run after"),
    ("Column contracts", "schemas.py checks every Parquet write"),
    ("Docker Compose", "one image: pipeline, dashboard, Jupyter"),
    ("config.yaml", "paths, thresholds, YOLO settings"),
    ("Tests + CI", "pytest and ruff on every push"),
]
cw = 1880 / len(cells)
for i, (head, what) in enumerate(cells):
    cx = 20 + cw * (i + 0.5)
    cell = (20 + cw * i + 2, 22, 20 + cw * (i + 1) - 2, 86)
    text(cx, 60, head, 13, INK, "bold", va="baseline", inside=cell)
    text(cx, 37, what, 12, MUTED, va="baseline", inside=cell)
    if i:
        ax.plot([20 + cw * i] * 2, [32, 76], color=GREY_EDGE, linewidth=1, zorder=4)

# ---- save, then check that every text is inside its box ------------------------------------------
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
problems = []
for t, (x0, y0, x1, y1) in fitted:
    e = t.get_window_extent(renderer)
    pad = 6
    if e.x0 < x0 + pad or e.x1 > x1 - pad or e.y0 < y0 + pad - 3 or e.y1 > y1 - pad + 3:
        problems.append(f"{t.get_text()[:40]!r}: text {e.x0:.0f}..{e.x1:.0f} x {e.y0:.0f}.."
                        f"{e.y1:.0f}, box {x0:.0f}..{x1:.0f} x {y0:.0f}..{y1:.0f}")
fig.savefig(OUT, dpi=100, facecolor="white")
print(f"wrote {OUT} ({W} x {H} px)")
if problems:
    raise SystemExit("text does not fit:\n  " + "\n  ".join(problems))
