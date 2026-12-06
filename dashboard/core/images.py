"""CCTV images in the dashboard: safe file access, cached thumbnails, a paged
thumbnail grid and the image viewer dialog (shared by every page).

Original files are only ever read, never modified. Paths come from the parquet
tables, so every path is resolved and must stay inside the configured
raw_images directory (no path traversal); anything else shows a placeholder.
"""
import io
import logging
from functools import lru_cache
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from bkk_cctv.config import load_config, resolve
from bkk_cctv.schemas import VEHICLE_COLS
from core.ui import PHASE_LABELS, QUALITY_LABELS

log = logging.getLogger(__name__)

THUMB_SIZE = (320, 240)      # every thumbnail is exactly this size (letterboxed)
PAGE_SIZE = 24
GRID_COLS = 4
_BG = (241, 243, 246)


@lru_cache(maxsize=1)
def _raw_root() -> Path:
    return Path(load_config()["paths"]["raw_images"]).resolve()


def safe_path(rel: str) -> Path | None:
    """Absolute path of an image if it is a file inside raw_images, else None."""
    try:
        p = resolve(str(rel)).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    root = _raw_root()
    if not p.is_relative_to(root) or not p.is_file():
        return None
    return p


def _placeholder(size: tuple[int, int], text: str = "Image unavailable") -> bytes:
    im = Image.new("RGB", size, _BG)
    d = ImageDraw.Draw(im)
    w = d.textlength(text)
    d.text(((size[0] - w) / 2, size[1] / 2 - 6), text, fill=(120, 128, 140))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _open(rel: str) -> Image.Image | None:
    p = safe_path(rel)
    if p is None:
        return None
    try:
        with Image.open(p) as im:
            im.load()
            return im.convert("RGB")
    except Exception:  # unreadable / truncated JPEG: log server-side only
        log.warning("cannot read image %s", Path(rel).name)
        return None


@st.cache_data(max_entries=3000, show_spinner=False)
def thumbnail(rel: str) -> bytes:
    """Fixed-size JPEG thumbnail (aspect ratio kept, letterboxed), built in memory."""
    im = _open(rel)
    if im is None:
        return _placeholder(THUMB_SIZE)
    im.thumbnail(THUMB_SIZE, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", THUMB_SIZE, _BG)
    canvas.paste(im, ((THUMB_SIZE[0] - im.width) // 2, (THUMB_SIZE[1] - im.height) // 2))
    buf = io.BytesIO()
    canvas.save(buf, "JPEG", quality=82)
    return buf.getvalue()


@st.cache_data(max_entries=64, show_spinner=False)
def full_image(rel: str) -> bytes:
    """The whole frame re-encoded in memory (or a placeholder)."""
    im = _open(rel)
    if im is None:
        return _placeholder((704, 576))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return buf.getvalue()


# ---- Viewer dialog -------------------------------------------------------------
def _step(delta: int) -> None:
    v = st.session_state["viewer"]
    v["i"] = min(max(v["i"] + delta, 0), len(v["paths"]) - 1)


def _md(text: str) -> str:
    """Plain text for a markdown table cell (no markup from data)."""
    for ch in "\\|*_`[]<>#:$~":
        text = text.replace(ch, "\\" + ch)
    return text


def _fmt(x, fmt="{:,.0f}") -> str:
    return "–" if pd.isna(x) else fmt.format(x)


def _close_viewer() -> None:
    st.session_state.pop("viewer", None)


# Closed with the dialog's own X / Esc / click outside; on_dismiss clears the state
@st.dialog("Image viewer", width="large", icon=":material/photo_camera:",
           on_dismiss=_close_viewer)
def _viewer(images: pd.DataFrame, names: dict, mock: bool) -> None:
    v = st.session_state.get("viewer")
    if not v or not v["paths"]:
        st.write("Nothing to show.")
        return
    path = v["paths"][v["i"]]
    row = images.loc[path]
    cam = row["camera_id"]

    flags = [QUALITY_LABELS.get(row["status"], row["status"])]
    if row["is_duplicate"] and row["status"] != "frozen":
        flags.append("frozen / duplicate")
    if row["too_blurry"] and row["status"] != "blurry":
        flags.append("blurry")
    phase = PHASE_LABELS.get(row["rain_phase"], "–") if pd.notna(row["rain_phase"]) else "–"
    meta = pd.DataFrame({
        "Field": ["Camera", "Capture time", "Vehicles (total)", "Car", "Motorcycle", "Bus",
                  "Truck", "Rain (mm/h)", "Rain phase", "Quality"],
        "Value": [f"{cam} · {names.get(cam, '')}",
                  row["captured_at"].strftime("%a %d %b %Y, %H:%M:%S") + " (Asia/Bangkok)",
                  _fmt(row["total"]),
                  *(_fmt(row[c]) for c in VEHICLE_COLS),
                  _fmt(row["rain_mm"], "{:.1f}"), phase, ", ".join(flags)],
    })

    left, right = st.columns([3, 2], gap="medium")
    with left:
        st.image(full_image(path), width="stretch")  # aspect ratio kept
    with right:
        pairs = zip(meta["Field"], meta["Value"], strict=True)
        rows = "\n".join(f"| {f} | {_md(v)} |" for f, v in pairs)
        st.markdown("| Detail | Value |\n|---|---|\n" + rows)
        if mock:
            st.badge("Mock counts / rain", icon=":material/science:", color="orange",
                     help="Vehicle counts and rain are random placeholders; "
                          "camera, time and image are real.")
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.button("Previous", icon=":material/chevron_left:", on_click=_step, args=(-1,),
                      disabled=v["i"] == 0, key="viewer_prev")
            st.button("Next", icon=":material/chevron_right:", icon_position="right",
                      on_click=_step, args=(1,), disabled=v["i"] >= len(v["paths"]) - 1,
                      key="viewer_next")
            st.caption(f"{v['i'] + 1:,} of {len(v['paths']):,}")


def open_viewer(images: pd.DataFrame, names: dict, paths: list[str], i: int,
                mock: bool = False) -> None:
    st.session_state["viewer"] = {"paths": paths, "i": i}
    _viewer(images, names, mock)


# ---- Paged thumbnail grid --------------------------------------------------------
def _turn(pk: str, delta: int, n_pages: int) -> None:
    st.session_state[pk] = min(max(st.session_state.get(pk, 0) + delta, 0), n_pages - 1)


def _page_nav(key: str, n_pages: int) -> int:
    """Previous / next page buttons; returns the 0-based page."""
    pk = f"{key}_page"
    page = min(st.session_state.get(pk, 0), n_pages - 1)
    st.session_state[pk] = page
    if n_pages > 1:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.button("Previous", icon=":material/chevron_left:", key=f"{key}_prev",
                      disabled=page == 0, on_click=_turn, args=(pk, -1, n_pages))
            st.caption(f"Page {page + 1} of {n_pages}")
            st.button("Next", icon=":material/chevron_right:", icon_position="right",
                      key=f"{key}_next", disabled=page >= n_pages - 1,
                      on_click=_turn, args=(pk, 1, n_pages))
    return page


def _grid(rows: pd.DataFrame, images: pd.DataFrame, names: dict, all_paths: list[str],
          offset: int, key: str, show_camera: bool, mock: bool) -> None:
    cols = st.columns(GRID_COLS)
    for j, (path, r) in enumerate(rows.iterrows()):  # at most PAGE_SIZE rows
        with cols[j % GRID_COLS]:
            cap = r["captured_at"].strftime("%a %d %b · %H:%M")
            if show_camera:
                cap = f"{r['camera_id']} · {cap}"
            if r["status"] != "usable":
                cap += f" · {QUALITY_LABELS.get(r['status'], r['status'])}"
            st.image(thumbnail(path), width="stretch", caption=cap)
            if st.button("View", key=f"{key}_v{offset + j}", icon=":material/open_in_full:",
                         type="tertiary", help="Open in the image viewer"):
                open_viewer(images, names, all_paths, offset + j, mock)


def image_results(result: pd.DataFrame, images: pd.DataFrame, names: dict, key: str,
                  group_by_camera: bool = False, mock: bool = False) -> None:
    """Paged thumbnails (PAGE_SIZE per page) of `result` (rows of the image index).

    mock: vehicle counts / rain are mock data (the viewer then says so).
    group_by_camera: within the page, one expander per camera with its total
    count in the whole result. Clicking a thumbnail opens the viewer, whose
    previous / next buttons walk through the whole result.
    """
    n = len(result)
    if n == 0:
        st.info("No images match. Widen the date, time or status filters.",
                icon=":material/image_not_supported:")
        return
    # Reset to page 1 whenever the result changes
    sig = (n, result.index[0], result.index[-1])
    if st.session_state.get(f"{key}_sig") != sig:
        st.session_state[f"{key}_sig"] = sig
        st.session_state[f"{key}_page"] = 0
    n_pages = -(-n // PAGE_SIZE)
    page = _page_nav(key, n_pages)
    start = page * PAGE_SIZE
    rows = result.iloc[start:start + PAGE_SIZE]
    all_paths = result.index.tolist()

    if not group_by_camera:
        _grid(rows, images, names, all_paths, start, key, show_camera=True, mock=mock)
        return
    totals = result["camera_id"].value_counts()
    for cam, g in rows.groupby("camera_id", sort=False):
        first = start + rows.index.get_loc(g.index[0])
        with st.expander(f"{cam} · {names.get(cam, '')} — {totals[cam]:,} image(s)",
                         expanded=True, icon=":material/videocam:"):
            _grid(g, images, names, all_paths, first, f"{key}_{cam}", show_camera=False,
                  mock=mock)
