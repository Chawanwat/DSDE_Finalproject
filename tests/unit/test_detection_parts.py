"""Shard / checkpoint / merge logic of detect/vehicle_detection.py (no YOLO needed)."""
import json

import pandas as pd
import pytest

from bkk_cctv.detect import vehicle_detection as vd
from bkk_cctv.schemas import DETECTIONS

SETTINGS = {"model": "yolov8n.pt", "conf": 0.25, "classes": [2, 3, 5, 7]}


def _images(cams=("2", "10", "1028"), per_cam=3) -> pd.DataFrame:
    t = pd.Timestamp("2026-08-27 15:00", tz="Asia/Bangkok")
    return pd.DataFrame([{"path": f"img/{c}_{k}.jpg", "camera_id": c,
                          "captured_at": t + pd.Timedelta(minutes=10 * k)}
                         for c in cams for k in range(per_cam)])


def _cfg(tmp_path) -> dict:
    return {"paths": {"interim": tmp_path / "interim", "processed": tmp_path / "processed"},
            "detect": {**SETTINGS, "batch_size": 4}}


def _write_part(cfg, images, cam, settings=SETTINGS):
    parts = cfg["paths"]["interim"] / vd.PARTS_DIR
    parts.mkdir(parents=True, exist_ok=True)
    sub = images[images["camera_id"] == cam]
    df = vd.to_detections(sub, pd.DataFrame({"path": sub["path"], "car": 2, "occupancy": 0.1}))
    df.to_parquet(parts / f"{cam}.parquet", index=False)
    (parts / f"{cam}.json").write_text(json.dumps({**settings, "n_images": len(df),
                                                   "git_commit": "abc", "machine": "m"}))


def test_camera_order_is_numeric():
    assert vd.camera_order(_images()) == ["2", "10", "1028"]


def test_shards_split_cameras_without_overlap():
    cams = [str(c) for c in range(1, 101)]
    shards = [vd.shard_cameras(cams, f"{i}/3") for i in (1, 2, 3)]
    assert sorted(sum(shards, []), key=int) == cams
    assert vd.shard_cameras(cams, None) == cams
    for bad in ("0/3", "4/3", "x"):
        with pytest.raises(ValueError):
            vd.shard_cameras(cams, bad)


def test_to_detections_fills_missing_classes_and_images():
    img = _images(("5",), per_cam=2)
    df = vd.to_detections(img, pd.DataFrame({"path": [img["path"][0]], "car": [3],
                                             "occupancy": [0.2]}))
    assert list(df.columns) == DETECTIONS
    assert df["total"].tolist() == [3, 0] and df["occupancy"].tolist() == [0.2, 0.0]
    empty = vd.to_detections(img, pd.DataFrame(columns=["path"]))
    assert empty["total"].eq(0).all() and len(empty) == 2


def test_part_done_needs_same_settings_and_count(tmp_path):
    cfg, img = _cfg(tmp_path), _images()
    _write_part(cfg, img, "2")
    parts = cfg["paths"]["interim"] / vd.PARTS_DIR
    assert vd.part_done(parts, "2", SETTINGS, 3)
    assert not vd.part_done(parts, "2", SETTINGS, 4)                  # images added
    assert not vd.part_done(parts, "2", {**SETTINGS, "conf": 0.4}, 3)  # other settings
    assert not vd.part_done(parts, "10", SETTINGS, 3)                 # not run yet


def test_merge_writes_all_images_once(tmp_path):
    cfg, img = _cfg(tmp_path), _images()
    cfg["paths"]["processed"].mkdir(parents=True)
    for cam in ("2", "10", "1028"):
        _write_part(cfg, img, cam)
    df = vd.merge_parts(cfg, img)
    assert len(df) == 9 and set(df["path"]) == set(img["path"])
    saved = pd.read_parquet(cfg["paths"]["processed"] / "detections.parquet")
    assert str(saved["captured_at"].dt.tz) == "Asia/Bangkok"
    assert json.loads((cfg["paths"]["processed"] / "detections.json").read_text())["n_images"] == 9


def test_merge_refuses_missing_or_mixed_parts(tmp_path):
    cfg, img = _cfg(tmp_path), _images()
    cfg["paths"]["processed"].mkdir(parents=True)
    _write_part(cfg, img, "2")
    _write_part(cfg, img, "10")
    with pytest.raises(ValueError, match="no part yet"):
        vd.merge_parts(cfg, img)
    _write_part(cfg, img, "1028", settings={**SETTINGS, "model": "yolov8s.pt"})
    with pytest.raises(ValueError, match="different settings"):
        vd.merge_parts(cfg, img)


def test_limit_zero_is_rejected():
    with pytest.raises(SystemExit):
        vd.main(["--limit", "0"])


def test_part_without_json_counts_as_not_done(tmp_path):
    """A crash after the parquet but before the .json must redo the camera."""
    cfg, img = _cfg(tmp_path), _images()
    _write_part(cfg, img, "2")
    parts = cfg["paths"]["interim"] / vd.PARTS_DIR
    (parts / "2.json").unlink()
    assert not vd.part_done(parts, "2", SETTINGS, 3)
