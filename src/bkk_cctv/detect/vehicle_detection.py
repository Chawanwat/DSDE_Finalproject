"""Run YOLO on usable images and count vehicles per class.

Reads data/interim/quality.parquet, writes data/processed/detections.parquet
(one row per usable image: path, camera_id, captured_at, car, motorcycle, bus, truck,
total, occupancy = share of the picture covered by vehicle boxes plus lone-rider boxes,
see detect/occupancy.py).

Rider proxy (config detect.rider_proxy): on these 352x288 frames the rider is often found
as "person" while the motorcycle is not. A person box that overlaps no vehicle box (and
is not in the top 15% of the frame) is counted as one motorcycle. Pedestrians can leak in.

Work is split by camera, so it can be resumed and shared between machines:
  1. each camera's result is saved as data/interim/detections_parts/<camera_id>.parquet
     plus <camera_id>.json (model, conf, iou, imgsz, classes, rider_proxy, git commit, ...);
     a camera whose part already exists with the same settings is skipped (resume);
  2. --shard i/n runs only every n-th camera (sorted by id), so n machines with the
     same quality.parquet split the 100 cameras without overlap;
  3. --merge checks that every usable image is covered exactly once by parts made
     with the same settings, then writes detections.parquet (+ detections.json).

Run:
  python -m bkk_cctv.detect.vehicle_detection               # all cameras, then merge
  python -m bkk_cctv.detect.vehicle_detection --shard 2/3   # this machine's share only
  python -m bkk_cctv.detect.vehicle_detection --merge       # after collecting all parts
  python -m bkk_cctv.detect.vehicle_detection --limit 300   # speed test, writes nothing
"""
import argparse
import json
import os
import platform
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bkk_cctv.config import ROOT, load_config, resolve
from bkk_cctv.detect.occupancy import box_occupancy
from bkk_cctv.schemas import DETECTIONS, VEHICLE_COLS, check_columns

PARTS_DIR = "detections_parts"           # under paths.interim
# parts must agree on these to be merged (a change in config.yaml redoes every camera)
SETTINGS = ("model", "conf", "iou", "imgsz", "classes", "rider_proxy")
RIDER_MIN_BOTTOM = 0.15  # rider proxy: ignore person boxes ending in the top 15% (sky, signs)


# ---- Inputs and settings ---------------------------------------------------------
def usable_images(cfg: dict) -> pd.DataFrame:
    q = pd.read_parquet(cfg["paths"]["interim"] / "quality.parquet")
    images = q.loc[q["is_usable"], ["path", "camera_id", "captured_at"]].copy()
    images["camera_id"] = images["camera_id"].astype(str)
    if images.empty:
        raise ValueError("No usable images: check quality thresholds in config.yaml")
    return images


def camera_order(images: pd.DataFrame) -> list[str]:
    """Camera ids sorted numerically: the same order on every machine."""
    return sorted(images["camera_id"].unique(), key=lambda c: (len(c), c))


def shard_cameras(cameras: list[str], shard: str | None) -> list[str]:
    """Cameras of shard "i/n" (1-based): every n-th camera starting at the i-th."""
    if not shard:
        return cameras
    try:
        i, n = (int(x) for x in shard.split("/"))
    except ValueError as e:
        raise ValueError(f"--shard must look like 2/3, got {shard!r}") from e
    if not 1 <= i <= n:
        raise ValueError(f"--shard {shard}: need 1 <= i <= n")
    return cameras[i - 1::n]


def git_commit() -> str:
    """Current commit from .git (no git binary needed, works inside Docker)."""
    try:
        head = (ROOT / ".git" / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head[:12]
        ref = head.split(" ", 1)[1]
        ref_file = ROOT / ".git" / ref
        if ref_file.exists():
            return ref_file.read_text().strip()[:12]
        for line in (ROOT / ".git" / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0][:12]
    except OSError:
        pass
    return "unknown"


def run_settings(cfg: dict) -> dict:
    d = cfg["detect"]
    return {"model": d["model"], "conf": float(d["conf"]),
            "iou": None if d.get("iou") is None else float(d["iou"]),
            "imgsz": int(d.get("imgsz", 640)),
            "classes": list(d["classes"]), "rider_proxy": bool(d.get("rider_proxy", False))}


def load_model(cfg: dict):
    import torch
    from ultralytics import YOLO  # imported here so --merge works without torch

    # ultralytics sets OMP_NUM_THREADS=1 on import, which can leave torch on one core
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

    # Missing weights: ultralytics downloads the official file to exactly this path
    return YOLO(str(cfg["paths"]["models"] / cfg["detect"]["model"]))


# ---- Detection ---------------------------------------------------------------------
def _overlaps(p, v) -> bool:
    """Person box p belongs to vehicle box v: IoU > 0.1 or more than half of p inside v."""
    ix = max(0.0, min(p[2], v[2]) - max(p[0], v[0]))
    iy = max(0.0, min(p[3], v[3]) - max(p[1], v[1]))
    inter = ix * iy
    if inter <= 0:
        return False
    ap = (p[2] - p[0]) * (p[3] - p[1])
    av = (v[2] - v[0]) * (v[3] - v[1])
    return inter / (ap + av - inter) > 0.1 or inter / max(ap, 1e-12) > 0.5


def count_boxes(names: list[str], boxes, rider_proxy: bool) -> tuple[dict, list]:
    """Vehicle counts of one image and the boxes that count (for occupancy).

    names: class name per box; boxes: normalised xyxy (0-1) per box.
    Person boxes are never counted themselves; with rider_proxy a person box that
    overlaps no vehicle box and ends below the top 15% of the frame adds one motorcycle.
    """
    boxes = [list(map(float, b)) for b in boxes]
    vehicles = [(n, b) for n, b in zip(names, boxes, strict=True) if n in VEHICLE_COLS]
    counts = pd.Series([n for n, _ in vehicles], dtype=str).value_counts().to_dict()
    kept = [b for _, b in vehicles]
    if rider_proxy:
        riders = [b for n, b in zip(names, boxes, strict=True)
                  if n == "person" and b[3] >= RIDER_MIN_BOTTOM
                  and not any(_overlaps(b, v) for v in kept)]
        if riders:
            counts["motorcycle"] = counts.get("motorcycle", 0) + len(riders)
            kept += riders
    return counts, kept


def detect(model, images: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Counts + occupancy for the given images (same rows, DETECTIONS columns)."""
    d = cfg["detect"]
    rows = []
    paths = images["path"].tolist()
    for i in range(0, len(paths), d["batch_size"]):
        batch = paths[i : i + d["batch_size"]]
        extra = {} if d.get("iou") is None else {"iou": d["iou"]}
        results = model([str(resolve(p)) for p in batch], conf=d["conf"],
                        imgsz=d.get("imgsz", 640), classes=d["classes"],
                        device=d.get("device"), verbose=False, **extra)
        for path, res in zip(batch, results, strict=True):
            names = [res.names[int(c)] for c in res.boxes.cls]
            counts, kept = count_boxes(names, res.boxes.xyxyn.cpu().numpy(),
                                       d.get("rider_proxy", False))
            rows.append({"path": path, **counts,
                         "occupancy": box_occupancy(np.asarray(kept).reshape(-1, 4))})
    return to_detections(images, pd.DataFrame(rows) if rows else pd.DataFrame(columns=["path"]))


def to_detections(images: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    df = images[["path", "camera_id", "captured_at"]].merge(counts, on="path", how="left")
    for col in VEHICLE_COLS:  # always emit every vehicle column (0 when never seen)
        if col not in df:
            df[col] = 0
    df[VEHICLE_COLS] = df[VEHICLE_COLS].fillna(0).astype(int)
    df["total"] = df[VEHICLE_COLS].sum(axis=1)
    df["occupancy"] = df["occupancy"].fillna(0.0).astype(float) if "occupancy" in df else 0.0
    check_columns(df, DETECTIONS, "detections")
    return df[DETECTIONS]


def part_done(parts: Path, cam: str, settings: dict, n_images: int) -> bool:
    """A camera is done if its part exists, has every image and used the same settings."""
    meta_file, part_file = parts / f"{cam}.json", parts / f"{cam}.parquet"
    if not (meta_file.exists() and part_file.exists()):
        return False
    meta = json.loads(meta_file.read_text())
    return all(meta.get(k) == settings[k] for k in SETTINGS) and meta.get("n_images") == n_images


def run_cameras(cfg: dict, cameras: list[str], images: pd.DataFrame) -> None:
    parts = cfg["paths"]["interim"] / PARTS_DIR
    parts.mkdir(parents=True, exist_ok=True)
    settings = run_settings(cfg)
    by_cam = dict(tuple(images.groupby("camera_id")))
    todo = [c for c in cameras if not part_done(parts, c, settings, len(by_cam[c]))]
    print(f"{len(cameras)} cameras in this run, {len(cameras) - len(todo)} already done, "
          f"{len(todo)} to go ({sum(len(by_cam[c]) for c in todo):,} images)")
    if not todo:
        return
    model = load_model(cfg)
    # HOST_NAME: set it in Docker (the container's hostname is random on every run)
    base = {**settings, "git_commit": git_commit(),
            "machine": os.getenv("HOST_NAME") or socket.gethostname(),
            "platform": platform.platform()}
    started, done_imgs = time.time(), 0
    left = sum(len(by_cam[c]) for c in todo)
    for k, cam in enumerate(todo, 1):
        t0 = time.time()
        df = detect(model, by_cam[cam], cfg)
        # The .json marks a part as finished: remove the old one first and write the new
        # one last, so a crash in between leaves the camera "not done" (redone next run)
        (parts / f"{cam}.json").unlink(missing_ok=True)
        _atomic_write(parts / f"{cam}.parquet", lambda f, d=df: d.to_parquet(f, index=False))
        secs = time.time() - t0
        meta = {**base, "camera_id": cam, "n_images": len(df), "seconds": round(secs, 1),
                "finished_at": pd.Timestamp.now(tz="Asia/Bangkok").isoformat()}
        _atomic_write(parts / f"{cam}.json",
                      lambda f, m=meta: Path(f).write_text(json.dumps(m, indent=1)))
        done_imgs += len(df)
        rate = (time.time() - started) / done_imgs
        print(f"[{k}/{len(todo)}] camera {cam}: {len(df)} images in {secs:.0f}s · "
              f"{rate:.2f} s/image · ~{rate * (left - done_imgs) / 60:.0f} min left", flush=True)


def _atomic_write(path: Path, write) -> None:
    """write(tmp_path), then rename: the file is either the old or the complete new one."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    tmp.replace(path)


# ---- Merge ---------------------------------------------------------------------------
def merge_parts(cfg: dict, images: pd.DataFrame) -> pd.DataFrame:
    """Combine all camera parts into detections.parquet after checking they fit together."""
    parts = cfg["paths"]["interim"] / PARTS_DIR
    expected = set(camera_order(images))
    metas = {f.stem: json.loads(f.read_text()) for f in parts.glob("*.json")}
    missing = sorted(expected - {c for c in metas if (parts / f"{c}.parquet").exists()},
                     key=lambda c: (len(c), c))
    if missing:
        raise ValueError(f"{len(missing)} camera(s) have no part yet: {', '.join(missing[:20])}")
    settings = {json.dumps({k: m.get(k) for k in SETTINGS}, sort_keys=True)
                for c, m in metas.items() if c in expected}
    if len(settings) > 1:
        raise ValueError(f"Parts were made with different settings: {sorted(settings)}")
    used = json.loads(next(iter(settings)))
    if used != json.loads(json.dumps(run_settings(cfg), sort_keys=True)):
        print(f"Warning: parts used {used}, config.yaml now says {run_settings(cfg)}")
    commits = sorted({m.get("git_commit", "unknown") for c, m in metas.items() if c in expected})
    if len(commits) > 1:
        print(f"Warning: parts come from different commits {commits}")

    df = pd.concat([pd.read_parquet(parts / f"{c}.parquet") for c in sorted(expected)],
                   ignore_index=True)
    df["camera_id"] = df["camera_id"].astype(str)
    check_columns(df, DETECTIONS, "detections")
    if not df["path"].is_unique:
        raise ValueError("Duplicate image paths across parts")
    if set(df["path"]) != set(images["path"]):
        raise ValueError("Parts don't cover exactly the usable images of quality.parquet "
                         "(was it made from a different quality.parquet?)")
    out = cfg["paths"]["processed"] / "detections.parquet"
    df = df.sort_values(["camera_id", "captured_at"], ignore_index=True)
    df.to_parquet(out, index=False)
    meta = {**json.loads(next(iter(settings))), "git_commits": commits,
            "machines": sorted({m.get("machine", "?") for c, m in metas.items() if c in expected}),
            "n_images": len(df), "n_cameras": len(expected),
            "merged_at": pd.Timestamp.now(tz="Asia/Bangkok").isoformat()}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"Merged {len(expected)} cameras, {len(df):,} images -> {out}")
    return df


# ---- Entry points ----------------------------------------------------------------------
def benchmark(cfg: dict, images: pd.DataFrame, limit: int) -> None:
    """Time `limit` images spread over all cameras. Writes nothing."""
    sample = images.sample(min(limit, len(images)), random_state=0)
    model = load_model(cfg)
    detect(model, sample.head(cfg["detect"]["batch_size"]), cfg)  # warm-up
    t0 = time.time()
    df = detect(model, sample, cfg)
    rate = (time.time() - t0) / len(df)
    print(f"{cfg['detect']['model']}: {rate:.3f} s/image -> all {len(images):,} images "
          f"≈ {rate * len(images) / 3600:.1f} h on this machine "
          f"(mean {df['total'].mean():.1f} vehicles/image)")


def run_detection(shard: str | None = None, merge: bool | None = None) -> pd.DataFrame | None:
    """Detect the cameras of `shard` (all if None); merge when every part is there.

    merge=None: merge only when running all cameras. Returns detections or None.
    """
    cfg = load_config()
    images = usable_images(cfg)
    run_cameras(cfg, shard_cameras(camera_order(images), shard), images)
    if merge or (merge is None and not shard):
        return merge_parts(cfg, images)
    print("Shard done. Share data/interim/detections_parts/ with whoever runs --merge.")
    return None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shard", help="run only this share of the cameras, e.g. 2/3")
    ap.add_argument("--merge", action="store_true", help="only merge existing parts")
    ap.add_argument("--limit", type=int, help="speed test on N sample images (writes nothing)")
    args = ap.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be at least 1")
    cfg = load_config()
    if args.limit is not None:
        benchmark(cfg, usable_images(cfg), args.limit)
    elif args.merge:
        merge_parts(cfg, usable_images(cfg))
    else:
        run_detection(shard=args.shard)


if __name__ == "__main__":
    main()
