"""Count-level accuracy of the production YOLO run against a hand-made answer key.

Answer key: reports/yolo_eval/answer_key.csv, 30 frames (12 day, 10 rush hour, 8 night).
gt_moto was counted by a person (2026-12-04); gt_car / gt_bus / gt_truck were counted by an
AI assistant by eye (2026-12-06), not verified by a person (column `counted_by`). Approximate.

Predictions: data/processed/detections.parquet rows with the same `path` (no new YOLO run).
Frames missing there (e.g. failed the quality check) are logged and left out.

Per image TP = min(pred, true), FP = max(pred - true, 0), FN = max(true - pred, 0);
recall = sum TP / sum true, precision = sum TP / sum pred (same definitions as the motorcycle
scores in docs/METHODS.md). Also mean absolute count error per image (mae) and
bias = sum pred / sum true (< 1 = under-counting). `total` scores the per-image sum of the
four classes; `car+truck` scores the two classes together (YOLO's COCO `truck` class also takes
pickups and vans, which the key counts as cars). Extra subset "day+rush, 4w ok" = day + rush
frames whose four-wheel count is marked ok (gt_conf_4w). Ratios with a zero denominator are NaN.

Run:  python -m bkk_cctv.detect.count_eval
"""
import numpy as np
import pandas as pd

from bkk_cctv.config import load_config, resolve, to_rel
from bkk_cctv.log import get_logger

log = get_logger("count_eval")

CLASSES = {"car": "gt_car", "motorcycle": "gt_moto", "bus": "gt_bus", "truck": "gt_truck"}
SUBSETS = {"day+rush": ("day", "rush"), "night": ("night",)}
OK_SUBSET = "day+rush, 4w ok"  # day + rush frames whose four-wheel count is marked ok
SCORE_COLS = ["subset", "cls", "n_frames", "true", "pred", "tp", "fp", "fn", "recall",
              "precision", "mae", "bias"]


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else float("nan")


def count_scores(pred: pd.Series, true: pd.Series) -> dict:
    """Count-level scores for one class; `pred` and `true` are per-image counts, same order."""
    p = np.asarray(pred, dtype=float)
    t = np.asarray(true, dtype=float)
    if p.shape != t.shape:
        raise ValueError(f"pred and true differ in length ({p.size} vs {t.size})")
    if np.isnan(p).any() or np.isnan(t).any() or (p < 0).any() or (t < 0).any():
        raise ValueError("counts must be non-negative and not null")
    tp = np.minimum(p, t).sum()
    return {"n_frames": int(p.size), "true": int(t.sum()), "pred": int(p.sum()),
            "tp": int(tp), "fp": int(np.maximum(p - t, 0).sum()),
            "fn": int(np.maximum(t - p, 0).sum()),
            "recall": _ratio(tp, t.sum()), "precision": _ratio(tp, p.sum()),
            "mae": float(np.abs(p - t).mean()) if p.size else float("nan"),
            "bias": _ratio(p.sum(), t.sum())}


def score_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Scores per subset and class (+ car+truck, total) from key ⋈ detections rows."""
    parts = {s: merged[merged["stratum"].isin(strata)] for s, strata in SUBSETS.items()}
    if "gt_conf_4w" in merged.columns:
        day = parts["day+rush"]
        parts[OK_SUBSET] = day[day["gt_conf_4w"] == "ok"]
    rows = []
    for subset, part in parts.items():
        for cls, gt in CLASSES.items():
            rows.append({"subset": subset, "cls": cls, **count_scores(part[cls], part[gt])})
        rows.append({"subset": subset, "cls": "car+truck",
                     **count_scores(part["car"] + part["truck"],
                                    part["gt_car"] + part["gt_truck"])})
        pred_total = part[list(CLASSES)].sum(axis=1)
        true_total = part[list(CLASSES.values())].sum(axis=1)
        rows.append({"subset": subset, "cls": "total",
                     **count_scores(pred_total, true_total)})
    return pd.DataFrame(rows, columns=SCORE_COLS)


def merge_key(key: pd.DataFrame, detections: pd.DataFrame) -> pd.DataFrame:
    """Key rows with the detection counts of the same path; missing paths are dropped."""
    det = detections[["path", *CLASSES]].drop_duplicates("path")
    merged = key.merge(det, on="path", how="left", validate="one_to_one")
    missing = merged[list(CLASSES)].isna().any(axis=1)
    if missing.any():
        log.warning(f"{int(missing.sum())} key frame(s) not in detections, left out: "
                    f"{merged.loc[missing, 'id'].tolist()}")
    return merged.loc[~missing].reset_index(drop=True)


def main() -> None:
    cfg = load_config()
    out_dir = resolve("reports/yolo_eval")
    key = pd.read_csv(out_dir / "answer_key.csv")
    det = pd.read_parquet(cfg["paths"]["processed"] / "detections.parquet")
    det["path"] = det["path"].map(lambda p: to_rel(resolve(p)))
    key["path"] = key["path"].map(lambda p: to_rel(resolve(p)))
    table = score_table(merge_key(key, det))
    with pd.option_context("display.width", 120, "display.float_format", "{:.2f}".format):
        print(table.to_string(index=False))
    table.to_csv(out_dir / "scores.csv", index=False, float_format="%.4f")
    log.info(f"saved {out_dir / 'scores.csv'}")


if __name__ == "__main__":
    main()
