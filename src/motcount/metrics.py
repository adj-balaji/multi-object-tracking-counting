"""Tracking quality (MOTA / IDF1 / ID switches ...) via py-motmetrics, plus count-error helpers."""
from __future__ import annotations
import numpy as np


def _iou_dist(g, p, thr):
    """1-IoU cost matrix (NaN where IoU < thr); motmetrics' own helper breaks on NumPy 2."""
    if not g or not p:
        return np.empty((len(g), len(p)))
    A = np.array([b for _, b in g], float); B = np.array([b for _, b in p], float)
    ax2, ay2, bx2, by2 = A[:, 0] + A[:, 2], A[:, 1] + A[:, 3], B[:, 0] + B[:, 2], B[:, 1] + B[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(A[:, 0, None], B[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(A[:, 1, None], B[None, :, 1]), 0, None)
    inter = iw * ih
    iou = inter / (A[:, 2, None] * A[:, 3, None] + (B[:, 2] * B[:, 3])[None] - inter + 1e-9)
    d = 1 - iou
    d[iou < thr] = np.nan
    return d


def mot_metrics(gt: dict[int, list[tuple]], pred: dict[int, list[tuple]], iou_thr: float = 0.5, n_frames: int | None = None) -> dict:
    import motmetrics as mm
    by_f_gt, by_f_pr = {}, {}
    for tid, obs in gt.items():
        for f, x1, y1, x2, y2, *_ in obs:
            by_f_gt.setdefault(f, []).append((tid, [x1, y1, x2 - x1, y2 - y1]))
    for tid, obs in pred.items():
        for f, x1, y1, x2, y2, *_ in obs:
            by_f_pr.setdefault(f, []).append((tid, [x1, y1, x2 - x1, y2 - y1]))
    last = n_frames or max(list(by_f_gt) + list(by_f_pr))
    acc = mm.MOTAccumulator(auto_id=False)
    for f in range(1, last + 1):
        g, p = by_f_gt.get(f, []), by_f_pr.get(f, [])
        d = _iou_dist(g, p, iou_thr)
        acc.update([i for i, _ in g], [i for i, _ in p], d, frameid=f)
    s = mm.metrics.create().compute(acc, metrics=["mota", "motp", "idf1", "num_switches", "num_fragmentations",
                                                  "mostly_tracked", "mostly_lost", "num_misses", "num_false_positives",
                                                  "num_unique_objects", "precision", "recall"], name="seq").iloc[0]
    return {k: (float(v) if not isinstance(v, (int, np.integer)) else int(v)) for k, v in s.items()}


def count_error(pred: int, truth: int) -> dict:
    return {"pred": pred, "truth": truth, "abs_err": abs(pred - truth),
            "pct_err": 100.0 * abs(pred - truth) / truth if truth else float("nan"),
            "accuracy_pct": 100.0 * (1 - abs(pred - truth) / truth) if truth else float("nan")}
