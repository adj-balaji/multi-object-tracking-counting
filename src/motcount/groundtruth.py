"""Ground truth utilities for MOT-format annotations."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .counting import LineCounter


def load_gt(path: str | Path, min_vis: float = 0.0) -> dict[int, list[tuple]]:
    """MOT gt.txt -> {id: [(frame,x1,y1,x2,y2)]}; keeps 'considered' pedestrian rows only."""
    tracks: dict[int, list] = {}
    for row in np.loadtxt(path, delimiter=",", ndmin=2):
        f, tid, x, y, w, h, flag = row[:7]
        cls, vis = 1, 1.0
        # MOT16/17 layout: col7 = integer class, col8 = visibility in [0,1].
        # MOT15 layout: cols 7-9 are 3-D world coords (floats) -> ignore.
        if row.shape[0] > 8 and float(row[7]).is_integer() and 0 <= row[8] <= 1:
            cls, vis = row[7], row[8]
        if flag == 0 or cls != 1 or vis < min_vis:
            continue
        tracks.setdefault(int(tid), []).append((int(f), x, y, x + w, y + h))
    return tracks


def count_line_crossings(tracks: dict[int, list[tuple]], a, b, anchor: str = "bottom") -> LineCounter:
    """Replay tracks (GT or predicted) through a LineCounter in frame order -> reference count."""
    lc = LineCounter(a, b)
    events = sorted((f, tid, x1, y1, x2, y2) for tid, obs in tracks.items() for f, x1, y1, x2, y2, *_ in obs)
    for f, tid, x1, y1, x2, y2 in events:
        lc.update(tid, ((x1 + x2) / 2, y2 if anchor == "bottom" else (y1 + y2) / 2))
    return lc
