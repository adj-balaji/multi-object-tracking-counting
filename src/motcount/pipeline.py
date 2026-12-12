"""Detect -> track -> count pipeline (YOLOv8 + ByteTrack/BoT-SORT + line counter)."""
from __future__ import annotations
import subprocess
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from .counting import LineCounter, line_from_fraction

ROOT = Path(__file__).resolve().parents[2]
TRACKER_CFG = {
    "bytetrack": ROOT / "configs" / "bytetrack.yaml",
    "bytetrack_default": ROOT / "configs" / "bytetrack_default.yaml",
    "botsort": ROOT / "configs" / "botsort.yaml",
}
COCO_PEOPLE_VEHICLES = {"person": [0], "vehicles": [2, 3, 5, 7], "all": None}


@dataclass
class Config:
    model: str = "yolov8m.pt"
    tracker: str = "bytetrack"
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int = 960
    classes: list[int] | None = field(default_factory=lambda: [0])
    line_orientation: str = "horizontal"   # or "vertical"
    line_frac: float = 0.5                  # position of the line across the frame
    anchor: str = "bottom"                  # "bottom" (feet) or "center"
    min_track_len: int = 15                 # frames a track must live to be a "confirmed" unique ID
    device: str | None = None               # None -> auto (cuda if available)
    max_frames: int | None = None
    relink_gap: int = 0                     # >0: re-link a new id to a lost id seen within this many frames
    relink_radius: float = 1.0              # ... and within this many box-heights of where it vanished


@dataclass
class Result:
    fps: float
    size: tuple[int, int]
    n_frames: int
    line: tuple
    tracks: dict[int, list[tuple]]          # id -> [(frame, x1, y1, x2, y2, conf)]
    counter: LineCounter
    timeline: list[tuple[int, int, int]]    # (frame, line_total, active_tracks)
    out_video: Path | None = None
    proc_fps: float = 0.0

    @property
    def line_count(self) -> int:
        return self.counter.total

    def confirmed_ids(self, min_len: int) -> list[int]:
        return [i for i, t in self.tracks.items() if len(t) >= min_len]

    @property
    def unique_ids_total(self) -> int:
        return len(self.tracks)

    def save_mot(self, path: Path) -> None:
        """Write tracks in MOTChallenge format for TrackEval / motmetrics."""
        rows = []
        for tid, obs in self.tracks.items():
            for f, x1, y1, x2, y2, c in obs:
                rows.append((f, tid, x1, y1, x2 - x1, y2 - y1, c, -1, -1, -1))
        rows.sort()
        with open(path, "w") as fh:
            for r in rows:
                fh.write("%d,%d,%.2f,%.2f,%.2f,%.2f,%.3f,%d,%d,%d\n" % r)


def _color(tid: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(tid * 9973 + 7)
    return tuple(int(v) for v in rng.integers(60, 255, 3))


def _anchor(box, mode: str) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, y2 if mode == "bottom" else (y1 + y2) / 2)


def _annotate(frame, boxes, ids, trails, counter: LineCounter, flash: dict, frame_idx: int, alias: dict):
    out = frame
    for box, tid in zip(boxes, ids):
        col = _color(tid)
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        label = f"#{tid}" + (" *" if alias.get(tid, tid) in counter.counted else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), col, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        pts = np.array(trails[tid], np.int32).reshape(-1, 1, 2)
        if len(pts) > 1:
            cv2.polylines(out, [pts], False, col, 2, cv2.LINE_AA)
    hot = any(frame_idx - f < 8 for f in flash.values())
    p1, p2 = counter.a, counter.b
    cv2.line(out, tuple(map(int, p1)), tuple(map(int, p2)), (0, 0, 255) if hot else (0, 255, 255), 3)
    hud = f"COUNT {counter.total}   in {counter.count_in}  out {counter.count_out}   frame {frame_idx}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(out, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _relink(tid, box, frame, present, last_seen, alias, cfg: Config) -> int:
    """A brand-new tracker id appears: if a *lost* id vanished recently and close by, assume it is the
    same person (tracker fragmentation after occlusion) and reuse that id for counting."""
    x, y = _anchor(box, cfg.anchor)
    taken = {alias[k] for k in alias if k in present}
    best, best_d = None, None
    for old, (f, (ox, oy), oh) in last_seen.items():
        if old in present or not (0 < frame - f <= cfg.relink_gap):
            continue
        canon = alias.get(old, old)
        if canon in taken:
            continue
        d = ((x - ox) ** 2 + (y - oy) ** 2) ** 0.5
        if d <= cfg.relink_radius * max(oh, 1) and (best_d is None or d < best_d):
            best, best_d = canon, d
    return best if best is not None else tid


def iter_process(source: str | Path, cfg: Config, out_video: str | Path | None = None) -> Iterator[tuple[np.ndarray, dict]]:
    """Generator: yields (annotated_frame_bgr, stats) per frame; the final Result is in stats['result']
    of the last yielded item. Lets a UI stream frames while the same code serves the CLI."""
    import time
    import torch
    from ultralytics import YOLO

    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = YOLO(cfg.model)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if cfg.max_frames:
        total = min(total, cfg.max_frames) if total else cfg.max_frames

    a, b = line_from_fraction(w, h, cfg.line_orientation, cfg.line_frac)
    counter = LineCounter(a, b)
    tracks: dict[int, list] = defaultdict(list)
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=40))
    flash: dict[int, int] = {}
    alias: dict[int, int] = {}        # raw tracker id -> canonical id used for counting
    last_seen: dict[int, tuple] = {}
    timeline: list = []
    writer = None
    raw_path = None
    if out_video:
        out_video = Path(out_video)
        out_video.parent.mkdir(parents=True, exist_ok=True)
        raw_path = out_video.with_suffix(".raw.mp4")
        writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    tracker_yaml = str(TRACKER_CFG.get(cfg.tracker, cfg.tracker))
    t0 = time.time()
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (cfg.max_frames and n >= cfg.max_frames):
                break
            n += 1
            res = model.track(frame, persist=True, tracker=tracker_yaml, conf=cfg.conf, iou=cfg.iou,
                              imgsz=cfg.imgsz, classes=cfg.classes, device=device, verbose=False)[0]
            boxes, ids = [], []
            if res.boxes is not None and res.boxes.id is not None:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                tids = res.boxes.id.int().cpu().numpy()
                present = {int(t) for t in tids}
                for bx, c, tid in zip(xyxy, confs, tids):
                    tid = int(tid)
                    if cfg.relink_gap and tid not in alias:
                        alias[tid] = _relink(tid, bx, n, present, last_seen, alias, cfg)
                    cid = alias.get(tid, tid)
                    last_seen[tid] = (n, _anchor(bx, cfg.anchor), float(bx[3] - bx[1]))
                    boxes.append(bx); ids.append(tid)
                    tracks[tid].append((n, *map(float, bx), float(c)))
                    pt = _anchor(bx, cfg.anchor)
                    trails[tid].append(_anchor(bx, "center") if cfg.anchor == "center" else pt)
                    if counter.update(cid, pt):
                        flash[tid] = n
            timeline.append((n, counter.total, len(ids)))
            vis = _annotate(frame.copy(), boxes, ids, trails, counter, flash, n, alias)
            if writer:
                writer.write(vis)
            stats = {"frame": n, "total_frames": total, "count": counter.total, "in": counter.count_in,
                     "out": counter.count_out, "active": len(ids), "unique_ids": len(tracks),
                     "fps": n / max(time.time() - t0, 1e-6)}
            yield vis, stats
    finally:
        cap.release()
        if writer:
            writer.release()
    result = Result(fps, (w, h), n, (a, b), dict(tracks), counter, timeline, None, n / max(time.time() - t0, 1e-6))
    if out_video and raw_path:
        result.out_video = _to_h264(raw_path, out_video)
    yield None, {"result": result, "done": True}


def _to_h264(raw: Path, out: Path) -> Path:
    """Re-encode to H.264 so the clip plays in browsers / Streamlit."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", "-movflags", "+faststart", str(out)], check=True)
        raw.unlink(missing_ok=True)
        return out
    except Exception:
        raw.replace(out)
        return out


def run(source, cfg: Config, out_video=None, progress: Callable[[dict], None] | None = None) -> Result:
    result = None
    for _, stats in iter_process(source, cfg, out_video):
        if stats.get("done"):
            result = stats["result"]
        elif progress:
            progress(stats)
    return result
