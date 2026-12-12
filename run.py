"""CLI:  python run.py data/TUD-Stadtmitte/TUD-Stadtmitte.mp4 --gt data/TUD-Stadtmitte/gt/gt.txt --orient vertical"""
import argparse, json
from pathlib import Path
from src.motcount.pipeline import Config, run, COCO_PEOPLE_VEHICLES
from src.motcount.groundtruth import load_gt, count_line_crossings
from src.motcount.metrics import mot_metrics, count_error


def main():
    ap = argparse.ArgumentParser(description="Detect, track and count objects crossing a line.")
    ap.add_argument("video")
    ap.add_argument("--model", default="yolov8m.pt")
    ap.add_argument("--tracker", default="bytetrack", choices=["bytetrack", "bytetrack_default", "botsort"])
    ap.add_argument("--target", default="person", choices=list(COCO_PEOPLE_VEHICLES))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--orient", default="horizontal", choices=["horizontal", "vertical"])
    ap.add_argument("--line", type=float, default=0.5, help="line position as a fraction of frame size")
    ap.add_argument("--min-track-len", type=int, default=15)
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--relink-gap", type=int, default=0, help="frames; >0 enables ID re-linking for counting")
    ap.add_argument("--relink-radius", type=float, default=1.0)
    ap.add_argument("--tag", default="", help="suffix for output files")
    ap.add_argument("--gt", help="MOT gt.txt for automatic evaluation")
    ap.add_argument("--manual-count", type=int, help="your hand-counted total, if no gt.txt")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()

    cfg = Config(model=a.model, tracker=a.tracker, conf=a.conf, imgsz=a.imgsz, classes=COCO_PEOPLE_VEHICLES[a.target],
                 line_orientation=a.orient, line_frac=a.line, min_track_len=a.min_track_len, max_frames=a.max_frames,
                 relink_gap=a.relink_gap, relink_radius=a.relink_radius)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.video).stem + a.tag
    res = run(a.video, cfg, out / f"{stem}_tracked.mp4",
              progress=lambda s: print(f"\rframe {s['frame']}/{s['total_frames']}  count={s['count']}  {s['fps']:.1f} fps", end=""))
    print()
    res.save_mot(out / f"{stem}_tracks.txt")
    summary = {"video": a.video, "frames": res.n_frames, "line_count": res.line_count, "in": res.counter.count_in,
               "out": res.counter.count_out, "unique_ids_raw": res.unique_ids_total,
               "unique_ids_confirmed": len(res.confirmed_ids(cfg.min_track_len)), "proc_fps": round(res.proc_fps, 1)}
    truth = None
    if a.gt:
        gt = load_gt(a.gt)
        if a.max_frames:
            gt = {k: [o for o in v if o[0] <= a.max_frames] for k, v in gt.items()}
            gt = {k: v for k, v in gt.items() if v}
        truth = count_line_crossings(gt, *res.line).total
        summary["gt_line_count"] = truth
        summary["gt_unique_ids"] = len(gt)
        summary["line_count_error"] = count_error(res.line_count, truth)
        summary["mot_metrics"] = mot_metrics(gt, res.tracks, n_frames=res.n_frames)
    elif a.manual_count is not None:
        summary["manual_count"] = a.manual_count
        summary["line_count_error"] = count_error(res.line_count, a.manual_count)
    (out / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
