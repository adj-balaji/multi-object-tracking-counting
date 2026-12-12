"""Compare detectors and trackers on one sequence -> outputs/report/ablation.csv + .md
Usage: python scripts/ablation.py data/TUD-Stadtmitte/TUD-Stadtmitte.mp4 data/TUD-Stadtmitte/gt/gt.txt vertical [0.5]
"""
import sys, itertools, json
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.motcount.pipeline import Config, run
from src.motcount.groundtruth import load_gt, count_line_crossings
from src.motcount.metrics import mot_metrics, count_error

video, gt_path, orient = sys.argv[1:4]
frac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
out = Path(__file__).resolve().parents[1] / "outputs" / "report"; out.mkdir(parents=True, exist_ok=True)
gt = load_gt(gt_path)
rows = []
grid = [(m, t) for m in ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"] for t in ["bytetrack_default", "bytetrack", "botsort"]]
for model, trk in grid:
    cfg = Config(model=model, tracker=trk, line_orientation=orient, line_frac=frac)
    r = run(video, cfg)
    truth = count_line_crossings(gt, *r.line).total
    m = mot_metrics(gt, r.tracks, n_frames=r.n_frames)
    e = count_error(r.line_count, truth)
    rows.append({"detector": model.replace(".pt", ""), "tracker": trk, "count": r.line_count, "gt_count": truth,
                 "abs_err": e["abs_err"], "count_acc_%": round(e["accuracy_pct"], 1),
                 "raw_ids": r.unique_ids_total, "gt_ids": len(gt), "MOTA": round(m["mota"] * 100, 1),
                 "IDF1": round(m["idf1"] * 100, 1), "IDsw": m["num_switches"], "Frag": m["num_fragmentations"],
                 "MT": m["mostly_tracked"], "ML": m["mostly_lost"], "FPS": round(r.proc_fps, 1)})
    print(rows[-1], flush=True)
df = pd.DataFrame(rows)
tag = Path(video).stem; df.to_csv(out / f"ablation_{tag}.csv", index=False)
(out / f"ablation_{tag}.md").write_text(df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False))
