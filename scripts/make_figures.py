"""Plot count-vs-time (system vs ground truth) for the write-up.  Usage: python scripts/make_figures.py <video> <gt> <orient> [frac]"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.motcount.pipeline import Config, run
from src.motcount.groundtruth import load_gt
from src.motcount.counting import LineCounter

video, gt_path, orient = sys.argv[1:4]
frac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
out = Path(__file__).resolve().parents[1] / "outputs" / "report"; out.mkdir(parents=True, exist_ok=True)
r = run(video, Config(line_orientation=orient, line_frac=frac))
gt = load_gt(gt_path)
lc = LineCounter(*r.line); gt_curve = []
ev = {}
for tid, obs in gt.items():
    for f, x1, y1, x2, y2 in obs:
        ev.setdefault(f, []).append((tid, ((x1 + x2) / 2, y2)))
for f in range(1, r.n_frames + 1):
    for tid, p in ev.get(f, []):
        lc.update(tid, p)
    gt_curve.append(lc.total)
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot([t[0] for t in r.timeline], [t[1] for t in r.timeline], label="System (YOLOv8 + ByteTrack)", lw=2)
ax.plot(range(1, r.n_frames + 1), gt_curve, "--", label="Ground truth", lw=2)
ax.set_xlabel("frame"); ax.set_ylabel("cumulative line crossings"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(out / "count_vs_gt.png", dpi=150)
print("saved", out / "count_vs_gt.png")
