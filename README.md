# Multi-Object Tracking & Counting From Video

Detect, track and count moving objects (people by default; vehicles supported) **without double-counting**.

```
video ─► YOLOv8 detector ─► ByteTrack (persistent IDs) ─► virtual-line counter (each ID counted once) ─► Streamlit dashboard
```

* **Detector:** YOLOv8 (pretrained COCO, class filter `person` / vehicles) — see `REPORT.md` for why.
* **Tracker:** ByteTrack (tuned `configs/bytetrack.yaml`); BoT-SORT and an untuned ByteTrack are included for ablation.
* **Counting:** `src/motcount/counting.py` — a track ID is added to a `counted` dict the first time its path
  *segment* intersects the line, so jitter, occlusion-and-recovery under the same ID, or re-crossing never counts twice.
  Direction (in/out) is derived from the side of the line it lands on.
* **Evaluation:** count vs ground truth (the same line applied to MOT-Challenge `gt.txt`), plus MOTA / IDF1 / ID switches.

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows (use source .venv/bin/activate on Linux/Mac)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # or the CPU build
pip install -r requirements.txt

python scripts/download_data.py TUD-Stadtmitte           # pulls one MOT15 sequence (range requests, not the 1.3 GB zip)
python scripts/download_data.py PETS09-S2L1

# CLI: detect + track + count, annotated video, MOT-format tracks, JSON summary, comparison with ground truth
python run.py data/PETS09-S2L1/PETS09-S2L1.mp4 --gt data/PETS09-S2L1/gt/gt.txt --orient vertical

# Dashboard
streamlit run app.py
```

Own video: `python run.py my.mp4 --orient horizontal --line 0.6 --manual-count 17`
(only film where nobody is identifiable without consent).
`--target vehicles` counts cars/motorbikes/buses/trucks.

## Layout

| path | purpose |
|---|---|
| `src/motcount/pipeline.py` | detect→track→count generator, annotation, H.264 export |
| `src/motcount/counting.py` | once-only line counter |
| `src/motcount/groundtruth.py`, `metrics.py` | GT loading / reference count, MOTA·IDF1, count error |
| `run.py` | CLI |
| `app.py` | Streamlit dashboard (live frames, live count, chart, tracked clip, count report) |
| `scripts/ablation.py` | detector × tracker comparison table |
| `scripts/make_figures.py` | count-vs-ground-truth curve |
| `configs/` | tracker settings |
| `tests/` | unit tests for the counter (`pytest tests`) |
| `REPORT.md` | write-up: choices, count report, failure cases |

Results and the full report are in `REPORT.md` and `outputs/report/`.

## Results (YOLOv8m + tuned ByteTrack)

| Sequence | GT count | System | Accuracy | MOTA | IDF1 |
|---|---|---|---|---|---|
| TUD-Stadtmitte (179 fr) | 2 | 2 | 100 % | 80.5 | 80.3 |
| PETS09-S2L1 (795 fr) | 18 | 22 | 77.8 % | 81.7 | 76.2 |

The 4 extra PETS counts are all the *same person re-counted after a tracker ID break* (not false objects).
Optional ID re-linking was tried and is fragile (13�22 depending on parameters) � off by default; see `REPORT.md` �6.
