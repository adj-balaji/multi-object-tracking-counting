# Multi-Object Tracking & Counting From Video — Write-up

## 1. Task and system
Count people crossing a line in video **without double-counting**. Pipeline: OpenCV frame reader → YOLOv8 detector (COCO `person`) → ByteTrack (persistent IDs) → virtual-line counter (each ID counted at most once) → Streamlit dashboard (live count, live frames, count-vs-time chart, tracked clip, count report).

Data: two public MOT Challenge (MOT15) sequences with released ground truth — **TUD-Stadtmitte** (179 frames, 640×480, 25 fps) and **PETS09-S2L1** (795 frames, 768×576, 7 fps). The "true count" is obtained by running the *same* line-crossing rule over the annotated `gt.txt` trajectories, so the comparison is system-vs-annotation under an identical definition (a person is counted when the bottom-centre of their box first crosses the line). The CLI also accepts `--manual-count N` for a hand count on your own video. Hardware: RTX 3050 laptop GPU.

Counting lines were fixed before running: vertical at 50 % width for TUD (people walk sideways), horizontal at 50 % height for PETS.

## 2. Count report (system vs ground truth)

| Sequence | Frames | GT count | System count | Abs. error | Count accuracy | MOTA | IDF1 | ID switches | IDs created / true people |
|---|---|---|---|---|---|---|---|---|---|
| TUD-Stadtmitte | 179 | 2 | **2** | 0 | **100 %** | 80.5 | 80.3 | 10 | 18 / 10 |
| PETS09-S2L1 | 795 | 18 | **22** | +4 | **77.8 %** | 81.7 | 76.2 | 16 | 31 / 19 |

(Settings: YOLOv8m, tuned ByteTrack, conf 0.25, 960 px. Direction split on PETS: 5 in / 17 out.) TUD has only two crossings, so 100 % there says little; **PETS is the meaningful test and the honest headline is 77.8 %**. Figure: `outputs/report/count_vs_gt.png` — the system curve tracks ground truth early and drifts upward, gaining one extra count at a time.

## 3. Why these choices
**Detector — YOLOv8 (pretrained, no fine-tuning).** Free, one-line install, very good pedestrian recall out of the box, and a speed/accuracy ladder (n/s/m). MOT-style fine-tuning was not needed: recall on PETS was 94 %. *Ablation (PETS, ByteTrack-tuned):* n → MOTA 72.3, 38 FPS; s → 81.2, 24 FPS; m → 81.7, 10.6 FPS. Going n→s buys ~9 MOTA points; s→m buys 0.5 for 2.2× the cost. **The data therefore favour YOLOv8s for real-time use**; the repo defaults to YOLOv8m only because offline accuracy was the priority, and it is a one-flag change.

**Tracker — ByteTrack.** Tracking-by-detection with Kalman motion + IoU matching. Its second association pass keeps *low-confidence* detections, which is exactly what partially occluded people produce, so tracks survive occlusion instead of dying and restarting. No appearance network → cheap, no training. Compared with DeepSORT it needs no ReID model; compared with SORT it handles low-score boxes. I raised `track_buffer` 30→60 and `new_track_thresh` 0.25→0.40 (fewer spurious new IDs). Ablation (PETS): untuned ByteTrack created 36–45 IDs, tuned 31–38 (truth: 19), MOTA/IDF1 equal or better in every detector row. BoT-SORT (camera-motion compensation) was marginally better on some metrics (YOLOv8m: IDsw 13 vs 16, MOTA 82.2 vs 81.7; count 21 vs 22) but slower; the differences are within one person and not significant on a single sequence. Full tables: `outputs/report/ablation_*.md`.

**Counting rule.** A track is counted the first time the *segment* between its previous and current position intersects the line (robust to fast movers that skip over the line between frames), then its ID is stored so jitter on the line or lost-and-recovered tracks never count twice. Bottom-centre of the box (feet) is used so a tall box centre does not cross early.

## 4. Robustness: occlusion and re-entry
* **Short occlusions: survived.** On PETS, 17 of 19 people are "mostly tracked" and none "mostly lost"; recall 94 %. ByteTrack's buffer re-attaches the same ID after typical short occlusions (poles, other people).
* **Re-entry / long occlusion: not solved.** A new ID is issued when the buffer expires or the Kalman prediction drifts. PETS: 83 fragmentations, 16 ID switches, 31 IDs for 19 people.
* **Direct cause of the count error (verified).** I matched every counted track to ground-truth identities by box overlap. All 4 extra counts are **the same person counted under a new ID after a track break**: GT person 9 was counted 3× (IDs 2, 19, 30), GT persons 15 and 1 twice each. There were no false-positive-object counts. So the once-per-ID rule works; the weakness is ID *fragmentation upstream*, as the brief anticipates.

## 5. Failure cases (known)
1. **ID fragmentation after occlusion/stopping** — the dominant error above (+4 on PETS). Pedestrians who stand near the line and later cross again are most at risk.
2. **Crowd/overlap ID swaps** — 10 switches on TUD where two people cross paths.
3. **Low frame rate** (PETS is 7 fps): large inter-frame motion breaks the constant-velocity Kalman assumption.
4. **Detector misses/false positives** — PETS shows 544 false positives against 257 misses. I did not verify the cause; a likely contributor is detections of people the annotation does not label, which would hurt MOTA more than the line count.
5. **Line placement sensitivity** — counts depend on where the line is; people walking along the line produce ambiguous crossings.
6. **Static-camera assumption** — tracker is not tuned for moving cameras (BoT-SORT's motion compensation is included for that).

## 6. An attempted fix, reported honestly
I added optional **ID re-linking** (`--relink-gap`, `--relink-radius`): a new ID appearing near where a recently lost ID vanished inherits that ID for counting. PETS results depend strongly on the two parameters:

| gap (frames), radius (box heights) | system count (GT = 18) |
|---|---|
| off (default) | 22 |
| 90, 1.0 | 13 (over-merges distinct people) |
| 60, 0.15 | 20 |
| 30, 0.5 | 17 |
| 45, 0.3 | 18 |

The 18 at (45, 0.3) was found **by sweeping on the evaluation sequence itself**, so it is optimistic and I do *not* claim it as the result; the spread (13–22) shows the heuristic is fragile. It stays **off by default**, and the reported numbers above use the untuned counter. On TUD the two settings I tried (90/1.0 and 45/0.3) both gave 2/2. A proper evaluation would tune on one sequence and test on another (e.g. MOT17), or use an appearance-ReID tracker.

## 7. Limitations of the evidence
Two short sequences, one line each, one run each (deterministic given the weights, but no confidence intervals). The count differences between ablation rows (21 vs 22) equal one person and should not be over-read. Counts depend on the same-line GT definition rather than a human tally. Not tested on vehicles, night scenes or moving cameras.

## 8. Reproduce
See `README.md`. `python run.py data/PETS09-S2L1/PETS09-S2L1.mp4 --gt data/PETS09-S2L1/gt/gt.txt --orient horizontal`, `python scripts/ablation.py …`, `streamlit run app.py`. Annotated clips are in `outputs/demo/`.
