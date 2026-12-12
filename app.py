"""Streamlit dashboard:  streamlit run app.py"""
import json, tempfile
from pathlib import Path
import pandas as pd
import streamlit as st
from src.motcount.pipeline import Config, iter_process, COCO_PEOPLE_VEHICLES
from src.motcount.groundtruth import load_gt, count_line_crossings
from src.motcount.metrics import count_error

ROOT = Path(__file__).parent
st.set_page_config(page_title="Multi-Object Tracking & Counting", layout="wide")
st.title("Multi-Object Tracking & Counting")
st.caption("YOLOv8 detection → ByteTrack/BoT-SORT tracking → once-per-ID virtual-line counting")

with st.sidebar:
    st.header("Input")
    samples = sorted(p for p in (ROOT / "data").glob("*/*.mp4")) if (ROOT / "data").exists() else []
    src_choice = st.radio("Video source", ["Sample sequence", "Upload"], index=0 if samples else 1)
    video_path = None
    if src_choice == "Sample sequence" and samples:
        video_path = st.selectbox("Sequence", samples, format_func=lambda p: p.stem)
    else:
        up = st.file_uploader("Video (mp4/avi/mov)", type=["mp4", "avi", "mov", "mkv"])
        if up:
            tmp = Path(tempfile.gettempdir()) / up.name
            tmp.write_bytes(up.read()); video_path = tmp
    st.header("Detector & tracker")
    model = st.selectbox("YOLOv8 model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"], index=2)
    tracker = st.selectbox("Tracker", ["bytetrack", "botsort", "bytetrack_default"])
    target = st.selectbox("Count", list(COCO_PEOPLE_VEHICLES), index=0)
    conf = st.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05)
    st.header("Counting line")
    orient = st.radio("Orientation", ["horizontal", "vertical"], horizontal=True)
    frac = st.slider("Line position", 0.05, 0.95, 0.5, 0.05)
    max_frames = st.number_input("Max frames (0 = all)", 0, 100000, 0, step=100)
    manual = st.number_input("Manual count (optional, for comparison)", 0, 100000, 0)
    go = st.button("Run", type="primary", disabled=video_path is None)

c_video, c_stats = st.columns([3, 1])
frame_slot = c_video.empty()
m_count, m_in, m_out, m_active, m_ids = (c_stats.empty() for _ in range(5))
prog = st.progress(0.0)
chart_slot = st.empty()

if go and video_path:
    cfg = Config(model=model, tracker=tracker, conf=conf, classes=COCO_PEOPLE_VEHICLES[target], line_orientation=orient,
                 line_frac=frac, max_frames=int(max_frames) or None)
    out_mp4 = ROOT / "outputs" / f"{Path(video_path).stem}_dashboard.mp4"
    hist, result = [], None
    for i, (frame, s) in enumerate(iter_process(video_path, cfg, out_mp4)):
        if s.get("done"):
            result = s["result"]; break
        hist.append({"frame": s["frame"], "count": s["count"], "active": s["active"]})
        if i % 2 == 0:
            frame_slot.image(frame[:, :, ::-1], width="stretch")
        m_count.metric("Live count (line crossings)", s["count"])
        m_in.metric("In", s["in"]); m_out.metric("Out", s["out"])
        m_active.metric("Objects in frame", s["active"]); m_ids.metric("Track IDs created", s["unique_ids"])
        prog.progress(min(s["frame"] / s["total_frames"], 1.0) if s["total_frames"] else 0.0,
                      text=f"{s['fps']:.1f} FPS")
        if i % 15 == 0:
            chart_slot.line_chart(pd.DataFrame(hist).set_index("frame"))
    chart_slot.line_chart(pd.DataFrame(hist).set_index("frame"))
    frame_slot.empty()
    st.subheader("Tracked clip")
    st.video(str(result.out_video))
    st.subheader("Count report")
    rows = {"System count (line crossings)": result.line_count,
            "Raw unique track IDs": result.unique_ids_total,
            f"Confirmed IDs (≥{cfg.min_track_len} frames)": len(result.confirmed_ids(cfg.min_track_len))}
    gt_file = Path(video_path).parent / "gt" / "gt.txt"
    truth = None
    if gt_file.exists() and src_choice == "Sample sequence":
        gt = load_gt(gt_file)
        if cfg.max_frames:
            gt = {k: [o for o in v if o[0] <= cfg.max_frames] for k, v in gt.items()}
            gt = {k: v for k, v in gt.items() if v}
        truth = count_line_crossings(gt, *result.line).total
        rows["Ground-truth count (same line)"] = truth
    elif manual:
        truth = int(manual); rows["Manual count"] = truth
    st.table(pd.DataFrame({"value": rows}))
    if truth:
        e = count_error(result.line_count, truth)
        st.success(f"Counting accuracy {e['accuracy_pct']:.1f}%  (abs. error {e['abs_err']}, {e['pct_err']:.1f}%)")
    st.download_button("Download tracked video", Path(result.out_video).read_bytes(), file_name=Path(result.out_video).name)
else:
    st.info("Pick a video, choose a counting line, and press **Run**.")
