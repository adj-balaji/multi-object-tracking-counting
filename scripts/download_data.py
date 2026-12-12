"""Fetch ONE MOT Challenge sequence (frames + ground truth) without downloading the whole 1.3 GB zip.

Uses HTTP range requests (remotezip) against the public MOT15 archive, then stitches the frames into an mp4.
Usage: python scripts/download_data.py [SEQUENCE]   (default: TUD-Stadtmitte)
"""
import configparser, sys
from pathlib import Path
import cv2

URL = "https://motchallenge.net/data/MOT15.zip"
DATA = Path(__file__).resolve().parents[1] / "data"


def main(seq: str = "TUD-Stadtmitte"):
    from remotezip import RemoteZip
    out = DATA / seq
    out.mkdir(parents=True, exist_ok=True)
    with RemoteZip(URL) as z:
        names = [n for n in z.namelist() if f"/{seq}/" in n and not n.endswith("/")]
        if not names:
            raise SystemExit(f"{seq} not found. Try: {sorted({n.split('/')[2] for n in z.namelist() if n.count('/')>=3})[:20]}")
        for n in names:
            dest = out / n.split(f"/{seq}/")[1]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(z.read(n))
    ini = configparser.ConfigParser(); ini.read(out / "seqinfo.ini")
    fps = float(ini["Sequence"]["frameRate"])
    frames = sorted((out / "img1").glob("*.jpg"))
    h, w = cv2.imread(str(frames[0])).shape[:2]
    vw = cv2.VideoWriter(str(out / f"{seq}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(cv2.imread(str(f)))
    vw.release()
    print(f"OK {seq}: {len(frames)} frames @ {fps} fps, {w}x{h} -> {out / (seq + '.mp4')}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
