"""Replay a glasses video through the vision plug-in and the coaching Session, as if the
phone were streaming it, and report what the backend would have done.

    .venv/bin/python scripts/replay_video.py clip.mp4 --fps 5 --out reports/replay_clip [--video]

Writes <out>/events.jsonl (every Session event), <out>/frames.jsonl (vision output per
frame) and optionally <out>/overlay.mp4. Frames are resized so the long side is 1280,
like the DAT HIGH stream.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cubevision.assemble import FaceObservation  # noqa: E402
from cubevision.solver.cfop import DEFAULT_SCHEME  # noqa: E402
from cubevision.tracker import Session  # noqa: E402
from cubevision.vision.decode import to_contract  # noqa: E402
from cubevision.vision.plugin import CubeVisionPlugin, VisionConfig, annotate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", type=Path, default=None)
    ap.add_argument("--video-out", action="store_true", help="also write an annotated overlay.mp4")
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    plugin = CubeVisionPlugin(a.models, VisionConfig(calibrate=a.calibrate))
    sess = Session(scheme=dict(DEFAULT_SCHEME))
    cap = cv2.VideoCapture(str(a.video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(src_fps / a.fps))
    writer = None
    fev = open(a.out / "events.jsonl", "w")
    ffr = open(a.out / "frames.jsonl", "w")
    n = i = 0
    ms = []
    phases = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if (i - 1) % step:
            continue
        h, w = frame.shape[:2]
        s = 1280 / max(h, w)
        frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])   # like the phone relay
        img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        res = plugin.process(img)
        ms.append(1000 * (time.perf_counter() - t0))
        faces = [to_contract(f) for f in res.faces]
        events = sess.on_frame([FaceObservation.from_dict(f) for f in faces])
        t = (i - 1) / src_fps
        ffr.write(json.dumps({"t": round(t, 2), "faces": faces, "ms": round(ms[-1], 1)}) + "\n")
        for ev in events:
            ev = {k: v for k, v in ev.items() if k != "snapshot"}
            fev.write(json.dumps({"t": round(t, 2), **ev}) + "\n")
            if ev.get("type") in ("scan_error", "solution", "scan_progress") and ev.get("say"):
                print(f"[{t:6.1f}s] {ev['type']}: {ev['say']}")
        phases.append(sess.snapshot().get("phase"))
        if a.video_out:
            ov = annotate(img, res)
            if writer is None:
                writer = cv2.VideoWriter(str(a.out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps,
                                         (ov.shape[1], ov.shape[0]))
            writer.write(ov)
        n += 1
    if writer:
        writer.release()
    fev.close()
    ffr.close()
    snap = sess.snapshot()
    summary = {"video": a.video.name, "frames": n, "median_ms": float(np.median(ms)) if ms else None,
               "frames_with_faces": sum(1 for line in open(a.out / "frames.jsonl") if json.loads(line)["faces"]),
               "final_phase": snap.get("phase"), "snapshot": snap}
    with open(a.out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k != "snapshot"}, indent=2))


if __name__ == "__main__":
    main()
