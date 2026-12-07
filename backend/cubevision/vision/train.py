"""Train all three models and install them into the model dir.

    python -m cubevision.vision.train --data ../../data/vision --preset gpu
    python -m cubevision.vision.train --data ../../data/vision --preset cpu --stages det,pose,colour

Presets (override any field with --set key=value, e.g. --set pose_epochs=40):
    cpu  ~1 h on a 16-core laptop: subsets of the data, nano models, time-boxed
    gpu  full data, RTX 3070 class GPU (8 GB): a few hours
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from .common import CROP, default_model_dir

PRESETS = {
    "cpu": dict(device="cpu", workers=8,
                det_model="yolo11n.pt", det_imgsz=416, det_fraction=0.1, det_epochs=8, det_batch=16, det_hours=0.33,
                pose_model="yolo11n-pose.pt", pose_fraction=0.2, pose_epochs=10, pose_batch=32, pose_hours=0.42,
                colour_epochs=4, colour_max=150_000, colour_hours=0.15),
    "gpu": dict(device=0, workers=8,
                det_model="yolo11n.pt", det_imgsz=640, det_fraction=1.0, det_epochs=40, det_batch=32, det_hours=0,
                pose_model="yolo11s-pose.pt", pose_fraction=1.0, pose_epochs=120, pose_batch=64, pose_hours=0,
                colour_epochs=20, colour_max=0, colour_hours=0),
}


def _yolo_common(p: dict) -> dict:
    return dict(device=p["device"], workers=p["workers"], plots=True, exist_ok=True, verbose=True, patience=0,
                cache=False, amp=p["device"] != "cpu")


def train_det(data: Path, runs: Path, p: dict) -> Path:
    from ultralytics import YOLO
    m = YOLO(p["det_model"])
    kw = dict(data=str(data / "det.yaml"), imgsz=p["det_imgsz"], epochs=p["det_epochs"], batch=p["det_batch"],
              fraction=p["det_fraction"], project=str(runs), name="det",
              # colour of the cube doesn't matter for detection; geometry/lighting do
              hsv_h=0.3, hsv_s=0.6, hsv_v=0.5, degrees=10, scale=0.5, mosaic=1.0, close_mosaic=2,
              **_yolo_common(p))
    if p["det_hours"]:
        kw["time"] = p["det_hours"]
    m.train(**kw)
    return runs / "det" / "weights" / "best.pt"


def train_pose(data: Path, runs: Path, p: dict) -> Path:
    from ultralytics import YOLO
    from .symloss import SymPoseTrainer, to_plain_checkpoint
    m = YOLO(p["pose_model"])
    kw = dict(data=str(data / "pose.yaml"), imgsz=CROP, epochs=p["pose_epochs"], batch=p["pose_batch"],
              fraction=p["pose_fraction"], project=str(runs), name="pose",
              hsv_h=0.1, hsv_s=0.5, hsv_v=0.4, degrees=25, translate=0.08, scale=0.25, fliplr=0.5,
              mosaic=0.3, close_mosaic=3, pose=12.0, **_yolo_common(p))
    if p["pose_hours"]:
        kw["time"] = p["pose_hours"]
    m.train(trainer=SymPoseTrainer, **kw)
    best = runs / "pose" / "weights" / "best.pt"
    to_plain_checkpoint(best)
    return best


def train_col(data: Path, runs: Path, p: dict) -> Path:
    from .colour import train_colour
    out = runs / "colour" / "colour.pt"
    train_colour(data / "patches", out, epochs=p["colour_epochs"], max_train=p["colour_max"] or None,
                 device="cpu" if p["device"] == "cpu" else "cuda",
                 time_budget_s=p["colour_hours"] * 3600 if p["colour_hours"] else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="output dir of cubevision.vision.dataset")
    ap.add_argument("--preset", choices=PRESETS, default="gpu")
    ap.add_argument("--stages", default="det,pose,colour")
    ap.add_argument("--runs", type=Path, default=None, help="training runs dir (default <data>/runs-<preset>)")
    ap.add_argument("--models", type=Path, default=None, help="where to install det.pt/pose.pt/colour.pt")
    ap.add_argument("--set", nargs="*", default=[], help="override preset fields, key=value")
    a = ap.parse_args()
    p = dict(PRESETS[a.preset])
    for kv in a.set:
        k, v = kv.split("=", 1)
        p[k] = type(p[k])(v) if k in p and not isinstance(p[k], str) else v
    runs = (a.runs or a.data / f"runs-{a.preset}").resolve()
    models = a.models or default_model_dir()
    models.mkdir(parents=True, exist_ok=True)
    log = {"preset": a.preset, "params": p, "stages": {}}
    for st in a.stages.split(","):
        t0 = time.time()
        src = {"det": train_det, "pose": train_pose, "colour": train_col}[st](a.data.resolve(), runs, p)
        dst = models / {"det": "det.pt", "pose": "pose.pt", "colour": "colour.pt"}[st]
        shutil.copy(src, dst)
        log["stages"][st] = {"seconds": round(time.time() - t0), "weights": str(dst)}
        print(f"== {st} done in {time.time() - t0:.0f}s -> {dst}", flush=True)
    with open(runs / f"train_log_{int(time.time())}.json", "w") as f:
        json.dump(log, f, indent=2, default=str)


if __name__ == "__main__":
    main()
