"""Build the per-frame vision cache used by scripts/scan_eval.py.

Two steps (both resumable):

    # 1. decode every 3rd frame of the video (10 fps) and write the live-stream variants as
    #    JPEG q75 (what the phone relay sends): centre 9:16 crop or plain resize, 504x896 / 720x1280
    .venv/bin/python scripts/scan_eval_cache.py extract ../../5min-cube-rotations.mp4 --out ../../data/eval5min

    # 2. run the networks (stage 1 + stage 2 + colour CNN, no decoding) on every frame of a variant
    .venv/bin/python scripts/scan_eval_cache.py infer --out ../../data/eval5min --variant crop720 [--threads 4]

The cache (<out>/cache/<variant>.pkl) holds, per frame, `CubeVisionPlugin.infer_raw` output
(cube box, every stage-2 face with its lattice, keypoint confidences, score, 9x7 colour
probabilities and centre Lab values) at permissive thresholds, so `scan_eval.py` can
re-run decode + assembly + the Session in seconds with any thresholds.
"""
from __future__ import annotations

import argparse
import pickle
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VARIANTS = {   # name -> (mode, width, height)
    "crop504": ("crop", 504, 896), "crop720": ("crop", 720, 1280),
    "resize504": ("resize", 504, 896), "resize720": ("resize", 720, 1280),
}
STEP = 3          # keep every 3rd source frame (30 fps -> 10 fps)
JPEG_Q = 75       # GlassesController.kt: FrameEncoder.i420ToJpeg(..., 75)


def make_variant(frame: np.ndarray, mode: str, w: int, h: int) -> np.ndarray:
    H, W = frame.shape[:2]
    if mode == "crop":
        if W / H > w / h:                       # too wide: crop the sides
            cw = round(H * w / h)
            x0 = (W - cw) // 2
            frame = frame[:, x0:x0 + cw]
        else:                                   # too tall: crop top/bottom
            ch = round(W * h / w)
            y0 = (H - ch) // 2
            frame = frame[y0:y0 + ch]
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)


def extract(video: Path, out: Path):
    W, H = (int(v) for v in subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(video)]).decode().strip().split(","))
    for v in VARIANTS:
        (out / "frames" / v).mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                            stdout=subprocess.PIPE, bufsize=W * H * 3)
    n = 0
    t0 = time.time()
    while True:
        buf = proc.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        if n % STEP == 0:
            frame = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            for v, (mode, w, h) in VARIANTS.items():
                p = out / "frames" / v / f"{n:05d}.jpg"
                if not p.exists():
                    cv2.imwrite(str(p), make_variant(frame, mode, w, h), [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        n += 1
        if n % 900 == 0:
            print(f"{n} frames ({time.time() - t0:.0f}s)", flush=True)
    proc.wait()
    print(f"done: {n} source frames")


def infer(out: Path, variant: str, threads: int, models: Path | None, limit: int | None, stride: int = 1):
    import torch
    torch.set_num_threads(threads)
    from cubevision.vision.plugin import CubeVisionPlugin, VisionConfig

    cfg = VisionConfig(det_conf=0.1, pose_conf=0.1, track_box=False)
    plugin = CubeVisionPlugin(models, cfg)
    plugin.keep_patches = True
    torch.set_num_threads(threads)
    frames = sorted((out / "frames" / variant).glob("*.jpg"))
    frames = [p for p in frames if int(p.stem) % (STEP * stride) == 0][:limit]
    cache_p = out / "cache" / f"{variant}.pkl"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache = pickle.load(open(cache_p, "rb")) if cache_p.exists() else {"variant": variant, "frames": {}}
    t0 = time.time()
    done = 0
    for p in frames:
        fi = int(p.stem)
        if fi in cache["frames"]:
            continue
        img = cv2.imread(str(p))
        cache["frames"][fi] = plugin.infer_raw(img)
        done += 1
        if done % 50 == 0:
            pickle.dump(cache, open(cache_p, "wb"))
            print(f"{variant}: {len(cache['frames'])}/{len(frames)} ({time.time() - t0:.0f}s)", flush=True)
    pickle.dump(cache, open(cache_p, "wb"))
    print(f"{variant}: done, {len(cache['frames'])} frames in {time.time() - t0:.0f}s")


def reprobe(out: Path, variant: str, models: list[Path], split: float | None, suffix: str, threads: int):
    """Re-run only the colour CNN on the cached patches with other weights -> cache/<variant>@<suffix>.pkl.
    With two models and --split S: frames before S seconds get the SECOND model's probabilities and
    frames after get the FIRST one's (2-fold: each half is scored by the model trained on the other)."""
    import torch
    torch.set_num_threads(threads)
    from cubevision.vision.colour import ColourClassifier
    clfs = [ColourClassifier(m) for m in models]
    cache = pickle.load(open(out / "cache" / f"{variant}.pkl", "rb"))
    for fi, raw in cache["frames"].items():
        if raw.patches is None or not raw.faces:
            continue
        clf = clfs[0] if len(clfs) == 1 or fi / 30 >= split else clfs[1]
        probs = clf(raw.patches)
        for k, d in enumerate(raw.faces):
            d.probs = probs[9 * k:9 * k + 9].astype(np.float64)
    cache["colour_models"] = [str(m) for m in models]
    pickle.dump(cache, open(out / "cache" / f"{variant}@{suffix}.pkl", "wb"))
    print(f"wrote {variant}@{suffix}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("video", type=Path)
    e.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("infer")
    i.add_argument("--out", type=Path, required=True)
    i.add_argument("--variant", choices=list(VARIANTS), required=True)
    i.add_argument("--threads", type=int, default=4)
    i.add_argument("--models", type=Path, default=None, help="default: backend/models/cpu like the server on CPU")
    i.add_argument("--limit", type=int, default=None)
    i.add_argument("--stride", type=int, default=1, help="only every n-th extracted frame (2 = 5 fps, 5 = 2 fps)")
    r = sub.add_parser("reprobe")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--variant", required=True)
    r.add_argument("--colour", type=Path, nargs="+", required=True)
    r.add_argument("--split", type=float, default=None)
    r.add_argument("--suffix", required=True)
    r.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "reprobe":
        reprobe(a.out, a.variant, a.colour, a.split, a.suffix, a.threads)
        return
    if a.cmd == "extract":
        extract(a.video, a.out)
    else:
        models = a.models or Path(__file__).resolve().parents[1] / "models" / "cpu"
        infer(a.out, a.variant, a.threads, models, a.limit, a.stride)


if __name__ == "__main__":
    main()
