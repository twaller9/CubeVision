"""Convert the Blender renders (renders/{images,labels}) into training sets:

    <out>/det/{images,labels}/{split}/     stage 1: full frames (symlinks) + YOLO boxes
    <out>/pose/{images,labels}/{split}/    stage 2: square cube crops + 16-kpt face lattices
    <out>/patches/{split}/shard_*.npz      colour CNN: 32x32 sticker patches + class
    <out>/det.yaml, <out>/pose.yaml

Usage:
    python -m cubevision.vision.dataset --renders data/rubiks_synth_40k/renders --out data/vision \\
        --train 0:36000 --val 37000:38000 --test 38000:40000
"""
from __future__ import annotations

import argparse
import json
import os
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from ..cube import NORMALS
from .common import (COLOURS, CROP, CROP_MARGIN, FLIP_IDX, LATTICE_ROTS, OCCLUDED, upright_rotation)
from .geometry import face_homography, face_patches, unwarp_face

FACE_HALF_MM = 28.0
MIN_FACE_COS = 0.17          # faces seen more edge-on than ~80 deg are not labelled
VIS_COLOUR = 0.75            # patch labelled with its colour above this visible fraction
VIS_OCCLUDED = 0.25          # patch labelled "occluded" below this visible fraction


# ----------------------------------------------------------------------------- labels
def load_label(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def face_cos(lbl: dict, face: str) -> float:
    """cos of the angle between the face normal and the ray to the camera."""
    R = np.asarray(lbl["cube"]["R"], dtype=np.float64)
    t = np.asarray(lbl["cube"]["t"], dtype=np.float64)
    n = R @ np.asarray(NORMALS[face], dtype=np.float64)
    c = R @ (np.asarray(NORMALS[face], dtype=np.float64) * FACE_HALF_MM) + t
    return float(-n @ c / (np.linalg.norm(c) + 1e-9))


def cube_box(lbl: dict, W: int, H: int) -> tuple[float, float, float, float] | None:
    """Full cube silhouette box (incl. parts under fingers) = extent of the lattices of
    every camera-facing face, clipped to the image."""
    pts = np.array([p[:2] for f in lbl["faces"] for p in f["lattice"]], dtype=np.float64)
    if not len(pts):
        return None
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    x0, x1 = np.clip([x0, x1], 0, W - 1)
    y0, y1 = np.clip([y0, y1], 0, H - 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return float(x0), float(y0), float(x1), float(y1)


def labelled_faces(lbl: dict) -> list[dict]:
    """Faces worth detecting: not too edge-on and at least partly visible."""
    out = []
    for f in lbl["faces"]:
        if face_cos(lbl, f["face"]) < MIN_FACE_COS:
            continue
        if max(s["visible_frac"] for s in f["stickers"]) < 0.3:
            continue
        out.append(f)
    return out


def canonical_lattice(lattice: list) -> tuple[np.ndarray, int]:
    """(16,3) lattice re-indexed so row 0 is the top edge in the image, and k used."""
    arr = np.asarray(lattice, dtype=np.float64)
    k = upright_rotation(arr[:, :2])
    return arr[LATTICE_ROTS[k]], k


# ----------------------------------------------------------------------------- crops
def crop_square(box, jitter: random.Random | None = None):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * CROP_MARGIN
    if jitter is not None:
        side *= jitter.uniform(0.9, 1.25)
        cx += jitter.uniform(-0.08, 0.08) * side
        cy += jitter.uniform(-0.08, 0.08) * side
    return cx - side / 2, cy - side / 2, side


def crop_image(img: np.ndarray, ox: float, oy: float, side: float, size: int = CROP) -> np.ndarray:
    s = size / side
    M = np.array([[s, 0, -ox * s], [0, s, -oy * s]], dtype=np.float64)
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))


# ----------------------------------------------------------------------------- worker
def _link(src: Path, dst: Path):
    """Symlink, else hardlink (Windows without developer mode), else copy."""
    try:
        os.symlink(src, dst)
    except OSError:
        try:
            os.link(src, dst)
        except OSError:
            import shutil
            shutil.copyfile(src, dst)


def _work(args):
    (idx, renders, out, split, do_pose, do_patch, seed) = args
    rng = random.Random(seed * 1000003 + idx)
    stem = f"{idx:06d}"
    lbl_path = Path(renders) / "labels" / f"{stem}.json"
    img_path = Path(renders) / "images" / f"{stem}.jpg"
    if not lbl_path.exists() or not img_path.exists():
        return None
    lbl = load_label(lbl_path)
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    H, W = img.shape[:2]
    out = Path(out)
    box = cube_box(lbl, W, H)

    # stage 1: symlink + box
    dimg = out / "det" / "images" / split / f"{stem}.jpg"
    if not dimg.exists():
        _link(img_path.resolve(), dimg)
    with open(out / "det" / "labels" / split / f"{stem}.txt", "w") as f:
        if box:
            x0, y0, x1, y1 = box
            f.write(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")

    faces = labelled_faces(lbl)
    if do_pose and box:
        ox, oy, side = crop_square(box, rng if split == "train" else None)
        crop = crop_image(img, ox, oy, side)
        cv2.imwrite(str(out / "pose" / "images" / split / f"{stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        s = CROP / side
        lines = []
        for fc in faces:
            lat, _ = canonical_lattice(fc["lattice"])
            xy = (lat[:, :2] - [ox, oy]) * s
            inside = (xy[:, 0] >= 0) & (xy[:, 0] < CROP) & (xy[:, 1] >= 0) & (xy[:, 1] < CROP) & (lat[:, 2] > 0)
            if inside.sum() < 4:
                continue
            bx0, by0 = np.clip(xy.min(0), 0, CROP - 1)
            bx1, by1 = np.clip(xy.max(0), 0, CROP - 1)
            if bx1 - bx0 < 4 or by1 - by0 < 4:
                continue
            kp = []
            for (x, y), v in zip(xy, inside):
                kp += [x / CROP, y / CROP, 2] if v else [0.0, 0.0, 0]
            lines.append("0 {:.6f} {:.6f} {:.6f} {:.6f} ".format(
                (bx0 + bx1) / 2 / CROP, (by0 + by1) / 2 / CROP, (bx1 - bx0) / CROP, (by1 - by0) / CROP)
                + " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in kp))
        with open(out / "pose" / "labels" / split / f"{stem}.txt", "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

    patches, classes = [], []
    if do_patch:
        for fc in faces:
            lat = np.asarray(fc["lattice"], dtype=np.float64)[:, :2].copy()
            cell = np.linalg.norm(lat[0] - lat[15]) / (3 * 1.414)
            if split == "train":   # mimic keypoint error of stage 2
                lat += np.random.default_rng(rng.randrange(1 << 30)).normal(0, 0.06 * cell, lat.shape)
                lat += np.random.default_rng(rng.randrange(1 << 30)).normal(0, 0.06 * cell, (1, 2))
            Hm = face_homography(lat)
            if Hm is None:
                continue
            ps = face_patches(unwarp_face(img, Hm))
            for st, p in zip(fc["stickers"], ps):
                v = st["visible_frac"]
                if v >= VIS_COLOUR:
                    cls = COLOURS.index(st["color"])
                elif v <= VIS_OCCLUDED:
                    cls = OCCLUDED
                else:
                    continue
                patches.append(p)
                classes.append(cls)
    return idx, (np.stack(patches) if patches else None), np.asarray(classes, np.int8)


def parse_range(s: str) -> range:
    a, b = s.split(":")
    return range(int(a), int(b))


def build(renders: Path, out: Path, splits: dict[str, range], workers: int = os.cpu_count() or 4,
          pose: bool = True, patch: dict[str, int] | None = None, seed: int = 0, shard: int = 2000):
    """patch: split -> keep patches of every n-th image (0 = none)."""
    patch = patch or {s: 1 for s in splits}
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("det/images", "det/labels", "pose/images", "pose/labels"):
        for s in splits:
            (out / sub / s).mkdir(parents=True, exist_ok=True)
    for s in splits:
        (out / "patches" / s).mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        for s, rg in splits.items():
            every = patch.get(s, 0)
            jobs = [(i, str(renders), str(out), s, pose, bool(every) and (i - rg.start) % every == 0, seed) for i in rg]
            buf_x, buf_y, n_shard, done = [], [], 0, 0
            for res in pool.imap_unordered(_work, jobs, chunksize=16):
                done += 1
                if res and res[1] is not None:
                    buf_x.append(res[1])
                    buf_y.append(res[2])
                if sum(len(x) for x in buf_x) >= shard * 20 or (done == len(jobs) and buf_x):
                    np.savez(out / "patches" / s / f"shard_{n_shard:04d}.npz", x=np.concatenate(buf_x),
                             y=np.concatenate(buf_y))
                    n_shard += 1
                    buf_x, buf_y = [], []
                if done % 2000 == 0:
                    print(f"[{s}] {done}/{len(jobs)}", flush=True)
            print(f"[{s}] done: {done} images, {n_shard} patch shards", flush=True)
    names = [s for s in ("train", "val", "test") if s in splits]
    for task, extra in (("det", ""), ("pose", f"kpt_shape: [16, 3]\nflip_idx: {FLIP_IDX}\n")):
        with open(out / f"{task}.yaml", "w") as f:
            f.write(f"path: {(out / task).resolve()}\n")
            for s in names:
                f.write(f"{s}: images/{s}\n")
            if "val" not in splits and "test" in splits:
                f.write("val: images/test\n")
            f.write("names:\n  0: " + ("cube" if task == "det" else "face") + "\n" + extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--renders", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", default="0:36000")
    ap.add_argument("--val", default="37000:38000")
    ap.add_argument("--test", default="38000:40000")
    ap.add_argument("--patch-every", type=int, default=1, help="keep train patches from every n-th image")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    splits = {"train": parse_range(a.train), "val": parse_range(a.val), "test": parse_range(a.test)}
    build(a.renders, a.out, splits, a.workers, patch={"train": a.patch_every, "val": 1, "test": 1})


if __name__ == "__main__":
    main()
