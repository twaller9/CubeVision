"""The CUBEVISION_VISION plug-in:  CUBEVISION_VISION=cubevision.vision.plugin:CubeVisionPlugin

Model files (default <backend>/models, override with CUBEVISION_MODELS):
    det.pt     stage 1, Ultralytics detect, class "cube"
    pose.pt    stage 2, Ultralytics pose, class "face", 16 keypoints
    colour.pt  colour CNN (colour.train_colour)
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .colour import ColourClassifier, SessionCalibrator, patch_lab
from .common import COLOURS, COLOUR_OF_FACE, CORNERS, CROP, OCCLUDED, default_model_dir
from .dataset import crop_image, crop_square
from .decode import DecodeConfig, FaceDet, decode, to_contract
from .geometry import face_homography, face_patches, unwarp_face

log = logging.getLogger("cubevision.vision")


@dataclass
class VisionConfig:
    det_imgsz: int | None = None   # None = the resolution the detector was trained at
    det_conf: float = 0.25
    pose_conf: float = 0.35
    kpt_conf: float = 0.3          # keypoints below this are ignored for the homography (if >= 4 remain)
    calibrate: bool = False        # per-session colour calibration from centres
    device: str = "cpu"
    decode: DecodeConfig = field(default_factory=DecodeConfig)


@dataclass
class FrameResult:
    faces: list[FaceDet]
    box: tuple[float, float, float, float] | None
    box_conf: float
    timings: dict[str, float]
    raw: list[FaceDet] = field(default_factory=list)   # stage-2 faces with colour probs, before decoding


class CubeVisionPlugin:
    def __init__(self, model_dir: str | Path | None = None, config: VisionConfig | None = None):
        from ultralytics import YOLO   # heavy import, keep lazy for the rest of the backend

        self.cfg = config or VisionConfig()
        if os.environ.get("CUBEVISION_CALIBRATE") == "1":
            self.cfg.calibrate = True
        d = Path(model_dir) if model_dir else default_model_dir()
        self.det = YOLO(str(d / "det.pt"), task="detect")
        self.pose = YOLO(str(d / "pose.pt"), task="pose")
        if self.cfg.det_imgsz is None:
            args = (getattr(self.det, "ckpt", None) or {}).get("train_args", {})
            self.cfg.det_imgsz = int(args.get("imgsz", 640))
        self.colour = ColourClassifier(d / "colour.pt", device=self.cfg.device)
        self.calib = SessionCalibrator()
        self.lock = threading.Lock()
        self.last: FrameResult | None = None
        self.last_image: np.ndarray | None = None
        # warm-up so the first real frame isn't slow
        self.process(np.full((1280, 720, 3), 114, np.uint8))
        self.colour(np.zeros((9, 32, 32, 3), np.uint8))
        log.info("CubeVisionPlugin loaded models from %s", d)

    # ------------------------------------------------------------------ contract
    def detect(self, jpeg: bytes) -> list[dict]:
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return []
        with self.lock:
            res = self.process(img)
            self.last, self.last_image = res, img
        return [to_contract(f) for f in res.faces]

    def reset(self):
        self.calib.reset()

    def debug_jpeg(self) -> bytes | None:
        """Annotated copy of the last processed frame (for the dashboard)."""
        with self.lock:
            if self.last is None or self.last_image is None:
                return None
            img = annotate(self.last_image, self.last)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None

    # ------------------------------------------------------------------ pipeline
    def process(self, img: np.ndarray) -> FrameResult:
        t = {}
        t0 = time.perf_counter()
        r = self.det.predict(img, imgsz=self.cfg.det_imgsz, conf=self.cfg.det_conf, verbose=False,
                             device=self.cfg.device)[0]
        t["stage1"] = time.perf_counter() - t0
        if r.boxes is None or not len(r.boxes):
            return FrameResult([], None, 0.0, t)
        i = int(r.boxes.conf.argmax())
        box = tuple(float(v) for v in r.boxes.xyxy[i].tolist())
        box_conf = float(r.boxes.conf[i])

        t1 = time.perf_counter()
        ox, oy, side = crop_square(box)
        crop = crop_image(img, ox, oy, side)
        p = self.pose.predict(crop, imgsz=CROP, conf=self.cfg.pose_conf, verbose=False, device=self.cfg.device)[0]
        t["stage2"] = time.perf_counter() - t1
        if p.keypoints is None or not len(p.boxes):
            return FrameResult([], box, box_conf, t)
        kxy = p.keypoints.xy.cpu().numpy() * (side / CROP) + [ox, oy]           # (n, 16, 2) full-image
        kcf = p.keypoints.conf.cpu().numpy() if p.keypoints.conf is not None else np.ones(kxy.shape[:2])
        scores = p.boxes.conf.cpu().numpy()

        t2 = time.perf_counter()
        dets, patches = [], []
        for xy, kc, s in zip(kxy, kcf, scores):
            w = kc >= self.cfg.kpt_conf
            H = face_homography(xy, w if w.sum() >= 6 else None)
            if H is None:
                continue
            ps = face_patches(unwarp_face(img, H))
            dets.append(FaceDet(lattice=xy.astype(np.float64), probs=np.zeros((9, 7)), score=float(s)))
            patches.append(ps)
        if not dets:
            return FrameResult([], box, box_conf, t)
        allp = np.concatenate(patches)
        probs = self.colour(allp)
        labs = patch_lab(allp) if self.cfg.calibrate else None
        if self.cfg.calibrate:
            probs = self.calib.apply(probs, labs)
        for k, d in enumerate(dets):
            d.probs = probs[9 * k:9 * k + 9].astype(np.float64)
            d.patch_idx = k                                                      # type: ignore[attr-defined]
        t["colour"] = time.perf_counter() - t2

        raw = [FaceDet(lattice=d.lattice.copy(), probs=d.probs.copy(), score=d.score) for d in dets]
        t3 = time.perf_counter()
        faces = decode(dets, self.cfg.decode)
        t["decode"] = time.perf_counter() - t3
        if self.cfg.calibrate and labs is not None:
            for f in faces:
                if not f.center_inferred and f.probs[4][OCCLUDED] < 0.2:
                    # f.probs was re-indexed upright by decode; the centre stays index 4
                    k = f.patch_idx                                              # type: ignore[attr-defined]
                    self.calib.update(COLOURS.index(COLOUR_OF_FACE[f.letter]), labs[9 * k + 4])
        t["total"] = time.perf_counter() - t0
        return FrameResult(faces, box, box_conf, t, raw)


# ---------------------------------------------------------------------- debug overlay
_BGR = {"W": (245, 245, 245), "Y": (0, 220, 255), "R": (30, 30, 220), "O": (0, 140, 255),
        "G": (60, 200, 60), "B": (220, 110, 20), "?": (128, 128, 128)}


def annotate(img: np.ndarray, res: FrameResult) -> np.ndarray:
    out = img.copy()
    if res.box:
        x0, y0, x1, y1 = (int(v) for v in res.box)
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 0), 2)
        cv2.putText(out, f"cube {res.box_conf:.2f}", (x0, max(15, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 0), 1, cv2.LINE_AA)
    for f in res.faces:
        lat = np.asarray(f.lattice)
        q = lat[list(CORNERS)].astype(int)
        cv2.polylines(out, [q.reshape(-1, 1, 2)], True, (255, 0, 255), 2)
        cv2.line(out, tuple(lat[0].astype(int)), tuple(lat[3].astype(int)), (0, 255, 255), 3)   # top edge
        H = face_homography(lat)
        for r in range(3):
            for c in range(3):
                ch = f.grid[r][c]
                if H is None:
                    continue
                pt = H @ np.array([(c + 0.5) * 32, (r + 0.5) * 32, 1.0])
                x, y = int(pt[0] / pt[2]), int(pt[1] / pt[2])
                cv2.circle(out, (x, y), 7, _BGR[ch], -1)
                cv2.circle(out, (x, y), 7, (0, 0, 0), 1)
                if ch == "?":
                    cv2.putText(out, "?", (x - 4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        c = lat[list(CORNERS)].mean(0).astype(int)
        tag = f"{f.letter}{'*' if f.center_inferred else ''}{'' if f.k_abs is None else ' r' + str(f.k_abs)}"
        cv2.putText(out, tag, (c[0] + 10, c[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, tag, (c[0] + 10, c[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    ms = res.timings.get("total", 0) * 1000
    cv2.putText(out, f"{len(res.faces)} faces  {ms:.0f} ms", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(out, f"{len(res.faces)} faces  {ms:.0f} ms", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)
    return out
