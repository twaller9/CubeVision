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

from .colour import ColourClassifier, SessionCalibrator, patch_lab, RedOrangeSplit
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
    reject_screen: bool = True     # ignore a small cube on a dark surround: the web app's cube on a monitor
    screen_max_width: float = 0.2  # ...only boxes narrower than this share of the frame width are checked
    screen_ring_v: float = 110.0   # ...and rejected when the median brightness around the box is below this
    ro_split: bool = True          # red vs orange decided relative to each other within the session (RedOrangeSplit)
    track_box: bool = True         # skip stage 1 when the previous frame found faces: crop around them
    track_refresh: int = 4         # ...but run the detector at least every this many frames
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
        self.ro = RedOrangeSplit()
        self.lock = threading.Lock()
        self.keep_patches = False                                  # infer_raw keeps sticker patches (eval cache)
        self._track: tuple | None = None                           # (box, conf) from the last frame's faces
        self._track_n = 0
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
        self.ro.reset()
        self._track = None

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
        return self.finish(self.infer_raw(img))

    def infer_raw(self, img: np.ndarray, track: bool | None = None) -> RawFrame:
        """The network part: stage 1, stage 2, homographies, colour CNN. No decoding, so the
        output can be cached and replayed (scripts/scan_eval.py). With box tracking on, stage 1
        is skipped while the previous frame's faces give the cube's position (the detector
        still runs every `track_refresh` frames and whenever the tracked crop finds nothing)."""
        track = self.cfg.track_box if track is None else track
        t = {}
        t0 = time.perf_counter()
        tracked = track and self._track is not None and self._track_n < self.cfg.track_refresh \
            and self._track[2] == img.shape[:2]
        if tracked:
            box, box_conf, _ = self._track
            self._track_n += 1
            t["stage1"] = 0.0
        else:
            self._track, self._track_n = None, 0
            r = self.det.predict(img, imgsz=self.cfg.det_imgsz, conf=self.cfg.det_conf, verbose=False,
                                 device=self.cfg.device)[0]
            t["stage1"] = time.perf_counter() - t0
            if r.boxes is None or not len(r.boxes):
                t["total"] = time.perf_counter() - t0
                return RawFrame(None, 0.0, t, img.shape[:2])
            i = pick_box(img, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), self.cfg)
            if i is None:                     # only a cube shown on a screen
                t["total"] = time.perf_counter() - t0
                t["screen_rejected"] = 1.0
                return RawFrame(None, 0.0, t, img.shape[:2])
            box = tuple(float(v) for v in r.boxes.xyxy[i].tolist())
            box_conf = float(r.boxes.conf[i])

        t1 = time.perf_counter()
        ox, oy, side = crop_square(box)
        crop = crop_image(img, ox, oy, side)
        p = self.pose.predict(crop, imgsz=CROP, conf=self.cfg.pose_conf, verbose=False, device=self.cfg.device)[0]
        t["stage2"] = time.perf_counter() - t1
        if p.keypoints is None or not len(p.boxes):
            if tracked:                       # lost it: look for the cube in the whole frame
                self._track = None
                return self.infer_raw(img, track)
            t["total"] = time.perf_counter() - t0
            return RawFrame(box, box_conf, t, img.shape[:2])
        kxy = p.keypoints.xy.cpu().numpy() * (side / CROP) + [ox, oy]           # (n, 16, 2) full-image
        kcf = p.keypoints.conf.cpu().numpy() if p.keypoints.conf is not None else np.ones(kxy.shape[:2])
        scores = p.boxes.conf.cpu().numpy()
        if track:
            good = scores >= max(self.cfg.pose_conf, 0.5)
            if good.any():
                pts = kxy[good].reshape(-1, 2)
                x0, y0 = pts.min(0)
                x1, y1 = pts.max(0)
                pad = 0.12 * max(x1 - x0, y1 - y0)     # faces the pose model missed are just outside
                self._track = ((float(x0 - pad), float(y0 - pad), float(x1 + pad), float(y1 + pad)), box_conf,
                               img.shape[:2])
            elif tracked:
                self._track = None
                return self.infer_raw(img, track)
            else:
                self._track = None

        t2 = time.perf_counter()
        dets, patches, kcs, sharp = [], [], [], []
        for xy, kc, s in zip(kxy, kcf, scores):
            w = kc >= self.cfg.kpt_conf
            H = face_homography(xy, w if w.sum() >= 6 else None)
            if H is None:
                continue
            ps = face_patches(unwarp_face(img, H))
            dets.append(FaceDet(lattice=xy.astype(np.float64), probs=np.zeros((9, 7)), score=float(s)))
            patches.append(ps)
            kcs.append(kc.astype(np.float32))
            sharp.append(face_sharpness(ps))
        labs = None
        if dets:
            allp = np.concatenate(patches)
            probs = self.colour(allp)
            labs = patch_lab(allp)
            for k, d in enumerate(dets):
                d.probs = probs[9 * k:9 * k + 9].astype(np.float64)
        t["colour"] = time.perf_counter() - t2
        t["total"] = time.perf_counter() - t0
        out = RawFrame(box, box_conf, t, img.shape[:2], dets, kcs, labs)
        for d, sh in zip(dets, sharp):
            d.sharpness = sh                                                     # type: ignore[attr-defined]
        if self.keep_patches and dets:
            out.patches = allp
        return out

    def finish(self, raw: RawFrame, cfg: VisionConfig | None = None, calib: SessionCalibrator | None = None
               ) -> FrameResult:
        """Thresholds, optional colour calibration and decoding of `infer_raw` output.
        Does not modify `raw`."""
        cfg = cfg or self.cfg
        calib = calib if calib is not None else self.calib
        return finish_raw(raw, cfg, calib, self.ro)


def looks_like_screen_cube(img: np.ndarray, box, cfg: VisionConfig) -> bool:
    """A small cube surrounded by dark: the web app's own 3D cube seen on a monitor (it sits on a
    near-black page), which the glasses pick up whenever the wearer looks at the screen. The
    cube in someone's hands is larger and has hands, table or a room around it."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if x1 - x0 >= cfg.screen_max_width * W:
        return False
    p = max(4, int(0.35 * max(x1 - x0, y1 - y0)))
    X0, Y0, X1, Y1 = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
    if X1 - X0 < 8 or Y1 - Y0 < 8:
        return False
    ring = np.ones((Y1 - Y0, X1 - X0), bool)
    ring[max(0, y0 - Y0):max(0, y1 - Y0), max(0, x0 - X0):max(0, x1 - X0)] = False
    if ring.sum() < 50:
        return False
    v = img[Y0:Y1, X0:X1].max(axis=2)[ring]          # HSV value = max(B, G, R)
    return float(np.median(v)) < cfg.screen_ring_v


def pick_box(img: np.ndarray, xyxy: np.ndarray, conf: np.ndarray, cfg: VisionConfig) -> int | None:
    """Which detection is the cube being held: not one on a screen; normally the detector's most
    confident box, but when that one is small and a separate, much larger box is nearly as
    confident, take the larger (a held cube is bigger than anything cube-like lying on the table
    or showing behind it)."""
    idx = list(range(len(conf)))
    if cfg.reject_screen:
        idx = [i for i in idx if not looks_like_screen_cube(img, xyxy[i], cfg)]
    if not idx:
        return None

    def area(i):
        return float((xyxy[i][2] - xyxy[i][0]) * (xyxy[i][3] - xyxy[i][1]))

    def iou(i, j):
        a, b = xyxy[i], xyxy[j]
        w = min(a[2], b[2]) - max(a[0], b[0])
        h = min(a[3], b[3]) - max(a[1], b[1])
        inter = max(0.0, float(w)) * max(0.0, float(h))
        return inter / max(area(i) + area(j) - inter, 1e-6)

    best = max(idx, key=lambda i: float(conf[i]))
    if xyxy[best][2] - xyxy[best][0] >= cfg.screen_max_width * img.shape[1]:
        return best                           # a normal-sized cube: trust the detector
    others = [i for i in idx if i != best and conf[i] >= 0.6 * conf[best] and iou(i, best) < 0.1
              and area(i) >= 2.0 * area(best)]
    return max(others, key=area) if others else best


def face_sharpness(patches: np.ndarray) -> float:
    """Focus/motion-blur measure of an unwarped face (9 patches): variance of the Laplacian
    of the grey face divided by its mean brightness (so lighting doesn't dominate)."""
    g = cv2.cvtColor(np.concatenate([np.concatenate(list(patches[r * 3:r * 3 + 3]), 1) for r in range(3)], 0),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(cv2.Laplacian(g, cv2.CV_32F).var() / max(g.mean(), 1.0))


@dataclass
class RawFrame:
    box: tuple[float, float, float, float] | None
    box_conf: float
    timings: dict[str, float]
    shape: tuple[int, int] = (0, 0)
    faces: list[FaceDet] = field(default_factory=list)       # probs in lattice order, not decoded
    kpt_conf: list[np.ndarray] = field(default_factory=list)  # (16,) per face
    labs: np.ndarray | None = None                            # (9 * n, 3) Lab of each sticker patch centre
    patches: np.ndarray | None = None                         # (9 * n, 32, 32, 3) BGR, only if keep_patches


def finish_raw(raw: RawFrame, cfg: VisionConfig, calib: SessionCalibrator | None = None,
               ro: RedOrangeSplit | None = None) -> FrameResult:
    t = dict(raw.timings)
    t3 = time.perf_counter()
    if raw.box is None or raw.box_conf < cfg.det_conf:
        return FrameResult([], None, 0.0, t)
    keep = [k for k, d in enumerate(raw.faces) if d.score >= cfg.pose_conf]
    if not keep:
        return FrameResult([], raw.box, raw.box_conf, t)
    dets = [FaceDet(lattice=raw.faces[k].lattice.copy(), probs=raw.faces[k].probs.copy(), score=raw.faces[k].score,
                    sharpness=getattr(raw.faces[k], "sharpness", None)) for k in keep]
    labs = raw.labs[np.concatenate([np.arange(9 * k, 9 * k + 9) for k in keep])] if raw.labs is not None else None
    if cfg.ro_split and ro is not None and labs is not None:
        cnn = np.concatenate([d.probs for d in dets])
        ro.update(cnn, labs)                       # learn from the CNN's own answers, then override
        probs = ro.apply(cnn, labs)
        for k, d in enumerate(dets):
            d.probs = probs[9 * k:9 * k + 9]
    if cfg.calibrate and calib is not None and labs is not None:
        probs = calib.apply(np.concatenate([d.probs for d in dets]), labs)
        for k, d in enumerate(dets):
            d.probs = probs[9 * k:9 * k + 9]
    for k, d in enumerate(dets):
        d.patch_idx = k                                                          # type: ignore[attr-defined]
    raw_out = [FaceDet(lattice=d.lattice.copy(), probs=d.probs.copy(), score=d.score) for d in dets]
    faces = decode(dets, cfg.decode)
    if cfg.calibrate and calib is not None and labs is not None:
        for f in faces:
            if not f.center_inferred and f.probs[4][OCCLUDED] < 0.2:
                # f.probs was re-indexed upright by decode; the centre stays index 4
                k = f.patch_idx                                                  # type: ignore[attr-defined]
                calib.update(COLOURS.index(COLOUR_OF_FACE[f.letter]), labs[9 * k + 4])
    t["decode"] = time.perf_counter() - t3
    t["total"] = t.get("total", 0.0) + t["decode"]
    return FrameResult(faces, raw.box, raw.box_conf, t, raw_out)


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
