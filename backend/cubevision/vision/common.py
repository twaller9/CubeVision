"""Shared constants and small geometry helpers for the vision pipeline."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..cube import FACES
from ..solver.cfop import DEFAULT_SCHEME

# colour classes of the patch classifier; index 6 = occluded / not a sticker
COLOURS = "WYROGB"
OCCLUDED = 6
N_CLASSES = 7
COLOUR_OF_FACE = dict(DEFAULT_SCHEME)                      # face letter -> colour letter
FACE_OF_COLOUR = {c: f for f, c in COLOUR_OF_FACE.items()}

# geometry
LATTICE = 4                 # 4x4 sticker-boundary intersections per face
CELL = 32                   # px per sticker cell in the unwarped face
FACE_PX = 3 * CELL          # unwarped face size
PATCH = 32                  # patch size fed to the colour CNN (one full cell incl. grooves)
CROP = 320                  # stage-2 input size
CROP_MARGIN = 1.3           # crop side = max(box w, h) * margin

# lattice corner indices and the 4 edges (top, right, bottom, left) in lattice order
CORNERS = (0, 3, 15, 12)
EDGES = ((0, 3), (3, 15), (15, 12), (12, 0))


def lattice_rot_perm(k: int) -> np.ndarray:
    """perm such that new_lattice = old_lattice[perm] is the lattice re-indexed after
    rotating the face content k quarter turns clockwise (same convention as
    assemble.rot_cw: new[r][c] = old[N-1-c][r])."""
    idx = np.arange(16).reshape(4, 4)
    for _ in range(k % 4):
        idx = np.array([[idx[3 - c][r] for c in range(4)] for r in range(4)])
    return idx.reshape(-1)


def grid_rot_perm(k: int) -> np.ndarray:
    idx = np.arange(9).reshape(3, 3)
    for _ in range(k % 4):
        idx = np.array([[idx[2 - c][r] for c in range(3)] for r in range(3)])
    return idx.reshape(-1)


LATTICE_ROTS = np.stack([lattice_rot_perm(k) for k in range(4)])     # (4, 16)
GRID_ROTS = np.stack([grid_rot_perm(k) for k in range(4)])           # (4, 9)
# horizontal mirror of the lattice (used as Ultralytics flip_idx): (r, c) -> (r, 3-c)
FLIP_IDX = [r * 4 + (3 - c) for r in range(4) for c in range(4)]


def upright_rotation(lattice_xy: np.ndarray) -> int:
    """Number of clockwise quarter turns k that puts the face's top edge (row 0 of the
    re-indexed lattice) as close as possible to the top of the image."""
    pts = np.asarray(lattice_xy, dtype=np.float64).reshape(16, 2)
    centre = pts[list(CORNERS)].mean(0)
    best, best_k = None, 0
    for k in range(4):
        p = pts[LATTICE_ROTS[k]]
        mid = (p[0] + p[3]) / 2 - centre
        ang = np.arctan2(mid[0], -mid[1])           # 0 when pointing straight up
        score = abs(ang)
        if best is None or score < best - 1e-9:
            best, best_k = score, k
    return best_k


def default_model_dir() -> Path:
    env = os.environ.get("CUBEVISION_MODELS")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "models"


__all__ = [
    "COLOURS", "OCCLUDED", "N_CLASSES", "COLOUR_OF_FACE", "FACE_OF_COLOUR", "FACES",
    "LATTICE", "CELL", "FACE_PX", "PATCH", "CROP", "CROP_MARGIN", "CORNERS", "EDGES",
    "LATTICE_ROTS", "GRID_ROTS", "FLIP_IDX", "upright_rotation", "default_model_dir",
]
