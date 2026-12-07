"""Learning-free geometry: lattice -> homography -> unwarped face -> sticker patches,
plus image-space adjacency between faces seen in the same frame."""
from __future__ import annotations

import cv2
import numpy as np

from .common import CELL, CORNERS, EDGES, FACE_PX, PATCH

# canonical lattice coordinates in the unwarped face (x = col, y = row)
CANON = np.array([[c * CELL, r * CELL] for r in range(4) for c in range(4)], dtype=np.float32)


def face_homography(lattice_xy: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray | None:
    """Homography mapping unwarped-face coords -> image coords, fitted to the lattice
    points whose weight is > 0 (needs at least 4, not all collinear)."""
    pts = np.asarray(lattice_xy, dtype=np.float32).reshape(16, 2)
    m = np.ones(16, bool) if weights is None else np.asarray(weights) > 0
    if m.sum() < 4:
        return None
    H, _ = cv2.findHomography(CANON[m], pts[m], cv2.RANSAC if m.sum() > 6 else 0, 3.0)
    if H is None or not np.isfinite(H).all():
        return None
    return H


def unwarp_face(image: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Sample the face from the image into a FACE_PX square (BGR uint8)."""
    return cv2.warpPerspective(image, H, (FACE_PX, FACE_PX), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def face_patches(face_img: np.ndarray) -> np.ndarray:
    """9 sticker patches (9, PATCH, PATCH, 3) in row-major lattice order."""
    out = []
    for r in range(3):
        for c in range(3):
            p = face_img[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
            if p.shape[0] != PATCH:
                p = cv2.resize(p, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
            out.append(p)
    return np.stack(out)


def edge_len(lattice_xy: np.ndarray) -> float:
    p = np.asarray(lattice_xy).reshape(16, 2)
    return float(np.mean([np.linalg.norm(p[a] - p[b]) for a, b in EDGES]))


def quad_area(lattice_xy: np.ndarray) -> float:
    p = np.asarray(lattice_xy).reshape(16, 2)[list(CORNERS)]
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


def shared_edge(a_xy: np.ndarray, b_xy: np.ndarray, tol: float = 0.25) -> tuple[int, int] | None:
    """If faces A and B share a cube edge in the image, return (edge index in A, edge
    index in B) using EDGES order (top, right, bottom, left of the lattice), else None.
    Two edges match when both endpoints coincide (either direction) within
    tol * mean edge length."""
    a = np.asarray(a_xy, dtype=np.float64).reshape(16, 2)
    b = np.asarray(b_xy, dtype=np.float64).reshape(16, 2)
    scale = min(edge_len(a), edge_len(b))
    best, best_d = None, tol * scale
    for ea, (a0, a1) in enumerate(EDGES):
        for eb, (b0, b1) in enumerate(EDGES):
            # adjacent faces traverse their shared edge in opposite directions (both are
            # clockwise as seen from outside), so a0~b1 and a1~b0
            d = max(np.linalg.norm(a[a0] - b[b1]), np.linalg.norm(a[a1] - b[b0]))
            if d < best_d:
                best, best_d = (ea, eb), d
    return best
