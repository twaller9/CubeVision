"""Scheme-aware decoding of one frame.

Input: the faces stage 2 found, each with its 16 lattice points (image coords, any
cyclic order) and 9x7 sticker probabilities (W Y R O G B occluded) from the colour CNN.

1. Re-index every face so lattice row 0 is the top edge in the image.
2. Find faces that share an edge in the image.
3. Jointly assign a face letter to every face from its centre-colour probabilities,
   subject to the fixed Western scheme: adjacent faces must be cube neighbours and every
   face's rotation implied by each of its neighbours must agree (this enforces
   chirality). An occluded centre is inferred this way.
4. For faces whose rotation is pinned, place stickers in the cube net and pick, for each
   corner/edge with >= 2 visible stickers, the most likely *legal* colour combination.
5. Emit the extended contract dicts (grid in image orientation, row 0 = image top).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from ..assemble import NEIGHBOURS
from ..cube import FACES
from ..pieces import CORNER_FACES, CORNER_STICKERS, EDGE_FACES, EDGE_STICKERS
from .common import COLOUR_OF_FACE, COLOURS, CORNERS, GRID_ROTS, LATTICE_ROTS, OCCLUDED, upright_rotation
from .geometry import shared_edge

EDGE_NAMES = ("top", "right", "bottom", "left")


@dataclass
class FaceDet:
    lattice: np.ndarray            # (16, 2) image coords
    probs: np.ndarray              # (9, 7) per sticker, lattice order
    score: float = 1.0             # detector confidence
    sharpness: float | None = None # focus / motion-blur measure of the unwarped face (plugin.face_sharpness)
    # filled by decode
    letter: str | None = None
    k_abs: int | None = None
    center_inferred: bool = False
    grid: list[list[str]] = field(default_factory=list)
    conf: list[list[float]] = field(default_factory=list)
    post: list = field(default_factory=list)   # 3x3 of 6 colour probs x visibility (None = unreadable)


@dataclass
class DecodeConfig:
    occ_thresh: float = 0.5         # p(occluded) above which a sticker is reported '?'
    conf_floor: float = 0.45        # final sticker confidence below which it's reported '?'
    min_known: int = 3              # drop faces with fewer readable stickers
    use_pieces: bool = True
    max_faces: int = 5
    ambiguity_margin: float = 2.0   # log-lik margin for an inferred face letter to count as certain
    refined_probs: bool = True      # emit the piece-refined distributions as "probs" (else the raw CNN ones)


def _centre_scores(p: np.ndarray) -> np.ndarray:
    """log-likelihood of each of the 6 centre colours given the centre's probabilities."""
    occ = p[OCCLUDED]
    col = p[:6] / max(p[:6].sum(), 1e-9)
    return np.log(occ / 6 + (1 - occ) * col + 1e-6)


def _assign(faces: list[FaceDet], adj: dict[tuple[int, int], tuple[int, int]], margin: float):
    """Best consistent face-letter assignment as (letters, rotations, certain), or None.
    certain[i] is False when another consistent assignment within `margin` log-likelihood
    gives face i a different letter (e.g. an occluded centre that the frame can't pin)."""
    n = len(faces)
    scores = [_centre_scores(f.probs[4]) for f in faces]
    letters = [COLOURS.index(COLOUR_OF_FACE[F]) for F in FACES]   # colour idx of each face letter
    found = []
    for combo in itertools.product(range(6), repeat=n):
        if len(set(combo)) < n:
            continue
        s = sum(scores[i][letters[combo[i]]] for i in range(n))
        ks: list[set] = [set() for _ in range(n)]
        ok = True
        for (i, j), (ei, ej) in adj.items():
            Fi, Fj = FACES[combo[i]], FACES[combo[j]]
            if Fj not in NEIGHBOURS[Fi] or Fi not in NEIGHBOURS[Fj]:
                ok = False
                break
            ks[i].add((NEIGHBOURS[Fi].index(Fj) - ei) % 4)
            ks[j].add((NEIGHBOURS[Fj].index(Fi) - ej) % 4)
            if len(ks[i]) > 1 or len(ks[j]) > 1:
                ok = False
                break
        if ok:
            found.append((s, combo, [next(iter(k)) if k else None for k in ks]))
    if not found:
        return None
    found.sort(key=lambda x: -x[0])
    s0, combo, ks = found[0]
    certain = [True] * n
    for s, c, _ in found[1:]:
        if s < s0 - margin:
            break
        for i in range(n):
            if c[i] != combo[i]:
                certain[i] = False
    return combo, ks, certain


def _legal_tuples(piece_faces: list[tuple[str, ...]]) -> np.ndarray:
    out = []
    for fs in piece_faces:
        cols = [COLOURS.index(COLOUR_OF_FACE[f]) for f in fs]
        for t in range(len(cols)):
            out.append(cols[t:] + cols[:t])
    return np.asarray(out)


CORNER_TUPLES = _legal_tuples(CORNER_FACES)   # (24, 3)
EDGE_TUPLES = _legal_tuples(EDGE_FACES)       # (24, 2)


def _piece_decode(obs: dict[int, np.ndarray], occ_thresh: float) -> dict[int, np.ndarray]:
    """obs: global sticker index -> 7-probs. Returns refined 6-colour posteriors for
    stickers that belong to a piece with >= 2 visible stickers in this frame."""
    out = {}
    for slots, tuples in ((CORNER_STICKERS, CORNER_TUPLES), (EDGE_STICKERS, EDGE_TUPLES)):
        for slot in slots:
            vis = [(k, i) for k, i in enumerate(slot) if i in obs and obs[i][OCCLUDED] < occ_thresh]
            if len(vis) < 2:
                continue
            logp = np.zeros(len(tuples))
            for k, i in vis:
                p = obs[i][:6] / max(obs[i][:6].sum(), 1e-9)
                logp += np.log(p[tuples[:, k]] + 1e-4)
            w = np.exp(logp - logp.max())
            w /= w.sum()
            for k, i in vis:
                post = np.zeros(6)
                np.add.at(post, tuples[:, k], w)
                out[i] = post
    return out


def decode(faces: list[FaceDet], cfg: DecodeConfig | None = None) -> list[FaceDet]:
    cfg = cfg or DecodeConfig()
    faces = sorted(faces, key=lambda f: -f.score)[: cfg.max_faces]
    # 1. upright re-indexing
    for f in faces:
        k = upright_rotation(f.lattice)
        f.lattice = np.asarray(f.lattice)[LATTICE_ROTS[k]]
        f.probs = np.asarray(f.probs)[GRID_ROTS[k]]
    # 2. adjacency
    adj = {}
    for i, j in itertools.combinations(range(len(faces)), 2):
        e = shared_edge(faces[i].lattice, faces[j].lattice)
        if e is not None:
            adj[(i, j)] = e
    # 3. face letters (drop weakest faces until consistent)
    keep = list(range(len(faces)))
    res = None
    while keep:
        sub = [faces[i] for i in keep]
        sub_adj = {(keep.index(i), keep.index(j)): e for (i, j), e in adj.items() if i in keep and j in keep}
        res = _assign(sub, sub_adj, cfg.ambiguity_margin)
        if res is not None:
            break
        keep.pop()  # faces are sorted by score; drop the weakest
    if res is None:
        return []
    combo, ks, certain = res
    # faces whose identity is ambiguous are dropped; their neighbours keep the rotation
    # they got from the joint assignment only if it doesn't rest on the dropped face
    sure = [n for n, c in enumerate(certain) if c]
    faces = [faces[keep[n]] for n in sure]
    for n_new, n in enumerate(sure):
        f, li, k = faces[n_new], combo[n], ks[n]
        if k is not None and not any(
                ((n, m) in sub_adj or (m, n) in sub_adj) and certain[m] for m in range(len(certain)) if m != n):
            k = None  # rotation came only from an uncertain neighbour
        f.letter, f.k_abs = FACES[li], k
        centre_col = COLOURS.index(COLOUR_OF_FACE[f.letter])
        f.center_inferred = bool(f.probs[4][OCCLUDED] >= cfg.occ_thresh or np.argmax(f.probs[4][:6]) != centre_col)

    # 4. piece constraints across faces with a pinned rotation
    refined: dict[tuple[int, int], np.ndarray] = {}
    if cfg.use_pieces:
        obs, where = {}, {}
        for fi, f in enumerate(faces):
            if f.k_abs is None:
                continue
            net_from_up = GRID_ROTS[f.k_abs]           # net[j] = upright[net_from_up[j]]
            for j in range(9):
                g = FACES.index(f.letter) * 9 + j
                obs[g] = f.probs[net_from_up[j]]
                where[g] = (fi, int(net_from_up[j]))
        for g, post in _piece_decode(obs, cfg.occ_thresh).items():
            refined[where[g]] = post

    # 5. contract
    out = []
    for fi, f in enumerate(faces):
        grid, conf, posts = [], [], []
        for r in range(3):
            row, crow, prow = [], [], []
            posts.append(prow)
            for c in range(3):
                i = r * 3 + c
                p = f.probs[i]
                if i == 4:
                    row.append(COLOUR_OF_FACE[f.letter])
                    crow.append(round(float(max(1 - p[OCCLUDED], 0.5) if not f.center_inferred else 0.5), 3))
                    prow.append(None)
                    continue
                if p[OCCLUDED] >= cfg.occ_thresh:
                    row.append("?")
                    crow.append(0.0)
                    prow.append(None)
                    continue
                post = refined.get((fi, i)) if cfg.refined_probs else None
                if post is None:
                    post = p[:6] / max(p[:6].sum(), 1e-9)
                prow.append([round(float(v), 4) for v in post * (1 - p[OCCLUDED])])
                k = int(np.argmax(post))
                cf = float(post[k] * (1 - p[OCCLUDED]))
                if cf < cfg.conf_floor:
                    row.append("?")
                    crow.append(0.0)
                else:
                    row.append(COLOURS[k])
                    crow.append(round(cf, 3))
            grid.append(row)
            conf.append(crow)
        f.grid, f.conf, f.post = grid, conf, posts
        known = sum(ch != "?" for rr in grid for ch in rr)
        if known >= cfg.min_known:
            out.append(f)
    return out


def to_contract(f: FaceDet, scale: float = 1.0) -> dict:
    d = {"grid": f.grid, "confidence": f.conf, "center_inferred": f.center_inferred,
         "probs": f.post or None,
         "quad": [[round(float(f.lattice[i][0] * scale), 1), round(float(f.lattice[i][1] * scale), 1)] for i in CORNERS]}
    if f.k_abs is not None:
        nb = {e: COLOUR_OF_FACE[NEIGHBOURS[f.letter][(f.k_abs + i) % 4]] for i, e in enumerate(EDGE_NAMES)}
        d["neighbors"] = nb
        d["up"] = nb["top"]
    return d
