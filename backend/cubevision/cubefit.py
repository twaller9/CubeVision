"""Most likely *valid* cube given per-sticker colour distributions (error-correcting decode).

Input: L, a (54, 6) array of per-sticker log-likelihoods over the six faces' colours, in
URFDLB face order (column f = "this sticker has the colour of face FACES[f]"'s centre).
Rows of stickers that were never seen should be uniform (all zero).

`fit(L)` returns the maximum-likelihood legal cube (each corner/edge piece used exactly
once, corner twist sum 0 mod 3, edge flip sum even, matching permutation parities), found
with an assignment (Hungarian) step per piece type plus exact orientation fixing, and the
log-likelihood *margin* to the best alternative legal cube reachable by the smallest legal
changes (twist two corners, flip two edges, 3-cycle corners/edges, swap two corners and
two edges, double swaps). A large margin means no other legal cube is nearly as likely.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .cube import FACES
from .pieces import CORNER_FACES, CORNER_STICKERS, EDGE_FACES, EDGE_STICKERS, _parity, from_cubies

_FI = {f: i for i, f in enumerate(FACES)}
_CS = np.array(CORNER_STICKERS)                                   # (8, 3) sticker idx
_ES = np.array(EDGE_STICKERS)                                     # (12, 2)
_CF = np.array([[_FI[f] for f in fs] for fs in CORNER_FACES])     # (8, 3) face idx
_EF = np.array([[_FI[f] for f in fs] for fs in EDGE_FACES])       # (12, 2)
_CPAIRS = list(itertools.combinations(range(8), 2))
_EPAIRS = list(itertools.combinations(range(12), 2))
_CTRIPLES = list(itertools.combinations(range(8), 3))
_ETRIPLES = list(itertools.combinations(range(12), 3))


@dataclass
class Fit:
    state: str                 # facelets as face letters (URFDLB), 54 chars
    loglik: float              # log-likelihood of `state` (sum over the non-centre stickers)
    margin: float              # loglik(state) - loglik(best alternative legal cube found)
    cp: list[int]
    co: list[int]
    ep: list[int]
    eo: list[int]


def _corner_cost(L: np.ndarray) -> np.ndarray:
    """cost[pos, piece, ori] = -loglik of putting `piece` in `pos` with twist `ori`
    (sticker CORNER_STICKERS[pos][(k + ori) % 3] shows CORNER_FACES[piece][k])."""
    c = np.zeros((8, 8, 3))
    for ori in range(3):
        for j in range(3):
            # sticker j of pos shows face CF[piece][(j - ori) % 3]
            c[:, :, ori] -= L[_CS[:, j]][:, _CF[:, (j - ori) % 3]]
    return c


def _edge_cost(L: np.ndarray) -> np.ndarray:
    c = np.zeros((12, 12, 2))
    for ori in range(2):
        for j in range(2):
            c[:, :, ori] -= L[_ES[:, j]][:, _EF[:, (j - ori) % 2]]
    return c


def hungarian(cost: np.ndarray) -> list[int]:
    """Minimum-cost perfect assignment for a square matrix: returns col[row]."""
    n = cost.shape[0]
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    a = cost.tolist()
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = INF, 0
            row = a[i0 - 1]
            ui0 = u[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row[j - 1] - ui0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = [0] * n
    for j in range(1, n + 1):
        out[p[j] - 1] = j - 1
    return out


def _best_orients(cost_po: np.ndarray, mod: int) -> tuple[list[int], float]:
    """cost_po: (n, mod) cost of each orientation for the piece in each position. Exact
    minimum subject to sum(ori) % mod == 0 (DP over residues)."""
    n = cost_po.shape[0]
    INF = float("inf")
    best = [0.0] + [INF] * (mod - 1)
    back = []
    for i in range(n):
        nb = [INF] * mod
        bk = [(0, 0)] * mod
        for r in range(mod):
            if best[r] == INF:
                continue
            for o in range(mod):
                v = best[r] + cost_po[i, o]
                rr = (r + o) % mod
                if v < nb[rr]:
                    nb[rr], bk[rr] = v, (r, o)
        best = nb
        back.append(bk)
    oris = [0] * n
    r = 0
    for i in range(n - 1, -1, -1):
        r, oris[i] = back[i][r]
    return oris, best[0]


def _solve_type(cost: np.ndarray, mod: int):
    """Best assignment + orientations for one piece type."""
    n = cost.shape[0]
    perm = hungarian(cost.min(2))
    oris, tot = _best_orients(cost[np.arange(n), perm], mod)
    return tot, perm, oris


def _flip_parity(cost: np.ndarray, mod: int, perm: list[int]):
    """Best assignment of the opposite permutation parity reachable by one transposition."""
    n = cost.shape[0]
    best = (float("inf"), None, None)
    for a, b in itertools.combinations(range(n), 2):
        p2 = list(perm)
        p2[a], p2[b] = p2[b], p2[a]
        o2, t2 = _best_orients(cost[np.arange(n), p2], mod)
        if t2 < best[0]:
            best = (t2, p2, o2)
    return best


def fit(L: np.ndarray, with_margin: bool = True) -> Fit:
    """Most likely legal cube. `with_margin=False` skips the runner-up search (Fit.margin is
    then 0.0); the state is the same either way. The scan display uses that (cheaper)."""
    L = np.asarray(L, dtype=np.float64)
    cc, ec = _corner_cost(L), _edge_cost(L)
    ct, cp, co = _solve_type(cc, 3)
    et, ep, eo = _solve_type(ec, 2)
    if _parity(cp) != _parity(ep):
        c_alt, e_alt = _flip_parity(cc, 3, cp), _flip_parity(ec, 2, ep)
        # cheaper of: change corner parity, or change edge parity
        if c_alt[0] - ct <= e_alt[0] - et:
            ct, cp, co = c_alt
        else:
            et, ep, eo = e_alt
    total = -(ct + et)
    margin = _margin(cc, ec, cp, co, ep, eo) if with_margin else 0.0
    st = from_cubies(cp, co, ep, eo)
    return Fit(st, total, margin, list(cp), list(co), list(ep), list(eo))


_CP = np.array(_CPAIRS)
_EP = np.array(_EPAIRS)
_CT = np.array(_CTRIPLES)
_ET = np.array(_ETRIPLES)


def _margin(cc, ec, cp, co, ep, eo) -> float:
    """Smallest log-likelihood loss of a legal change to the cube (approximate runner-up):
    twist two corners, flip two edges, swap two corners + two edges, two disjoint swaps of
    one kind, or 3-cycle corners / edges (orientations re-chosen to stay legal)."""
    cp, co, ep, eo = np.array(cp), np.array(co), np.array(ep), np.array(eo)
    cur_c = cc[np.arange(8), cp, co]
    cur_e = ec[np.arange(12), ep, eo]
    best = float("inf")
    a, b = _CP[:, 0], _CP[:, 1]
    for d in (1, 2):
        v = (cc[a, cp[a], (co[a] + d) % 3] - cur_c[a]) + (cc[b, cp[b], (co[b] - d) % 3] - cur_c[b])
        best = min(best, float(v.min()))
    a, b = _EP[:, 0], _EP[:, 1]
    v = (ec[a, ep[a], 1 - eo[a]] - cur_e[a]) + (ec[b, ep[b], 1 - eo[b]] - cur_e[b])
    best = min(best, float(v.min()))
    # swaps, orientation sum kept
    a, b = _CP[:, 0], _CP[:, 1]
    s3 = (co[a] + co[b]) % 3
    cs = np.min([cc[a, cp[b], oa] + cc[b, cp[a], (s3 - oa) % 3] for oa in range(3)], 0) - cur_c[a] - cur_c[b]
    a, b = _EP[:, 0], _EP[:, 1]
    s2 = (eo[a] + eo[b]) % 2
    es = np.min([ec[a, ep[b], oa] + ec[b, ep[a], (s2 - oa) % 2] for oa in range(2)], 0) - cur_e[a] - cur_e[b]
    best = min(best, float(cs.min() + es.min()))

    def two_disjoint(sw, pairs):
        o = np.argsort(sw)[:12]
        out = float("inf")
        for i in range(len(o)):
            for j in range(i + 1, len(o)):
                if len(set(pairs[o[i]]) | set(pairs[o[j]])) == 4:
                    out = min(out, float(sw[o[i]] + sw[o[j]]))
        return out

    best = min(best, two_disjoint(cs, _CPAIRS), two_disjoint(es, _EPAIRS))
    # 3-cycles: piece from x goes to y, y -> z, z -> x
    for T, cost, perm, ori, cur, mod in ((_CT, cc, cp, co, cur_c, 3), (_ET, ec, ep, eo, cur_e, 2)):
        for x, y, z in ((T[:, 0], T[:, 1], T[:, 2]), (T[:, 0], T[:, 2], T[:, 1])):
            sm = (ori[x] + ori[y] + ori[z]) % mod
            base = cur[x] + cur[y] + cur[z]
            vals = [cost[y, perm[x], o1] + cost[z, perm[y], o2] + cost[x, perm[z], (sm - o1 - o2) % mod]
                    for o1 in range(mod) for o2 in range(mod)]
            best = min(best, float((np.min(vals, 0) - base).min()))
    return float(best)
