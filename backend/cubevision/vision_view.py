"""What the web app's "Live vision" panel shows about the vision side, in snapshot["vision"].

Two small, cheap summaries (both plain JSON):

* `frame_summary(faces, ...)`: the last analysed frame. Which sides were visible, how many
  stickers were read, the sticker the model was least sure about (with its runner-up colour
  when the vision model gives per-colour probabilities), and whether the frame only showed a
  cube on a screen (the plug-in ignores those).
* `scan_certainty(buf)`: while scanning, how sure the scan is about every sticker so far:
  per side, the colour each sticker is currently read as and that colour's probability, from
  the scan buffer's per-face model (all views combined), plus how many views it used.

Read-only: neither touches the vision plug-in or the scan buffer's state.
"""
from __future__ import annotations

import time

from .assemble import UNKNOWN

COLOURS = "WYROGB"   # order of the 6 probabilities in the vision contract's "probs"


def _least_sure(faces: list[dict]) -> dict | None:
    """Lowest-confidence non-centre sticker across the visible faces."""
    best = None
    for f in faces:
        grid = f.get("grid") or []
        centre = grid[1][1] if len(grid) == 3 and len(grid[1]) == 3 else None
        conf = f.get("confidence")
        probs = f.get("probs")
        for r in range(3):
            for c in range(3):
                if (r, c) == (1, 1):
                    continue
                col = (grid[r][c] or UNKNOWN) if len(grid) == 3 else UNKNOWN
                if col in (UNKNOWN, None, ""):
                    continue
                p = None
                alt = alt_p = None
                cell = probs[r][c] if probs and len(probs) == 3 and probs[r] and len(probs[r]) == 3 else None
                if cell is not None and len(cell) >= 6:
                    ranked = sorted(range(6), key=lambda k: -float(cell[k]))
                    tot = sum(float(cell[k]) for k in range(6)) or 1.0
                    p = float(cell[ranked[0]]) / tot
                    second = ranked[1] if COLOURS[ranked[0]] == col else ranked[0]
                    alt, alt_p = COLOURS[second], float(cell[second]) / tot
                elif conf and len(conf) == 3 and conf[r] and len(conf[r]) == 3 and conf[r][c] is not None:
                    p = float(conf[r][c])
                if p is None:
                    continue
                if best is None or p < best["p"]:
                    best = {"side": centre, "row": r, "col": c, "colour": col, "p": round(p, 3),
                            "alt": alt, "alt_p": round(alt_p, 3) if alt_p is not None else None}
    return best


def frame_summary(faces: list[dict], screen_rejected: bool = False) -> dict:
    sides, stickers = [], 0
    for f in faces:
        grid = f.get("grid") or []
        if len(grid) != 3:
            continue
        if grid[1][1] and grid[1][1] != UNKNOWN:
            sides.append(grid[1][1])
        stickers += sum(1 for row in grid for ch in row if ch and ch != UNKNOWN)
    return {"t": round(time.time(), 2), "sides": sides, "stickers": stickers,
            "least_sure": _least_sure(faces), "screen_rejected": bool(screen_rejected)}


def scan_certainty(buf) -> dict[str, dict]:
    """{centre colour: {"views": n, "cells": [[colour or "?", probability], x9]}} (row-major,
    in the scan's own frame for that side). Never raises."""
    out: dict[str, dict] = {}
    try:
        temper = buf.cfg.temper
        known = buf.cfg.known_weight
        for col in buf.seen():
            m = buf._model(col)
            if m is None:
                continue
            Q = m.q(temper)
            cells = []
            for i in range(9):
                if i == 4:
                    cells.append([col, 1.0])
                elif m.W[i] >= known:
                    k = int(Q[i].argmax())
                    cells.append([buf.cols[k], round(float(Q[i][k]), 3)])
                else:
                    cells.append([UNKNOWN, 0.0])
            out[col] = {"views": int(m.n), "cells": cells}
    except Exception:
        return out
    return out
