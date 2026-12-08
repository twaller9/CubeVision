"""Per-sticker colour accuracy of one or more colour models on a cached video
(scripts/scan_eval_cache.py extract + infer), independent of the scan assembler.

    # cube state known and not turned during the video
    .venv/bin/python scripts/colour_report.py --data ../../data/newvid/v1 --scramble "F' R' D2 ..." \
        --model cur=models/cpu/colour.pt --model old=data/models_backup/colour-before-live-1414.pt
    # cube being turned (no fixed truth): agreement with a plain hue reading instead
    .venv/bin/python scripts/colour_report.py --data ../../data/newvid/v2 --model cur=models/cpu/colour.pt

With a scramble, every detected face is matched to the (face, rotation) of the true cube
that explains it best, twice: once by the hue reading (finetune_live.hue_class, fixed HSV
thresholds, good in neutral/cool light) and once by each model's own probabilities; a face
counts as labelled when either match is clear and they do not contradict each other. Reported
per model: accuracy on labelled stickers, how many real colours it called '?' (unreadable),
and the commonest confusions. Without a scramble only "model vs hue" agreement is reported.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cubevision.cube import FACES, apply  # noqa: E402
from cubevision.solver.cfop import DEFAULT_SCHEME  # noqa: E402
from cubevision.vision.colour import ColourClassifier  # noqa: E402
from finetune_live import hue_class  # noqa: E402

COLS = "WYROGB"
ROTS = [np.rot90(np.arange(9).reshape(3, 3), -k).reshape(-1) for k in range(4)]


def med_bgr(p):
    return np.median(p[:, 10:22, 10:22].reshape(len(p), -1, 3), axis=1)


def match(scores: np.ndarray, margin: float):
    """scores (24,) -> (best hypothesis index, clear?)."""
    o = np.argsort(scores)[::-1]
    return int(o[0]), bool(scores[o[0]] - scores[o[1]] >= margin)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--variant", default="crop504")
    ap.add_argument("--scramble", default="")
    ap.add_argument("--model", action="append", required=True, help="name=path, repeatable")
    ap.add_argument("--min-score", type=float, default=0.35)
    ap.add_argument("--t", default="", help="a:b seconds of the video")
    a = ap.parse_args()
    frames = pickle.load(open(a.data / "cache" / f"{a.variant}.pkl", "rb"))["frames"]
    if a.t:
        t0, t1 = (float(v) for v in a.t.split(":"))
        frames = {k: v for k, v in frames.items() if t0 <= k / 30 < t1}
    models = {s.split("=")[0]: ColourClassifier(s.split("=")[1]) for s in a.model}
    P, n_frames, n_box, n_face_frames = [], len(frames), 0, 0
    owner = []          # (frame, face index) per face
    for fi, raw in sorted(frames.items()):
        n_box += raw.box is not None
        if raw.patches is None or not raw.faces:
            continue
        got = False
        for j, d in enumerate(raw.faces):
            if d.score < a.min_score:
                continue
            P.append(raw.patches[9 * j:9 * j + 9])
            owner.append((fi, j))
            got = True
        n_face_frames += got
    print(f"{a.data.name}/{a.variant}: {n_frames} frames, cube box in {100 * n_box / max(n_frames, 1):.0f}%, "
          f"a face in {100 * n_face_frames / max(n_frames, 1):.0f}%, {len(P)} faces "
          f"({len(P) / max(n_frames, 1):.2f} per frame)")
    if not P:
        return
    X = np.concatenate(P)                                   # (F*9, 32, 32, 3)
    hue = hue_class(med_bgr(X)).reshape(-1, 9)              # 0..5 or 6
    probs = {n: m(X).reshape(-1, 9, 7) for n, m in models.items()}
    print(f"hue reading: decisive on {100 * (hue < 6).mean():.0f}% of stickers; classes "
          f"{dict(zip(COLS + '?', np.bincount(hue.reshape(-1), minlength=7)))}")
    if not a.scramble:
        for n, p in probs.items():
            pred = p.argmax(2)
            dec = hue < 6
            agree = (pred == hue) & dec
            q = (pred == 6) & dec
            conf = Counter((COLS[h], (COLS + "?")[c]) for h, c in zip(hue[dec], pred[dec]) if h != c)
            print(f"  {n:8} agrees with hue on {100 * agree.sum() / dec.sum():5.1f}% of decisive stickers; "
                  f"calls {100 * q.sum() / dec.sum():4.1f}% of them unreadable; "
                  f"top (hue -> model): " + ", ".join(f"{x}->{y} {c}" for (x, y), c in conf.most_common(6)))
        return
    truth = apply("".join(DEFAULT_SCHEME[f] * 9 for f in FACES), a.scramble.split())
    tl = np.array([COLS.index(c) for c in truth]).reshape(6, 9)
    hyps = np.stack([tl[f][ROTS[k]] for f in range(6) for k in range(4)])          # (24, 9)
    # hue match: number of decisive stickers that agree minus those that disagree
    lab = np.full(hue.shape, -1)
    how = Counter()
    first = next(iter(probs))
    for i in range(len(hue)):
        dec = hue[i] < 6
        hs = ((hue[i][None] == hyps) & dec[None]).sum(1) - ((hue[i][None] != hyps) & dec[None]).sum(1) * 1.0
        hb, hclear = match(hs, 2.0)
        hclear = hclear and dec.sum() >= 6 and (hue[i] == hyps[hb])[dec].mean() >= 0.75
        p = probs[first][i]
        vis = p[:, 6] < 0.5
        ms = (np.log(p[:, :6] + 1e-3)[np.arange(9)[None], hyps] * vis[None]).sum(1)
        mb, mclear = match(ms, 4.0)
        mclear = mclear and vis.sum() >= 5
        if hclear and mclear and hb != mb:
            how["contradict"] += 1
            continue
        if hclear:
            lab[i] = hyps[hb]
            how["hue"] += 1
        elif mclear:
            lab[i] = hyps[mb]
            how["model"] += 1
        else:
            how["unclear"] += 1
    ok = lab[:, 0] >= 0
    print(f"faces matched to the true cube: {ok.sum()}/{len(ok)} "
          f"(by hue {how['hue']}, by model only {how['model']}, unclear {how['unclear']}, contradict {how['contradict']})")
    y = lab[ok]
    hq = hue[ok]
    print(f"  {'hue':8} acc {100 * (hq == y)[hq < 6].mean():5.1f}% of the {100 * (hq < 6).mean():.0f}% it is decisive on")
    for n, p in probs.items():
        pred = p[ok].argmax(2)
        col = pred < 6
        acc_all = (pred == y).mean()
        acc_read = (pred == y)[col].mean()
        conf = Counter((COLS[t], (COLS + "?")[c]) for t, c in zip(y.reshape(-1), pred.reshape(-1)) if t != c)
        per = " ".join(f"{COLS[c]}:{100 * (pred == y)[y == c].mean():.0f}" for c in range(6))
        print(f"  {n:8} correct {100 * acc_all:5.1f}% of stickers ({100 * acc_read:5.1f}% of those it reads; "
              f"calls {100 * (~col).mean():4.1f}% unreadable) | per colour {per} | "
              f"top (true -> read): " + ", ".join(f"{x}->{z} {c}" for (x, z), c in conf.most_common(6)))


if __name__ == "__main__":
    main()
