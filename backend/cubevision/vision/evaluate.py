"""Evaluate the trained pipeline.

Synthetic held-out split (labels available):
    python -m cubevision.vision.evaluate synth --renders data/rubiks_synth_40k/renders --range 38000:40000 \\
        --patches data/vision/patches/test --out reports/synth

Unlabelled real frames (overlays + per-frame JSON):
    python -m cubevision.vision.evaluate images --images data/real_frames --out reports/real
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .common import COLOURS, GRID_ROTS, LATTICE_ROTS, N_CLASSES
from .dataset import cube_box, labelled_faces, load_label, parse_range
from .decode import DecodeConfig, FaceDet, decode
from .geometry import edge_len, face_homography

VIS_OK, VIS_OCC = 0.75, 0.25


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def lattice_err(pred: np.ndarray, gt: np.ndarray) -> float:
    """Rotation-invariant mean point error, normalised by the GT face edge length."""
    gt = np.asarray(gt)[:, :2]
    e = min(np.linalg.norm(np.asarray(pred)[LATTICE_ROTS[k]] - gt, axis=1).mean() for k in range(4))
    return float(e / max(edge_len(gt), 1e-6))


def match(pred_lats: list[np.ndarray], gt_faces: list[dict], thresh: float = 0.25) -> dict[int, tuple[int, float]]:
    """Greedy one-to-one matching pred -> (gt index, err)."""
    pairs = sorted((lattice_err(p, g["lattice"]), i, j) for i, p in enumerate(pred_lats) for j, g in enumerate(gt_faces))
    out, used = {}, set()
    for e, i, j in pairs:
        if e > thresh or i in out or j in used:
            continue
        out[i] = (j, e)
        used.add(j)
    return out


def cell_to_gt(lattice_up: np.ndarray, gt_face: dict) -> list[dict | None]:
    """For each upright cell (row-major), the GT sticker whose centre is nearest (or None)."""
    H = face_homography(lattice_up)
    cs = np.array([s["center"] for s in gt_face["stickers"]])
    cell = edge_len(np.asarray(gt_face["lattice"])[:, :2]) / 3
    out = []
    for r in range(3):
        for c in range(3):
            if H is None:
                out.append(None)
                continue
            p = H @ np.array([(c + 0.5) * 32, (r + 0.5) * 32, 1.0])
            p = p[:2] / p[2]
            d = np.linalg.norm(cs - p, axis=1)
            k = int(d.argmin())
            out.append(gt_face["stickers"][k] if d[k] < 0.5 * cell else None)
    return out


class Stats:
    def __init__(self):
        self.c = Counter()
        self.lat_err: list[float] = []
        self.conf_mat = np.zeros((6, 7), int)   # gt colour x predicted (6 colours + '?')

    def frac(self, a, b):
        return self.c[a] / self.c[b] if self.c[b] else float("nan")


def score_faces(faces: list[FaceDet], gt_faces: list[dict], st: Stats):
    m = match([f.lattice for f in faces], gt_faces)
    st.c["out_faces"] += len(faces)
    for i, f in enumerate(faces):
        if i not in m:
            st.c["out_unmatched"] += 1
            continue
        g = gt_faces[m[i][0]]
        st.c["out_matched"] += 1
        st.c["id_ok"] += f.letter == g["face"]
        if f.letter != g["face"]:
            continue
        st.c["centre_inferred"] += f.center_inferred
        cells = cell_to_gt(f.lattice, g)
        rot_ok = True
        net_of_up = np.argsort(GRID_ROTS[f.k_abs]) if f.k_abs is not None else None
        for i_up, (s, ch) in enumerate(zip(cells, [x for row in f.grid for x in row])):
            if s is None or i_up == 4:
                continue
            if net_of_up is not None and int(net_of_up[i_up]) != s["idx"]:
                rot_ok = False
            v = s["visible_frac"]
            if v >= VIS_OK:
                st.c["vis"] += 1
                if ch == "?":
                    st.c["vis_abstain"] += 1
                else:
                    st.c["vis_answered"] += 1
                    st.c["vis_correct"] += ch == s["color"]
                st.conf_mat[COLOURS.index(s["color"]), 6 if ch == "?" else COLOURS.index(ch)] += 1
            elif v <= VIS_OCC:
                st.c["occ"] += 1
                st.c["occ_q"] += ch == "?"
        if f.k_abs is not None:
            st.c["rot_given"] += 1
            st.c["rot_ok"] += rot_ok


def eval_synth(plugin, renders: Path, rg: range, out: Path, n_overlays: int = 24) -> dict:
    from .plugin import annotate
    out.mkdir(parents=True, exist_ok=True)
    variants = {"full": DecodeConfig(), "no_pieces": DecodeConfig(use_pieces=False)}
    S = {k: Stats() for k in variants}
    det = Counter()
    pose_errs = []
    times = defaultdict(list)
    per_frame_ok = Counter()
    for n, idx in enumerate(rg):
        stem = f"{idx:06d}"
        lbl = load_label(renders / "labels" / f"{stem}.json")
        img = cv2.imread(str(renders / "images" / f"{stem}.jpg"))
        H, W = img.shape[:2]
        gt_box = cube_box(lbl, W, H)
        gt_faces = labelled_faces(lbl)
        res = plugin.process(img)
        for k, v in res.timings.items():
            times[k].append(v)
        det["frames"] += 1
        if res.box and gt_box and iou(res.box, gt_box) >= 0.5:
            det["box_hit"] += 1
        # stage 2 geometry
        m = match([f.lattice for f in res.raw], gt_faces, thresh=1.0)
        det["gt_faces"] += len(gt_faces)
        det["pred_faces"] += len(res.raw)
        for i, (j, e) in m.items():
            pose_errs.append(e)
        det["face_found"] += sum(e < 0.15 for _, e in m.values())
        # decoding variants on the same stage-2 output
        for name, cfg in variants.items():
            faces = res.faces if name == "full" else decode(copy.deepcopy(res.raw), cfg)
            score_faces(faces, gt_faces, S[name])
        per_frame_ok["frames_with_output"] += bool(res.faces)
        if n < n_overlays:
            cv2.imwrite(str(out / f"{stem}.jpg"), annotate(img, res), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if (n + 1) % 200 == 0:
            s = S["full"]
            print(f"{n + 1}/{len(rg)}  box recall {det['box_hit'] / det['frames']:.3f}  "
                  f"sticker acc {s.frac('vis_correct', 'vis_answered'):.4f}  id {s.frac('id_ok', 'out_matched'):.4f}",
                  flush=True)
    pe = np.array(pose_errs) if pose_errs else np.array([np.nan])
    report = {
        "frames": det["frames"],
        "stage1_box_recall@0.5": det["box_hit"] / det["frames"],
        "stage2_face_recall@0.15": det["face_found"] / max(det["gt_faces"], 1),
        "stage2_faces_pred_per_frame": det["pred_faces"] / det["frames"],
        "stage2_lattice_nme_median": float(np.median(pe)),
        "stage2_lattice_pck@0.1": float((pe < 0.1).mean()),
        "frames_with_output": per_frame_ok["frames_with_output"] / det["frames"],
        "latency_ms": {k: {"median": 1000 * float(np.median(v)), "p95": 1000 * float(np.percentile(v, 95))}
                       for k, v in times.items()},
    }
    for name, s in S.items():
        report[name] = {
            "faces_out_per_frame": s.c["out_faces"] / det["frames"],
            "face_precision(geom)": s.frac("out_matched", "out_faces"),
            "face_identity_acc": s.frac("id_ok", "out_matched"),
            "centres_inferred": s.c["centre_inferred"],
            "sticker_acc_answered": s.frac("vis_correct", "vis_answered"),
            "sticker_coverage(visible)": s.frac("vis_answered", "vis"),
            "sticker_acc_all_visible": s.frac("vis_correct", "vis"),
            "occluded_reported_?": s.frac("occ_q", "occ"),
            "rotation_given": s.c["rot_given"],
            "rotation_acc": s.frac("rot_ok", "rot_given"),
            "confusion(gt rows WYROGB, pred cols WYROGB?)": s.conf_mat.tolist(),
        }
    with open(out / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def eval_patches(colour_path: Path, patch_dir: Path) -> dict:
    from .colour import ColourClassifier, load_shards
    clf = ColourClassifier(colour_path)
    x, y = load_shards(patch_dir)
    p = np.concatenate([clf(x[i:i + 4096]) for i in range(0, len(x), 4096)])
    pred = p.argmax(1)
    cm = np.zeros((N_CLASSES, N_CLASSES), int)
    np.add.at(cm, (y, pred), 1)
    return {"patch_acc": float((pred == y).mean()), "n": int(len(y)),
            "per_class_recall": {c: float(cm[i, i] / max(cm[i].sum(), 1)) for i, c in enumerate(COLOURS + "?")},
            "confusion(rows gt WYROGB?)": cm.tolist()}


def eval_images(plugin, images: list[Path], out: Path) -> dict:
    from .plugin import annotate
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for p in images:
        img = cv2.imread(str(p))
        res = plugin.process(img)
        cv2.imwrite(str(out / p.name), annotate(img, res), [cv2.IMWRITE_JPEG_QUALITY, 85])
        from .decode import to_contract
        frames.append({"image": p.name, "box_conf": res.box_conf, "faces": [to_contract(f) for f in res.faces],
                       "ms": 1000 * res.timings.get("total", 0)})
    with open(out / "frames.json", "w") as f:
        json.dump(frames, f, indent=1)
    return {"frames": len(frames), "with_box": sum(f["box_conf"] > 0 for f in frames),
            "with_faces": sum(bool(f["faces"]) for f in frames),
            "faces_per_frame": float(np.mean([len(f["faces"]) for f in frames])) if frames else 0,
            "median_ms": float(np.median([f["ms"] for f in frames])) if frames else 0}


def main():
    from .plugin import CubeVisionPlugin
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("synth")
    a1.add_argument("--renders", type=Path, required=True)
    a1.add_argument("--range", default="38000:40000")
    a1.add_argument("--patches", type=Path, default=None)
    a1.add_argument("--out", type=Path, required=True)
    a1.add_argument("--models", type=Path, default=None)
    a2 = sub.add_parser("images")
    a2.add_argument("--images", type=Path, required=True)
    a2.add_argument("--out", type=Path, required=True)
    a2.add_argument("--models", type=Path, default=None)
    a = ap.parse_args()
    plugin = CubeVisionPlugin(a.models)
    t0 = time.time()
    if a.cmd == "synth":
        rep = eval_synth(plugin, a.renders, parse_range(a.range), a.out)
        if a.patches:
            from .common import default_model_dir
            rep["colour_patches_gt_lattice"] = eval_patches((a.models or default_model_dir()) / "colour.pt", a.patches)
            with open(a.out / "report.json", "w") as f:
                json.dump(rep, f, indent=2)
    else:
        ims = sorted(p for p in a.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        rep = eval_images(plugin, ims, a.out)
    rep_short = {k: v for k, v in rep.items() if "confusion" not in k}
    for k in ("full", "no_pieces"):
        if k in rep_short:
            rep_short[k] = {kk: vv for kk, vv in rep[k].items() if "confusion" not in kk}
    if "colour_patches_gt_lattice" in rep_short:
        rep_short["colour_patches_gt_lattice"] = {k: v for k, v in rep["colour_patches_gt_lattice"].items()
                                                  if "confusion" not in k}
    print(json.dumps(rep_short, indent=2))
    print(f"evaluated in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
