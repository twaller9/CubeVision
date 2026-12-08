"""Vision pipeline tests.

Geometry/decoding tests use real Blender labels (tests/fixtures/vision/*.json, from the
held-out test split) with ground-truth lattices, so they need no trained model.
The model test at the bottom is skipped when no weights are installed.
"""
import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

from cubevision.assemble import FaceObservation, ScanBuffer, observation_of, rotate  # noqa: E402
from cubevision.cube import FACES, FACE_TURNS, SOLVED, apply  # noqa: E402
from cubevision.solver.cfop import DEFAULT_SCHEME  # noqa: E402
from cubevision.vision.common import (COLOURS, COLOUR_OF_FACE, GRID_ROTS, LATTICE_ROTS, OCCLUDED,  # noqa: E402
                                      default_model_dir, upright_rotation)
from cubevision.vision.dataset import canonical_lattice, labelled_faces  # noqa: E402
from cubevision.vision.decode import CORNER_TUPLES, EDGE_TUPLES, DecodeConfig, FaceDet, decode, to_contract  # noqa: E402
from cubevision.vision.geometry import face_homography, shared_edge  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "vision"
LABELS = sorted(FIX.glob("*.json"))


def colour_state(lbl):
    return "".join(COLOUR_OF_FACE[c] for c in lbl["cube"]["state"])


def gt_dets(lbl, rng, noise=0.0, occ_vis=0.5):
    """FaceDets as a perfect stage 2 + colour CNN would produce them (random cyclic order)."""
    dets = []
    for f in labelled_faces(lbl):
        lat = np.asarray(f["lattice"], dtype=float)[:, :2]
        lat = lat + rng.normal(0, noise, lat.shape) if noise else lat
        P = np.full((9, 7), 0.01)
        for s in f["stickers"]:
            P[s["idx"], COLOURS.index(s["color"]) if s["visible_frac"] > occ_vis else OCCLUDED] = 0.94
        k = rng.integers(4)
        d = FaceDet(lattice=lat[LATTICE_ROTS[k]], probs=P[GRID_ROTS[k]])
        d.true = f["face"]
        dets.append(d)
    return dets


# ----------------------------------------------------------------------------- helpers
def test_rotation_perms_match_assembler_convention():
    g = [list("abc"), list("def"), list("ghi")]
    flat = np.array([c for r in g for c in r])
    for k in range(4):
        assert [list(r) for r in flat[GRID_ROTS[k]].reshape(3, 3)] == rotate(g, k)
    # rotating the lattice and then reading the 3x3 cells agrees with rotating the cells
    lat = np.arange(16).reshape(4, 4)
    for k in range(4):
        L = lat.reshape(-1)[LATTICE_ROTS[k]].reshape(4, 4)
        cells = np.array([L[r, c] for r in range(3) for c in range(3)])         # top-left corner of each cell
        cells0 = np.array([lat[r, c] for r in range(3) for c in range(3)])
        # after rotation the top-left corner of cell i is some corner of the original cell GRID_ROTS[k][i]
        for i in range(9):
            r0, c0 = divmod(int(GRID_ROTS[k][i]), 3)
            assert cells[i] in {lat[r0 + a, c0 + b] for a in (0, 1) for b in (0, 1)}
        assert len(cells0) == 9


def test_upright_rotation_puts_row0_on_top():
    for p in LABELS:
        lbl = json.loads(p.read_text())
        for f in lbl["faces"]:
            lat, _ = canonical_lattice(f["lattice"])
            xy = lat[:, :2]
            top = (xy[0] + xy[3]) / 2
            others = [(xy[3] + xy[15]) / 2, (xy[15] + xy[12]) / 2, (xy[12] + xy[0]) / 2]
            centre = xy[[0, 3, 15, 12]].mean(0)
            ang = lambda v: abs(np.arctan2(v[0] - centre[0], -(v[1] - centre[1])))  # noqa: E731
            assert all(ang(top) <= ang(o) + 1e-9 for o in others)
            assert upright_rotation(xy) == 0


def test_homography_reprojects_lattice():
    lbl = json.loads(LABELS[0].read_text())
    f = labelled_faces(lbl)[0]
    xy = np.asarray(f["lattice"])[:, :2]
    H = face_homography(xy)
    from cubevision.vision.geometry import CANON
    pr = (H @ np.c_[CANON, np.ones(16)].T).T
    pr = pr[:, :2] / pr[:, 2:]
    assert np.abs(pr - xy).max() < 3.0       # only lens distortion / layer misalignment


def test_adjacent_faces_detected_with_correct_edges():
    from cubevision.assemble import NEIGHBOURS
    n = 0
    for p in LABELS:
        lbl = json.loads(p.read_text())
        fs = labelled_faces(lbl)
        for a in fs:
            for b in fs:
                if a is b:
                    continue
                e = shared_edge(np.asarray(a["lattice"])[:, :2], np.asarray(b["lattice"])[:, :2])
                assert e is not None
                assert NEIGHBOURS[a["face"]][e[0]] == b["face"]
                n += 1
    assert n > 20


# ----------------------------------------------------------------------------- decoding
@pytest.mark.parametrize("noise", [0.0, 1.5])
def test_decode_ground_truth_is_exact(noise):
    rng = np.random.default_rng(0)
    n_faces = n_rot = 0
    for p in LABELS:
        lbl = json.loads(p.read_text())
        state = colour_state(lbl)
        for f in decode(gt_dets(lbl, rng, noise)):
            assert f.letter == f.true
            n_faces += 1
            o = to_contract(f)
            net = [state[FACES.index(f.letter) * 9 + i] for i in range(9)]
            if f.k_abs is not None:
                n_rot += 1
                g = [c for r in rotate(o["grid"], f.k_abs) for c in r]
                assert all(a == "?" or a == b for a, b in zip(g, net))
            else:
                # without a rotation the grid still matches some rotation of the face
                assert any(all(a == "?" or a == b for a, b in zip([c for r in rotate(o["grid"], k) for c in r], net))
                           for k in range(4))
    assert n_faces > 30 and n_rot > 15


def test_occluded_centre_is_inferred_from_neighbours():
    rng = np.random.default_rng(1)
    hits = 0
    for p in LABELS:
        lbl = json.loads(p.read_text())
        dets = gt_dets(lbl, rng)
        if len(dets) != 3 or any(d.probs[4][OCCLUDED] > 0.5 for d in dets) or \
                (dets[0].probs[:, OCCLUDED] > 0.5).sum() > 5:
            continue   # need the other two centres and enough of this face visible
        dets[0].probs[4] = np.full(7, 0.01)   # hide the centre of one face
        dets[0].probs[4][OCCLUDED] = 0.94   # ...and mark it occluded
        out = {f.true: f for f in decode(dets)}
        f = out.get(dets[0].true)
        assert f is not None and f.letter == f.true and f.center_inferred
        hits += 1
    assert hits >= 3


def test_ambiguous_occluded_centre_is_dropped_not_guessed():
    rng = np.random.default_rng(2)
    for p in LABELS:
        lbl = json.loads(p.read_text())
        dets = gt_dets(lbl, rng)
        if len(dets) != 2 or any(d.probs[4][OCCLUDED] > 0.5 for d in dets) or \
                any((d.probs[:, OCCLUDED] > 0.5).sum() > 5 for d in dets):
            continue
        dets[1].probs[4] = np.full(7, 0.01)
        dets[1].probs[4][OCCLUDED] = 0.94
        out = decode(dets)
        assert [f.true for f in out] == [dets[0].true]
        assert out[0].k_abs is None


def test_legal_piece_tables():
    assert CORNER_TUPLES.shape == (24, 3) and EDGE_TUPLES.shape == (24, 2)
    assert len({tuple(t) for t in CORNER_TUPLES}) == 24 and len({tuple(t) for t in EDGE_TUPLES}) == 24


def test_piece_constraints_fix_red_orange_confusion():
    """An R/O sticker of a fully visible corner, read with the wrong colour (50/40), is
    fixed by the corner's chirality. (With only 2 stickers of a corner visible, R vs O is
    genuinely undecidable, so only the corner shared by all three faces is tested.)"""
    rng = np.random.default_rng(3)
    tried = fixed = 0
    cell_of_corner = {0: 0, 3: 2, 12: 6, 15: 8}
    for p in LABELS:
        lbl = json.loads(p.read_text())
        dets = gt_dets(lbl, rng, occ_vis=0.3)
        if len(dets) != 3:
            continue
        clean = {f.true: to_contract(f)["grid"] for f in decode(copy.deepcopy(dets))}
        d = dets[0]
        scale = np.linalg.norm(d.lattice[0] - d.lattice[3])
        for li, ci in cell_of_corner.items():
            near = [min(np.linalg.norm(o.lattice - d.lattice[li], axis=1)) < 0.1 * scale for o in dets[1:]]
            if not all(near) or d.probs[ci][OCCLUDED] > 0.5:
                continue
            c = int(np.argmax(d.probs[ci][:6]))
            if COLOURS[c] not in "RO":
                continue
            bad = copy.deepcopy(dets)
            other = COLOURS.index("O" if COLOURS[c] == "R" else "R")
            bad[0].probs[ci][:6] = 0.01
            bad[0].probs[ci][other], bad[0].probs[ci][c] = 0.5, 0.4
            out = {f.true: to_contract(f)["grid"] for f in decode(bad)}
            nopiece = {f.true: to_contract(f)["grid"] for f in decode(copy.deepcopy(bad), DecodeConfig(use_pieces=False))}
            tried += 1
            fixed += out.get(d.true) == clean.get(d.true)
            assert nopiece.get(d.true) != clean.get(d.true)     # the corruption is real
    assert tried >= 2 and fixed == tried


# ----------------------------------------------------------------------------- backend contract
def coloured(scr):
    return "".join(DEFAULT_SCHEME[c] for c in apply(SOLVED, scr))


def test_neighbors_field_pins_rotation_from_any_edge():
    rng = random.Random(0)
    for _ in range(30):
        st = coloured([rng.choice(FACE_TURNS) for _ in range(25)])
        sb = ScanBuffer(DEFAULT_SCHEME)
        for f in FACES:
            d = observation_of(st, f, rng.randrange(4), with_neighbors=True)
            keep = rng.choice(["top", "right", "bottom", "left"])
            d["neighbors"] = {k: (v if k == keep else None) for k, v in d["neighbors"].items()}
            sb.add(FaceObservation.from_dict(d))
        r = sb.assemble()
        assert r.ok and r.state == st


def test_decoded_labels_feed_scanbuffer_with_correct_rotation():
    rng = np.random.default_rng(4)
    checked = 0
    for p in LABELS:
        lbl = json.loads(p.read_text())
        state = colour_state(lbl)
        for f in decode(gt_dets(lbl, rng, occ_vis=0.0)):
            if f.k_abs is None:
                continue
            sb = ScanBuffer(DEFAULT_SCHEME)
            sb.add(FaceObservation.from_dict(to_contract(f)))
            fv = sb.faces[COLOUR_OF_FACE[f.letter]]
            k = fv.abs_rot_votes.most_common(1)[0][0]
            net = [state[FACES.index(f.letter) * 9 + i] for i in range(9)]
            got = [c for r in rotate(fv.consensus(), k) for c in r]
            assert all(a == "?" or a == b for a, b in zip(got, net))
            checked += 1
    assert checked > 15


# ----------------------------------------------------------------------------- trained models
MODELS = default_model_dir()
needs_models = pytest.mark.skipif(not all((MODELS / f).exists() for f in ("det.pt", "pose.pt", "colour.pt")),
                                  reason="trained weights not installed")


@pytest.fixture(scope="module")
def plugin():
    from cubevision.vision.plugin import CubeVisionPlugin
    return CubeVisionPlugin()


@needs_models
def test_plugin_contract_on_renders(plugin):
    for img in sorted(FIX.glob("*.jpg")):
        faces = plugin.detect(img.read_bytes())
        lbl = json.loads(img.with_suffix(".json").read_text())
        truth = {f["face"] for f in labelled_faces(lbl)}
        for d in faces:
            FaceObservation.from_dict(d)          # backend accepts it
            assert len(d["grid"]) == 3 and all(len(r) == 3 for r in d["grid"])
            assert d["grid"][1][1] in COLOURS
            assert {v for v in COLOUR_OF_FACE.items() if v[1] == d["grid"][1][1]}.pop()[0] in truth
    assert plugin.detect(b"not a jpeg") == []


@needs_models
def test_plugin_through_server(plugin, monkeypatch):
    from fastapi.testclient import TestClient

    import cubevision.server as server
    monkeypatch.setattr(server, "vision", plugin)
    c = TestClient(server.app)
    img = sorted(FIX.glob("*.jpg"))[0].read_bytes()
    r = c.post("/api/vtest/frame", content=img, headers={"Content-Type": "image/jpeg"})
    assert r.status_code == 200


@needs_models
def test_plugin_box_tracking_skips_detector_and_keeps_faces(plugin):
    import cv2
    img = cv2.imread(str(sorted(FIX.glob("*.jpg"))[0]))
    plugin.reset()
    full = plugin.infer_raw(img, track=False)
    plugin.reset()
    first = plugin.process(img)                       # detector runs, box remembered
    second = plugin.process(img)                      # same frame: crop from the tracked faces
    assert first.timings["stage1"] > 0 and second.timings["stage1"] == 0
    assert len(second.faces) == len(first.faces) >= 1
    assert {f.letter for f in second.faces} == {f.letter for f in first.faces}
    assert len(full.faces) >= len(first.raw)
    plugin.reset()
    assert plugin._track is None
