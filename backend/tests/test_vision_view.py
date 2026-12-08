"""The "Live vision" panel summaries (cubevision/vision_view.py)."""
from cubevision.assemble import ScanBuffer, FaceObservation, observation_of
from cubevision.cube import SOLVED, apply
from cubevision.solver.cfop import DEFAULT_SCHEME
from cubevision.vision_view import frame_summary, scan_certainty

#                 W     Y     R     O     G     B
SURE_W = [0.97, 0.0, 0.01, 0.01, 0.01, 0.0]
RED_OR_ORANGE = [0.0, 0.0, 0.58, 0.40, 0.02, 0.0]


def contract_face(centre="W", odd=None):
    """A face as the vision plug-in reports it: grid + confidence + per-colour probs."""
    grid = [["W"] * 3 for _ in range(3)]
    grid[1][1] = centre
    probs = [[list(SURE_W) for _ in range(3)] for _ in range(3)]
    probs[1][1] = None
    conf = [[0.97] * 3 for _ in range(3)]
    if odd:
        r, c = odd
        grid[r][c] = "R"
        probs[r][c] = list(RED_OR_ORANGE)
        conf[r][c] = 0.58
    return {"grid": grid, "confidence": conf, "probs": probs}


def test_frame_summary_sides_stickers_and_least_sure_with_runner_up():
    s = frame_summary([contract_face("W", odd=(0, 2)), contract_face("G")])
    assert s["sides"] == ["W", "G"]
    assert s["stickers"] == 18
    ls = s["least_sure"]
    assert (ls["side"], ls["row"], ls["col"], ls["colour"]) == ("W", 0, 2, "R")
    assert ls["alt"] == "O" and abs(ls["p"] - 0.58) < 1e-6 and abs(ls["alt_p"] - 0.40) < 1e-6
    assert s["screen_rejected"] is False


def test_frame_summary_without_probs_uses_confidence_and_handles_unknowns():
    f = {"grid": [["W", None, "?"], ["W", "W", "W"], ["W", "W", "W"]],
         "confidence": [[0.9, 0, 0], [0.5, 1, 0.8], [0.9, 0.9, 0.9]]}
    s = frame_summary([f], screen_rejected=True)
    assert s["stickers"] == 7
    assert s["least_sure"]["p"] == 0.5 and s["least_sure"]["alt"] is None
    assert s["screen_rejected"] is True


def test_frame_summary_empty_frame():
    assert frame_summary([]) == {**frame_summary([]), "sides": [], "stickers": 0, "least_sure": None}


def test_scan_certainty_per_side_cells_and_views():
    buf = ScanBuffer(DEFAULT_SCHEME)
    state = "".join(DEFAULT_SCHEME[ch] for ch in apply(SOLVED, "R U F'"))
    for k in range(3):
        buf.add(FaceObservation.from_dict(observation_of(state, "U", k, with_up=True)))
    cert = scan_certainty(buf)
    centre = DEFAULT_SCHEME["U"]
    assert list(cert) == [centre]
    side = cert[centre]
    assert side["views"] >= 1 and len(side["cells"]) == 9
    assert side["cells"][4] == [centre, 1.0]
    assert all(0.0 <= p <= 1.0 for _, p in side["cells"])
    assert scan_certainty(ScanBuffer(DEFAULT_SCHEME)) == {}
