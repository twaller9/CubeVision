"""'Hold the cube a little higher': the coach speaks up when the cube is cut off at a frame edge."""
import numpy as np

from cubevision import server
from cubevision.coach import FRAMING_LINES
from test_coach import Harness, run, settle


class Last:
    def __init__(self, box):
        self.box = box


def test_framing_edge_from_box():
    img = np.zeros((896, 504, 3), np.uint8)
    assert server._framing(Last((150, 700, 330, 895)), img) == "bottom"
    assert server._framing(Last((150, 300, 330, 480)), img) == ""
    assert server._framing(Last((150, 2, 330, 180)), img) == "top"
    assert server._framing(Last((1, 300, 180, 480)), img) == "left"
    assert server._framing(Last((330, 300, 503, 480)), img) == "right"
    assert server._framing(Last(None), img) is None and server._framing(None, img) is None


async def feed(h, edges, dt=0.1):
    for e in edges:
        await h.clock.advance(dt)
        h.coach.note_framing(e)
        await h.coach.frame([])
    await h.coach.tick()
    await settle()


def test_cube_at_the_bottom_edge_gets_a_spoken_hint_once():
    async def main():
        h = Harness(vision=True)
        await h.coach.frame([])
        await settle()
        await feed(h, ["bottom", "", "bottom", None, "bottom", "", "bottom", "bottom", "", "bottom"] * 3)
        said = [s for s in h.spoken() if s in FRAMING_LINES["bottom"]]
        assert len(said) == 1, h.spoken()
        assert h.of("speech")[-1]["kind"] == "nudge"
        n = len(h.spoken())
        await feed(h, ["bottom"] * 60)                   # 6 s later: not repeated yet, and no other nag on top
        assert len(h.spoken()) == n, h.spoken()[n:]
        await feed(h, ["bottom"] * 120)                  # past FRAMING_EVERY_S: said again
        said = [s for s in h.spoken() if s in FRAMING_LINES["bottom"]]
        assert len(said) == 2 and said[0] != said[1]          # said again, in other words
    run(main())


def test_no_hint_when_the_cube_is_in_view_or_only_briefly_clipped():
    async def main():
        h = Harness(vision=True)
        await h.coach.frame([])
        await settle()
        await feed(h, [""] * 40)
        await feed(h, ["bottom", ""] + [""] * 30)
        assert not any(s in pool for pool in FRAMING_LINES.values() for s in h.spoken())
        # the cube slid out through the left edge: frames with no cube right after count too
        await feed(h, ["left", "left", None, None, None, "left", None, None, "left", None] * 3)
        assert any(s in FRAMING_LINES["left"] and "to your right" in s for s in h.spoken())
    run(main())
