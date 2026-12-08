"""Everything the coach says, in beginner language. Never cube notation.

The coach never tells the user how to hold the cube. A side is named by the colour of its
centre piece (centres never move relative to each other), and a turn is clockwise,
counter-clockwise or a half turn *as seen looking straight at that side*. Face letters
(U R F D L B) only exist inside the solving frame; `colours` maps them to centre colours.
The solver's step titles and explanations use notation, jargon (OLL, PLL, F2L) and
positional words; this module renames them for speech and for the step list on screen.
"""
from __future__ import annotations

import re

from .cube import parse
from .solver.cfop import COLOR_NAMES

DIRECTION = {"": "clockwise", "'": "counter-clockwise", "2": "a half turn"}
LOOK = "as if you were looking straight at that side"

# Shorter forms for later moves of a step: same meaning, a little variety.
# {c} = colour name, {C} = capitalised, {d} = direction ("clockwise", "a half turn", ...)
SHORT_FORMS = (
    "Now the {c} side, {d}.",
    "{C} side, {d}.",
    "Then the {c} side, {d}.",
    "Turn the {c} side {d}.",
)

# Words that place something relative to the user. Never in move instructions or step lines.
POSITIONAL = re.compile(r"\b(front|back|left|right|top|bottom|up|down|upper|lower|above|below|"
                        r"toward|towards|away|facing|behind|steering)\b", re.I)


def colour_name(c: str) -> str:
    return COLOR_NAMES.get(c, c)


def _side(colours: dict[str, str] | None, face: str, default: str = "") -> str:
    if colours and face in colours:
        return colour_name(colours[face])
    return colour_name(default) if default else ""


def direction(move: str) -> str:
    """'clockwise' | 'counter-clockwise' | 'a half turn' (looking straight at the turned side)."""
    return DIRECTION[move[1:].replace("’", "'")]


def say_move(move: str, colours: dict[str, str] | None = None, first: bool = True, form: int = 0,
             explain: bool = False) -> str:
    """One instruction sentence for a face turn in the solving frame.

    colours: face letter -> centre colour letter in the solving frame.
    first:   the clearest full form ("Turn the side with the blue centre clockwise.");
             otherwise one of SHORT_FORMS, picked by `form`.
    explain: add what clockwise means (only with the full form of a quarter turn).
    """
    face, d = move[0], direction(move)
    col = _side(colours, face)
    if not col:     # no colours known (never in practice): still no positional words
        return f"Turn that side {d}." if d != DIRECTION["2"] else "Turn that side a half turn."
    if first or explain:
        if move.endswith("2"):
            return f"Turn the side with the {col} centre a half turn, either way."
        return f"Turn the side with the {col} centre {d}" + (f", {LOOK}." if explain else ".")
    return SHORT_FORMS[form % len(SHORT_FORMS)].format(c=col, C=col.capitalize(), d=d)


def short_move(move: str, colours: dict[str, str] | None = None) -> str:
    """A few words for the LLM context and the move log: 'the blue side clockwise'."""
    col = _side(colours, move[0])
    return f"the {col} side {direction(move)}" if col else f"one side {direction(move)}"


def say_moves(moves: list[str], colours: dict[str, str] | None = None) -> str:
    return ", then ".join(short_move(m, colours) for m in moves) if moves else "nothing"


# ------------------------------------------------------------------ steps
def _stage(step) -> str:
    """Which kind of step this is: cross | f2l | eo | co | cp | ep | oll | pll | auf."""
    if step.phase in ("cross", "f2l", "auf"):
        return step.phase
    t = step.title.lower()
    for prefix, key in (("orient edges", "eo"), ("orient corners", "co"), ("permute corners", "cp"),
                        ("permute edges", "ep"), ("oll", "oll"), ("pll", "pll")):
        if t.startswith(prefix):
            return key
    return step.phase


def slot_words(slot: str, colours: dict[str, str] | None = None) -> str:
    """The two side colours of an F2L slot ('green and red'); 'matching' without colours."""
    if colours and slot and all(f in colours for f in slot):
        return " and ".join(colour_name(colours[f]) for f in slot)
    return "matching"


def slot_place(slot: str, colours: dict[str, str]) -> str:
    """Where an F2L pair goes: 'the slot between the green and red sides'."""
    return f"the slot between the {slot_words(slot, colours)} sides"


def pair_colours(slot: str, colours: dict[str, str]) -> str:
    return " and ".join(colour_name(colours[f]) for f in slot) if slot else ""


def _tb(colours: dict[str, str]) -> tuple[str, str]:
    """(last-layer colour, cross colour) names."""
    return _side(colours, "U", "Y"), _side(colours, "D", "W")


def step_name(step, colours: dict[str, str]) -> str:
    """'the white cross', 'the green and red pair', 'the yellow corners'..."""
    st = _stage(step)
    top, bottom = _tb(colours)
    if st == "f2l":
        return f"the {pair_colours(step.slot, colours)} pair" if step.slot else "that pair"
    return {
        "cross": f"the {bottom} cross",
        "eo": f"the {top} cross",
        "co": f"the {top} side",
        "cp": f"the {top} corners",
        "ep": f"the {top} edges",
        "oll": f"the {top} side",
        "pll": f"the {top} layer",
        "auf": "the final turn",
    }.get(st, "that step")


def step_title(step, colours: dict[str, str], pair_no: int = 0) -> str:
    """Friendly title for the on-screen step list."""
    st = _stage(step)
    top, bottom = (s.capitalize() for s in _tb(colours))
    return {
        "cross": f"{bottom} cross",
        "f2l": f"Pair {pair_no}: {pair_colours(step.slot, colours)}" if pair_no and step.slot
        else "Corner and edge pair",
        "eo": f"{top} cross",
        "co": f"{top} side",
        "cp": f"{top} corners",
        "ep": f"{top} edges",
        "oll": f"{top} side",
        "pll": f"Finish the {top.lower()} layer",
        "auf": "Final turn",
    }.get(st, step.title)


_NEXT_PAIR = (
    "Next pair: the {p} corner and edge, between the {p} sides.",
    "Now the {p} pair. It goes between the {p} sides.",
    "On to the {p} corner and edge, for the slot between the {p} sides.",
    "And now the {p} pair, between those two sides.",
)


def step_intro(step, colours: dict[str, str], pair_no: int = 0, first_pair: bool = False,
               first: bool = False, variant: int = 0) -> str:
    st = _stage(step)
    top, bottom = _tb(colours)
    if st == "cross":
        lead = "First, let's" if first else "Let's"
        return (f"{lead} solve the {bottom} cross: four {bottom} edge pieces around the {bottom} centre, "
                f"each one matching the centre of the side next to it.")
    if st == "f2l":
        p = pair_colours(step.slot, colours)
        if first_pair:
            return ("Now the first two layers. We'll join a corner with its edge and slot them in "
                    f"together, four times. First: the {p} pair, between the {p} sides.")
        return _NEXT_PAIR[variant % len(_NEXT_PAIR)].format(p=p)
    return {
        "eo": f"Now the last layer, the {top} side! First, let's make a {top} cross.",
        "co": f"Next, let's make the whole {top} side {top}.",
        "cp": f"Now let's put the corners of the {top} side in their correct spots.",
        "ep": f"Last step: let's move the edges of the {top} side into place.",
        "oll": f"Now the last layer, the {top} side! One sequence makes all of it {top}. The rest of the "
               f"cube will look scrambled partway through, that's normal, it all falls into place by the end.",
        "pll": f"Last big step: one sequence that moves the pieces around the {top} side into their final "
               f"places. Again, it looks messy in the middle and is whole again at the end.",
        "auf": f"Just one last turn of the {top} side.",
    }.get(st, "Next step.")


_FACE_OF = {"top": "U", "bottom": "D", "front": "F", "back": "B", "right": "R", "left": "L"}


def _colourise_case(case: str, colours: dict[str, str]) -> str:
    """The solver's 'where is this piece' words (top layer, front-right slot...) in colours."""
    def side(word: str) -> str:
        return _side(colours, _FACE_OF[word.lower()], "")

    def between(a: str, b: str | None) -> str:
        return f"between the {side(a)} and {side(b)} sides" if b else f"next to the {side(a)} side"

    w = r"(top|bottom|front|back|right|left)"
    case = re.sub(rf"stuck in the {w}-{w} slot",
                  lambda m: f"stuck in the slot between the {side(m[1])} and {side(m[2])} sides", case)
    case = re.sub(rf"in the (top|bottom) layer at the {w}(?:-{w})?",
                  lambda m: f"in the {side(m[1])} layer, {between(m[2], m[3])}", case)
    case = re.sub(rf"\bthe {w}-{w} slot",
                  lambda m: f"the slot between the {side(m[1])} and {side(m[2])} sides", case)
    return case


def step_why(step, colours: dict[str, str]) -> str:
    """Plain explanation of the current step for the LLM context."""
    st = _stage(step)
    top, bottom = _tb(colours)
    if st == "f2l":
        p = pair_colours(step.slot, colours)
        return (f"This pair is the {p} corner and edge. Where they are now: "
                f"{_colourise_case(step.case, colours)}. We join the corner and edge next to the {top} "
                f"side, then put them together into {slot_place(step.slot, colours)} without breaking "
                f"the {bottom} cross.")
    return {
        "cross": (f"The {bottom} cross is the foundation: four {bottom} edges around the {bottom} centre, "
                  f"each matching the centre of the side next to it. Everything else is built around it."),
        "eo": f"The edges of the {top} side get flipped so their {top} stickers are on the {top} side, "
              f"making a {top} cross.",
        "co": f"The corners of the {top} side get twisted so the whole {top} side becomes {top}.",
        "cp": f"The corners of the {top} side get swapped around so each one sits between its matching "
              f"side colours.",
        "ep": f"The edges of the {top} side get cycled so every side colour matches. Then the cube is solved.",
        "oll": f"A single sequence, picked for exactly this pattern of the {top} side, that twists and flips "
               f"its pieces so the whole {top} side is {top} in one go. The first two layers get scrambled "
               f"along the way and are restored by the end of the sequence.",
        "pll": f"A single sequence, picked for exactly this arrangement, that moves the pieces around the "
               f"{top} side to their final spots in one go, keeping the {top} side {top}. Then at most "
               f"one last turn of the {top} side and the cube is solved.",
        "auf": f"The {top} side just needs one last turn so it matches the sides around it.",
    }.get(st, "")


_DONE = {
    "last_pair": ("That's the first two layers done. Great work!", "First two layers, done! Really nice.",
                  "Both of the first two layers are finished. Great job!", "That's two layers solved. Nicely done!"),
    "f2l": ("Nice, that pair is in!", "Pair done!", "That one's in. Nice!", "Great, another pair in place."),
    "cross": ("Nice, that's the {b} cross!", "{B} cross done!", "There's your {b} cross. Great start!",
              "The {b} cross is finished. Nice!"),
    "eo": ("There's your {t} cross.", "{T} cross done!", "Nice, the {t} cross is there.", "That's the {t} cross."),
    "co": ("The whole {t} side is {t} now!", "{T} side done!", "Look, the {t} side is all {t}!",
           "That's the whole {t} side. Nice!"),
    "cp": ("Corners are in place.", "The corners are done.", "Nice, the corners are where they belong.",
           "That's the corners sorted."),
    "ep": ("Looking good!", "Nice!", "Great, nearly there!", "That part's done!"),
    "pll": ("That's the last sequence done!", "Great, that was the long one!", "Nice, every piece is sorted.",
            "Done, the hard part's over!"),
}
_DONE["oll"] = _DONE["co"]


def step_done_line(step, colours: dict[str, str], pair_no: int = 0, last_pair: bool = False,
                   variant: int = 0) -> str:
    st = _stage(step)
    if st == "auf":
        return ""
    top, bottom = _tb(colours)
    pool = _DONE["last_pair" if st == "f2l" and last_pair else st] if st in _DONE else ("Done!",)
    return pool[variant % len(pool)].format(t=top, T=top.capitalize(), b=bottom, B=bottom.capitalize())


_SKIP = (
    "Lucky! {N} {is} already done, so we can skip it.",
    "Good news: {n} {is} already done.",
    "{N} {is} already in place, so we skip ahead.",
    "No work needed for {n}, it's already done!",
)


def skip_line(step, colours: dict[str, str], variant: int = 0) -> str:
    n = step_name(step, colours)
    t = _SKIP[variant % len(_SKIP)]
    return t.format(n=n, N=n[0].upper() + n[1:], **{"is": "are" if n.endswith("s") else "is"})


def phase_title(phase: str, colours: dict[str, str]) -> str:
    top, bottom = _tb(colours)
    return {"cross": f"{bottom.capitalize()} cross", "f2l": "First two layers",
            "oll": f"{top.capitalize()} side", "pll": "Finish", "auf": "Finish"}.get(phase, phase)


def colour_rules(colours: dict[str, str]) -> str:
    """How the coach talks about the cube, for the LLM context."""
    pairs = ", ".join(f"{_side(colours, a)} is opposite {_side(colours, b)}" for a, b in ("DU", "FB", "RL"))
    top, bottom = _tb(colours)
    return ("How we talk about the cube: the user holds it any way they like; we never tell them how to "
            "hold it. Each side is named by the colour of its centre piece (centres never move): "
            f"{pairs}. A turn is clockwise or counter-clockwise as if looking straight at that side, or a "
            f"half turn. The {bottom} cross is built around the {bottom} centre; the last layer is the "
            f"{top} side.")


# ------------------------------------------------------------------ safety net
_NOTATION = re.compile(r"(?<![A-Za-z0-9])([URFDLBMESxyz]w?|[urfdlb])(2'?|'|’)?(?![A-Za-z0-9])")
_JARGON = re.compile(r"\b(OLL|PLL|AUF|F2L|CFOP)\b", re.I)
_JARGON_WORDS = {"oll": "the yellow side step", "pll": "the last-layer step", "auf": "the final turn",
                 "f2l": "the first two layers", "cfop": "the method"}


def has_notation(text: str) -> bool:
    """True if `text` contains something that looks like cube notation or jargon.
    Single capital letters that are English words (I, A) are not notation letters here."""
    return bool(_NOTATION.search(text) or _JARGON.search(text))


def scrub(text: str, colours: dict[str, str] | None = None) -> str:
    """Replace notation and jargon in free text (LLM answers) with words; strip markdown."""
    text = re.sub(r"[*_#`>|~]+", "", text)

    def tok(m: re.Match) -> str:
        base, suf = m.group(1), (m.group(2) or "").replace("’", "'")
        if len(base) == 1 and base in "URFDLB":
            try:
                parse(base + suf)
            except Exception:
                return m.group(0)
            return short_move(base + suf, colours)
        if len(base) == 1 and base in "urfdlbMESxyz" and suf:
            return "that move"
        if base in ("x", "y", "z", "M", "E", "S") or base.endswith("w"):
            return "that move" if suf or base.endswith("w") else m.group(0)
        return m.group(0)

    text = _NOTATION.sub(tok, text)
    text = _JARGON.sub(lambda m: _JARGON_WORDS[m.group(1).lower()], text)
    return re.sub(r"\s+", " ", text).strip()
