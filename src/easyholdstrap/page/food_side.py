"""Pictures that show which side of a fork or a spoon carries food: the hollow one.

The page finds that side itself and marks it with an arrow, and the user has to see whether the arrow is right; but
"hollow" is hard to see on a fork. So each kind is drawn as it is laid on the table and turned over, from the side,
with its bend larger than it is.
"""

from __future__ import annotations

from dataclasses import dataclass

from nicegui import ui

from easyholdstrap.page.fields import SUBHEADING
from easyholdstrap.page.view import COLOURS, NAMES
from easyholdstrap.utensil import Kind

ASKS = "Which side carries food?"
PICTURE = "food-side-picture"                               # a marker, for tests

_HOLLOW = ("The hollow side. A spoon is hollow inside its bowl. A fork is hollow in the same way, only less: its tines "
           "bend toward that side.")
_IN_THE_PICTURE = ("In the picture of the hand, the green arrow should stand on this side. The arrow buttons under "
                   "the picture turn it, to see from the side which way the model bends.")
_BACK = "Back"
_METAL, _EDGE, _TABLE, _PEAS, _PART = COLOURS["utensil"], "#475569", "#a8a29e", "#65a30d", "#64748b"
_OF = {NAMES["food"]: COLOURS["food"], _BACK: _EDGE}        # the colour of each side's name and arrow
_WIDE, _HIGH, _TABLE_Y = 240, 122, 97                       # a drawing, and where the table is in it
_TOP, _BELOW = 17, 115                                      # the lines of the words above the utensil, and below it


@dataclass(frozen=True)
class Example:
    kind: Kind
    food_side_up: bool
    drawing: str                                            # an SVG
    words: str                                              # what it shows; a screen reader gets only these


def examples(kind: Kind | None) -> list[Example]:
    """All four, those of this kind first. With no kind the spoon is first: everybody knows its hollow side."""
    return sorted(_EXAMPLES, key=lambda example: example.kind != (kind or "spoon"))


class FoodSideExamples:
    """The examples on the page. They are shown until the user has said how the utensil is held, or while its food
    side is in doubt."""

    def __init__(self) -> None:
        with ui.column().classes("w-full gap-2 rounded-lg border-2 border-slate-300 p-3") as self._box:
            ui.label(ASKS).classes(SUBHEADING)
            ui.label(_HOLLOW)
            self._pictures = ui.element("div").classes("w-full grid grid-cols-2 gap-x-3 gap-y-2")
            ui.label(_IN_THE_PICTURE)
        self._first: Kind | None = None
        self._draw()
        self._box.set_visibility(False)

    def show(self, kind: Kind | None, wanted: bool) -> None:
        """Show them, with those of ``kind`` first, or hide them."""
        if kind != self._first:
            self._first = kind
            self._draw()
        self._box.set_visibility(wanted)

    def _draw(self) -> None:
        self._pictures.clear()
        with self._pictures:
            for example in examples(self._first):
                with ui.column().classes("gap-1"):
                    ui.html(example.drawing, sanitize=False).classes("w-full").mark(PICTURE)
                    ui.label(example.words).classes("text-base leading-snug")


# ---- the drawings

def _drawing(utensil: str, on_top: str, above: tuple[float, float], below: str, under: tuple[float, float],
             parts: dict[str, tuple[float, float]]) -> str:
    """The utensil on the table, an arrow up from it at ``above`` (x, and y of its foot) with the name ``on_top``, and
    the name ``below`` under the table at ``under`` (x, and y of the utensil's lower side there). ``parts`` are the
    names of its parts, and where each stands.

    Where there is room between the utensil and the table, an arrow points down from that side; else a short line.
    """
    x, lower = under
    down = (_arrow(x, lower, _TABLE_Y - 2, _OF[below]) if _TABLE_Y - lower > 12 else
            f'<line x1="{x}" y1="{_TABLE_Y + 3}" x2="{x}" y2="{_TABLE_Y + 7}" stroke="{_OF[below]}" stroke-width="2"/>')
    named = "".join(f'<text x="{at[0]}" y="{at[1]}" text-anchor="middle" font-size="13" fill="{_PART}">{part}</text>'
                    for part, at in parts.items())
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_WIDE} {_HIGH}" width="100%" aria-hidden="true">'
            f'<line x1="4" y1="{_TABLE_Y}" x2="{_WIDE - 4}" y2="{_TABLE_Y}" stroke="{_TABLE}" stroke-width="1.5"/>'
            f'{utensil}{_arrow(above[0], above[1], _TOP + 7, _OF[on_top])}{down}{named}'
            f'{_name(on_top, above[0], _TOP)}{_name(below, x, _BELOW)}</svg>')


def _arrow(x: float, foot: float, tip: float, colour: str) -> str:
    way = 1 if tip > foot else -1
    return (f'<line x1="{x}" y1="{foot}" x2="{x}" y2="{tip - 8 * way}" stroke="{colour}" stroke-width="3.5" '
            f'stroke-linecap="round"/>'
            f'<polygon points="{x - 6.5},{tip - 10 * way} {x + 6.5},{tip - 10 * way} {x},{tip}" fill="{colour}"/>')


def _name(side: str, x: float, y: float) -> str:
    return (f'<text x="{x}" y="{y}" text-anchor="middle" font-size="16" font-weight="700" '
            f'fill="{_OF[side]}">{side}</text>')


def _bar(line: str) -> str:
    """Flat metal, seen from its edge."""
    return "".join(f'<path d="{line}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linecap="round"/>'
                   for colour, width in ((_EDGE, 7.5), (_METAL, 5.5)))


def _bowl(line: str) -> str:
    """A spoon's bowl, cut through along its length."""
    return f'<path d="{line}" fill="{_METAL}" stroke="{_EDGE}" stroke-width="1" stroke-linejoin="round"/>'


_FORK = _bar("M 16,92 C 70,90 105,64 135,64 C 160,64 162,92 182,92 C 202,92 217,82 228,64")
_FORK_OVER = _bar("M 16,92 C 60,91 100,88 132,86 C 160,84 165,62 184,62 C 204,62 218,76 228,92")
_SPOON = (_bar("M 16,92 C 70,90 110,66 142,68 C 152,69 158,74 163,80")
          + _bowl("M 158,75 C 168,104 218,104 232,71 L 227,70 C 214,95 174,95 163,74 Z")
          + "".join(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{_PEAS}" stroke="#3f6212" stroke-width="0.75"/>'
                    for x, y in ((187, 84), (196, 85), (205, 83), (192, 77), (201, 77))))
_SPOON_OVER = (_bar("M 16,92 C 70,89 120,74 148,78 C 154,79 158,85 161,91")
               + _bowl("M 158,94 C 168,62 218,62 232,94 L 227,94 C 214,71 174,71 163,94 Z"))
_FOOD = NAMES["food"]
_EXAMPLES = (
    Example("fork", True, _drawing(_FORK, _FOOD, (184, 84), _BACK, (184, 95), {"handle": (62, 74), "tines": (222, 54)}),
            "Fork, as it is laid on the table: the tips of its tines point up. The food side is on top."),
    Example("fork", False,
            _drawing(_FORK_OVER, _BACK, (184, 54), _FOOD, (184, 68), {"handle": (62, 78), "tines": (224, 60)}),
            "Fork, turned over: the tips of its tines point down. The back is on top."),
    Example("spoon", True, _drawing(_SPOON, _FOOD, (196, 68), _BACK, (196, 96), {"handle": (62, 74), "bowl": (224, 60)}),
            "Spoon, as it is laid on the table: food lies in its bowl. The food side is on top."),
    Example("spoon", False,
            _drawing(_SPOON_OVER, _BACK, (196, 64), _FOOD, (196, 79), {"handle": (62, 74), "bowl": (226, 64)}),
            "Spoon, turned over: its bowl is a hump. The back is on top."),
)
