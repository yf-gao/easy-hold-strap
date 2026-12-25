"""The sizes that a person types, each with the place on the handle where it was measured.

A size only counts at that place. If its mark moves away, or the other end is the handle's end now, it has to be
measured again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from easyholdstrap.errors import Refused
from easyholdstrap.sizing import AT_MOUTH, AT_WIDEST, check_handle, check_length

Point = tuple[float, float, float]

MARKS = ("widest", "mouth")                                 # where the handle is measured, in the order of ``places``
FIELDS = {"length": ("length",), **{mark: (f"{mark}-width", f"{mark}-thickness") for mark in MARKS}}

_MARK_OF = {name: mark for mark in MARKS for name in FIELDS[mark]}
_MOVED_MM = 1.0                                             # a mark that moves by more has to be measured again


class Elsewhere(Refused):
    """A size was not measured where its mark is now."""


@dataclass(frozen=True)
class Spot:
    """A place on the handle, by the two clicked ends and the way from the first of them."""

    end: Point
    tip: Point
    from_end_mm: float

    def is_near(self, other: Spot) -> bool:
        """Whether a size from the one place holds for the other. An end may have been clicked again, a bit beside."""
        return (abs(self.from_end_mm - other.from_end_mm) <= _MOVED_MM
                and math.dist(self.end, other.end) < math.dist(self.end, other.tip)
                and math.dist(self.tip, other.tip) < math.dist(self.tip, other.end))


_NOWHERE = Spot((math.nan,) * 3, (math.nan,) * 3, math.nan)                     # near to no place at all


@dataclass(frozen=True)
class Typed:
    """What stands in a field, and where its mark was when it was typed; ``None`` if that was still to come."""

    text: str
    at: Spot | None


@dataclass
class Measured:
    """What stands in the fields, by the names in ``FIELDS``, and where the marks are now, by those in ``MARKS``."""

    typed: dict[str, Typed] = field(default_factory=dict)
    spots: dict[str, Spot] = field(default_factory=dict)
    begun: dict[str, Spot | None] = field(default_factory=dict)                 # the same for what is not sent yet

    def copy(self) -> Measured:
        return replace(self, typed=dict(self.typed), spots=dict(self.spots))

    def begin(self, name: str, anew: bool) -> None:
        """Somebody types in this field: a number from its beginning, or more of the one that stands there.

        The browser sends it later, and in parts if they pause. All parts were measured where the first one was.
        """
        if anew:
            self.begun[name] = self.spots.get(_MARK_OF.get(name))
        elif name not in self.begun and name in self.typed:
            self.begun[name] = self.typed[name].at

    def enter(self, name: str, text: str, marks_come: bool) -> bool:
        """Take what stands in this field now, and tell whether that is new. ``marks_come``: they are on their way.

        It was measured where the mark was when it was begun, or else where it is now.
        """
        mark, begun_at = _MARK_OF.get(name), self.begun.pop(name, None)
        if text == (self.typed[name].text if name in self.typed else ""):
            return False
        at = begun_at or self.spots.get(mark)
        self.typed[name] = Typed(text, _NOWHERE if mark and at is None and not marks_come else at)
        if not text:
            del self.typed[name]
        return True

    def put_marks(self, spots: dict[str, Spot]) -> None:
        """The marks are here now. A number that was typed while they were still to come belongs to them."""
        self.spots = spots
        for name, typed in self.typed.items():
            if typed.at is None:
                self.typed[name] = Typed(typed.text, spots.get(_MARK_OF.get(name)))

    def elsewhere(self) -> list[str]:
        """The fields with a number that was not measured where its mark is now."""
        return [name for name, typed in self.typed.items() if typed.at is _NOWHERE or typed.at is not None
                and (spot := self.spots.get(_MARK_OF.get(name))) is not None and not typed.at.is_near(spot)]

    def read(self, what: str) -> tuple[float, ...] | None:
        """The numbers in the ``FIELDS`` of a size; ``None`` if not all are there, ``Refused`` if they cannot be it."""
        if {*FIELDS[what]} & {*self.elsewhere()}:
            raise Elsewhere(f"The mark “{what.capitalize()}” is at another place now; measure there again."
                            if what in self.spots else
                            f"There is no mark “{what.capitalize()}” yet. First do what the line at the top says.")
        example = "180" if what == "length" else "17 or 2.4"
        numbers = [number(self.typed[name].text, example) if name in self.typed else None for name in FIELDS[what]]
        if None in numbers:
            return None
        if what == "length":
            check_length(*numbers)
        else:
            check_handle({"widest": AT_WIDEST, "mouth": AT_MOUTH}[what], *numbers)
        return tuple(numbers)

    def size(self, what: str) -> tuple[float, ...] | None:
        """The same if it counts, and otherwise ``None``."""
        if what in MARKS and what not in self.spots:
            return None
        try:
            return self.read(what)
        except Refused:
            return None


def number(text: str, example: str) -> float:
    """What was typed, with a point or a comma. ``example`` is what it can look like."""
    try:
        number = float(text.replace(",", "."))
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise Refused(f"“{text}” is not a number; type it in mm, for example {example}.")
    return number
