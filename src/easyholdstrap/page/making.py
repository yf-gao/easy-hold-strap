"""Which holder is wanted by what stands on the page, and which one has been made. Nothing of NiceGUI is in here.

What is downloaded is what stands on the page, looked at as a whole. So a holder only counts as long as just that is
wanted what it was made from.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from easyholdstrap.errors import Refused
from easyholdstrap.holder import Holder
from easyholdstrap.page.state import Setup
from easyholdstrap.parts import Side
from easyholdstrap.utensil import Utensil

USUAL_HAND: Side = "right"                                  # to look at, until the user has chosen their own,
USUAL_PALM_MM = 80.0                                        # and measured it


@dataclass(frozen=True)
class Wanted:
    """What a holder is made from. The clearances are read when it is made."""

    utensil: Utensil | None                                 # none is the example, until the user has one of their own
    hand: Side
    palm_width_mm: float
    roll_deg: float


@dataclass(frozen=True, eq=False)
class Made:
    """A holder, or why there can be none."""

    wanted: Wanted
    holder: Holder | None = None
    drawn: dict[str, str] = field(default_factory=dict)     # the addresses of the meshes to draw, by their names
    refusal: Refused | None = None


class Making:
    def __init__(self, setup: Setup) -> None:
        self._setup = setup
        self._made: Made | None = None

    def wanted(self) -> Wanted | None:
        """What to show: the example, as long as there is nothing else; and nothing, while a model is in work."""
        setup = self._setup
        if setup.ready is None and setup.has_model:
            return None
        return Wanted(setup.ready, setup.hand or USUAL_HAND, setup.palm_width_mm or USUAL_PALM_MM, setup.roll_deg)

    def due(self) -> Wanted | None:
        """What has still to be made."""
        return self.wanted() if self.now is None else None

    def take(self, made: Made) -> None:
        """Go by what was made, unless something else is wanted by now."""
        if made.wanted == self.wanted():
            self._made = made

    def forget(self) -> None:
        """Have it made again."""
        self._made = None

    @property
    def for_files(self) -> Holder | None:
        """The holder that files can be made from: with the user's own utensil, and for their own hand."""
        is_theirs = self._setup.ready is not None and not self._setup.missing()
        return self.now.holder if self.now and is_theirs else None

    @property
    def now(self) -> Made | None:
        """What was made of just what stands on the page now."""
        return self._made if self._made and self._made.wanted == self.wanted() else None
