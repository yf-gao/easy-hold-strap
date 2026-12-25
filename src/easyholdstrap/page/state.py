"""What the page knows so far about the utensil and the hand, and what it has to ask for next.

Nothing of NiceGUI is in here. Each open page has a ``Setup`` of its own.

What is saved is what stands on the page, and the page has looked at all of it and found it good. So each typed number
belongs to the place where it was measured, a ``Look`` to what it has seen, and leave to replace a utensil to its name.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import manifold3d as m3
import numpy as np

from easyholdstrap.errors import Refused
from easyholdstrap.fit import load_fit
from easyholdstrap.page.measured import MARKS, Measured, Point, Spot, number
from easyholdstrap.page.steps import OF_THE_HAND, STEPS
from easyholdstrap.parts import Side
from easyholdstrap.plate import check_palm_width
from easyholdstrap.reading import Cleaned
from easyholdstrap.shapes import bounds
from easyholdstrap.sizing import (Guess, Misclicked, Picks, Place, Real, check_pocket, guessed, laid_out, places,
                                  seems_upside_down, sized)
from easyholdstrap.utensil import Kind, Utensil, check_name

Size = tuple[float, float]                                  # width and thickness

POINTS = ("end", "tip")                                     # those that are clicked, in this order
FOOD = "food"                                               # the third of the ``Picks``, which the page finds itself
_USUAL_MM = 180.0
_THE_BACK = ("The green “Food side” arrow now stands on the side that looks like the back of this model. Turn the "
             "model, and look whether the arrow stands on the hollow side. If it does not, the holder would hold the "
             "utensil upside down: press “Undo last click”, and then “The arrow is on the wrong side”.")
_ON_EDGE = ("The page cannot see which sides of this model are the flat ones, for its handle is turned against its "
            "other end. Make a better 3D model.")
_OTHER: dict[Kind, Kind] = {"fork": "spoon", "spoon": "fork"}


@dataclass(eq=False)
class Look:
    """What the clicks and the typed sizes come to, as they were at one moment."""

    asked: tuple                                            # how the utensil lay then: ``Setup.lie``
    seen: tuple = ()                                        # what was found good, or refused: ``Setup.stands``
    again: tuple[str, ...] = ()                             # the points that have to be clicked again
    guess: Guess | None = None                              # what the shape tells, when only the two ends are known
    lying: m3.Manifold | None = None
    places: tuple[Place, Place] | None = None
    utensil: Utensil | None = None
    about_clicks: tuple[str, ...] = ()                      # what the user has to know about them, and about the sizes
    about_sizes: tuple[str, ...] = ()
    refusal: Refused | None = None


@dataclass(frozen=True, eq=False)
class Kept:
    """What was saved."""

    utensil: Utensil
    cleaned: Cleaned
    stood: tuple
    is_there: bool = True                                   # or else another one has its name by now, or its files are
                                                            # gone or damaged


@dataclass(eq=False)
class Setup:
    """The utensil is held as a fork or as a spoon: ``kind``. That and its food side are the page's own guess at first,
    and the user says by a picture of the outcome whether both are right."""

    kind: Kind | None = None                                # how it is held: a fork pokes, a spoon carries
    cleaned: Cleaned | None = None
    name: str = ""
    picks: dict[str, Point] = field(default_factory=dict)   # in the coordinates of ``cleaned.solid``
    guess: Guess | None = None                              # for the two ends that are clicked now
    way_is_right: bool = False                              # the user has said so
    as_clicked: bool = False                                # the handle's end is the wider one, and that is right
    measured: Measured = field(default_factory=Measured)
    looked: Look | None = None                              # the last one that was taken
    saving: Kept | None = None
    saved: Kept | None = None
    chosen: Utensil | None = None                           # one that is finished; it needs nothing of the above
    hand: Side | None = None                                # nobody gets a holder for a hand they did not choose
    palm_width_mm: float | None = None
    roll_deg: float = 0
    swing_deg: float = 30
    tilt_deg: float = 10

    def load(self, cleaned: Cleaned | None) -> None:
        """Start with another model, or with none. What was clicked and measured belongs to the one before.

        If that one has been saved, so does its name, but not a name that was typed after that.
        """
        for kept in filter(None, (self.saving, self.saved)):
            self.name = "" if self.name == kept.utensil.name else self.name
        self.cleaned, self.chosen, self.measured = cleaned, None, Measured()
        self.looked = self.saved = None
        self.start_again()

    def choose(self, utensil: Utensil | None) -> None:
        """Take a finished utensil; or none, to go on with the model in work, or with a new one if that is saved."""
        self.chosen = utensil
        if utensil is None and self.is_saved:
            self.load(None)

    def snapshot(self) -> Setup:
        """A copy for work in a thread, while the page goes on."""
        return replace(self, picks=dict(self.picks), measured=self.measured.copy())

    @property
    def has_model(self) -> bool:
        """Whether there is a 3D model of the user's own that is clicked and measured, and not a finished utensil."""
        return self.cleaned is not None and self.chosen is None

    # ---- what to ask for

    def missing(self) -> list[str]:
        """What has to be given yet, as the names in ``STEPS``."""
        given = {"model": self.cleaned, "way": self.way_is_right or None, "length": self.length_mm,
                 "widest": self.widest, "mouth": self.mouth, **{point: self.picks.get(point) for point in POINTS}}
        if self.chosen is not None:
            given = dict.fromkeys(given, self.chosen)
        given |= {"hand": self.hand, "palm": self.palm_width_mm}
        return [what for what in STEPS if given[what] is None]

    def lacking(self) -> list[str]:
        """What of it the utensil needs before it can be saved."""
        return [what for what in self.missing() if what not in OF_THE_HAND]

    def ask_for(self, what: str) -> tuple[str, str]:
        """How the page asks for something that is ``missing``."""
        return STEPS[what]

    def next_pick(self) -> str | None:
        """Which of the two points the next click on the model gives; none while something else is asked first."""
        first = next(iter(self.missing()), None)
        return first if first in POINTS else None

    # ---- the clicks

    def pick(self, point: Point) -> None:
        """Take ``point`` for the ``next_pick``."""
        which = self.next_pick()
        if which == "tip":
            longest = np.ptp(bounds(self.cleaned.solid).reshape(2, 3), axis=0).max()
            if math.dist(point, self.picks["end"]) < longest / 2:
                raise Refused("That is too near the handle's end; click the tip, at the utensil's other end.")
        self.picks[which] = point

    def undo(self) -> None:
        """Take back the answer about the way it is held, or else the last click."""
        if self.way_is_right:
            self.way_is_right = False
        else:
            self._click_again(tuple(name for name in self.picks if name in POINTS)[-1:])

    def start_again(self) -> None:
        """Take back all clicks."""
        self._click_again(POINTS)

    def _click_again(self, points: tuple[str, ...]) -> None:
        """Without one of its ends nothing is known about the way the utensil is held."""
        self.picks = {name: point for name, point in self.picks.items() if name not in points}
        if not {*POINTS} <= {*self.picks}:
            self.picks.pop(FOOD, None)
            self.as_clicked = self.way_is_right = False
            self.guess = self.kind = None

    def swap_ends(self) -> None:
        """The picture of it on the hand was one of a utensil held by its wrong end, so that is asked again."""
        end, tip = self.picks["end"], self.picks["tip"]
        self._click_again(POINTS)
        self.picks = {"end": tip, "tip": end}

    # ---- the way it is held

    @property
    def is_shown_held(self) -> bool:
        """Whether there is a picture of it on the hand to ask about."""
        return self.guess is not None and self.kind is not None and FOOD in self.picks

    def turn_over(self) -> None:
        """Hold it the other way round: what faced the palm faces away from it."""
        self.kind = _OTHER[self.kind]

    def food_side_is_other(self) -> None:
        """The other flat side is the food side. The utensil stays on the hand as it is, so it is held as the other
        kind is."""
        one, other = self.guess.sides
        self.picks[FOOD] = other if self.picks[FOOD] == one else one
        self.kind = _OTHER[self.kind]

    def say_way_is_right(self) -> None:
        self.way_is_right = True

    # ---- the sizes

    def enter(self, name: str, text: str) -> bool:
        """Take what stands in this field now, and tell whether that is new."""
        return self.measured.enter(name, text, marks_come=not self.is_looked_at and self._can_be_marked())

    @property
    def length_mm(self) -> float | None:
        length = self.measured.size("length")
        return length and length[0]

    @property
    def widest(self) -> Size | None:
        return self.measured.size("widest")

    @property
    def mouth(self) -> Size | None:
        return self.measured.size("mouth")

    def enter_palm(self, text: str) -> None:
        """Take what stands in the field for the palm's width now. As long as that cannot be it, none is known."""
        self.palm_width_mm = None
        if text:
            palm = number(text, "82")
            check_palm_width(palm)
            self.palm_width_mm = palm

    # ---- what comes of it

    def lie(self) -> tuple:
        """All that the places of the marks depend on."""
        return self.cleaned, tuple(sorted(self.picks.items())), self.as_clicked, self.length_mm

    def stands(self) -> tuple:
        """All that a utensil's shape depends on."""
        return *self.lie(), self.widest, self.mouth

    def _can_be_marked(self) -> bool:
        return FOOD in self.picks and self.length_mm is not None

    def look(self) -> Look:
        """See what the clicks and the sizes come to.

        This takes a while. So it is for a ``snapshot``, which it changes, in a thread, and the page ``take``s it then.
        """
        look = Look(self.lie())
        try:
            if FOOD in self.picks:
                look.lying = self._laid_out()
            elif {*POINTS} <= {*self.picks}:
                look.guess = guessed(self.cleaned.solid, self.picks["end"], self.picks["tip"])
            if self._can_be_marked():
                look.places = places(look.lying)
                self._put_marks(look.places)
                look.about_clicks = (_THE_BACK,) if seems_upside_down(look.lying) else ()
                if self.widest and self.mouth:
                    real = Real(self.length_mm, self.widest, self.mouth)
                    look.utensil, look.about_sizes = sized(self.name, self.kind, look.lying, real)
                    check_pocket(look.utensil, real, load_fit())
        except Refused as refusal:
            look.refusal, look.again = refusal, getattr(refusal, "again", ())
            if look.again == (FOOD,):                       # nobody clicked that point, so nobody can click it again
                look.refusal, look.again = Refused(_ON_EDGE), ()
        return self._finished(look)

    def in_vain(self, refusal: Refused) -> Look:
        """A look, at a ``snapshot`` too, that came to nothing because something went wrong in easyholdstrap itself."""
        return self._finished(Look(self.lie(), refusal=refusal))

    def _finished(self, look: Look) -> Look:
        self._settle(look)
        look.seen = self.stands()
        return look

    def _laid_out(self) -> m3.Manifold:
        """The utensil in its own frame; ``Misclicked`` if its points cannot be right.

        As long as its length is not known it is made as long as most are, to see which side was taken for the food
        side. Whether the ends were clicked in the right order is only asked later, for then the widths that the refusal
        names are the real ones.
        """
        picks = Picks(**self.picks)
        if self.length_mm is None:
            return laid_out(self.cleaned.solid, picks, _USUAL_MM, as_clicked=True)
        return laid_out(self.cleaned.solid, picks, self.length_mm, self.as_clicked)

    def take(self, look: Look) -> bool:
        """Go by this look from now on, if the utensil still lies as it did then. See ``elsewhere`` after that."""
        if look.asked != self.lie():
            return False
        self._settle(look)
        self.looked = look
        if look.guess and not look.again:
            self.guess, self.kind, self.picks[FOOD] = look.guess, look.guess.kind, look.guess.sides[0]
        return True

    def _settle(self, look: Look) -> None:
        self._click_again(look.again)
        self._put_marks(look.places)

    def _put_marks(self, at: tuple[Place, Place] | None) -> None:
        self.measured.put_marks({mark: Spot(self.picks["end"], self.picks["tip"], place.from_end_mm)
                                 for mark, place in zip(MARKS, at or ())})

    @property
    def is_looked_at(self) -> bool:
        """Whether the last look has seen all that stands on the page now."""
        return self.cleaned is None or self.looked is not None and self.looked.seen == self.stands()

    @property
    def refusal(self) -> Refused | None:
        return self.looked.refusal if self.looked and self.is_looked_at else None

    @property
    def in_doubt(self) -> bool:
        """Whether the user has to say which end was clicked first."""
        return isinstance(self.refusal, Misclicked) and not self.refusal.again

    @property
    def about_clicks(self) -> tuple[str, ...]:
        return self.looked.about_clicks if self.looked else ()

    @property
    def about_sizes(self) -> tuple[str, ...]:
        return self.looked.about_sizes if self.looked else ()

    @property
    def notes(self) -> tuple[str, ...]:
        """All that has to be read before the utensil is saved."""
        return self.about_clicks + self.about_sizes

    # ---- keeping it

    def check_ready(self) -> None:
        """Refuse to save as long as something is missing or wrong, or has not been looked at."""
        if self.in_doubt:
            raise Refused("First say which end you clicked first: read the text in the red frame, and press one of its "
                          "two buttons.")
        if lacking := self.lacking():
            ask, _ = self.ask_for(lacking[0])
            raise Refused(f"Something is still missing. {ask}{'' if ask.endswith('?') else '.'}")
        if self.refusal:
            raise Refused("This utensil cannot be kept yet. Read the text in the red frame above.")
        if not self.is_looked_at or not self.looked or not self.looked.utensil:
            raise Refused("easyholdstrap has not yet seen all that you changed. Press the button again.")
        if not self.name:
            raise Refused(f"Give the utensil a name first, for example “my {self.kind}”.")

    def claim(self, replaces: str | None = None) -> tuple[Utensil, bool]:
        """The utensil to save now, and whether it takes the place of an earlier one.

        ``replaces`` is the name that the user was asked about, and has agreed to give to this one. If another name is
        ``Taken``, that has to be asked first. Tell afterwards what came of it: ``kept`` or ``not_kept``.
        """
        self.check_ready()
        may_replace = self.name == replaces
        check_name(self.name, may_replace)
        utensil = replace(self.looked.utensil, name=self.name, kind=self.kind)
        self.saving = Kept(utensil, self.cleaned, self._as_named())
        return utensil, may_replace

    def kept(self, utensil: Utensil) -> None:
        """What was claimed is saved now, as ``utensil`` that was read back. The page may have gone on since."""
        if self.saving.cleaned is self.cleaned:
            self.saved = replace(self.saving, utensil=utensil)
        self.saving = None

    def not_kept(self) -> None:
        self.saving = None

    def replaced(self, now: Utensil | None) -> None:
        """Under the name of the ``ready`` utensil another one is saved now, or none that can be read.

        A chosen one gives way to it. The one in work stays on the page, but it is not saved any more.
        """
        if self.chosen is None:
            self.saved = replace(self.saved, is_there=False)
        else:
            self.chosen = now or self.chosen

    def _as_named(self) -> tuple:
        return self.name, self.kind, self.stands()

    @property
    def is_saved(self) -> bool:
        """Whether just that is saved what stands on the page now. Before the last look one cannot know."""
        return (self.saved is not None and self.saved.is_there and self.is_looked_at
                and self.saved.stood == self._as_named())

    @property
    def ready(self) -> Utensil | None:
        """The utensil that a holder can be made for: the chosen one, or the one in work once it is saved."""
        return self.chosen or (self.saved.utensil if self.is_saved else None)
