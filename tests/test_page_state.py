"""What the page keeps about the utensil and the hand, step by step."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from random import Random

import numpy as np
import pytest

from easyholdstrap.errors import Refused
from easyholdstrap.page import state
from easyholdstrap.page.measured import FIELDS, MARKS, Elsewhere
from easyholdstrap.page.state import POINTS, Setup
from easyholdstrap.page.steps import STEPS
from easyholdstrap.reading import Cleaned
from easyholdstrap.shapes import bounds, box
from easyholdstrap.sizing import Guess, Misclicked, Picks, Place, Real, laid_out, places
from easyholdstrap.utensil import Taken, save_utensil
from cutlery import Cutlery, clicks
from helpers import FORK
from test_reading import SPOON_SOLID
from test_sizing import ON_THE_BACK, SPOON_PICKS, strewn

SOLID, PICKS = strewn(SPOON_SOLID, SPOON_PICKS)
SPOON = Cleaned(SOLID, 1.0, ())
CLICKS = [getattr(PICKS, name) for name in POINTS]
BACK = strewn(SPOON_SOLID, ON_THE_BACK)[1].food
SIZES = {"length": "180", "widest-width": "17", "widest-thickness": "2.4", "mouth-width": "13",
         "mouth-thickness": "2,4"}


def looked(setup: Setup) -> Setup:
    """Let the page see all of it."""
    while not setup.is_looked_at:
        assert setup.take(setup.snapshot().look())
    return setup


def enter(setup: Setup, texts: dict[str, str]) -> Setup:
    """Type into these fields, one after the other."""
    for name, text in texts.items():
        setup.enter(name, text)
        looked(setup)
    return setup


def clicked(*points, cleaned: Cleaned = SPOON, kind: str = "spoon") -> Setup:
    """A setup with the spoon loaded and clicked at these points one after the other. With both ends clicked, it is
    held as a spoon is; a third point is one on its food side, if that is not where the page takes it to be."""
    setup = Setup()
    setup.load(cleaned)
    for point in (points or CLICKS)[:2]:
        setup.pick(point)
    looked(setup)
    return held(setup, kind, *points[2:]) if setup.is_shown_held else setup


def held(setup: Setup, kind: str = "spoon", food=None) -> Setup:
    """Say how it is to be held: as this kind is, with its food side where ``food`` is."""
    if food is not None and min(setup.guess.sides, key=lambda side: np.linalg.norm(np.subtract(side, food))) \
            != setup.picks["food"]:
        setup.food_side_is_other()
    if setup.kind != kind:
        setup.turn_over()
    setup.say_way_is_right()
    return looked(setup)


def complete(**changed: str) -> Setup:
    """Clicked and measured, and with a name."""
    setup = enter(clicked(), SIZES | {name.replace("_", "-"): text for name, text in changed.items()})
    setup.name = "my spoon"
    return setup


def saved(setup: Setup) -> Setup:
    setup.claim()
    setup.kept(setup.saving.utensil)
    return setup


# ---- what to ask for

def test_what_is_missing_comes_in_the_order_in_which_it_is_asked():
    setup, seen = Setup(), []
    for give in (lambda: setup.load(SPOON), *(lambda point=point: setup.pick(point) for point in CLICKS),
                 lambda: held(looked(setup)), lambda: enter(setup, {"length": "180"}),
                 lambda: enter(setup, {"widest-width": "17", "widest-thickness": "2.4"}),
                 lambda: enter(setup, {"mouth-width": "13", "mouth-thickness": "2.4"}),
                 lambda: setattr(setup, "hand", "left"), lambda: setattr(setup, "palm_width_mm", 80.0)):
        seen.append(setup.missing())
        give()
    names = ["model", "end", "tip", "way", "length", "widest", "mouth", "hand", "palm"]
    assert seen == [names[i:] for i in range(9)] and setup.missing() == []


def test_every_missing_thing_has_a_sentence_that_asks_for_it():
    setup = Setup()
    assert [*STEPS] == setup.missing()
    assert [setup.ask_for(name)[0] for name in ("model", *POINTS, "way")] == [
        "Load a 3D model of your fork or spoon", "Click the handle's end", "Click the tip",
        "Is this how you want to eat with it?"]


def test_the_view_starts_at_a_usual_pose_and_with_no_hand():
    """A holder for the other hand is of no use, so nobody may get one without having been asked."""
    setup = Setup()
    assert (setup.hand, setup.roll_deg, setup.swing_deg, setup.tilt_deg) == (None, 0, 30, 10)


def test_the_points_are_asked_for_in_order():
    setup = Setup()
    assert setup.next_pick() is None                                            # nothing to click on yet
    setup.load(SPOON)
    asked = []
    for point in CLICKS:
        asked.append(setup.next_pick())
        setup.pick(point)
    assert asked == ["end", "tip"] and setup.next_pick() is None
    assert (setup.picks["end"], setup.picks["tip"]) == (PICKS.end, PICKS.tip)


def lies_as(setup: Setup, picks: Picks = PICKS) -> bool:
    """Whether the utensil lies as it does with these points."""
    return bounds(laid_out(SOLID, Picks(**setup.picks), 180)) == pytest.approx(bounds(laid_out(SOLID, picks, 180)),
                                                                                abs=0.5)


def test_the_page_finds_the_food_side_and_the_kind_itself():
    """Nobody clicks a third point, or says whether it is a fork or a spoon."""
    setup = Setup()
    setup.load(SPOON)
    for point in CLICKS:
        setup.pick(point)
    assert not setup.is_shown_held and setup.kind is None
    looked(setup)
    assert setup.is_shown_held and setup.kind == "spoon" and setup.guess.is_sure and lies_as(setup)
    assert setup.missing()[0] == "way"                                          # but the user has to say that it is so
    setup.say_way_is_right()
    assert setup.missing()[0] == "length"


def test_turned_over_it_is_held_as_the_other_kind_is():
    """The food side of the model stays where it is, and faces the other way on the hand."""
    setup = clicked()
    food = setup.picks["food"]
    setup.undo()
    setup.turn_over()
    assert (setup.kind, setup.picks["food"]) == ("fork", food) and setup.missing()[0] == "way"
    setup.turn_over()
    assert setup.kind == "spoon"


def test_the_other_side_can_be_the_food_side():
    """Then the utensil stays on the hand as it is shown, so it is held as the other kind is."""
    setup = clicked()
    setup.undo()
    setup.food_side_is_other()
    assert setup.kind == "fork" and setup.picks["food"] in setup.guess.sides and not lies_as(looked(setup))
    setup.food_side_is_other()
    assert setup.kind == "spoon" and lies_as(looked(setup))


def test_the_last_click_can_be_taken_back_and_so_can_all():
    setup = clicked()
    setup.undo()                                                                # first the answer about the picture
    assert setup.missing()[0] == "way" and [*setup.picks] == ["end", "tip", "food"] and setup.kind == "spoon"
    setup.undo()
    assert setup.next_pick() == "tip" and [*setup.picks] == ["end"]
    assert (setup.kind, setup.guess, setup.way_is_right) == (None, None, False)     # they were about both ends
    setup.start_again()
    assert setup.picks == {} and setup.cleaned is SPOON
    setup.undo()                                                                # there is nothing left to take back
    assert setup.next_pick() == "end"


def test_a_second_click_at_the_same_end_is_not_the_tip():
    setup = clicked(CLICKS[0])
    with pytest.raises(Refused, match="other end"):
        setup.pick(tuple(np.add(CLICKS[0], 2)))
    assert setup.next_pick() == "tip"


# ---- looking at it

def test_the_marks_come_with_the_length():
    setup = clicked()
    assert setup.looked.places is None
    enter(setup, {"length": "180"})
    assert setup.looked.places == places(laid_out(SOLID, Picks(**setup.picks), 180))
    setup.undo()
    assert looked(setup).looked.places is not None                              # only the answer was taken back
    setup.undo()
    assert looked(setup).looked.places is None


def test_clicks_in_the_wrong_order_are_swapped_or_kept():
    """Nothing is said before the length is known: the refusal names widths, and they would not be the real ones."""
    setup = clicked(CLICKS[1], CLICKS[0], PICKS.food)
    assert setup.refusal is None
    enter(setup, {"length": "180"})
    assert setup.in_doubt and [*setup.picks] == [*POINTS, "food"]               # no click is wrong in itself
    with pytest.raises(Refused, match="which end you clicked first"):
        setup.check_ready()
    kept = setup.snapshot()
    kept.as_clicked = True
    assert not looked(kept).refusal and kept.looked.places
    setup.swap_ends()
    assert (setup.picks, setup.kind, setup.way_is_right) == ({"end": PICKS.end, "tip": PICKS.tip}, None, False)
    held(looked(setup))                                     # the picture was of a spoon that is held by its bowl
    assert lies_as(setup) and setup.looked.places == enter(clicked(), {"length": "180"}).looked.places


def test_the_order_is_asked_again_when_an_end_is_clicked_again():
    setup = clicked(CLICKS[1], CLICKS[0], PICKS.food)
    setup.as_clicked = True
    setup.undo()
    assert setup.as_clicked                                                     # the ends are still the same
    setup.undo()
    assert not setup.as_clicked


def test_a_model_without_flat_sides_is_refused_and_not_looked_at_for_ever():
    """Its bowl is turned on edge against its handle, so no side of it can lie toward the palm."""
    solid = Cutlery(twist=90).solid()
    ends = clicks(solid)
    setup = clicked(ends.end, ends.tip, cleaned=Cleaned(solid, 1.0, ()))
    assert "cannot see which sides" in str(setup.refusal) and not setup.in_doubt
    assert setup.next_pick() is None and not setup.is_shown_held


def test_a_look_that_comes_too_late_is_not_taken():
    setup = clicked()
    setup.enter("length", "180")
    late = setup.snapshot().look()
    setup.enter("length", "200")
    assert not setup.take(late) and not setup.is_looked_at


def test_a_look_that_failed_is_a_look_all_the_same():
    """Or the page would look for ever."""
    setup = complete()
    setup.enter("length", "200")
    assert setup.take(setup.snapshot().in_vain(Refused("no such luck")))
    assert setup.is_looked_at and str(setup.refusal) == "no such luck"


def test_a_snapshot_does_not_change_with_the_page():
    setup = clicked()
    kept = setup.snapshot()
    setup.undo()
    setup.enter("length", "200")
    assert [*kept.picks] == [*POINTS, "food"] and kept.way_is_right and kept.length_mm is None


# ---- the sizes

def test_another_length_keeps_the_points_and_the_sizes():
    setup = enter(complete(), {"length": "190"})
    assert lies_as(setup) and setup.widest == (17, 2.4)
    assert bounds(setup.looked.lying)[3] == pytest.approx(190, abs=1)


def test_a_size_that_cannot_be_does_not_count():
    setup = complete(widest_width="25")
    with pytest.raises(Refused, match="7 to 20 mm"):
        setup.measured.read("widest")
    enter(setup, {"length": "18"})
    with pytest.raises(Refused, match="from 100 to 300 mm"):
        setup.measured.read("length")
    assert setup.length_mm is None and setup.widest is None


def test_a_size_does_not_count_without_a_mark():
    setup = enter(clicked(), {"widest-width": "17"})
    with pytest.raises(Elsewhere, match="no mark “Widest” yet"):
        setup.measured.read("widest")
    enter(setup, {"length": "180", "widest-thickness": "2.4"})
    assert setup.measured.elsewhere() == ["widest-width"] and setup.widest is None


def test_a_number_belongs_to_the_mark_that_was_there_when_it_was_begun():
    turned = replace(PICKS, end=PICKS.tip, tip=PICKS.end)
    setup = complete()
    setup.measured.begin("widest-width", anew=True)
    setup.start_again()
    for point in (turned.end, turned.tip):
        setup.pick(point)
    setup.as_clicked = True
    held(looked(setup)).enter("widest-width", "18")                             # the browser sends it only now
    assert "widest-width" in setup.measured.elsewhere()
    setup.enter("widest-width", "18.5")
    assert "widest-width" not in setup.measured.elsewhere()


# ---- the utensil

def test_the_utensil_has_the_measured_sizes():
    utensil, may_replace = complete().claim()
    assert (utensil.name, utensil.kind, utensil.length_mm, may_replace) == ("my spoon", "spoon", 180, False)
    assert [(place.width_mm, place.thickness_mm) for place in places(utensil.solid)] == (
        [pytest.approx((17, 2.4), abs=0.05), pytest.approx((13, 2.4), abs=0.05)])


def test_the_notes_about_its_sizes_come_with_it():
    assert "poor copy" in " ".join(complete(widest_thickness="4").notes)


def test_an_arrow_on_the_back_is_said_as_soon_as_the_length_is_known():
    """So nobody measures the handle first. By then the two ends are known not to be the wrong way about either."""
    setup = clicked(*CLICKS, BACK)
    assert setup.notes == () and setup.kind == "spoon"
    enter(setup, {"length": "180"})
    assert ["looks like the back" in note for note in setup.notes] == [True] and setup.refusal is None
    enter(setup, SIZES | {"widest-thickness": "4"})
    assert len(setup.about_clicks) == len(setup.about_sizes) == 1 and "poor copy" in setup.about_sizes[0]
    assert setup.notes == setup.about_clicks + setup.about_sizes
    setup.undo()
    assert setup.missing()[0] == "way"
    setup.food_side_is_other()
    held(looked(setup))
    assert ["looks like the back" in note for note in setup.notes] == [False]
    assert setup.missing() == ["hand", "palm"]                                          # nothing is measured again


def test_a_utensil_that_is_not_ready_says_what_is_missing():
    with pytest.raises(Refused, match="missing. Click the tip."):
        clicked(CLICKS[0]).claim()
    with pytest.raises(Refused, match=r"missing. Load a 3D model of your fork or spoon\.$"):
        Setup().claim()
    asked = clicked()
    asked.undo()
    with pytest.raises(Refused, match=r"missing. Is this how you want to eat with it\?$"):
        asked.claim()
    setup = complete()
    setup.name = ""
    with pytest.raises(Refused, match="a name first"):
        setup.claim()


def test_nothing_is_saved_that_was_not_looked_at():
    setup = complete()
    setup.enter("mouth-width", "12")
    with pytest.raises(Refused, match="not yet seen"):
        setup.claim()


def test_leave_to_replace_is_for_one_name():
    for name in ("my spoon", "another"):
        save_utensil(type(FORK)(name, "fork", FORK.solid, FORK.length_mm))
    setup = complete()
    with pytest.raises(Taken) as taken:
        setup.claim()
    assert setup.claim(taken.value.name)[1]
    setup.name = "another"
    with pytest.raises(Taken) as taken:
        setup.claim("my spoon")
    assert taken.value.name == "another"


def test_it_is_only_saved_as_long_as_nothing_is_changed():
    setup = saved(complete())
    assert setup.is_saved and setup.ready.name == "my spoon"
    for change, back in ((lambda: enter(setup, {"mouth-width": "9"}), lambda: enter(setup, {"mouth-width": "13"})),
                         (lambda: setattr(setup, "name", "x"), lambda: setattr(setup, "name", "my spoon")),
                         (lambda: setattr(setup, "kind", "fork"), lambda: setattr(setup, "kind", "spoon"))):
        change()
        assert not setup.is_saved and setup.ready is None
        back()
        assert setup.is_saved


def test_it_is_not_called_saved_before_the_page_has_looked():
    """The numbers may be those that were saved, but measured elsewhere, and only a look tells."""
    setup = saved(complete())
    enter(setup, {"length": "200"})
    setup.enter("length", "180")
    assert not setup.is_saved
    assert looked(setup).is_saved


def test_what_changes_while_it_is_saved_is_not_saved():
    setup = complete()
    setup.claim()
    enter(setup, {"mouth-width": "9"})
    setup.kept(setup.saving.utensil)
    assert setup.saved and not setup.is_saved


def test_a_new_model_clears_what_belongs_to_the_one_before():
    setup = complete()
    setup.hand, setup.palm_width_mm = "left", 80.0
    setup.load(Cleaned(FORK.solid, 1.0, ()))
    assert setup.missing() == ["end", "tip", "way", "length", "widest", "mouth"]
    assert (setup.name, setup.kind) == ("my spoon", None)                       # that one was never saved; how it is
                                                                                # held goes with the clicks
    assert (setup.hand, setup.palm_width_mm) == ("left", 80)


def test_a_new_model_after_saving_needs_a_name():
    setup = saved(complete())
    setup.load(SPOON)
    assert (setup.name, setup.kind) == ("", None)
    setup = saved(complete())
    setup.name = "the next one"
    setup.load(SPOON)
    assert (setup.name, setup.kind) == ("the next one", None)
    setup = complete()
    setup.claim()
    setup.load(Cleaned(SOLID, 1.0, ()))                                         # while the first is being saved
    setup.kept(setup.saving.utensil)
    assert (setup.name, setup.kind, setup.saved) == ("", None, None)


def test_a_finished_utensil_needs_only_the_hand():
    """The model that was being measured waits until that is chosen again."""
    setup = clicked(CLICKS[0])
    setup.choose(FORK)
    assert setup.missing() == ["hand", "palm"] and setup.next_pick() is None and setup.ready is FORK
    setup.choose(None)
    assert setup.next_pick() == "tip" and setup.ready is None
    setup.choose(FORK)
    setup.load(SPOON)
    assert setup.chosen is None


def test_after_saving_the_page_begins_anew():
    setup = saved(complete())
    setup.hand, setup.palm_width_mm = "left", 80.0
    setup.choose(FORK)
    setup.choose(None)
    assert setup.missing() == [what for what in STEPS if what not in ("hand", "palm")] and setup.name == ""


# ---- whatever a person does

PLAIN, WIDE_END = (Cleaned(box((0, 180), (-9, 9), (-1, 1)), 1.0, ()) for _ in range(2))
A, B, SIDES = [(0, 0, 0), (3, 1, 0)], [(180, 0, 0), (178, -1, 0)], ((150, 0, 1), (150, 0, -1))
TOO_WIDE = "19"                                                                 # no pocket holds that, in this world
GOOD = {"length": ("120", "180", "184", "188", "192"), "width": ("17", "16"), "thickness": ("2.4", "3")}
OTHERS = {"length": ("18", ""), "width": (TOO_WIDE, "25", ""), "thickness": ("x", "")}


@dataclass(frozen=True)
class Made:
    """A utensil in this world: all that it was made of."""

    name: str
    kind: str
    lying: tuple
    real: Real


def guess(solid, end, tip) -> Guess:
    """The first side is taken for the food side. Only the wide end has tines."""
    return Guess(SIDES, True, "fork" if solid is WIDE_END.solid else "spoon")


def lay(solid, picks: Picks, length: float, as_clicked: bool = False) -> tuple:
    if solid is WIDE_END.solid and picks.end in B and not as_clicked:
        raise Misclicked("which end?", again=())
    return picks, length


def measuring_places(lying: tuple) -> tuple[Place, Place]:
    """The widest place is farther from the end if the utensil is longer; both ends of it are alike."""
    return Place(float(round(lying[1] / 8)), 17, 2.4), Place(50.0, 13, 2.4)


def check_pocket(made: Made, real: Real, fit: None) -> None:
    if f"{real.widest[0]:g}" == TOO_WIDE:
        raise Refused("no pocket holds this")


class Walk:
    """A person at the page, and what they see there. The numbers are remembered with the mark that was seen then."""

    def __init__(self, seed: int, monkeypatch, done: Counter) -> None:
        self.any, self.done, self.setup = Random(seed), done, Setup()
        self.fields = dict.fromkeys(sum(FIELDS.values(), ()), "")               # as they are on the screen
        self.measured_at, self.marks = {}, {}                                   # which end, and how far from it
        self.typing = self.asked = self.saving = None
        self.ends, self.looks, self.store = (A, B), [], {}
        for name, fake in {"laid_out": lay, "guessed": guess, "places": measuring_places, "check_pocket": check_pocket,
                           "load_fit": lambda: None, "check_name": self.check_name,
                           "sized": lambda *of: (Made(*of), ()),
                           "seems_upside_down": lambda lying: False}.items():
            monkeypatch.setattr(state, name, fake)

    def check_name(self, name: str, may_replace: bool) -> None:
        if name in self.store and not may_replace:
            raise Taken(name)

    # ---- what a person does

    def step(self) -> None:
        self.any.choices(*zip(*(
            (self.click, 8), (self.hold, 4), (self.type_size, 10), (self.pause, 3), (self.finish_typing, 5), (self.look, 6),
            (self.see, 8), (self.answer, 2), (self.name, 1), (self.save, 3), (self.replace, 2), (self.finish_saving, 3),
            (self.take_back, 0.6), (self.another_file, 0.1), (self.choose_another, 0.2), (self.new, 2))))[0]()
        if self.any.random() < 0.8:                                             # sometimes the browser is slow
            self.empty_fields()

    def click(self) -> None:
        if self.setup.cleaned is None:
            self.another_file()
        if self.setup.next_pick() is None:
            return
        if self.setup.next_pick() == "end":
            self.ends = self.any.choice(((A, B), (A, B), (B, A)))
        asked = dict(zip(POINTS, self.ends))[self.setup.next_pick()]
        try:
            self.setup.pick(self.any.choice(asked if self.any.random() < 0.9 else self.any.choice((A, B))))
        except Refused:
            self.done["too near"] += 1

    def hold(self) -> None:
        """Answer the question about the picture, when it is there: mostly that it is right."""
        setup = self.setup
        if setup.is_shown_held and not setup.way_is_right and setup.chosen is None:
            self.any.choices((setup.say_way_is_right, setup.turn_over, setup.food_side_is_other), (6, 2, 1))[0]()
            self.done["held as a " + setup.kind] += setup.way_is_right

    def type_size(self) -> None:
        self.finish_typing()
        empty = [name for name, text in self.fields.items() if not text]
        name = empty[0] if empty and self.any.random() < 0.8 else self.any.choice([*self.fields])
        text = self.any.choice((GOOD if self.any.random() < 0.85 else OTHERS)[name.split("-")[-1]])
        self.typing = name, text, self.marks.get(name.split("-")[0])
        self.setup.measured.begin(name, anew=True)

    def pause(self) -> None:
        """The browser sends what is there so far. Then the person goes on."""
        if self.typing:
            name, text, at = self.typing
            self.fields[name] = text[:1]
            if self.setup.enter(name, text[:1]):
                self.measured_at[name] = at or self.marks.get(name.split("-")[0])
            self.setup.measured.begin(name, anew=False)
            self.done["paused"] += 1

    def finish_typing(self) -> None:
        """Only now the browser sends the whole number."""
        if self.typing:
            name, self.fields[name], at = self.typing
            if self.setup.enter(name, self.fields[name]):
                self.measured_at[name] = at or self.marks.get(name.split("-")[0])
            self.typing = None

    def look(self) -> None:
        if not self.setup.is_looked_at:
            self.looks.append(self.setup.snapshot().look())

    def see(self) -> None:
        """One of the looks is ready, and not always the first."""
        if self.looks and self.setup.take(look := self.looks.pop(self.any.randrange(len(self.looks)))):
            end = look.lying and look.lying[0].end in A
            self.marks = {mark: (end, place.from_end_mm) for mark, place in zip(MARKS, look.places or ())}
            for name, at in self.measured_at.items():                           # typed when there was no mark yet
                self.measured_at[name] = at or self.marks.get(name.split("-")[0])

    def answer(self) -> None:
        if self.setup.in_doubt:
            self.done["in doubt"] += 1
            if self.any.random() < 0.5:
                self.setup.swap_ends()
            else:
                self.setup.as_clicked = True

    def name(self) -> None:
        self.setup.name, self.asked = self.any.choice(("one", "two", "three")), self.any.random() < 0.2 and self.asked

    def save(self, replaces: str | None = None) -> None:
        self.finish_typing()
        if self.saving or self.setup.chosen:
            return
        while not self.setup.is_looked_at:
            self.looks = []
            self.look()
            self.see()
        try:
            made, may_replace = self.setup.claim(replaces)
        except Taken as taken:
            self.asked = taken.name
        except Refused:
            self.done["refused"] += 1
        else:
            assert made == self.on_the_page()
            assert made.name == replaces if may_replace else made.name not in self.store
            self.saving = made
            self.done["replaced" if may_replace else "saved"] += 1

    def replace(self) -> None:
        """Press "Replace it"; sometimes the name is another one by the time the press arrives."""
        if self.asked:
            self.save(self.asked)

    def finish_saving(self) -> None:
        if self.saving:
            self.store[self.saving.name], self.saving = self.saving, None
            self.setup.kept(self.setup.saving.utensil)
            self.done["changed meanwhile"] += not self.setup.is_saved

    def take_back(self) -> None:
        self.any.choice((self.setup.undo, self.setup.start_again))()

    def another_file(self) -> None:
        was_saved = self.setup.is_saved
        self.setup.load(self.any.choice((PLAIN, WIDE_END)))
        assert not was_saved or (self.setup.name, self.setup.kind) == ("", None)
        self.marks = {}

    def choose_another(self) -> None:
        self.setup.choose(FORK)

    def new(self) -> None:
        was_saved = self.setup.is_saved
        self.setup.choose(None)
        if was_saved:
            assert self.setup.missing()[:1] == ["model"] and not self.setup.name
            self.marks = {}
            self.done["new"] += 1

    # ---- what the page does by itself, and what must always hold

    def empty_fields(self) -> None:
        """Not the one that is being typed in: the browser leaves that alone."""
        measured = self.setup.measured
        for name in self.fields:
            if (name in measured.elsewhere() or name not in measured.typed) and (not self.typing or
                                                                                  self.typing[0] != name):
                self.done["emptied"] += self.fields[name] != ""
                self.fields[name] = ""
                self.setup.enter(name, "")

    def on_the_page(self) -> Made:
        """What a person would say that this is, by the clicks and the fields."""
        setup, numbers = self.setup, {name: float(text) for name, text in self.fields.items()}
        lying = lay(setup.cleaned.solid, Picks(**setup.picks), numbers["length"], setup.as_clicked)
        for mark, place in zip(MARKS, measuring_places(lying)):
            for name in FIELDS[mark]:
                end, from_end_mm = self.measured_at[name]
                assert end == (setup.picks["end"] in A) and abs(from_end_mm - place.from_end_mm) <= 1, name
        real = Real(numbers["length"], *(tuple(numbers[name] for name in FIELDS[mark]) for mark in MARKS))
        check_pocket(None, real, None)
        return Made(setup.name, setup.kind, lying, real)

    def check(self) -> None:
        for mark in MARKS:
            if size := getattr(self.setup, mark):
                assert size == tuple(float(self.fields[name]) for name in FIELDS[mark])
                for (end, from_end_mm) in (self.measured_at[name] for name in FIELDS[mark]):
                    assert end == self.marks[mark][0] and abs(from_end_mm - self.marks[mark][1]) <= 1
        if self.setup.is_saved and not self.typing:
            assert self.store[self.setup.name] == self.on_the_page()


def test_whatever_a_person_does_what_is_saved_is_what_stands_on_the_page(monkeypatch):
    done = Counter()
    for seed in range(250):
        walk = Walk(seed, monkeypatch, done)
        for _ in range(200):
            walk.step()
            walk.check()
    often = ("paused", "saved", "replaced", "changed meanwhile", "new", "in doubt", "emptied", "refused", "too near",
             "held as a fork", "held as a spoon")
    assert min(done[what] for what in often) > 10, done
