"""The page: pictures that show which side of a fork or a spoon is the hollow one, for the click that says so."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from easyholdstrap.page.food_side import ASKS, PICTURE, examples
from easyholdstrap.utensil import EXAMPLE
from page_user import (FORK_FILE, TURN_OVER, YES, choose, click_all, click_on, fill, load, opened, pages, press, seen,
                       shown_texts, spoon_file, user)
from test_sizing import FORK_PICKS, ON_THE_BACK

_SVG = "{http://www.w3.org/2000/svg}"


# ---- the examples

@pytest.mark.parametrize("kind, other", [("fork", "spoon"), ("spoon", "fork")])
def test_there_are_four_examples_and_those_of_the_kind_in_work_come_first(kind, other):
    """Each kind as it is laid on the table, and turned over."""
    assert [(e.kind, e.food_side_up) for e in examples(kind)] == [(kind, True), (kind, False), (other, True),
                                                                  (other, False)]


def test_without_a_kind_the_spoon_comes_first():
    """Everybody knows which side of a spoon is hollow, and a fork is hollow in the same way."""
    assert [e.kind for e in examples(None)] == ["spoon", "spoon", "fork", "fork"]


def test_each_example_is_a_drawing_that_names_the_food_side_and_the_back():
    for example in examples(None):
        drawing = ET.fromstring(example.drawing)
        assert drawing.tag == _SVG + "svg"
        words = [text.text for text in drawing.iter(_SVG + "text")]
        assert sorted(words) == sorted(["Back", "Food side", "handle", "tines" if example.kind == "fork" else "bowl"])
        assert drawing.get("aria-hidden") == "true"         # its words below say the same, also to a screen reader


def test_the_words_of_each_example_say_what_it_is_and_which_side_is_on_top():
    for example in examples(None):
        assert example.words.startswith(f"{example.kind.capitalize()}, ")
        assert ("The food side is on top." in example.words) == example.food_side_up
        assert ("The back is on top." in example.words) != example.food_side_up
    assert len({example.words for example in examples(None)}) == 4


# ---- on the page

async def test_the_examples_stand_on_the_page_until_it_is_said_how_the_utensil_is_held(user, pages):
    await user.open("/")
    page = pages[-1]
    assert ASKS not in shown_texts(user) and not seen(user, PICTURE)            # there is nothing to look at yet
    await load(user, page, FORK_FILE, "fork.stl")
    for point in (FORK_PICKS.end, FORK_PICKS.tip):
        assert ASKS in shown_texts(user) and len(seen(user, PICTURE)) == 4      # nothing moves between the clicks
        await click_on(user, page, point)
    texts = shown_texts(user)
    assert "A spoon is hollow inside its bowl" in texts and "its tines bend toward that side" in texts
    assert "the green arrow should stand on this side" in texts and len(seen(user, PICTURE)) == 4
    await press(user, page, YES)
    assert ASKS not in shown_texts(user) and not seen(user, PICTURE)
    await press(user, page, "Undo last click")
    assert ASKS in shown_texts(user) and len(seen(user, PICTURE)) == 4


async def test_the_examples_of_the_kind_that_it_looks_like_stand_first(user, pages):
    await user.open("/")
    page = pages[-1]

    def kinds() -> list[str]:
        texts = shown_texts(user)
        return sorted(("Spoon", "Fork"), key=lambda kind: texts.index(f"{kind}, as it is laid on the table"))

    await load(user, page, FORK_FILE, "fork.stl")
    assert kinds() == ["Spoon", "Fork"]                     # before the clicks nobody knows
    for point in (FORK_PICKS.end, FORK_PICKS.tip):
        await click_on(user, page, point)
    assert kinds() == ["Fork", "Spoon"] and len(seen(user, PICTURE)) == 4
    await press(user, page, TURN_OVER)
    assert kinds() == ["Fork", "Spoon"]                     # it still looks like a fork, however it is held


async def test_the_examples_come_back_when_the_arrow_seems_to_stand_on_the_back(user, pages):
    """The note about it asks to look whether the arrow stands on the hollow side."""
    page = await opened(user, pages, spoon_file(ON_THE_BACK)[0])
    await click_all(user, page, spoon_file(ON_THE_BACK)[1])
    assert not seen(user, PICTURE)
    await fill(user, page, length="180")
    assert "looks like the back" in shown_texts(user) and len(seen(user, PICTURE)) == 4


async def test_a_finished_utensil_needs_no_examples(user, pages):
    page = await opened(user, pages)
    assert len(seen(user, PICTURE)) == 4
    await choose(user, page, EXAMPLE)
    assert not seen(user, PICTURE) and ASKS not in shown_texts(user)
