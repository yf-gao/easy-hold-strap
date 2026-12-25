"""The page: the utensil is shown on a hand whose palm looks down, and the user says whether it is held the right way."""

from __future__ import annotations

import numpy as np
import pytest

from easyholdstrap.page.held_view import HELD, HELD_VIEW, held_on_hand
from easyholdstrap.page.steps import ARROW_SAYS, HELD_AS, NOT_ITS_KIND, TOO_FLAT
from easyholdstrap.page.view import PICK_VIEW
from easyholdstrap.shapes import bounds
from easyholdstrap.sizing import laid_out
from easyholdstrap.solid import to_trimesh
from helpers import FORK, bar
from page_user import (ARROW_IS_WRONG, ASK_WAY, FORK_FILE, SPOON_FILE, SPOON_POINTS, TURN_OVER, YES, click_on, clock, load, marks,
                       opened, pages, press, seen, settled, shown_texts, told_to_browser, user)
from test_sizing import FORK_PICKS

FLAT_FILE = to_trimesh(bar(17, 2.4).solid).export(file_type="stl")


async def asked(user, pages, file: bytes = FORK_FILE, ends=(FORK_PICKS.end, FORK_PICKS.tip)):
    """The page with this model loaded and both its ends clicked."""
    page = await opened(user, pages, file)
    for point in ends:
        await click_on(user, page, point)
    await settled(page)
    return page


def frame_of_the_utensil(page) -> np.ndarray:
    """What takes the utensil's frame to the scene's, without the move."""
    view = page.utensil.held
    return np.array(view._hand_frame.R) @ np.array(view._utensil_frame.R)


# ---- the picture

@pytest.mark.parametrize("kind, food_side_looks", [("fork", -1), ("spoon", 1)])
def test_in_the_picture_a_fork_s_food_side_looks_down_and_a_spoon_s_up(kind, food_side_looks):
    held = held_on_hand(FORK.solid)
    turned = held.turn @ held.at[kind][:, :3]
    assert food_side_looks * turned[2, 2] > 0.8             # the palm looks down, and the hand is level
    assert turned[:, 0] == pytest.approx([np.hypot(*turned[:2, 0]), 0, turned[2, 0]]) and turned[2, 0] < -0.3
    assert {"hand", "strap", "plate", "link", "pocket"} <= {*held.scenery} and "utensil" not in held.scenery


def test_the_picture_is_of_the_user_s_own_utensil_over_a_dish():
    lying = laid_out(FORK.solid, FORK_PICKS, 180)
    held = held_on_hand(lying)
    assert held.utensil != held_on_hand(FORK.solid.scale([1.1, 1, 1])).utensil
    for kind, at in held.at.items():
        low = bounds(lying.transform(np.column_stack([held.turn @ at[:, :3], held.turn @ at[:, 3]])))[2]
        assert low > 2 * held.middle[2] + 5                 # the dish is under it, however it is held


# ---- the question

async def test_after_both_ends_the_page_shows_it_on_a_hand_and_asks(user, pages):
    page = await asked(user, pages)
    await user.should_see(ASK_WAY)
    assert seen(user, HELD_VIEW) and not seen(user, PICK_VIEW)
    assert HELD in {thing.name for thing in page.utensil.held.scene.objects.values()}
    texts = shown_texts(user)
    assert HELD_AS["fork"] in texts and ARROW_SAYS in texts and NOT_ITS_KIND["spoon"] not in texts
    assert frame_of_the_utensil(page)[2, 2] < -0.8          # its food side looks down, as the words say
    assert not page.setup.way_is_right


async def test_yes_goes_on_to_the_sizes_with_the_model_in_sight_again(user, pages, told_to_browser):
    page = await asked(user, pages)
    assert ("length", "focus") not in told_to_browser
    await press(user, page, YES)
    assert ("length", "focus") in told_to_browser           # the next thing is typed
    await user.should_see("Measure the length")
    assert seen(user, PICK_VIEW) and not seen(user, HELD_VIEW) and HELD_AS["fork"] not in shown_texts(user)
    assert marks(page) == {"end": "Handle's end", "tip": "Tip", "food": "Food side"}
    assert page.setup.kind == "fork" and page.setup.way_is_right


async def test_turned_over_it_is_held_as_the_other_kind_is_and_the_words_say_so(user, pages):
    page = await asked(user, pages)
    food = page.setup.picks["food"]
    await press(user, page, TURN_OVER)
    texts = shown_texts(user)
    assert HELD_AS["spoon"] in texts and NOT_ITS_KIND["spoon"] in texts and HELD_AS["fork"] not in texts
    assert frame_of_the_utensil(page)[2, 2] > 0.8 and (page.setup.kind, page.setup.picks["food"]) == ("spoon", food)
    await press(user, page, TURN_OVER)
    assert HELD_AS["fork"] in shown_texts(user) and NOT_ITS_KIND["spoon"] not in shown_texts(user)
    await press(user, page, TURN_OVER)
    await press(user, page, YES)
    assert page.setup.kind == "spoon" and page.setup.missing()[0] == "length"


async def test_the_arrow_can_be_put_on_the_other_side_and_the_utensil_stays_as_it_is(user, pages):
    page = await asked(user, pages)
    food, before = page.setup.picks["food"], frame_of_the_utensil(page)
    await press(user, page, ARROW_IS_WRONG)
    assert page.setup.picks["food"] != food and page.setup.picks["food"] in page.setup.guess.sides
    assert page.setup.kind == "spoon" and HELD_AS["spoon"] in shown_texts(user)
    held = page.utensil.held.drawn                          # the model is laid out the other way up, and held so
    now = held.turn @ held.at["spoon"][:, :3] @ np.diag([1, -1, -1])
    assert now == pytest.approx(before, abs=1e-6)


async def test_a_spoon_is_taken_for_one(user, pages):
    page = await asked(user, pages, SPOON_FILE, (SPOON_POINTS.end, SPOON_POINTS.tip))
    texts = shown_texts(user)
    assert HELD_AS["spoon"] in texts and NOT_ITS_KIND["fork"] not in texts and page.setup.kind == "spoon"
    await press(user, page, TURN_OVER)
    assert NOT_ITS_KIND["fork"] in shown_texts(user)        # food falls off a spoon that is held like this


async def test_a_flat_model_is_said_to_show_no_hollow_side(user, pages):
    page = await asked(user, pages, FLAT_FILE, ((0, 0, 0), (170, 0, 0)))
    assert TOO_FLAT in shown_texts(user) and ARROW_SAYS not in shown_texts(user)
    await press(user, page, YES)
    assert page.setup.missing()[0] == "length"


async def test_the_answers_wait_until_the_words_can_have_been_read(user, pages, clock):
    """A stiff finger can press twice. The second press would turn it back, or say yes to what nobody has seen."""
    page = await asked(user, pages)
    await press(user, page, YES)                            # the picture has only just come up
    assert not page.setup.way_is_right
    clock.now += 2.1
    await press(user, page, TURN_OVER)
    await press(user, page, TURN_OVER)
    await press(user, page, YES)
    assert page.setup.kind == "spoon" and not page.setup.way_is_right
    clock.now += 2.1
    await press(user, page, YES)
    assert page.setup.way_is_right


async def test_undo_takes_back_the_answer_first_and_then_the_tip(user, pages):
    page = await asked(user, pages)
    await press(user, page, YES)
    await press(user, page, "Undo last click")
    await user.should_see(ASK_WAY)
    assert seen(user, HELD_VIEW) and HELD_AS["fork"] in shown_texts(user)
    await press(user, page, "Undo last click")
    await user.should_see("Click the tip")
    assert seen(user, PICK_VIEW) and not seen(user, HELD_VIEW) and HELD_AS["fork"] not in shown_texts(user)
    assert [*page.setup.picks] == ["end"] and marks(page) == {"end": "Handle's end"}


async def test_another_model_takes_the_picture_away(user, pages):
    page = await asked(user, pages)
    await load(user, page, FLAT_FILE, "flat.stl")
    assert seen(user, PICK_VIEW) and not seen(user, HELD_VIEW) and HELD_AS["fork"] not in shown_texts(user)
    assert HELD not in {thing.name for thing in page.utensil.held.scene.objects.values()}
