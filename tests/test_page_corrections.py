"""The page when something is corrected late: what is saved is what stands on it, and it has looked at all of that."""

from __future__ import annotations

import asyncio

import pytest
from nicegui import ui

from easyholdstrap.sizing import Picks, places
from easyholdstrap.utensil import EXAMPLE, load_utensil, save_utensil, utensil_names
from helpers import FORK
from helpers import drawn as handle
from page_user import (ASK_END, FORK_FILE, SPOON_POINTS, choose, click_all, click_on, clock, fill, hold, hold_as,
                       load, marks, measured, opened, pages, leave, pause_after, press, press_a_key, send, settled,
                       shown_texts, spoon_file, tap, type_in, typed, until, user)
from test_sizing import ON_THE_BACK

ENDS = Picks(end=(0, 0, 0), tip=(180, 0, 0), food=(152, 0, 1.3))
OTHER_WAY = {"end": (180, 0, 0), "tip": (0, 0, 0)}
# Its widest place is 15 mm from the end if the spoon is 120 mm long, and 22 mm if it is 180 mm long.
TEAR = spoon_file(ENDS, solid=handle("tear", {0: (4, 0), 3: (10, 0), 10: (16, 0), 22: (18.4, 0), 45: (14, 0),
                                              110: (6, 0), 130: (12, 0), 152: (40, 0), 172: (28, 0), 180: (4, 0)},
                                     2.6).solid)
TWIN_SOLID = handle("two like ends", {0: (4, 0), 10: (16, 0), 22: (18, 0), 50: (13, 0), 90: (8, 0), 130: (12, 0),
                                      158: (18.4, 0), 170: (16, 0), 180: (4, 0)}, 2.6).solid
TWIN, TWIN_TURNED = (spoon_file(Picks(**vars(ENDS) | ends), solid=TWIN_SOLID) for ends in ({}, OTHER_WAY))
AGAIN = "at another place now"


def saved_widths(name: str) -> list[float]:
    return [round(place.width_mm, 1) for place in places(load_utensil(name).solid)]


# ---- a question belongs to the name it asks about

async def test_replace_it_is_only_for_the_name_that_was_asked_about(user, pages):
    for name in ("one", "two"):
        save_utensil(type(FORK)(name, "fork", FORK.solid, FORK.length_mm))
    page = await measured(user, pages, name="one")
    await press(user, page, "Save utensil")
    await user.should_see("There is already a utensil named “one”. Replace it?")
    await fill(user, page, name="two")
    await user.should_not_see("Replace it")
    await press(user, page, "Save utensil")
    await user.should_see("There is already a utensil named “two”. Replace it?")
    assert [load_utensil(name).kind for name in ("one", "two")] == ["fork", "fork"]
    await press(user, page, "Replace it")
    assert [load_utensil(name).kind for name in ("one", "two")] == ["fork", "spoon"]


# ---- a size belongs to the place where it was measured

async def test_sizes_are_not_kept_for_the_other_end(user, pages):
    page = await measured(user, pages, TWIN, widest_width="18", widest_thickness="2.6", mouth_width="9",
                          mouth_thickness="3.9")
    await press(user, page, "Start again")
    await click_all(user, page, TWIN_TURNED[1])
    assert page.setup.missing() == ["widest", "mouth", "hand", "palm"] and shown_texts(user).count(AGAIN) == 2
    fields = "widest-width", "widest-thickness", "mouth-width", "mouth-thickness"
    await until(lambda: typed(user, *fields) == [""] * 4, "empty fields")
    await press(user, page, "Save utensil")
    assert utensil_names() == [] and shown_texts(user).count(AGAIN) == 2


async def test_sizes_are_kept_when_the_same_ends_are_clicked_again(user, pages):
    page = await measured(user, pages, TWIN)
    await press(user, page, "Start again")
    await click_all(user, page, spoon_file(Picks((1, 1, 1.3), (179, -1, 1.3), (150, 3, 1.3)))[1])
    assert page.setup.missing() == ["hand", "palm"] and typed(user, "widest-width", "mouth-width") == ["17", "13"]


async def test_the_question_about_the_order_waits_for_its_answer(user, pages):
    """Whatever is typed meanwhile, or looked at."""
    file, points = spoon_file()
    page = await measured(user, pages, (file, Picks(points.tip, points.end, points.food)))
    assert page.setup.in_doubt and "near the first point" in shown_texts(user)
    await fill(user, page, length="180.0")
    await choose(user, page, EXAMPLE)
    assert "near the first point" not in shown_texts(user)
    await choose(user, page, "")
    await press(user, page, "Swap end and tip")
    assert "near the first point" not in shown_texts(user)
    assert page.setup.missing()[0] == "way"                 # the picture was of a spoon that is held by its bowl
    await hold_as(user, page)
    assert page.setup.missing()[0] == "widest"


async def test_no_size_from_the_bowl_is_kept_for_the_handle(user, pages):
    file, points = spoon_file()
    page = await measured(user, pages, (file, Picks(points.tip, points.end, points.food)), name="")
    await press(user, page, "The order is right")
    await fill(user, page, widest_width="18", widest_thickness="2.5", mouth_width="8", mouth_thickness="2.2")
    assert page.setup.missing() == ["hand", "palm"]
    await press(user, page, "Start again")
    await click_all(user, page, points)
    assert page.setup.missing() == ["widest", "mouth", "hand", "palm"]


async def test_half_a_size_is_not_kept_for_another_place(user, pages):
    page = await measured(user, pages, TEAR, length="120", widest_width="12", widest_thickness="")
    assert marks(page)["widest"].startswith("Widest, 15 mm")
    await fill(user, page, length="180")
    assert marks(page)["widest"].startswith("Widest, 22 mm") and AGAIN in shown_texts(user)
    await until(lambda: typed(user, "widest-width", "mouth-width") == ["", "13"], "empty field")
    await fill(user, page, widest_thickness="2.6")
    assert page.setup.missing() == ["widest", "hand", "palm"]


async def test_many_small_steps_are_a_large_one(user, pages):
    page = await measured(user, pages, TEAR)
    assert marks(page)["widest"].startswith("Widest, 22 mm")
    await fill(user, page, length="186")
    assert page.setup.missing() == ["hand", "palm"]                                     # by one millimetre at most
    for length in ("192", "198", "204", "210"):
        await fill(user, page, length=length)
    assert marks(page)["widest"].startswith("Widest, 26 mm")
    assert page.setup.missing() == ["widest", "hand", "palm"]


async def test_a_warning_goes_with_the_size_it_is_about(user, pages):
    page = await measured(user, pages, TEAR, length="120", widest_width="12", widest_thickness="4")
    assert "poor copy" in shown_texts(user)
    await fill(user, page, length="180")
    assert "poor copy" not in shown_texts(user) and AGAIN in shown_texts(user)


@pytest.mark.parametrize("parts", [["17.4"], ["1", "17.4"], ["17", "17.", "17.4"]])
async def test_what_is_typed_while_the_mark_moves_is_neither_cut_nor_counted(parts, user, pages, hold):
    """It was measured before the mark was where it is now, although it comes later, and perhaps in parts.

    Its field is emptied when it is left. Under the hands that type in it, 17.4 would become 7.4.
    """
    page = await measured(user, pages, TEAR, length="120", widest_width="12")
    look = hold("find")
    type_in(user, length="180")
    await look.begun()
    press_a_key(user, "widest-width")
    look.go()
    await settled(page)
    for i, text in enumerate(parts):
        pause_after(user, "widest-width", text, goes_on=True)
        await settled(page)
        assert typed(user, "widest-width", "widest-thickness") == [text, ""] and page.setup.widest is None
    leave(user)
    await until(lambda: typed(user, "widest-width") == [""], "empty field")
    assert AGAIN in shown_texts(user) and page.setup.missing()[0] == "widest"
    await fill(user, page, widest_width="18", widest_thickness="2.6")
    assert page.setup.widest == (18, 2.6) and AGAIN not in shown_texts(user)


async def test_a_number_that_is_typed_anew_where_the_mark_is_now_counts(user, pages, hold):
    """Also if the cursor has been in that field all the time."""
    page = await measured(user, pages, TEAR, length="120", widest_width="12")
    look = hold("find")
    type_in(user, length="180")
    await look.begun()
    pause_after(user, "widest-width", "1")
    look.go()
    await settled(page)
    pause_after(user, "widest-width", "18")
    leave(user)
    await fill(user, page, widest_thickness="2.6")
    assert page.setup.widest == (18, 2.6) and typed(user, "widest-width") == ["18"]


async def test_a_size_can_be_typed_before_its_mark_is_there(user, pages, hold):
    """The length, the Tab key and the width follow each other faster than the page can work."""
    page = await measured(user, pages, length="", widest_width="", widest_thickness="", mouth_width="",
                          mouth_thickness="")
    look = hold("find")
    type_in(user, length="180")
    await look.begun()
    type_in(user, widest_width="17.4", widest_thickness="2.4")
    look.go()
    await settled(page)
    assert page.setup.widest == (17.4, 2.4) and typed(user, "widest-width") == ["17.4"]


async def test_a_size_without_a_mark_is_too_early(user, pages):
    page = await measured(user, pages, length="", widest_width="17", widest_thickness="2.4", mouth_width="",
                          mouth_thickness="")
    assert "There is no mark “Widest” yet" in shown_texts(user)
    await until(lambda: typed(user, "widest-width", "widest-thickness") == ["", ""], "empty fields")
    assert "There is no mark “Widest” yet" in shown_texts(user)
    await fill(user, page, length="180")
    assert page.setup.missing()[0] == "widest" and "There is no mark" not in shown_texts(user)


# ---- saving waits for the look

async def test_nothing_is_saved_before_the_page_has_looked_at_all_of_it(user, pages, hold):
    page = await measured(user, pages, TEAR, length="120")
    look = hold("find")
    type_in(user, length="180")
    tap(user, "Save utensil")
    await look.begun()
    look.go()
    await settled(page)
    assert utensil_names() == [] and AGAIN in shown_texts(user)
    assert "Something is still missing. Measure the handle at the mark “Widest”" in shown_texts(user)


async def test_a_new_warning_is_read_before_anything_is_saved(user, pages, hold, clock):
    page = await measured(user, pages, widest_thickness="")
    look = hold("find")
    type_in(user, widest_thickness="4.5")
    tap(user, "Save utensil")
    await look.begun()
    look.go()
    await settled(page)
    assert "poor copy" in shown_texts(user) and "First read what is new" in shown_texts(user)
    for button in ("Save utensil", "Save it as it is"):                         # a stiff finger can press twice
        clock.now += 0.9
        await press(user, page, button)
        assert utensil_names() == [] and "First read what is new" in shown_texts(user)
    clock.now += 2.1
    await press(user, page, "Save it as it is")
    assert utensil_names() == ["my spoon"]


@pytest.mark.parametrize("seconds, saved", [(1.9, []), (2.1, ["my spoon"])])
async def test_a_warning_that_has_just_come_up_is_not_read_yet(seconds, saved, user, pages, clock):
    """It can come up while "Save utensil" is held down, for that press leaves the field with the size."""
    page = await measured(user, pages, widest_thickness="")
    await fill(user, page, widest_thickness="4.5")
    assert "poor copy" in shown_texts(user)
    clock.now += seconds
    await press(user, page, "Save utensil")
    assert utensil_names() == saved and ("First read what is new" in shown_texts(user)) == (not saved)


async def test_a_warning_that_was_never_shown_was_not_read(user, pages, hold):
    """The page had seen it, but was already looking at the next change."""
    page = await measured(user, pages)
    look = hold("find")
    type_in(user, widest_thickness="4.5")
    await look.begun()
    type_in(user, mouth_width="12")
    look.let_one_go()
    await until(lambda: page.setup.notes, "note about the first change")
    assert not page.setup.is_looked_at and "poor copy" not in shown_texts(user)
    tap(user, "Save utensil")
    look.go()
    await settled(page)
    assert "poor copy" in shown_texts(user) and "This is not saved yet" in shown_texts(user) and utensil_names() == []
    await press(user, page, "Save it as it is")
    assert utensil_names() == ["my spoon"]


async def test_an_arrow_on_the_back_is_said_until_it_stands_on_the_other_side(user, pages, clock):
    page = await opened(user, pages)
    await click_all(user, page, spoon_file(ON_THE_BACK)[1])
    assert "looks like the back" not in shown_texts(user)
    user.scrolled_to.clear()
    await fill(user, page, length="180")
    (frame,) = user.scrolled_to
    after = frame.parent_slot.children[frame.parent_slot.children.index(frame) + 1:]
    assert "looks like the back" in shown_texts(user) and "Widest, 5 mm" in after[0].text  # it stands before what to measure
    clock.now += 2.1
    await fill(user, page, widest_width="17", widest_thickness="2.4", mouth_width="13", mouth_thickness="2.4")
    assert len(user.scrolled_to) == 1                                           # it is old by now
    await press(user, page, "Undo last click")
    await hold_as(user, page, "spoon", SPOON_POINTS.food)
    assert "looks like the back" not in shown_texts(user) and page.setup.missing() == ["hand", "palm"]


@pytest.mark.parametrize("seconds, saved", [(1.9, []), (2.1, ["my spoon"])])
async def test_an_arrow_on_the_back_can_be_kept_once_the_note_is_read(seconds, saved, user, pages, clock):
    page = await measured(user, pages, spoon_file(ON_THE_BACK))
    assert "looks like the back" in shown_texts(user)
    clock.now += seconds
    await press(user, page, "Save utensil")
    assert utensil_names() == saved and ("First read what is new" in shown_texts(user)) == (not saved)


async def test_a_change_that_is_taken_back_leaves_no_reproach(user, pages):
    page = await measured(user, pages)
    await press(user, page, "Save utensil")
    await fill(user, page, mouth_width="12")
    assert "without your last change" in shown_texts(user)
    await fill(user, page, mouth_width="13")
    assert page.setup.is_saved and "without your last change" not in shown_texts(user)


async def test_what_is_changed_while_it_is_saved_is_not_called_saved(user, pages, hold):
    page = await measured(user, pages)
    save = hold("keep")
    tap(user, "Save utensil")
    await save.begun()
    type_in(user, mouth_width="9")
    save.go()
    await settled(page)
    assert saved_widths("my spoon") == [17, 13]
    assert "“my spoon” is saved" not in shown_texts(user) and "without your last change" in shown_texts(user)
    assert page.utensil.to_do()[0] == "Save the utensil once more"
    await press(user, page, "Save utensil")
    await press(user, page, "Replace it")
    assert saved_widths("my spoon") == [17, 9] and page.utensil.to_do() is None
    assert "without your last change" not in shown_texts(user)
    await fill(user, page, mouth_width="10")                                    # and the same a moment later
    assert "“my spoon” is saved" not in shown_texts(user) and "without your last change" in shown_texts(user)


# ---- the next utensil

async def test_new_begins_empty_after_saving(user, pages):
    page = await measured(user, pages)
    await press(user, page, "Save utensil")
    await choose(user, page, "my spoon")
    await choose(user, page, "")
    assert page.setup.missing()[:1] == ["model"] and marks(page) == {}
    await user.should_see("Load a 3D model of your fork or spoon")
    fields = "length", "widest-width", "widest-thickness", "mouth-width", "mouth-thickness", "name"
    await until(lambda: typed(user, *fields) == [""] * 6, "empty fields")
    assert "is loaded" not in shown_texts(user)


async def test_another_file_after_saving_is_another_utensil(user, pages):
    page = await measured(user, pages)
    await press(user, page, "Save utensil")
    await load(user, page, FORK_FILE, "fork.stl")
    await user.should_see(ASK_END)
    await until(lambda: typed(user, "name") == [""], "empty name")


async def test_the_earlier_name_goes_when_its_field_is_left(user, pages):
    page = await measured(user, pages)
    await press(user, page, "Save utensil")
    user.cursor_in = "name"
    await load(user, page, FORK_FILE, "fork.stl")
    await settled(page)
    assert page.setup.name == "" and typed(user, "name") == ["my spoon"]
    leave(user)
    await until(lambda: typed(user, "name") == [""], "empty name")


async def test_another_file_before_saving_keeps_the_name(user, pages):
    page = await measured(user, pages)
    await load(user, page, FORK_FILE, "fork.stl")
    assert (page.setup.name, page.setup.kind, typed(user, "name")) == ("my spoon", None, ["my spoon"])


async def test_a_change_after_saving_is_unfinished_work(user, pages):
    page = await measured(user, pages)
    await press(user, page, "Save utensil")
    await fill(user, page, mouth_width="12")
    await choose(user, page, EXAMPLE)
    await choose(user, page, "")
    assert page.setup.mouth == (12, 2.4) and page.setup.name == "my spoon" and len(marks(page)) == 5


async def test_a_choice_after_a_file_is_the_last_word(user, pages, hold):
    page = await measured(user, pages)
    before, reading = page.setup.cleaned, hold("read")
    sent = asyncio.create_task(send(user, FORK_FILE, "fork.stl"))
    await reading.begun()
    with user:
        page.utensil.choice.value = EXAMPLE
    await until(lambda: page.setup.chosen is not None, "example")
    reading.go()
    await sent
    await settled(page)
    assert page.setup.chosen is not None and page.setup.cleaned is before
    await choose(user, page, "")
    assert "fork.stl was not loaded" in shown_texts(user) and len(marks(page)) == 5
