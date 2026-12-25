"""The page: the holder is seen on the hand, for the example at first and then for the person's own utensil."""

from __future__ import annotations

import io
from dataclasses import replace

import manifold3d as m3
import numpy as np
import pytest
import trimesh
from nicegui import ui

from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit, save_fit
from easyholdstrap.hand import hand_model, strap_picture
from easyholdstrap.holder import poses
from easyholdstrap.page import work
from easyholdstrap.page.holder_part import FOOD_SIDE, WHICH_ROLL
from easyholdstrap.page.holder_view import COLOURS, TOUCHING
from easyholdstrap.pocket import ROLL_RANGE
from easyholdstrap.readme import heights
from easyholdstrap.shapes import bounds, clash, vertices
from easyholdstrap.utensil import EXAMPLE, Utensil, save_utensil
from helpers import BENT, FORK
from page_user import (built, choose, choose_hand, example, fill, hold, leave, measured, opened, pages,
                       pause_after, press, settled, shown_texts, step, until, user, with_fork)
from test_reading import SPOON_SOLID

HOLLOW = Utensil("hollow spoon", "spoon", SPOON_SOLID.warp_batch(                # bent to one side beyond the pocket
    lambda at: at + np.maximum(at[:, :1] - 80, 0) * [0, 0.3, 0]), 181.0)
TURNED_OVER = replace(HOLLOW, name="hollow fork", kind="fork")   # the same solid, but a fork pokes
PARTS = {"plate", "link", "pocket", "utensil", "screw 1", "screw 2", "screw 3"}
MODEL, HOLDER = "Undo last click", "Swing"                  # each is only seen with one of the two views


@pytest.fixture
def builds(monkeypatch) -> list[dict]:
    """What ``build_holder`` was asked for from now on."""
    asked, real = [], work.build_holder

    def building(utensil, **how):
        asked.append({"utensil": utensil.name} | how)
        return real(utensil, **how)

    monkeypatch.setattr(work, "build_holder", building)
    return asked


async def on_hand(user, page) -> dict[str, np.ndarray]:
    """The corners of all that is drawn, in the hand frame and in mm, by its name."""
    found = {}
    for thing in page.holder.view.scene.objects.values():
        if not isinstance(thing, ui.scene.stl):                                 # but a group or a light
            continue
        answer = await user.http_client.get(thing.args[0])
        found[thing.name] = in_hand_frame(page, thing, trimesh.load_mesh(io.BytesIO(answer.content), file_type="stl")
                                          .vertices)
    return found


def in_hand_frame(page, thing, points) -> np.ndarray:
    """Points of something in the scene, by all that it hangs on."""
    at = np.asarray(points, dtype=float)
    while hasattr(thing, "R") and thing is not page.holder.view.hand_frame:
        at = at * [thing.sx, thing.sy, thing.sz] @ np.array(thing.R).T + [thing.x, thing.y, thing.z]
        thing = thing.parent
    return at


async def assert_drawn(user, page, swing: float, tilt: float, *, hand="right", palm: float = 80, roll: float = 0,
                       utensil=FORK, fit: Fit = Fit()) -> None:
    """All parts of just this holder are drawn where they are at these angles, and the hand and the strap with them."""
    real = built(utensil, hand=hand, palm_width_mm=palm, roll_deg=roll, fit=fit)
    at = poses(palm, swing, tilt, hand)
    wanted = {name: real.shown(name).transform(at[body.moves_with]) for name, body in real.bodies.items()
              if not name.startswith("key")}
    for name, solid in (("hand", hand_model(palm)), ("strap", strap_picture(palm))):
        wanted[name] = solid if hand == "right" else solid.mirror([0, 1, 0])
    seen = await on_hand(user, page)
    assert seen.keys() == wanted.keys() | {"food side"}
    for name, solid in wanted.items():
        low, high = seen[name].min(axis=0), seen[name].max(axis=0)
        assert np.ravel([low, high]) == pytest.approx(bounds(solid), abs=2e-3), name


# ---- what is seen

async def test_the_page_opens_with_the_example_on_the_hand(user, pages):
    page = await example(user, pages)
    assert "This is an example" in shown_texts(user) and "a palm 80 mm wide" in shown_texts(user)
    await assert_drawn(user, page, 30, 10)
    assert HOLDER in shown_texts(user) and not user.find(kind=ui.button).elements & _buttons(user, MODEL)


def _buttons(user, text: str) -> set:
    try:
        return user.find(kind=ui.button, content=text).elements
    except AssertionError:                                                      # none is in sight
        return set()


async def test_swing_and_tilt_only_move_what_is_drawn(user, pages, monkeypatch):
    page = await example(user, pages)
    before = {name: thing.args for name, thing in page.holder.view.things.items()}
    for name in ("build_holder", "zipped"):
        monkeypatch.setattr(work, name, lambda *_, **__: pytest.fail("nothing is made to look at an angle"))
    await step(user, page, "swing-more", 2)
    await step(user, page, "tilt-less", 3)
    await assert_drawn(user, page, 50, -20)
    assert {name: thing.args for name, thing in page.holder.view.things.items()} == before
    assert "Swing: 50°" in shown_texts(user) and "Tilt: -20°" in shown_texts(user)
    assert "this changes no file" in shown_texts(user)


async def test_the_angles_stay_within_what_the_parts_allow(user, pages):
    page = await with_fork(user, pages)
    for marker, times, said in (("swing-more", 8, "Swing: 90°"), ("swing-less", 11, "Swing: 0°"),
                                ("tilt-more", 5, "Tilt: 50°"), ("tilt-less", 9, "Tilt: -20°"),
                                ("roll-more", 7, f"Roll: {ROLL_RANGE[1]}°"),
                                ("roll-less", 14, f"Roll: {ROLL_RANGE[0]}°")):
        await step(user, page, marker, times)
        assert said in shown_texts(user)
    assert (page.setup.swing_deg, page.setup.tilt_deg, page.setup.roll_deg) == (0, -20, -30)


async def test_the_sliders_do_the_same(user, pages):
    page = await example(user, pages)
    for marker, value in (("swing", 90), ("tilt", 40)):
        with user:
            user.find(kind=ui.slider, marker=marker).elements.pop().value = value
    await settled(page)
    await assert_drawn(user, page, 90, 40)


async def test_a_key_that_is_held_down_moves_a_slider_all_the_way(user, pages):
    """An answer from the server that comes late would put it back to where it was some presses ago."""
    await with_fork(user, pages)
    for marker in ("roll", "swing", "tilt"):
        moved = user.find(kind=ui.slider, marker=marker).trigger("update:model-value", 20)
        (slider,) = moved.elements
        assert slider.value == 20 and slider._to_dict().get("preserved_props") == ["model-value"]


async def test_another_roll_is_built_again(user, pages, builds):
    page = await with_fork(user, pages)
    builds.clear()
    await step(user, page, "roll-more", 3)
    assert builds[-1]["roll_deg"] == 15 and len(builds) <= 3
    await assert_drawn(user, page, 30, 10, roll=15)
    assert f"Another roll needs a new pocket.\n{WHICH_ROLL}" in shown_texts(user)


def food_side(utensil: Utensil, hand: str, roll: float, swing: float, tilt: float) -> np.ndarray:
    """Which way it faces in the hand frame: the utensil's own z, by where ``poses`` takes the utensil's corners."""
    shown = built(utensil, hand=hand, roll_deg=roll).shown("utensil").transform(poses(80, swing, tilt, hand)["pocket"])
    own, there = np.column_stack([vertices(utensil.solid), np.ones(utensil.solid.num_vert())]), vertices(shown)
    fit, *_ = np.linalg.lstsq(own, there)
    assert np.abs(own @ fit - there).max() < 1e-3 and np.linalg.det(fit[:3]) == pytest.approx(1, abs=1e-3)
    return fit[2]


@pytest.mark.parametrize("u, out_of_palm", [(HOLLOW, -1), (TURNED_OVER, 1)], ids=["spoon", "fork"])
@pytest.mark.parametrize("hand", ["right", "left"])
async def test_an_arrow_shows_the_food_side(hand, u, out_of_palm, user, pages):
    """Seen from the palm a spoon shows its back. Somebody who does not know why might "correct" the click."""
    save_utensil(u)
    page = await with_fork(user, pages)
    await choose(user, page, u.name)
    await choose_hand(user, page, hand)
    for angles in ({}, {"roll-more": 4, "swing-more": 6, "tilt-less": 3}):
        for marker, times in angles.items():
            await step(user, page, marker, times)
        setup = page.setup
        faces = food_side(setup.chosen, hand, setup.roll_deg, setup.swing_deg, setup.tilt_deg)
        seen = await on_hand(user, page)
        arrow, spoon = seen["food side"], seen["utensil"]
        along = arrow @ faces
        foot, point = arrow[along.argmin()], arrow[along.argmax()]
        assert np.ptp(along) == pytest.approx(np.linalg.norm(point - foot), abs=0.2) and np.ptp(along) > 30
        assert np.linalg.norm(arrow - point, axis=1).min() == 0 and (along > along.max() - 1).sum() == 1        # a tip
        assert np.linalg.norm(spoon - foot, axis=1).min() < 6.5                 # on the handle, 12 mm wide
        (label,) = (o for o in page.holder.view.scene.objects.values() if isinstance(o, ui.scene.text))
        beyond = in_hand_frame(page, label, [0, 0, 0]) - point
        assert label.args[0] == "Food side" and 0 < beyond @ faces < 15
    assert faces[2] * out_of_palm > 0
    (other,) = FOOD_SIDE.keys() - {u.kind}
    assert FOOD_SIDE[u.kind] in shown_texts(user) and FOOD_SIDE[other] not in shown_texts(user)


async def test_the_sentence_about_the_food_side_is_about_what_is_drawn(user, pages):
    """The example is a fork."""
    await example(user, pages)
    assert FOOD_SIDE["fork"] in shown_texts(user) and FOOD_SIDE["spoon"] not in shown_texts(user)


@pytest.mark.parametrize("u", [HOLLOW, TURNED_OVER], ids=["spoon", "fork"])
@pytest.mark.parametrize("hand", ["right", "left"])
async def test_the_arrow_is_not_hidden_behind_the_utensil(hand, u, user, pages):
    """Its words are always in front. Without the arrow they would seem to name a spoon's back, which is what is seen."""
    save_utensil(u)
    page = await with_fork(user, pages)
    await choose(user, page, u.name)
    await choose_hand(user, page, hand)
    view, setup = page.holder.view, page.setup
    frame, eye = view.hand_frame, view.scene.camera
    eyes = [(np.array([sign * eye.x, sign * eye.y, eye.z]) - [frame.x, frame.y, frame.z]) / frame.sx
            for sign in (1, -1)]                                                # as at first, and "Other side"
    for angles in ({}, {"swing-more": 6, "tilt-less": 3}):
        for marker, times in angles.items():
            await step(user, page, marker, times)
        at = poses(80, setup.swing_deg, setup.tilt_deg, hand)["pocket"]
        spoon = built(u, hand=hand).shown("utensil").transform(at)
        arrow = (await on_hand(user, page))["food side"]
        assert clash(m3.Manifold.hull_points(arrow), spoon) < 1                 # it does not come out at the back
        along = arrow @ food_side(setup.chosen, hand, 0, setup.swing_deg, setup.tilt_deg)
        for seen_from in eyes:
            free = [not spoon.ray_cast(at, seen_from)
                    for at in np.linspace(arrow[along.argmin()], arrow[along.argmax()], 20)]
            assert np.mean(free) > 0.6, (setup.swing_deg, setup.tilt_deg)


async def test_a_left_hand_sees_all_of_it_mirrored(user, pages):
    page = await with_fork(user, pages)
    right = page.holder.view.scene.camera.y
    await choose_hand(user, page, "left")
    await assert_drawn(user, page, 30, 10, hand="left")
    assert page.holder.view.scene.camera.y == pytest.approx(-right)             # and from the thumb's side as well
    await step(user, page, "swing-less", 3)
    await assert_drawn(user, page, 0, 10, hand="left")


async def test_the_clearances_are_read_again_for_each_build(user, pages):
    page = await with_fork(user, pages)
    save_fit(Fit(handle_mm=0.3))
    await step(user, page, "roll-more")
    assert page.holder.making.now.holder.fit == Fit(handle_mm=0.3)
    await assert_drawn(user, page, 30, 10, roll=5, fit=Fit(handle_mm=0.3))


# ---- the palm

async def test_after_the_utensil_the_page_asks_for_the_hand_and_then_for_the_palm(user, pages):
    page = await example(user, pages)
    await user.should_see("Load a 3D model of your fork or spoon")
    await choose(user, page, EXAMPLE)
    await user.should_see("Is it for your left or your right hand?")
    assert "This is an example" not in shown_texts(user)
    assert "a right hand with a palm 80 mm wide, until you" in shown_texts(user)
    await choose_hand(user, page, "left")
    await user.should_see("Measure your palm, and type its width")
    await user.should_see("without the thumb")
    assert "right hand" not in shown_texts(user) and "a palm 80 mm wide, until you" in shown_texts(user)
    await assert_drawn(user, page, 30, 10, hand="left")
    await fill(user, page, palm="92,5")
    assert "Measure your palm" not in shown_texts(user) and "until you" not in shown_texts(user)
    assert page.setup.palm_width_mm == 92.5
    await assert_drawn(user, page, 30, 10, hand="left", palm=92.5)


async def test_a_palm_without_a_hand_is_drawn_on_a_right_one_and_said_so(user, pages):
    page = await example(user, pages)
    await choose(user, page, EXAMPLE)
    await fill(user, page, palm="90")
    await assert_drawn(user, page, 30, 10, palm=90)
    assert "a right hand, until you choose yours" in shown_texts(user) and "80 mm wide" not in shown_texts(user)
    await user.should_see("Is it for your left or your right hand?")


@pytest.mark.parametrize("text, said", [
    ("800", "from 60 to 110 mm"), ("82mm", "“82mm” is not a number; type it in mm, for example 82.")])
async def test_a_palm_that_cannot_be_is_said_at_its_field(text, said, user, pages):
    page = await with_fork(user, pages, "90")
    await fill(user, page, palm=text)
    assert said in shown_texts(user) and page.setup.palm_width_mm is None
    await user.should_see("Measure your palm, and type its width")
    await assert_drawn(user, page, 30, 10)                                      # for the usual one, and it says so
    assert "a palm 80 mm wide" in shown_texts(user)
    await fill(user, page, palm="90")
    assert said not in shown_texts(user) and page.setup.palm_width_mm == 90


async def test_only_the_last_palm_counts(user, pages, hold):
    """Two widths are typed while the first holder is still being made."""
    page = await with_fork(user, pages, "70")
    building = hold("build_holder")
    pause_after(user, "palm", "80")
    await building.begun()
    pause_after(user, "palm", "90")
    leave(user)
    await until(lambda: page.setup.palm_width_mm == 90, "second width")
    assert page.holder.making.now is None and "Making the holder" in shown_texts(user)
    building.let_one_go()                                                       # the one for 80 is made now
    await building.begun(2)
    assert page.holder.making.now is None and "Making the holder" in shown_texts(user)
    building.go()
    await settled(page)
    assert page.holder.making.now.holder.palm_width_mm == 90 and "Making the holder" not in shown_texts(user)
    await assert_drawn(user, page, 30, 10, palm=90)


async def test_what_is_taken_back_while_it_is_made_needs_no_second_build(user, pages, hold):
    page = await with_fork(user, pages)
    before, building = page.holder.making.now, hold("build_holder")
    user.find(marker="roll-more").click()
    await building.begun()
    assert page.holder.making.now is None
    user.find(marker="roll-less").click()
    await until(lambda: page.holder.making.now is before, "holder as before")
    assert "Making the holder" not in shown_texts(user)
    building.go()
    await settled(page)
    assert page.holder.making.now is before and building.waiting == 1
    await assert_drawn(user, page, 30, 10)


# ---- the utensil and the holder take turns

async def test_a_model_in_work_is_seen_until_it_is_saved(user, pages, builds):
    page = await opened(user, pages)
    await settled(page)
    assert _buttons(user, MODEL) and HOLDER not in shown_texts(user)
    page = await measured(user, pages)
    builds.clear()
    await press(user, page, "Save utensil")
    await settled(page)
    assert HOLDER in shown_texts(user) and not _buttons(user, MODEL)
    assert [each["utensil"] for each in builds] == ["my spoon"]
    await assert_drawn(user, page, 30, 10, utensil=page.setup.ready)
    assert "This is an example" not in shown_texts(user)
    await press(user, page, "Show my 3D model")
    assert _buttons(user, MODEL) and HOLDER not in shown_texts(user)
    await press(user, page, "Show the holder")
    assert HOLDER in shown_texts(user)
    await press(user, page, "Show my 3D model")
    await fill(user, page, mouth_width="12")                                    # which is not saved yet
    assert _buttons(user, MODEL) and not _buttons(user, "Show the holder")
    assert page.holder.making.now is None
    await press(user, page, "Save utensil")
    await press(user, page, "Replace it")
    assert HOLDER in shown_texts(user) and page.holder.making.now.holder.utensil is page.setup.ready


async def test_the_example_stays_until_there_is_a_model(user, pages):
    await example(user, pages)
    assert HOLDER in shown_texts(user) and "This is an example" in shown_texts(user)


# ---- what cannot be made

def refuses(monkeypatch, sentence: str) -> None:
    def building(*_, **__):
        raise Refused(sentence)

    monkeypatch.setattr(work, "build_holder", building)


async def test_a_refusal_takes_the_place_of_the_holder(user, pages, monkeypatch):
    page = await with_fork(user, pages)
    real = work.build_holder
    refuses(monkeypatch, "The key cannot reach screw 3; choose another roll.")
    await step(user, page, "roll-more")
    assert "The key cannot reach screw 3; choose another roll." in shown_texts(user)
    await user.should_see("This holder cannot be made")
    assert (await on_hand(user, page)).keys() == {"hand"}
    monkeypatch.setattr(work, "build_holder", real)
    await step(user, page, "roll-more")
    assert "cannot reach screw 3" not in shown_texts(user)
    await assert_drawn(user, page, 30, 10, roll=10)


async def test_a_holder_that_the_clearances_did_not_allow_can_be_tried_again(user, pages, monkeypatch):
    """They are changed in a terminal, and the page does not hear of it."""
    page = await with_fork(user, pages)
    real = work.build_holder
    refuses(monkeypatch, "With these clearances the teeth do not hold; choose smaller ones.")
    await step(user, page, "roll-more")
    monkeypatch.setattr(work, "build_holder", real)
    save_fit(Fit(handle_mm=0.3))
    await press(user, page, "Try again")
    assert "With these clearances" not in shown_texts(user)
    await assert_drawn(user, page, 30, 10, roll=5, fit=Fit(handle_mm=0.3))


async def test_damaged_clearances_are_said_and_can_be_tried_again(user, pages, easyholdstrap_home):
    page = await with_fork(user, pages)
    (easyholdstrap_home / "fit.toml").write_text("handle_mm = 'wide'")
    await step(user, page, "roll-more")
    assert "correct it, or delete it" in shown_texts(user)
    (easyholdstrap_home / "fit.toml").unlink()
    await press(user, page, "Try again")
    assert "correct it, or delete it" not in shown_texts(user)
    await assert_drawn(user, page, 30, 10, roll=5)


async def test_an_error_in_easyholdstrap_itself_does_not_stop_the_page(user, pages, monkeypatch, capsys):
    page = await with_fork(user, pages)
    real = work.build_holder
    monkeypatch.setattr(work, "build_holder", lambda *_, **__: 1 / 0)
    await step(user, page, "roll-more")
    assert "Something went wrong in easyholdstrap itself" in shown_texts(user)
    monkeypatch.setattr(work, "build_holder", real)
    await press(user, page, "Try again")
    await assert_drawn(user, page, 30, 10, roll=5)


# ---- what is said about it

FORK_TOUCHES = "The fork can touch the thumb or the fingers here."
KEY_TOUCHES = "The key for screw 2 meets the thumb here: move the thumb aside."


def red(page) -> set[str]:
    """What is painted in the colour of what touches the hand. All else has its own colour."""
    painted = {name: thing.color for name, thing in page.holder.view.things.items()}
    assert all(colour in (TOUCHING, COLOURS[name.split()[0]]) for name, colour in painted.items())
    return {name for name, colour in painted.items() if colour == TOUCHING}


async def test_what_touches_the_hand_is_said_and_painted(user, pages):
    page = await with_fork(user, pages)
    assert "touch" not in shown_texts(user) and red(page) == set()
    await step(user, page, "swing-more", 6)
    await step(user, page, "tilt-less", 3)                                      # 90 and -20
    assert FORK_TOUCHES in shown_texts(user) and KEY_TOUCHES in shown_texts(user)
    assert red(page) == {"utensil", "screw 2"}                                  # the key is not drawn, but its screw is
    await step(user, page, "tilt-more", 3)
    assert "touch" not in shown_texts(user) and "meets the thumb" not in shown_texts(user) and red(page) == set()


async def test_only_the_last_angle_is_looked_at_for_touching(user, pages, hold):
    page = await with_fork(user, pages)
    feeling = hold("hand_touches")
    for marker, times in (("swing-more", 6), ("tilt-less", 3)):
        for _ in range(times):
            user.find(marker=marker).click()
    await feeling.begun()
    for _ in range(3):
        user.find(marker="tilt-more").click()
    feeling.go()
    await settled(page)
    assert feeling.waiting <= 2 and red(page) == set() and FORK_TOUCHES not in shown_texts(user)


async def test_a_holder_that_is_built_again_is_looked_at_again(user, pages):
    """At 20 and -20 the utensil touches the hand, whatever the roll."""
    page = await with_fork(user, pages)
    await step(user, page, "swing-less")
    await step(user, page, "tilt-less", 3)
    assert FORK_TOUCHES in shown_texts(user)
    await step(user, page, "roll-more")
    assert FORK_TOUCHES in shown_texts(user) and "utensil" in red(page)


async def test_both_heights_are_shown_with_their_limits(user, pages):
    page = await with_fork(user, pages)
    holder = page.holder.making.now.holder
    assert heights(holder) in shown_texts(user) and "at most 40 mm and 50 mm" in shown_texts(user)
    assert f"{holder.handle_height_mm:.1f} mm off your skin" in heights(holder)
    assert f"{holder.highest_mm:.1f} mm" in heights(holder) and "This holder is tall" not in shown_texts(user)


async def test_the_notes_of_the_holder_stay_with_it(user, pages, hold):
    """This spoon needs a wedge, and at a roll of -30 its holder is too tall."""
    save_utensil(Utensil("bent", "spoon", BENT.solid, BENT.length_mm))
    page = await with_fork(user, pages)
    await choose(user, page, "bent")
    assert "a small loose part" in shown_texts(user) and "This holder is tall" not in shown_texts(user)
    await step(user, page, "roll-less", 6)
    assert "This holder is tall" in shown_texts(user) and "a small loose part" in shown_texts(user)
    assert {"wedge"} <= page.holder.view.things.keys()
    await step(user, page, "swing-more", 2)
    assert "This holder is tall" in shown_texts(user)
    building = hold("build_holder")
    user.find(marker="roll-more").click()
    await building.begun()
    assert "This holder is tall" not in shown_texts(user) and "off your skin" not in shown_texts(user)
    building.go()
    await settled(page)
    await choose(user, page, EXAMPLE)
    assert "a small loose part" not in shown_texts(user) and "off your skin" in shown_texts(user)
