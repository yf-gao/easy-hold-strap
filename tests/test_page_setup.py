"""The page: a 3D model is loaded, clicked and measured, and the utensil is kept."""

from __future__ import annotations

import asyncio
import re
import socket
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import trimesh
from nicegui import ui

from easyholdstrap import cli
from easyholdstrap.errors import Refused
from easyholdstrap.page import app as page_app
from easyholdstrap.page import state, work
from easyholdstrap.page.loading_part import UPLOAD
from easyholdstrap.page.meshes import MESH_URL, mesh_folder, mesh_url
from easyholdstrap.page.view import UTENSIL
from easyholdstrap.reading import MAX_BYTES
from easyholdstrap.shapes import bounds
from easyholdstrap.sizing import Picks
from easyholdstrap.utensil import EXAMPLE, load_utensil, save_utensil, utensil_names
from helpers import FORK, bar
from page_user import (ASK_END, ASK_TIP, ASK_WAY, FORK_FILE, MOUTH, SPOON_FILE, SPOON_POINTS, WIDEST, YES, choose,
                       choose_again, click_all, click_on, drawn, example, fill, load, marks, measured,
                       open_list, opened, pages, pointer, press, send, settled, shown_texts, spoon_file,
                       told_to_browser, until, user)
from test_sizing import FORK_PICKS, SPOON_PICKS


# ---- the clicks

async def test_the_page_asks_for_one_thing_after_the_other(user, pages):
    await user.open("/")
    await user.should_see("Load a 3D model of your fork or spoon")
    page = pages[-1]
    await load(user, page, FORK_FILE, "fork.stl")
    for ask, point in zip((ASK_END, ASK_TIP), (FORK_PICKS.end, FORK_PICKS.tip)):
        await user.should_see(ask)
        await click_on(user, page, point)
    await user.should_see(ASK_WAY)
    await press(user, page, YES)
    await user.should_see("Measure the length")
    await user.should_see("not along the curve")
    assert np.array([page.setup.picks[name] for name in ("end", "tip")]) / page.setup.cleaned.per_file_unit == (
        pytest.approx(np.array([FORK_PICKS.end, FORK_PICKS.tip]), abs=0.01))
    assert page.setup.kind == "fork"                        # nobody was asked: it has tines
    await settled(page)
    assert marks(page) == {"end": "Handle's end", "tip": "Tip", "food": "Food side"}
    await press(user, page, "Start again")
    await user.should_see(ASK_END)
    assert page.setup.picks == {} and marks(page) == {}


async def test_the_points_are_those_of_a_model_that_lies_anyhow(user, pages):
    page = await opened(user, pages)
    await click_all(user, page)
    unit = page.setup.cleaned.per_file_unit
    for name, point in (("end", SPOON_POINTS.end), ("tip", SPOON_POINTS.tip)):
        assert np.array(page.setup.picks[name]) / unit == pytest.approx(np.array(point), abs=0.002)     # 0.05 mm
        middle = (await drawn(user, page, name)).mean(axis=0)
        assert np.linalg.norm(middle - point) < 0.01
    food = np.array(page.setup.picks["food"]) / unit        # the page's own point, on the utensil
    assert np.linalg.norm((await drawn(user, page, UTENSIL)) - food, axis=1).min() < 0.2


async def test_the_model_is_in_the_middle_of_the_view(user, pages):
    page = await opened(user, pages)
    seen = page.utensil.view.shown.to_view(await drawn(user, page, UTENSIL) * page.setup.cleaned.per_file_unit)
    low, high = seen.min(axis=0), seen.max(axis=0)
    assert (low + high) / 2 == pytest.approx(np.zeros(3), abs=1e-3)
    assert [*np.argsort(high - low)] == [1, 2, 0] and high[0] - low[0] == pytest.approx(2, abs=1e-3)


@pytest.mark.parametrize("width, height", [(872, 700), (838, 285), (500, 720)])
async def test_the_whole_length_is_seen_in_a_view_of_any_shape(width, height, user, pages):
    page = await opened(user, pages)
    await click_all(user, page)
    await fill(user, page, length="180")
    view = page.utensil.view
    with user:
        await view._resized(Mock(args={"width": width, "height": height}))      # as the browser says it
    at = np.array([view.scene.camera.x, view.scene.camera.y, view.scene.camera.z])
    ahead = -at / np.linalg.norm(at)
    right = np.cross(ahead, [0, 0, 1]) / np.linalg.norm(np.cross(ahead, [0, 0, 1]))
    spots = [view.shown.to_view(await drawn(user, page, UTENSIL) * page.setup.cleaned.per_file_unit) - at,
             np.array([mark.label_at for mark in view._marks.values()]) - at]
    px = height / 2 / np.tan(np.radians(35 / 2))                                # of what is one away from the eye
    across, up = (np.concatenate([px * (spot @ way) / (spot @ ahead) for spot in spots])
                  for way in (right, np.cross(right, ahead)))
    assert np.abs(across).max() < 0.48 * width and np.abs(up).max() < 0.48 * height
    assert np.abs(across).max() > 0.3 * width or np.linalg.norm(at) < 2.5       # nearer, an end toward the eye is huge


async def test_the_last_click_can_be_undone(user, pages):
    page = await opened(user, pages)
    await click_on(user, page, SPOON_POINTS.end)
    await click_on(user, page, SPOON_POINTS.tip)
    await press(user, page, "Undo last click")
    await user.should_see(ASK_TIP)
    assert marks(page) == {"end": "Handle's end"}
    (undo,) = user.find(kind=ui.button, content="Undo last click").elements
    assert undo.enabled
    await press(user, page, "Undo last click")
    assert marks(page) == {} and not undo.enabled


async def test_a_shaking_or_slow_hand_still_clicks(user, pages):
    page = await opened(user, pages)
    await click_on(user, page, SPOON_POINTS.end, moved_px=12)
    assert [*page.setup.picks] == ["end"]
    await click_on(user, page, SPOON_POINTS.tip, held_ms=9_000)
    assert [*page.setup.picks] == ["end", "tip", "food"]    # the third one is the page's own


async def test_the_point_is_the_one_that_was_pressed(user, pages):
    """The view turns a little with a hand that shakes, so by the release another point can lie under the pointer."""
    page = await opened(user, pages)
    await click_on(user, page, SPOON_POINTS.end, moved_px=8, released_on=None)
    assert [*page.setup.picks] == ["end"]
    await click_on(user, page, None, moved_px=8, released_on=SPOON_POINTS.tip)        # or at least the other one
    assert [*page.setup.picks][:2] == ["end", "tip"]


async def test_turning_the_view_is_no_click(user, pages):
    page = await opened(user, pages)
    await click_on(user, page, SPOON_POINTS.end, moved_px=40)
    assert page.setup.picks == {}
    await user.should_see(ASK_END)


async def test_a_click_that_comes_twice_counts_once(user, pages):
    page = await opened(user, pages)
    await click_on(user, page, SPOON_POINTS.end)
    await click_on(user, page, SPOON_POINTS.tip, after_ms=300)
    assert [*page.setup.picks] == ["end"]
    await click_on(user, page, SPOON_POINTS.tip, after_ms=900)
    assert [*page.setup.picks][:2] == ["end", "tip"]


async def test_a_press_on_the_model_before_is_no_click_on_the_new_one(user, pages):
    page = await opened(user, pages)
    pointer(user, page, "mousedown", SPOON_POINTS.end, (500, 300), 0)
    await load(user, page, FORK_FILE, "fork.stl")
    pointer(user, page, "click", FORK_PICKS.end, (500, 300), 3000)
    await settled(page)
    assert page.setup.picks == {}
    await click_on(user, page, FORK_PICKS.end)
    assert [*page.setup.picks] == ["end"]


async def test_a_click_beside_the_utensil_is_said(user, pages):
    page = await opened(user, pages)
    await click_on(user, page, None)
    await user.should_see("beside the utensil")
    await click_on(user, page, SPOON_POINTS.end)
    assert "beside the utensil" not in shown_texts(user)


async def test_the_same_end_is_not_taken_for_the_tip(user, pages):
    page = await opened(user, pages)
    await click_on(user, page, SPOON_POINTS.end)
    await click_on(user, page, SPOON_POINTS.end)
    await user.should_see("click the tip, at the utensil's other end")
    await user.should_see(ASK_TIP)


async def test_clicks_after_the_third_change_nothing(user, pages):
    page = await opened(user, pages)
    await click_all(user, page)
    before = dict(page.setup.picks)
    await click_on(user, page, SPOON_POINTS.end)
    await click_on(user, page, None)
    assert page.setup.picks == before and "beside the utensil" not in shown_texts(user)


@pytest.mark.parametrize("food, side", [((155, 0, -22), 1), ((80, 0, -4.8), -1)], ids=["hollow", "back"])
async def test_an_arrow_stands_on_the_food_side_that_was_taken(food, side, user, pages):
    data, points = spoon_file(Picks(SPOON_PICKS.end, SPOON_PICKS.tip, food))
    page = await opened(user, pages, data)
    await click_all(user, page, points)
    arrow = await drawn(user, page, "food") - points.food
    out = np.subtract(spoon_file(Picks((0, 0, 1), (0, 0, 0), (0, 0, 0)))[1].end,
                      spoon_file(Picks((0, 0, 0), (0, 0, 0), (0, 0, 0)))[1].end)            # the spoon's z, in inches
    along = arrow @ (side * out / np.linalg.norm(out)) * 25.4
    assert along.max() > 20 and along.min() > -3


async def test_the_view_turns_by_buttons(user, pages):
    page = await opened(user, pages)

    def now():
        camera = page.utensil.view.scene.camera
        return np.array([camera.x, camera.y, camera.z])

    before = now()
    await press(user, page, "Other side")
    await until(lambda: now() == pytest.approx(before * [-1, -1, 1], abs=1e-6), "view of the other side")
    await press(user, page, "Whole view")
    await until(lambda: now() == pytest.approx(before, abs=1e-6), "view as at first")
    for _ in range(9):
        user.find(marker="turn-up").click()
        await asyncio.sleep(0.02)
    assert np.linalg.norm(now()) == pytest.approx(np.linalg.norm(before)) and np.hypot(*now()[:2]) > 0.3


# ---- the file

async def test_what_the_reader_changed_stays_in_sight(user, pages):
    speck = trimesh.creation.box((0.03, 0.03, 0.03)).apply_translation((3, 0, 0))
    page = await opened(user, pages, spoon_file(SPOON_PICKS, speck)[0])
    note = "Small loose pieces beside the utensil were left out"
    await user.should_see(note)
    await user.should_see("no stand")                                           # look at the model yourself
    await click_all(user, page)
    await fill(user, page, length="180")
    assert note in shown_texts(user)


async def test_the_same_file_can_be_chosen_again(user):
    """The browser would not send it as long as the uploader has it in its list. Only that one goes: another one may be
    on its way.
    """
    await user.open("/")
    (upload,) = user.find(kind=ui.upload, marker=UPLOAD).elements
    done = {listener.type: listener.js_handler for listener in upload._event_listeners.values() if listener.js_handler}
    assert "removeUploadedFiles()" in done["uploaded"] and "removeQueuedFiles()" in done["failed"]


async def test_after_the_clicks_the_length_can_be_typed_at_once(user, pages, told_to_browser):
    page = await opened(user, pages)
    await click_all(user, page)
    assert ("length", "focus") in told_to_browser


async def test_a_refused_file_leaves_the_earlier_model(user, pages):
    page = await opened(user, pages)
    await click_on(user, page, SPOON_POINTS.end)
    before = page.setup.cleaned
    await send(user, b"solid nothing", "broken.stl")
    await user.should_see("There is no 3D model in broken.stl", retries=50)
    assert page.setup.cleaned is before and [*page.setup.picks] == ["end"]
    await user.should_see(ASK_TIP)
    await load(user, page, FORK_FILE, "fork.stl")
    assert "broken.stl" not in shown_texts(user) and page.setup.picks == {}


async def test_a_file_that_breaks_the_reader_is_said_too(user, pages, monkeypatch):
    def broken(path):
        raise RuntimeError("no such luck")

    await user.open("/")
    monkeypatch.setattr(work, "read_utensil", broken)
    await send(user, SPOON_FILE, "scan.stl")
    await user.should_see("no such luck", retries=50)


async def test_a_file_that_is_read_too_late_is_dropped(user, pages, monkeypatch):
    held, real = threading.Event(), work.read_utensil

    def slowly(path):
        read = real(path)
        if path.name == "first.stl":
            held.wait(30)
        return read

    monkeypatch.setattr(work, "read_utensil", slowly)
    await user.open("/")
    page = pages[-1]
    await send(user, SPOON_FILE, "first.stl")
    await user.should_see("Reading the 3D model")
    await user.should_see("some seconds. For a very large model it can take a minute or more")
    await load(user, page, FORK_FILE, "second.stl")
    second = page.setup.cleaned
    held.set()
    await until(lambda: page.works.settled, "end of the first file")
    await asyncio.sleep(0.2)
    assert page.setup.cleaned is second


async def test_the_uploaded_file_is_not_kept(user, pages, tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    page = await opened(user, pages)
    await settled(page)
    assert not [path for path in tmp_path.rglob("*") if "scan" in path.name]


async def test_a_file_of_another_kind_is_refused(user, pages):
    await user.open("/")
    await send(user, b"%PDF", "manual.pdf")
    await user.should_see("manual.pdf is no .stl, .obj or .glb file", retries=50)


async def test_an_upload_that_is_too_large_never_fills_the_memory(user):
    """The second one does not announce its size. It ends a little above the limit, in case nobody stops it."""
    await user.open("/")
    (element,) = user.find(kind=ui.upload, marker=UPLOAD).elements
    url, limit, sent = element.props["url"], MAX_BYTES + 2_000_000, 0

    async def much():
        nonlocal sent
        while sent < limit + (20 << 20):
            sent += 1 << 20
            yield bytes(1 << 20)

    told = await user.http_client.post(url, content=b"x", headers={"content-length": str(limit + 1)})
    assert told.status_code == 413
    kind = {"content-type": "multipart/form-data; boundary=x"}
    assert (await user.http_client.post(url, content=much(), headers=kind)).status_code == 413
    assert sent <= limit + (2 << 20)


# ---- the sizes

async def test_the_length_brings_the_two_marks(user, pages):
    page = await opened(user, pages)
    await click_all(user, page)
    await fill(user, page, length="180")
    assert {marks(page)["widest"], marks(page)["mouth"]} == {WIDEST, MOUTH}
    assert WIDEST in shown_texts(user) and MOUTH in shown_texts(user)                 # above their fields as well
    await user.should_see("across the handle")
    end = np.array(SPOON_POINTS.end)
    for name, away in (("widest", 5), ("mouth", 50)):
        corners = await drawn(user, page, name)
        assert np.linalg.norm(corners.mean(axis=0) - end) * 25.4 * 180 / 181.4 == pytest.approx(away, abs=1)
        assert np.ptp(corners, axis=0).max() * 25.4 > 12                        # it goes round the handle


async def test_another_length_moves_the_marks_and_keeps_what_was_measured(user, pages):
    page = await measured(user, pages)
    await fill(user, page, length="200")
    assert page.setup.widest == (17, 2.4) and page.setup.mouth == (13, 2.4)
    assert marks(page)["mouth"] == MOUTH and len(page.setup.picks) == 3


@pytest.mark.parametrize("marker, text, said", [
    ("length", "18", "easyholdstrap takes utensils from 100 to 300 mm"),
    ("length", "18 cm", "“18 cm” is not a number; type it in mm, for example 180."),
    ("length", "nan", "is not a number"), ("widest_width", "17mm", "for example 17 or 2.4."),
    ("widest_width", "25", "the pocket takes 7 to 20 mm"), ("mouth_thickness", "13.5", "give the width first")])
async def test_a_size_that_cannot_be_is_said_and_asked_for_again(marker, text, said, user, pages):
    page = await measured(user, pages)
    assert page.setup.missing() == ["hand", "palm"]
    await fill(user, page, **{marker: text})
    assert said in shown_texts(user) and page.setup.missing()[0] == marker.split("_")[0]
    await fill(user, page, name="another name")
    assert said in shown_texts(user)                                            # until that size is typed again
    good = {"length": "180", "widest_width": "17", "mouth_thickness": "2.4"}[marker]
    await fill(user, page, **{marker: good})
    assert said not in shown_texts(user) and page.setup.missing() == ["hand", "palm"]


async def test_a_poor_copy_is_said_before_it_is_saved(user, pages):
    page = await measured(user, pages, widest_thickness="4.5")
    assert "poor copy" in shown_texts(user)
    await fill(user, page, widest_thickness="2.4")
    assert "poor copy" not in shown_texts(user)


async def test_a_utensil_that_no_pocket_can_hold_is_said_before_it_is_saved(user, pages, monkeypatch):
    def refuse(utensil, real, fit):
        raise Refused("The 3D model is 5.3 mm thick at 9 mm from the handle's end.")

    monkeypatch.setattr(state, "check_pocket", refuse)
    page = await measured(user, pages)
    assert "5.3 mm thick" in shown_texts(user)
    await press(user, page, "Save utensil")
    assert utensil_names() == []


async def test_a_wrong_order_can_be_swapped(user, pages):
    page = await opened(user, pages)
    await click_all(user, page, Picks(SPOON_POINTS.tip, SPOON_POINTS.end, SPOON_POINTS.food))
    assert "near the first point" not in shown_texts(user)
    await fill(user, page, length="180")
    await user.should_see("near the first point")
    assert "--as-clicked" not in shown_texts(user) and "widest" not in marks(page)
    await press(user, page, "Swap end and tip")
    await settled(page)
    assert marks(page)["widest"] == WIDEST and "near the first point" not in shown_texts(user)
    assert np.array(page.setup.picks["end"]) / page.setup.cleaned.per_file_unit == (
        pytest.approx(np.array(SPOON_POINTS.end), abs=0.002))


async def test_an_order_that_looks_wrong_can_be_right(user, pages):
    page = await opened(user, pages)
    await click_all(user, page, Picks(SPOON_POINTS.tip, SPOON_POINTS.end, SPOON_POINTS.food))
    await fill(user, page, length="180")
    await press(user, page, "The order is right")
    await settled(page)
    assert page.setup.as_clicked and "mouth" in marks(page) and "near the first point" not in shown_texts(user)


# ---- keeping it

async def test_a_saved_utensil_can_be_chosen_later(user, pages):
    page = await measured(user, pages)
    await press(user, page, "Save utensil")
    await until(lambda: utensil_names() == ["my spoon"], "utensil in its folder")
    await user.should_see("From now on you find it in the list")
    await fill(user, page, name="my other spoon")
    assert "“my spoon” is saved" not in shown_texts(user)                       # for this one is not
    saved = load_utensil("my spoon")
    assert (saved.kind, saved.length_mm) == ("spoon", 180)
    assert "my spoon" in page.utensil.choice.options
    await user.open("/")
    later = pages[-1]
    assert [*later.utensil.choice.options] == ["", EXAMPLE, "my spoon"]
    with user:
        later.utensil.choice.value = "my spoon"
    await until(lambda: later.setup.chosen is not None, "chosen utensil")
    assert later.setup.missing() == ["hand", "palm"] and later.setup.ready.name == "my spoon"
    await user.should_see("Is it for your left or your right hand?")
    assert "Real size" not in shown_texts(user)                                 # nothing of it is asked for
    with user:
        later.utensil.choice.value = EXAMPLE
    await until(lambda: later.setup.chosen.name == EXAMPLE, "example fork")
    with user:
        later.utensil.choice.value = ""
    await user.should_see("Load a 3D model")
    assert later.setup.chosen is None


async def test_the_model_in_work_comes_back_after_a_look_at_another_utensil(user, pages):
    page = await opened(user, pages)
    await click_on(user, page, SPOON_POINTS.end)
    with user:
        page.utensil.choice.value = EXAMPLE
    await until(lambda: page.setup.chosen is not None, "chosen utensil")
    await settled(page)
    await user.should_not_see("Undo last click")                                # the holder has taken its place
    with user:
        page.utensil.choice.value = ""
    await until(lambda: page.setup.chosen is None and marks(page), "model in work")
    await user.should_see(ASK_TIP)


async def test_the_list_shows_what_was_saved_elsewhere(user, pages):
    page = await example(user, pages)
    save_utensil(replace(FORK, name="from another window"))
    assert "from another window" in await open_list(user, page)
    await choose(user, page, "from another window")
    assert page.setup.chosen.name == "from another window"


async def test_a_name_keeps_its_place_in_the_list(user, pages, easyholdstrap_home):
    """The browser sends the number of the line that was chosen, and may still show the list as it was before."""
    for name in ("middle", "zeta"):
        save_utensil(replace(FORK, name=name))
    page = await example(user, pages)
    before = [*page.utensil.choice.options]
    save_utensil(replace(FORK, name="alpha"))
    (easyholdstrap_home / "utensils" / "middle").rename(easyholdstrap_home / "utensils" / "moved")
    now = await open_list(user, page)
    assert [*page.utensil.choice.options] == [*before, "alpha", "moved"] and "middle (gone)" in now
    save_utensil(replace(FORK, name="middle"))
    assert "middle" in await open_list(user, page)


async def test_what_was_said_about_a_choice_goes_when_the_list_is_opened(user, pages, easyholdstrap_home):
    save_utensil(replace(FORK, name="my fork"))
    page = await example(user, pages)
    (easyholdstrap_home / "utensils" / "my fork").rename(easyholdstrap_home / "elsewhere")
    await choose(user, page, "my fork")
    assert "no utensil named" in shown_texts(user)
    await open_list(user, page)
    assert "no utensil named" not in shown_texts(user)


async def test_a_name_that_is_chosen_again_is_read_again(user, pages):
    """Another window may have replaced it. If not, the page stays as it is, and makes no other holder."""
    save_utensil(replace(FORK, name="my fork"))
    page = await example(user, pages)
    await choose(user, page, "my fork")
    first, made = page.setup.chosen, page.holder.making.now
    await choose_again(user, page)
    assert page.setup.chosen is first and page.holder.making.now is made
    save_utensil(replace(bar(12, 3), name="my fork"), replace=True)
    await choose_again(user, page)
    assert page.setup.chosen.length_mm == 170 and page.holder.making.now.holder.utensil is page.setup.chosen


async def test_a_list_that_is_only_looked_at_changes_nothing(user, pages):
    page = await measured(user, pages)
    await choose_again(user, page)
    assert page.setup.chosen is None and page.setup.has_model and page.setup.missing() == ["hand", "palm"]


async def test_a_refused_choice_is_still_said_when_the_list_has_closed(user, pages, easyholdstrap_home):
    for name in ("my fork", "old"):
        save_utensil(replace(FORK, name=name))
    (easyholdstrap_home / "utensils" / "old" / "utensil.stl").write_bytes(b"")
    page = await example(user, pages)
    await choose(user, page, "my fork")
    await choose(user, page, "old")
    user.find(ui.select).trigger("popup-hide")
    await settled(page)
    assert page.setup.chosen.name == page.utensil.choice.value == "my fork" and "are damaged" in shown_texts(user)


async def test_a_damaged_utensil_is_said_and_not_chosen(user, pages, easyholdstrap_home):
    save_utensil(type(FORK)("old", "fork", FORK.solid, FORK.length_mm))
    (easyholdstrap_home / "utensils" / "old" / "utensil.stl").write_bytes(b"")
    await user.open("/")
    with user:
        pages[-1].utensil.choice.value = "old"
    await user.should_see("add the utensil again", retries=50)
    assert "--replace" not in shown_texts(user)
    assert pages[-1].setup.chosen is None and pages[-1].utensil.choice.value == ""


async def test_a_damaged_utensil_does_not_disturb_the_model_in_work(user, pages, easyholdstrap_home):
    """The look at the last click is still running when the damaged one is chosen."""
    save_utensil(type(FORK)("old", "fork", FORK.solid, FORK.length_mm))
    (easyholdstrap_home / "utensils" / "old" / "utensil.stl").write_bytes(b"")
    page = await opened(user, pages)
    await click_on(user, page, SPOON_POINTS.end)
    await click_on(user, page, SPOON_POINTS.tip)
    late = asyncio.create_task(page.utensil._picked(tuple(np.multiply(SPOON_POINTS.food,
                                                                      page.setup.cleaned.per_file_unit))))
    await asyncio.sleep(0)
    with user:
        page.utensil.choice.value = "old"
    await late
    await settled(page)
    assert [*marks(page)] == ["end", "tip", "food"] and "add the utensil again" in shown_texts(user)


async def test_a_model_that_was_loaded_meanwhile_is_not_replaced_by_an_earlier_choice(user, pages, monkeypatch):
    page = await opened(user, pages)
    held, real = threading.Event(), work.example_fork

    def slowly():
        held.wait(20)
        return real()

    monkeypatch.setattr(work, "example_fork", slowly)
    with user:
        page.utensil.choice.value = EXAMPLE
    await send(user, FORK_FILE, "fork.stl")
    await until(lambda: "fork.stl is loaded" in shown_texts(user), "second model")
    held.set()
    await settled(page)
    assert page.setup.chosen is None and page.utensil.choice.value == ""


@pytest.mark.parametrize("answer, kind", [("Replace it", "spoon"), ("Keep the old one", "fork")])
async def test_a_taken_name_is_asked_about_first(answer, kind, user, pages):
    save_utensil(type(FORK)("my spoon", "fork", FORK.solid, FORK.length_mm))
    page = await measured(user, pages)
    await press(user, page, "Save utensil")
    await user.should_see("Replace it?")
    await settled(page)
    assert load_utensil("my spoon").kind == "fork"
    await press(user, page, answer)
    assert load_utensil("my spoon").kind == kind and "Replace it?" not in shown_texts(user)


@pytest.mark.parametrize("name, said", [("", "Give the utensil a name first"), ("a/b", "cannot be named"),
                                        ("example-fork", "comes with easyholdstrap")])
async def test_a_name_that_cannot_be_is_said_before_the_work(name, said, user, pages, monkeypatch):
    page = await measured(user, pages, name=name)
    monkeypatch.setattr(work, "save_utensil", lambda *_: pytest.fail("not with this name"))
    await press(user, page, "Save utensil")
    await settled(page)
    assert said in shown_texts(user)


async def test_saving_too_early_says_what_is_missing(user, pages):
    page = await opened(user, pages)
    await fill(user, page, name="my spoon")
    await press(user, page, "Save utensil")
    await settled(page)
    assert f"still missing. {ASK_END}" in shown_texts(user) and utensil_names() == []


async def test_a_folder_that_cannot_be_read_does_not_stop_the_page(user, pages, easyholdstrap_home):
    (easyholdstrap_home / "utensils").write_text("no folder")
    await user.open("/")
    await user.should_see("name another folder in EASYHOLDSTRAP_HOME")
    assert [*pages[-1].utensil.choice.options] == ["", EXAMPLE]


# ---- the program round it

async def test_two_open_pages_do_not_disturb_each_other(user, pages, create_user):
    one, other = create_user(), create_user()
    await one.open("/")
    await other.open("/")
    await load(one, pages[0])
    await click_on(one, pages[0], SPOON_POINTS.end)
    assert pages[1].setup.cleaned is None and pages[1].setup.picks == {}
    await other.should_see("Load a 3D model")


async def test_the_page_names_nothing_from_the_internet(user, pages):
    """Follows the page itself and its style sheets, and the drawings. What its scripts fetch only a browser shows."""
    page = await measured(user, pages)
    link = re.compile(r"""(?:(?:src|href)\s*=\s*|url\(\s*|@import\s+|\bfrom\s*|\bimport\s*\(?\s*|"[^"\s]+"\s*:\s*)"""
                      r"""["']?((?:\w+:)?/[^"'\s)>]+)""")
    home = "http://test/"
    todo, seen = [home, *(f"http://test{thing.args[0]}" for thing in page.utensil.view.scene.objects.values()
                                    if str(thing.args[0]).endswith(".stl"))], set()
    while todo:
        address = todo.pop()
        assert address.startswith(home), address
        if address in seen or "/client/" in address or address.endswith("/") and address != home:   # a scripts' folder
            continue
        seen.add(address)
        answer = await user.http_client.get(address)
        assert answer.status_code == 200, address
        if re.search("html|css", answer.headers.get("content-type", "")):
            todo += [str(answer.url.join(found)) for found in link.findall(answer.text)]
    assert any(address.endswith("fonts.css") for address in seen) and any(MESH_URL in address for address in seen)
    assert any("three" in address or "scene" in address for address in seen), seen


def test_the_page_is_for_this_computer_only(monkeypatch):
    asked = {}
    monkeypatch.setattr(page_app, "app", Mock())
    monkeypatch.setattr(page_app.ui, "run", lambda root, **how: asked.update(how))
    page_app.run()
    assert (asked["host"], asked["port"], asked["show"], asked["reload"]) == ("127.0.0.1", 8081, True, False)


def test_a_second_start_says_where_the_page_is(monkeypatch):
    monkeypatch.setattr(page_app.ui, "run", lambda *_, **__: pytest.fail("there is another program"))
    with socket.create_server(("127.0.0.1", 0)) as other:
        monkeypatch.setattr(page_app, "PORT", other.getsockname()[1])
        with pytest.raises(Refused, match=f"http://127.0.0.1:{page_app.PORT}"):
            page_app.run()


def test_ctrl_c_is_no_error(monkeypatch):
    monkeypatch.setattr(page_app, "app", Mock())
    monkeypatch.setattr(page_app.ui, "run", Mock(side_effect=KeyboardInterrupt))
    page_app.run()


def test_easyholdstrap_alone_opens_the_page(monkeypatch):
    started = []
    monkeypatch.setattr(page_app, "run", lambda: started.append(True))
    assert cli.main([]) == 0 and started == [True]


async def test_the_meshes_go_away_with_the_program(user, pages):
    await opened(user, pages)
    folder = mesh_folder()
    assert [*folder.glob("*.stl")]
    await page_app.app.stop()
    assert not folder.exists()


def test_a_mesh_is_kept_once_under_the_name_of_its_content():
    same, other = mesh_url(FORK.solid), mesh_url(FORK.solid.translate([1, 0, 0]))
    assert mesh_url(FORK.solid) == same != other and same.startswith(f"{MESH_URL}/")
    kept = trimesh.load_mesh(mesh_folder() / same.rsplit("/")[-1])
    assert kept.bounds.ravel() == pytest.approx(bounds(FORK.solid), abs=1e-3)


def test_a_mesh_is_there_whole_or_not_at_all(monkeypatch):
    """Another page can want the same one while it is being written. Its browser would get half of it."""
    found, real = [], Path.write_bytes

    def writing(self, content: bytes) -> None:
        real(self, content[:len(content) // 2])
        found.extend(mesh_folder().glob("*.stl"))
        real(self, content)

    monkeypatch.setattr(Path, "write_bytes", writing)
    file = mesh_folder() / mesh_url(FORK.solid.translate([0, 0, 1])).rsplit("/")[-1]
    assert file not in found and len(trimesh.load_mesh(file).faces) == FORK.solid.num_tri()
