"""The page: three files to print, and each is made from what stands on the page and has been looked at."""

from __future__ import annotations

import asyncio
import errno
import io
import re
import shutil
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from nicegui import ui

from easyholdstrap import cli
from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit, save_fit
from easyholdstrap.output import safe_name
from easyholdstrap.page import files_part, work
from easyholdstrap.page.guide_page import GUIDE_URL
from easyholdstrap.page.pressing import COUNTS_EVERY_PRESS
from easyholdstrap.readme import GUIDE, WARNINGS
from easyholdstrap.shapes import vertices
from easyholdstrap.utensil import EXAMPLE, load_utensil, save_utensil
from helpers import BENT, bar
from page_user import (SPOON_FILE, SPOON_POINTS, choose, choose_again, choose_hand, example, fill, hold, leave,
                       measured, pages, pause_after, press, settled, shown_texts, step, tap, told_to_browser, until,
                       user, with_fork)

PIECES, POCKET, HOLDER = "1. Test pieces", "2. Pocket only", "3. Whole holder"


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """No test waits for the time in which a button does not take a second press."""
    monkeypatch.setattr(files_part, "_AT_LEAST_S", 0)


@pytest.fixture
def given(user, monkeypatch) -> list[tuple[str, bytes]]:
    """The files that the browser was given, by their names."""
    files = []
    monkeypatch.setattr(files_part.ui.download, "content", lambda content, name, *_: files.append((name, content)))
    return files


def enabled(user, text: str) -> bool:
    (button,) = user.find(kind=ui.button, content=text).elements
    return button.enabled


def unpacked(content: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(content)) as files:
        return {name: files.read(name) for name in files.namelist()}


def readme(content: bytes) -> str:
    """Its README.txt without the line breaks."""
    return " ".join(unpacked(content)["README.txt"].decode().split())


def written(tmp_path, *command: str) -> dict[str, bytes]:
    """What this command writes."""
    assert cli.main([*command, "--out", str(tmp_path / command[0])]) == 0
    return {file.name: file.read_bytes() for file in (tmp_path / command[0]).iterdir()}


async def saved(user, pages):
    """The page with the spoon in work, which was saved as "my spoon", and a hand for it."""
    page = await measured(user, pages)
    await press(user, page, "Save utensil")
    await choose_hand(user, page, "right")
    await fill(user, page, palm="80")
    return page


# ---- what is in them

async def test_the_three_files_are_what_the_commands_write(user, pages, given, tmp_path):
    page = await with_fork(user, pages, "85", "left")
    await step(user, page, "roll-more", 2)
    for button in (PIECES, POCKET, HOLDER):
        await press(user, page, button)
    assert [name for name, _ in given] == ["easyholdstrap-test-pieces.zip",
                                           "easyholdstrap-pocket-example-fork-left-roll-10.zip",
                                           "easyholdstrap-holder-example-fork-left-roll-10.zip"]
    how = "--utensil", EXAMPLE, "--palm-width", "85", "--hand", "left", "--roll", "10"
    for (_, content), command in zip(given, (["test-pieces"], ["pocket", *how], ["holder", *how])):
        assert unpacked(content) == written(tmp_path, *command)


async def test_the_files_of_a_utensil_that_was_just_saved_are_those_of_the_command(user, pages, given, tmp_path):
    page = await measured(user, pages)
    await press(user, page, "Save utensil")
    await settled(page)
    await choose_hand(user, page, "right")
    await fill(user, page, palm="80")
    await press(user, page, POCKET)
    (name, content), = given
    assert name == f"easyholdstrap-pocket-{safe_name('my spoon')}-right-roll-0.zip" and " " not in name
    assert unpacked(content) == written(tmp_path, "pocket", "--utensil", "my spoon", "--palm-width", "80", "--hand",
                                        "right")


async def test_two_pockets_of_one_utensil_can_be_told_apart(user, pages, given):
    """They lie side by side among the downloads. A minus sign there would look like one of the dashes."""
    page = await with_fork(user, pages, hand="right")
    for hand, turn, times in (("right", "roll-more", 4), ("right", "roll-less", 8), ("left", "roll-less", 0)):
        await choose_hand(user, page, hand)
        await step(user, page, turn, times)
        await press(user, page, POCKET)
    assert [name.removeprefix("easyholdstrap-pocket-example-fork-") for name, _ in given] == [
        "right-roll-20.zip", "right-roll-minus-20.zip", "left-roll-minus-20.zip"]


def test_what_is_saved_goes_on_as_its_files_have_it():
    """The command reads it from there. The numbers in the files are rounded, and the parts' files would show that."""
    kept, read, before = (vertices(utensil.solid) for utensil in (
        work.keep(BENT, may_replace=False), load_utensil(BENT.name), BENT))
    assert np.array_equal(kept, read) and not np.array_equal(kept, before)


async def test_the_browser_gets_the_file(user, pages):
    page = await example(user, pages)
    tap(user, PIECES)
    answer = await user.download.next(timeout=10)
    assert {"README.txt", "screw.stl", "key.stl"} < unpacked(answer.content).keys()
    await settled(page)


# ---- when there is one

async def test_the_test_pieces_need_nothing(user, pages, given):
    page = await example(user, pages)
    assert enabled(user, PIECES) and not enabled(user, POCKET) and not enabled(user, HOLDER)
    assert "wait until your fork or spoon is saved" in shown_texts(user)
    await press(user, page, PIECES)
    assert [name for name, _ in given] == ["easyholdstrap-test-pieces.zip"]
    await choose(user, page, EXAMPLE)
    assert "wait until you have chosen the hand, and typed the width of your palm" in shown_texts(user)
    assert not enabled(user, POCKET) and not enabled(user, HOLDER)
    await choose_hand(user, page, "left")
    assert "wait for the width of your palm" in shown_texts(user)
    assert not enabled(user, POCKET) and not enabled(user, HOLDER)
    await fill(user, page, palm="80")
    assert enabled(user, POCKET) and enabled(user, HOLDER)
    assert "For “example-fork”: left hand, palm 80 mm, roll 0°." in shown_texts(user)


async def test_no_file_comes_for_a_hand_that_nobody_chose(user, pages, given):
    """The preview shows a right hand, and somebody may overlook the question."""
    page = await example(user, pages)
    await choose(user, page, EXAMPLE)
    await fill(user, page, palm="80")
    await user.should_see("Is it for your left or your right hand?")
    assert "wait until you have chosen the left or the right hand" in shown_texts(user)
    assert not enabled(user, POCKET) and not enabled(user, HOLDER) and page.holder.making.for_files is None
    assert page.holder.making.now.holder.hand == "right"                        # it is ready, and seen
    await choose_hand(user, page, "right")
    await user.should_see("Make the test pieces first")
    assert enabled(user, POCKET) and enabled(user, HOLDER)


async def test_what_touches_the_hand_does_not_stop_the_files(user, pages):
    page = await with_fork(user, pages)
    await step(user, page, "swing-more", 6)
    await step(user, page, "tilt-less", 3)
    assert "can touch the thumb" in shown_texts(user) and enabled(user, POCKET) and enabled(user, HOLDER)


async def test_a_refusal_leaves_only_the_test_pieces(user, pages, given, monkeypatch):
    page = await with_fork(user, pages)

    def refuses(*_, **__):
        raise Refused("The key cannot reach screw 3; choose another roll.")

    monkeypatch.setattr(work, "build_holder", refuses)
    await step(user, page, "roll-more")
    assert "choose another roll" in shown_texts(user) and "no holder to print" in shown_texts(user)
    assert enabled(user, PIECES) and not enabled(user, POCKET) and not enabled(user, HOLDER)
    await press(user, page, PIECES)
    assert len(given) == 1


async def test_a_file_is_only_made_from_the_last_holder(user, pages, given, hold):
    page = await with_fork(user, pages, "70")
    building = hold("build_holder")
    pause_after(user, "palm", "80")
    await building.begun()
    pause_after(user, "palm", "90")
    leave(user)
    for go_on in (building.let_one_go, building.go):
        await until(lambda: "being made" in shown_texts(user), "sign that it works")
        assert enabled(user, PIECES) and not enabled(user, POCKET) and not enabled(user, HOLDER)
        go_on()
        await building.begun(2)
    await settled(page)
    await press(user, page, POCKET)
    (_, content), = given
    assert "a palm 90 mm wide" in readme(content)


async def test_a_change_while_the_file_is_made_drops_it(user, pages, given, hold):
    page = await with_fork(user, pages)
    packing = hold("write_pocket")
    tap(user, POCKET)
    await packing.begun()
    user.find(marker="roll-more").click()
    packing.go()
    await settled(page)
    assert given == [] and "changed while the file was being made" in shown_texts(user)
    await press(user, page, POCKET)
    assert len(given) == 1 and "Roll 5 degrees" in readme(given[0][1])
    assert "changed while the file was being made" not in shown_texts(user)


async def test_new_clearances_have_the_holder_made_again_first(user, pages, given):
    """They were changed with the command while the page was open. The notes and heights on it are of the old ones."""
    page = await with_fork(user, pages)
    save_fit(Fit(handle_mm=0.3))
    await press(user, page, POCKET)
    await settled(page)
    assert given == [] and "clearances have been changed" in shown_texts(user) and enabled(user, POCKET)
    await press(user, page, POCKET)
    assert "handle 0.3 mm" in readme(given[0][1])
    save_fit(Fit(thread_mm=0.4))
    await press(user, page, PIECES)                                             # nothing on the page is about these
    assert "thread 0.4 mm" in readme(given[1][1])


# ---- a utensil that somebody replaced elsewhere: in another window, or with the command

MINE, OTHER = replace(BENT, name="my fork"), replace(bar(12, 3), name="my fork")


def command_for_the_spoon(tmp_path, width: str) -> None:
    """Save the spoon as "my spoon" with the command, as if its handle were so wide."""
    (tmp_path / "scan.stl").write_bytes(SPOON_FILE)
    points = [f"--{name}={','.join(f'{c:.6f}' for c in point)}" for name, point in vars(SPOON_POINTS).items()]
    assert cli.main(["utensil", "add", str(tmp_path / "scan.stl"), "--name", "my spoon", "--kind", "spoon", *points,
                     "--length", "180", "--widest", f"{width},2.4", "--mouth", "13,2.4", "--replace"]) == 0


def pocket_of_the_command(tmp_path, name: str) -> dict[str, bytes]:
    return written(tmp_path, "pocket", "--utensil", name, "--palm-width", "80", "--hand", "right")


@pytest.mark.parametrize("button", [POCKET, HOLDER])
async def test_a_chosen_utensil_that_was_replaced_gives_way_to_the_new_one_first(button, user, pages, given, tmp_path):
    save_utensil(MINE)
    page = await with_fork(user, pages)
    await choose(user, page, "my fork")
    save_utensil(OTHER, replace=True)
    await press(user, page, button)
    assert given == [] and "“my fork” was replaced" in shown_texts(user)
    assert page.holder.making.now.holder.utensil is page.setup.chosen and enabled(user, button)
    assert np.array_equal(vertices(page.setup.chosen.solid), vertices(load_utensil("my fork").solid))
    await press(user, page, button)
    assert len(given) == 1 and "was replaced" not in shown_texts(user)
    if button == POCKET:
        assert unpacked(given[0][1]) == pocket_of_the_command(tmp_path, "my fork")


async def test_the_utensil_in_work_that_was_replaced_is_not_saved_any_more(user, pages, given, tmp_path):
    page = await saved(user, pages)
    command_for_the_spoon(tmp_path, "15")
    await press(user, page, POCKET)
    said = shown_texts(user)
    assert given == [] and "choose it in the list" in said and "press “Save utensil” again" in said
    assert "Save the utensil once more" in said and "“my spoon” is saved" not in said and not enabled(user, POCKET)
    assert page.utensil.setup.widest == (17, 2.4)                               # what was measured stays
    await press(user, page, "Save utensil")
    assert "Replace it?" in shown_texts(user)
    await press(user, page, "Replace it")
    await press(user, page, POCKET)
    assert len(given) == 1 and unpacked(given[0][1]) == pocket_of_the_command(tmp_path, "my spoon")


async def test_the_one_that_took_its_place_can_be_chosen(user, pages, given, tmp_path):
    page = await saved(user, pages)
    command_for_the_spoon(tmp_path, "15")
    await press(user, page, POCKET)
    assert "my spoon" in page.utensil.choice.options
    await choose(user, page, "my spoon")
    await press(user, page, POCKET)
    assert len(given) == 1 and unpacked(given[0][1]) == pocket_of_the_command(tmp_path, "my spoon")


def gone(folder: Path) -> None:
    shutil.rmtree(folder)


def damaged(folder: Path) -> None:
    (folder / "utensil.json").write_text("{")


@pytest.mark.parametrize("what_happens, said", [(gone, "no utensil named 'my fork'"), (damaged, "are damaged")])
async def test_a_chosen_utensil_that_is_gone_gives_no_file(what_happens, said, user, pages, given, easyholdstrap_home):
    save_utensil(MINE)
    page = await with_fork(user, pages)
    await choose(user, page, "my fork")
    what_happens(easyholdstrap_home / "utensils" / "my fork")
    for _ in range(2):
        await press(user, page, POCKET)
        assert given == [] and said in shown_texts(user)
    await choose_again(user, page)
    assert page.utensil.choice.value == "my fork" and shown_texts(user).count(said) == 2                # there as well
    save_utensil(MINE, replace=True)
    await press(user, page, POCKET)
    assert len(given) == 1 and said not in shown_texts(user)                    # in neither place
    assert "my fork" in page.utensil.choice.options.values()                    # and not "my fork (gone)"


@pytest.mark.parametrize("what_happens", [gone, damaged])
async def test_the_utensil_in_work_that_is_gone_is_saved_again(what_happens, user, pages, given, easyholdstrap_home):
    page = await saved(user, pages)
    what_happens(easyholdstrap_home / "utensils" / "my spoon")
    await press(user, page, POCKET)
    assert given == [] and "press “Save utensil” again" in shown_texts(user) and not enabled(user, POCKET)
    await user.should_see("Save the utensil once more")
    await press(user, page, "Save utensil")
    if what_happens is damaged:
        await press(user, page, "Replace it")
    await press(user, page, POCKET)
    assert len(given) == 1


async def test_a_change_goes_over_a_utensil_that_was_replaced(user, pages, given, hold):
    """The person has turned to another one by the time that this is found out."""
    save_utensil(MINE)
    page = await with_fork(user, pages)
    await choose(user, page, "my fork")
    save_utensil(OTHER, replace=True)
    packing = hold("pack_pocket")
    tap(user, POCKET)
    await packing.begun()
    with user:
        page.utensil.choice.value = EXAMPLE
    await until(lambda: page.setup.chosen.name == EXAMPLE, "other utensil")
    packing.go()
    await settled(page)
    assert given == [] and page.setup.chosen.name == EXAMPLE and "changed while the file" in shown_texts(user)


async def test_damaged_clearances_are_said_at_the_files(user, pages, given, easyholdstrap_home):
    page = await with_fork(user, pages)
    (easyholdstrap_home / "fit.toml").write_text("handle_mm = 'wide'")
    for button in (PIECES, POCKET):
        await press(user, page, button)
        assert "correct it, or delete it" in shown_texts(user) and given == []
    (easyholdstrap_home / "fit.toml").unlink()
    await press(user, page, POCKET)
    assert len(given) == 1 and "correct it, or delete it" not in shown_texts(user)


async def test_a_full_disk_is_said_without_a_folder_to_choose(user, pages, given, monkeypatch):
    page = await example(user, pages)

    def full(*_):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", full)
    await press(user, page, PIECES)
    assert "No space left on device" in shown_texts(user) and "choose another folder" not in shown_texts(user)
    assert given == []


async def test_two_quick_presses_give_one_file(user, pages, given, monkeypatch):
    """Also if the second one comes when the file is done already, for that takes only a moment."""
    page = await with_fork(user, pages)
    monkeypatch.setattr(files_part, "_AT_LEAST_S", 0.6)
    tap(user, PIECES)
    tap(user, PIECES)
    await until(lambda: given, "file")
    tap(user, PIECES)
    tap(user, POCKET)
    await asyncio.sleep(0.1)
    assert len(given) == 1
    await until(lambda: enabled(user, POCKET), "end of the pause")
    await press(user, page, PIECES)
    assert len(given) == 2


# ---- what to do next

async def test_the_page_names_the_next_print(user, pages, given):
    page = await with_fork(user, pages)
    for sentence in ("Print these first", "when the test pieces have passed", "when the pocket has passed", WARNINGS):
        assert sentence in shown_texts(user)
    await user.should_see("Make the test pieces first")
    await user.should_see(f"Press “{PIECES}”. If yours have passed already, press “{POCKET}”.")
    for button, ask, file in ((PIECES, "Print the test pieces, and try them", "easyholdstrap-test-pieces.zip"),
                              (POCKET, "Print the pocket, and try it",
                               "easyholdstrap-pocket-example-fork-right-roll-0.zip"),
                              (HOLDER, "Print the holder", "easyholdstrap-holder-example-fork-right-roll-0.zip")):
        await press(user, page, button)
        await user.should_see(ask)
        assert f"“{file}”" in shown_texts(user) and "read README.txt before you print" in shown_texts(user)


async def test_the_page_leads_on_to_what_comes_next(user, pages, told_to_browser):
    """On a small screen the next part would be below the window's edge."""
    page = await measured(user, pages)
    told_to_browser.clear()
    await press(user, page, "Save utensil")
    await settled(page)
    (hands,) = user.find(kind=ui.toggle, marker="hand").elements
    assert user.went_to == [hands]
    assert user.scrolled_to[-1] is page.holder.hand_fields                      # it goes over what was said on saving
    user.scrolled_to.clear()
    assert ("palm", "focus") not in told_to_browser
    await choose_hand(user, page, "left")
    assert ("palm", "focus") in told_to_browser
    told_to_browser.clear()
    await choose_hand(user, page, "right")
    assert ("palm", "focus") not in told_to_browser                             # it was put right: only the first time
    await fill(user, page, palm="80")
    await until(lambda: user.scrolled_to, "way to the files")
    assert user.scrolled_to == [*user.find(kind=ui.button, content=PIECES).elements]


async def test_the_cursor_is_put_on_the_question_and_on_no_answer(user, pages):
    """On "Left" it would choose the left hand for everybody who presses Enter twice, or holds it a little long.

    What the keys do there is only seen in a real browser.
    """
    await example(user, pages)
    (group,) = user.find(kind=ui.toggle, marker="hand").elements
    assert (group.props["tabindex"], group.props["role"], group.props["aria-label"]) == ("-1", "group",
                                                                                         "Left or right hand")
    (listener,) = (one for one in group._event_listeners.values() if one.type.startswith("keydown"))
    assert listener.type == "keydown.space.self.prevent"                        # which would scroll the page away


async def test_a_hand_that_was_chosen_early_is_not_asked_for_again(user, pages, told_to_browser):
    page = await example(user, pages)
    await choose_hand(user, page, "left")
    assert ("palm", "focus") not in told_to_browser                             # the utensil is still to come
    await choose(user, page, EXAMPLE)
    await user.should_see("Measure your palm, and type its width")
    assert ("palm", "focus") in told_to_browser and user.went_to == []


async def test_the_way_to_the_files_waits_for_the_holder(user, pages, hold):
    """Its notes come above them, and would push them out of sight again."""
    page = await example(user, pages)
    await choose_hand(user, page, "right")
    await choose(user, page, EXAMPLE)
    await until(lambda: page.holder.hand_fields in user.scrolled_to, "way to the palm")
    user.scrolled_to.clear()
    building = hold("build_holder")
    pause_after(user, "palm", "90")
    await building.begun()
    await asyncio.sleep(0.1)
    assert user.scrolled_to == []
    building.go()
    await until(lambda: user.scrolled_to, "way to the files")


async def test_what_is_said_on_saving_stays_in_sight(user, pages):
    """With a palm that was typed earlier the files are next, but they are further down."""
    page = await measured(user, pages)
    await choose_hand(user, page, "right")
    await fill(user, page, palm="80")
    user.scrolled_to.clear()
    await press(user, page, "Save utensil")
    await user.should_see("Make the test pieces first")
    await until(lambda: user.scrolled_to, "way to the answer")
    await asyncio.sleep(0.1)
    (first,) = user.find(kind=ui.button, content=PIECES).elements
    assert first not in user.scrolled_to and page.holder.hand_fields not in user.scrolled_to


async def test_the_page_does_not_lead_back(user, pages, told_to_browser):
    page = await with_fork(user, pages)
    (first,) = user.find(kind=ui.button, content=PIECES).elements
    await until(lambda: first in user.scrolled_to, "way to the files")
    user.scrolled_to.clear()
    told_to_browser.clear()
    await fill(user, page, palm="")
    await user.should_see("Measure your palm")
    assert ("palm", "focus") not in told_to_browser and user.scrolled_to == []
    await fill(user, page, palm="80")
    await until(lambda: user.scrolled_to == [first], "way to the files")
    await step(user, page, "roll-more", 2)
    await asyncio.sleep(0.1)
    assert user.scrolled_to == [first]                                          # they are there now, and may be looking


async def test_a_file_from_before_a_change_is_called_so(user, pages, given):
    page = await with_fork(user, pages)
    await press(user, page, POCKET)
    await step(user, page, "roll-more")
    assert "before your last change" in shown_texts(user) and "Print the pocket" not in shown_texts(user)
    await user.should_see("Make the test pieces first")
    await step(user, page, "roll-less")
    assert "before your last change" not in shown_texts(user) and "Print the pocket" in shown_texts(user)
    await press(user, page, PIECES)
    await step(user, page, "roll-more")                                         # these are the same for every holder
    assert "before your last change" not in shown_texts(user) and "Print the test pieces" in shown_texts(user)


SEE_NOW = "If you want to print the one that you see now, press the button again."


async def test_nobody_is_asked_to_press_a_button_that_is_shut(user, pages, given, monkeypatch):
    """After a file, a palm or a roll was given for which there is no holder."""
    page = await with_fork(user, pages, "85")
    await press(user, page, POCKET)
    await fill(user, page, palm="800")
    assert "before your last change" in shown_texts(user) and SEE_NOW not in shown_texts(user)
    await fill(user, page, palm="90")
    assert "before your last change" in shown_texts(user) and SEE_NOW in shown_texts(user)
    real = work.build_holder

    def refuses(*_, **__):
        raise Refused("The key cannot reach screw 3; choose another roll.")

    monkeypatch.setattr(work, "build_holder", refuses)
    await step(user, page, "roll-more")
    assert "before your last change" in shown_texts(user) and SEE_NOW not in shown_texts(user)
    monkeypatch.setattr(work, "build_holder", real)
    await fill(user, page, palm="85")
    await step(user, page, "roll-less")
    assert "before your last change" not in shown_texts(user)                   # it is the one of the file again


async def test_the_line_at_the_top_does_not_go_back_to_the_test_pieces(user, pages, given, hold, monkeypatch):
    """Neither while the pocket is packed nor when that was refused: they have been made, and printed."""
    page = await with_fork(user, pages)
    await press(user, page, PIECES)
    packing = hold("pack_pocket")
    tap(user, POCKET)
    await packing.begun()
    await user.should_see("Print the test pieces, and try them")
    assert "easyholdstrap-test-pieces.zip" not in shown_texts(user)             # but the answer is about this press
    packing.go()
    await settled(page)
    await user.should_see("Print the pocket, and try it")
    monkeypatch.setattr(work, "pack_holder", lambda _: (_ for _ in ()).throw(Refused("The disk is full.")))
    await press(user, page, HOLDER)
    assert "The disk is full." in shown_texts(user) and "easyholdstrap-pocket" not in shown_texts(user)
    await user.should_see("Print the pocket, and try it")


async def test_a_press_that_finds_no_holder_any_more_is_answered(user, pages, given):
    """It was on its way while the page began to make another one."""
    page = await with_fork(user, pages)
    page.setup.roll_deg = 5
    with user:
        await page.files._press(POCKET)
    assert "Something was changed" in shown_texts(user) and given == [] and page.files.busy is None


async def test_the_buttons_do_not_stay_shut_after_an_error(user, pages, monkeypatch):
    page = await with_fork(user, pages)
    monkeypatch.setattr(files_part.ui.download, "content", lambda *_: 1 / 0)
    with user, pytest.raises(ZeroDivisionError):
        await page.files._press(POCKET)
    assert page.files.busy is None and enabled(user, PIECES) and enabled(user, POCKET)


# ---- the guide

async def test_the_guide_opens_beside_the_page(user, pages):
    await example(user, pages)
    (button,) = user.find(kind=ui.button, content="Print results").elements
    assert button.props["href"] == GUIDE_URL and button.props["target"] == "_blank"
    assert "docs/" not in shown_texts(user)
    await user.open(GUIDE_URL)
    (guide,) = user.find(kind=ui.markdown).elements
    text = (Path(__file__).parents[1] / GUIDE).read_text()
    for heading in re.findall(r"^#+ (.+)$", text, re.MULTILINE):
        assert heading in guide.content
    assert "](" not in guide.content and "The README says how to start" in guide.content        # no way out that ends


async def test_a_press_counts_though_the_button_moved(user, pages):
    """What this does is only seen in a real browser: a box above went away while the mouse button was down."""
    await example(user, pages)
    assert COUNTS_EVERY_PRESS in (await user.http_client.get("/")).text
