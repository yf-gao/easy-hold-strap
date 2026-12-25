"""README.md and docs/print-results.md name the limits, the buttons and the files that there are."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from easyholdstrap.fit import Fit
from easyholdstrap.grip import to_spare
from easyholdstrap.holder import HANDLE_LIMIT, HIGHEST_LIMIT, build_holder
from easyholdstrap.motion import SWINGS, TILTS
from easyholdstrap.page.files_part import HOLDER, PIECES, POCKET
from easyholdstrap.page.holder_part import FOOD_SIDE, WHICH_ROLL
from easyholdstrap.plate import PALM_RANGE
from easyholdstrap.pocket import ROLL_RANGE, THICKNESS_RANGE, WIDTH_RANGE
from easyholdstrap.readme import GUIDE, WARNINGS
from easyholdstrap.utensil import LENGTH_RANGE
from easyholdstrap.wedge import mouth_room
from helpers import FORK, curved

PROJECT = Path(__file__).parents[1]
README, RESULTS = ("README.md", GUIDE)


def told(name: str) -> str:
    """The text without its line breaks."""
    return " ".join((PROJECT / name).read_text().split())


@pytest.mark.parametrize("what, limits, unit", [
    ("Length of the fork or spoon", LENGTH_RANGE, "mm"), ("Width of its handle", WIDTH_RANGE, "mm"),
    ("Thickness of its handle", THICKNESS_RANGE, "mm"), ("Width of the palm", PALM_RANGE, "mm"),
    ("Swing", (min(SWINGS), max(SWINGS)), "degrees"), ("Tilt", (min(TILTS), max(TILTS)), "degrees"),
    ("Roll", ROLL_RANGE, "degrees")])
def test_the_readme_gives_the_limits_of_the_program(what, limits, unit):
    assert re.search(rf"\| {what}[^|]*\| {limits[0]} to {limits[1]} {unit}", told(README))


def test_the_readme_says_which_way_round_a_fork_and_a_spoon_are_held():
    assert FOOD_SIDE.keys() == {"fork", "spoon"} and all(said in told(README) for said in FOOD_SIDE.values())


def test_the_guide_says_which_way_round_a_fork_and_a_spoon_go_in():
    """As the README.txt beside the files does, see ``test_the_side_that_is_named_goes_away_from_the_thin_gap``."""
    for words in ("A fork: with its hollow side, the one toward which the tines bend, toward the thin gap.",
                  "A spoon: with its hollow side away from the thin gap."):
        assert words in told(RESULTS)


@pytest.mark.parametrize("document", [README, RESULTS])
def test_the_documents_say_which_roll_to_choose_before_a_pocket_is_printed(document):
    """``test_the_roll_that_is_named_keeps_a_spoon_level_and_a_forks_tines_down`` tells whether it is true."""
    assert WHICH_ROLL in told(document)


def test_the_readme_gives_the_aim_for_the_heights_and_the_warnings():
    assert f"{HANDLE_LIMIT:g} mm" in told(README) and f"{HIGHEST_LIMIT:g} mm" in told(README)
    assert WARNINGS in told(README)


def test_the_documents_say_to_tighten_all_three_screws_before_a_meal():
    """Only screw 3 is felt when somebody pulls at the fork."""
    tighten = "turn all three screws with the key until they are tight by hand"
    text = told(RESULTS)
    worn, meal = text[text.index("### Worn"):text.index("### A meal")], text[text.index("### A meal"):]
    for part in (worn, meal, told(README)):
        assert tighten in part.replace("Turn all", "turn all")
    for part in (worn, meal):
        assert "before you put the holder on, or let someone help" in part and "Had a screw come loose?" in part
    assert "after a few bites" in meal


def test_the_guide_says_what_to_do_if_the_tip_moves_too_far():
    """Step 5. The likely one to fail, for a handle that is a little slimmer at the mouth gets no wedge."""
    rows = [line for line in (PROJECT / RESULTS).read_text().splitlines() if "more than 3 mm in step 5" in line]
    without, wedge = rows
    assert "there is no wedge |" in without and "there is a wedge |" in wedge
    assert without.index("tighten screw 3 further") < without.index("`uv run easyholdstrap fit --handle 0.3`")
    assert "--handle" not in wedge                                              # see the next test
    assert all("bring the result back" in row for row in rows)


@pytest.mark.parametrize("u", [FORK, curved(17, 15, 2.4, 400), curved(15, 12, 2.6, 400, edge=0.8)],
                         ids=lambda u: u.name)
def test_the_smaller_clearance_that_the_guide_names_helps_a_loose_fork(u):
    """It still goes in, or the holder would be refused. The clamp can close further, and there is less room beside it.

    Not so with a wedge: it is made for the smaller room too, or is left out altogether.
    """
    usual, tighter = (build_holder(u, hand="right", palm_width_mm=80, fit=Fit(handle_mm=mm)) for mm in (0.5, 0.3))
    assert "wedge" not in usual.drafts and "wedge" not in tighter.drafts
    spare = [to_spare(u, h.pocket, h.fit) for h in (usual, tighter)]
    assert spare[1] > spare[0] + 0.5 and mouth_room(u, tighter.fit) < mouth_room(u, usual.fit) - 0.15


@pytest.mark.parametrize("document", [README, RESULTS])
def test_the_documents_lead_through_the_page(document):
    text = told(document)
    for button in (PIECES, POCKET, HOLDER):
        assert f"“{button}”" in text
    assert "`uv run easyholdstrap`" in text or "uv run easyholdstrap " in text
    assert "will get a page" not in text


@pytest.mark.parametrize("document", [README, RESULTS])
def test_what_the_documents_link_to_is_there(document):
    links = re.findall(r"\]\((?!https?:)([^)#]+)\)", (PROJECT / document).read_text())
    assert links and all(((PROJECT / document).parent / link).exists() for link in links)
