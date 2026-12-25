"""The estimate of whether the clamp holds a handle. That it holds the usual ones is checked with the pocket."""

from __future__ import annotations

import manifold3d as m3
import pytest

from easyholdstrap import grip
from easyholdstrap.fit import Fit
from easyholdstrap.grip import to_spare
from easyholdstrap.pocket import build_pocket
from easyholdstrap.shapes import box, undone
from easyholdstrap.utensil import example_fork
from helpers import bar, curved, drawn


def spare(u, roll=0):
    return to_spare(u, build_pocket(u, roll, Fit()), Fit())


def end_turned(back_mm):
    """A handle whose last 15 mm are turned toward the back, as on many forks."""
    return drawn(f"end turned {back_mm:g}", {0: (15, -back_mm), 15: (14, 0), 110: (12, 0)}, 2.5)


def test_the_example_fork_leaves_plenty_to_spare():
    assert spare(example_fork()) > 1.5


@pytest.mark.parametrize("roll", [0, 30, -30])
def test_a_handle_with_its_end_turned_back_is_not_held(roll):
    """Its pocket has to let the turned end through, and is loose further on."""
    assert spare(end_turned(3), roll) < -1


def test_a_handle_too_thin_for_the_pocket_is_not_held():
    assert to_spare(bar(12, 1), build_pocket(bar(12, 2.5), 0, Fit()), Fit()) < 0


@pytest.mark.parametrize("u, roll", [(curved(13, 17, 2.5, 120), -25), (curved(12, 17, 3, 200), -15),
                                     (curved(12, 15, 2.5, 120), 30)], ids=lambda v: getattr(v, "name", v))
def test_the_search_does_not_stop_short(u, roll):
    """From the middle of the slot it finds only 0.9 and 1.0 for the first two, and no answer for the last."""
    p = build_pocket(u, roll, Fit())
    assert grip.needed(u, p, grip.jaws(p, Fit())) > 2


@pytest.mark.parametrize("u, roll", [(curved(17, 10, 2.5, -120), 30), (curved(14, 8, 2.5, -200), 15)],
                         ids=lambda v: getattr(v, "name", v))
def test_no_place_inside_the_plastic_counts(u, roll):
    """The search that begins with the jaw closed too far may not see it, for the handle lies deep in it."""
    assert spare(u, roll) > 2


def test_no_answer_is_none(monkeypatch):
    monkeypatch.setattr(grip, "_from", lambda *_: None)
    assert spare(bar(12, 2)) is None


def test_the_same_handle_gives_the_same_number():
    assert spare(curved(17, 12, 2, 200)) == spare(curved(17, 12, 2, 200))


def plate(pocket):
    """A small one under the handle at the mouth, as wedges have it, in the utensil's frame."""
    return pocket.slot.transform(undone(pocket.to_pocket)) ^ box((47, 50), (-4.5, 4.5), (-0.7, 9))


def test_a_wedge_counts_as_part_of_the_lower_jaw():
    """The clamp holds the handle sooner with the plate under it."""
    u, p = curved(17, 9, 2, 120), build_pocket(curved(17, 9, 2, 120), 0, Fit())
    assert to_spare(u, p, Fit(), plate(p)) > to_spare(u, p, Fit()) + 0.3


@pytest.mark.parametrize("u", [curved(17, 12, 2, 200), curved(17, 9, 2, 120)], ids=lambda u: u.name)
def test_there_are_spots_enough(monkeypatch, u):
    """With too few of them over a small plate the handle sinks through it, and the clamp has to close 1 mm more."""
    p = build_pocket(u, 0, Fit())
    parts = grip.with_wedge(grip.jaws(p, Fit()), p, plate(p))
    needed = grip.needed(u, p, parts)
    monkeypatch.setattr(grip, "_CORNERS", 4000)
    monkeypatch.setattr(grip, "_SPOTS", 3000)
    assert needed == pytest.approx(grip.needed(u, p, parts), abs=0.3)


def test_an_empty_wedge_changes_nothing():
    """Added to a jaw that was already used, it would make manifold3d 4.0.0 find no plastic at all."""
    u, p = bar(12, 2), build_pocket(bar(12, 2), 0, Fit())
    parts = grip.jaws(p, Fit())
    assert grip.available(parts) > 3
    assert grip.needed(u, p, grip.with_wedge(parts, p, m3.Manifold())) == grip.needed(u, p, parts)
