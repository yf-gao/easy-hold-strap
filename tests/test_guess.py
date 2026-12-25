"""What the shape of a utensil tells before anybody has said how it is to be held."""

from __future__ import annotations

import numpy as np
import pytest

from cutlery import FORK as BENT_FORK, Cutlery, clicks
from easyholdstrap.shapes import bounds, vertices
from easyholdstrap.sizing import Picks, guessed, laid_out
from helpers import FORK, bar
from test_reading import SPOON_SOLID
from test_sizing import FORK_PICKS, SPOON_PICKS, strewn


def lies_like(solid, guess_food, picks: Picks) -> bool:
    """Whether the utensil lies the same with this point for its food side as with the one of ``picks``."""
    guess = laid_out(solid, Picks(picks.end, picks.tip, guess_food), 180, as_clicked=True)
    known = laid_out(solid, picks, 180, as_clicked=True)
    return bool(np.abs(bounds(guess) - bounds(known)).max() < 0.5)


@pytest.mark.parametrize("solid, picks, kind", [(SPOON_SOLID, SPOON_PICKS, "spoon"), (FORK.solid, FORK_PICKS, "fork")],
                         ids=["spoon", "fork"])
def test_the_hollow_side_and_the_tines_are_seen_on_a_model_that_lies_anyhow(solid, picks, kind):
    solid, picks = strewn(solid, picks)
    guess = guessed(solid, picks.end, picks.tip)
    assert guess.is_sure and guess.kind == kind
    assert lies_like(solid, guess.sides[0], picks) and not lies_like(solid, guess.sides[1], picks)


def test_both_points_lie_on_the_utensil_one_on_each_flat_side():
    solid, picks = strewn(SPOON_SOLID, SPOON_PICKS)
    guess = guessed(solid, picks.end, picks.tip)
    lying = laid_out(solid, Picks(picks.end, picks.tip, guess.sides[0]), 180, as_clicked=True)
    for point in guess.sides:
        assert np.linalg.norm(vertices(solid) - point, axis=1).min() < 5
    assert lying.volume() == pytest.approx(solid.volume() * (180 / 181.4 / 0.83) ** 3, rel=0.02)


def test_a_flat_model_shows_no_hollow_side():
    """Then one side is taken, and the user is told that the model does not show it."""
    flat = bar(17, 2.4)
    guess = guessed(flat.solid, (0, 0, 0), (170, 0, 0))
    assert not guess.is_sure and guess.kind == "spoon"
    assert sorted(round(point[2], 1) for point in guess.sides) == [-1.2, 1.2]


def test_other_forms_of_forks_and_spoons_are_told_apart():
    for cutlery, kind in ((BENT_FORK, "fork"), (Cutlery(), "spoon")):
        solid = cutlery.solid()
        picks = clicks(solid)
        guess = guessed(solid, picks.end, picks.tip)
        assert (guess.kind, guess.is_sure) == (kind, True)
        assert lies_like(solid, guess.sides[0], picks)
