"""Whoever clicks the back of a utensil as its food side is told so, and nobody else is.

A note that comes up although all is right teaches its reader to pass over notes. So there is none where the shape does
not tell.
"""

from __future__ import annotations

from dataclasses import replace

import manifold3d as m3
import pytest

import helpers
from cutlery import FORK, Cutlery, clicks
from easyholdstrap.shapes import bounds, box
from easyholdstrap.sizing import Picks, laid_out, seems_upside_down
from test_reading import SPOON_SOLID
from test_sizing import ON_THE_BACK, SPOON_PICKS, strewn

SPOON, TEASPOON = Cutlery(), Cutlery(long=125, head=42, wide=28, deep=4, arch=6, drop=3, thick=1.6)
SERVING_SPOON = Cutlery(long=290, head=95, wide=62, deep=13, arch=15, handle=20, thick=3)
CAKE_FORK = replace(FORK, long=140, head=50, wide=20, tines=3, deep=4, arch=6, drop=3, thick=1.6)
SERVING_FORK = replace(FORK, long=250, head=95, wide=40, tines=2, deep=8, handle=20, thick=3)
DOWN = dict(arch=-15, drop=0, sway=4)                       # a handle and a neck that bend as the back of a head does

PLAIN = [
    SPOON, TEASPOON, SERVING_SPOON, FORK, CAKE_FORK, SERVING_FORK,
    *(replace(one, arch=arch) for one in (SPOON, FORK) for arch in (25, 0, -15)),
    *(replace(one, sway=sway) for one in (SPOON, FORK) for sway in (4, -4)),
    *(replace(one, tilt=tilt) for one in (SPOON, FORK) for tilt in (12, -15)),
    *(replace(one, aside=60) for one in (SPOON, FORK)), *(replace(one, twist=20) for one in (SPOON, FORK)),
    *(replace(one, edge=edge) for one in (SPOON, FORK) for edge in (0.8, 9)),
    *(replace(one, waves=0.3, edge=1.5) for one in (SPOON, FORK)),
    replace(SPOON, deep=3), replace(SPOON, deep=25), replace(SPOON, at=0.35), replace(SPOON, neck=28),
    replace(SPOON, deep=3, **DOWN), replace(SPOON, deep=3, hump=3, **DOWN), replace(TEASPOON, deep=1.5, **DOWN),
    replace(SPOON, long=200, head=36, wide=24, deep=4),     # for a long glass
    replace(FORK, deep=3), replace(FORK, deep=3, **DOWN), replace(FORK, deep=3, curl=2), replace(FORK, neck=18),
    replace(FORK, at=0.25, **DOWN), replace(FORK, at=0.7, **DOWN), replace(FORK, dish=1.5), replace(FORK, tines=2),
]
UNCLEAR = [
    replace(SPOON, deep=0, **DOWN), replace(SPOON, deep=0.3, hump=1, curl=1, **DOWN), replace(SPOON, deep=0, arch=25),
    replace(FORK, deep=0, **DOWN), replace(FORK, deep=0.5, curl=1, **DOWN), replace(FORK, deep=0, arch=25),
    replace(SPOON, deep=1.5, hump=4, curl=2, tilt=-15, **DOWN),     # hollow across, and bent back along its length
    replace(FORK, deep=3, dish=-1.5),                       # and the other way about
]


def doubted(solid: m3.Manifold, picks: Picks, long: float) -> bool:
    return seems_upside_down(laid_out(*strewn(solid, picks), long))


@pytest.mark.parametrize("one", PLAIN, ids=str)
def test_only_a_click_on_the_back_is_doubted(one):
    solid = one.solid()
    assert not doubted(solid, clicks(solid), one.long)
    assert doubted(solid, clicks(solid, on_the_back=True), one.long)


@pytest.mark.parametrize("one", UNCLEAR, ids=str)
def test_a_shape_that_does_not_tell_is_not_doubted(one):
    solid = one.solid()
    assert not doubted(solid, clicks(solid), one.long) and not doubted(solid, clicks(solid, on_the_back=True), one.long)


@pytest.mark.parametrize("at", [0.2, 0.55, 0.95])
@pytest.mark.parametrize("one", [SPOON, FORK], ids=str)
def test_it_does_not_matter_where_on_that_side_the_click_was(one, at):
    solid = one.solid()
    assert [doubted(solid, clicks(solid, on_the_back=back, at=at), one.long) for back in (False, True)] == [False, True]


@pytest.mark.parametrize("solid, picks, back", [
    (helpers.FORK.solid, clicks(helpers.FORK.solid), clicks(helpers.FORK.solid, on_the_back=True)),
    (SPOON_SOLID, SPOON_PICKS, ON_THE_BACK)], ids=["example fork", "thick bowl"])
def test_the_utensils_of_the_other_tests_are_told_apart_too(solid, picks, back):
    assert (doubted(solid, picks, 180), doubted(solid, back, 180)) == (False, True)


def test_a_grip_that_is_wider_than_the_tines_is_not_taken_for_them():
    """Some have a handle of plastic. The ends were clicked in the right order, and the user has said so."""
    fork = replace(CAKE_FORK, wide=17, arch=-8, drop=0).solid() + box((0, 80), (-10, 10), (-9, -4))
    for back in (False, True):
        lying = laid_out(*strewn(fork, clicks(fork, on_the_back=back)), 140, as_clicked=True)
        assert seems_upside_down(lying) == back


def test_the_length_that_was_typed_does_not_matter():
    """It may be wrong, and the note must not come and go with it."""
    for one in (TEASPOON, replace(FORK, deep=3, curl=2)):
        solid = one.solid()
        assert all(doubted(solid, clicks(solid, on_the_back=True), long) for long in (110, 180, 300))


def test_a_model_of_a_few_large_triangles_is_looked_at_too():
    """A flat head on a flat handle, with nothing between the corners."""
    solid = box((0, 140), (-5, 5), (-1, 1)) + box((139, 180), (-15, 15), (-1, 1))
    assert solid.num_tri() < 60 and bounds(solid)[3] == 180
    assert not doubted(solid, clicks(solid), 180) and not doubted(solid, clicks(solid, on_the_back=True), 180)
