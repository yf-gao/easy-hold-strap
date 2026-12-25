"""The last look at a finished utensil notices a part that got lost, in whatever way that came about."""

from __future__ import annotations

import manifold3d as m3
import numpy as np
import pytest

from easyholdstrap.errors import Refused
from easyholdstrap.lost import left_out
from easyholdstrap.shapes import box
from easyholdstrap.solid import to_manifold, to_trimesh
from helpers import FORK


def look(solid: m3.Manifold, read: m3.Manifold = FORK.solid, holes: bool = False) -> bool:
    """The last look at ``solid``, if ``read`` was in the file."""
    mesh = to_trimesh(read)
    return left_out(solid, np.asarray(mesh.vertices), np.asarray(mesh.faces), np.zeros(len(mesh.faces), dtype=bool),
                    holes)


@pytest.mark.parametrize("turn", [(0, 0, 0), (30, 40, 50)])
@pytest.mark.parametrize("away", [0, 1e6])
def test_a_whole_utensil_passes_wherever_it_lies(turn, away):
    fork = to_manifold(to_trimesh(FORK.solid.refine_to_length(3).rotate(turn).translate((away, 0, 0))))
    assert look(fork, fork) is False


def test_a_hollow_is_noticed():
    """All of the surface that was read still lies on the solid."""
    with pytest.raises(Refused, match="got lost"):
        look(FORK.solid - box((20, 60), (-3, 3), (-0.8, 0.8)))


def test_a_bowl_that_became_thinner_is_noticed():
    """Its walls are too thin for a hollow to show, and the skin that is missing lies near the one under it."""
    ball = m3.Manifold.sphere(1, 64)
    outer, under, inner = (ball.scale([26 - deep, 20 - deep, 11 - deep]).trim_by_plane((0, 0, -1), 0)
                           for deep in (0, 0.25, 1.5))
    handle = box((-154, -20), (-5, 5), (-2, 0))
    with pytest.raises(Refused, match="got lost"):
        look(under - inner + handle, outer - inner + handle)


def test_gaps_that_were_filled_are_noticed_unless_a_hole_was_closed():
    """What fills the grid from outside also runs in through a hole, and then it says nothing about this."""
    webbed = FORK.solid + FORK.solid.trim_by_plane((1, 0, 0), 140).hull()
    with pytest.raises(Refused, match="got lost"):
        look(webbed)
    assert look(webbed, holes=True) is False


def test_dust_beside_the_utensil_does_not_count():
    dust = m3.Manifold.batch_boolean([box((x, x + 2), (y, y + 2), (-1, 1)) for x in range(5, 120, 5) for y in (-11, 9)],
                                     m3.OpType.Add)
    assert look(FORK.solid, FORK.solid + dust)
