"""The toothed joint: two rings of 36 ridges that lock when closed and part with one turn of the screw."""

from __future__ import annotations

from easyholdstrap.fit import Fit
from easyholdstrap.joint import gap, tooth_ring
from easyholdstrap.screws import PITCH
from easyholdstrap.shapes import clash, frame


def closed(lift=0.0, turn=0.0):
    """The second ring facing the first as in a closed joint, ``lift`` mm further off and turned by ``turn`` degrees."""
    return tooth_ring(0.5).rotate([0, 0, turn]).transform(
        frame([1, 0, 0], [0, -1, 0], [0, 0, -1], [0, 0, gap(Fit()) + lift]))


def test_closed_rings_do_not_overlap_at_any_ten_degree_step():
    assert all(clash(tooth_ring(0), closed(turn=t)) < 0.01 for t in range(0, 360, 10))


def test_closed_rings_cannot_turn():
    assert clash(tooth_ring(0), closed(turn=2)) > 5


def test_one_screw_turn_frees_the_teeth():
    assert PITCH == 2.5
    assert all(clash(tooth_ring(0), closed(lift=PITCH, turn=t)) == 0 for t in range(10))
