"""The printed screw, its threaded hole and the key."""

from __future__ import annotations

import manifold3d as m3
import numpy as np
import pytest

from easyholdstrap.fit import Fit
from easyholdstrap.joint import HEAD_H, SOCKET_FLOOR
from easyholdstrap.screws import key, plain_screw, screw, thread_rod, threaded_hole
from easyholdstrap.shapes import bounds, clash, cyl, frame, hexagon


def crest_angle_deg(rod: m3.Manifold, z: float) -> float:
    """The angle (degrees, counter-clockwise from +x) of the rod's section at height ``z``, taken at its crest."""
    section = rod.slice(z)
    points = np.vstack([np.asarray(p, dtype=float) for p in section.to_polygons()])
    radius = np.hypot(points[:, 0], points[:, 1])
    crest = points[radius > radius.max() - 1e-6]
    return float(np.degrees(np.angle(np.exp(1j * np.arctan2(crest[:, 1], crest[:, 0])).mean())))


def _turn(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def test_thread_is_right_handed():
    rod = thread_rod(10, 2.5, 10)
    # A quarter pitch up, a right-handed thread's crest has turned a quarter turn counter-clockwise.
    assert _turn(crest_angle_deg(rod, 0.625) - crest_angle_deg(rod, 0.0)) == pytest.approx(90, abs=8)
    assert _turn(crest_angle_deg(rod, 2.5) - crest_angle_deg(rod, 0.0)) == pytest.approx(0, abs=8)


def test_thread_size():
    rod = thread_rod(10, 2.5, 10)
    box = rod.bounding_box()
    assert box[2] == pytest.approx(0.0, abs=1e-6) and box[5] == pytest.approx(10.0, abs=1e-6)
    assert max(abs(box[3]), abs(box[4])) <= 5.0 + 1e-6 and max(abs(box[0]), abs(box[1])) <= 5.0 + 1e-6
    radius = np.hypot(*np.asarray(rod.slice(5.0).to_polygons()[0]).T)
    assert radius.max() == pytest.approx(5.0, abs=0.01)
    assert radius.min() == pytest.approx(5.0 - 0.54 * 2.5, abs=0.01)
    assert rod.status() == m3.Error.NoError


def test_screw_is_one_closed_solid_of_the_standard_size():
    assert len(screw().decompose()) == 1
    assert bounds(screw()) == pytest.approx([-8, -8, -13.5, 8, 8, 5], abs=0.05)


def test_plain_screw_is_the_screw_without_its_thread():
    assert len(plain_screw().decompose()) == 1
    assert bounds(plain_screw()) == pytest.approx(bounds(screw()), abs=0.05)
    assert (screw() - plain_screw()).volume() == pytest.approx(0, abs=0.05)          # the facets of two circles
    assert plain_screw().volume() - screw().volume() > 100


def test_socket_takes_an_8_mm_hexagon_but_not_a_9_mm_one():
    assert clash(screw(), hexagon(8.0, 1.6, 5)) < 0.01 and clash(screw(), hexagon(9.0, 1.6, 5)) > 1


def test_printed_key_fits_the_socket_without_reaching_its_floor():
    assert clash(screw(), key(Fit()).translate([0, 0, HEAD_H])) < 0.01
    assert bounds(key(Fit()))[2] + HEAD_H == pytest.approx(SOCKET_FLOOR + 0.2)
    assert len(key(Fit()).decompose()) == 1


def test_screw_turns_freely_in_its_hole_but_cannot_be_pulled_out():
    in_place = threaded_hole(12, Fit()).transform(frame([1, 0, 0], [0, -1, 0], [0, 0, -1], [0, 0, 0]))
    block = cyl(9, -12, 0) - in_place
    best = min((clash(block, screw().rotate([0, 0, a])), a) for a in range(0, 360, 15))
    assert best[0] < 0.01
    assert clash(block, screw().rotate([0, 0, best[1]]).translate([0, 0, 1.25])) > 10
