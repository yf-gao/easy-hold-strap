"""Frames and basic shapes."""

from __future__ import annotations

import pytest

from easyholdstrap.shapes import bounds, box, clash, frame, then, undone


def test_then_applies_the_inner_frame_first():
    shift = frame([1, 0, 0], [0, 1, 0], [0, 0, 1], [5, 0, 0])
    quarter = frame([0, 1, 0], [-1, 0, 0], [0, 0, 1], [0, 0, 0])
    moved = box((0, 1), (0, 1), (0, 1)).transform(then(quarter, shift))
    assert bounds(moved) == pytest.approx([-1, 5, 0, 0, 6, 1], abs=1e-6)


def test_undone_takes_a_frame_back():
    there = frame([0, 1, 0], [-1, 0, 0], [0, 0, 1], [5, 6, 7])
    assert then(undone(there), there) == pytest.approx(frame([1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]))


def test_clash_is_zero_for_touching_and_measures_overlap():
    a = box((0, 10), (0, 10), (0, 10))
    assert clash(a, box((10, 20), (0, 10), (0, 10))) == pytest.approx(0, abs=1e-6)
    assert clash(a, box((9, 20), (0, 10), (0, 10))) == pytest.approx(100, rel=1e-5)
