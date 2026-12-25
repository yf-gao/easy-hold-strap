"""The spring fit's estimate, on two plain prongs for which the textbook has the answer."""

from __future__ import annotations

import pytest

from easyholdstrap.shapes import FAR, box
from easyholdstrap.spring import SOFT, best_bump, pressed

ROOT, LONG, THICK, HIGH = 50.0, 12.0, 1.5, 4.0
PRONGS = [box((ROOT - LONG, ROOT + 1), y, (0, HIGH)) for y in ((-8, THICK - 8), (8 - THICK, 8))]
BETWEEN = box((0, FAR), (THICK - 8, 8 - THICK), (-FAR, FAR))


def bump(play, thin=0.9, gaps=(0.05,)):
    walls = [box((0, FAR), (8 + gap, FAR), (-FAR, FAR)) for gap in gaps]
    return best_bump(PRONGS, BETWEEN, walls, root=ROOT, full=ROOT - 1, thin=thin, play=play)


def test_two_even_prongs_bend_as_beams_do():
    """Each takes half of the way: F = 3EI/L³ and strain = 3/2 thickness/L² for each mm at its end."""
    press = pressed(PRONGS, ROOT - LONG, ROOT)
    assert press.force == pytest.approx(3 * SOFT * (HIGH * THICK**3 / 12) / LONG**3 / 2, rel=0.03)
    assert press.strain == pytest.approx(1.5 * THICK / LONG**2 / 2, rel=0.03)
    assert press.tips == pytest.approx(1, abs=0.01)


def test_ends_beyond_the_bump_swing_in_further():
    at = ROOT - LONG + 3
    assert pressed(PRONGS, at, ROOT).tips == pytest.approx(1 + 1.5 * 3 / (LONG - 3), abs=0.02)


def test_the_bump_is_as_high_as_the_prongs_have_room_to_bend():
    assert bump(0.1).high < bump(0.3).high and bump(0.3).relief == pytest.approx(THICK - 0.9, abs=0.01)
    assert bump(0.3, thin=THICK) is None                    # not cut thinner, they have room for 0.3 only


def test_the_widest_gap_to_the_wall_decides():
    """The clamp has two states. In the one with the wider gap the bump presses less, or not at all."""
    assert bump(0.3, gaps=(0.05, 0.05)) == bump(0.3) and bump(0.1, gaps=(0.05, 0.3)) is None
    assert bump(0.1, gaps=(0.05, 0.3)) == bump(0.1, gaps=(0.3, 0.05))
