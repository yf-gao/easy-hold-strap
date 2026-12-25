"""The spring fit of the mouth wedge: how high the bump on one prong can be, and how hard the prongs then press.

The bump stands out beyond the slot's wall, so in the mouth the prongs are pressed together and hold on by friction.
Each prong is taken for a beam that is fixed in the bridge. The wedge is free to turn, so the wall across presses on the
other prong opposite the bump, and both bend, as tweezers do. The handle must not get in their way: the prong with the
bump is cut thinner on its side. The other prong may stand off its wall. The bump has to make up for that gap first.

It is an estimate, for new plastic: under a lasting load it gives way. The bridge bends too, which this leaves out: a 3D
calculation of four wedges found 15 to 40 % less force, and up to a fifth more strain. Everything is in the utensil
frame, with the joint at -y. Lengths are in mm, forces in N.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import manifold3d as m3
import numpy as np

from easyholdstrap.shapes import FAR, bounds

SOFT, STIFF = 2000.0, 2500.0                                # N/mm²: about what printed PETG and PLA have
OFF = 0.15                                                  # a bump may be printed this much higher or lower
SLOPE, FLAT = np.tan(np.radians(30)), 0.25                  # of the bump's sides; half the length of its top
_MOST_STRAIN, _MOST_N = 0.0098, 5.8                         # a little under 1 % and 6 N: the bump stiffens its prong
# When printed too low. The 3D calculation took up to 40 % off; with friction of 0.3 on both sides, what is left holds
# about ten times the wedge's own weight.
_LEAST_N = 0.3
_STEP, _HIGHER, _HIGHEST = 0.5, 0.02, 1.2                   # between the cuts across a prong; of the bumps tried
_STAND_UP = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]], float)     # turns x up, to cut across it


@dataclass(frozen=True)
class Bump:
    start: float                    # where both prongs begin, inside the mouth
    high: float                     # how far it stands out beyond the slot's wall
    relief: float                   # how much its prong is cut thinner on the handle's side
    swing: float = 0.0              # how much closer the prongs' inner ends come when it is printed too high

    @property
    def at(self) -> float:
        """The middle of its top; its slope begins where the prong does."""
        return self.start + self.high / SLOPE + FLAT

    @property
    def end(self) -> float:
        """Where it has sloped down to the wall again."""
        return self.at + FLAT + self.high / SLOPE


@dataclass(frozen=True)
class Press:
    """What it takes to press two prongs together by 1 mm at the bump."""

    force: float                    # with the softer plastic
    strain: float                   # the most in either prong
    tips: float                     # how much closer their inner ends come


def best_bump(prongs: tuple[m3.Manifold, m3.Manifold], handle: m3.Manifold, walls: Sequence[m3.Manifold], *,
              root: float, full: float, thin: float, play: float) -> Bump | None:
    """The bump that still presses most when it is printed too low; ``None`` if that is less than ``_LEAST_N``.

    The first of ``prongs`` gets it. That one is cut to ``thin`` at its inner end and by as much further on, but not
    beyond ``full``; ``handle`` is the room on its other side. Both are fixed at ``root`` and may be cut shorter, to the
    same length: the end of a longer one would swing in further. ``play`` is all the room between them and the handle
    before that. ``walls`` are what the second prong is pressed against, one for each state of the clamp. The widest gap
    to them counts for how much the bump presses, and none at all for how much the prongs have to take.
    """
    xs = _places(prongs[1], root)
    first, second, room = (_cuts(part, xs) for part in (*prongs, handle))
    gaps = np.max([[_gap(*cuts) for cuts in zip(second, _cuts(wall, xs))] for wall in walls], axis=0)
    across, best, most = _bending(second), None, _LEAST_N
    for i, start in enumerate(xs):
        relief = _width(first[i]) - thin
        cuts = [cut - gone.translate([-relief, 0]) if x < full else cut
                for x, cut, gone in zip(xs[i:], first[i:], room[i:])]
        if relief < 0 or min(map(_width, cuts)) < thin - 0.01:
            continue
        bend = _bending(cuts)
        for high in np.arange(_HIGHER, _HIGHEST, _HIGHER):
            bump, largest = Bump(start, high, relief), high + OFF
            if bump.at > root - 2:
                break
            press = _press(xs[i:], (bend, across[:, i:]), start, bump.at)
            if (largest * press.tips > play + relief or largest * press.strain > _MOST_STRAIN
                    or largest * press.force * STIFF / SOFT > _MOST_N):
                break
            if (least := (high - np.interp(bump.at, xs, gaps) - OFF) * press.force) > most:
                best, most = replace(bump, swing=largest * press.tips), least
    return best


def pressed(prongs: tuple[m3.Manifold, m3.Manifold], at: float, root: float) -> Press:
    """For two finished prongs that are pressed together at ``at`` and fixed at ``root``."""
    xs = _places(prongs[1], root)
    return _press(xs, [_bending(_cuts(part, xs)) for part in prongs], bounds(prongs[1])[0], at)


def _places(prong: m3.Manifold, root: float) -> np.ndarray:
    """Where to cut across it: from its root, where it bends most, inward to its end."""
    return np.arange(root - 0.01, bounds(prong)[0], -_STEP)[::-1]


def _press(xs: np.ndarray, prongs: Sequence[np.ndarray], start: float, at: float) -> Press:
    """Each prong is given by what ``_bending`` says of its cuts at ``xs``."""
    arm, give, tips, most = np.clip(xs - at, 0, None), 0.0, 0.0, 0.0               # for 1 N, times the stiffness
    for second, outermost in prongs:
        bent = arm / second * np.where(xs == xs[-1], _STEP / 2, _STEP)
        give, tips = give + (bent * arm).sum(), tips + (bent * (xs - start)).sum()
        most = max(most, (arm * outermost / second).max())
    return Press(SOFT / give, most / give, tips / give)


def _cuts(part: m3.Manifold, xs: np.ndarray) -> list[m3.CrossSection]:
    """``part`` cut across at each of ``xs``, seen along x: y to the right, z up."""
    upright = part.transform(_STAND_UP)
    return [upright.slice(x) for x in xs]


def _bending(cuts: list[m3.CrossSection]) -> np.ndarray:
    """For each cut its second moment of area for bending in y, and how far the outermost plastic is from the middle."""
    found = []
    for cut in cuts:
        area = first = second = 0.0
        for ring in cut.to_polygons():
            (y, z), (y2, z2) = np.transpose(ring), np.transpose(np.roll(ring, -1, axis=0))
            turn = y * z2 - y2 * z
            area, first = area + turn.sum() / 2, first + ((y + y2) * turn).sum() / 6
            second += ((y**2 + y * y2 + y2**2) * turn).sum() / 12
        left, _, right, _ = cut.bounds()
        found.append((second - first**2 / area, max(right - first / area, first / area - left)))
    return np.transpose(found)


def _gap(cut: m3.CrossSection, wall: m3.CrossSection) -> float:
    """How far the prong can move in y before it touches the wall, to 0.01; 1 if it can move further than that."""
    free, stuck = 0.0, 1.0
    while stuck - free > 0.01:
        middle = (free + stuck) / 2
        free, stuck = (middle, stuck) if (cut.translate([middle, 0]) ^ wall).area() < 1e-4 else (free, middle)
    return stuck


def _width(cut: m3.CrossSection) -> float:
    """How wide a prong is at half its height."""
    _, low, _, high = cut.bounds()
    halfway = cut ^ m3.CrossSection.square([2 * FAR, 0.02]).translate([-FAR, (low + high) / 2])
    left, _, right, _ = halfway.bounds()
    return 0.0 if halfway.is_empty() else right - left
