"""The handle of a solid in the utensil frame: its middle line, and its sizes as a calliper shows them, in mm."""

from __future__ import annotations

import manifold3d as m3
import numpy as np

from easyholdstrap.shapes import bounds, sections

_STEP, _SMOOTHED = 1.0, 5                                   # between sections; how many make one middle


def middle_line(solid: m3.Manifold) -> tuple[np.ndarray, np.ndarray]:
    """Places along x and the middle, y and z, of the utensil at each: smoothed, and going straight on at both ends."""
    xs = np.arange(_STEP / 2, bounds(solid)[3], _STEP)
    middle = sections(solid, xs).reshape(-1, 2, 2).mean(axis=1)
    more = _SMOOTHED // 2 + 1                               # one step beyond each end is left after the smoothing
    padded = np.pad(middle, ((more, more), (0, 0)), mode="reflect", reflect_type="odd")
    smooth = np.column_stack([np.convolve(line, np.full(_SMOOTHED, 1 / _SMOOTHED), mode="valid") for line in padded.T])
    return np.r_[xs[0] - _STEP, xs, xs[-1] + _STEP], smooth


def calliper(solid: m3.Manifold, xs: np.ndarray) -> np.ndarray:
    """Width and thickness at these places along x, in rows.

    A calliper is held square to the handle. Where that slopes, an upright section is thicker than what it shows.
    """
    along, middle = middle_line(solid)
    slope = np.interp(xs, along, np.gradient(middle[:, 1], along))
    sizes = np.ptp(sections(solid, xs).reshape(-1, 2, 2), axis=1)
    return np.column_stack([sizes[:, 0], sizes[:, 1] * np.cos(np.arctan(slope))])
