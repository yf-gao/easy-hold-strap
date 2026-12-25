"""Room for screw 3 in the closed clamp."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from easyholdstrap.grip import Jaws
from easyholdstrap.joint import HEAD_R
from easyholdstrap.pocket import Pocket
from easyholdstrap.screws import plain_screw
from easyholdstrap.shapes import FAR, box, clash


def screw_fits(pocket: Pocket, parts: Jaws, close: float) -> bool:
    """Whether screw 3 has room, its head on the upper jaw, when the clamp is closed by ``close`` and that jaw tilted.

    It is tried in many places, all seen from the upper jaw: moved along y, and tilted against it over the head's edge.
    """
    (x, y, seat), angle = pocket.screw3[:, 3], close / parts.arm
    near = box((x - 10, x + 10), (y - 10, y + 10), (-FAR, FAR))
    upper, lower = parts.upper ^ near, replace(parts, upper=parts.lower ^ near).turned(-angle)
    for tilt in np.arange(0, angle + 0.05, 0.02):
        screw = plain_screw().rotate([-np.degrees(tilt), 0, 0]).translate([x, y, seat + HEAD_R * np.sin(tilt) + 0.01])
        for aside in np.arange(-0.8, 0.81, 0.1):
            here = screw.translate([0, aside, 0])
            if clash(here, upper) < 1e-3 and clash(here, lower) < 1e-3:
                return True
    return False
