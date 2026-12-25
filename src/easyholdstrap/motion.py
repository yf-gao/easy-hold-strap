"""How the two joints move, and the marks on their rims that say where they stand.

Swing turns the link on the plate, about the direction out of the palm: 0 points the handle to the thumb's side, 90
along the fingers. Tilt turns the pocket on the link and lifts the utensil's tip away from the palm. Angles are in
degrees, lengths in mm. The frames, all for a right hand:

- plate: x toward the fingers, y toward the little finger, z out of the palm; the origin is on the swing axis.
- link: x along the handle at tilt 0, y away from the pocket, z out of the palm; the origin is on the swing axis.
- pocket: x along the handle toward the tip, y toward the link, z the link's at tilt 0; the origin is on the tilt axis.
"""

from __future__ import annotations

import numpy as np

from easyholdstrap.joint import DISC_R
from easyholdstrap.parts import Mark
from easyholdstrap.shapes import frame, then

SWINGS, TILTS = range(0, 91, 10), range(-20, 51, 10)        # the steps of the teeth that the parts have room for
TILT_Z = 23.2                                               # the tilt axis; the discs round it pass 0.8 over the plate
_NUMBER_EVERY = 30
_NUMBER_AFTER_TICK = 1.9                                    # from where a tick starts to where its number starts
_NUMBER_SUNK = 0.1                                          # a rim falls 0.23 away under a number's outer strokes


def link_in_plate(swing_deg: float) -> np.ndarray:
    """Takes the link's frame to the plate's."""
    a = np.radians(swing_deg - 90)
    return frame([np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1], [0, 0, 0])


def pocket_in_link(tilt_deg: float) -> np.ndarray:
    """Takes the pocket's frame to the link's."""
    a = np.radians(tilt_deg)
    return frame([np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)], [0, 0, TILT_Z])


def groups_in_plate(swing_deg: float, tilt_deg: float) -> dict[str, np.ndarray]:
    """Takes the frame of each group of parts that move as one to the plate's: "plate", "link" and "pocket"."""
    swung = link_in_plate(swing_deg)
    return {"plate": frame([1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]), "link": swung,
            "pocket": then(swung, pocket_in_link(tilt_deg))}


def on_rim(disc: np.ndarray, angle_deg: float, z: float, r: float = DISC_R) -> np.ndarray:
    """The frame of a mark on the rim of a joint's disc, ``angle_deg`` from the disc's x toward its y.

    ``disc`` (3,4) is the disc's own frame, with z along the joint's axis toward the part it meets. A mark starts at
    height ``z`` and goes away from that part, so that ticks lie close to the pointer on it and numbers stand on their
    ticks. ``r`` is how far from the axis the mark's flat frame lies.
    """
    a = np.radians(angle_deg)
    out, up = np.array([np.cos(a), np.sin(a), 0]), np.array([0, 0, -1])
    return then(disc, frame(np.cross(up, out), up, out, r * out - z * up))


def scale(disc: np.ndarray, degrees: range, zero_deg: float, z: float) -> tuple[Mark, ...]:
    """A tick for each of ``degrees`` and a number for every 30th, on a disc's rim; 0 is at ``zero_deg``."""
    ticks = [Mark(on_rim(disc, zero_deg + d, z), "") for d in degrees]
    numbers = [Mark(on_rim(disc, zero_deg + d, z - _NUMBER_AFTER_TICK, DISC_R - _NUMBER_SUNK), str(d))
               for d in degrees if d % _NUMBER_EVERY == 0]
    return (*ticks, *numbers)
