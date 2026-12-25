"""The base plate: strapped to the palm just below the fingers, it carries the fixed half of the swing joint.

It is flat, with a soft pad under it, and is drawn in the plate frame (see ``motion``). Lengths are in mm.
"""

from __future__ import annotations

import manifold3d as m3
import numpy as np

from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit
from easyholdstrap.joint import DISC_R, tooth_ring
from easyholdstrap.motion import SWINGS, scale
from easyholdstrap.parts import Draft, Hole
from easyholdstrap.shapes import FAR, box, cyl, frame

HOLE_FLOOR, HUB_TOP = 6.2, 14.3                             # bottom of screw 1's hole; root plane of the teeth
TOP = 7.4                                                   # of the flat part, round the hub
_BOTTOM, _CORNER_R = 4.4, 8.0                               # the underside is this far off the skin, on the pad
_LENGTH_X, _TOWARD_WRIST = 40.0, 2.5                        # the plate's middle lies that far from the hub
_SLOT_WIDE, _SLOT_FROM_END, _SLOT_SPARE = 3.0, 6.5, 2.0     # to the slot's middle; the slot's straight part is longer
                                                            # than the strap is wide
_UNDER_DISCS = 29.5                                         # nearer to the swing axis a strap may have no room
_TICKS_Z = 13.9
PALM_RANGE, _STRAP_RANGE = (60, 110), (15, 25)
_X, _Y, _Z = np.eye(3)
_AS_DRAWN = frame(_X, _Y, _Z, [0, 0, 0])


def hub_on_palm(palm_width_mm: float) -> tuple[float, float]:
    """Where the swing axis is, x and y in the hand frame.

    Its x puts the plate's edge at the same share of every palm, short of the crease where the fingers bend.

    Its y is 0, the plate's middle, where the plate is long enough. The strap comes up through the slot on the thumb's
    side and is folded over the end of the plate, and the second joint's discs sweep over that side, 0.8 above the
    plate. Up to 29.3 from the swing axis they leave less than 2.5, the thickness of a thick strap. A shorter plate has
    its slot nearer than that, so the axis moves toward the little finger, where nothing comes over the slot, until the
    slot begins at 29.5. That still leaves 1.5 of the shortest plate between the hub and the slot on that side.
    """
    slot_begins = _slot_out(palm_width_mm) - _SLOT_WIDE / 2
    return 46.5 * palm_width_mm / 80 - 17.5, max(_UNDER_DISCS - slot_begins, 0.0)


def strap_slots(palm_width_mm: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """The middles of the two slots for the strap, the thumb's side first: x and y of each in the plate frame."""
    _, off_middle = hub_on_palm(palm_width_mm)
    out = _slot_out(palm_width_mm)
    return (-_TOWARD_WRIST, -out - off_middle), (-_TOWARD_WRIST, out - off_middle)


def plate(palm_width_mm: float, fit: Fit, strap_mm: float = 25.0) -> Draft:
    """The plate for a palm and a strap of these widths. Its joint is the same in every plate."""
    check_palm_width(palm_width_mm)
    _check("strap width", strap_mm, _STRAP_RANGE, "and use a strap that wide")
    half_x, half_y = _LENGTH_X / 2, _length_y(palm_width_mm) / 2
    body = m3.Manifold.batch_hull([
        cyl(_CORNER_R, _BOTTOM, TOP).translate([x * (half_x - _CORNER_R), y * (half_y - _CORNER_R), 0])
        for x in (1, -1) for y in (1, -1)])
    _, off_middle = hub_on_palm(palm_width_mm)
    body, slot = body.translate([-_TOWARD_WRIST, -off_middle, 0]), (strap_mm + _SLOT_SPARE) / 2
    for x, y in strap_slots(palm_width_mm):
        body -= _slot(slot).translate([x, y, 0])
    teeth = frame(_X, _Y, _Z, [0, 0, HUB_TOP])
    body += cyl(DISC_R, _BOTTOM + 1, HUB_TOP) + tooth_ring(0).transform(teeth)
    return Draft(body, _AS_DRAWN, teeth=(teeth,), marks=scale(_AS_DRAWN, SWINGS, 0, _TICKS_Z),
                 holes=(Hole(frame(_X, -_Y, -_Z, [0, 0, HUB_TOP]), HUB_TOP - HOLE_FLOOR),))


def _slot(half: float) -> m3.Manifold:
    """What a slot for the strap cuts out, round its own middle: straight for ``half`` to either side, so that the strap
    lies flat in it, and then a round end.

    A square end would be a sharp corner in the strip that carries the strap, and such a strip tears from there.
    """
    r = _SLOT_WIDE / 2
    return m3.Manifold.batch_hull([cyl(r, -FAR, FAR).translate([x, 0, 0]) for x in (-half, half)])


def check_palm_width(palm_width_mm: float) -> None:
    _check("palm width", palm_width_mm, PALM_RANGE, "measured across the palm without the thumb")


def _length_y(palm_width_mm: float) -> float:
    return min(max(0.86 * palm_width_mm, 62.0), 80.0)


def _slot_out(palm_width_mm: float) -> float:
    """How far each slot's middle is from the plate's."""
    return _length_y(palm_width_mm) / 2 - _SLOT_FROM_END


def _check(name: str, value: float, limits: tuple[float, float], hint: str) -> None:
    low, high = limits
    if not low <= value <= high:
        raise Refused(f"The {name} is {value:g} mm; choose a number from {low} to {high} mm, {hint}.")
