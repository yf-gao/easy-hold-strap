"""The first prints: one toothed joint as two short arms, one screw and the key.

Arm A's round end stands in for the base plate's hub, with the same height and hole; arm B's stands in for the link's
foot. They show whether the thread and the teeth work before anything else is printed. The bars only hold the joint and
the weight, so they are as small as that allows. Lengths are in mm.
"""

from __future__ import annotations

import manifold3d as m3
import numpy as np

from easyholdstrap.fit import Fit
from easyholdstrap.joint import CLEAR_R, DISC_R, tooth_ring
from easyholdstrap.parts import Draft, Hole
from easyholdstrap.screws import key, screw
from easyholdstrap.shapes import FAR, box, cyl, frame

_X, _Y, _Z = np.eye(3)
_AS_DRAWN = frame(_X, _Y, _Z, [0, 0, 0])
_UPSIDE_DOWN = frame(_X, -_Y, -_Z, [0, 0, 0])
_A_THICK, _HOLE_DEPTH = 9.9, 8.1                            # as the plate at its hub: 1.8 is left under the hole
_B_THICK = 5.0
_BAR_A = (55.0, 20.0, 6.0)                                  # from the joint's axis, across, thick: for the clamp
_BAR_B = (86.0, 14.0, _B_THICK)
_WEIGHT_AT, _WEIGHT_HOLE_R = 80.0, 3.0                      # 2 kg hung there turn the joint with 1.6 N·m


def _bar(length: float, width: float, thick: float) -> m3.Manifold:
    """An arm's bar, from the joint's axis along +x."""
    return box((0, length), (-width / 2, width / 2), (0, thick))


def test_pieces(fit: Fit) -> dict[str, Draft]:
    """The four pieces by file name, one of each to print."""
    a_top, b_top = frame(_X, _Y, _Z, [0, 0, _A_THICK]), frame(_X, _Y, _Z, [0, 0, _B_THICK])
    arm_a = (cyl(DISC_R, 0, _A_THICK) + _bar(*_BAR_A).rotate([0, 0, 180])
             + tooth_ring(0).transform(a_top))
    arm_b = (cyl(DISC_R, 0, _B_THICK) + _bar(*_BAR_B)
             + tooth_ring(0.5).transform(b_top) - cyl(CLEAR_R, -FAR, FAR)
             - cyl(_WEIGHT_HOLE_R, -FAR, FAR).translate([_WEIGHT_AT, 0, 0]))
    return {"test-arm-a": Draft(arm_a, _AS_DRAWN, teeth=(a_top,),
                                holes=(Hole(frame(_X, -_Y, -_Z, [0, 0, _A_THICK]), _HOLE_DEPTH),)),
            "test-arm-b": Draft(arm_b, _AS_DRAWN, teeth=(b_top,)), **screw_and_key(fit)}


def screw_and_key(fit: Fit) -> dict[str, Draft]:
    """The two parts that the test pieces share with every holder. Finish them for the right hand, whoever wears it."""
    return {"screw": Draft(screw(), _UPSIDE_DOWN), "key": Draft(key(fit), _UPSIDE_DOWN)}
