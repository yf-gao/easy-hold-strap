"""The link: its foot turns on the plate (swing), and its lug carries the fixed half of the tilt joint.

No size of the palm or the utensil changes it. It is drawn in the link frame (see ``motion``). Lengths are in mm.
"""

from __future__ import annotations

import manifold3d as m3
import numpy as np

from easyholdstrap.fit import Fit
from easyholdstrap.joint import CLEAR_R, DISC_R, HEAD_R, RING_OUT, gap, tooth_ring
from easyholdstrap.motion import TILT_Z, TILTS, on_rim, scale
from easyholdstrap.parts import Draft, Hole, Mark
from easyholdstrap.plate import HUB_TOP
from easyholdstrap.shapes import FAR, box, cyl, frame

FOOT_THICK = 5.0
LUG = (16.0, 22.0)                                          # its limits along the tilt axis; its teeth stand on 22
LUG_FLOOR = 14.5                                            # bottom of screw 2's hole
_BOSS_FROM, _BOSS_R = 13.5, 9.0                             # behind the lug, for the depth of that hole
_FOOT_R = 14.0                                              # of the foot where it reaches out to the lug
_HEAD_ROOM = 1.3                                            # round screw 1's head
_PLATE_ROOM = 0.8                                           # round the plate's hub, below the foot
_TICKS_FROM, _TILT_0_DEG = 21.7, 20.0                       # along the tilt axis; at 20 the last tick misses the flat
_POINTER_LENGTH, _POINTER_FROM = 3.0, 0.4                   # from the root plane of the foot's teeth
_SLOPE = 3.0                                                # of the slope in the corner between the foot and the lug:
                                                            # how far it goes along each of them
_X, _Y, _Z = np.eye(3)


def _slope(top: float) -> m3.Manifold:
    """What fills the inside corner between the foot's upper side, at ``top``, and the back of the lug.

    A push on the utensil's tip from the side bends the lug against the foot, and a sharp corner there is where printed
    plastic starts to crack. The slope stands at 45 degrees, so it is printed without support, and it ends 3 mm short
    of the room for screw 1's head. It reaches a little into the foot and the lug, to be one piece with them.
    """
    back, into = -LUG[0], 1.0
    outline = [(back + _SLOPE, top), (back, top + _SLOPE), (back - into, top + _SLOPE), (back - into, top - into),
               (back + _SLOPE, top - into)]
    return m3.Manifold.hull_points(np.array([[x, y, z] for x in (-DISC_R, DISC_R) for y, z in outline], dtype=float))


def link(fit: Fit) -> Draft:
    """The link, with its teeth as far from the plate's as ``fit`` says."""
    foot = HUB_TOP + gap(fit)
    top = foot + FOOT_THICK
    foot_disc, lug_disc = frame(_X, -_Y, -_Z, [0, 0, foot]), frame(_X, _Z, -_Y, [0, 0, TILT_Z])
    lug_teeth = frame(_X, _Z, -_Y, [0, -LUG[1], TILT_Z])

    reach = m3.Manifold.batch_hull([cyl(_FOOT_R, foot, top), box((-DISC_R, DISC_R), (-LUG[1], -LUG[0]), (foot, top))])
    lug = cyl(DISC_R, *LUG).transform(lug_disc)
    body = cyl(DISC_R, foot, top) + reach + lug + cyl(_BOSS_R, _BOSS_FROM, LUG[1]).transform(lug_disc)
    body += _slope(top) ^ m3.Manifold.batch_hull([reach, lug])
    body -= cyl(DISC_R + _PLATE_ROOM, -FAR, foot)
    body += tooth_ring(0.5).transform(foot_disc) + tooth_ring(0).transform(lug_teeth)
    body -= cyl(CLEAR_R, 0, FAR) + cyl(HEAD_R + _HEAD_ROOM, top, FAR)
    body = body.trim_by_plane([0, 0, -1], -(TILT_Z + RING_OUT + 0.1))       # a flat to print it on

    pointer = Mark(on_rim(foot_disc, -90, -_POINTER_FROM), "", _POINTER_LENGTH)         # at +y, away from the pocket
    return Draft(body, print_pose=frame(_X, -_Y, -_Z, [0, 0, 0]), teeth=(foot_disc, lug_teeth),
                 holes=(Hole(frame(_X, -_Z, _Y, [0, -LUG[1], TILT_Z]), LUG[1] - LUG_FLOOR),),
                 marks=(*scale(lug_disc, TILTS, _TILT_0_DEG, _TICKS_FROM), pointer))
