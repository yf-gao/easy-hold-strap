"""A standard hand, for warnings and for the picture: real palms, fingers and thumbs differ, and real ones move.

It is a right hand with slightly bent fingers, made of rounded rods and scaled to the palm's width. It is drawn in the
hand frame: x toward the fingers, y toward the little finger, z out of the palm; the origin is at the palm's centre, on
the skin. Lengths are in mm.
"""

from __future__ import annotations

from functools import lru_cache

import manifold3d as m3
import numpy as np

from easyholdstrap.plate import TOP, hub_on_palm, strap_slots
from easyholdstrap.shapes import FAR, box, frame, undone

_DRAWN_FOR = 80.0                                           # the palm's width in the lists below
# A rod: one end, the other end, and the radius at each. The palm's four are hulled into one slab.
_PALM = [
    ((-48, -13, -13), (44, -29, -13), 12.5, 11.5), ((-48, -5, -13), (44, -10, -13), 12.5, 12.0),
    ((-48, 5, -13), (44, 10, -13), 12.5, 11.5), ((-48, 13, -13), (44, 29, -13), 12.5, 10.5)]
_PADS = [((-36, -18, -11), (2, -36, -8), 15.0, 11.0), ((-34, 19, -11), (14, 27, -10), 14.0, 12.0)]
_FOREARM = [((-50, -9, -13), (-150, -13, -15), 16.0, 22.0), ((-50, 9, -13), (-150, 13, -15), 16.0, 22.0)]
_INDEX = [((44, -30, -13), (77.8, -33, -4.5), 8.9, 8.3), ((77.8, -33, -4.5), (95.2, -34.5, 10.1), 8.3, 7.6),
          ((95.2, -34.5, 10.1), (105.9, -35.4, 24.9), 7.6, 7.0)]
_MIDDLE = [((46, -10, -13), (82.7, -10.6, -1.1), 9.1, 8.5), ((82.7, -10.6, -1.1), (99.6, -10.9, 17.7), 8.5, 7.8),
           ((99.6, -10.9, 17.7), (108.4, -11.1, 35.8), 7.8, 7.2)]
_RING = [((44, 10.5, -13), (76.7, 12.5, 1.6), 8.8, 8.2), ((76.7, 12.5, 1.6), (89.1, 13.3, 21.4), 8.2, 7.5),
         ((89.1, 13.3, 21.4), (93.6, 13.5, 39.6), 7.5, 6.9)]
_LITTLE = [((40, 29.5, -13), (64.1, 32.9, 1), 8.0, 7.4), ((64.1, 32.9, 1), (72, 34, 17.5), 7.4, 6.7),
           ((72, 34, 17.5), (74, 34.3, 32), 6.7, 6.1)]
_THUMB = [((-38, -20, -11), (-10, -47, -8), 14.0, 11.5), ((-10, -47, -8), (16, -68, -2), 11.5, 10.0),
          ((16, -68, -2), (37, -79, 5), 10.0, 8.0)]
_STRAP_THICK = 2.0
_BACK_BELOW = 10.0                                          # the palm's side of the hand is above this depth
_EVERYWHERE = (-FAR, FAR)


@lru_cache(maxsize=8)
def hand_model(palm_width_mm: float) -> m3.Manifold:
    """The hand as one solid, in the hand frame. It is kept, for every preview of the same holder needs it again."""
    rods = [_rod(*rod) for rod in _PADS + _FOREARM + _INDEX + _MIDDLE + _RING + _LITTLE + _THUMB]
    return _scaled(m3.Manifold.batch_boolean([_slab(), *rods], m3.OpType.Add), palm_width_mm)


def strap_picture(palm_width_mm: float, strap_mm: float = 25.0) -> m3.Manifold:
    """The strap round the hand and up through both slots of the plate, to be drawn and never printed: real ones bend.

    It passes between the thumb and the index finger, so its outline is that of the palm alone.
    """
    (hub_x, hub_y), ((slot_x, thumbs), (_, littles)) = hub_on_palm(palm_width_mm), strap_slots(palm_width_mm)
    low = hub_x + slot_x - strap_mm / 2
    along = low, low + strap_mm
    palm = _scaled(m3.Manifold.batch_boolean([_slab(), *(_rod(*rod) for rod in _PADS)], m3.OpType.Add), palm_width_mm)
    along_x = frame([0, 1, 0], [0, 0, 1], [1, 0, 0], [low, 0, 0])           # a flat drawing's x, y and its height
    outline = (palm ^ box(along, _EVERYWHERE, _EVERYWHERE)).transform(undone(along_x)).project().hull()
    inside, outside = (flat.extrude(strap_mm).transform(along_x) for flat in (
        outline, outline.offset(_STRAP_THICK, m3.JoinType.Round, quality=64)))
    ends, between = (box(along, (hub_y + thumbs - more, hub_y + littles + more), (-_BACK_BELOW, to_z))
                     for more, to_z in ((_STRAP_THICK / 2, TOP), (-_STRAP_THICK / 2, FAR)))
    return outside + ends - between - inside


def _rod(start, end, start_r: float, end_r: float) -> m3.Manifold:
    return m3.Manifold.batch_hull([m3.Manifold.sphere(r, 32).translate(np.array(at, float))
                                   for at, r in ((start, start_r), (end, end_r))])


def _slab() -> m3.Manifold:
    return m3.Manifold.batch_hull([_rod(*rod) for rod in _PALM])


def _scaled(solid: m3.Manifold, palm_width_mm: float) -> m3.Manifold:
    return solid.scale([palm_width_mm / _DRAWN_FOR] * 3).as_original()
