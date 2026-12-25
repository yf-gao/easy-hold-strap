"""The toothed joint, the same in every holder ever printed: its sizes, the screw's and the key's, and its teeth.

Two rings of radial ridges face each other and are held together by one screw. Lengths are in mm, angles in degrees.
No option changes these sizes; only the clearances in ``Fit`` can change.
"""

from __future__ import annotations

import manifold3d as m3
import numpy as np

from easyholdstrap.fit import Fit

RING_IN, RING_OUT, TEETH, FLATTEN = 7.8, 14.2, 36, 0.95
TOOTH = RING_OUT * np.tan(np.pi / TEETH) * FLATTEN          # 1.18, the height at the rim
DISC_R = 15.0
CLEAR_R = 5.35                                              # a hole the screw passes through
SCREW_R, SCREW_LEN, HEAD_R, HEAD_H, SOCKET_AF, SOCKET_FLOOR = 5.0, 13.5, 8.0, 5.0, 8.3, 1.5
KEY_SHAFT_R, KEY_SHAFT, GRIP_H = 5.6, 33.0, 12.0


def gap(fit: Fit) -> float:
    """The distance between the two rings' root planes when the joint is closed."""
    return TOOTH + fit.teeth_mm


def tooth_ring(phase: float) -> m3.Manifold:
    """36 radial ridges on z = 0 pointing up; ``phase`` 0 or 0.5 of a tooth."""
    ridges, half = [], np.pi / TEETH
    for i in range(TEETH):
        mid, points = 2 * np.pi * (i + phase) / TEETH, []
        for r in (RING_IN, RING_OUT):
            top = r * np.tan(half) * FLATTEN
            for a, z in ((mid - half, 0), (mid + half, 0), (mid, top), (mid - half, -0.6), (mid + half, -0.6)):
                points.append([r * np.cos(a), r * np.sin(a), z])
        ridges.append(m3.Manifold.hull_points(np.array(points)))
    return m3.Manifold.batch_boolean(ridges, m3.OpType.Add)
