"""The printed screw that locks a joint, the threaded hole it turns in, and the key that turns it.

The screw's own frame has the head's underside on z = 0 and the shaft going down. Lengths are in mm.

**The thread** is a single-start, coarse, right-handed thread. Its radial profile (a trapezoid wave, a crest and a
root with a flat 1/8 of the pitch wide each, 0.54 of the pitch deep) is one ``CrossSection`` with 48 points per turn,
extruded with a twist of ``+360° · length / pitch``. A positive twist turns the section counter-clockwise going up,
which is a right-handed helix.
"""

from __future__ import annotations

import manifold3d as m3
import numpy as np

from easyholdstrap.fit import Fit
from easyholdstrap.joint import (GRIP_H, HEAD_H, HEAD_R, KEY_SHAFT, KEY_SHAFT_R, SCREW_LEN, SCREW_R, SOCKET_AF,
                                 SOCKET_FLOOR)
from easyholdstrap.shapes import cyl, hexagon

PITCH = 2.5
_DEPTH_RATIO = 0.54             # thread depth as a fraction of the pitch
_FLAT_RATIO = 0.125             # the flat of a crest and of a root, as a fraction of the pitch
_POINTS_PER_TURN = 48
_FUSE_MM = 1.0                  # the thread starts this far inside the head, so that the two are one solid
_GRIP_MEAN_R, _SCALLOP, _SCALLOPS = 12.2, 0.07, 6       # the key's grip: its radius and its finger hollows


def _profile(major_radius: float, depth: float) -> np.ndarray:
    """The thread's section: crest centred on +x, ``_POINTS_PER_TURN`` points counter-clockwise, (n, 2)."""
    turn = np.arange(_POINTS_PER_TURN) / _POINTS_PER_TURN                   # the fraction of a turn = of a pitch
    from_crest = np.abs((turn + 0.5) % 1.0 - 0.5)                           # 0 at the crest's centre, 0.5 at the root's
    flank = (_FLAT_RATIO / 2, 0.5 - _FLAT_RATIO / 2)
    fraction = np.clip((from_crest - flank[0]) / (flank[1] - flank[0]), 0.0, 1.0)
    radius = major_radius - depth * fraction
    angle = 2 * np.pi * turn
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])


def thread_rod(diameter_mm: float, pitch_mm: float, length_mm: float) -> m3.Manifold:
    """A right-handed threaded rod of major ``diameter_mm`` and ``pitch_mm``, axis +z, from z = 0 to ``length_mm``.

    The crest is on +x at z = 0 and turns counter-clockwise (seen from +z) as z rises.
    """
    section = m3.CrossSection([_profile(diameter_mm / 2, _DEPTH_RATIO * pitch_mm)])
    turns = length_mm / pitch_mm
    return section.extrude(length_mm, n_divisions=int(np.ceil(_POINTS_PER_TURN * turns)),
                           twist_degrees=360.0 * turns)


def _headed(shaft: m3.Manifold) -> m3.Manifold:
    """``shaft`` under the screw's head, with the key's socket in the head."""
    return cyl(HEAD_R, 0, HEAD_H) + shaft - hexagon(SOCKET_AF, SOCKET_FLOOR, HEAD_H + 1)


def screw() -> m3.Manifold:
    """The screw that locks either joint."""
    return _headed(thread_rod(2 * SCREW_R, PITCH, SCREW_LEN + _FUSE_MM).translate([0, 0, -SCREW_LEN]))


def plain_screw() -> m3.Manifold:
    """The screw without its thread, for checks that only need the room it takes."""
    return _headed(cyl(SCREW_R, -SCREW_LEN, _FUSE_MM))


def threaded_hole(depth_mm: float, fit: Fit) -> m3.Manifold:
    """The tool that cuts the screw's hole, ``depth_mm`` deep: it opens on z = 0 and goes along +z.

    It starts one pitch before the opening, so that the thread runs right out of the face.
    """
    diameter = 2 * (SCREW_R + fit.thread_mm)
    return thread_rod(diameter, PITCH, depth_mm + PITCH).translate([0, 0, -PITCH])


def _grip() -> m3.Manifold:
    """The key's knob, with six shallow hollows for the fingers."""
    angle = np.linspace(0, 2 * np.pi, 16 * _SCALLOPS, endpoint=False)
    radius = _GRIP_MEAN_R * (1 + _SCALLOP * np.cos(_SCALLOPS * angle))
    outline = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    return m3.CrossSection([outline]).extrude(GRIP_H).translate([0, 0, KEY_SHAFT - 1])


def key(fit: Fit) -> m3.Manifold:
    """The removable key: its z = 0 rests on the screw's head, its hexagon reaching down into the socket."""
    bit = hexagon(SOCKET_AF - fit.key_mm, SOCKET_FLOOR + 0.2 - HEAD_H, 1)
    return bit + cyl(KEY_SHAFT_R, 0, KEY_SHAFT) + _grip()
