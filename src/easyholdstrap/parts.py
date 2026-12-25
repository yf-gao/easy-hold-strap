"""How every part is described before it is finished, and the one step that finishes it for either hand.

A ``Draft`` is always drawn for a right hand. Its threads and marks are only listed, not cut: a left hand's part is the
mirror image of the right one, but its threads must stay right-handed and its numbers readable, so the body is mirrored
first and they are cut after that. Lengths are in mm. A frame is a 3x4 transform, as in ``shapes``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import manifold3d as m3
import numpy as np

from easyholdstrap.fit import Fit
from easyholdstrap.joint import SCREW_R
from easyholdstrap.screws import PITCH, threaded_hole
from easyholdstrap.shapes import box, cyl

Side = Literal["left", "right"]

_OTHER_HAND, _TURN_X = np.diag([1.0, -1.0, 1.0]), np.diag([-1.0, 1.0, 1.0])
_ENGRAVED_MM = 0.5
_TICK_MM = 0.8
_TALL, _WIDE, _STROKE, _BETWEEN = 3.5, 2.2, 0.6, 0.8        # of a digit; the last is the space to the next one
_LEFT, _RIGHT = (-_WIDE / 2, -_WIDE / 2 + _STROKE), (_WIDE / 2 - _STROKE, _WIDE / 2)
_LOWER, _UPPER = (0.0, (_TALL + _STROKE) / 2), ((_TALL - _STROKE) / 2, _TALL)
_ACROSS = (-_WIDE / 2, _WIDE / 2)
_STROKES = {                                                # the seven strokes of a digit: limits along x and y
    "bottom": (_ACROSS, (0.0, _STROKE)), "middle": (_ACROSS, ((_TALL - _STROKE) / 2, (_TALL + _STROKE) / 2)),
    "top": (_ACROSS, (_TALL - _STROKE, _TALL)), "lower left": (_LEFT, _LOWER), "upper left": (_LEFT, _UPPER),
    "lower right": (_RIGHT, _LOWER), "upper right": (_RIGHT, _UPPER)}
_LEFT_OUT = {"0": {"middle"}, "3": {"lower left", "upper left"}, "6": {"upper right"}, "9": {"lower left"}}


@dataclass(frozen=True, eq=False)
class Hole:
    """A threaded hole."""

    at: np.ndarray                  # (3,4): the opening is the origin, +z goes into the part
    depth_mm: float


@dataclass(frozen=True, eq=False)
class Mark:
    """A number or a tick of a scale, engraved 0.5 deep."""

    at: np.ndarray                  # (3,4): x is the reading direction, y up, z out of the surface
    text: str                       # digits, or "" for a tick 0.8 wide, along y from the origin
    length_mm: float = 1.5          # of a tick; digits ignore it


@dataclass(frozen=True, eq=False)
class Draft:
    """A part before its threads and marks are cut."""

    body: m3.Manifold               # right hand; solid where threads will go
    print_pose: np.ndarray          # (3,4): turns the part the way it is printed
    holes: tuple[Hole, ...] = ()
    marks: tuple[Mark, ...] = ()
    teeth: tuple[np.ndarray, ...] = ()      # (3,4) each: +z is the way the teeth point
    ties: tuple[m3.Manifold, ...] = ()      # right hand; they carry the part while it is printed, and are cut then

    def plain(self, fit: Fit) -> m3.Manifold:
        """The right-hand part in use, with smooth holes and no marks, for checks that only need the room it takes."""
        solid = self.body
        for hole in self.holes:
            solid -= cyl(SCREW_R + fit.thread_mm, -PITCH, hole.depth_mm).transform(hole.at)
        return solid

    def placed(self, hand: Side) -> Draft:
        """The part for ``hand``: for a left one the body is mirrored in y, and every frame is still right-handed."""
        if hand == "right":
            return self
        turned = _OTHER_HAND @ self.print_pose[:, :3] @ _OTHER_HAND
        return Draft(body=self.body.mirror([0, 1, 0]),
                     print_pose=np.column_stack([turned, _OTHER_HAND @ self.print_pose[:, 3]]),
                     holes=tuple(replace(hole, at=_on_other_hand(hole.at)) for hole in self.holes),
                     marks=tuple(replace(mark, at=_on_other_hand(mark.at)) for mark in self.marks),
                     teeth=tuple(_on_other_hand(at) for at in self.teeth),
                     ties=tuple(tie.mirror([0, 1, 0]) for tie in self.ties))

    def finished(self, fit: Fit, hand: Side = "right") -> m3.Manifold:
        """The part as it is printed for ``hand``: with ties, threads and marks, still in its own frame."""
        part = self.placed(hand)
        solid = part.body
        for tie in part.ties:
            solid += tie
        for hole in part.holes:
            solid -= threaded_hole(hole.depth_mm, fit).transform(hole.at)
        for mark in part.marks:
            shape = glyph(mark.text) if mark.text else box((-_TICK_MM / 2, _TICK_MM / 2), (0, mark.length_mm), (0, 1))
            solid -= shape.translate([0, 0, -_ENGRAVED_MM]).transform(mark.at)
        return solid


def _on_other_hand(at: np.ndarray) -> np.ndarray:
    """``at`` moved to the mirrored part. Its own x is turned round, which keeps the frame right-handed."""
    return np.column_stack([_OTHER_HAND @ at[:, :3] @ _TURN_X, _OTHER_HAND @ at[:, 3]])


def glyph(text: str) -> m3.Manifold:
    """``text`` in seven-stroke digits (0, 3, 6 and 9, all a scale needs), y up, centred on x = 0, from z = 0 to 1."""
    step = _WIDE + _BETWEEN
    strokes = [box(x, y, (0, 1)).translate([(i - (len(text) - 1) / 2) * step, 0, 0])
               for i, digit in enumerate(text) for name, (x, y) in _STROKES.items() if name not in _LEFT_OUT[digit]]
    return m3.Manifold.batch_boolean(strokes, m3.OpType.Add)
