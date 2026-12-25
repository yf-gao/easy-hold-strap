"""Checks and handles shared by the tests of the parts."""

from __future__ import annotations

from functools import cache

import manifold3d as m3
import numpy as np

from easyholdstrap.fit import Fit
from easyholdstrap.holder import Holder, build_holder
from easyholdstrap.parts import Draft, Side
from easyholdstrap.shapes import bounds, box, cyl
from easyholdstrap.utensil import Utensil, example_fork


def assert_prints_well(draft: Draft, *, teeth: int, holes: int) -> None:
    """In the print pose, teeth and the openings of threaded holes face up or sideways, never down onto support.

    ``teeth`` and ``holes`` are how many toothed faces and threaded holes the part has: one that the draft forgot to
    list would go unchecked.
    """
    assert (len(draft.teeth), len(draft.holes)) == (teeth, holes)
    turn = draft.print_pose[:, :3]
    assert all((turn @ at[:, 2])[2] >= -0.01 for at in draft.teeth)
    assert all((turn @ -hole.at[:, 2])[2] >= -0.01 for hole in draft.holes)


def bar(width: float, thick: float) -> Utensil:
    """A plain straight handle, 170 long, with nothing on its end."""
    solid = box((0, 170), (-width / 2, width / 2), (-thick / 2, thick / 2))
    return Utensil(f"{width:g} x {thick:g} bar", "fork", solid, 170.0)


def curved(width_end: float, width_60: float, thick: float, radius: float, edge: float = 0) -> Utensil:
    """A handle, 180 long, that is bent with ``radius`` and changes width over its first 60 mm.

    Its edges are square, or rounded with the radius ``edge``.
    """
    xs = np.linspace(0, 180, 90)

    def section(w: float) -> m3.Manifold:
        if not edge:
            return box((-0.01, 0.01), (-w / 2, w / 2), (-thick / 2, thick / 2))
        disc = cyl(edge, -0.01, 0.01, 24).rotate([0, 90, 0])
        return m3.Manifold.batch_hull([disc.translate([0, y, z]) for y in (edge - w / 2, w / 2 - edge)
                                       for z in (edge - thick / 2, thick / 2 - edge)])

    slabs = [section(w).translate([x, 0, -(x - 25) ** 2 / (2 * radius)])
             for x, w in zip(xs, np.interp(xs, [0, 60], [width_end, width_60]))]
    solid = m3.Manifold.batch_boolean([m3.Manifold.batch_hull([a, b]) for a, b in zip(slabs, slabs[1:])], m3.OpType.Add)
    return Utensil(f"{width_end:g} to {width_60:g} curved {radius:g}{' rounded' * bool(edge)}", "spoon",
                   solid.translate([-bounds(solid)[0], 0, 0]).as_original(), 180.0)


def drawn(name: str, places: dict[float, tuple[float, float]], thick: float) -> Utensil:
    """A handle in straight stretches; ``places`` gives its width and its height by the distance from its end."""
    ends = [box((x, x + 0.01), (-w / 2, w / 2), (z - thick / 2, z + thick / 2)) for x, (w, z) in places.items()]
    solid = m3.Manifold.batch_boolean([m3.Manifold.batch_hull([a, b]) for a, b in zip(ends, ends[1:])], m3.OpType.Add)
    return Utensil(name, "spoon", solid.as_original(), float(max(places)))


FORK, BENT = example_fork(), curved(17, 12, 2, 200)         # one that needs nothing, and one that needs the wedge


def holder(u: Utensil = FORK, hand: Side = "right", roll: float = 0, palm: float = 80) -> Holder:
    """The usual holder for this handle. It is built once for all tests, for that takes up to two seconds."""
    return _built(u, hand, roll, palm)


@cache
def _built(u: Utensil, hand: Side, roll: float, palm: float) -> Holder:
    return build_holder(u, hand=hand, palm_width_mm=palm, roll_deg=roll, fit=Fit())
