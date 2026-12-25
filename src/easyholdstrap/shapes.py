"""Frames and the basic shapes every part is built from. Lengths are in mm, angles in degrees."""

from __future__ import annotations

import manifold3d as m3
import numpy as np

FAR = 200.0                     # further than any part reaches: the size of a cut that goes right through
X_UP = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]], dtype=float)        # makes x, y, z into z, x, y


def frame(x, y, z, origin) -> np.ndarray:
    """The 3x4 transform that takes a shape's own axes to ``x``, ``y``, ``z`` and its origin to ``origin``."""
    return np.column_stack([x, y, z, origin]).astype(float)


def then(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """One 3x4 transform that applies ``inner`` and then ``outer``."""
    return np.column_stack([outer[:, :3] @ inner[:, :3], outer[:, :3] @ inner[:, 3] + outer[:, 3]])


def undone(at: np.ndarray) -> np.ndarray:
    """The 3x4 transform that takes back ``at``, which must only turn and move."""
    turn = at[:, :3].T
    return np.column_stack([turn, -turn @ at[:, 3]])


def cyl(r: float, z0: float, z1: float, n: int = 72) -> m3.Manifold:
    """A cylinder of radius ``r`` on the z axis, from ``z0`` to ``z1``, with ``n`` sides."""
    return m3.Manifold.cylinder(z1 - z0, r, quality=n).translate([0, 0, z0])


def box(x, y, z) -> m3.Manifold:
    """A box from its (low, high) limits along each axis."""
    return m3.Manifold.cube([x[1] - x[0], y[1] - y[0], z[1] - z[0]]).translate([x[0], y[0], z[0]])


def hexagon(across_flats: float, z0: float, z1: float) -> m3.Manifold:
    """A hexagonal prism on the z axis, from ``z0`` to ``z1``, with two of its flats facing ±x."""
    a, r = np.radians(np.arange(6) * 60 + 30), across_flats / np.sqrt(3)
    return m3.CrossSection([np.column_stack([r * np.cos(a), r * np.sin(a)])]).extrude(z1 - z0).translate([0, 0, z0])


def bounds(s: m3.Manifold) -> np.ndarray:
    """``s``'s bounding box: low x, y, z, then high x, y, z."""
    return np.array(s.bounding_box())


def vertices(s: m3.Manifold) -> np.ndarray:
    """``s``'s vertices, one per row."""
    return np.asarray(s.to_mesh().vert_properties, float)[:, :3]


def sections(s: m3.Manifold, xs) -> np.ndarray:
    """The bounding box of ``s`` where it is cut across at each of these places along x: low y, z, then high y, z."""
    upright = s.transform(X_UP)
    return np.array([upright.slice(float(x)).bounds() for x in xs])


def clash(a: m3.Manifold, b: m3.Manifold) -> float:
    """The volume in mm³ that ``a`` and ``b`` share."""
    p, q = bounds(a), bounds(b)
    if (p[:3] > q[3:]).any() or (q[:3] > p[3:]).any():          # boxes apart: no need for the Boolean
        return 0.0
    return (a ^ b).volume()
