"""Whether the pocket's clamp holds the handle, and how much further it could close then: an estimate with stiff parts.

The upper jaw turns about the wall on the joint's side that it hangs on, as a door does. Every answer is how far it
comes down at screw 3, in mm. A real jaw also bends, and then has to close further.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

import manifold3d as m3
import numpy as np
import trimesh
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from easyholdstrap.fit import Fit
from easyholdstrap.pocket import HELD_MM, Pocket
from easyholdstrap.shapes import FAR, bounds, box, clash, cyl
from easyholdstrap.solid import to_trimesh
from easyholdstrap.utensil import Utensil

_EVERYWHERE = (-FAR, FAR)
_INSIDE = 0.4                   # rays start this far inside the handle: it may be put a little into the plastic
_CORNERS, _SPOTS, _STEPS = 1000, 500, 5                     # more of them take 0.1 off, 0.4 for a much bent handle
_DEEP = (0.1, 0.3)                                          # so deep in the plastic a place may be; or else so deep
_STARTS = tuple(product((0.0, 0.1), (-0.02, 0.02)))         # turns of the jaw and of the handle, in radians
_SETTLED = 0.001                                            # a smaller turn of the jaw ends the search: 0.02 mm at most


@dataclass(frozen=True, eq=False)
class Jaws:
    lower: m3.Manifold          # with all the rest of the pocket
    upper: m3.Manifold
    hinge: np.ndarray           # a point on the line, along x, that the upper jaw turns about
    arm: float                  # from there to screw 3

    def turned(self, angle: float) -> m3.Manifold:
        """The upper jaw after it has turned by ``angle``, in radians."""
        return self.upper.translate(-self.hinge).rotate([np.degrees(angle), 0, 0]).translate(self.hinge)


def to_spare(utensil: Utensil, pocket: Pocket, fit: Fit, wedge: m3.Manifold | None = None) -> float | None:
    """How much further the clamp could close once it holds the handle; negative if its jaws meet first.

    ``wedge`` is the body of the mouth wedge, in the utensil frame. ``None`` if the estimate finds no answer.
    """
    parts = jaws(pocket, fit)
    if wedge is not None:
        parts = with_wedge(parts, pocket, wedge)
    close = needed(utensil, pocket, parts)
    return None if close is None else available(parts) - close


def jaws(pocket: Pocket, fit: Fit) -> Jaws:
    """The pocket taken apart where the upper jaw hangs on the joint's side."""
    inside, (x, y, _) = pocket.draft.plain(fit), pocket.screw3[:, 3]
    joint_side = bounds(pocket.slot ^ box((-10, -9), _EVERYWHERE, _EVERYWHERE))[4]
    edge = bounds(pocket.slot ^ box((-9, 25), (joint_side - 1, joint_side), _EVERYWHERE))
    ring = (cyl(7, 0.2, 1) - cyl(6, 0.2, 1)).translate([x, y, pocket.slit[1]])
    loose = (inside ^ box(_EVERYWHERE, (bounds(inside)[1] - 1, joint_side - 1), _EVERYWHERE)).decompose()
    upper = max(loose, key=lambda piece: clash(piece, ring))
    hinge = np.array([0, joint_side + 1.25, (edge[2] + edge[5]) / 2])
    return Jaws(inside - upper, upper, hinge, float(abs(y - hinge[1])))


def with_wedge(parts: Jaws, pocket: Pocket, wedge: m3.Manifold) -> Jaws:
    """The jaws when ``wedge``, in the utensil frame, lies on the lower one."""
    if wedge.is_empty():                    # with an empty one added, manifold3d 4.0.0 finds no plastic along any ray
        return parts
    lower = parts.lower + wedge.transform(pocket.to_pocket)
    return replace(parts, lower=lower.as_original())        # added up now, not again at each use


def available(parts: Jaws) -> float:
    """How far the clamp closes before its jaws meet anywhere, but for the cut that ``jaws`` made between them."""
    lower = parts.lower.trim_by_plane((0, -1, 0), 2.5 - parts.hinge[1])
    free, stuck = 0.0, 0.4
    for _ in range(12):
        angle = (free + stuck) / 2
        free, stuck = (free, angle) if clash(parts.turned(angle), lower) > 0.01 else (angle, stuck)
    return free * parts.arm


def needed(utensil: Utensil, pocket: Pocket, parts: Jaws) -> float | None:
    """How far the clamp closes before the handle has no place left where it touches nothing; ``None`` for no answer.

    A search can stop short, in a place from which it sees no way on. So there are several, and the farthest counts: the
    handle still had a place there. But not if it lies in the plastic there, which a search does not see that began so.
    """
    spots, out = _spots(utensil, pocket)
    found = [_from(start, spots, out, parts) for start in _STARTS]
    places = [(angle * parts.arm, place, parts.lower + parts.turned(angle)) for angle, place in filter(None, found)]
    for deep in _DEEP:
        core = _core(utensil, deep).transform(pocket.to_pocket)
        if clear := [close for close, place, plastic in places if clash(core.transform(place), plastic) < 0.01]:
            return max(clear)
    return None


def _core(utensil: Utensil, deep: float) -> m3.Manifold:
    """The held part of the handle, without what is less than ``deep`` inside its faces.

    Its free end is left out: where the handle tilts it may run into the wall there, and would slide out a little.
    """
    held = utensil.solid ^ box((2, HELD_MM), _EVERYWHERE, _EVERYWHERE)
    moved = [held.translate([0, y, z]) for y, z in ((-deep, 0), (deep, 0), (0, -deep), (0, deep))]
    return m3.Manifold.batch_boolean([held, *moved], m3.OpType.Intersect).as_original()


def _from(start: tuple[float, float], spots: np.ndarray, out: np.ndarray, parts: Jaws
          ) -> tuple[float, np.ndarray] | None:
    """The most the upper jaw can turn, in radians, as found from one of ``_STARTS``, and how the handle moved for it.

    It is a linear program: the largest turn at which a small move of the handle keeps every spot of it clear of the
    plastic in front of it. It is solved again from where it put both, as their turns are not so small.
    """
    angle, tilt = start
    place = _move(spots, [0, 0], [0.6 * angle, tilt, 0])                    # the handle has turned part of the way too
    spots, out = _moved(spots, out, place)
    for step in range(_STEPS):
        middle, rows, room = spots.mean(axis=0), [], []
        for part, moves in ((parts.lower, 0), (parts.turned(angle), 1)):
            at, wall, into = _ahead(part, spots, out)
            closing = -_dot(into, np.cross([1, 0, 0], wall - parts.hinge))
            rows.append(np.column_stack([into[:, 1:], np.cross(spots[at] - middle, into), moves * closing,
                                         np.full(len(at), -1)]))
            room.append(_dot(into, wall - spots[at]))
        most = 0.3 / 2**step
        # y, z, three turns, the jaw's turn, and how deep it is let into the plastic: at a price, so only if it must be
        best = linprog([0, 0, 0, 0, 0, -1, 100], np.vstack(rows), np.hstack(room),
                       bounds=[(-3, 3), (-5, 5), *[(-most, most)] * 3, (-0.3, 1), (0, None)]).x
        if best is None:
            return None
        move = _move(spots, best[:2], best[2:5])
        spots, out, place = *_moved(spots, out, move), move @ place
        angle += best[5]
        if abs(best[5]) < _SETTLED:
            break
    return (float(angle), place[:3]) if best[6] < 0.01 else None


def _ahead(part: m3.Manifold, spots: np.ndarray, out: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The plastic ahead of the spots: the numbers of those that face some, where it starts, and the way into it."""
    hits = [part.ray_cast(a, b) for a, b in zip(spots - _INSIDE * out, spots + 4 * out)]
    at = np.array([i for i, hit in enumerate(hits) if hit], dtype=int)
    wall = np.array([hits[i][0].position for i in at]).reshape(-1, 3)
    into = -np.array([hits[i][0].normal for i in at]).reshape(-1, 3)
    faces = _dot(into, out[at]) > 0.3
    return at[faces], wall[faces], into[faces]


def _move(spots: np.ndarray, yz: np.ndarray, turns: np.ndarray) -> np.ndarray:
    """The handle turns about the middle of its ``spots`` and moves."""
    middle, move = spots.mean(axis=0), np.eye(4)
    move[:3, :3] = Rotation.from_rotvec(turns).as_matrix()
    move[:3, 3] = middle + [0, *yz] - move[:3, :3] @ middle
    return move


def _moved(spots: np.ndarray, out: np.ndarray, move: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The spots and the ways out of them after this ``move``."""
    turn = move[:3, :3]
    return spots @ turn.T + move[:3, 3], out @ turn.T


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a, b)


def _spots(utensil: Utensil, pocket: Pocket) -> tuple[np.ndarray, np.ndarray]:
    """Places on the held part of the handle, the corners of its faces first of all, and the way out of it at each.

    The last 3 mm before the mouth get as many as all the rest, for a wedge may have a small tongue there. With too few
    spots over it the handle would sink through.
    """
    handle, found = utensil.solid.transform(pocket.to_pocket), []
    for start, with_corners in ((-25, True), (22, False)):
        part = to_trimesh(handle ^ box((start, 25), _EVERYWHERE, _EVERYWHERE))
        sides = (np.abs(part.face_normals[:, 0]) < 0.7) & (part.area_faces > 1e-3)
        if with_corners:
            found.append(_corners(part.triangles[sides], part.face_normals[sides]))
        more, on = trimesh.sample.sample_surface(part, _SPOTS, seed=0)
        found.append((more[sides[on]], part.face_normals[on][sides[on]]))
    spots, out = zip(*found)
    return np.vstack(spots), np.vstack(out)


def _corners(faces: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The corners of these triangles, a little inside them, but only one of those that share a place and a way out."""
    corners = (0.98 * faces + 0.02 * faces.mean(axis=1, keepdims=True)).reshape(-1, 3)
    out = np.repeat(normals, 3, axis=0)
    _, some = np.unique(np.hstack([faces.reshape(-1, 3), out]).round(2), axis=0, return_index=True)
    if len(some) > _CORNERS:
        some = np.random.default_rng(0).choice(some, _CORNERS, replace=False)
    return corners[some], out[some]
