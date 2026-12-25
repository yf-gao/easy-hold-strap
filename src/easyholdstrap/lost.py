"""The last look at a finished utensil: whether a part of what was read got lost on the way to one solid."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from itertools import product

import manifold3d as m3
import numpy as np
from scipy.ndimage import label

from easyholdstrap.errors import Refused
from easyholdstrap.shapes import bounds
from easyholdstrap.solid import to_trimesh
from easyholdstrap.surface import areas, pieces, volumes

SPECK = 0.02                                                # a loose piece is dirt with less of the utensil than this
_WIRE = 0.1                                                 # ... and less of its surface, for it can be long and thin
_DUST = 1e-4                                                # so little of the surface is not worth a word
_POKES = 0.1                                                # or less of a piece may be outside, and it is still inside
_POINTS, _AWAY = 2000, np.array([110.0, 70.0, 400.0])       # so many show what lies inside, and this way is out of it
_NEAR_MM, _LOST = 0.5, 2e-3                                 # more of the surface than this, further off, is a part lost
_THIN_MM, _SKIN = 0.2, 0.1                                  # and so much of it a little off is a side of a thin bowl
_CELL_MM, _EMPTY = 0.5, 5e-3                                # more of the volume than this, seen in such cells, too
_CELLS = 2e7                    # no utensil needs more of them, or a hundredth of that at its surface: they get larger
_RAYS_MM, _DISORDER = 1.0, 0.03                             # more of the rays than this go in and out wrongly: refused
_WAYS = np.array([way for way in product((-1, 0, 1), repeat=3) if way > (0, 0, 0)], dtype=float)
_WAYS /= np.linalg.norm(_WAYS, axis=1)[:, None]


def left_out(solid: m3.Manifold, vertices: np.ndarray, faces: np.ndarray, aside: np.ndarray, holes: bool) -> bool:
    """Whether small loose pieces are all that the finished ``solid`` lacks of what was read. ``Refused`` if it is more.

    This is the last look, and it trusts none of the steps before. All of the surface has to lie on the solid, and as a
    body that is inside out can lie on it too, the volume has to be right as well, and what a ray meets on its way.
    """
    area = areas(vertices, faces) / areas(vertices, faces).sum()
    beside = _beside(solid, vertices, faces[aside], area[aside])
    used, area = faces[~aside], area[~aside]
    piece = pieces(used)
    far, off = (_share(partial(_off, mm), solid, vertices, used) for mm in (_NEAR_MM, _THIN_MM))
    missing, small = np.bincount(piece, area * far), np.bincount(piece, area) < _WIRE
    small &= np.abs(volumes(vertices, used, piece)) < SPECK * solid.volume()
    there = vertices[used[far < 0.5]].reshape(-1, 3)
    reach = np.r_[there.min(axis=0, initial=np.inf), there.max(axis=0, initial=-np.inf)]
    lying, corners = _lengthwise(solid, vertices[faces])
    if (missing[~small].max(initial=0) > _LOST or np.abs(bounds(solid) - reach).max() > _NEAR_MM
            or (area * off)[~small[piece]].sum() > _SKIN
            or _wrong_volume(lying, corners, holes) > _EMPTY * solid.volume() or _in_disorder(lying) > _DISORDER):
        raise Refused("A part of the utensil got lost when its surface was made into a solid; repair the model in the "
                      "program you got the file from, or make it again.")
    return bool(missing[small].max(initial=beside) > _DUST)


def _lengthwise(solid: m3.Manifold, corners: np.ndarray) -> tuple[m3.Manifold, np.ndarray]:
    """Both turned so that ``solid`` is thinnest along x and longest along z, and moved near 0, or rays miss it."""
    places = np.asarray(to_trimesh(solid).vertices)
    middle, turn = places.mean(axis=0), np.linalg.eigh(np.cov(places.T))[1]
    return solid.translate(-middle).transform(np.c_[turn.T, np.zeros(3)]), (corners - middle) @ turn


def _wrong_volume(solid: m3.Manifold, corners: np.ndarray, holes: bool) -> float:
    """How much volume ``solid`` lacks, or has too much, if triangles with these ``corners`` are its surface.

    What cannot be reached from outside without going through the surface belongs to the utensil. So this has nothing to
    do with how the solid was made: with which way the faces look, and which of them were taken for walls. A grid of
    cells is laid round the solid. Those that the surface touches are its walls, and the others are filled from outside.
    The filling runs in through holes too. Then it does not show where the solid has too much, nor what is lacking in
    the places that it got to.
    """
    low, high = bounds(solid).reshape(2, 3)
    mm = max(_CELL_MM, np.cbrt(np.prod(high - low) / _CELLS), np.sqrt(solid.surface_area() / (_CELLS / 100)))
    low, shape = low - 2.3 * mm, tuple(np.ceil((high - low) / mm + 4.6).astype(int))
    cell = np.floor((_dots(corners, 0.86 * mm) - low) / mm).astype(int)
    walls = np.zeros(shape, dtype=bool)
    walls[tuple(cell[((cell >= 0) & (cell < shape)).all(axis=1)].T)] = True
    part = label(~walls)[0]
    reached = part == part[0, 0, 0]
    part = label(~reached)[0]
    enclosed = ~walls & (part == np.bincount(part[part > 0]).argmax())          # and not what lies loose beside it
    inside = _inside(solid, low, shape, mm)
    return mm**3 * max((enclosed & ~inside).sum(), (reached & inside).sum() * (not holes))


def _dots(corners: np.ndarray, apart: float) -> np.ndarray:
    """Points on the triangles with these corners, cut in halves until no side is longer than ``apart``.

    At 0.86 of a cell no place on them is half a cell from a point, so no way from cell to cell passes between these.
    """
    done = []
    while len(corners):
        side = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2)
        large, longest = side.max(axis=1) > apart, side.argmax(axis=1)
        done.append(corners[~large])
        a, b, c = (corners[large, (longest[large] + i) % 3] for i in range(3))
        corners = np.concatenate([np.stack([a, (a + b) / 2, c], axis=1), np.stack([(a + b) / 2, b, c], axis=1)])
    return np.concatenate(done).reshape(-1, 3)


def _inside(solid: m3.Manifold, low: np.ndarray, shape: tuple[int, ...], mm: float) -> np.ndarray:
    """Which cells of the grid have their middle in ``solid``.

    A ray along each row of cells counts one more where it goes in and one less where it comes out, which also shows a
    body that is inside out.
    """
    rows = np.stack(np.mgrid[:shape[0], :shape[1]], axis=-1).reshape(-1, 2)
    start = np.c_[low[:2] + (rows + 0.5) * mm, np.full(len(rows), low[2])]
    hits = [(*row, hit.position[2], hit.normal[2]) for row, a, b in zip(rows, start, start + [0, 0, shape[2] * mm])
            for hit in solid.ray_cast(a, b)]
    x, y, height, up = np.array(hits).reshape(-1, 4).T
    deep = np.zeros(shape, dtype=np.int8)
    np.add.at(deep, (x.astype(int), y.astype(int), np.ceil((height - low[2]) / mm - 0.5).astype(int)),
              np.where(up < 0, 1, -1))
    return deep.cumsum(axis=2, dtype=np.int8) == 1


def _in_disorder(solid: m3.Manifold) -> float:
    """How many of the rays that meet ``solid``, sent the way it is thinnest, do not go in, out, in, out: their share.

    Only a body that is inside out or lies in another makes them do so. If it is thinner than two cells, there may be
    none free between its walls, and then ``_wrong_volume`` does not see it.
    """
    low, high = bounds(solid).reshape(2, 3)
    met = wrong = 0
    # they start an odd bit from its edge, for one that runs along a face can seem to go in and out there
    for y, z in product(*(np.arange(a + 0.38 * _RAYS_MM, b, _RAYS_MM) for a, b in zip(low[1:], high[1:]))):
        hits = solid.ray_cast((low[0] - 1, y, z), (high[0] + 1, y, z))
        inside = np.cumsum([1 if hit.normal[0] < 0 else -1 for hit in hits])
        met += len(hits) > 0
        wrong += bool(((inside < 0) | (inside > 1)).any())
    return wrong / max(met, 1)


def _beside(solid: m3.Manifold, vertices: np.ndarray, faces: np.ndarray, area: np.ndarray) -> float:
    """How much of the surface the largest of these pieces, all put aside, has beside ``solid``."""
    seen = np.bincount(pieces(faces), area)[pieces(faces)] > _DUST              # there can be thousands of others
    faces, area = faces[seen], area[seen]
    piece, out = pieces(faces), _share(_out, solid, vertices, faces)
    if np.bincount(piece, area * out * (out > _POKES), 1).max() > SPECK:        # it may be a part of the utensil
        raise open_surface()
    return float(np.bincount(piece, area * _share(partial(_off, _NEAR_MM), solid, vertices, faces), 1).max())


def open_surface() -> Refused:
    return Refused("The surface has a large opening, so a part of the utensil may be missing; close it in the program "
                   "you got the file from, or make the model again.")


def outside(solid: m3.Manifold, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Which of these faces belong to pieces that lie outside ``solid``, and do not just poke out here and there."""
    return _share(_out, solid, vertices, faces) > _POKES


def _share(which: Callable, solid: m3.Manifold, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """How much of the piece that each face is in is ``_out`` of ``solid``, or ``_off`` it."""
    piece = pieces(faces)
    points, face = _spread(vertices, faces, piece)
    count = np.bincount(piece[face], minlength=piece.max(initial=0) + 1)
    return (np.bincount(piece[face], which(solid, points), len(count)) / np.maximum(count, 1))[piece]


def _spread(vertices: np.ndarray, faces: np.ndarray, piece: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points on these faces, and the face that each is on: ten on every piece, and more by its area."""
    area, order = areas(vertices, faces), np.argsort(piece, kind="stable")
    each, upto = np.bincount(piece, area), np.cumsum(area[order])
    count = np.where(each > 0, 10 + np.ceil(_POINTS * each / area.sum()), 0).astype(int)
    own, i = np.repeat(np.arange(len(each)), count), np.arange(count.sum())
    along = (i - (np.cumsum(count) - count)[own] + 0.5) / count[own]
    face = order[np.searchsorted(upto, (np.cumsum(each) - each)[own] + along * each[own])]
    u, v = (i[:, None] * [0.7548776662, 0.5698402910] % 1).T                    # these two fill a square evenly
    u, v = np.where(u + v > 1, [1 - u, 1 - v], [u, v])[:, :, None]
    a, b, c = vertices[faces[face]].transpose(1, 0, 2)
    return a + u * (b - a) + v * (c - a), face


def _out(solid: m3.Manifold, points: np.ndarray) -> np.ndarray:
    """Which of these points are outside ``solid``: the way out of it crosses its surface an even number of times."""
    return np.array([len(solid.ray_cast(point, point + _AWAY)) % 2 == 0 for point in points], dtype=bool)


def _off(mm: float, solid: m3.Manifold, points: np.ndarray) -> np.ndarray:
    """Which of these points are outside ``solid``, and not even within so many ``mm`` of its surface."""
    off = _out(solid, points)
    off[off] = [not any(solid.ray_cast(point - way, point + way) for way in mm * _WAYS) for point in points[off]]
    return off
