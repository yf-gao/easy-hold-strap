"""A person's own fork or spoon: its mesh file read and cleaned into one closed solid.

Such files come from photo-to-3D tools. They have no real size, and their surface is seldom whole.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import manifold3d as m3
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from easyholdstrap.errors import Refused
from easyholdstrap.lost import SPECK, left_out, open_surface, outside
from easyholdstrap.meshfile import EXTENSIONS, MAX_BYTES, longest, read_mesh        # the first two for the page
from easyholdstrap.shapes import bounds
from easyholdstrap.solid import closed_solid, part_contacts, to_manifold, to_trimesh
from easyholdstrap.surface import areas, groups, pieces, sides, volumes

_LONGEST_MM = 180.0             # of every utensil, for it is near the real size: the limits of closed_solid are in mm
_SAME_PLACE_MM = 1e-3                                       # vertices this near each other are one, as along a seam
_WIDEST_OPENING_MM = 0.1 * _LONGEST_MM                      # a wider one says that a part of the utensil is missing
_TINY = 1e-3                                                # a piece with less of the surface than this is surely dirt
_TOLERANCES_MM = (0.02, 0.03, 0.05, 0.07, 0.1)              # how far simplifying may move the surface: the next ...
_TRIANGLES = 4000                                           # ... if it leaves more than this, which later steps feel


class _Damaged(Refused):
    """No solid could be made of the surface."""


@dataclass(frozen=True, eq=False)
class Cleaned:
    solid: m3.Manifold              # lies as in the file, with a longest side of 180
    per_file_unit: float            # a coordinate in the file times this is one of ``solid``
    notes: tuple[str, ...]          # what was changed that the user should look at


def read_utensil(path: str | Path) -> Cleaned:
    """The utensil in this mesh file, or ``Refused``."""
    vertices, faces = read_mesh(Path(path))
    size, most = longest(vertices[faces]), np.percentile(vertices[faces], [2, 98], axis=(0, 1))
    if longest(most) < size / 50:                           # it would be next to nothing at a longest side of 180
        raise _separate()
    per_file_unit = _LONGEST_MM / size
    try:
        solid, again, notes = _repaired(*_joined(vertices * per_file_unit, faces, _SAME_PLACE_MM))
    except _Damaged as damaged:
        solid, again, notes = _as_it_is(*_joined(vertices * per_file_unit, faces, 0), damaged)
    return Cleaned(solid, per_file_unit * again, notes)


def _repaired(vertices: np.ndarray, faces: np.ndarray) -> tuple[m3.Manifold, float, tuple[str, ...]]:
    """What ``_cleaned`` makes of the first guess at the walls that comes through, or else the first refusal."""
    refusals = []
    for walls in _walls(vertices, faces):
        try:
            return _cleaned(vertices, faces, walls)
        except Refused as refusal:
            refusals.append(refusal)
    raise refusals[0]


def _as_it_is(vertices: np.ndarray, faces: np.ndarray, damaged: _Damaged) -> tuple[m3.Manifold, float, tuple[str, ...]]:
    """What ``_cleaned`` makes of a surface that is closed already, or else the refusal ``damaged``.

    Programs that unite shapes leave slivers whose corners are nearer each other than ``_SAME_PLACE_MM``. Joining those
    corners is what tears such a surface.
    """
    edge, count, up = sides(faces)
    if not ((count == 2) & (np.bincount(edge, up) == 1)).all():                 # the two run along it opposite ways
        raise damaged
    try:
        return _cleaned(vertices, faces, np.zeros(len(faces), bool))
    except Refused:
        raise damaged from None


def _cleaned(vertices: np.ndarray, faces: np.ndarray, walls: np.ndarray) -> tuple[m3.Manifold, float, tuple[str, ...]]:
    """The finished solid if these faces are ``walls``, how much larger it is than its surface was, and the notes."""
    aside, faces = walls.copy(), faces.copy()
    aside[~aside] = _torn(vertices, faces[~aside])
    faces[~aside] = _outward(vertices, faces[~aside])
    solid, holes = _united(vertices, faces, aside)
    solid = _alone(solid)
    again = _LONGEST_MM / longest(bounds(solid))                                # now without the loose pieces
    solid = _simple(solid.scale([again] * 3))
    loose = left_out(solid, vertices * again, faces, aside, holes)
    notes = []
    if holes:
        notes.append("The surface had small holes, and they were closed flat; check that the utensil looks right "
                     "there, and that neither end of it is missing.")
    if loose:
        notes.append("Small loose pieces beside the utensil were left out; check that nothing of it is missing.")
    return solid, again, tuple(notes)


# ---- the surface, as vertices and faces, before it is a solid

def _joined(vertices: np.ndarray, faces: np.ndarray, apart: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertices at most ``apart`` from each other made one, as along the seams of a texture, and no face twice."""
    mesh = trimesh.Trimesh(vertices, faces, process=True)                       # joins equal ones, which is quicker
    near = cKDTree(mesh.vertices).query_pairs(apart, output_type="ndarray")
    _, first, place = np.unique(groups(near, len(mesh.vertices)), return_index=True, return_inverse=True)
    faces = place[np.asarray(mesh.faces)]
    faces = faces[(faces != np.roll(faces, 1, axis=1)).all(axis=1)]             # the others have no area left
    _, once = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    return np.asarray(mesh.vertices)[first], faces[np.sort(once)]


def _walls(vertices: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    """Which faces are walls inside the skin, or sheets that stand on it. Of two guesses the first is the better one.

    A patch is what hangs together over edges that two faces share. Where a wall meets the skin, three faces share an
    edge, and it is the smallest patch without which they are no longer uneven. That can mean that their number is even:
    two halves that touch may be turned differently. Or it means that as many of them run along the edge one way as the
    other: a patch that is no wall may be smaller. Neither is right for all files, and the last look finds that out.
    """
    faces, patch = _turned_alike(faces)
    edge, count, up = sides(faces)
    shared = np.flatnonzero(count[edge] > 2)
    shared = shared[np.argsort(patch[shared // 3], kind="stable")]
    owner, way = patch[shared // 3], np.where(up[shared], 1, -1)
    size, guesses = np.bincount(patch, areas(vertices, faces)), []
    patches = sorted(np.split(np.arange(len(shared)), np.flatnonzero(np.diff(owner)) + 1),
                     key=lambda own: size[owner[own]].max(initial=0))
    for uneven in (lambda total: total % 2, np.abs):
        total, walls = np.bincount(edge[shared], way, len(count)), []
        for own in patches:
            edges, where = np.unique(edge[shared[own]], return_inverse=True)
            without = total[edges] - np.bincount(where, way[own], len(edges))
            if uneven(without).sum() < uneven(total[edges]).sum():
                total[edges] = without
                walls.append(owner[own[0]])
        guesses.append(np.isin(patch, walls))
    return guesses[:1] if (guesses[0] == guesses[1]).all() else guesses


def _torn(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Which faces belong to pieces with a wide opening, or to tiny pieces.

    The rim of an opening is a loop of edges that only one face has.
    """
    edge, count, _ = sides(faces)
    once, piece = count[edge] == 1, pieces(faces)
    rim, of_rim = np.column_stack([faces.ravel(), np.roll(faces, -1, axis=1).ravel()])[once], np.repeat(piece, 3)[once]
    loop = groups(rim, len(vertices))[rim[:, 0]]
    low, high = np.full((2, len(vertices), 3), [[[np.inf]], [[-np.inf]]])
    np.minimum.at(low, loop, vertices[rim].min(axis=1))
    np.maximum.at(high, loop, vertices[rim].max(axis=1))
    area = np.bincount(piece, areas(vertices, faces))
    bad = area < _TINY * area.sum()                                             # each would take closed_solid a while
    bad[of_rim[(high - low).max(axis=1)[loop] > _WIDEST_OPENING_MM]] = True
    return bad[piece]


def _turned_alike(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The faces of each patch turned the way that most of them face already, and the number of each face's patch.

    Each face is there twice, as it is and turned over, and is linked with the one of its neighbour's two that faces the
    same way. So a patch falls into two groups, each the other turned over, and the one with more faces as they are is
    right.
    """
    n, (edge, count, up) = len(faces), sides(faces)
    one, other = _pairs(edge, count).T
    a, b = one // 3, other // 3 + n * (up[one] == up[other])                    # alike if they run along it both ways
    as_is, over = groups(np.column_stack([np.r_[a, a + n], np.r_[b, (b + n) % (2 * n)]]), 2 * n).reshape(2, n)
    size = np.bincount(as_is, minlength=2 * n)
    turn = (size[as_is] < size[over]) | ((size[as_is] == size[over]) & (as_is > over))
    return np.where(turn[:, None], faces[:, ::-1], faces), np.minimum(as_is, over)


def _outward(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The faces with their outside out, each body for itself, even if it shares a vertex with another.

    A patch that goes on in others, where more than two faces share an edge, stays as most of its faces are.
    """
    faces, patch = _turned_alike(faces)
    edge, count, _ = sides(faces)
    goes_on = np.bincount(patch, (count[edge] > 2).reshape(-1, 3).any(axis=1)) > 0
    inside_out = (volumes(vertices, faces, patch) < 0) & ~goes_on
    return np.where(inside_out[patch][:, None], faces[:, ::-1], faces)


def _pairs(edge: np.ndarray, count: np.ndarray) -> np.ndarray:
    """The two sides at each edge that two faces share, in rows. Side ``i`` belongs to face ``i // 3``."""
    order = np.argsort(edge, kind="stable")
    return order[count[edge[order]] == 2].reshape(-1, 2)


# ---- the solid

def _united(vertices: np.ndarray, faces: np.ndarray, aside: np.ndarray) -> tuple[m3.Manifold, bool]:
    """All that is not ``aside`` as one solid, which may still have loose pieces, and whether it had holes.

    What lies inside the largest piece is not even added: where two skins cross, the union has places that touch.
    """
    area = areas(vertices, faces)
    if area[aside].sum() >= area[~aside].sum():             # both are 0 for a mere line
        raise open_surface()
    faces, piece = faces[~aside], pieces(faces[~aside])
    largest = piece == np.bincount(piece, area[~aside]).argmax()
    solid = _closed(vertices, faces[largest])
    used = largest.copy()
    used[~largest] = outside(solid, vertices, faces[~largest])
    if (used & ~largest).any():
        solid = _closed(vertices, faces[used])
    return solid, bool((sides(faces[used])[1] == 1).any())


def _closed(vertices: np.ndarray, faces: np.ndarray) -> m3.Manifold:
    try:
        return closed_solid(trimesh.Trimesh(vertices, faces, process=False))
    except Refused as error:
        raise _Damaged("The surface is damaged in too many places to make a solid of it; repair it in the program you "
                       "got the file from, or make the model again.") from error


def _alone(solid: m3.Manifold) -> m3.Manifold:
    """The largest piece of ``solid``, without its hollows and the small pieces beside it."""
    mesh = to_trimesh(solid)
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    piece = pieces(faces)
    volume = volumes(vertices, faces, piece)
    largest = piece == volume.argmax()
    others = (volume[piece] > 0) & ~largest                                     # a hollow has less than none
    alone = to_manifold(trimesh.Trimesh(vertices, faces[largest], process=False))
    others[others] = outside(alone, vertices, faces[others])
    if (volume[piece[others]] > SPECK * volume.max()).any():
        raise _separate()
    return alone


def _separate() -> Refused:
    return Refused("The file has two or more separate parts, and easyholdstrap needs one fork or spoon in one piece; "
                   "remove the others, or join them if they belong together, in the program you got the file from.")


def _simple(solid: m3.Manifold) -> m3.Manifold:
    """``solid`` with few triangles, moved as little as that allows."""
    for tolerance in _TOLERANCES_MM:
        simple = solid.simplify(tolerance)
        if simple.num_tri() <= _TRIANGLES:
            break
    return part_contacts(_alone(simple))                    # where it is very thin it can now touch itself, or be apart
