"""Meshes as closed solids: crack repair, self-contacts parted, canonical order, thickness by rays.

Shapes are in millimetres. ``manifold3d`` does the Boolean work; ``trimesh``
reads and writes the meshes.
"""

from __future__ import annotations

import manifold3d as m3
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from easyholdstrap.errors import Refused

_MIN_FACES = 5                 # a closed shell needs more than 4 faces to enclose a volume
_ZERO_VOLUME_MM3 = 1e-9
_INSIDE_MM = 1e-4              # thickness rays start this far inside the surface
_PART_MM = 1e-3                # a vertex where a solid touches itself is moved at most this far into its body
_HEIGHT_SHARE = 0.25           # ... and at most this share of its least height above an opposite edge
_PART_TRIES = 8                # times a step that turns a face over is halved before the vertex is left where it was
_FLAT_MM = 1e-3                # an opening whose vertices all lie this close to one plane is filled as a polygon


def to_manifold(mesh: trimesh.Trimesh) -> m3.Manifold:
    """``mesh`` as a manifold. ``manifold3d.ManifoldError`` is raised when it is not closed."""
    return m3.Manifold(m3.Mesh(vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
                               tri_verts=np.asarray(mesh.faces, dtype=np.uint32)))


def to_trimesh(solid: m3.Manifold) -> trimesh.Trimesh:
    """``solid`` as a triangle mesh (float64 vertices)."""
    mesh = solid.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3],
                           np.asarray(mesh.tri_verts, dtype=np.int64), process=False)


def _zipped(ring: list[int], points: np.ndarray) -> list[tuple[int, int, int]]:
    """A seam crack closed like a zip: its two edges joined by a strip of triangles, as positions in ``ring``.

    The crack's tips are the two ring positions farthest apart. From one tip both edges are walked toward the
    other, each step adding the triangle that advances along the edge whose next point is nearer the other
    edge's point. Each triangle lists its positions in ring order, so it runs the same way as the ring.
    """
    n = len(ring)
    gaps = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    first, second = map(int, np.unravel_index(np.argmax(gaps), gaps.shape))
    first, second = min(first, second), max(first, second)
    one = list(range(first, second + 1))                       # first -> second along the ring
    other = list(range(first, second - n - 1, -1))             # first -> second the other way round
    other = [k % n for k in other]
    triangles = []
    i = j = 0
    while i < len(one) - 1 or j < len(other) - 1:
        step_one = i < len(one) - 1 and (j == len(other) - 1 or np.linalg.norm(points[one[i + 1]] - points[other[j]])
                                        <= np.linalg.norm(points[other[j + 1]] - points[one[i]]))
        if step_one:
            corners = (one[i], one[i + 1], other[j])
            i += 1
        else:
            corners = (other[j], other[j + 1], one[i])
            j += 1
        if len(set(corners)) == 3:
            triangles.append(tuple(sorted(corners, key=lambda k: (k - first) % n)))
    return triangles


def _cap(vertices: np.ndarray, loop: list[int]) -> list[list[int]]:
    """Faces that close the opening bounded by ``loop``, running opposite to the loop's half-edges.

    A flat opening (every vertex within ``_FLAT_MM`` of its plane, from Newell's normal) gets the filling with
    the least total area among: the opening triangulated as a polygon in its plane, the opening zipped shut as
    a seam crack (``_zipped``), and a fan from one vertex. A filling that overlaps itself covers more than the
    opening, so the least area is the one that stays inside it. This matters for a long curved opening: a fan
    reaches across the inside of the curve, leaving flat webs outside the shape (its overlapping triangles still
    add up to the right volume, which is why the volume does not show it); and a hairline seam crack whose two
    edges cross each other has no valid polygon triangulation at all, but zips shut within itself. An opening
    that is not flat (a crack folded over an edge) has no one right filling; it keeps the fan.
    """
    ring = loop[::-1]                                # the cap runs opposite to the boundary
    points = vertices[ring]
    fan = [(0, i, i + 1) for i in range(1, len(ring) - 1)]
    normal = np.zeros(3)
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        normal += np.cross(a, b)
    size = np.linalg.norm(normal)
    if size == 0 or np.abs((points - points.mean(axis=0)) @ (normal / size)).max() > _FLAT_MM:
        return [[loop[0], loop[i + 1], loop[i]] for i in range(1, len(loop) - 1)]
    normal /= size
    u = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    flat = (points - points.mean(axis=0)) @ np.c_[u, v]         # counter-clockwise about ``normal``
    candidates = [fan, _zipped(ring, points)]
    triangulated = np.asarray(m3.triangulate([flat]), dtype=np.int64).reshape(-1, 3)
    if len(triangulated):
        candidates.append([tuple(t) for t in triangulated])

    def covered(triangles) -> float:
        t = flat[np.asarray(triangles)]
        e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        return float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum())

    best = min((c for c in candidates if len(c)), key=covered)
    return [[ring[a], ring[b], ring[c]] for a, b, c in best]


def _fill_cracks(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """``mesh`` with each loop of boundary edges closed by its own outline (``_cap``)."""
    faces = np.asarray(mesh.faces)
    half_edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    seen = {(int(a), int(b)) for a, b in half_edges}
    outgoing: dict[int, list[int]] = {}
    for a, b in sorted(seen):
        if (b, a) not in seen:                       # used once: a boundary half-edge a -> b
            outgoing.setdefault(a, []).append(b)
    fans: list[list[int]] = []
    while outgoing:
        start = min(outgoing)
        loop = [start]
        while True:
            nxt = outgoing[loop[-1]].pop()
            if not outgoing[loop[-1]]:
                del outgoing[loop[-1]]
            if nxt == start:
                break
            loop.append(nxt)
            if nxt not in outgoing:                  # an open chain that never returns: leave it to the solid check
                break
        if len(loop) >= 3:
            fans += _cap(np.asarray(mesh.vertices, dtype=np.float64), loop)
    if not fans:
        return mesh
    return trimesh.Trimesh(mesh.vertices, np.vstack([faces, np.asarray(fans, dtype=faces.dtype)]), process=False)


def _components(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    """The connected pieces of ``mesh`` (faces sharing a vertex), each with its own vertices."""
    faces = np.asarray(mesh.faces)
    n = len(mesh.vertices)
    links = coo_matrix((np.ones(3 * len(faces)), (faces.ravel(), np.roll(faces, -1, axis=1).ravel())), shape=(n, n))
    _, label = connected_components(links, directed=False)
    parts = []
    for k in np.unique(label[faces[:, 0]]):
        part = faces[label[faces[:, 0]] == k]
        used, local = np.unique(part, return_inverse=True)
        parts.append(trimesh.Trimesh(np.asarray(mesh.vertices)[used], local.reshape(-1, 3), process=False))
    return parts


def _signed_volume(mesh: trimesh.Trimesh) -> float:
    """The volume ``mesh`` encloses, negative when its faces run inside-out (0 for a flat shell)."""
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    return float(np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0)


def closed_solid(mesh: trimesh.Trimesh) -> m3.Manifold:
    """One closed solid from ``mesh``: vertices merged, cracks filled, shells unioned, self-contacts parted.

    Components with 4 or fewer faces or no volume are dropped; one wound inside-out is turned. A component
    that still cannot be a solid raises ``Refused``. Where the result touches itself (two bodies meeting
    along an edge or at a point), each touching vertex is moved at most 0.001 mm into its own body
    (``part_contacts``), so that it reads back closed from an STL.
    """
    merged = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    solids = []
    for part in _components(merged):
        if len(part.faces) < _MIN_FACES:
            continue
        filled = _fill_cracks(part)
        volume = _signed_volume(filled)
        if abs(volume) < _ZERO_VOLUME_MM3:
            continue
        if volume < 0:                        # a shell wound inside-out: turn it the right way
            filled = trimesh.Trimesh(filled.vertices, np.asarray(filled.faces)[:, ::-1], process=False)
        try:
            solids.append(to_manifold(filled))
        except m3.ManifoldError as e:
            raise Refused(f"the mesh cannot be made into a closed solid: {e}; repair it or use another file") from e
    if not solids:
        raise Refused("the mesh cannot be made into a closed solid: it holds no shell with volume; "
                      "repair it or use another file")
    union = m3.Manifold.batch_boolean(solids, m3.OpType.Add)
    # A shell whose bodies overlap (two bodies joined at a vertex, say) comes through as overlapping pieces, with
    # zero-volume dust beside them: union the pieces again.
    everything = union.decompose()
    pieces = [p for p in everything if p.volume() > _ZERO_VOLUME_MM3]
    return part_contacts(m3.Manifold.batch_boolean(pieces, m3.OpType.Add) if len(everything) > 1 else union)


def part_contacts(solid: m3.Manifold) -> m3.Manifold:
    """``solid`` with the places where it touches itself parted: each touching vertex moved at most 0.001 mm.

    Where two bodies of a mesh meet only along an edge or at a point (as some downloaded files do),
    ``manifold3d`` keeps a closed solid by giving each body its own vertices there, at the same
    coordinates. An STL keeps no vertex indices, so a reader that joins vertices at equal coordinates (as
    ``trimesh`` does; slicers may join within a tolerance) would find edges shared by four faces: not one closed
    solid. Each vertex at the same coordinates as another is moved against its own body's outward normal (the
    area-weighted normal of its faces), into its body, by ``_PART_MM`` or a quarter of its least height above the
    opposite edge of one of its faces, if less (``_HEIGHT_SHARE``). A vertex of a face with no area has height 0
    there and is not moved: any step would fold that face over within its plane. Then no face can turn over,
    even with all three of its vertices moved (its area changes by less than 3/4 + 3/16 of itself: three linear
    terms of at most 1/4 each and three products of two of at most 1/16 each); should one turn over all the same
    (single-precision rounding), the steps of its moved vertices are halved, up to ``_PART_TRIES`` times, and
    then those vertices are left where they were. Where neither of two touching vertices moves (both
    left, or both steps too small for single precision to hold, so that they round back to the same ``float32``
    coordinates), they still touch: the mesh then fails ``reads_back_closed``, and so nothing is written rather
    than an open mesh. Only equal coordinates count: moving vertices that are merely near would move both ends of
    short edges. ``closed_solid`` does this, and so is every mesh that is written out, since a later step can make
    a new contact (placing a part in another frame can round two vertices 1e-6 mm apart to one point).
    """
    mesh = solid.to_mesh()
    vertices = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3].copy()
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    _, inverse, counts = np.unique(vertices, axis=0, return_inverse=True, return_counts=True)
    touching = np.asarray(counts)[np.asarray(inverse).reshape(-1)] > 1
    if not touching.any():
        return solid
    tri = vertices[faces]
    area_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    twice_area = np.linalg.norm(area_normals, axis=1)
    real = twice_area > 0                                   # faces with an area, and so a normal to compare
    normals = np.zeros_like(vertices)
    height = np.full(len(vertices), np.inf)                 # each vertex's least height above an opposite edge
    for k in range(3):
        np.add.at(normals, faces[:, k], area_normals)
        opposite = np.linalg.norm(tri[:, (k + 2) % 3] - tri[:, (k + 1) % 3], axis=1)
        np.minimum.at(height, faces[real, k], twice_area[real] / opposite[real])
    height[faces[~real].ravel()] = 0.0                      # a face with no area folds over at any step: stay put
    length = np.linalg.norm(normals, axis=1)
    touching &= length > 0                                  # a vertex with no face area has no inside to move into
    inward = np.zeros_like(vertices)
    inward[touching] = -normals[touching] / length[touching, None]
    step = np.where(touching, np.minimum(_PART_MM, _HEIGHT_SHARE * height), 0.0)
    tries = 0
    while True:
        # a step under half a float32 spacing (about 4e-6 mm at 100 mm) rounds back to where the vertex was
        moved = (vertices + step[:, None] * inward).astype(np.float32)
        new = moved.astype(np.float64)[faces]
        turned = real & (np.einsum("ij,ij->i", np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0]),
                                   area_normals) <= 0)
        culprits = np.zeros(len(vertices), dtype=bool)
        culprits[faces[turned].ravel()] = True
        culprits &= step > 0
        if not culprits.any():
            break
        tries += 1
        step[culprits] = step[culprits] / 2 if tries <= _PART_TRIES else 0.0
    return m3.Manifold(m3.Mesh(vert_properties=moved, tri_verts=faces.astype(np.uint32)))


def canonical(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """``mesh`` with unused vertices dropped, vertices sorted and faces sorted, so equal shapes give equal bytes.

    No vertices are merged, not even two at equal coordinates: in a closed mesh those belong to bodies that
    touch there (see ``part_contacts``), and joining them would leave edges shared by four faces. Vertices are
    sorted by their exact coordinates (x, then y, then z), ties by their index in ``mesh``. Each face keeps its
    orientation; it starts at its lowest vertex.
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    used = np.unique(faces)
    order = used[np.lexsort((used, vertices[used, 2], vertices[used, 1], vertices[used, 0]))]
    rank = np.full(len(vertices), -1, dtype=np.int64)
    rank[order] = np.arange(len(order))
    faces = rank[faces]
    first = np.argmin(faces, axis=1)
    rows = np.arange(len(faces))
    faces = np.stack([faces[rows, first], faces[rows, (first + 1) % 3], faces[rows, (first + 2) % 3]], axis=1)
    faces = faces[np.lexsort((faces[:, 2], faces[:, 1], faces[:, 0]))]
    return trimesh.Trimesh(vertices[order], faces, process=False)


def reads_back_closed(mesh: trimesh.Trimesh) -> bool:
    """Whether ``mesh`` is closed and stays closed when written as an STL and read back (no two vertices coincide)."""
    return bool(mesh.is_watertight) and len(np.unique(np.asarray(mesh.vertices), axis=0)) == len(mesh.vertices)


def thickness(solid: m3.Manifold, points: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """The distance from each surface point along its direction (into the solid) to where the ray leaves it.

    ``inf`` where it does not leave. Rays start 1e-4 mm inside the point.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    directions = np.asarray(directions, dtype=float).reshape(-1, 3)
    box_min, box_max = solid.bounding_box()[:3], solid.bounding_box()[3:]
    reach = float(np.linalg.norm(np.maximum(np.abs(points - box_min), np.abs(points - box_max)).max(axis=0))) * 2 + 1.0
    out = np.full(len(points), np.inf)
    for i, (p, d) in enumerate(zip(points, directions)):
        d = d / np.linalg.norm(d)
        for hit in solid.ray_cast(p + d * _INSIDE_MM, p + d * reach):
            if float(np.dot(hit.normal, d)) > 0:               # the first hit that leaves the solid
                out[i] = float(np.linalg.norm(np.asarray(hit.position) - p))
                break
    return out
