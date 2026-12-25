"""Solid helpers: crack repair, canonical order, thickness by rays."""

from __future__ import annotations

import manifold3d as m3
import numpy as np
import pytest
import trimesh

from easyholdstrap.errors import Refused
from easyholdstrap.solid import canonical, closed_solid, part_contacts, reads_back_closed, thickness, to_trimesh


def test_closed_solid_fills_cracks():
    box = trimesh.creation.box((10, 10, 10))
    cracked = trimesh.Trimesh(box.vertices, box.faces[2:], process=False)
    assert closed_solid(cracked).volume() == pytest.approx(1000.0, rel=1e-6)


def test_closed_solid_unions_overlapping_shells_and_drops_flat_bits():
    a = trimesh.creation.box((10, 10, 10))
    b = a.copy()
    b.apply_translation((5, 0, 0))
    flat = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
                           [[0, 1, 2], [1, 3, 2], [2, 1, 0], [2, 3, 1]])
    s = closed_solid(trimesh.util.concatenate([a, b, flat]))
    assert s.volume() == pytest.approx(1500.0, rel=1e-6) and len(s.decompose()) == 1


def test_closed_solid_unions_overlapping_bodies_of_one_shell():
    a = trimesh.creation.box((10, 10, 10))
    a.apply_translation((5, 5, 5))                      # [0, 10]^3
    b = trimesh.creation.box((5, 5, 5))
    b.apply_translation((7.5, 7.5, 7.5))                # [5, 10]^3: inside a, sharing the corner (10, 10, 10)
    shell = trimesh.util.concatenate([a, b])
    shell.merge_vertices()
    s = closed_solid(shell)
    assert s.volume() == pytest.approx(1000.0, rel=1e-6) and len(s.decompose()) == 1


def test_canonical_is_order_independent():
    m = trimesh.creation.icosphere()
    shuffled = trimesh.Trimesh(m.vertices, m.faces[::-1], process=False)
    assert trimesh.exchange.stl.export_stl(canonical(m)) == trimesh.exchange.stl.export_stl(canonical(shuffled))


def test_thickness_through_a_slab():
    slab = m3.Manifold.cube([20, 20, 3]).translate([-10, -10, 0])
    t = thickness(slab, np.array([[0, 0, 3.0]]), np.array([[0, 0, -1.0]]))
    assert t[0] == pytest.approx(3.0, abs=1e-6)


def test_closed_solid_turns_an_inside_out_shell():
    box = trimesh.creation.box((10, 10, 10))
    inside_out = trimesh.Trimesh(box.vertices, box.faces[:, ::-1], process=False)
    assert closed_solid(inside_out).volume() == pytest.approx(1000.0, rel=1e-6)


def test_closed_solid_refuses_a_shell_that_cannot_be_closed():
    box = trimesh.creation.box((10, 10, 10))
    faces = box.faces.copy()
    faces[0] = faces[0][::-1]                      # one face wound the other way: its edges are used twice the same way
    with pytest.raises(Refused, match="the mesh cannot be made into a closed solid: Not manifold"):
        closed_solid(trimesh.Trimesh(box.vertices, faces, process=False))


def test_closed_solid_refuses_a_mesh_with_no_shell_with_volume():
    flat = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0]],
                           [[0, 1, 2], [1, 3, 2], [1, 4, 3], [4, 5, 3], [2, 1, 0], [2, 3, 1], [3, 4, 1], [3, 5, 4]])
    with pytest.raises(Refused, match="no shell with volume"):
        closed_solid(flat)


def _cubes_sharing_an_edge(offset: float = 0.0) -> trimesh.Trimesh:
    """Two 10 mm cubes, each with its own vertices, meeting along the edge x = y = 10 (``offset`` apart in x)."""
    a = trimesh.creation.box((10, 10, 10))
    a.apply_translation((5, 5, 5))                      # [0, 10]^3
    b = a.copy()
    b.apply_translation((10 + offset, 10, 0))           # [10, 20] x [10, 20] x [0, 10]
    return trimesh.util.concatenate([a, b])


@pytest.mark.parametrize("offset", [0.0, 1e-9])
def test_canonical_keeps_a_closed_mesh_closed_where_two_vertices_coincide(offset):
    """Vertices at the same place (or closer than any rounding) on different sheets are not merged into one."""
    m = _cubes_sharing_an_edge(offset)
    assert m.is_watertight
    c = canonical(m)
    assert c.is_watertight and len(c.faces) == len(m.faces) and len(c.vertices) == len(m.vertices)
    shuffled = trimesh.Trimesh(m.vertices, m.faces[::-1], process=False)
    assert trimesh.exchange.stl.export_stl(c) == trimesh.exchange.stl.export_stl(canonical(shuffled))


def test_closed_solid_parts_bodies_that_touch_so_the_mesh_reads_back_closed():
    """Two bodies touching along an edge come out apart: an STL reader that joins equal vertices gets a closed mesh."""
    s = closed_solid(_cubes_sharing_an_edge())
    mesh = to_trimesh(s)
    assert len(np.unique(mesh.vertices, axis=0)) == len(mesh.vertices)
    again = trimesh.load_mesh(trimesh.util.wrap_as_stream(trimesh.exchange.stl.export_stl(mesh)), file_type="stl")
    assert again.is_watertight and len(again.faces) == len(mesh.faces)
    assert s.status() == m3.Error.NoError and s.volume() == pytest.approx(2000.0, rel=1e-3)


def _outward(mesh: trimesh.Trimesh, centre) -> trimesh.Trimesh:
    """``mesh`` (a convex body's surface) with every face turned to face away from ``centre``."""
    faces = np.asarray(mesh.faces).copy()
    x = np.asarray(mesh.vertices, dtype=float)
    for k, f in enumerate(faces):
        if np.dot(np.cross(x[f[1]] - x[f[0]], x[f[2]] - x[f[0]]), x[f].mean(axis=0) - np.asarray(centre)) < 0:
            faces[k] = f[::-1]
    return trimesh.Trimesh(x, faces, process=False)


def _touching_with_a_sliver(h: float = 1e-4) -> m3.Manifold:
    """Two 10 mm boxes meeting along the edge x = y = 10, split there at V = (10, 10, 5).

    On the first box's face x = 10 a sliver (V, P, Q) has its long edge PQ only ``h`` from V, at y = 10 − h, while
    its edges from V are about 4 mm long. V's normal is ruled by the large faces at y = 10, so moving V by its
    shortest edge's quarter (1 mm, capped at 0.001 mm) along −y would carry it across PQ and turn the sliver over.
    """
    v = {"o": (0, 0, 0), "A": (10, 0, 0), "i0": (10, 10, 0), "C": (0, 10, 0), "o1": (0, 0, 10), "D": (10, 0, 10),
         "i1": (10, 10, 10), "C1": (0, 10, 10), "V": (10, 10, 5), "P": (10, 10 - h, 1), "Q": (10, 10 - h, 9)}
    first = [("A", "i0", "P"), ("i0", "V", "P"), ("V", "Q", "P"), ("V", "i1", "Q"), ("i1", "D", "Q"), ("D", "P", "Q"),
             ("D", "A", "P"), ("C", "i0", "V"), ("C", "V", "C1"), ("V", "i1", "C1"), ("o", "C", "C1"),
             ("o", "C1", "o1"), ("o", "A", "i0"), ("o", "i0", "C"), ("o1", "C1", "i1"), ("o1", "i1", "D"),
             ("o", "o1", "D"), ("o", "D", "A")]
    w = {"i0": (10, 10, 0), "i1": (10, 10, 10), "V": (10, 10, 5), "b1": (20, 10, 0), "b2": (20, 10, 10),
         "b3": (10, 20, 0), "b4": (10, 20, 10), "b5": (20, 20, 0), "b6": (20, 20, 10)}
    second = [("i0", "b1", "V"), ("V", "b1", "b2"), ("V", "b2", "i1"), ("i0", "V", "b3"), ("V", "b4", "b3"),
              ("V", "i1", "b4"), ("b1", "b5", "b6"), ("b1", "b6", "b2"), ("b3", "b4", "b6"), ("b3", "b6", "b5"),
              ("i0", "b3", "b5"), ("i0", "b5", "b1"), ("i1", "b2", "b6"), ("i1", "b6", "b4")]

    def body(points, triangles, centre):
        names = list(points)
        return _outward(trimesh.Trimesh([points[n] for n in names],
                                        [[names.index(n) for n in t] for t in triangles], process=False), centre)

    both = trimesh.util.concatenate([body(v, first, (5, 5, 5)), body(w, second, (15, 15, 5))])
    return m3.Manifold(m3.Mesh(vert_properties=np.asarray(both.vertices, dtype=np.float32),
                               tri_verts=np.asarray(both.faces, dtype=np.uint32)))


def test_part_contacts_never_turns_a_face_over():
    """A sliver whose vertex V sits a hair above its long opposite edge keeps facing out of its box (+x)."""
    solid = _touching_with_a_sliver()
    assert solid.status() == m3.Error.NoError
    mesh = to_trimesh(part_contacts(solid))
    assert reads_back_closed(canonical(mesh))
    x = np.asarray(mesh.vertices)
    on_face = [(f, n) for f, n in zip(mesh.faces, mesh.face_normals)
               if np.all(np.abs(x[f, 0] - 10) < 2e-3) and np.all(x[f, 1] <= 10 + 1e-6)]   # the first box's x = 10
    assert len(on_face) == 7 and all(n[0] > 0 for _, n in on_face)


def test_part_contacts_halves_a_step_that_would_turn_a_face_over(monkeypatch):
    """With the height cap lifted, the sliver's vertex is first sent across its edge; the step is halved until the
    sliver faces out again."""
    from easyholdstrap import solid as solid_module
    monkeypatch.setattr(solid_module, "_HEIGHT_SHARE", 1e3)
    mesh = to_trimesh(part_contacts(_touching_with_a_sliver()))
    assert reads_back_closed(canonical(mesh))
    x = np.asarray(mesh.vertices)
    on_face = [n for f, n in zip(mesh.faces, mesh.face_normals)
               if np.all(np.abs(x[f, 0] - 10) < 2e-3) and np.all(x[f, 1] <= 10 + 1e-6)]
    assert len(on_face) == 7 and all(n[0] > 0 for n in on_face)


def test_part_contacts_leaves_a_vertex_of_a_face_with_no_area_where_it_is():
    """P and Q moved onto the contact line: V lies inside the edge PQ and three faces on x = 10 have no area.

    Moving V would fold them over within their plane; it stays where it was, and the second box's copy of V,
    moved into that box, parts the contact alone."""
    mesh = _touching_with_a_sliver().to_mesh()
    vertices = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3].copy()
    vertices[np.abs(vertices[:, 1] - (10 - 1e-4)) < 1e-6, 1] = 10.0
    solid = m3.Manifold(m3.Mesh(vert_properties=vertices.astype(np.float32), tri_verts=np.asarray(mesh.tri_verts)))
    before = to_trimesh(solid)
    assert solid.status() == m3.Error.NoError and int((before.area_faces == 0).sum()) == 3
    out = to_trimesh(part_contacts(solid))
    assert reads_back_closed(canonical(out))
    x = np.asarray(out.vertices)
    assert np.sum(np.all(x == [10.0, 10.0, 5.0], axis=1)) == 1              # the first box's V has not moved
    on_face = [n for f, n, a in zip(out.faces, out.face_normals, out.area_faces)
               if a > 0 and np.all(np.abs(x[f, 0] - 10) < 2e-3) and np.all(x[f, 1] <= 10 + 1e-6)]
    assert len(on_face) == 4 and all(n[0] > 0 for n in on_face)


def _c_shaped_prism_without_its_top() -> tuple[trimesh.Trimesh, float]:
    """A thin curved strip (a C, like a palm clip's arm seen from above) extruded 10 mm, its top face removed.

    Returns the open mesh and the area of the C. A fan from one vertex of the C's outline would reach across
    the inside of the curve; a correct fill covers exactly the C.
    """
    angles = np.linspace(0.0, 1.5 * np.pi, 40)
    outer = np.c_[30 * np.cos(angles), 30 * np.sin(angles)]
    inner = np.c_[27 * np.cos(angles[::-1]), 27 * np.sin(angles[::-1])]
    outline = np.vstack([outer, inner])                          # counter-clockwise seen from +z
    n = len(outline)
    bottom = np.c_[outline, np.zeros(n)]
    top = np.c_[outline, np.full(n, 10.0)]
    vertices = np.vstack([bottom, top])
    sides = []
    for i in range(n):
        j = (i + 1) % n
        sides += [[i, j, n + j], [i, n + j, n + i]]
    floor = m3.triangulate([outline[::-1]])                      # the bottom faces down: the outline turned
    floor = [[n - 1 - a, n - 1 - b, n - 1 - c] for a, b, c in np.asarray(floor)]
    mesh = trimesh.Trimesh(vertices, np.vstack([sides, floor]), process=False)
    x, y = outline[:, 0], outline[:, 1]
    area = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return mesh, area


def test_closed_solid_fills_a_curved_opening_with_its_own_outline():
    mesh, area = _c_shaped_prism_without_its_top()
    assert not mesh.is_watertight
    solid = to_trimesh(closed_solid(mesh))
    tri = solid.vertices[solid.faces]
    top = np.abs(tri[:, :, 2] - 10.0).max(axis=1) < 1e-6
    # A fan would cover more than the C (its triangles overlap across the curve); the fill covers exactly the C.
    assert solid.area_faces[top].sum() == pytest.approx(area, rel=1e-6)
    assert solid.volume == pytest.approx(10.0 * area, rel=1e-6)
