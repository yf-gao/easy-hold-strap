"""Mesh files as people bring them: what is cleaned, what is said about it, and what is refused."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from itertools import product
from pathlib import Path

import manifold3d as m3
import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from easyholdstrap import reading
from easyholdstrap.errors import Refused
from easyholdstrap.reading import MAX_BYTES, Cleaned, read_utensil
from easyholdstrap.shapes import bounds, box
from easyholdstrap.solid import closed_solid, reads_back_closed, to_manifold, to_trimesh
from helpers import FORK, curved

BALL = m3.Manifold.sphere(1, 64)
BOWL = (BALL.scale([26, 20, 11]) - BALL.scale([24, 18, 9])).trim_by_plane((0, 0, -1), 0)
SPOON_SOLID = curved(17, 12, 2, 400).solid.trim_by_plane((-1, 0, 0), -132) + BOWL.translate([155, 0, -13])
SPOON = to_trimesh(SPOON_SOLID)
FINE_FORK = to_trimesh(FORK.solid.refine_to_length(2))
FINE_BOWL = to_trimesh(BOWL.translate([155, 0, 0]).refine_to_length(1.5))
BAR = to_trimesh(box((0, 131.5), (-3, 3), (-4, -2.5)))                          # a handle of 12 triangles for it, ...
BAR_SPOON = to_trimesh(to_manifold(FINE_BOWL) + to_manifold(BAR))               # ... which ends inside its wall


def read(tmp_path, mesh: trimesh.Trimesh | trimesh.Scene, name: str = "utensil.stl") -> Cleaned:
    mesh.export(tmp_path / name)
    return read_utensil(tmp_path / name)


def cut(mesh: trimesh.Trimesh, gone: np.ndarray) -> trimesh.Trimesh:
    """``mesh`` without the faces that ``gone`` marks."""
    return trimesh.Trimesh(mesh.vertices, mesh.faces[~gone], process=False)


def moved(mesh: trimesh.Trimesh, *by: float) -> trimesh.Trimesh:
    return mesh.copy().apply_translation(by)


def wavy(solid: m3.Manifold, edge_mm: float) -> trimesh.Trimesh:
    """``solid`` as a photo-to-3D tool gives it: small triangles, and a surface with waves of 0.15 mm, 8 mm apart."""
    mesh = to_trimesh(solid.refine_to_length(edge_mm))
    waves = np.sin(mesh.vertices @ (2 * np.pi / 8 * np.array([[1, 0.3, 0], [-0.2, 0.9, 0.4]]).T)).prod(axis=1)
    return trimesh.Trimesh(mesh.vertices + 0.15 * waves[:, None] * mesh.vertex_normals, mesh.faces, process=False)


def turned(mesh: trimesh.Trimesh, some: np.ndarray | slice = slice(None)) -> trimesh.Trimesh:
    """``mesh`` with some of its faces, or all of them, inside out."""
    faces = mesh.faces.copy()
    faces[some] = faces[some][:, ::-1]
    return trimesh.Trimesh(mesh.vertices, faces, process=False)


def turned_at(which: int | None, *meshes: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    return [turned(mesh) if i == which else mesh for i, mesh in enumerate(meshes)]


def both(*meshes: trimesh.Trimesh) -> trimesh.Trimesh:
    return trimesh.util.concatenate(meshes)


def longest(solid: m3.Manifold) -> float:
    return float(np.ptp(bounds(solid).reshape(2, 3), axis=0).max())


# ---- what a file may be

@pytest.mark.parametrize("kind", ["stl", "obj", "glb"])
def test_reads_all_three_kinds(kind, tmp_path):
    fork = to_trimesh(FORK.solid)
    cleaned = read(tmp_path, fork, f"fork.{kind}")
    assert cleaned.solid.volume() / cleaned.per_file_unit**3 == pytest.approx(fork.volume, rel=1e-3)
    assert longest(cleaned.solid) == pytest.approx(180, abs=1e-3) and cleaned.notes == ()


def test_a_glb_of_several_placed_pieces_becomes_one_utensil(tmp_path):
    whole, scene = m3.Manifold(FORK.solid.to_mesh()), trimesh.Scene()
    for side, turn in ((whole.trim_by_plane((-1, 0, 0), -100), 0.5), (whole.trim_by_plane((1, 0, 0), 99), -2.0)):
        piece = to_trimesh(side)
        piece = trimesh.Trimesh(piece.triangles.reshape(-1, 3), np.arange(3 * len(piece.faces)).reshape(-1, 3),
                                process=False)                                  # no two faces share a vertex: all seams
        place = trimesh.transformations.rotation_matrix(turn, [1, 2, 3], [4, 5, 6]) @ np.diag([2, 2, 2, 1])
        scene.add_geometry(piece.apply_transform(np.linalg.inv(place)), transform=place)
    cleaned = read(tmp_path, scene, "fork.glb")
    assert len(cleaned.solid.decompose()) == 1
    assert cleaned.solid.volume() / cleaned.per_file_unit**3 == pytest.approx(FORK.solid.volume(), rel=1e-3)


@pytest.mark.parametrize("size", [0.001, 25])
def test_size_in_the_file_does_not_matter(size, tmp_path):
    as_it_is, scaled = read(tmp_path, FINE_FORK), read(tmp_path, FINE_FORK.copy().apply_scale(size), "scaled.stl")
    assert scaled.per_file_unit * size == pytest.approx(as_it_is.per_file_unit, rel=1e-5)
    assert bounds(scaled.solid) == pytest.approx(bounds(as_it_is.solid), abs=0.01)
    assert (scaled.solid - as_it_is.solid).volume() + (as_it_is.solid - scaled.solid).volume() < 0.01 * 180


def test_a_file_coordinate_times_the_factor_is_one_of_the_solid(tmp_path):
    speck = moved(trimesh.creation.box((1, 1, 1)), 400, 0, 0)
    cleaned = read(tmp_path, both(moved(FINE_FORK, 30, -200, 7), speck))
    assert bounds(cleaned.solid) / cleaned.per_file_unit == pytest.approx(moved(FINE_FORK, 30, -200, 7).bounds.ravel(),
                                                                          abs=0.01)


def as_obj(*meshes: trimesh.Trimesh, corner: str = "{0}", back: bool = False) -> str:
    """An .obj with one object after the other. With ``back`` its faces count back from the line where they stand."""
    lines, before = ["mtllib gone.mtl"], 0
    for mesh in meshes:
        n, faces = len(mesh.vertices), mesh.faces + 1 + before
        lines += ["o part", *(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in mesh.vertices)]
        lines += ["vt 0.5 0.5", "vn 0 0 1", "usemtl skin", "s 1"]
        lines += ["f " + " ".join(corner.format(i - before - n - 1 if back else i) for i in face) for face in faces]
        before += n
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("corner", ["{0}", "{0}/1", "{0}//1", "{0}/1/1"])
def test_an_obj_does_not_need_its_colours(corner, tmp_path):
    (tmp_path / "fork.obj").write_text(as_obj(FINE_FORK, corner=corner))
    assert same(read_utensil(tmp_path / "fork.obj"), FINE_FORK)


@pytest.mark.parametrize("bowl_first", [False, True])
def test_an_obj_whose_faces_count_back(bowl_first, tmp_path):
    """The handle has 12 faces: as few must not get lost beside a fine bowl."""
    parts = [BAR, FINE_BOWL][::-1 if bowl_first else 1]
    (tmp_path / "spoon.obj").write_text(as_obj(*parts, back=True))
    assert same(read_utensil(tmp_path / "spoon.obj"), BAR_SPOON)


def test_an_obj_as_other_programs_write_it(tmp_path):
    """Faces with four corners, tabs, a fourth number, remarks, a mark for the letters used, and Windows line ends."""
    x, y, z = np.array(list(product((0, 180), (0, 12), (0, 2)))).T
    text = "\ufeff# a bar\n" + "".join(f"v\t{a} {b}  {c} 1.0 # corner\n" for a, b, c in zip(x, y, z))
    text += "f 1 2 4 3\nf 5 7 8 6\nf 1 5 6 2\nf 3 4 8 7\nf 1 3 7 5\nf 2 6 8 4\nl 1 2\n"
    (tmp_path / "bar.obj").write_bytes(text.replace("\n", "\r\n").encode())
    assert read_utensil(tmp_path / "bar.obj").solid.volume() == pytest.approx(180 * 12 * 2)


@pytest.mark.parametrize("line_end", ["\n", "\r\n"])
@pytest.mark.parametrize("on", [" \\", "\\"])
def test_an_obj_with_lines_that_go_on_in_the_next(on, line_end, tmp_path):
    """Some programs break long lines so. The mark at the end of a remark is none: it can be the name of a folder."""
    on += "\n "
    text = "# C:\\forks\\\n" + "".join(f"v {x} {y}{on}{z}\n" for x, y, z in product((0, 180), (0, 12), (0, 2)))
    text += f"f 1 2 4{on}3\nf 5 7{on}8{on}6\nf 1 5 6 2\nf 3 4 8 7\nf 1 3 7 5\nf 2 6 8 4\n"
    (tmp_path / "bar.obj").write_bytes(text.replace("\n", line_end).encode())
    assert read_utensil(tmp_path / "bar.obj").solid.volume() == pytest.approx(180 * 12 * 2)


def outlined(corners: np.ndarray, height: Callable[[np.ndarray], np.ndarray], first: int = 0) -> str:
    """An .obj of a plate, 2 mm thick, whose top and bottom are one face each, from the ``first`` of the corners on."""
    n, z = len(corners), height(corners[:, 0])
    ring, after = (np.arange(n) + first) % n + 1, np.roll(np.arange(n), -1) + 1
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in np.vstack([np.c_[corners, z + 2], np.c_[corners, z]])]
    faces = [ring, ring[::-1] + n, *np.c_[np.arange(n) + 1, np.arange(n) + 1 + n, after + n, after]]
    return "\n".join(lines + ["f " + " ".join(map(str, face)) for face in faces]) + "\n"


@pytest.mark.parametrize(("rise", "first"), [(0, 17), (0.5, 0), (3, 34), (12, 34)])
def test_an_obj_face_with_many_corners_is_filled_inside_its_outline(rise, first, tmp_path):
    """As Blender writes a fork that was drawn as one outline and then bent: nothing may fill the gaps of its tines."""
    ends = [(0, -6), (110, -6), (125, -11.25)]
    for y in np.arange(4) * 6.5 - 11.25:
        ends += [(135, y), (180, y), (180, y + 3), (135, y + 3)]
    ends = np.array([*ends, (125, 11.25), (110, 6), (0, 6)], dtype=float)
    outline = np.vstack([np.linspace(a, b, max(int(np.linalg.norm(b - a) / 5), 1), endpoint=False)
                         for a, b in zip(ends, np.roll(ends, -1, axis=0))])

    def height(x: np.ndarray) -> np.ndarray:
        return rise * np.sin(x * np.pi / 180)

    (tmp_path / "fork.obj").write_text(outlined(outline, height, first))
    cleaned = read_utensil(tmp_path / "fork.obj")
    fork = m3.CrossSection([ends]).extrude(2).refine_to_length(2).warp_batch(
        lambda points: points + np.outer(height(points[:, 0]), [0, 0, 1]))
    solid = cleaned.solid.scale([1 / cleaned.per_file_unit] * 3)
    assert (solid - fork).volume() + (fork - solid).volume() < 0.02 * fork.volume() and cleaned.notes == ()


def test_an_obj_face_whose_outline_crosses_itself_is_refused(tmp_path):
    outline = np.array([(0, 0), (90, 0), (180, 12), (180, 0), (90, 12), (0, 12)], dtype=float)
    (tmp_path / "bar.obj").write_text(outlined(outline, np.zeros_like))
    with pytest.raises(Refused, match="faces with many corners"):
        read_utensil(tmp_path / "bar.obj")


@pytest.mark.parametrize("line", ["f 1 2 99999", "f -99999 1 2", "f 0 1 2", "f 1 2", "v 1 2", "f 1 2 x",
                                  "v 1 2 1.#QNAN"])                             # so Windows programs write no number
def test_an_obj_with_a_line_that_cannot_be_is_refused(line, tmp_path):
    (tmp_path / "fork.obj").write_text(as_obj(FINE_FORK) + line + "\n")
    with pytest.raises(Refused, match="damaged"):
        read_utensil(tmp_path / "fork.obj")


def test_an_obj_cut_off_between_its_parts_is_refused(tmp_path):
    """All the vertices are there, but of the bowl no face is."""
    lines = as_obj(both(BAR, FINE_BOWL)).splitlines()
    (tmp_path / "spoon.obj").write_text("\n".join(lines[:lines.index("s 1") + 13]))
    with pytest.raises(Refused, match="points that belong to no surface"):
        read_utensil(tmp_path / "spoon.obj")


def test_a_missing_library_is_not_called_a_damaged_file(tmp_path, monkeypatch):
    SPOON.export(tmp_path / "spoon.glb")

    def without(*_, **__):
        raise ModuleNotFoundError("No module named 'PIL'")

    monkeypatch.setattr(trimesh, "load_scene", without)
    with pytest.raises(ModuleNotFoundError):
        read_utensil(tmp_path / "spoon.glb")


def test_the_same_file_gives_the_same_solid(tmp_path):
    first, second = (to_trimesh(read(tmp_path, WAVY).solid) for _ in range(2))
    assert np.array_equal(first.vertices, second.vertices) and np.array_equal(first.faces, second.faces)


def test_the_solid_has_few_triangles_and_the_old_surface(tmp_path):
    fine = wavy(SPOON_SOLID, 0.55)
    cleaned = read(tmp_path, fine)
    assert len(fine.faces) > 80_000 and cleaned.solid.num_tri() < 8000
    back = to_trimesh(cleaned.solid.scale([1 / cleaned.per_file_unit] * 3))
    near, face = trimesh.sample.sample_surface(back, 400_000, seed=0)
    _, at = cKDTree(near).query(fine.vertices)
    off = np.abs(((fine.vertices - near[at]) * back.face_normals[face[at]]).sum(axis=1))
    assert np.percentile(off, 99) < 0.1 and off.max() < 0.2                     # the largest are beside sharp edges


# ---- what is put right, and said

def test_loose_specks_are_dropped_and_said(tmp_path):
    speck = moved(trimesh.creation.box((4, 4, 4)), 60, 10, 0)
    cleaned = read(tmp_path, both(FINE_FORK, speck))
    assert len(cleaned.solid.decompose()) == 1 and longest(cleaned.solid) == pytest.approx(180, abs=1e-3)
    assert len(cleaned.notes) == 1 and "loose" in cleaned.notes[0]


def test_two_large_pieces_are_refused(tmp_path):
    with pytest.raises(Refused, match="separate"):
        read(tmp_path, both(FINE_FORK, moved(FINE_FORK, 0, 40, 0)))


def test_a_small_hole_is_closed_and_said(tmp_path):
    on_top = np.linalg.norm(FINE_FORK.triangles_center - [60, 0, 1.25], axis=1)
    cleaned = read(tmp_path, cut(FINE_FORK, on_top <= np.sort(on_top)[3]))
    assert to_trimesh(cleaned.solid).is_watertight
    assert cleaned.solid.volume() / cleaned.per_file_unit**3 == pytest.approx(FORK.solid.volume(), rel=1e-3)
    assert len(cleaned.notes) == 1 and "hole" in cleaned.notes[0]


def test_a_handle_without_its_end_is_said(tmp_path):
    """It is closed flat there, 6 mm too short, and only the user can see that."""
    cleaned = read(tmp_path, cut(FINE_FORK, FINE_FORK.triangles_center[:, 0] < 6))
    assert len(cleaned.notes) == 1 and "neither end" in cleaned.notes[0]


def test_a_large_hole_is_refused(tmp_path):
    with pytest.raises(Refused, match="opening"):
        read(tmp_path, cut(SPOON, SPOON.triangles[:, :, 0].max(axis=1) > SPOON.bounds[1, 0] - 30))


def test_a_sheet_beside_the_utensil_is_refused(tmp_path):
    """It could be a bowl without a back, so it is not left out in silence as dirt is."""
    sheet = cut(FINE_FORK, FINE_FORK.triangles_center[:, 2] < 1)
    with pytest.raises(Refused, match="opening"):
        read(tmp_path, both(FINE_FORK, moved(sheet, 0, 30, 0)))


def test_a_speck_far_away_is_refused(tmp_path):
    """The utensil would be next to nothing beside the whole."""
    with pytest.raises(Refused, match="separate"):
        read(tmp_path, both(FINE_FORK, moved(trimesh.creation.box((1, 1, 1)), 1e6, 0, 0)))


# ---- damage that these tools leave, of which the user need not hear

def same(cleaned: Cleaned, mesh: trimesh.Trimesh) -> bool:
    """Whether ``mesh`` came out whole: in one piece, with its volume, and with nothing to say about it."""
    volume = cleaned.solid.volume() / cleaned.per_file_unit**3
    return len(cleaned.solid.decompose()) == 1 and volume == pytest.approx(mesh.volume, rel=0.005) and not cleaned.notes


WAVY = wavy(SPOON_SOLID, 1.5)


def test_faces_that_are_turned_over_are_turned_back(tmp_path):
    some = np.random.default_rng(0).choice(len(WAVY.faces), 60, replace=False)
    assert same(read(tmp_path, turned(WAVY, some)), WAVY)
    assert same(read(tmp_path, turned(WAVY)), WAVY)


def test_faces_that_are_there_twice_count_once(tmp_path):
    assert same(read(tmp_path, both(WAVY, turned(WAVY))), WAVY)


def test_a_wall_inside_is_dropped(tmp_path):
    """Three faces share each edge where it meets the skin."""
    half = cut(WAVY, WAVY.triangles_center[:, 0] > 60)
    rim = half.edges[trimesh.grouping.group_rows(half.edges_sorted, require_count=1)]
    middle = len(half.vertices)
    wall = trimesh.Trimesh(np.vstack([half.vertices, half.vertices[rim].mean(axis=(0, 1))]),
                           np.column_stack([rim[:, ::-1], np.full(len(rim), middle)]), process=False)
    assert same(read(tmp_path, both(WAVY, wall)), WAVY)


@pytest.mark.parametrize("inside_out", [False, True])
def test_a_skin_under_the_skin_is_dropped(inside_out, tmp_path):
    under = trimesh.Trimesh(WAVY.vertices - 0.4 * WAVY.vertex_normals, WAVY.faces, process=False)
    assert same(read(tmp_path, both(WAVY, turned(under) if inside_out else under)), WAVY)


def test_a_handle_of_few_triangles_is_not_taken_for_an_inner_skin(tmp_path):
    """Its first two are its end, which lies inside the bowl, and there are thousands of others in the bowl."""
    under = [trimesh.Trimesh(FINE_BOWL.vertices - deep * FINE_BOWL.vertex_normals, FINE_BOWL.faces, process=False)
             for deep in (0.3, 0.6)]
    end_first = BAR.faces[np.argsort(-BAR.triangles_center[:, 0], kind="stable")]
    handle = trimesh.Trimesh(BAR.vertices, end_first, process=False)
    assert same(read(tmp_path, both(handle, FINE_BOWL, *under)), BAR_SPOON)


def with_slivers() -> trimesh.Trimesh:
    """A spoon drawn in a program and closed, but uniting its parts left triangles that are next to nothing wide."""
    flat = m3.CrossSection.square((15.3, 0.7), True).offset(0.85, m3.JoinType.Round, 2, 48)
    handle = flat.extrude(130, 130, 0, (0.7, 1)).rotate([90, 0, 90])
    return to_trimesh((handle + BOWL.translate([150, 0, 4])).refine_to_length(1.5))


@pytest.mark.parametrize("inside_out", [False, True])
def test_a_closed_model_with_slivers_is_read(inside_out, tmp_path):
    spoon = with_slivers()
    cleaned = read(tmp_path, turned(spoon) if inside_out else spoon)
    assert same(cleaned, spoon)


def test_specks_and_hollows_of_a_closed_model_are_treated_as_always(tmp_path):
    spoon, speck = with_slivers(), moved(trimesh.creation.box((4, 4, 4)), 60, 20, 0)
    hollow = turned(moved(trimesh.creation.box((3, 3, 1)), 60, 0, 0))
    cleaned = read(tmp_path, both(spoon, speck, hollow))
    assert len(cleaned.notes) == 1 and "loose" in cleaned.notes[0]
    assert same(replace(cleaned, notes=()), spoon)


def test_what_is_wrong_with_a_model_with_slivers_is_not_passed_over(tmp_path, monkeypatch):
    """The first refusal stays if the model is not closed, or if it does not pass the last look."""
    spoon = with_slivers()
    with pytest.raises(Refused, match="damaged in too many places"):
        read(tmp_path, cut(spoon, np.arange(len(spoon.faces)) == 5))
    monkeypatch.setattr(reading, "_simple", lambda solid: solid.trim_by_plane((1, 0, 0), 60))
    with pytest.raises(Refused, match="damaged in too many places"):
        read(tmp_path, spoon)


def sharing_a_vertex() -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """The bowl and its handle, with one corner of the handle moved to the nearest vertex of the bowl."""
    away = np.linalg.norm(FINE_BOWL.vertices[:, None] - BAR.vertices, axis=2)
    one, corner = np.unravel_index(away.argmin(), away.shape)
    places = BAR.vertices.copy()
    places[corner] = FINE_BOWL.vertices[one]
    return FINE_BOWL, trimesh.Trimesh(places, BAR.faces, process=False)


@pytest.mark.parametrize("inside_out", [None, 0, 1])
def test_two_bodies_that_share_one_vertex(inside_out, tmp_path):
    """They hang together there, and yet each has to be turned on its own."""
    bowl, handle = sharing_a_vertex()
    whole = to_trimesh(to_manifold(bowl) + to_manifold(handle))
    assert same(read(tmp_path, both(*turned_at(inside_out, bowl, handle))), whole)


@pytest.mark.parametrize("aside", [(0, 0.02, 0), (0, 0.2, 0), (0.1, 0.05, 0.03)])
def test_two_skins_that_cross_everywhere_give_one_clean_solid(aside, tmp_path):
    """Their union is full of thin places, which simplifying closes."""
    solid = read(tmp_path, both(WAVY, moved(WAVY, *aside))).solid
    assert len(solid.decompose()) == 1 and reads_back_closed(to_trimesh(solid))


def test_an_open_piece_inside_is_dropped(tmp_path):
    under = trimesh.Trimesh(WAVY.vertices - 0.4 * WAVY.vertex_normals, WAVY.faces, process=False)
    assert same(read(tmp_path, both(WAVY, cut(under, under.triangles_center[:, 0] > 60))), WAVY)


def test_a_skin_in_pieces_that_nearly_meet_is_joined(tmp_path):
    """Each piece has its own placement, so the vertices they share differ by a rounding."""
    scene, far = trimesh.Scene(), WAVY.triangles_center[:, 0] > 60
    for gone, turn in ((far, 0.5), (~far, -2.0)):
        place = trimesh.transformations.rotation_matrix(turn, [1, 2, 3], [4, 5, 6])
        scene.add_geometry(cut(WAVY, gone).apply_transform(np.linalg.inv(place)), transform=place)
    assert same(read(tmp_path, scene, "spoon.glb"), WAVY)


@pytest.mark.parametrize("inside_out", [None, 0, 1])
def test_two_closed_pieces_that_touch_are_joined(inside_out, tmp_path):
    halves = [to_trimesh(half) for half in closed_solid(WAVY).split_by_plane((1, 0, 0), 60)]
    assert same(read(tmp_path, both(*turned_at(inside_out, *halves))), WAVY)


def blocks(full: np.ndarray) -> trimesh.Trimesh:
    """The skin of the full cells, 4 x 4 x 2 mm, of a grid. Where two skins meet, their squares are cut alike."""
    full, corners = np.pad(full, 1), []
    for axis, (ahead, u, v) in enumerate(np.eye(3)[[[0, 1, 2], [1, 2, 0], [2, 0, 1]]]):
        for side in (0, 1):
            at = np.argwhere(full & ~np.roll(full, 1 - 2 * side, axis)) + side * ahead
            two = np.stack([at, at + u, at + u + v, at, at + u + v, at + v], axis=1).reshape(-1, 3, 3)
            corners.append(two if side else two[:, ::-1])
    corners = np.concatenate(corners).reshape(-1, 3) * [4, 4, 2]
    return trimesh.Trimesh(corners, np.arange(len(corners)).reshape(-1, 3), process=True)


def test_a_rim_that_stands_on_the_floor_of_a_spoon(tmp_path):
    """The faces between them are walls, and not the smaller part of the floor that the rim goes round."""
    floor, rim = np.zeros((2, 45, 7, 3), dtype=bool)
    floor[:35, 2:5, 0] = floor[34:, :, 0] = rim[34:, :, 1:] = True
    rim[36:43, 2:5] = False
    spoon = both(blocks(floor), blocks(rim))
    assert spoon.is_watertight and same(read(tmp_path, spoon), spoon)


@pytest.mark.parametrize("handle_thick, head_from_to", [(4, (0, 3)), (2, (1.3, 1.9))], ids=["thick", "thin head"])
@pytest.mark.parametrize("inside_out", [None, 0, 1])
def test_bodies_that_reach_into_each_other_and_share_a_triangle_are_not_misread(inside_out, handle_thick, head_from_to,
                                                                                tmp_path):
    """With the triangle taken for a wall, one of them ends up inside out: all their surface is there, and no volume.

    In a thin head there is no room for a cell of the look at the volume. A ray still goes in and out in a wrong order.
    """
    handle = to_trimesh(box((0, 100), (-6, 6), (0, handle_thick)).refine_to_length(4))
    shared = handle.triangles[np.linalg.norm(handle.triangles_center - [95, 0, handle_thick], axis=1).argmin()]
    head = m3.Manifold.hull_points(np.vstack([shared, *product([120, 180], [-9, 9], head_from_to)]))
    with pytest.raises(Refused, match="got lost"):
        read(tmp_path, both(*turned_at(inside_out, handle, to_trimesh(head))))


# ---- the last look, if one of the steps before went wrong

def test_a_handle_that_got_lost_is_noticed(tmp_path, monkeypatch):
    monkeypatch.setattr(reading, "outside", lambda _, __, faces: np.zeros(len(faces), dtype=bool))
    with pytest.raises(Refused, match="got lost"):
        read(tmp_path, both(FINE_BOWL, BAR))


@pytest.mark.parametrize("inside_out", [0, 1])
def test_a_body_that_was_turned_wrongly_is_noticed(inside_out, tmp_path, monkeypatch):
    monkeypatch.setattr(reading, "_outward", lambda _, faces: faces)
    with pytest.raises(Refused, match="got lost"):
        read(tmp_path, both(*turned_at(inside_out, *sharing_a_vertex())))


def test_ends_that_got_lost_are_noticed(tmp_path, monkeypatch):
    """The last 0.7 mm of the tines are too little of the surface to be missed there."""
    simple = reading._simple
    monkeypatch.setattr(reading, "_simple", lambda solid: simple(solid).trim_by_plane((-1, 0, 0), -179.3))
    with pytest.raises(Refused, match="got lost"):
        read(tmp_path, FINE_FORK)


def test_thousands_of_specks_and_holes_do_not_take_long(tmp_path):
    rng = np.random.default_rng(0)
    dirt = [trimesh.creation.box((0.2, 0.2, 0.2)).apply_translation(at) for at in rng.uniform(-30, 30, (5000, 3))]
    start = time.perf_counter()
    read(tmp_path, cut(both(WAVY, *dirt), np.arange(len(WAVY.faces) + 60_000) % 50 == 0))
    assert time.perf_counter() - start < 15


# ---- what is no mesh

@pytest.mark.parametrize(("name", "content"), [
    ("letter.stl", b"Dear reader, this is a letter and no fork.\n" * 20), ("empty.stl", b""),
    ("fork.step", b"ISO-10303-21;"), ("letter.obj", b"Dear reader\n"), ("letter.glb", b"Dear reader\n"),
    ("empty.glb", b""), ("fork", b""), ("flat.obj", b"v 0 0\nv 9 0\nv 0 9\nv 9 9\nf 1 2 3\nf 2 4 3\n")])
def test_files_that_are_no_mesh_are_refused(name, content, tmp_path):
    (tmp_path / name).write_bytes(content)
    with pytest.raises(Refused, match=name):
        read_utensil(tmp_path / name)


@pytest.mark.parametrize("kind", ["stl", "obj", "glb"])
def test_a_damaged_file_is_read_or_refused(kind, tmp_path):
    """Whatever is wrong with it, the answer is a sentence."""
    whole, path, rng = SPOON.export(file_type=kind), tmp_path / f"spoon.{kind}", np.random.default_rng(0)
    whole = whole.encode() if isinstance(whole, str) else whole
    for _ in range(30):
        content = np.frombuffer(whole, np.uint8).copy()
        content[rng.integers(0, len(content), 5)] = rng.integers(0, 256, 5)
        path.write_bytes(content.tobytes()[:rng.integers(len(content))] if rng.random() < 0.5 else content.tobytes())
        with contextlib.suppress(Refused):
            read_utensil(path)


def test_a_damaged_file_prints_no_traceback(tmp_path):
    """trimesh logs one for a normal that is no number, and a program without a log shows it in the terminal."""
    text = SPOON.export(file_type="stl_ascii")
    (tmp_path / "spoon.stl").write_text(text.replace("facet normal ", "facet normal x", 1))
    run = subprocess.run([sys.executable, "-c", "import sys; from easyholdstrap.reading import read_utensil\n"
                          "read_utensil(sys.argv[1])", tmp_path / "spoon.stl"], capture_output=True, text=True)
    assert (run.returncode, run.stdout, run.stderr) == (0, "", "")


def packed_glb(tmp_path, change) -> Path:
    """A .glb whose list of contents was put through ``change``."""
    content = SPOON.export(file_type="glb")
    end = 20 + int.from_bytes(content[12:16], "little")
    header = json.loads(content[20:end])
    change(header)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 4)
    rest = len(text).to_bytes(4, "little") + content[16:20] + text + content[end:]
    path = tmp_path / "spoon.glb"
    path.write_bytes(content[:8] + (12 + len(rest)).to_bytes(4, "little") + rest)
    return path


def compressed(header):
    header["extensionsUsed"] = header["extensionsRequired"] = ["KHR_draco_mesh_compression"]
    for accessor in header["accessors"]:
        del accessor["bufferView"]


def with_fractions(header):
    header["accessors"][header["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["normalized"] = True


def with_changed_places(header):
    header["accessors"][header["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["sparse"] = {"count": 1}


def with_changed_corners(header):
    header["accessors"][header["meshes"][0]["primitives"][0]["indices"]]["sparse"] = {"count": 1}


def with_copies(header):
    header["extensionsUsed"] = ["EXT_mesh_gpu_instancing"]


def with_bones(header):
    header["skins"] = [{"joints": [0]}]
    next(node for node in header["nodes"] if "mesh" in node)["skin"] = 0


def in_fans(header):
    header["meshes"][0]["primitives"][0]["mode"] = 6


def bent(header):
    header["meshes"][0]["weights"] = [0, 0.5]


@pytest.mark.parametrize("change", [compressed, with_fractions, with_changed_places, with_changed_corners, with_copies,
                                    with_bones, in_fans, bent])
def test_a_glb_that_would_be_read_wrongly_is_refused(change, tmp_path):
    """trimesh passes over each of these without an error."""
    assert same(read_utensil(packed_glb(tmp_path, dict)), SPOON)
    with pytest.raises(Refused, match="without compression"):
        read_utensil(packed_glb(tmp_path, change))


@pytest.mark.parametrize("kind", ["stl", "obj", "glb"])
def test_a_file_with_places_that_are_no_numbers_is_refused(kind, tmp_path):
    triangles = FINE_FORK.triangles.copy()
    triangles[0, 0, 0] = np.nan
    mesh = trimesh.Trimesh(triangles.reshape(-1, 3), np.arange(triangles.size // 3).reshape(-1, 3), process=False)
    with pytest.raises(Refused, match="damaged"):
        read(tmp_path, mesh, f"fork.{kind}")


@pytest.mark.parametrize("kept", [0.99, 0.5, 0.001])
def test_an_stl_cut_off_in_its_second_part_is_refused(kept, tmp_path):
    bowl, handle = (mesh.export(file_type="stl_ascii") for mesh in (FINE_BOWL, BAR))
    (tmp_path / "spoon.stl").write_text(bowl + "\n" + handle + "\n")
    assert same(read_utensil(tmp_path / "spoon.stl"), BAR_SPOON)
    (tmp_path / "spoon.stl").write_text(bowl + "\n" + handle[:int(kept * len(handle))])
    with pytest.raises(Refused, match="damaged"):
        read_utensil(tmp_path / "spoon.stl")


@pytest.mark.parametrize("mesh", [
    trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 2], [1, 3, 2]]),
    trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]], process=False),
    trimesh.Trimesh(np.random.default_rng(0).uniform(0, 9, (6000, 3)), np.arange(6000).reshape(-1, 3)),
], ids=["sheet", "line", "confetti"])
def test_what_encloses_nothing_is_refused(mesh, tmp_path):
    with pytest.raises(Refused, match="opening|damaged"):
        read(tmp_path, mesh)


def test_a_file_that_is_too_large_is_refused(tmp_path):
    with (tmp_path / "huge.stl").open("wb") as file:
        file.truncate(MAX_BYTES + 1)
    with pytest.raises(Refused, match="100 MB"):
        read_utensil(tmp_path / "huge.stl")


def test_a_file_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(Refused, match="gone.stl"):
        read_utensil(tmp_path / "gone.stl")
