"""Mesh files: .stl, .obj and .glb as vertices and faces, or a refusal that says what is wrong with the file."""

from __future__ import annotations

import io
import json
import logging
import re
from itertools import pairwise
from pathlib import Path

import manifold3d as m3
import numpy as np
import trimesh

from easyholdstrap.errors import Refused

logging.getLogger("trimesh").addHandler(logging.NullHandler())                  # or it prints tracebacks for bad files

EXTENSIONS = (".stl", ".obj", ".glb")
MAX_BYTES = 100_000_000


def read_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The vertices and faces in the file, all its pieces placed together. Colours and textures are not read."""
    kind = path.suffix.lower()
    if kind not in EXTENSIONS:
        raise Refused(f"{path.name} is no {', '.join(EXTENSIONS[:-1])} or {EXTENSIONS[-1]} file; export the utensil "
                      "again as .stl.")
    try:
        if path.stat().st_size > MAX_BYTES:
            raise Refused(f"{path.name} is larger than {MAX_BYTES // 10**6} MB; export the utensil again with less "
                          "detail.")
        content = path.read_bytes()
    except OSError as error:
        raise Refused(f"{path} cannot be read ({error.strerror}); choose another file.") from error
    refusal = Refused(f"There is no 3D model in {path.name} that can be read: the file is damaged, or of another kind "
                      "than its name says; export the utensil again as .stl.")
    try:
        plain = kind != ".glb" or _plain(content)
        if plain:
            vertices, faces = _obj(content) if kind == ".obj" else _stl_or_glb(content, kind)
            if not np.isfinite(vertices[faces]).all():
                raise ValueError("a place that is no number")
    except (ImportError, Refused):                          # the fault is not in the file, or known by name
        raise
    except Exception as error:                              # a damaged file can raise anything in trimesh
        raise refusal from error
    if not plain:
        raise Refused(f"{path.name} is compressed, or put together, in a way that easyholdstrap cannot read; export "
                      "the utensil again as a plain mesh without compression, or as .stl.")
    if not len(faces) or not 0 < longest(vertices[faces]) < np.inf:
        raise refusal
    return vertices, faces


def _obj(content: bytes) -> tuple[np.ndarray, np.ndarray]:
    """The vertices and faces of an .obj; its other lines are for colours, names and the like.

    Each corner of a face starts with the number of its vertex: from 1, or back from the line where it stands if it is
    below 0. trimesh needs one more library as soon as there are colours, and gets the numbers below 0 wrong.
    """
    content = re.sub(rb"#(?<!\S#)[^\r\n]*", b"", content.removeprefix(b"\xef\xbb\xbf"))          # 1.#QNAN is no remark
    content = re.sub(rb"\\\r?\n", b" ", content)                                # such a line goes on in the next
    vertices, faces, outlines = [], [], []
    for line in content.splitlines():
        kind, *words = line.split() or [b""]
        if kind == b"v":
            x, y, z = words[:3]
            vertices.append((float(x), float(y), float(z)))
        elif kind == b"f":
            first, second, third, *more = corners = [i - 1 if i >= 0 else i + len(vertices)
                                                     for i in (int(word.split(b"/")[0]) for word in words)]
            if len(corners) > 4:
                outlines.append(corners)
            else:
                faces += [(first, a, b) for a, b in pairwise((second, third, *more))]
    vertices = np.array(vertices)
    with np.errstate(all="ignore"):                         # for numbers that are none: they are refused later
        for corners in outlines:                            # their places can stand further down
            faces += [[corners[i] for i in face] for face in _filled(vertices[corners])]
    faces = np.array(faces)
    if faces.min() < 0:
        raise ValueError("faces point nowhere")
    if longest(vertices[faces]) < 0.98 * longest(vertices):
        raise Refused("The file has points that belong to no surface, so a part of the utensil may be missing; export "
                      "all of it again, or export it as .stl.")
    return vertices, faces


def _filled(outline: np.ndarray) -> np.ndarray:
    """The triangles that fill a face with these corners. It can be bent a little, and then it is seen from above.

    A fan from one corner would also fill what the outline goes round, such as the gaps between the tines of a fork.
    """
    points = outline - outline.mean(axis=0)
    up = np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0)              # twice the area of the face
    along = np.cross(up, np.eye(3)[np.abs(up).argmin()])
    across = np.cross(up, along)
    flat = points @ np.column_stack([along / np.linalg.norm(along), across / np.linalg.norm(across)])
    triangles = m3.triangulate([flat])
    a, b, c = flat[triangles].transpose(1, 0, 2)
    twice = np.abs(np.linalg.det(np.stack([b - a, c - a], axis=1))).sum() - np.linalg.norm(up)
    if len(triangles) != len(outline) - 2 or twice > 1e-4 * longest(outline) ** 2:
        raise Refused("The file has faces with many corners that cannot be cut into triangles, for they cross "
                      "themselves; export the utensil again with triangles only, or as .stl.")
    return triangles


def _stl_or_glb(content: bytes, kind: str) -> tuple[np.ndarray, np.ndarray]:
    if kind == ".stl" and len(content) != 84 + 50 * int.from_bytes(content[80:84], "little"):       # then it is text
        content = content.decode(errors="replace").encode()                     # or trimesh needs one more library
        if not content.strip().rpartition(b"\n")[2].strip().lower().startswith(b"endsolid"):
            raise ValueError("cut off, and trimesh would leave out the last part without an error")
    as_it_is = {"skip_materials": True} if kind == ".glb" else {"process": False}               # or faces are dropped
    with np.errstate(all="ignore"):                         # for numbers that are none: they are refused later
        mesh = trimesh.load_scene(io.BytesIO(content), file_type=kind[1:], **as_it_is).to_mesh()
    return np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=np.int64)


def _plain(content: bytes) -> bool:
    """Whether this .glb has its shape in plain triangles, for trimesh passes over all else without an error.

    That is: compressed places, whole numbers that stand for fractions, places that are changed afterwards, copies that
    an extension makes, bones, a shape between several others, and faces in fans.
    """
    header = json.loads(content[20:20 + int.from_bytes(content[12:16], "little")])
    meshes, used = header["meshes"], " ".join(header.get("extensionsUsed", []))
    parts = [part for mesh in meshes for part in mesh["primitives"]]
    numbers = {part["attributes"]["POSITION"] for part in parts}
    numbers |= {part["indices"] for part in parts if "indices" in part}
    return not ("compression" in used or "instancing" in used
                or any("sparse" in accessor or accessor.get("normalized")
                       for accessor in (header["accessors"][i] for i in numbers))
                or any("skin" in node for node in header.get("nodes", []))
                or any(any(thing.get("weights", [])) for thing in meshes + header.get("nodes", []))
                or any(part.get("mode") == 6 for part in parts))


def longest(points: np.ndarray) -> float:
    """The longest side of the box round these points."""
    return float(np.ptp(points.reshape(-1, 3), axis=0).max())
