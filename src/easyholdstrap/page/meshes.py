"""The meshes that the browser fetches for its drawings: .stl files in a folder that goes away with the program."""

from __future__ import annotations

import hashlib
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident

import manifold3d as m3

from easyholdstrap.solid import to_trimesh

MESH_URL = "/easyholdstrap-meshes"


@cache
def _folder() -> TemporaryDirectory:
    return TemporaryDirectory(prefix="easyholdstrap-")


def mesh_folder() -> Path:
    """Where the drawn meshes lie, for as long as the program runs."""
    return Path(_folder().name)


def forget_meshes() -> None:
    _folder().cleanup()
    _folder.cache_clear()


def mesh_url(solid: m3.Manifold) -> str:
    """The address of ``solid`` as an .stl file, which is named by its content and so is written only once.

    It gets its name when all of it is there, for another page can want the same one at that moment.
    """
    content = to_trimesh(solid).export(file_type="stl")
    file = mesh_folder() / f"{hashlib.sha256(content).hexdigest()[:24]}.stl"
    if not file.exists():
        part = file.with_suffix(f".{get_ident()}")
        part.write_bytes(content)
        part.replace(file)
    return f"{MESH_URL}/{file.name}"
