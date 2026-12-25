"""The fork or spoon that the holder carries, as a closed solid in the utensil frame.

The frame: x runs along the middle of the handle, from its free end at x = 0 toward the tip; z points to the side that
carries food; y makes the frame right-handed. Lengths are in mm.

A person's own utensils are kept in a folder each, by their names, beside the fit.
"""

from __future__ import annotations

import errno
import json
from contextlib import suppress
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, get_args

import manifold3d as m3
import trimesh

from easyholdstrap.errors import Refused
from easyholdstrap.fit import home
from easyholdstrap.meshfile import read_mesh
from easyholdstrap.shapes import bounds
from easyholdstrap.solid import canonical, closed_solid, part_contacts, reads_back_closed, to_manifold, to_trimesh

Kind = Literal["fork", "spoon"]

EXAMPLE = "example-fork"
LENGTH_RANGE = (100, 300)                                   # of a person's own one
_FORK_AXIS_Z = 1.25                                         # its handle's middle in the file, where it is upside down
_SHAPE, _ABOUT, _FORMAT = "utensil.stl", "utensil.json", 1
_LONGEST_NAME = 60


class Taken(Refused):
    """There is a utensil of this name already. The page asks whether to replace it, and the command has an option."""

    def __init__(self, name: str) -> None:
        super().__init__(f"There is already a utensil named {name!r}; choose another name, or say that the new one "
                         "takes its place (in the command: --replace).")
        self.name = name


@dataclass(frozen=True, eq=False)
class Utensil:
    name: str
    kind: Kind
    solid: m3.Manifold              # in the utensil frame
    length_mm: float

    @property
    def pokes(self) -> bool:
        """Whether food is stuck on it. Then it is held with its food side away from the palm, else toward the palm.

        When the palm looks down, a fork's tines so point down into the food, and a spoon's food side looks up.
        """
        return self.kind == "fork"

    def mirrored(self) -> Utensil:
        """Its mirror image, y turned over. A left hand's parts are made for this one and then mirrored themselves."""
        return replace(self, solid=self.solid.mirror([0, 1, 0]))

    def turned_over(self) -> Utensil:
        """After half a turn about its handle: z points to its back then."""
        return replace(self, solid=self.solid.rotate([180, 0, 0]))


def example_fork() -> Utensil:
    """The fork that comes with easyholdstrap, to try it without a utensil of one's own.

    Its tines bend toward the food side, as on a real fork: that side is hollow.
    """
    with resources.files("easyholdstrap").joinpath("data/fork.stl").open("rb") as file:
        solid = closed_solid(trimesh.load_mesh(file, file_type="stl"))
    solid = solid.rotate([180, 0, 0]).translate([0, 0, _FORK_AXIS_Z])
    return Utensil(EXAMPLE, "fork", solid, float(bounds(solid)[3]))


# ---- a person's own ones, kept for later

def utensil_names() -> list[str]:
    """The names of the saved utensils, in order. The example fork is not among them."""
    try:
        return sorted(path.name for path in _folder().iterdir() if path.name[0] != "." and (path / _ABOUT).is_file())
    except FileNotFoundError:                               # nothing has been saved yet
        return []
    except OSError as error:
        raise _closed(error) from error


def check_name(name: str, replace: bool = False) -> None:
    """Refuse a name under which a utensil cannot be saved: a ``Taken`` one too, unless it may be ``replace``d."""
    if not _safe(name):
        raise Refused(f"A utensil cannot be named {name!r}; choose a name of at most {_LONGEST_NAME} characters that "
                      "starts with a letter or a digit, has no slash in it, and does not end with a space.")
    if name == EXAMPLE:
        raise Refused(f"{EXAMPLE} is the fork that comes with easyholdstrap; choose another name.")
    if not replace and _is_there(name):
        raise Taken(name)


def save_utensil(utensil: Utensil, replace: bool = False) -> Path:
    """Keep ``utensil`` for later under its name; returns its folder.

    It is written beside the others first, and takes its place when it is whole. An earlier one that it replaces is put
    aside just before, and comes back if the new one cannot take its place. Only if the computer itself stops between
    these two steps, both are left in a hidden folder.
    """
    check_name(utensil.name, replace)
    mesh = canonical(to_trimesh(part_contacts(utensil.solid)))
    if not reads_back_closed(mesh):
        raise Refused("The utensil does not come out as one closed solid, so it cannot be kept; check its sizes, or "
                      "make a better 3D model.")
    about = {"format": _FORMAT, "kind": utensil.kind, "length_mm": utensil.length_mm}
    folder = _folder() / utensil.name
    try:
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent, prefix=".saving-") as beside:
            new, old = Path(beside) / "new", Path(beside) / "old"
            new.mkdir()
            (new / _SHAPE).write_bytes(mesh.export(file_type="stl"))
            (new / _ABOUT).write_bytes(json.dumps(about, indent=2).encode() + b"\n")
            try:
                if replace:
                    with suppress(FileNotFoundError):       # there may be none
                        folder.rename(old)
                new.rename(folder)                          # fails if another one has been saved there by now
            except BaseException:
                if old.exists() and not folder.exists():
                    old.rename(folder)
                raise
    except OSError as error:
        if error.errno in (errno.EEXIST, errno.ENOTEMPTY):
            raise Taken(utensil.name) from error
        raise Refused(f"{folder} cannot be written ({error.strerror}); make its folder writable, or name another "
                      "folder in EASYHOLDSTRAP_HOME.") from error
    return folder


def load_utensil(name: str) -> Utensil:
    """The utensil that was saved under this name."""
    folder = _folder() / name
    if not _safe(name) or not _is_there(name):
        raise Refused(f"There is no utensil named {name!r}; add it first, or choose another one.")
    try:
        about = json.loads((folder / _ABOUT).read_text(encoding="utf-8"))
        length_mm, (low, high) = float(about["length_mm"]), LENGTH_RANGE
        if about["format"] != _FORMAT or about["kind"] not in get_args(Kind) or not low <= length_mm <= high:
            raise ValueError(about)
        solid = to_manifold(canonical(trimesh.Trimesh(*read_mesh(folder / _SHAPE))))
        return Utensil(name, about["kind"], solid, length_mm)
    except (OSError, ValueError, TypeError, KeyError, m3.ManifoldError, Refused) as error:
        raise Refused(f"The files in {folder} are damaged, cannot be read, or come from another version of "
                      "easyholdstrap; add the utensil again (in the command: --replace).") from error


def _folder() -> Path:
    return home() / "utensils"


def _is_there(name: str) -> bool:
    try:
        return (_folder() / name).exists()
    except OSError as error:
        raise _closed(error) from error


def _closed(error: OSError) -> Refused:
    return Refused(f"{error.filename} cannot be read ({error.strerror}); make it readable, or name another folder in "
                   "EASYHOLDSTRAP_HOME.")


def _safe(name: str) -> bool:
    """Whether it is the name of a folder in ``_folder()`` and nothing else, and not mistaken for an option."""
    return (0 < len(name) <= _LONGEST_NAME and name[0].isalnum() and name.isprintable() and not name.endswith(" ")
            and not set(name) & set("/\\"))
