"""The files a person prints from: one STL per part, lying as it should be printed, and a README.txt.

Everything is made and checked before the first file is written. The same input gives the same bytes.
"""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import manifold3d as m3
import trimesh

from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit
from easyholdstrap.holder import Holder
from easyholdstrap.parts import Draft, Side
from easyholdstrap.readme import Parts, holder_readme, pocket_readme, test_pieces_readme
from easyholdstrap.shapes import bounds
from easyholdstrap.solid import canonical, part_contacts, reads_back_closed, to_trimesh
from easyholdstrap.testpieces import screw_and_key, test_pieces

_README = "README.txt"


def printable(draft: Draft, fit: Fit, hand: Side) -> trimesh.Trimesh:
    """``draft`` finished for ``hand``, turned the way it is printed, on z = 0 and centred on x and y.

    ``Refused`` unless it is one closed solid that is still one when read back from its STL file.
    """
    refusal = Refused("A part does not come out as one closed solid, so it cannot be printed; "
                      "change the size you entered last and try again.")
    solid = draft.finished(fit, hand).transform(draft.placed(hand).print_pose)
    if solid.status() != m3.Error.NoError or len(solid.decompose()) != 1:
        raise refusal
    low_x, low_y, low_z, high_x, high_y, _ = bounds(solid)
    solid = solid.translate([-(low_x + high_x) / 2, -(low_y + high_y) / 2, -low_z])
    mesh = canonical(to_trimesh(part_contacts(solid)))
    if not reads_back_closed(mesh):
        raise refusal
    return mesh


def write_test_pieces(folder: Path, fit: Fit) -> list[Path]:
    """Write the four test pieces and their README.txt into ``folder``, made if need be; returns the files."""
    parts = _for_both_hands(test_pieces(fit), fit)
    return _write(folder, {f"{name}.stl": mesh for name, mesh in parts.items()}, test_pieces_readme(fit))


def write_holder(folder: Path, holder: Holder) -> list[Path]:
    """Write every part of ``holder`` once, with a README.txt that says how many to print; returns the files."""
    parts = _for_this_hand(holder, "plate", "link", "pocket", "wedge")
    parts |= _for_both_hands(screw_and_key(holder.fit), holder.fit)
    return _write(folder, *_named(holder, parts, holder_readme))


def write_pocket(folder: Path, holder: Holder) -> list[Path]:
    """Write only what another utensil needs on a holder that is there already: the pocket and, if needed, its wedge."""
    parts = _for_this_hand(holder, "pocket", "wedge")
    return _write(folder, *_named(holder, parts, pocket_readme))


def zipped(write: Callable[..., list[Path]], *args) -> bytes:
    """The files that ``write(folder, *args)`` writes, as one zip. All have the same date, so its bytes never change."""
    packed = io.BytesIO()
    with TemporaryDirectory() as folder, zipfile.ZipFile(packed, "w") as files:
        for path in write(Path(folder), *args):
            entry = zipfile.ZipInfo(path.name, date_time=(1980, 1, 1, 0, 0, 0))
            files.writestr(entry, path.read_bytes(), zipfile.ZIP_DEFLATED)
    return packed.getvalue()


def part_file(part: str, utensil: str) -> str:
    """The name of the file of a ``part`` that is made for one ``utensil``, whatever that is called."""
    return f"{part}-{safe_name(utensil)}.stl"


def safe_name(utensil: str) -> str:
    """What stands for this ``utensil`` in the name of a file, on any system.

    A name that had to be changed for that gets some digits that stand for the full one, so that two utensils never end
    in the same file.
    """
    letters = unicodedata.normalize("NFKD", utensil).encode("ascii", "ignore").decode().lower()
    plain = re.sub("[^a-z0-9]+", "-", letters)[:40].strip("-")
    if plain != utensil:
        plain = f"{plain or 'utensil'}-{sha256(utensil.encode()).hexdigest()[:6]}"
    return plain


def _for_this_hand(holder: Holder, *names: str) -> Parts:
    """Those of the parts with these ``names`` that ``holder`` has."""
    return {name: printable(holder.drafts[name], holder.fit, holder.hand) for name in names if name in holder.drafts}


def _for_both_hands(drafts: dict[str, Draft], fit: Fit) -> Parts:
    """Always "right": a mirrored screw would have a left-handed thread, and the other ones are symmetrical."""
    return {name: printable(draft, fit, "right") for name, draft in drafts.items()}


def _named(holder: Holder, parts: Parts, readme: Callable[..., str]) -> tuple[dict[str, trimesh.Trimesh], str]:
    """The parts by the names of their files, and the text of the README.txt that is made for them."""
    files = {name: part_file(name, holder.utensil.name) if name in ("pocket", "wedge") else f"{name}.stl"
             for name in parts}
    return {files[name]: mesh for name, mesh in parts.items()}, readme(holder, parts, files)


def _stl(mesh: trimesh.Trimesh) -> bytes:
    return bytes(mesh.export(file_type="stl"))


def _write(folder: Path, meshes: dict[str, trimesh.Trimesh], readme: str) -> list[Path]:
    """Write the files beside the old ones first; only when all are there do they take their places, one by one.

    So a full disk leaves the folder as it was. But if one cannot take its place, as where a folder has its name, those
    before it stay new. README.txt comes last, so it never speaks of a part that is not there yet.
    """
    files = {name: _stl(mesh) for name, mesh in meshes.items()} | {_README: readme.encode("utf-8")}
    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder, prefix=".easyholdstrap-") as beside:
            for name, content in files.items():
                (Path(beside) / name).write_bytes(content)
            for name in files:
                (Path(beside) / name).replace(folder / name)
    except OSError as error:
        raise Refused(f"The files cannot be written to {folder} ({error.strerror}); make room there, or make it "
                      "writable (in the command: or choose another folder).") from error
    return [folder / name for name in files]
