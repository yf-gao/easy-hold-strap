"""Utensils are kept for later under a name."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from easyholdstrap.errors import Refused
from easyholdstrap.output import write_pocket
from easyholdstrap.shapes import bounds
from easyholdstrap.sizing import Real, sized
from easyholdstrap.utensil import Utensil, check_name, load_utensil, save_utensil, utensil_names
from helpers import FORK, curved, holder
from test_sizing import MEASURED, laid


def named(name: str, other: Utensil = FORK) -> Utensil:
    return Utensil(name, other.kind, other.solid, other.length_mm)


def spoon(name: str = "spoon", real: Real = MEASURED) -> Utensil:
    return sized(name, "spoon", laid(), real)[0]


def contents(folder: Path) -> dict[str, bytes]:
    return {str(path.relative_to(folder)): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


@pytest.mark.parametrize("u", [spoon(), named("My fork"), curved(12, 12, 5, 150)], ids=lambda u: u.name)
def test_a_saved_utensil_comes_back_the_same(u):
    save_utensil(u)
    back = load_utensil(u.name)
    assert (back.name, back.kind, back.length_mm) == (u.name, u.kind, u.length_mm)
    assert back.solid.volume() == pytest.approx(u.solid.volume(), abs=0.001)
    assert bounds(back.solid) == pytest.approx(bounds(u.solid), abs=0.001)
    save_utensil(back, replace=True)
    assert load_utensil(u.name).solid.volume() == back.solid.volume()                       # it does not drift


def test_the_pocket_of_a_saved_utensil_is_the_same_file(tmp_path):
    u = spoon()
    save_utensil(u)
    back = load_utensil(u.name)
    assert (back.solid.to_mesh().tri_verts == u.solid.to_mesh().tri_verts).all()            # also in the same order
    for name, one in (("before", u), ("after", back)):
        write_pocket(tmp_path / name, holder(one))
    assert contents(tmp_path / "before") == contents(tmp_path / "after")


def test_an_earlier_utensil_is_not_overwritten(easyholdstrap_home):
    folder = save_utensil(named("fork"))
    assert folder == easyholdstrap_home / "utensils" / "fork"
    before = contents(easyholdstrap_home)
    with pytest.raises(Refused, match="fork.*--replace"):
        save_utensil(spoon("fork"))
    assert contents(easyholdstrap_home) == before and load_utensil("fork").kind == "fork"
    save_utensil(spoon("fork"), replace=True)
    assert load_utensil("fork").kind == "spoon" and utensil_names() == ["fork"]
    assert len(contents(easyholdstrap_home)) == 2                                           # nothing of the old one


def test_a_save_that_fails_leaves_the_earlier_one(easyholdstrap_home, monkeypatch):
    save_utensil(named("fork"))
    before = contents(easyholdstrap_home)

    def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", full)
    with pytest.raises(Refused, match="No space left"):
        save_utensil(spoon("fork"), replace=True)
    assert contents(easyholdstrap_home) == before


@pytest.mark.parametrize("error, seen", [(OSError(5, "Input/output error"), Refused),
                                         (KeyboardInterrupt(), KeyboardInterrupt)], ids=["failed", "interrupted"])
def test_an_earlier_one_that_was_put_aside_comes_back(error, seen, easyholdstrap_home, monkeypatch):
    save_utensil(named("fork"))
    before, rename = contents(easyholdstrap_home), Path.rename

    def stopped(self, target):
        if self.name == "new":
            raise error
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", stopped)
    with pytest.raises(seen):
        save_utensil(spoon("fork"), replace=True)
    assert contents(easyholdstrap_home) == before


@pytest.mark.parametrize("replace", [False, True])
def test_of_two_saved_at_once_the_first_stays(replace, easyholdstrap_home, monkeypatch):
    """Another window saves one after this one has looked, just before it puts its own in place."""
    if replace:
        save_utensil(named("fork"))
    rename = Path.rename

    def overtaken(self, target):
        if self.name == "new":
            monkeypatch.undo()
            monkeypatch.setenv("EASYHOLDSTRAP_HOME", str(easyholdstrap_home))
            save_utensil(spoon("fork"))
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", overtaken)
    with pytest.raises(Refused, match="already a utensil named 'fork'"):
        save_utensil(named("fork"), replace)
    assert load_utensil("fork").kind == "spoon" and len(contents(easyholdstrap_home)) == 2


@pytest.mark.parametrize("closed", [".", "utensils"])
def test_a_folder_that_cannot_be_looked_into_is_refused_by_name(closed, easyholdstrap_home):
    save_utensil(named("fork"))
    folder = easyholdstrap_home / closed
    folder.chmod(0)
    try:
        for use in (utensil_names, lambda: check_name("new"), lambda: load_utensil("fork"),
                    lambda: save_utensil(named("new"))):
            with pytest.raises(Refused, match="utensils.*Permission denied"):
                use()
    finally:
        folder.chmod(0o755)


@pytest.mark.parametrize("name", ["", " ", ".", "..", "../x", "a/b", "a\\b", "/tmp/x", ".hidden", "-x", "a\nb", "a ",
                                  "a" * 61, "example-fork"])
def test_names_are_safe(name, easyholdstrap_home):
    save_utensil(named("Omas Gabel 2"))
    save_utensil(named("Ö" * 60))
    before = contents(easyholdstrap_home)
    for use in (lambda: save_utensil(named(name)), lambda: load_utensil(name)):
        with pytest.raises(Refused):
            use()
    assert contents(easyholdstrap_home) == before and utensil_names() == ["Omas Gabel 2", "Ö" * 60]


def test_names_are_those_of_whole_utensils(easyholdstrap_home):
    assert utensil_names() == []
    for name in ("b", "a"):
        save_utensil(named(name))
    (easyholdstrap_home / "utensils" / "empty").mkdir()
    (easyholdstrap_home / "utensils" / "note.txt").write_text("not a utensil")
    assert utensil_names() == ["a", "b"]


def test_an_unknown_utensil_is_refused():
    with pytest.raises(Refused, match="no utensil named 'nope'"):
        load_utensil("nope")


@pytest.mark.parametrize("change", [{"format": 2}, {"kind": "knife"}, {"length_mm": "long"}, {"length_mm": None},
                                    {"length_mm": -5}, {"length_mm": float("nan")}, {"length_mm": 1e9}, "{", "[]"],
                         ids=str)
def test_a_damaged_description_is_refused_by_its_folder(change):
    file = save_utensil(named("fork")) / "utensil.json"
    file.write_text(change if isinstance(change, str) else json.dumps(json.loads(file.read_text()) | change))
    with pytest.raises(Refused, match="utensils/fork"):
        load_utensil("fork")


def one_triangle_less(stl: bytes) -> bytes:
    return stl[:80] + (len(stl[84:]) // 50 - 1).to_bytes(4, "little") + stl[134:]


@pytest.mark.parametrize("damage", [lambda stl: b"", lambda stl: stl[:len(stl) // 2], one_triangle_less],
                         ids=["empty", "cut off", "one triangle less"])
def test_a_damaged_shape_is_refused_by_its_folder(damage):
    file = save_utensil(named("fork")) / "utensil.stl"
    file.write_bytes(damage(file.read_bytes()))
    with pytest.raises(Refused, match="utensils/fork"):
        load_utensil("fork")


def test_a_place_that_cannot_be_written_is_refused_by_name(monkeypatch, tmp_path):
    (tmp_path / "taken").write_text("a file, not a folder")
    monkeypatch.setenv("EASYHOLDSTRAP_HOME", str(tmp_path / "taken"))
    with pytest.raises(Refused, match="taken/utensils"):
        save_utensil(named("fork"))
