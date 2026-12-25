"""The files of a whole holder or of one pocket: what is written, how it lies, and what its README.txt says."""

from __future__ import annotations

import errno
import io
import zipfile
from dataclasses import replace
from functools import cache
from pathlib import Path

import manifold3d as m3
import numpy as np
import pytest
import trimesh

from easyholdstrap import readme
from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit
from easyholdstrap.holder import build_holder
from easyholdstrap.joint import SCREW_LEN
from easyholdstrap.output import part_file, write_holder, write_pocket, write_test_pieces, zipped
from easyholdstrap.screws import PITCH
from easyholdstrap.shapes import bounds, clash, undone
from easyholdstrap.solid import to_manifold
from easyholdstrap.testpieces import screw_and_key
from helpers import BENT, FORK, holder
from test_holder import S_BENT, SLIM_AND_TURNED, THICK_BENT

ALWAYS = {"plate.stl", "link.stl", "screw.stl", "key.stl", "README.txt"}


@cache
def written(write, h):
    """What is written for this holder, as {name: content}. It is made once for all tests."""
    with zipfile.ZipFile(io.BytesIO(zipped(write, h))) as files:
        return {name: files.read(name) for name in files.namelist()}


def contents(paths):
    return {path.name: path.read_bytes() for path in paths}


def test_a_whole_holder_has_every_part_once():
    assert set(written(write_holder, holder())) == ALWAYS | {"pocket-example-fork.stl"}
    assert set(written(write_holder, holder(BENT))) == ALWAYS | {part_file("pocket", BENT.name),
                                                                 part_file("wedge", BENT.name)}


def test_a_pocket_comes_with_its_wedge_only():
    for u, parts in ((FORK, ["pocket"]), (BENT, ["pocket", "wedge"])):
        files = written(write_pocket, holder(u))
        stls = [part_file(part, u.name) for part in parts]
        assert list(files) == [*stls, "README.txt"]
        assert all(files[name] == written(write_holder, holder(u))[name] for name in stls)


@pytest.mark.parametrize("u", [FORK, BENT], ids=lambda u: u.name)
def test_every_file_is_one_closed_solid_that_lies_ready_to_print(u):
    for name, content in written(write_holder, holder(u)).items():
        if name.endswith(".stl"):
            mesh = trimesh.load_mesh(io.BytesIO(content), file_type="stl")
            assert mesh.is_watertight and mesh.volume > 0 and mesh.body_count == 1, name
            assert mesh.bounds[0, 2] == pytest.approx(0, abs=1e-3), name


@pytest.mark.parametrize("u", [FORK, BENT], ids=lambda u: u.name)
def test_the_same_holder_gives_the_same_bytes(tmp_path, u):
    """In the zip too, which has no dates of its own. It is built anew: a copy of the utensil is in no cache."""
    again = build_holder(replace(u), hand="right", palm_width_mm=80, fit=Fit())
    assert contents(write_holder(tmp_path, again)) == written(write_holder, holder(u))
    first, second = (zipped(write_pocket, h) for h in (holder(u), again))
    assert first == second
    with zipfile.ZipFile(io.BytesIO(first)) as files:
        assert {info.date_time for info in files.infolist()} == {(1980, 1, 1, 0, 0, 0)}


def test_files_that_cannot_all_be_written_leave_the_folder_as_it_was(tmp_path, monkeypatch):
    """Else parts of two holders would lie there side by side, with the README of the first."""
    for name in ("plate.stl", "README.txt", "mine.txt"):
        (tmp_path / name).write_text(f"old {name}")
    before, write = contents(tmp_path.iterdir()), Path.write_bytes

    def until_the_disk_is_full(path, content):
        if path.name == "key.stl":
            raise OSError(errno.ENOSPC, "No space left on device")
        return write(path, content)

    monkeypatch.setattr(Path, "write_bytes", until_the_disk_is_full)
    with pytest.raises(Refused, match="No space left on device"):
        write_holder(tmp_path, holder())
    assert contents(tmp_path.iterdir()) == before
    monkeypatch.undo()
    assert set(write_holder(tmp_path, holder())) | {tmp_path / "mine.txt"} == set(tmp_path.iterdir())


def test_the_readme_is_put_into_the_folder_last(tmp_path, monkeypatch):
    """It is there only when every part that it speaks of is."""
    put, replace = [], Path.replace
    monkeypatch.setattr(Path, "replace", lambda path, to: put.append(Path(to).name) or replace(path, to))
    write_pocket(tmp_path, holder())
    assert put == ["pocket-example-fork.stl", "README.txt"]


def test_the_zip_holds_what_any_of_the_writers_writes():
    for write, args, first in ((write_pocket, [holder()], "pocket-example-fork.stl"),
                               (write_test_pieces, [Fit()], "test-arm-a.stl")):
        with zipfile.ZipFile(io.BytesIO(zipped(write, *args))) as files:
            assert files.namelist()[0] == first and files.namelist()[-1] == "README.txt"


def test_a_left_holder_has_its_own_parts_but_the_same_screw_and_key():
    """A mirrored screw would have a left-handed thread, and no hole for it."""
    left, right = (written(write_holder, holder(hand=hand)) for hand in ("left", "right"))
    own = {name for name in left if name.endswith(".stl") and left[name] != right[name]}
    assert own == {"plate.stl", "link.stl", "pocket-example-fork.stl"}


def as_used(content, draft, fit, hand):
    """The solid in a written file, taken from where it lies for the printer back to the part's own frame."""
    pose = draft.placed(hand).print_pose
    low_x, low_y, low_z, high_x, high_y, _ = bounds(draft.finished(fit, hand).transform(pose))
    lying = pose - np.column_stack([np.zeros((3, 3)), [(low_x + high_x) / 2, (low_y + high_y) / 2, low_z]])
    return to_manifold(trimesh.load_mesh(io.BytesIO(content), file_type="stl")).transform(undone(lying))


def most_shared(shaft, part, depth):
    """The most that a screw's shaft shares with a part whose hole opens on z = 0 and goes up, while it is turned in.

    It starts one pitch deep, where it fits best. Then it is turned clockwise, as seen from its head, down to ``depth``.
    """
    def shared(deep, clockwise):
        turned = shaft.rotate([0, 0, -clockwise]).translate([0, 0, SCREW_LEN - deep])
        return clash(turned.rotate([180, 0, 0]), part)

    start = min(range(0, 360, 15), key=lambda clockwise: shared(PITCH, clockwise))
    return max(shared(deep, start + 360 * (deep - PITCH) / PITCH) for deep in np.arange(PITCH, depth - 0.3, PITCH / 4))


@pytest.mark.parametrize("hand", ["right", "left"])
def test_a_written_screw_is_turned_to_the_right_into_every_written_hole(hand):
    """If all threads were left-handed they would fit each other too, but whoever tightens would take the screw out."""
    h = holder(hand=hand)
    files = written(write_holder, h)
    screw = as_used(files["screw.stl"], screw_and_key(h.fit)["screw"], h.fit, "right")
    shaft = screw.trim_by_plane((0, 0, -1), 0)
    for name, file in (("plate", "plate.stl"), ("link", "link.stl"), ("pocket", "pocket-example-fork.stl")):
        (hole,) = h.drafts[name].placed(hand).holes
        part = as_used(files[file], h.drafts[name], h.fit, hand).transform(undone(hole.at))
        assert most_shared(shaft, part, hole.depth_mm) < 0.01, name
        assert most_shared(shaft.mirror([0, 1, 0]), part, hole.depth_mm) > 10, name


def test_file_names_are_plain_and_differ_for_different_utensils():
    """Also where a file system takes capital and small letters for the same, and for names of nothing but signs."""
    names = ["my fork", "My fork", "my-fork", "my/fork", "../my fork", "Löffel", "Loffel", "loffel", "", " ", "叉子",
             "勺子", "x" * 300, "x" * 301]
    files = [part_file("pocket", name) for name in names]
    assert len({file.lower() for file in files}) == len(names)
    assert all(set(file) <= set("abcdefghijklmnopqrstuvwxyz0123456789-.") and len(file) < 70 for file in files)
    assert files[2] == "pocket-my-fork.stl" and files[0].startswith("pocket-my-fork-")


def told(files):
    """What README.txt says, as one line, for a sentence may be broken anywhere."""
    text = files["README.txt"].decode()
    assert max(map(len, text.splitlines())) <= 110 and text.isascii()
    return " ".join(text.split())


@pytest.mark.parametrize("u", [FORK, BENT], ids=lambda u: u.name)
def test_the_readme_says_what_a_person_needs(u):
    h = holder(u)
    for write in (write_holder, write_pocket):
        text = told(written(write, h))
        for words in ("right hand", "PETG", "16.3 mm", "brim", "gap left on purpose", "thread 0.3 mm", "key 0.4 mm",
                      "handle 0.5 mm", "docs/print-results.md", "not a medical device", "not food-safe", "not checked",
                      "long line shows it on the plate", "long line shows it on the link",
                      f"{h.handle_height_mm:.1f} mm", f"{h.highest_mm:.1f} mm", "Roll 0 degrees", *h.notes):
            assert words in text, words
    whole = told(written(write_holder, h))
    for words in ("3 x screw.stl", "1 x key.stl", "1 x plate.stl", "1 x link.stl", f"1 x {part_file('pocket', u.name)}",
                  "strap, 25 mm wide", "3 mm thick", "as large as the plate, 69 x 40 mm"):
        assert words in whole, words


def test_the_readme_is_for_the_hand_palm_strap_and_roll_that_were_asked_for():
    h = build_holder(FORK, hand="left", palm_width_mm=100, roll_deg=20, strap_mm=16, fit=Fit(handle_mm=0.4))
    text = told(written(write_holder, h))
    for words in ("left hand with a palm 100 mm wide", "strap, 16 mm wide", "80 x 40 mm", "handle 0.4 mm",
                  "Roll 20 degrees: the fork is turned that far"):
        assert words in text, words


def test_the_wedge_is_explained_only_where_there_is_one():
    """Else a reader looks for a part that is not there, or uses one that an earlier print left behind."""
    fork, spoon = (told(written(write_holder, holder(u))) for u in (FORK, BENT))
    without = ("This fork needs no wedge. If a wedge file lies in this folder, it is from an earlier print: do not use "
               "it.")
    assert without in fork and "wedge" not in fork.replace(without, "") and "prong" not in fork
    for words in ("feel for it with a fingernail", "Hold the spoon in place, turn", "Before each meal", "swallow",
                  "on the side of the toothed joint; if it is on the other side, turn the wedge over",
                  "Never pull at the wedge while screw 3 is tight"):
        assert words in spoon, words
    for write in (write_holder, write_pocket):
        text = told(written(write, holder(BENT)))
        assert "swallow" in text[text.index("WHAT TO PRINT"):text.index("HOW TO PRINT IT")]
    steps = [spoon.index(words) for words in ("Leave screw 3 loose", "The wedge must stay in", "5. Tighten screw 3")]
    assert steps == sorted(steps)


def mesh_of(files, name):
    return trimesh.load_mesh(io.BytesIO(files[name]), file_type="stl")


@pytest.mark.parametrize("u", [FORK, BENT], ids=lambda u: u.name)
def test_support_is_needed_where_the_readme_says_and_nowhere_else(u):
    """All that faces the bed flat without lying on it is at these heights, but for a few mm² in marks and threads.

    What needs support has nothing of the part between it and the bed, so support that stands only on the bed gets to
    it. The rest is left without: a printer can cross the roofs of round holes and of the screw's socket, and the
    pocket's gap, which ends on the tie.
    """
    pocket = part_file("pocket", u.name)
    supported = {"link.stl": [(5.3, 5.8), (16.7, 16.9)], pocket: [(12.3, 13), (35.8, 37.5)]}
    crossed = {"screw.stl": [(3.4, 3.6)], pocket: [(18.3, 18.5), (32, 33), (47, 49)]}
    files = written(write_holder, holder(u))
    for name in files.keys() - {"README.txt"}:
        mesh = mesh_of(files, name)
        heights = mesh.triangles_center[:, 2]
        areas = np.where((mesh.face_normals[:, 2] < -0.99) & (heights > 0.3), mesh.area_faces, 0)
        for low, high in supported.get(name, []) + crossed.get(name, []):
            there = (heights > low) & (heights < high) & (areas > 0)
            assert areas[there].sum() > 2, (name, low)
            areas[there] = 0
            if (low, high) in supported.get(name, []):
                hangs = m3.CrossSection(list(mesh.triangles[there][:, ::-1, :2]))
                under = to_manifold(mesh).trim_by_plane((0, 0, -1), -low).project()
                assert (hangs ^ under).area() < 5, (name, low)              # narrow strips beside what they hang on
        assert areas.sum() < (20 if name == "plate.stl" else 5), (name, areas.sum(), heights[areas > 1])
    for write in (write_holder, write_pocket):
        assert "Let it stand only on the bed, never on the part itself" in told(written(write, holder(u)))
    assert mesh_of(files, pocket).extents[2] == pytest.approx(52.4, abs=0.1)


def test_the_readme_says_to_cut_the_tie():
    """Until then the clamp cannot close. How wide it is changes with the roll."""
    turned = build_holder(FORK, hand="left", palm_width_mm=100, roll_deg=20, strap_mm=16, fit=Fit(handle_mm=0.4))
    for h, wide in ((holder(), "5 mm wide"), (turned, "7 mm wide")):
        text = told(written(write_pocket, h))
        for words in ("on build plate only", "The strip over it needs no support", f"1.2 mm thick and {wide}",
                      "strip of paper"):
            assert words in text, words
        assert "None in the slot" not in text and "do not limit support" not in text


def test_a_wedge_whose_prongs_hang_gets_support():
    """One prong of the second wedge starts 2.1 above the bed; the first one's prongs lie on it."""
    lies, hangs = (told(written(write_pocket, h)) for h in (holder(BENT), holder(S_BENT, roll=30)))
    assert "thin prongs on the bed; no support." in lies
    assert "a brim, and support under its prongs: their ends are up to 2.1 mm above the bed." in hangs


def test_the_readme_says_to_turn_support_off_where_a_part_goes_without():
    """The setting is for the whole bed. A pocket alone, or with a wedge that needs support too, has no such part."""
    for write, h, mixed in ((write_holder, holder(), True), (write_pocket, holder(), False),
                            (write_pocket, holder(BENT), True), (write_pocket, holder(S_BENT, roll=30), False)):
        text = told(written(write, h))
        assert ('Turn it off for the parts marked "no support"' in text) == mixed == ("on their own" in text)
        assert ("no support." in text) == mixed


@pytest.mark.parametrize("u", [FORK, BENT], ids=lambda u: u.name)
def test_the_readme_says_what_to_try_before_a_meal_and_when_to_take_the_holder_off(u):
    whole, pocket = (told(written(write, holder(u))) for write in (write_holder, write_pocket))
    for text in (whole, pocket):
        assert f"push lightly at the {u.kind}'s tip: nothing may slip" in text
        meal = text[text.index("Before each meal"):text.index("can be pulled out, tighten screw 3 further")]
        screws = "all three screws" if u is FORK else "screws 1 and 2"          # it has loosened and tightened screw 3
        assert f"turn {screws} with the key until they are tight by hand" in meal
        for words in ("before you put the holder on, or let someone help", "after a few bites", "write it down"):
            assert words in meal, words
    for words in ("snug, not tight", "tingles, goes cold or changes colour", "Look at the skin"):
        assert words in whole, words


@pytest.mark.parametrize("h, sentences", [
    (holder(), ["The fork can touch the thumb or the fingers at swing 20 to 30 and 80 to 90 with tilt -10 or lower.",
                "The key for screw 2 meets the thumb at swing 90"]),
    (holder(BENT, palm=60), ["The spoon can touch the thumb or the fingers at swing 90 with tilt -20."]),
    (holder(THICK_BENT), ["The key for screw 2 meets the thumb at swing 90"])], ids=["fork", "one angle", "key only"])
def test_the_readme_says_where_this_holder_touches_the_hand(h, sentences):
    for text in (told(written(write, h)) for write in (write_holder, write_pocket)):
        assert all(sentence in text for sentence in sentences) and "Nothing touches" not in text
        assert ("can touch" in text) == ("can touch" in sentences[0])


def test_the_readme_says_so_if_nothing_touches_the_hand(tmp_path, monkeypatch):
    monkeypatch.setattr(readme, "hand_touches", lambda *_: [])
    text = told(contents(write_pocket(tmp_path, holder())))
    assert "Nothing touches the hand at any of these angles." in text and "meets" not in text


def test_the_readme_says_which_strap_holds_on_itself():
    """Both ends are folded outward onto the strap's outer face, so all that sticks has to be on that face."""
    for teeth, thick in ((0.15, "2.5"), (0.35, "2.5"), (0.4, "2"), (0.5, "2")):                 # see test_holder.py
        h = build_holder(FORK, hand="right", palm_width_mm=80, fit=Fit(teeth_mm=teeth))
        text = told(written(write_holder, h))
        assert f"25 mm wide and at most {thick} mm thick" in text
    for words in ("hooks at both ends and loops between them, all on the same face",
                  "with hooks on one face and loops on the other does not hold here",
                  "the face with the hooks toward the near end of the plate",
                  "the face with the hooks stays outside, away from the hand"):
        assert words in text, words


@pytest.mark.parametrize("u", [FORK, BENT], ids=lambda u: u.name)
def test_the_readme_says_when_both_hands_are_needed(u):
    whole, pocket = (told(written(write, holder(u))) for write in (write_holder, write_pocket))
    for text in (whole, pocket):
        assert "To change the pocket, take the holder off your hand or let someone help, for it takes two" in text
    before = pocket[pocket.index("PUT IT ON THE HOLDER"):pocket.index("take out screw 2")]
    assert "Take the holder off your hand first, or let someone help: this takes two hands." in before


def test_all_notes_are_told():
    h = holder(SLIM_AND_TURNED, roll=20)
    text = told(written(write_pocket, h))
    assert len(h.notes) == 3 and all(note in text for note in h.notes)
