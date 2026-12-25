"""The commands."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import trimesh

from easyholdstrap.__main__ import main as start
from easyholdstrap.cli import UTENSILS, main
from easyholdstrap.fit import Fit, load_fit
from easyholdstrap.shapes import box
from easyholdstrap.sizing import Picks, places
from easyholdstrap.solid import to_trimesh
from easyholdstrap.utensil import load_utensil, utensil_names
from helpers import BENT, holder
from test_reading import SPOON_SOLID, both, moved
from test_sizing import IN_THE_MESH, ON_THE_BACK, SPOON_PICKS, strewn

FORK = ("--utensil", "example-fork", "--palm-width", "80", "--hand", "right")
MEASURED = ("--widest", "17,2.4", "--mouth", "13,2.4")


@pytest.fixture
def add(tmp_path, capsys):
    """Runs ``utensil add`` for a spoon that lies anyhow in its file, in inches. Gives the exit code and the texts."""
    def run(*options, name="my spoon", picks=SPOON_PICKS, move=(0, 0, 0), beside=(), length="180",
            solid=SPOON_SOLID):
        solid, picks = strewn(solid, picks, 1 / 25.4)
        mesh = both(to_trimesh(solid), *beside)
        mesh.apply_translation(move)
        mesh.export(tmp_path / "scan.stl")
        points = [word for which, point in vars(picks).items()
                  for word in (f"--{which}", ",".join(f"{value:.4f}" for value in np.add(point, move)))]
        code = main(["utensil", "add", str(tmp_path / "scan.stl"), "--name", name, "--kind", "spoon", *points,
                     "--length", length, *options])
        said = capsys.readouterr()
        return code, " ".join(said.out.split()), said.err
    return run


def test_test_pieces_are_written(tmp_path):
    assert main(["test-pieces", "--out", str(tmp_path)]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {"test-arm-a.stl", "test-arm-b.stl", "screw.stl", "key.stl",
                                                    "README.txt"}


def test_a_clearance_is_kept_and_used_by_later_commands(tmp_path):
    main(["test-pieces", "--out", str(tmp_path / "before")])
    assert main(["fit", "--thread", "0.4"]) == 0
    assert load_fit() == Fit(thread_mm=0.4)
    main(["test-pieces", "--out", str(tmp_path / "after")])
    changed = [p.name for p in sorted((tmp_path / "before").iterdir())
               if p.read_bytes() != (tmp_path / "after" / p.name).read_bytes()]
    assert changed == ["README.txt", "test-arm-a.stl"]


def test_the_teeth_setting_changes_no_test_piece(tmp_path):
    """It only sets how far apart the parts of the whole holder are drawn, and docs/print-results.md says so."""
    main(["test-pieces", "--out", str(tmp_path / "before")])
    main(["fit", "--teeth", "0.25"])
    main(["test-pieces", "--out", str(tmp_path / "after")])
    assert all(p.read_bytes() == (tmp_path / "after" / p.name).read_bytes() for p in (tmp_path / "before").iterdir())


def test_fit_prints_all_four_and_changes_only_what_is_given(capsys):
    main(["fit", "--key", "0.6"])
    capsys.readouterr()
    assert main(["fit"]) == 0
    out = capsys.readouterr().out
    assert all(line in out for line in ("thread 0.3 mm", "teeth 0.15 mm", "key 0.6 mm", "handle 0.5 mm"))


def test_a_refusal_is_one_line_on_standard_error(capsys):
    assert main(["fit", "--thread", "9"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.count("\n") == 1 and "thread_mm" in captured.err
    assert load_fit() == Fit()


@pytest.mark.parametrize("command, files", [
    ("holder", ["plate.stl", "link.stl", "pocket-example-fork.stl", "screw.stl", "key.stl", "README.txt"]),
    ("pocket", ["pocket-example-fork.stl", "README.txt"])])
def test_a_holder_or_one_pocket_is_written_and_told_about(command, files, tmp_path, capsys):
    assert main([command, *FORK, "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(files)
    assert all(f"{tmp_path / name}\n" in out for name in files)
    assert len(re.findall(r"\d+\.\d mm off the skin", out)) == 2                 # the handle and the highest part


def test_the_options_and_the_kept_clearances_reach_the_holder(tmp_path):
    main(["fit", "--handle", "0.4"])
    assert main(["holder", "--utensil", "example-fork", "--palm-width", "72", "--hand", "left", "--roll", "-10",
                 "--strap", "20", "--out", str(tmp_path)]) == 0
    readme = " ".join((tmp_path / "README.txt").read_text().split())
    assert all(said in readme
               for said in ("left hand", "72 mm wide", "Roll -10 degrees", "20 mm wide", "handle 0.4 mm"))


def test_the_notes_are_shown(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(UTENSILS, "bent", lambda: BENT)
    assert main(["pocket", "--utensil", "bent", *FORK[2:], "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    notes = holder(BENT).notes
    assert notes and all(note in out for note in notes)


@pytest.mark.parametrize("command", ["holder", "pocket"])
def test_an_unknown_utensil_is_refused_with_the_ones_there_are(command, tmp_path, capsys):
    assert main([command, "--utensil", "nope", *FORK[2:], "--out", str(tmp_path / "new")]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.count("\n") == 1
    assert "nope" in captured.err and "example-fork" in captured.err
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("command", [["test-pieces"], ["holder", *FORK], ["pocket", *FORK]], ids=lambda c: c[0])
@pytest.mark.parametrize("folder", ["", " "])
def test_an_empty_name_for_the_folder_is_refused(command, folder, tmp_path, monkeypatch, capsys):
    """A script with a variable that is not set gives one; the files would land wherever it was started."""
    monkeypatch.chdir(tmp_path)
    assert main([*command, "--out", folder]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.count("\n") == 1 and "name of a folder" in captured.err
    assert not list(tmp_path.iterdir())


def test_a_holder_that_cannot_be_made_writes_nothing(tmp_path, capsys):
    assert main(["holder", *FORK[:2], "--palm-width", "20", *FORK[4:], "--out", str(tmp_path / "new")]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.count("\n") == 1 and "palm" in captured.err
    assert not (tmp_path / "new").exists()


# ---- one's own utensils

def test_without_the_measured_sizes_it_says_where_to_measure(add):
    code, out, err = add()
    assert (code, err) == (0, "")
    assert "5 mm from the free end" in out and "50 mm from the free end" in out
    sizes = re.findall(r"([\d.]+) mm wide and ([\d.]+) mm thick", out)
    assert np.array(sizes, dtype=float) == pytest.approx(IN_THE_MESH, abs=0.11)
    assert "4.5 times as long as it is wide" in out                                 # 180 by 40, to notice a lost end by
    assert "--widest" in out and "--mouth" in out and "Nothing is saved yet" in out
    assert utensil_names() == []


def test_a_utensil_is_added_and_used(add, tmp_path, capsys):
    code, out, err = add(*MEASURED)
    assert (code, err) == (0, "")
    assert "uv run easyholdstrap pocket --utensil 'my spoon'" in out and "poor copy" not in out
    spoon = load_utensil("my spoon")
    assert (spoon.kind, spoon.length_mm) == ("spoon", 180)
    assert [(p.width_mm, p.thickness_mm) for p in places(spoon.solid)] == [pytest.approx((17, 2.4), abs=0.01),
                                                                           pytest.approx((13, 2.4), abs=0.01)]
    assert main(["pocket", "--utensil", "my spoon", *FORK[2:], "--out", str(tmp_path / "pocket")]) == 0
    assert "spoon level" in capsys.readouterr().out and list((tmp_path / "pocket").glob("pocket-my-spoon-*.stl"))


def test_points_may_start_with_a_minus(add):
    assert add(*MEASURED, move=(-20, -20, -20))[0] == 0


def test_the_food_side_is_up_wherever_the_file_has_it(add):
    """The points and the mesh are scaled alike, so a point on the underside is one there too."""
    add(*MEASURED)
    add(*MEASURED, name="upside down", picks=ON_THE_BACK)
    top, under = (load_utensil(name).solid.bounding_box() for name in ("my spoon", "upside down"))
    assert top[2] == pytest.approx(-under[5], abs=0.1) and top[2] < -10


def test_the_list_has_the_example_and_the_saved_ones(add, capsys):
    add(*MEASURED)
    assert main(["utensil", "list"]) == 0
    assert capsys.readouterr().out.splitlines() == ["example-fork (comes with easyholdstrap)", "my spoon"]


def test_an_unknown_utensil_is_refused_with_the_saved_ones_too(add, tmp_path, capsys):
    add(*MEASURED)
    assert main(["pocket", "--utensil", "nope", *FORK[2:], "--out", str(tmp_path / "new")]) == 1
    assert "example-fork, my spoon" in capsys.readouterr().err


def test_the_notes_about_the_3d_model_are_shown(add):
    speck = moved(trimesh.creation.box((0.1, 0.1, 0.1)), 41, -71, 25)                       # near the handle's end
    for sizes in ((), MEASURED):
        assert "loose pieces" in add(*sizes, beside=[speck], name=f"with {len(sizes)}")[1]
    code, out, _ = add("--widest", "17,2.4", "--mouth", "13,4")
    assert code == 0 and "poor copy" in out


def test_a_food_side_on_the_back_is_said_but_not_refused(add):
    """Before the handle is measured, and once more when it is saved. That takes the place of nothing by itself."""
    code, out, err = add(picks=ON_THE_BACK)
    assert (code, err) == (0, "") and "--food seems to be on the back of the spoon" in out and "--replace" not in out
    code, out, err = add(*MEASURED, picks=ON_THE_BACK)
    assert (code, err) == (0, "") and "--food seems to be on the back of the spoon" in out and "--replace" in out
    assert utensil_names() == ["my spoon"]
    for sizes in ((), MEASURED):
        assert "seems" not in add(*sizes, "--replace")[1]


def test_a_utensil_that_no_pocket_holds_is_not_saved(add):
    lumpy = SPOON_SOLID + box((22, 26), (-5, 5), (-1.3, 1))
    code, out, err = add("--widest", "17,4.8", "--mouth", "13,4.8", solid=lumpy)
    assert (code, out) == (1, "") and re.search(r"5\.\d mm thick at 2\d mm .* you measured 4.8 and 4.8 mm", err)
    assert utensil_names() == []


def test_a_taken_name_is_refused_before_anything_is_measured(add):
    add(*MEASURED)
    code, out, err = add()
    assert (code, out) == (1, "") and err.count("\n") == 1 and "my spoon" in err and "--replace" in err
    assert add("--widest", "18,2.4", "--mouth", "13,2.4", "--replace")[0] == 0
    assert places(load_utensil("my spoon").solid)[0].width_mm == pytest.approx(18, abs=0.01)


@pytest.mark.parametrize("options", [("--widest", "17,2.4"), ("--mouth", "13,2.4")], ids=lambda o: o[0])
def test_only_one_of_the_two_sizes_is_refused(add, options):
    code, out, err = add(*options)
    assert (code, out) == (1, "") and err.count("\n") == 1 and "--widest" in err and "--mouth" in err


def test_points_in_the_wrong_order_can_be_kept_as_clicked(add):
    swapped = Picks(SPOON_PICKS.tip, SPOON_PICKS.end, SPOON_PICKS.food)
    code, out, err = add(picks=swapped)
    assert (code, out) == (1, "") and "--as-clicked" in err
    assert add("--as-clicked", picks=swapped)[0] == 0


@pytest.mark.parametrize("option, value", [("--end", "1,2"), ("--end", "-1,2"), ("--tip", "1,2,x"),
                                           ("--food", "1,2,nan"), ("--widest", "17"), ("--mouth", "13,5,2,4")])
def test_what_is_no_point_or_size_is_refused_by_its_option(option, value, add, capsys):
    with pytest.raises(SystemExit):
        add(option, value)
    err = capsys.readouterr().err
    assert option in err and value in err and "for example" in err


# ---- how much of the computer it takes

@pytest.mark.parametrize("allowed, kept", [(range(24), {0, 1, 2, 3}), ({5, 9, 11}, {5, 9, 11})], ids=["24", "3"])
def test_the_program_keeps_to_four_cores(allowed, kept, monkeypatch):
    asked = []
    monkeypatch.setattr(sys, "argv", ["easyholdstrap", "utensil", "list"])
    monkeypatch.setattr(os, "sched_getaffinity", lambda process: set(allowed), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda process, cores: asked.append((process, set(cores))),
                        raising=False)
    assert start() == 0
    assert asked == [(0, kept)]


def test_a_system_that_cannot_keep_a_program_to_some_cores_runs_it_too(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["easyholdstrap", "utensil", "list"])
    monkeypatch.delattr(os, "sched_setaffinity", raising=False)
    assert start() == 0
    assert "example-fork" in capsys.readouterr().out


def test_nothing_that_starts_threads_is_loaded_before_the_cores_are_set():
    """The libraries start as many threads as there are cores while they are loaded, and keep them on all cores."""
    loaded = subprocess.run([sys.executable, "-c", "import sys, easyholdstrap.__main__; print(*sys.modules)"],
                            check=True, capture_output=True, text=True).stdout.split()
    assert "easyholdstrap.__main__" in loaded and not {"numpy", "scipy", "manifold3d"} & set(loaded)
