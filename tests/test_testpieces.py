"""The first prints: two arms with one toothed joint, the screw and the key."""

from __future__ import annotations

from hashlib import sha256

import manifold3d as m3
import numpy as np
import pytest
import trimesh

from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit
from easyholdstrap.joint import gap
from easyholdstrap.output import printable, write_test_pieces
from easyholdstrap.parts import Draft
from easyholdstrap.screws import plain_screw, screw
from easyholdstrap.shapes import bounds, box, clash, cyl, frame
from easyholdstrap.solid import to_manifold
from easyholdstrap.testpieces import test_pieces as pieces
from helpers import assert_prints_well

X, Y, Z = np.eye(3)
ARM_A_TOP, ARM_B_THICK = 9.9, 5.0


def on_arm_a(solid, turn=0.0, lift=0.0):
    """Arm B turned over onto arm A's teeth, ``turn`` degrees round and ``lift`` mm further off."""
    return solid.rotate([0, 0, turn]).transform(
        frame(X, -Y, -Z, [0, 0, ARM_A_TOP + gap(Fit()) + ARM_B_THICK + lift]))


def in_the_joint(solid):
    """A screw with its head on arm B."""
    return solid.translate([0, 0, ARM_A_TOP + gap(Fit()) + ARM_B_THICK])


@pytest.mark.parametrize("turn", [0, 90])
def test_arms_close_on_each_other_with_the_screw(turn):
    made = pieces(Fit())
    a, b = made["test-arm-a"].plain(Fit()), on_arm_a(made["test-arm-b"].plain(Fit()), turn)
    s = in_the_joint(plain_screw())
    assert max(clash(a, b), clash(a, s), clash(b, s)) < 0.01


def test_closed_teeth_hold_and_one_turn_frees_them():
    made = pieces(Fit())
    a, b = made["test-arm-a"].plain(Fit()), made["test-arm-b"].plain(Fit())
    assert clash(a, on_arm_a(b, turn=2)) > 5
    assert all(clash(a, on_arm_a(b, turn=t, lift=2.5)) == 0 for t in range(10))


def test_the_printed_thread_takes_the_screw():
    a = pieces(Fit())["test-arm-a"].finished(Fit())
    assert min(clash(a, in_the_joint(screw().rotate([0, 0, t]))) for t in range(0, 360, 15)) < 0.01
    assert clash(a, cyl(5, 0, 1.79)) == pytest.approx(cyl(5, 0, 1.79).volume(), rel=1e-3)         # closed at the bottom


def test_the_weight_hangs_80_mm_from_the_joint():
    arm = pieces(Fit())["test-arm-b"].finished(Fit())
    around = box((75, 85), (-6, 6), (1, 4))
    hole = around - arm
    assert bounds(hole) == pytest.approx([77, -3, 1, 83, 3, 4], abs=0.01)
    assert bounds(arm) == pytest.approx([-15, -15, 0, 86, 15, 6.18], abs=0.03)


def test_the_bars_are_no_bigger_than_the_test_needs():
    made = pieces(Fit())
    bar_a = made["test-arm-a"].finished(Fit()) ^ box((-90, -16), (-20, 20), (-1, 20))      # past the round end
    bar_b = made["test-arm-b"].finished(Fit()) ^ box((16, 90), (-20, 20), (-1, 20))
    assert bounds(bar_a) == pytest.approx([-55, -10, 0, -16, 10, 6], abs=0.01)
    assert bounds(bar_b) == pytest.approx([16, -7, 0, 86, 7, 5], abs=0.01)


def test_every_piece_can_be_printed_without_support_on_teeth_or_threads():
    made = pieces(Fit())
    assert_prints_well(made["test-arm-a"], teeth=1, holes=1)
    assert_prints_well(made["test-arm-b"], teeth=1, holes=0)
    assert_prints_well(made["screw"], teeth=0, holes=0)
    assert_prints_well(made["key"], teeth=0, holes=0)


def test_screw_stands_on_its_head_and_key_on_its_grip():
    made = pieces(Fit())
    for name, across in (("screw", 16), ("key", 26)):
        mesh = printable(made[name], Fit(), "right")
        foot = mesh.vertices[mesh.vertices[:, 2] < 0.01]
        assert np.ptp(foot, axis=0)[:2].max() == pytest.approx(across, abs=0.2)


def test_every_file_is_one_closed_solid_that_lies_ready_to_print(tmp_path):
    paths = write_test_pieces(tmp_path / "new" / "folder", Fit())
    assert [p.name for p in paths] == ["test-arm-a.stl", "test-arm-b.stl", "screw.stl", "key.stl", "README.txt"]
    for path in paths[:-1]:
        mesh = trimesh.load_mesh(path)
        assert mesh.is_watertight and mesh.volume > 0 and mesh.body_count == 1
        assert mesh.bounds[0, 2] == pytest.approx(0, abs=1e-3)
        assert mesh.bounds.mean(axis=0)[:2] == pytest.approx([0, 0], abs=1e-3)


def test_files_are_the_same_every_time(tmp_path):
    first, second = (write_test_pieces(tmp_path / name, Fit()) for name in ("a", "b"))
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]


# The owner has printed these four files, and every pocket that is made from now on has to fit the plate, the link, the
# screws and the key that are there already. So never put other numbers here only to make the test pass.
# - It fails after a change of the code: the joint, the screw, the key or the clearances have changed. Take that back.
# - It fails after an update of a library: perhaps only the triangles of the same shapes are written in another order.
#   Make the four files with the old version too (git shows when this line was written, and uv.lock of that commit names
#   the versions), and compare the solids: in each pair, what is in the one and not in the other must be less than
#   0.01 mm³, both ways round. Only if that is so may the new numbers stand here.
AS_PRINTED = {
    "test-arm-a.stl": "b516ca063db3d14ec6e09e72d8cfa59ae09df65f3a72731ec5f644c74fc25bd4",
    "test-arm-b.stl": "6486dd1fe48148e73ffba1d04ee021648d9af0b8492cbd63f602396d981279f0",
    "screw.stl": "d8d301522821be2d7e087ba7cc9ce3656f0f0723b596180a510cfcefaf0de4d6",
    "key.stl": "192820e5f312d8d1e567ae2bd61e8f8ed8eb19010b9cdefda4a362d7db752917"}


def test_the_joint_is_still_the_one_that_was_printed(tmp_path):
    """A pocket made next year fits a holder printed today. Read what stands above before you change anything here."""
    made = {path.name: sha256(path.read_bytes()).hexdigest() for path in write_test_pieces(tmp_path, Fit())[:-1]}
    assert made == AS_PRINTED


def test_readme_says_what_to_print_and_what_was_not_checked(tmp_path):
    text = write_test_pieces(tmp_path, Fit(thread_mm=0.4))[-1].read_text()
    for words in ("test-arm-a.stl", "test-arm-b.stl", "screw.stl", "key.stl", "thread 0.4", "docs/print-results.md",
                  "not a medical device", "not food-safe", "Not checked"):
        assert words in text


def test_a_left_hand_part_lies_as_the_mirror_of_the_right_one():
    lopsided = box((0, 30), (0, 20), (0, 10)) + box((0, 8), (0, 5), (5, 25))
    draft = Draft(lopsided, frame(X, Z, -Y, [3, 2, 1]))                     # a quarter turn, which a mirror reverses
    left, right = (to_manifold(printable(draft, Fit(), hand)) for hand in ("left", "right"))
    mirrored = right.mirror([0, 1, 0])
    assert (left - mirrored).volume() + (mirrored - left).volume() == pytest.approx(0, abs=0.01)


@pytest.mark.parametrize("body", [box((0, 1), (0, 1), (0, 1)) + box((3, 4), (0, 1), (0, 1)), m3.Manifold()])
def test_a_part_that_is_not_one_solid_is_refused(body):
    with pytest.raises(Refused, match="one closed solid"):
        printable(Draft(body, frame(X, Y, Z, [0, 0, 0])), Fit(), "right")


def test_a_folder_that_cannot_be_written_is_refused_by_name(tmp_path):
    (tmp_path / "taken").write_text("a file")
    with pytest.raises(Refused, match="taken"):
        write_test_pieces(tmp_path / "taken", Fit())
