"""Finishing a part: a left hand's is mirrored first, then threads and marks are cut the right way round."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from easyholdstrap.fit import Fit
from easyholdstrap.joint import SCREW_R
from easyholdstrap.parts import Draft, Hole, Mark, glyph
from easyholdstrap.screws import PITCH, screw
from easyholdstrap.shapes import bounds, box, clash, cyl, frame

X, Y, Z = np.eye(3)
OPENING = np.array([5.0, 4.0, 15.0])
HOLE_TOP = OPENING + [0, 0, PITCH]          # the screw is a turn short of fully in: it is 13.5 long, the hole 12 deep
BLOCK = Draft(body=box((-10, 20), (-3, 17), (0, 15)), print_pose=frame(X, Z, -Y, [0, 0, 0]),
              holes=(Hole(frame(X, -Y, -Z, OPENING), 12.0),),
              marks=(Mark(frame(X, Y, Z, [-5, 5, 15]), "3"), Mark(frame(X, Z, -Y, [0, -3, 5]), "", 4.0)),
              teeth=(frame(Y, Z, X, [20, 5, 5]),))


def least_clash(block, at):
    """What the screw and ``block`` share at ``at``, with the screw turned to where it fits best."""
    return min(clash(block, screw().rotate([0, 0, a]).translate(at)) for a in range(0, 360, 15))


def seen_from(at, solid):
    """``solid`` in the frame ``at``."""
    back = at[:, :3].T
    return solid.transform(np.column_stack([back, -back @ at[:, 3]]))


def test_a_left_hand_part_is_mirrored_but_its_thread_is_not():
    left = BLOCK.finished(Fit(), "left")
    assert bounds(left)[[1, 4]] == pytest.approx(-bounds(BLOCK.finished(Fit()))[[4, 1]])
    assert least_clash(left, HOLE_TOP * [1, -1, 1]) < 0.01
    assert least_clash(BLOCK.finished(Fit()).mirror([0, 1, 0]), HOLE_TOP * [1, -1, 1]) > 10      # a left-handed thread


def test_a_right_hand_part_takes_the_screw_where_it_was_drawn():
    assert least_clash(BLOCK.finished(Fit()), HOLE_TOP) < 0.01


def test_frames_stay_right_handed():
    for hand in ("left", "right"):
        d = BLOCK.placed(hand)
        assert all(np.linalg.det(f.at[:, :3]) == pytest.approx(1) for f in d.holes + d.marks)
        assert all(np.linalg.det(at[:, :3]) == pytest.approx(1) for at in (*d.teeth, d.print_pose))


def test_a_left_hand_part_is_printed_as_the_mirror_of_the_right_one():
    right, left = (bounds(d.body.transform(d.print_pose)) for d in (BLOCK, BLOCK.placed("left")))
    assert left == pytest.approx([right[0], -right[4], right[2], right[3], -right[1], right[5]])


def test_holes_and_teeth_move_with_a_left_hand_part():
    left = BLOCK.placed("left")
    assert left.holes[0].at[:, 3] == pytest.approx([5, -4, 15]) and left.holes[0].at[:, 2] == pytest.approx(-Z)
    assert left.teeth[0][:, 3] == pytest.approx([20, -5, 5]) and left.teeth[0][:, 2] == pytest.approx(X)


def test_up_on_a_mark_is_mirrored_with_the_part():
    left = BLOCK.placed("left").marks
    assert left[0].at[:, 1] == pytest.approx(-Y)                # drawn with its up along +y
    assert left[1].at[:, 1] == pytest.approx(Z)                 # along +z, which a mirror in y leaves alone


def test_a_tie_is_only_in_what_is_printed():
    """It is cut before the part is used, so no check may count on it or be stopped by it."""
    tied = replace(BLOCK, ties=(box((20, 25), (0, 1), (0, 1)),))
    assert (tied.plain(Fit()) - BLOCK.plain(Fit())).is_empty()
    for hand, y in (("right", (0, 1)), ("left", (-1, 0))):
        added = tied.finished(Fit(), hand) - BLOCK.finished(Fit(), hand)
        assert bounds(added) == pytest.approx([20, y[0], 0, 25, y[1], 1])


def test_plain_holes_are_smooth_and_as_wide_as_the_thread():
    cut = BLOCK.body - BLOCK.plain(Fit(thread_mm=0.4))
    assert bounds(cut) == pytest.approx([-0.4, -1.4, 3, 10.4, 9.4, 15], abs=0.01)
    assert cut.volume() == pytest.approx(cyl(SCREW_R + 0.4, 0, 12).volume(), rel=1e-4)


@pytest.mark.parametrize("hand", ["left", "right"])
def test_a_mark_reads_the_right_way_on_either_hand(hand):
    part, (digit, tick) = BLOCK.finished(Fit(), hand), BLOCK.placed(hand).marks
    on_digit, on_tick = seen_from(digit.at, part), seen_from(tick.at, part)
    right, left, y = (0.6, 1.0), (-1.0, -0.6), (0.9, 1.3)               # a 3 has a stroke here on its right only
    assert clash(on_digit, box(right, y, (-0.49, 0))) == pytest.approx(0, abs=1e-6)
    assert clash(on_digit, box(right, y, (-1, -0.5))) == pytest.approx(0.4 * 0.4 * 0.5, rel=1e-3)
    assert clash(on_digit, box(left, y, (-0.49, 0))) == pytest.approx(0.4 * 0.4 * 0.49, rel=1e-3)
    assert clash(on_tick, box((-0.39, 0.39), (0.01, 3.99), (-0.49, 0))) == pytest.approx(0, abs=1e-6)
    assert clash(on_tick, box((-0.39, 0.39), (4.01, 5), (-0.49, 0))) > 0.3


def test_digit_three_is_open_on_its_left():
    three = glyph("3")
    assert clash(three, box((0.6, 1.1), (0.9, 1.3), (0, 1))) > 0
    assert clash(three, box((-1.1, -0.6), (0.9, 1.3), (0, 1))) == 0


def test_digits_are_drawn_to_size():
    assert bounds(glyph("0")) == pytest.approx([-1.1, 0, 0, 1.1, 3.5, 1])
    assert bounds(glyph("90")) == pytest.approx([-2.6, 0, 0, 2.6, 3.5, 1])
    assert len(glyph("36").decompose()) == 2


def test_six_and_nine_are_each_other_upside_down():
    six = glyph("6").rotate([0, 0, 180]).translate([0, 3.5, 0])
    assert (six - glyph("9")).volume() == pytest.approx(0, abs=1e-5) and (glyph("6") - glyph("9")).volume() > 0.1
