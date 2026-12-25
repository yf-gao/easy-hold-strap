"""The utensil in its own frame, and the pocket cut from it: that the handle goes in and out and can be clamped."""

from __future__ import annotations

from functools import cache
from itertools import pairwise

import manifold3d as m3
import numpy as np
import pytest

from easyholdstrap import pocket
from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit
from easyholdstrap.grip import available, jaws, needed, to_spare
from easyholdstrap.joint import SCREW_LEN
from easyholdstrap.output import printable
from easyholdstrap.pocket import HELD_MM, build_pocket, slot_for, thinnest_wall
from easyholdstrap.shapes import FAR, bounds, box, clash, cyl
from easyholdstrap.utensil import Utensil, example_fork
from grip import screw_fits
from helpers import assert_prints_well, bar, curved, drawn

EVERYWHERE = (-FAR, FAR)
FREE_END, MOUTH = -25, 25


def teardrop(widest_at):
    """A flat handle with a round end, 19 wide at ``widest_at`` and 10 wide from 60 mm on."""
    end, middle, neck = (cyl(r, -1, 1).translate([x, 0, 0]) for r, x in ((3, 3), (9.5, widest_at), (5, 60)))
    solid = m3.Manifold.batch_hull([end, middle]) + m3.Manifold.batch_hull([middle, neck])
    solid += box((60, 170), (-5, 5), (-1, 1))
    return Utensil(f"teardrop {widest_at}", "spoon", solid, 170.0)


CASES = [example_fork(), bar(8, 2.5), bar(20, 5), bar(12, 1), curved(17, 12, 2, 200), curved(15, 12, 2.5, -200)]
# Widest further from the end than the slit's start: the slot's far edge is not where the slit ends.
LATE = [teardrop(20), teardrop(30), curved(9, 17, 2, 150), curved(9, 17, 3, -120)]
# Bent and wider toward the mouth: the slot has a notch along its far side, and the slit meets it at every height.
NOTCHED = [(curved(12, 17, 2, 150), 30), (curved(12, 15, 2, 200), 15), (curved(13, 17, 2.5, 200), 30),
           (curved(12, 14, 2.5, -120), -30), (curved(12, 16, 2.5, -120), -30), (curved(9, 17, 2.5, -300), 10)]
ROLLS = [0, 30, -30]
every_case = pytest.mark.parametrize("u", CASES, ids=lambda u: u.name)
every_shape = pytest.mark.parametrize("u", CASES + LATE, ids=lambda u: u.name)
every_roll = pytest.mark.parametrize("roll", ROLLS)
pocket_for = cache(lambda u, roll: build_pocket(u, roll, Fit()))
smooth = cache(lambda u, roll: pocket_for(u, roll).draft.plain(Fit()))
jaws_for = cache(lambda u, roll: jaws(pocket_for(u, roll), Fit()))
closing = cache(lambda u, roll: needed(u, pocket_for(u, roll), jaws_for(u, roll)))      # until it holds the handle


def sliding_out(handle, inside):
    """The most that ``handle``, already in place, touches while it is drawn out of the pocket."""
    return max(clash(handle.translate([d, 0, 0]), inside) for d in (0, 1, 10, 25, 49))


def with_bump(u):
    """``u`` with a bump on its +y side only, near its free end."""
    y = bounds(u.solid)[4]
    return Utensil(u.name, u.kind, u.solid + box((8, 20), (y - 3, y + 2), (-1, 1)), u.length_mm)


def test_the_example_fork_lies_in_the_utensil_frame():
    fork = example_fork()
    low, high = bounds(fork.solid).reshape(2, 3)
    assert (fork.name, fork.kind) == ("example-fork", "fork")
    assert low[0] == pytest.approx(0) and high[0] == pytest.approx(fork.length_mm) == pytest.approx(180.4, abs=0.1)
    handle = bounds(fork.solid ^ box((0, HELD_MM), EVERYWHERE, EVERYWHERE))
    assert handle[[1, 2, 4, 5]] == pytest.approx([-4, -1.25, 4, 1.25])          # its middle is on the x axis
    tines = bounds(fork.solid ^ box((170, FAR), EVERYWHERE, EVERYWHERE))
    assert tines[2] > 1.25                      # they bend toward the food side, which is hollow, as on a real fork


def test_a_mirrored_utensil_has_its_y_turned_over():
    u = with_bump(bar(12, 2))
    assert bounds(u.solid)[[1, 4]] == pytest.approx([-6, 8])
    assert bounds(u.mirrored().solid)[[1, 4]] == pytest.approx([-8, 6])
    assert (u.mirrored().name, u.mirrored().length_mm) == (u.name, u.length_mm)


@every_roll
@every_shape
def test_handle_slides_in_and_out(u, roll):
    handle, inside = u.solid.transform(pocket_for(u, roll).to_pocket), smooth(u, roll)
    assert sliding_out(handle, inside) < 0.05
    assert clash(handle.translate([-1, 0, 0]), inside) > 1          # it stops against the closed end


@pytest.mark.parametrize("hand", ["right", "left"])
@every_roll
@every_case
def test_a_pocket_is_one_closed_solid_for_both_hands(u, roll, hand):
    assert printable(pocket_for(u, roll).draft, Fit(), hand).is_watertight


@pytest.mark.parametrize("u, roll", NOTCHED, ids=lambda v: getattr(v, "name", v))
def test_a_notched_slot_leaves_nothing_loose_and_no_seam(u, roll):
    p = pocket_for(u, roll)
    assert all(printable(p.draft, Fit(), hand).is_watertight for hand in ("right", "left"))
    assert thinnest_wall(p, Fit()) >= 1.5


@every_roll
@every_case
def test_walls_are_thick_enough(u, roll):
    assert thinnest_wall(pocket_for(u, roll), Fit()) >= 1.5


def test_the_room_for_screw_3_leaves_the_wall_thick(monkeypatch):
    """A thick handle at this roll lifts its far edge toward the screw's head: a spot too small for the usual sample."""
    p = pocket_for(CASES[2], -20)
    monkeypatch.setattr(pocket, "_SAMPLES", 20_000)
    assert thinnest_wall(p, Fit()) >= 1.5


@every_roll
@every_case
def test_the_slot_is_the_room_round_the_handle(u, roll):
    p = pocket_for(u, roll)
    held = p.slot ^ box((FREE_END, MOUTH), EVERYWHERE, EVERYWHERE)
    assert clash(p.slot, smooth(u, roll)) < 0.05
    assert bounds(held)[1] == pytest.approx(-p.out_mm)
    assert (slot_for(u, 0.5).transform(p.to_pocket) - p.slot).volume() < 0.05


@every_roll
@every_shape
def test_the_slit_parts_the_jaws(u, roll):
    """It is 4.0 high at screw 3 and open from the slot to beyond the clamp; the screw pulls its two sides together.

    The upper jaw hangs on the joint's side only: it ends where the slit starts.
    """
    p, inside = pocket_for(u, roll), smooth(u, roll)
    low, high = p.slit
    assert high - low == pytest.approx(4.0, abs=0.12)
    slit = box((-9, MOUTH + 1), (bounds(inside)[1] - 1, -p.out_mm + 0.9), (high - 1.5, high))
    assert clash(slit, inside) < 1e-3 and clash(slit, p.slot) > 0
    parts, (x, y, _) = jaws_for(u, roll), p.screw3[:, 3]
    assert bounds(parts.upper)[0] == pytest.approx(-9)
    for part, z, hole in ((parts.upper, (high, high + 1), 6.1), (parts.lower, (low - 3, low - 2), 6)):
        ring = (cyl(7, *z) - cyl(hole, *z)).translate([x, y, 0])
        assert clash(ring, part) == pytest.approx(ring.volume(), rel=1e-3)


@every_roll
@every_shape
def test_the_clamp_closes_far_enough_to_grip(u, roll):
    """With some to spare at roll 0, as a jaw that bends has to close further; and the screw has enough thread then."""
    p, close = pocket_for(u, roll), closing(u, roll)
    assert close + (0.7 if roll == 0 else 0) <= available(jaws_for(u, roll))
    in_the_thread = SCREW_LEN - (p.screw3[2, 3] - p.slit[0])
    assert in_the_thread >= 4.5 and in_the_thread + close >= 6


@every_roll
@every_shape
def test_screw_3_has_room_when_the_jaw_is_tilted(u, roll):
    p, parts = pocket_for(u, roll), jaws_for(u, roll)
    assert screw_fits(p, parts, 0) and screw_fits(p, parts, closing(u, roll))


@every_roll
@every_shape
def test_the_head_of_screw_3_rests_on_a_whole_ring(u, roll):
    """The ring is 1.85 wide where it is narrowest: from the hole, 0.4 longer there, to the clamp's own edge."""
    p = pocket_for(u, roll)
    x, y, seat = p.screw3[:, 3]
    under_head = (smooth(u, roll) ^ cyl(8, seat - 0.02, seat - 0.01).translate([x, y, 0])).translate([-x, -y, 0])
    spokes = [box((5, 8.1), (-0.01, 0.01), EVERYWHERE).rotate([0, 0, turn]) for turn in range(0, 360, 5)]
    assert min(clash(under_head, spoke) for spoke in spokes) / (0.02 * 0.01) >= 1.8


@every_roll
@every_shape
def test_the_clamp_grips_at_the_largest_clearance(u, roll):
    fit = Fit(handle_mm=0.6)
    assert to_spare(u, build_pocket(u, roll, fit), fit) >= 0


@every_roll
@every_shape
def test_the_lower_jaw_hangs_on_enough_plastic(u, roll):
    """Between the clamp's gap and the air below the pocket, where the lower jaw joins the body beside the slot."""
    p = pocket_for(u, roll)
    beside = box((9.5, 22.5), (-p.out_mm - 2.5, bounds(p.slot)[4]), (-20, p.slit[1]))
    empty = [piece for piece in (beside - smooth(u, roll)).decompose() if piece.volume() > 0.01]
    (air,), gaps = ([piece for piece in empty if (bounds(piece)[2] < -19) == outside] for outside in (True, False))
    assert min(air.min_gap(gap, 6) for gap in gaps) >= 2.19


@every_roll
@every_shape
def test_the_lower_jaw_is_nowhere_a_film(u, roll):
    """Along the whole slit, straight down from the upper jaw: at least 1.2 of plastic, or none.

    A burr on the slot's edge, thinner than that over less than 0.3, is let through: it is no wider than a printed line.
    """
    p, parts = pocket_for(u, roll), jaws_for(u, roll)
    for x in (-8.9, -5, 0, 5, 9.3, 9.5, 12, 16, 20, 22.5, 22.7, 23.5, 24.4, 24.9):
        thin = [False]
        for y in np.arange(-p.out_mm - 17, bounds(parts.upper)[4], 0.3):
            line = [x, y, -FAR], [x, y, FAR]
            over = parts.upper.ray_cast(*line)
            z = [hit.position[2] for hit in (parts.lower.ray_cast(*line) if over else [])]
            below = [(bottom, top) for bottom, top in zip(z[::2], z[1::2]) if top <= over[0].position[2]]
            thin.append(any(top - bottom < 1.19 for bottom, top in below))
        assert not any(a and b for a, b in pairwise(thin)), f"at x = {x}"


@every_roll
@every_shape
def test_cutting_films_off_the_lower_jaw_leaves_the_upper_one_whole(monkeypatch, u, roll):
    whole = jaws_for(u, roll).upper
    monkeypatch.setattr(pocket, "_thin_floor", lambda *_: m3.Manifold())
    uncut = build_pocket.__wrapped__(u, roll, Fit())                        # made anew, not the one that is kept
    assert whole.volume() == pytest.approx(jaws(uncut, Fit()).upper.volume(), abs=0.01)


@every_roll
@every_case
def test_screw_3_goes_through_the_upper_jaw_into_the_thread(u, roll):
    p = pocket_for(u, roll)
    (hole,) = p.draft.holes
    x, y, seat = p.screw3[:, 3]
    low, high = p.slit
    assert p.screw3[:, :3] == pytest.approx(np.eye(3)) and hole.at[:, 2] == pytest.approx([0, 0, -1])
    assert hole.at[:, 3] == pytest.approx([x, y, low])                          # it opens at the slit's underside
    room = cyl(8.2, seat, FAR) + cyl(5.3, high - 1, seat)                       # the head and the shaft
    assert clash(room.translate([x, y, 0]), p.draft.body) < 1e-3
    jaw = cyl(5, low - 6.5, low - 1.5).translate([x, y, 0])
    assert clash(jaw, p.draft.body) == pytest.approx(jaw.volume(), rel=1e-3)    # solid until the thread is cut
    below = cyl(5, low - 13, high).translate([x, y, 0])
    assert clash(below, smooth(u, roll)) < 1e-3                                 # and then open at both ends


def test_food_side_faces_the_palm_at_roll_0():
    fork = CASES[0]
    food_side = {roll: pocket_for(fork, roll).to_pocket[:, 2] for roll in ROLLS}
    assert food_side[0] == pytest.approx([0, 0, -1])
    assert food_side[30] == pytest.approx([0, 0.5, -np.sqrt(0.75)])             # toward +y
    assert food_side[-30] == pytest.approx([0, -0.5, -np.sqrt(0.75)])


def test_left_hand_pocket_is_cut_for_the_real_utensil():
    u, other = with_bump(curved(15, 12, 2.5, -200)), np.diag([1.0, -1.0, 1.0])
    p = build_pocket(u.mirrored(), 0, Fit())
    left = p.draft.finished(Fit(), "left")
    placed = np.column_stack([other @ p.to_pocket[:, :3] @ other, other @ p.to_pocket[:, 3]])
    assert sliding_out(u.solid.transform(placed), left) < 0.05
    assert sliding_out(u.mirrored().solid.transform(placed), left) > 1


def arch(thick, radius):
    """A handle 12 wide, bent along a circle, that is ``thick`` square to it and not upright."""
    ring = cyl(radius + thick / 2, -6, 6, 720) - cyl(radius - thick / 2, -7, 7, 720)
    ring = ring.rotate([90, 0, 0]).translate([27.5, 0, -np.sqrt(radius**2 - 22.5**2)])      # on the axis at 5 and 50
    return Utensil(f"{thick:g} bent {radius:g}", "spoon", ring ^ box((0, 85), EVERYWHERE, (-50, 50)), 85.0)


@pytest.mark.parametrize("u, word", [(bar(21, 2), "wide"), (bar(6, 2), "narrow"), (bar(12, 5.5), "thick"),
                                     (arch(5.2, 100), "thick"), (bar(12, 0.8), "thin")],
                         ids=lambda v: getattr(v, "name", v))
def test_handles_that_cannot_work_are_refused(u, word):
    with pytest.raises(Refused, match=f"too {word}"):
        build_pocket(u, 0, Fit())


@pytest.mark.parametrize("u", [*(curved(12, 12, 5, r) for r in (100, 200, -200)), arch(5, 100), arch(5, 150)],
                         ids=lambda u: u.name)
def test_the_slope_of_a_bent_handle_does_not_make_it_too_thick(u):
    build_pocket(u, 0, Fit())


@pytest.mark.parametrize("places", [{0: 14, 35: 22, 65: 10, 170: 10}, {0: 14, 45: 14, 58: 22, 68: 10, 170: 10}],
                         ids=["wide at 35 mm", "wide at 58 mm"])
def test_a_handle_that_is_broad_only_in_places_is_too_wide(places):
    """A longer handle of the same kind would not help, so it is not called too short."""
    with pytest.raises(Refused, match="too wide"):
        build_pocket(drawn("broad", {x: (width, 0) for x, width in places.items()}, 2), 0, Fit())


def with_bowl(start):
    """A 12 wide handle whose bowl starts ``start`` mm from its end."""
    return Utensil(f"bowl from {start}", "spoon", bar(12, 2).solid + box((start, 110), (-20, 20), (-1, 1)), 170.0)


@pytest.mark.parametrize("u", [with_bowl(65), with_bowl(45), with_bowl(25),
                               Utensil("60 long", "fork", box((0, 60), (-6, 6), (-1, 1)), 60.0)],
                         ids=lambda u: u.name)
def test_a_short_handle_is_refused(u):
    with pytest.raises(Refused, match="too short"):
        build_pocket(u, 0, Fit())


@pytest.mark.parametrize("roll", [31, -31, float("nan")])
def test_a_roll_out_of_range_is_refused(roll):
    with pytest.raises(Refused, match="roll"):
        build_pocket(CASES[0], roll, Fit())


@every_roll
def test_pocket_prints_well(roll):
    draft = pocket_for(CASES[0], roll).draft
    assert_prints_well(draft, teeth=1, holes=1)
    assert draft.print_pose[:, 0] == pytest.approx([0, 0, 1])                   # standing on the closed end


def across(solid, x):
    """The section of ``solid`` at ``x``, with y and z as its two directions: a layer of the print."""
    return solid.transform(np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, -x]], float)).slice(0)


@every_roll
@every_shape
def test_a_tie_carries_the_upper_jaw_while_it_is_printed(u, roll):
    """The pocket is printed standing on its closed end, and the jaw begins over the gap that parts the two.

    So its first layer is a bridge, from the wall on the joint's side to the tie: all of it lies between places on the
    two, but for a lip along the slot, two printed lines wide. Then the tie is cut, with a knife from outside, and the
    jaw hangs on the wall only.
    """
    p, free = pocket_for(u, roll), smooth(u, roll)
    (tie,) = p.draft.ties
    outer = bounds(free ^ box((-11, -9), EVERYWHERE, (p.slit[1], FAR)))[1]
    x0, y0, z0, x1, y1, _ = bounds(tie - free)
    assert (x0, x1) == pytest.approx((-10.5, -9)) and y0 == pytest.approx(outer) and 1.0 <= y1 - y0 <= 1.2 + 1e-6
    assert z0 >= p.slit[1] - 1e-6 and clash(tie, p.slot) < 1e-3                 # neither in the slit nor in the slot
    _, _, _, _, joint_side, top = bounds(p.slot ^ box((-10.4, -9.1), EVERYWHERE, EVERYWHERE))
    assert bounds(free ^ box((-10.4, -9.1), EVERYWHERE, (top, FAR)))[1] > joint_side - 1        # no tie: the wall only

    below = across(free + tie, -9.5)
    bridge = max((across(free, -8.95) - below).decompose(), key=lambda piece: piece.area())
    ends = (bridge.offset(0.05, m3.JoinType.Miter) ^ below).decompose()
    between = m3.CrossSection.batch_hull(ends).offset(0.9, m3.JoinType.Round)
    assert len(ends) == 2 and (bridge - between).area() < 1e-3


@pytest.mark.parametrize("hand", ["right", "left"])
@every_roll
@every_case
def test_the_pointer_is_on_the_free_rim(u, roll, hand):
    """It is cut about 0.5 deep over its whole length with nothing close over it: a buried one is a hidden hollow."""
    draft = pocket_for(u, roll).draft.placed(hand)
    (mark,) = draft.marks
    assert mark.text == "" and mark.length_mm == 3
    a, side = np.radians(20), 1 if hand == "right" else -1
    assert mark.at[:, 2] == pytest.approx([np.cos(a), 0, np.sin(a)])
    assert mark.at[1, 3] * side < 0 and mark.at[1, 1] * side < 0                # it runs away from the link
    tick = box((-0.4, 0.4), (0, 3), (-0.5, -0.05)).transform(mark.at)
    assert clash(tick, draft.body) == pytest.approx(tick.volume(), rel=0.01)
    assert clash(box((-0.4, 0.4), (0, 3), (0.01, 5)).transform(mark.at), draft.body) < 1e-3
