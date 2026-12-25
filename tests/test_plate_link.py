"""The base plate and the link, how they move, and the scales a wearer reads the two angles from."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit
from easyholdstrap.joint import DISC_R, HEAD_R, gap
from easyholdstrap.link import FOOT_THICK, LUG, link
from easyholdstrap.motion import SWINGS, TILT_Z, TILTS, link_in_plate, pocket_in_link
from easyholdstrap.output import printable
from easyholdstrap.parts import glyph
from easyholdstrap.plate import HUB_TOP, hub_on_palm, plate, strap_slots
from easyholdstrap.shapes import FAR, bounds, box, clash, cyl
from helpers import assert_prints_well

X, Y, Z = np.eye(3)
POINTER_MM = 3.0
EVERYWHERE = (-FAR, FAR)


def ticks(draft):
    return [m for m in draft.marks if not m.text and m.length_mm != POINTER_MM]


def numbers(draft):
    return {m.text: m for m in draft.marks if m.text}


def pointer(draft):
    (only,) = [m for m in draft.marks if not m.text and m.length_mm == POINTER_MM]
    return only


def apart_deg(a, b):
    """The angle between two directions."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))


def tilt_direction(angle_deg):
    """From +x toward +z round the tilt axis, in the link's or the pocket's frame."""
    a = np.radians(angle_deg)
    return np.array([np.cos(a), 0, np.sin(a)])


def cutter(mark):
    """What a mark cuts, in its own frame: its floor is at z = -0.5 and it reaches past the surface."""
    shape = glyph(mark.text) if mark.text else box((-0.4, 0.4), (0, mark.length_mm), (0, 1))
    return shape.translate([0, 0, -0.5])


def seen_from(at, solid):
    """``solid`` in the frame ``at``."""
    back = at[:, :3].T
    return solid.transform(np.column_stack([back, -back @ at[:, 3]]))


def drafts():
    return {"plate": plate(80, Fit()), "link": link(Fit())}


@pytest.mark.parametrize("palm, length", [(60, 62), (80, 68.8), (110, 80)])
def test_plate_follows_the_palm(palm, length):
    low, high = bounds(plate(palm, Fit()).body).reshape(2, 3)
    assert (high - low)[1] == pytest.approx(length, abs=0.01)
    assert (high - low)[0] == pytest.approx(40, abs=0.01)
    x, y = hub_on_palm(palm)
    assert x + high[0] == pytest.approx(46.5 / 80 * palm, abs=0.01)                 # short of the fingers' crease
    assert y + (low + high)[1] / 2 == pytest.approx(0, abs=0.01)                    # in the middle, wherever the hub is


@pytest.mark.parametrize("palm, toward_little_finger", [(60, 6.5), (72, 6.5), (80, 3.1), (90, 0), (110, 0)])
def test_the_hub_is_off_the_plates_middle_where_the_plate_is_short(palm, toward_little_finger):
    assert hub_on_palm(palm)[1] == pytest.approx(toward_little_finger, abs=0.01)


@pytest.mark.parametrize("palm", range(60, 111, 5))
def test_plastic_is_left_on_both_sides_of_the_slots(palm):
    """The strips outside them carry the strap; between the hub and the slot that is nearer to it is the least."""
    ends = bounds(plate(palm, Fit()).body)[[1, 4]]
    thumbs, littles = (y for _, y in strap_slots(palm))
    assert min(thumbs - 1.5 - ends[0], ends[1] - littles - 1.5) >= 5 - 1e-6
    assert min(-thumbs, littles) - 1.5 - DISC_R >= 1.5 - 1e-6


@pytest.mark.parametrize("palm", [59, 111, float("nan")])
def test_plate_refuses_a_palm_that_cannot_be_real(palm):
    with pytest.raises(Refused, match="palm"):
        plate(palm, Fit())


def test_plate_takes_the_narrowest_and_the_widest_palm_and_strap():
    for palm in (60, 110):
        for strap in (15, 25):
            assert len(plate(palm, Fit(), strap).plain(Fit()).decompose()) == 1


def strap_through(draft, side, width):
    """How much a strap ``width`` wide and 2.5 thick touches, pushed through the slot on ``side`` of the plate."""
    middle = side * (68.8 / 2 - 6.5) - 3.1                                          # the hub is that far off the middle
    bar = box((-width / 2 - 2.5, width / 2 - 2.5), (middle - 1.25, middle + 1.25), EVERYWHERE)
    return clash(draft.plain(Fit()), bar)


@pytest.mark.parametrize("side", [1, -1])
def test_strap_slots_take_a_25_mm_strap(side):
    assert strap_through(plate(80, Fit()), side, 26.5) == 0
    assert strap_through(plate(80, Fit(), strap_mm=16), side, 17.5) == 0
    assert strap_through(plate(80, Fit(), strap_mm=16), side, 22) > 1


@pytest.mark.parametrize("strap", [16, 25])
@pytest.mark.parametrize("side", [1, -1])
def test_the_strap_slots_have_round_ends(side, strap):
    """A square end would start a crack in the strip that carries the strap. The straight part is as long as before,
    so the strap lies flat in it, and the round ends come on top of that."""
    body, middle = plate(80, Fit(), strap_mm=strap).plain(Fit()), side * (68.8 / 2 - 6.5) - 3.1
    straight, r, thick = strap + 2, 1.5, 3.0

    def plastic(x: tuple[float, float], y: tuple[float, float]) -> float:
        """How much of the plate lies in this part of it, seen from above."""
        return clash(body, box((x[0] - 2.5, x[1] - 2.5), (middle + y[0], middle + y[1]), EVERYWHERE))

    assert plastic((-straight / 2, straight / 2), (-r, r)) == 0
    for end in (1, -1):
        beyond = sorted((end * straight / 2, end * (straight / 2 + r)))
        assert plastic(beyond, (-r, r)) == pytest.approx((4 - np.pi) / 2 * r * r * thick, abs=0.02)     # two corners
        tip = sorted((end * straight / 2, end * (straight / 2 + r - 0.01)))         # the round is made of flats
        assert plastic(tip, (-0.05, 0.05)) == 0                                     # open to its very end
        outside = sorted((end * (straight / 2 + r), end * (straight / 2 + r + 1)))
        assert plastic(outside, (-r, r)) == pytest.approx(2 * r * thick, abs=1e-6)  # and not a bit longer


@pytest.mark.parametrize("strap", [14, 26, float("nan")])
def test_a_strap_that_the_plate_cannot_hold_is_refused(strap):
    with pytest.raises(Refused, match="strap"):
        plate(80, Fit(), strap_mm=strap)


def test_the_screw_hole_is_closed_toward_the_skin():
    below = plate(80, Fit()).plain(Fit()) ^ cyl(5, 4.4, 6.2)
    assert below.volume() == pytest.approx(cyl(5, 4.4, 6.2).volume(), rel=1e-3)


def test_threaded_holes_are_left_solid_for_the_finishing_step():
    for draft, depth, opening in ((plate(80, Fit()), 8.1, [0, 0, 14.3]), (link(Fit()), 7.5, [0, -22, TILT_Z])):
        (hole,) = draft.holes
        assert hole.depth_mm == pytest.approx(depth) and hole.at[:, 3] == pytest.approx(opening)
        room = cyl(5, 0, depth)
        assert clash(draft.body, room.transform(hole.at)) == pytest.approx(room.volume(), rel=1e-3)


@pytest.mark.parametrize("fit", [Fit(), Fit(teeth_mm=0.0), Fit(teeth_mm=0.5)])
def test_link_and_plate_never_touch(fit):
    base, moving = plate(80, fit).plain(fit), link(fit).plain(fit)
    assert max(clash(base, moving.transform(link_in_plate(s))) for s in SWINGS) < 0.1


def test_swing_and_tilt_turn_the_right_way():
    assert link_in_plate(0)[:, 0] == pytest.approx(-Y)                          # to the thumb's side
    assert link_in_plate(90)[:, 0] == pytest.approx(X)                          # along the fingers
    assert pocket_in_link(0) == pytest.approx(np.column_stack([np.eye(3), [0, 0, TILT_Z]]))
    assert pocket_in_link(50)[:, 0] == pytest.approx(tilt_direction(50))        # away from the palm


def test_pointers_meet_their_marks():
    base, moving = plate(80, Fit()), link(Fit())
    assert len(ticks(base)) == len(SWINGS) and list(numbers(base)) == ["0", "30", "60", "90"]
    for swing, tick in zip(SWINGS, ticks(base)):
        turned = link_in_plate(swing)[:, :3] @ pointer(moving).at[:, 2]
        assert apart_deg(turned, tick.at[:, 2]) < 0.01
    assert len(ticks(moving)) == len(TILTS) and list(numbers(moving)) == ["0", "30"]
    for tilt, tick in zip(TILTS, ticks(moving)):
        assert apart_deg(pocket_in_link(tilt)[:, :3] @ tilt_direction(20), tick.at[:, 2]) < 0.01


def test_numbers_stand_at_their_own_ticks():
    for draft, degrees in ((plate(80, Fit()), SWINGS), (link(Fit()), TILTS)):
        by_degree = dict(zip(degrees, ticks(draft)))
        for text, number in numbers(draft).items():
            assert number.at[:, :3] == pytest.approx(by_degree[int(text)].at[:, :3])      # the same way up, and out


def test_ticks_lie_next_to_the_joint_and_numbers_behind_them():
    def reach(marks, axis):
        ends = [bounds(cutter(m).transform(m.at))[[axis, axis + 3]] for m in marks]
        return min(low for low, _ in ends), max(high for _, high in ends)

    base, moving = plate(80, Fit()), link(Fit())
    assert reach(ticks(base), 2) == pytest.approx((12.4, 13.9))
    assert reach(numbers(base).values(), 2) == pytest.approx((8.5, 12.0))
    assert reach(ticks(moving), 1) == pytest.approx((-21.7, -20.2))
    assert reach(numbers(moving).values(), 1) == pytest.approx((-19.8, -16.3))
    assert pointer(moving).at[:, 2] == pytest.approx(Y)


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("part", ["plate", "link"])
def test_every_mark_is_cut_about_half_a_millimetre_deep(part, hand):
    """Everywhere between 0.35 and 0.65, though a rim curves away under it: none is faint or runs off an edge."""
    draft = drafts()[part].placed(hand)
    for mark in draft.marks:
        body, cut = seen_from(mark.at, draft.body), cutter(mark)
        assert ((cut ^ box(EVERYWHERE, EVERYWHERE, (-0.5, -0.15))) - body).volume() < 1e-3, mark.text
        assert clash(cut ^ box(EVERYWHERE, EVERYWHERE, (0.15, 0.5)), body) < 1e-3, mark.text


@pytest.mark.parametrize("part", ["plate", "link"])
def test_no_mark_runs_into_another(part):
    cuts = [cutter(m).transform(m.at) for m in drafts()[part].marks]
    assert min(a.min_gap(b, 1.0) for a, b in combinations(cuts, 2)) > 0.35


@pytest.mark.parametrize("hand", ["right", "left"])
def test_numbers_read_the_right_way_on_either_hand(hand):
    """Seen from outside with its tick below it, a number is not mirrored: the open side of a 3 is on its left."""
    for draft in drafts().values():
        part, thirty = draft.finished(Fit(), hand), numbers(draft.placed(hand))["30"].at
        left_of_the_3, right_of_the_3 = (box((x, x + 0.4), (0.9, 1.3), (-0.45, -0.2)) for x in (-2.5, -0.9))
        assert clash(seen_from(thirty, part), left_of_the_3) == pytest.approx(0.4 * 0.4 * 0.25, rel=0.01)
        assert clash(seen_from(thirty, part), right_of_the_3) == pytest.approx(0, abs=1e-4)
        assert np.linalg.det(thirty[:, :3]) == pytest.approx(1)


def test_both_print_well():
    assert_prints_well(plate(80, Fit()), teeth=1, holes=1)
    assert_prints_well(link(Fit()), teeth=2, holes=1)


def test_link_lies_on_its_flat():
    low = printable(link(Fit()), Fit(), "right")
    foot = low.vertices[low.vertices[:, 2] < 0.01]
    assert np.ptp(foot, axis=0)[:2] == pytest.approx([2 * np.sqrt(DISC_R**2 - 14.3**2), 6], abs=0.1)


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("part", ["plate", "link"])
def test_both_are_one_closed_solid_for_both_hands(part, hand):
    assert printable(drafts()[part], Fit(), hand).is_watertight


# ---- where it would crack

def test_the_link_has_a_slope_in_its_inside_corner():
    """Between its flat foot and its upright lug. A sharp corner there would start a crack when the fork is pushed
    sideways, and the slope, at 45 degrees, is printed without support. Beside the boss it is all that fills the corner."""
    body, top = link(Fit()).body, HUB_TOP + gap(Fit()) + FOOT_THICK
    back = -LUG[0]
    for x in ((10, 14), (-14, -10)):
        assert clash(body, box(x, (back, back + 3), (top, top + 3))) == pytest.approx(4 * 3 * 3 / 2, abs=0.01)
        assert clash(body, box(x, (back + 1.6, back + 3), (top + 1.6, top + 3))) == 0           # above the slope
    assert bounds(body ^ box(EVERYWHERE, (back + 0.01, FAR), (top + 0.01, FAR)))[[0, 3]] == pytest.approx(
        [-DISC_R, DISC_R], abs=0.35)                                                # it ends where the lug does


def test_the_slope_leaves_room_for_the_head_and_the_key_of_screw_1():
    body, top = link(Fit()).body, HUB_TOP + gap(Fit()) + FOOT_THICK
    assert clash(body, cyl(HEAD_R + 1.29, top + 0.01, FAR)) == 0
    assert clash(body, cyl(12.2 + 0.7, top + 3.01, FAR)) == 0                       # the key's knob, wherever it is
