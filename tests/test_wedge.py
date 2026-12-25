"""The mouth wedge: that it fills the room beside the handle, goes on and off, and lets the clamp close."""

from __future__ import annotations

from functools import cache
from itertools import product

import numpy as np
import pytest

from easyholdstrap.fit import Fit
from easyholdstrap.grip import available, jaws, to_spare, with_wedge
from easyholdstrap.joint import HEAD_H
from easyholdstrap.output import printable
from easyholdstrap.pocket import HELD_MM, build_pocket, slot_for
from easyholdstrap.screws import key, plain_screw
from easyholdstrap.shapes import FAR, bounds, box, clash, undone
from easyholdstrap.solid import to_trimesh
from easyholdstrap.spring import OFF, SOFT, STIFF, pressed
from easyholdstrap.utensil import Utensil, example_fork
from easyholdstrap.wedge import mouth_room, mouth_wedge
from helpers import assert_prints_well, bar, curved, drawn

EVERYWHERE = (-FAR, FAR)
AT_MOUTH = (HELD_MM - 0.2, HELD_MM)
AROUND_SLOT = box((-1, HELD_MM + 6), (-13, 13), (-15, 15))  # without the joint and its many teeth
BENT_UP, BENT_MORE, BENT_DOWN = curved(17, 12, 2, 200), curved(17, 9, 2, 120), curved(17, 12, 2.5, -200)
STRAIGHT = drawn("straight 17 to 12", {0: (17, 0), 60: (12, 0), 170: (12, 0)}, 2)
ROUNDED, LITTLE_ROOM = curved(17, 12, 2.5, -200, 1.2), curved(15, 12, 2.5, -200)
PRESS = {BENT_UP: 1.4, BENT_MORE: 2.4, BENT_DOWN: 1.3, STRAIGHT: 1.2, ROUNDED: 0.55, LITTLE_ROOM: 0.8}      # N at least
SHAPES, MUCH_ROOM = list(PRESS), curved(20, 8, 3, 150)
WAISTED = drawn("waisted", {0: (17, 0), 45: (10, 0), 70: (11, 0), 170: (11, 0)}, 2.5)
DOWN = np.array([0, 0, 1])                                  # toward the lower jaw, in the utensil frame
ROLLED = [*product(SHAPES, [0]), *product([BENT_MORE, BENT_DOWN], [30, -30])]
AT_THE_LIMIT = [(curved(14, 12, 2, 300), 0),                # they get no wedge, for it would not hold
                (LITTLE_ROOM, 30),
                (LITTLE_ROOM, -30),
                (curved(15, 12, 2.5, -200, 1.2), 0),
                (curved(15, 12, 2.5, -200, 1.2), 30)]
every_shape = pytest.mark.parametrize("u", SHAPES, ids=lambda u: u.name)
every_roll = pytest.mark.parametrize("u, roll", ROLLED, ids=lambda v: getattr(v, "name", v))
draft_for = cache(lambda u, roll, fit: mouth_wedge(u, fit, roll))
pocket_for = cache(lambda u, roll, fit: build_pocket(u, roll, fit))
slot = cache(lambda u, clearance=Fit().handle_mm: slot_for(u, clearance))


def wedge_for(u, roll=0, fit=Fit()):
    return draft_for(u, roll, fit).body


@cache
def plastic(u, roll=0):
    """The pocket around its slot, in the utensil frame."""
    pocket = pocket_for(u, roll, Fit())
    return (pocket.draft.plain(Fit()).transform(undone(pocket.to_pocket)) ^ AROUND_SLOT).as_original()


@cache
def spare(u, roll, fit):
    """How much further the clamp can close once it holds the handle, with the wedge in place."""
    return to_spare(u, pocket_for(u, roll, fit), fit, wedge_for(u, roll, fit))


@cache
def closed_plastic(u, roll):
    """The same with the clamp closed until it holds the handle."""
    pocket = pocket_for(u, roll, Fit())
    parts = jaws(pocket, Fit())
    close = available(with_wedge(parts, pocket, wedge_for(u, roll))) - spare(u, roll, Fit())
    both = (parts.lower + parts.turned(close / parts.arm)).transform(undone(pocket.to_pocket))
    return (both ^ AROUND_SLOT).as_original()


def across(solid, x, y=EVERYWHERE, z=EVERYWHERE):
    """Low y, high y, low z and high z of what ``solid`` has within these limits."""
    return bounds(solid ^ box(x, y, z))[[1, 4, 2, 5]]


def lowered(solid, onto):
    """``solid`` moved toward the lower jaw until it lies on ``onto``."""
    steps = [solid.translate(DOWN * d) for d in np.arange(0, 3, 0.05)]
    return next(before for before, after in zip(steps, steps[1:]) if clash(after, onto) > 0.02)


def test_an_even_handle_needs_no_wedge():
    assert mouth_room(bar(12, 2), Fit()) == pytest.approx(0.5, abs=0.05)
    assert mouth_wedge(bar(12, 2), Fit(), 0) is None and mouth_wedge(example_fork(), Fit(), 0) is None


def test_a_widening_handle_leaves_room():
    assert 2.3 < mouth_room(BENT_UP, Fit()) < 2.8


def test_room_on_one_side_only_counts_but_gets_no_wedge():
    """With a single prong it would have nothing to press against."""
    lopsided = Utensil("lopsided", "fork", bar(10, 2).solid + box((0, 30), (0, 8), (-1, 1)), 170.0)
    assert mouth_room(lopsided, Fit()) == mouth_room(lopsided.mirrored(), Fit()) == pytest.approx(3.5, abs=0.05)
    assert mouth_wedge(lopsided, Fit(), 0) is None and mouth_wedge(lopsided.mirrored(), Fit(), 0) is None


@pytest.mark.parametrize("u", [drawn("14 to 12.5", {0: (14, 0), 60: (12.5, 0), 170: (12.5, 0)}, 2),
                               drawn("thin", {0: (17, 0), 60: (12, 0), 170: (12, 0)}, 1)], ids=lambda u: u.name)
def test_no_wedge_with_prongs_that_would_be_too_thin(u):
    assert mouth_room(u, Fit()) > 1 and mouth_wedge(u, Fit(), 0) is None


@pytest.mark.parametrize("u, roll", AT_THE_LIMIT, ids=lambda v: getattr(v, "name", v))
def test_no_wedge_that_might_not_hold(u, roll):
    """They have room for two prongs, but these cannot bend enough: a bump printed too low would hardly press, or not
    at all while the clamp is open."""
    assert mouth_room(u, Fit()) > 1.0 and draft_for(u, roll, Fit()) is None


@cache
def bump_and_rest(u, roll=0):
    """What the wedge shares with the pocket, in the utensil frame: its largest piece, and all the others together."""
    shared = wedge_for(u, roll) ^ plastic(u, roll)
    bump = max(shared.decompose(), key=lambda piece: piece.volume())
    return bump, shared - box(bounds(bump)[[0, 3]], bounds(bump)[[1, 4]], bounds(bump)[[2, 5]])


def stands_out(u, x, roll=0):
    """How far the wedge stands out there beyond the slot's wall on the joint's side."""
    return across(slot(u), (x, x + 0.01))[0] - across(wedge_for(u, roll), (x, x + 0.01))[0]


@every_shape
def test_wedge_meets_the_pocket_with_its_bump_only(u):
    """That is near the inner end of the prong at the joint's side, and slopes by 30 degrees both ways."""
    bump, rest = bump_and_rest(u)
    assert bump.volume() > 0.3 and rest.volume() < 0.05
    first, last = bounds(bump)[[0, 3]]
    at, prong = (first + last) / 2, bounds(wedge_for(u) ^ box(EVERYWHERE, (-FAR, 0), EVERYWHERE))[0]
    assert bounds(bump)[4] < across(u.solid, AT_MOUTH)[0] and prong < at < prong + 2 and last < HELD_MM - 5
    assert 0.2 < stands_out(u, at) < 1.2
    falls = [stands_out(u, at) - stands_out(u, at + x) for x in (-0.5, 0.5)]        # its top is level for 0.5
    assert falls == pytest.approx([0.25 * np.tan(np.radians(30))] * 2, abs=0.02)


def bump_at(u, roll=0):
    return bounds(bump_and_rest(u, roll)[0])[[0, 3]].mean()


@cache
def pressed_flat(u, roll=0):
    """What it takes to press its prongs together by 1 mm, and how high the bump is as drawn."""
    left, right, _, _ = across(u.solid, AT_MOUTH)
    prongs = [wedge_for(u, roll) ^ box((0, HELD_MM + 0.4), y, EVERYWHERE) for y in ((-FAR, left), (right, FAR))]
    return pressed(prongs, bump_at(u, roll), HELD_MM + 0.4), stands_out(u, bump_at(u, roll), roll)


def gap(u, roll, closed):
    """How far the other prong can move there, away from the joint, before it touches the wall."""
    right, at = across(u.solid, AT_MOUTH)[1], bump_at(u, roll)
    prong = wedge_for(u, roll) ^ box((at, at + 0.01), (right, FAR), EVERYWHERE)
    wall = (closed_plastic if closed else plastic)(u, roll) ^ box((at, at + 0.01), (right, FAR), EVERYWHERE)
    return next(d for d in np.arange(0, 2, 0.01) if clash(prong.translate([0, d, 0]), wall) > 1e-6)


@every_shape
def test_wedge_holds_on_like_tweezers(u):
    """What its prongs take when the bump is printed 0.15 too high, and how hard they press when it is as drawn.

    2 N or more were wanted. Prongs that have little room to bend, or that are short, cannot give that at 1 % strain.
    """
    press, high = pressed_flat(u)
    assert press.strain * (high + OFF) <= 0.01 and press.force * STIFF / SOFT * (high + OFF) <= 6
    assert press.force * (high - max(gap(u, 0, False), gap(u, 0, True))) >= PRESS[u]


@pytest.mark.parametrize("closed", [False, True], ids=["open", "closed"])
@pytest.mark.parametrize("u, roll", [*ROLLED, *AT_THE_LIMIT], ids=lambda v: getattr(v, "name", v))
def test_any_wedge_still_holds_when_its_bump_is_printed_too_low(u, roll, closed):
    """In the softer plastic. The jaw's outer wall moves in when it closes, and the prong there has to let it pass: so
    with the clamp open that prong may stand off the wall, and the bump has to make up for it.
    """
    if draft_for(u, roll, Fit()):
        press, high = pressed_flat(u, roll)
        assert press.force * (high - OFF - gap(u, roll, closed)) >= 0.3


def test_high_prongs_with_much_room_can_bend_too():
    """The one with the bump is cut down to what bends, or it would press with more than 6 N."""
    assert wedge_for(MUCH_ROOM)


@pytest.mark.parametrize("u", [*SHAPES, MUCH_ROOM], ids=lambda u: u.name)
def test_pressed_prongs_do_not_reach_the_handle(u):
    """Not the foot of the one with the bump either, which leans in. The handle may lie against the other prong then."""
    press, high = pressed_flat(u)
    prong = wedge_for(u) ^ box((0, HELD_MM - 1), (-FAR, across(u.solid, AT_MOUTH)[0]), EVERYWHERE)
    end = prong ^ box((0, bounds(prong)[0] + 3), EVERYWHERE, EVERYWHERE)
    assert clash(end.translate([0, press.tips * (high + OFF) - 0.15, 0]), u.solid) < 0.01


@pytest.mark.parametrize("u", [*SHAPES, WAISTED], ids=lambda u: u.name)
def test_wedge_goes_on_with_the_handle_in_place(u):
    """The waisted one gets wider again in front of the mouth, and its wedge can only just be drawn off."""
    wedge = wedge_for(u)
    assert len(wedge.decompose()) == 1
    assert all(clash(wedge.translate([d, 0, 0]), u.solid) < 0.05 for d in (0, 2, 5, 10, 18))


@every_shape
def test_wedge_can_be_lifted_off_the_handle(u):
    """Once it is drawn out of the mouth: away from the bridge, which crosses the handle on one side only."""
    drawn_off = wedge_for(u).translate([18, 0, 0])
    assert any(all(clash(drawn_off.translate([0, 0, way * d]), u.solid) < 0.05 for d in range(12)) for way in (1, -1))


@every_roll
def test_wedge_takes_up_the_room(u, roll):
    """At the mouth, at most 0.35 is left on each side. The upper jaw's outer wall moves in when it closes, so rolled
    and rounded handles have up to 0.43 left there.

    The prong is beside the handle's edge over 1 mm or more, once the clamp has pressed the handle onto what is below.
    """
    wedge = wedge_for(u, roll)
    lying = lowered(u.solid, plastic(u, roll) + wedge)
    (low, high, _, _), walls = across(u.solid, AT_MOUTH), across(slot(u), AT_MOUTH)
    for edge, wall, beside in ((low, walls[0], (low - 1, low)), (high, walls[1], (high, high + 1))):
        near, far, _, _ = across(wedge, AT_MOUTH, sorted((edge, wall)))
        assert abs(wall - edge) - (far - near) <= (0.35 if roll == 0 and u is not ROUNDED else 0.43)
        _, _, top, bottom = across(wedge, AT_MOUTH, beside)
        _, _, handle_top, handle_bottom = across(lying, AT_MOUTH)
        assert min(bottom, handle_bottom) - max(top, handle_top) >= 1


@every_roll
def test_wedge_does_not_keep_the_clamp_from_closing(u, roll):
    """The estimate counts the wedge as part of the lower jaw. Without a tongue, 17 to 9 has less than 0 to spare."""
    assert spare(u, roll, Fit()) >= (0.3 if roll == 0 else 0)


@pytest.mark.parametrize("u", [BENT_MORE, BENT_DOWN], ids=lambda u: u.name)
def test_wedge_leaves_the_clamp_free_at_the_largest_clearance(u):
    assert spare(u, 0, Fit(handle_mm=0.6)) >= 0.3


@every_shape
def test_wedge_does_not_jam_when_it_was_pushed_up(u):
    """From the highest place it can sink straight down to the lower jaw, past the handle that the clamp pressed down.

    A bridge that is under the handle carries it, so that one may touch it. The prongs touch the walls, which slope
    beside a bent handle, but give way sideways: they count only as far as they are 0.15 off the walls.
    """
    off_walls = slot(u, Fit().handle_mm - 0.15) + box((HELD_MM, FAR), EVERYWHERE, EVERYWHERE)
    pocket = pocket_for(u, 0, Fit())
    wedge, parts = wedge_for(u) ^ off_walls, jaws(pocket, Fit())
    lower, upper = (part.transform(undone(pocket.to_pocket)) ^ AROUND_SLOT for part in (parts.lower, parts.upper))
    lying = lowered(wedge, lower)
    places = [lying.translate(-DOWN * d) for d in np.arange(0, 2, 0.1)]              # not out through the top
    free = [clash(place, upper) < 0.02 and clash(place, lower) < 0.05 for place in places]
    places = places[:len(free) - free[::-1].index(True)]
    handle = lowered(u.solid, lower + lying)
    assert len(places) > 2 and all(free[:len(places)])
    assert under_handle(wedge) or all(clash(place, handle) < 0.05 for place in places)


def under_handle(wedge):
    return bool(wedge.ray_cast([HELD_MM - 1, 0, 0], [HELD_MM - 1, 0, 10]))


def thick(wedge, start, end):
    """How much plastic there is on this line, which must cross one wall only; ``None`` if there is none."""
    hits = [np.array(hit.position) for hit in wedge.ray_cast(start, end)]
    assert len(hits) in (0, 2)
    return np.linalg.norm(hits[1] - hits[0]) if hits else None


@every_shape
def test_wedge_has_no_thin_wall(u):
    """Along both prongs, up their middle and across them at half height, and through the bridge at the handle."""
    wedge, walls = wedge_for(u), across(slot(u), AT_MOUTH)
    for side in (0, 1):
        high, wide = [], []
        for x in np.arange(HELD_MM - 14.95, HELD_MM):
            beside = sorted((across(u.solid, (x, x + 0.01))[side], walls[side]))
            near, far, top, bottom = across(wedge, (x, x + 0.01), beside)
            if np.isfinite(near):
                z = (top + bottom) / 2
                near, far, _, _ = across(wedge, (x, x + 0.01), beside, (z, z + 0.01))
                y = (near + far) / 2
                high, wide = [*high, thick(wedge, [x, y, -20], [x, y, 20])], [*wide, far - near]
        assert len(high) >= 5 and min(high) >= 1.19 and min(wide) >= 0.88
    bridge = [thick(wedge, [x, 0, -20], [x, 0, 20]) for x in np.arange(HELD_MM - 2.9, HELD_MM + 5.3, 0.3)]
    bridge = [wall for wall in bridge if wall is not None]
    assert len(bridge) >= 16 and min(bridge) >= 1.19


@every_roll
def test_wedge_is_clear_of_screw_3_and_the_hand_side(u, roll):
    pocket = pocket_for(u, roll, Fit())
    wedge = wedge_for(u, roll).transform(pocket.to_pocket)
    for solid in (plain_screw(), key(Fit()).translate([0, 0, HEAD_H])):
        assert wedge.min_gap(solid.transform(pocket.screw3), 5) > 1
    underside = bounds(pocket.slot ^ box((-25, 25), EVERYWHERE, EVERYWHERE))[2] - 2.2
    assert bounds(wedge)[2] > underside


@every_shape
def test_wedge_has_something_to_hold(u):
    """In front of the mouth: 5 mm along the handle, and wider than the slot, so that fingers reach both its ends."""
    front = wedge_for(u) ^ box((HELD_MM + 0.4, FAR), EVERYWHERE, EVERYWHERE)
    size, walls = bounds(front)[3:] - bounds(front)[:3], across(slot(u), AT_MOUTH)
    assert size[0] == pytest.approx(5) and size[1] > walls[1] - walls[0] + 3 and size[2] > 4


@every_shape
def test_wedge_prints_without_support(u):
    """The prongs and the front stand on the bed; only a bridge that crosses over the handle hangs, between two ends."""
    draft = draft_for(u, 0, Fit())
    assert_prints_well(draft, teeth=0, holes=0)
    solid = draft.body.transform(draft.print_pose)
    mesh, bed = to_trimesh(solid), bounds(solid)[2]
    hangs = (mesh.face_normals[:, 2] < -0.72) & (mesh.triangles_center[:, 2] > bed + 0.4)     # not the round edges
    if under_handle(draft.body):
        assert not hangs.any()
    else:
        low, high, _, _ = across(u.solid, AT_MOUTH)
        spots = mesh.triangles[hangs].reshape(-1, 3)
        assert spots[:, 0].min() > HELD_MM and np.abs(spots[:, 1]).max() < (high - low) / 2 + 0.3
    assert (solid ^ box(EVERYWHERE, EVERYWHERE, (bed, bed + 0.1))).volume() / 0.1 > 35


@pytest.mark.parametrize("u", [*SHAPES, MUCH_ROOM], ids=lambda u: u.name)
def test_both_ends_of_each_prong_stand_on_the_bed(u):
    """Within half a layer. In between the one with the bump may hang a little: the printer crosses over there."""
    wedge, (left, right, _, _) = wedge_for(u), across(u.solid, AT_MOUTH)
    for y in ((-FAR, left), (right, FAR)):
        start = bounds(wedge ^ box((0, HELD_MM), y, EVERYWHERE))[0]
        for x in (start + 0.1, start + 1.5, HELD_MM - 0.5):
            assert bounds(wedge)[5] - across(wedge, (x, x + 0.1), y)[3] < 0.1
        for up in np.arange(0.2, 2, 0.2):
            low, high, _, _ = across(wedge, (start, start + 0.1), y, bounds(wedge)[5] - (up + 0.01, up))
            assert high - low > 0.5 or not np.isfinite(low)             # wider than a printed line, or above its top


@pytest.mark.parametrize("hand", ["right", "left"])
@every_shape
def test_wedge_can_be_printed_for_both_hands(u, hand):
    assert printable(draft_for(u, 0, Fit()), Fit(), hand).is_watertight


def test_left_hand_wedge_is_cut_for_the_real_utensil():
    """Its handle keeps to one side at the mouth, and so do the prongs. The joint is at +y, and there is the bump."""
    lopsided = Utensil("lopsided", "fork", STRAIGHT.solid.translate([0, 1, 0]) + box((0, 30), (-9, 9), (-1, 1)), 170.0)
    left = mouth_wedge(lopsided.mirrored(), Fit(), 0).finished(Fit(), "left")
    room = slot(lopsided) + box((HELD_MM, FAR), EVERYWHERE, EVERYWHERE)
    assert clash(left, lopsided.solid) < 0.05 and bounds(left - room)[1] > 6 and (left - room).volume() < 5
    assert clash(left, lopsided.mirrored().solid) > 1
