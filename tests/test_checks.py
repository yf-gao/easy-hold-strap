"""The checks of a whole holder: each is tried on a good holder with something added that it must find."""

from __future__ import annotations

from dataclasses import replace

import pytest

from easyholdstrap.checks import check_parts, hand_touches
from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit
from easyholdstrap.hand import hand_model
from easyholdstrap.holder import Body, poses
from easyholdstrap.motion import SWINGS, groups_in_plate, link_in_plate, pocket_in_link
from easyholdstrap.plate import plate
from easyholdstrap.shapes import bounds, box, clash
from helpers import BENT, curved, holder


def with_added(h, name, lump):
    """``h`` with ``lump`` added to one of its bodies, in the frame of that body's group."""
    body = h.bodies[name]
    return replace(h, bodies=h.bodies | {name: Body((body.solid + lump).as_original(), body.moves_with)})


def refusal(h):
    with pytest.raises(Refused) as refused:
        check_parts(h)
    return str(refused.value)


@pytest.mark.parametrize("palm", range(65, 101, 5))
def test_plate_clears_the_hand(palm):
    """The palm changes the plate and nothing else of the holder."""
    of_this_size = Body(plate(palm, Fit()).plain(Fit()), "plate")
    h = replace(holder(), palm_width_mm=palm, bodies=holder().bodies | {"plate": of_this_size})
    assert "plate" not in hand_touches(h, 0, 0)


def test_hand_contact_is_reported():
    assert "utensil" in hand_touches(holder(), 90, -20) and hand_touches(holder(), 30, 10) == []
    assert "key 2" in hand_touches(holder(), 90, 0)


@pytest.mark.parametrize("palm", [60, 110])
def test_the_hand_is_as_large_and_lies_where_the_palm_says(palm):
    """The plate sits elsewhere on another palm, so other parts touch it at the same angles."""
    h, found = replace(holder(), palm_width_mm=palm), []
    for angles in ((20, -10), (80, 0), (90, -20), (90, -10), (90, 10)):
        at = poses(palm, *angles)
        found.append([name for name, body in h.bodies.items()
                      if clash(body.solid.transform(at[body.moves_with]), hand_model(palm)) > 0.1])
        assert hand_touches(h, *angles) == found[-1]
    touched = [names == ["utensil"] for names in found]
    assert touched == {60: [False, False, True, True, False], 110: [True, True, False, True, True]}[palm]


def test_a_left_hand_is_touched_by_the_same_parts():
    for angles in ((90, -20), (90, 0), (0, -20), (30, 10)):
        assert hand_touches(holder(hand="left"), *angles) == hand_touches(holder(), *angles)


def test_a_clash_is_refused():
    """The closed end of the pocket comes down there when the utensil's tip is lifted by 30 degrees, not by 20."""
    lump = box((-30, -20), (-40, -30), (10, 20))
    met = [clash(holder().bodies["pocket"].solid.transform(pocket_in_link(tilt)), lump) > 0.1 for tilt in (20, 30)]
    text = refusal(with_added(holder(), "link", lump))
    assert met == [False, True] and "pocket" in text and "link" in text and "at tilt 30;" in text


@pytest.mark.parametrize("lump, part, first", [
    (box((-5, 5), (-45, -35), (30, 40)), "pocket", 40), (box((60, 70), (-35, -25), (5, 20)), "utensil", 90)])
def test_a_clash_with_the_plate_names_both_angles(lump, part, first):
    """The part comes by there on the handle's way from the thumb's side to the fingers, not before swing ``first``."""
    met = [clash(holder().bodies[part].solid.transform(groups_in_plate(swing, -20)["pocket"]), lump) > 0.1
           for swing in (first - 10, first)]
    text = refusal(with_added(holder(), "plate", lump))
    assert met == [False, True] and f"The {part} and the plate" in text and f"at swing {first} and tilt -20;" in text


def test_the_link_is_compared_with_the_plate_at_every_swing():
    """Its lug comes by there; the tilt does not matter to it."""
    lump, link = box((-5, 5), (-22, -16), (25, 30)), holder().bodies["link"].solid
    met = [clash(link.transform(link_in_plate(swing)), lump) > 0.1 for swing in SWINGS]
    first = SWINGS[met.index(True)]
    text = refusal(with_added(holder(), "plate", lump))
    assert first > 0 and "The link and the plate" in text and f"at swing {first};" in text


def test_a_clash_that_no_angle_changes_is_refused():
    text = refusal(with_added(holder(), "pocket", box((30, 40), (-45, -25), (5, 25))))
    assert "pocket" in text and "utensil" in text and "tilt" not in text


@pytest.mark.parametrize("number, part", [(1, "link"), (3, "pocket")])
def test_a_blocked_key_is_refused(number, part):
    x, y, _, _, _, head = bounds(holder().bodies[f"screw {number}"].solid)
    over = box((x, x + 10), (y, y + 10), (head + 5, head + 15))
    text = refusal(with_added(holder(), part, over))
    assert f"The key cannot reach screw {number}, because the {part} is in its way" in text


def test_a_key_that_is_only_blocked_when_the_clamp_is_shut_is_refused():
    """Screw 3 has come down with the upper jaw then, and the key's grip with it."""
    grip = bounds(holder().bodies["key 3"].solid)
    under = box((grip[3] - 5, grip[3] + 5), (-50, -40), (grip[5] - 15, grip[5] - 12.5))
    assert "The key cannot reach screw 3" in refusal(with_added(holder(), "screw 2", under))


def test_screw_3_must_also_have_room_when_the_clamp_is_shut():
    """Its tip comes out of the lower jaw then, 4 mm lower than it is drawn."""
    x, y, tip = bounds(holder().bodies["screw 3"].solid)[:3] + (8, 8, 0)
    lump = box((x - 5, x + 5), (y - 5, y + 5), (tip - 6, tip - 2)).transform(pocket_in_link(-20))
    text = refusal(with_added(holder(), "link", lump))
    assert "Screw 3" in text and "the link" in text and "at tilt -20;" in text


def test_a_utensil_that_is_stuck_is_refused():
    """The lump at the pocket's mouth is beside this handle where it is slim, but its wide end cannot pass."""
    h = holder(BENT)
    slim = bounds(h.bodies["utensil"].solid ^ box((24, 25), (-99, 99), (-99, 99)))
    loose = replace(h, bodies={name: body for name, body in h.bodies.items() if name != "wedge"})
    check_parts(loose)
    lump = box((24, 25), (slim[1] - 2, slim[1] - 0.5), (slim[2], slim[5]))
    assert "stuck" in refusal(with_added(loose, "pocket", lump))


def test_the_wedge_may_only_press_with_its_bump():
    """More of it in the pocket's plastic is refused, at the mouth, or beside the other prong as deep as the bump."""
    wedge = bounds(holder(BENT).bodies["wedge"].solid)
    for x, y in ((22, wedge[4] - 3), (15, wedge[1])):
        lump = box((x, x + 1), (y, y + 3), (wedge[2] + 2, wedge[2] + 4))
        assert "The wedge and the pocket" in refusal(with_added(holder(BENT), "wedge", lump))


@pytest.mark.parametrize("x, side", [(22, "joint"), (12, "clamp")])
def test_only_a_bump_in_its_own_place_may_press(x, side):
    """The same plastic too near the mouth, or beside the prong on the clamp's side, is refused, though it is alone."""
    h = holder(BENT)
    front = h.bodies["wedge"].solid.trim_by_plane((1, 0, 0), 25.2)
    low, high = bounds(h.pocket.slot ^ box((x, x + 1), (-99, 99), (-99, 99)))[[1, 4]]
    y, floor = high if side == "joint" else low, h.pocket.slit[0]
    lump = box((x, x + 1), (y - 1, y + 1), (floor - 2, floor + 2))
    assert clash(lump, h.bodies["pocket"].solid) > 1
    alone = Body((front + lump).as_original(), "pocket")
    assert "The wedge and the pocket" in refusal(replace(h, bodies=h.bodies | {"wedge": alone}))


def test_a_bump_that_goes_too_far_into_the_wall_is_refused():
    """The same bump, but through all of the wall, which is 2.5 thick; one of the largest that are made is let pass."""
    def bump(h):
        return max((h.bodies["wedge"].solid ^ h.bodies["pocket"].solid).decompose(), key=lambda piece: piece.volume())

    assert bump(holder(curved(19.9, 14.8, 4, 80), roll=-10)).volume() == pytest.approx(14.3, abs=0.5)
    x, y, z, end_x, end_y, end_z = bounds(bump(holder(BENT)))
    deeper = with_added(holder(BENT), "wedge", box((x, end_x), (y, end_y + 4), (z, end_z)))
    assert 30 < bump(deeper).volume() < 50 and "The wedge and the pocket" in refusal(deeper)


def test_the_wedge_is_compared_with_the_other_parts_too():
    """Some wedges reach below the pocket. At tilt -20 this one's front comes down onto the lump, before the pocket."""
    x, _, z = bounds(holder(BENT).bodies["wedge"].solid)[[3, 1, 2]]
    y = bounds(holder(BENT).bodies["wedge"].solid)[[1, 4]].mean()
    lump = box((x - 3, x), (y - 3, y + 3), (z - 1, z + 1)).transform(pocket_in_link(-20))
    text = refusal(with_added(holder(BENT), "link", lump))
    assert "The wedge and the link" in text and "at tilt -20;" in text


def test_the_hand_is_checked_with_the_clamp_shut_too():
    """Here the clamp would close by 30 mm, so that screw 3 comes down as far as the skin."""
    h = holder()
    low, high = h.pocket.slit
    assert "screw 3" not in hand_touches(h, 40, -20)
    assert "screw 3" in hand_touches(replace(h, pocket=replace(h.pocket, slit=(low - 26, high))), 40, -20)
