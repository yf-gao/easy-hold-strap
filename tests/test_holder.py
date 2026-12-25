"""The whole holder: the hand it sits on, where its parts go, and what is said about it."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from itertools import product

import manifold3d as m3
import numpy as np
import pytest

from easyholdstrap import holder as holder_module
from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit
from easyholdstrap.hand import hand_model, strap_picture
from easyholdstrap.holder import build_holder, poses
from easyholdstrap.link import link
from easyholdstrap.motion import SWINGS, TILTS, groups_in_plate
from easyholdstrap.plate import TOP, hub_on_palm, plate, strap_slots
from easyholdstrap.pocket import build_pocket
from easyholdstrap.screws import key
from easyholdstrap.shapes import FAR, bounds, box, clash, vertices
from easyholdstrap.utensil import Utensil
from easyholdstrap.wedge import mouth_wedge
from helpers import BENT, FORK, bar, curved, drawn, holder

EVERYWHERE = (-FAR, FAR)
GROUPS = ("plate", "link", "pocket")
LOPSIDED = Utensil("lopsided", "fork", bar(10, 2.5).solid + box((0, 30), (0, 8), (-1, 1)), 170.0)
S_BENT = drawn("S-bent", {0: (17, -2.1), 15: (12, 0), 50: (12, 0.6), 70: (12, -0.9), 110: (12, -0.9)}, 2.5)
TURNED = {back: drawn(f"end turned {back:g}", {0: (14, -back), 15: (14, 0), 110: (12, 0)}, 2.5)     # toward the back
          for back in (1.3, 1.5, 1.7, 3, -3)}
UNEVEN, UNEVEN_FORK = (Utensil(f"uneven {kind}", kind, BENT.solid - box((25, FAR), (far, FAR), (-FAR, FAR))      # they
                               - box((45, FAR), (-FAR, -near), (-FAR, FAR)), 180.0)                 # need a wedge
                       for kind, near, far in (("spoon", 5.6, 4.6), ("fork", 6, 5)))
SLIM_AND_TURNED = drawn("slim and turned", {0: (15.9, -1.7), 15: (15.9, 0), 50: (9, 0), 110: (9, 0)}, 2.1)
WIDE_BETWEEN = drawn("wide between", {0: (12, 0), 25: (14, 0), 50: (12, 0), 110: (12, 0)}, 2.5)
KNOBBED = Utensil("knobbed", "spoon", TURNED[1.5].solid + box((0, 12), (0, 9), (-1.2, 0.2)), 170.0)
BENT_DOWN, SLIM, THICK_BENT = curved(17, 12, 2, -200), curved(16.2, 9.4, 2.4, -200, 1), curved(12, 12, 4, 80)
PARTS = {"plate", "link", "pocket", "utensil", "screw 1", "screw 2", "screw 3", "key 1", "key 2", "key 3"}


@pytest.mark.parametrize("palm", [60, 80, 110])
def test_the_hand_is_as_wide_as_the_palm_that_was_measured(palm):
    hand = hand_model(palm)
    without_thumb = bounds(hand ^ box((0.5 * palm, 0.51 * palm), (-0.6 * palm, FAR), EVERYWHERE))
    assert len(hand.decompose()) == 1
    assert without_thumb[4] - without_thumb[1] == pytest.approx(palm, rel=0.02)
    assert bounds(hand)[1] < -palm                                          # a right hand: the thumb is at -y


@pytest.mark.parametrize("palm, width", [(60, 25), (80, 25), (80, 15), (110, 25)])
def test_the_strap_goes_round_the_hand_and_up_through_both_slots(palm, width):
    strap, hand = strap_picture(palm, width), hand_model(palm)
    base = plate(palm, Fit(), width).plain(Fit()).translate([*hub_on_palm(palm), 0])
    first, last = bounds(strap)[[0, 3]]
    assert last - first == pytest.approx(width) and len(strap.decompose()) == 1
    assert bounds(strap)[2] < bounds(hand ^ box((first, last), EVERYWHERE, EVERYWHERE))[2]
    assert clash(strap, hand) < 0.02 * strap.volume() and clash(strap, base) < 0.01
    x, hub_y = hub_on_palm(palm)
    for y in (hub_y + slot_y for _, slot_y in strap_slots(palm)):
        in_slot = strap ^ box(EVERYWHERE, (y - 1.5, y + 1.5), (TOP - 3, FAR))
        assert in_slot.volume() == pytest.approx(width * 2 * 3) and bounds(in_slot)[5] == pytest.approx(TOP)
    assert not strap.ray_cast([x, hub_y, 40], [x, hub_y, -5])                         # open over the plate


@cache
def as_kind(u: Utensil, kind: str) -> Utensil:
    return u if u.kind == kind else replace(u, kind=kind)


def unlike(a, b):
    """How much is in one of two solids and not in the other."""
    return (a - b).volume() + (b - a).volume()


def test_swing_and_tilt_move_the_handle_as_they_are_named():
    """Swing 0 points it to the thumb's side, 90 along the fingers; tilt lifts its tip out of the palm."""
    along = {angles: poses(80, *angles)["pocket"][:, 0] for angles in ((0, 0), (90, 0), (90, 50))}
    assert along[0, 0] == pytest.approx([0, -1, 0]) and along[90, 0] == pytest.approx([1, 0, 0])
    assert along[90, 50] == pytest.approx([np.cos(np.radians(50)), 0, np.sin(np.radians(50))])


@pytest.mark.parametrize("hand", ["right", "left"])
def test_the_tines_of_a_fork_point_down_into_the_food_and_a_spoon_carries_it(hand):
    """With the palm down, that is: out of the palm is then down. The owner pokes with the fork. Both are the same
    solid here, whose tines, or bowl, bend toward the food side."""
    level = poses(80, 0, 0, hand)["pocket"]
    for kind, down in (("fork", 1), ("spoon", -1)):
        h = holder(as_kind(FORK, kind), hand)
        shown = h.shown("utensil").transform(level)
        ahead = 1 if hand == "left" else -1                                 # at swing 0 it points to the thumb's side
        tip_y = max(vertices(shown)[:, 1] * ahead)
        tip = bounds(shown ^ box(EVERYWHERE, sorted((ahead * (tip_y - 2), ahead * (tip_y + 1))), EVERYWHERE))
        neck = bounds(shown ^ box(EVERYWHERE, sorted((ahead * (tip_y - 80), ahead * (tip_y - 78))), EVERYWHERE))
        assert ((tip[2] + tip[5]) / 2 - (neck[2] + neck[5]) / 2) * down > 5, kind
        assert h.to_pocket[:, 2] == pytest.approx([0, 0, down])


@pytest.mark.parametrize("kind, up", [("spoon", 1), ("fork", -1)])
@pytest.mark.parametrize("hand, thumb", [("right", -1), ("left", 1)])
def test_the_roll_that_is_named_keeps_a_spoon_level_and_a_forks_tines_down(hand, thumb, kind, up):
    """The page, README.md and the guide name it (``WHICH_ROLL``), for it cannot be changed once a pocket is printed."""
    mirror = np.diag([1, -thumb, 1])
    food = {roll: up * mirror @ holder(as_kind(FORK, kind), hand, roll).to_pocket[:, 2] for roll in (-20, 0, 20)}

    def leans(roll: int, swing: int, sideways_deg: float) -> float:
        """How far the food side, or a fork's back, is from looking up at the best tilt.

        The palm looks down, or is turned that far sideways.
        """
        turned = np.radians(sideways_deg)
        up = np.array([0, thumb * np.sin(turned), -np.cos(turned)])
        best = max(up @ poses(80, swing, tilt, hand)["pocket"][:, :3] @ food[roll] for tilt in TILTS)
        return np.degrees(np.arccos(min(best, 1)))

    for swing in SWINGS:
        assert leans(0, swing, 0) < 1 and min(leans(-20, swing, 0), leans(20, swing, 0)) > 19
        assert leans(20, swing, 45) > leans(0, swing, 45) + 9
        if swing <= 20:                                                     # across the palm: 0 suits both ways to eat
            assert leans(0, swing, 45) < 15
        else:
            assert leans(-20, swing, 45) < leans(0, swing, 45) - 19
    assert leans(0, 0, 45) < leans(-20, 0, 45) - 15


def test_every_group_turns_about_the_middle_of_the_hub():
    """The link and the pocket share the tilt axis, along y in both, whatever the angles."""
    for palm, swing, tilt in product((60, 80, 110), (0, 40), (-20, 50)):
        at = poses(palm, swing, tilt)
        assert set(at) == set(GROUPS)
        assert all(at[group][:2, 3] == pytest.approx(hub_on_palm(palm)) for group in GROUPS)
        assert at["plate"][:, :3] == pytest.approx(np.eye(3)) and at["link"][:, 2] == pytest.approx([0, 0, 1])
        assert at["link"][:, 1] == pytest.approx(at["pocket"][:, 1])


def test_a_left_hands_poses_are_mirrored_and_turn_nothing_inside_out():
    turn_over = np.diag([1, -1, 1])
    for swing, tilt in product((0, 40, 90), (-20, 20, 50)):
        right, left = poses(80, swing, tilt), poses(80, swing, tilt, "left")
        for group in GROUPS:
            assert np.linalg.det(left[group][:, :3]) == pytest.approx(1)
            point = np.array([10, 5, 3])
            assert left[group] @ [*(turn_over @ point), 1] == pytest.approx(turn_over @ right[group] @ [*point, 1])


@pytest.mark.parametrize("u", [FORK, bar(20, 5), bar(12, 1), BENT], ids=lambda u: u.name)
def test_holders_build_and_stay_low(u):
    h = holder(u)
    assert set(h.bodies) == PARTS | ({"wedge"} if u is BENT else set())
    assert set(h.drafts) == set(h.bodies) & {"plate", "link", "pocket", "wedge"}
    assert h.handle_height_mm <= 40 and h.highest_mm <= 50 and not any("mm off the skin" in note for note in h.notes)


def test_example_fork_heights():
    assert holder().handle_height_mm == pytest.approx(36.7, abs=0.5)
    assert holder().highest_mm == pytest.approx(45.7, abs=0.5)


@pytest.mark.parametrize("u, roll, palm, top", [
    (S_BENT, 30, 80, "wedge"), (FORK, 0, 60, "screw 3"), (FORK, 0, 110, "screw 3")], ids=lambda value: str(value)[:3])
def test_heights_are_those_of_the_placed_parts(u, roll, palm, top):
    """Against the hand itself: nothing but keys and the utensil is higher, and the handle's middle is that high.

    With the first handle and roll the wedge's bridge is the highest, 0.4 above the pocket.
    """
    h, at = holder(u, roll=roll, palm=palm), poses(palm, 0, 0)
    placed = {name: bounds(body.solid.transform(at[body.moves_with])) for name, body in h.bodies.items()}
    hub = [*hub_on_palm(palm), 0]
    skin = bounds(hand_model(palm) ^ box((-0.1, 0.1), (-0.1, 0.1), EVERYWHERE).translate(hub))[5]
    parts = {name: box[5] for name, box in placed.items() if name != "utensil" and not name.startswith("key")}
    assert max(parts, key=parts.get) == top and parts[top] - skin == pytest.approx(h.highest_mm, abs=0.05)
    held = h.bodies["utensil"].solid.transform(at["pocket"]) ^ box(EVERYWHERE, (-25, 25), EVERYWHERE).translate(hub)
    assert (bounds(held)[2] + bounds(held)[5]) / 2 - skin == pytest.approx(h.handle_height_mm, abs=0.3)


def test_every_part_is_made_for_what_was_asked():
    """The palm, the roll, the strap and all clearances: none of them is the usual one here."""
    fit = Fit(thread_mm=0.5, teeth_mm=0.4, key_mm=0.8, handle_mm=0.4)
    h = build_holder(BENT, hand="right", palm_width_mm=100, roll_deg=10, strap_mm=15, fit=fit)
    asked = {"plate": plate(100, fit, 15), "link": link(fit), "pocket": build_pocket(BENT, 10, fit).draft,
             "wedge": mouth_wedge(BENT, fit, 10)}
    assert set(h.drafts) == set(asked) and h.fit == fit and h.strap_mm == 15
    for name, draft in asked.items():
        assert unlike(h.drafts[name].body, draft.body) < 1e-3, name
        if name != "wedge":
            assert unlike(h.bodies[name].solid, draft.plain(fit)) < 1e-3, name
    assert all(h.bodies[f"key {n}"].solid.volume() == pytest.approx(key(fit).volume(), rel=1e-6) for n in (1, 2, 3))


def test_parts_meet_where_they_are_screwed_together():
    """Each head rests on its part, and the utensil's end is in the pocket against the closed end."""
    bodies = {name: body.solid for name, body in holder().bodies.items()}
    for screw, part in (("screw 1", "link"), ("screw 2", "pocket"), ("screw 3", "pocket")):
        assert clash(bodies[screw], bodies[part]) < 0.01 and bodies[screw].min_gap(bodies[part], 1) < 1e-3
        assert clash(bodies[screw.replace("screw", "key")], bodies[screw]) < 0.01
        assert bodies[screw.replace("screw", "key")].min_gap(bodies[screw], 1) < 1e-3
    assert bounds(bodies["utensil"])[0] == pytest.approx(-25) and bodies["utensil"].min_gap(bodies["pocket"], 1) < 0.51


@pytest.mark.parametrize("palm", [60, 110])
def test_what_turns_above_the_plate_keeps_off_it(palm):
    """By 0.7 at every angle. A disc that scraped there could keep the first joint's teeth from closing.

    One of the discs is printed on support, so its lowest side may be rough. Screw 1 belongs to that joint.
    """
    h = holder(BENT, palm=palm)
    flat = h.bodies["plate"].solid.trim_by_plane((0, 0, -1), -TOP)
    above = {name: body for name, body in h.bodies.items() if name not in ("plate", "screw 1")}
    for swing, tilt in product(SWINGS, TILTS):
        at = groups_in_plate(swing, tilt)
        close = {name: gap for name, body in above.items()
                 if (gap := flat.min_gap(body.solid.transform(at[body.moves_with]), 1)) < 0.7}
        assert not close, (swing, tilt)


def places_for_the_strap(palm, strap_mm):
    """Seen from above, in the plate frame: each slot with the strip outside it, the thumb's first.

    They are measured on the plate. The strap comes up through the slot and is folded outward over the strip.
    """
    outline, *slots = sorted(plate(palm, Fit(), strap_mm).body.slice(6).to_polygons(), key=np.ptp, reverse=True)
    thumbs, littles = sorted(slots, key=lambda slot: slot[:, 1].mean())
    first, last = thumbs[:, 0].min(), thumbs[:, 0].max()
    return [m3.CrossSection.square((last - first, high - low)).translate((first, low)) for low, high in (
        (outline[:, 1].min(), thumbs[:, 1].max()), (littles[:, 1].min(), outline[:, 1].max()))]


@pytest.fixture(scope="module", params=[FORK, BENT], ids=lambda u: u.name)
def turning(request):
    return all_that_turns(holder(request.param))


def all_that_turns(h):
    """Everything that turns with a joint, wherever it comes, with the clamp open and shut, in the plate frame."""
    low, high = h.pocket.slit
    solids = [(body.solid, body.moves_with) for name, body in h.bodies.items() if name != "plate"]
    solids += [(h.bodies[name].solid.translate([0, 0, low - high]), "pocket") for name in ("screw 3", "key 3")]
    return [solid.transform(groups_in_plate(swing, tilt)[group]) for solid, group in solids
            for swing, tilt in product(SWINGS, TILTS if group == "pocket" else TILTS[:1])]


def seen_from_above(solids):
    return m3.CrossSection.batch_boolean([solid.project() for solid in solids if not solid.is_empty()], m3.OpType.Add)


def test_the_strap_has_room_beside_the_second_joint(turning):
    """At every angle 2.5 over the slot on the thumb's side and over the strip where the strap is folded onto itself.

    A strap is up to 2.5 thick, and one that is squeezed under a disc there would lift the link out of the teeth. Where
    the plate is too short for that, the swing axis is off its middle, by no more than half a millimetre too much.
    """
    low = seen_from_above([solid.trim_by_plane((0, 0, -1), -(TOP + 2.5)) for solid in turning])
    for palm, strap_mm in product(range(60, 111, 5), (15, 25)):
        thumbs, _ = places_for_the_strap(palm, strap_mm)
        assert (thumbs ^ low).area() < 1e-6, (palm, strap_mm)
        _, off_middle = hub_on_palm(palm)
        assert off_middle == 0 or off_middle > 0 and (thumbs.translate((0, 0.5)) ^ low).area() > 0.01, (palm, strap_mm)


@pytest.mark.parametrize("teeth, thick", [(0.35, 2.5), (0.5, 2.0)])
def test_more_clearance_at_the_teeth_leaves_room_for_the_strap_that_the_readme_names(teeth, thick):
    h = build_holder(FORK, hand="right", palm_width_mm=80, fit=Fit(teeth_mm=teeth))
    low = seen_from_above([solid.trim_by_plane((0, 0, -1), -(TOP + thick)) for solid in all_that_turns(h)])
    assert (places_for_the_strap(80, 25)[0] ^ low).area() < 1e-6


def test_nothing_ever_comes_over_the_slot_on_the_little_fingers_side(turning):
    """Not at any height, so the strap can be pulled up there and folded outward whatever the angles are."""
    above = seen_from_above(turning)
    for palm, strap_mm in product((60, 80, 110), (15, 25)):
        assert (places_for_the_strap(palm, strap_mm)[1] ^ above).area() < 1e-6, (palm, strap_mm)


def test_a_holder_with_parts_that_meet_is_refused(monkeypatch):
    """Here screw 1 would be put as deep into the link as if that had no foot."""
    monkeypatch.setattr(holder_module, "FOOT_THICK", 0.0)
    with pytest.raises(Refused, match="link and screw 1 would run into each other"):
        build_holder(FORK, hand="right", palm_width_mm=80, fit=Fit())


@pytest.mark.parametrize("u", [FORK, BENT], ids=lambda u: u.name)
def test_left_is_the_mirror_of_right(u):
    right, left = holder(u), holder(u, "left")
    at, mirrored = poses(80, 40, 20), poses(80, 40, 20, "left")
    assert set(right.bodies) == set(left.bodies)
    for name, body in left.bodies.items():
        here = bounds(left.shown(name).transform(mirrored[body.moves_with]))
        there = bounds(right.shown(name).transform(at[body.moves_with]))
        assert here == pytest.approx(there[[0, 4, 2, 3, 1, 5]] * [1, -1, 1, 1, -1, 1], abs=0.02), name


def mirrored_move(into):
    """For a real utensil, or a wedge as printed: what ``into`` does to their mirror images."""
    other = np.diag([1, -1, 1])
    return np.column_stack([other @ into[:, :3] @ other, other @ into[:, 3]])


@pytest.mark.parametrize("kind", ["fork", "spoon"])
def test_a_left_hands_pocket_holds_the_real_utensil(kind):
    """Not its mirror image. This one has a knob on one side; it is only turned and moved to where it is shown."""
    u = as_kind(LOPSIDED, kind)
    h = holder(u, "left")
    real = u.solid.transform(mirrored_move(h.to_pocket))
    assert h.utensil is u and clash(real, h.shown("pocket")) < 0.01
    assert clash(real, h.shown("utensil")) == pytest.approx(u.solid.volume(), rel=1e-4)


@pytest.mark.parametrize("u", [UNEVEN, UNEVEN_FORK], ids=lambda u: u.kind)
def test_a_left_hands_wedge_fits_the_real_utensil(u):
    """Both as they are printed. This handle is cut away more on one side, and the right hand's wedge would not fit."""
    h, right = holder(u, "left"), holder(u)
    real = u.solid.transform(mirrored_move(h.to_pocket))
    printed, other = (one.drafts["wedge"].finished(Fit(), "left").transform(mirrored_move(h.pocket.to_pocket))
                      for one in (h, right))
    assert clash(printed, real) < 0.01 and clash(printed, h.drafts["pocket"].finished(Fit(), "left")) > 1     # its bump
    assert clash(other, real) > 1


def test_a_plain_handle_needs_no_notes():
    assert holder().notes == () and holder(hand="left").notes == ()


@pytest.mark.parametrize("u, roll, heights", [
    (BENT, -30, "41.1 53.8 37.3 46.8"), (bar(20, 5), 15, "40.6 48.2 38.1 48.3"),
    (THICK_BENT, -5, "40.0 52.1 39.5 51.2")], ids=["both", "handle", "highest"])
def test_too_tall_is_a_note_not_a_refusal(u, roll, heights):
    """One height over its limit is enough. Roll 0 is named with what it gives, though that may still be over."""
    note = holder(u, roll=roll).notes[0]
    here, top, flat, flat_top = heights.split()
    assert f"the handle is {here} mm off the skin and the highest part {top} mm" in note
    assert "at most 40 mm and 50 mm" in note and f"At roll 0 it is lower: {flat} mm and {flat_top} mm." in note


@pytest.mark.parametrize("roll", [0, -20])
def test_roll_0_is_not_named_where_it_makes_nothing_lower(roll):
    """At -20 this holder's highest part is at 49.8, and at 0 it is at 51.2, though the handle would be lower."""
    (note,) = holder(THICK_BENT, roll=roll).notes
    assert "is tall" in note and "At roll 0 it" not in note and "At roll 0 a utensil with a straight handle" in note


def test_a_height_that_is_shown_as_the_limit_is_not_over_it():
    h = holder(bar(12, 1), roll=-30, palm=70)
    assert 50 < h.highest_mm < 50.05 and h.notes == ()


def test_a_wedge_comes_with_a_warning():
    (note,) = holder(BENT).notes
    assert "small loose part" in note and "before each meal" in note
    assert all(word in note for word in ("handle", "roll", "clearances"))


def test_the_wedge_can_make_the_clamp_hold():
    """Without it this handle would leave only 0.1 to spare."""
    (note,) = holder(curved(17, 9, 2, 120)).notes
    assert "wedge" in note


@pytest.mark.parametrize("u, roll, tip, room", [(BENT_DOWN, 30, 11, 2.6), (SLIM, 15, 14, 3.3)], ids=["tall", "low"])
def test_room_beside_the_handle_that_a_wedge_fills_at_roll_0_is_told(u, roll, tip, room):
    """The tips were measured to move by about 10 and 11 mm each way."""
    note = holder(u, roll=roll).notes[-1]
    assert f"up to about {tip} mm to each side if screw 3 is not tight" in note and f"{room} mm of room" in note
    assert "At roll 0 a wedge fits." in note and "wedge" in holder(u).drafts


@pytest.mark.parametrize("u, hand, roll, tip, room", [
    (LOPSIDED, "left", 0, 14, 3.5), (LOPSIDED, "right", 30, 14, 3.5), (curved(14, 12, 2, 300), "right", 0, 7, 1.3)])
def test_room_beside_the_handle_that_no_wedge_fills_is_told(u, hand, roll, tip, room):
    """The first has it on one side only, so no roll helps, and the other one too little for a wedge."""
    note = holder(u, hand, roll).notes[-1]
    assert f"up to about {tip} mm to each side" in note and f"{room} mm of room" in note and "no wedge fits" in note
    assert "At roll 0" not in note and "nowhere wider in the pocket than where it leaves it" in note


def test_a_handle_that_is_as_wide_at_both_ends_but_wider_between_has_that_room_too():
    """So the sentence must not say that a handle which is as wide where it leaves the pocket as at its end is fine."""
    (note,) = holder(WIDE_BETWEEN).notes
    assert "mm of room beside the handle" in note and "nowhere wider in the pocket than where it leaves it" in note


def test_the_two_notes_about_a_loose_utensil_do_not_contradict_each_other():
    """Screw 3 may be tight and the utensil loose all the same: then the tip moves whether it is tight or not."""
    _, room, grip = holder(SLIM_AND_TURNED, roll=20).notes
    assert "may be fully closed before it holds this handle" in grip
    assert "to each side: there is 3.9 mm of room" in room and "if screw 3" not in room


@pytest.mark.parametrize("back, clearance", [(1.3, "0.3"), (1.5, "0.3"), (1.7, "0.2"), (3, None)])
def test_a_clamp_that_may_not_hold_the_handle_is_told(back, clearance):
    """It is told with less than 0.3 to spare: the first has 0.2. The largest clearance that is enough is named."""
    (note,) = holder(TURNED[back]).notes
    assert "may be fully closed before it holds this handle" in note and "roll" not in note
    assert "bent toward the utensil's back, the side away from the food" in note
    assert (f'type "uv run easyholdstrap fit --handle {clearance}"' in note) if clearance else ("--handle" not in note)
    assert ("straight over the last 50 mm" in note) == (clearance is None)


def test_an_end_that_is_bent_toward_the_food_is_held():
    assert holder(TURNED[-3]).notes == ()


def test_for_a_fork_it_is_the_other_way_about():
    """It lies in the pocket turned over. Many forks have an end that is bent toward the back: that is held."""
    assert holder(as_kind(TURNED[1.7], "fork")).notes == ()
    (note,) = holder(as_kind(TURNED[-3], "fork")).notes
    assert "may be fully closed before it holds this handle" in note
    assert "bent toward the fork's hollow side, the one toward which its tines bend" in note and "back" not in note


def test_only_a_smaller_clearance_than_the_one_in_use_is_named(monkeypatch):
    (note,) = build_holder(TURNED[1.7], hand="right", palm_width_mm=80, fit=Fit(handle_mm=0.3)).notes
    assert '--handle 0.2"' in note
    monkeypatch.setattr(holder_module, "to_spare", lambda _, __, fit, ___: float(fit.handle_mm > 0.25))
    (note,) = build_holder(FORK, hand="right", palm_width_mm=80, fit=Fit(handle_mm=0.2)).notes
    assert "may be fully closed" in note and "--handle" not in note


def test_a_left_hand_is_told_the_same():
    """Of this handle's mirror image, that is. The knob on one side would not go into the other hand's pocket."""
    left, right = holder(KNOBBED, "left").notes, holder(KNOBBED.mirrored()).notes
    assert left == right and '--handle 0.3"' in left[-1]


def test_a_wedge_does_not_hide_that_the_clamp_may_not_hold():
    _, wedge, grip = holder(S_BENT, roll=30).notes
    assert "wedge" in wedge and "may be fully closed" in grip and "--handle" not in grip


def test_no_answer_from_the_estimate_counts_as_not_held(monkeypatch):
    monkeypatch.setattr(holder_module, "to_spare", lambda *_: None)
    (note,) = build_holder(FORK, hand="right", palm_width_mm=80, fit=Fit()).notes
    assert "may be fully closed" in note and "--handle" not in note


def test_a_smaller_clearance_that_the_pocket_refuses_is_not_named(monkeypatch):
    """Some handles leave too thin a wall then. The holder that was asked for is made all the same."""
    built = build_pocket

    def refuses(utensil, roll, fit):
        if fit.handle_mm < 0.5:
            raise Refused("too thin")
        return built(utensil, roll, fit)

    monkeypatch.setattr(holder_module, "build_pocket", refuses)
    (note,) = build_holder(TURNED[1.5], hand="right", palm_width_mm=80, fit=Fit()).notes
    assert "may be fully closed" in note and "--handle" not in note
