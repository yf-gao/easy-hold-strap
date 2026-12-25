"""The sides and directions that README.txt names, looked up on the parts, the plate's scale and the standard hand."""

from __future__ import annotations

import numpy as np
import pytest

from easyholdstrap.hand import hand_model
from easyholdstrap.holder import poses
from easyholdstrap.motion import link_in_plate, pocket_in_link
from easyholdstrap.output import write_holder, write_pocket
from easyholdstrap.screws import PITCH
from easyholdstrap.shapes import bounds, clash, vertices
from helpers import BENT, FORK, holder
from test_output import told, written

both_hands = pytest.mark.parametrize("hand", ["right", "left"])


def sides(hand):
    """Which way the fingers and the thumb of this hand are, in the hand frame.

    The fingertips are its highest points. The thumb stands out, so the hand reaches further on its side.
    """
    points = vertices(hand_model(80)) * (1, 1 if hand == "right" else -1, 1)
    fingertip, furthest = points[points[:, 2].argmax()], points[np.abs(points[:, 1]).argmax()]
    return np.array([np.sign(fingertip[0]), 0, 0]), np.array([0, np.sign(furthest[1]), 0])


def tip(h, swing, tilt):
    """From the second joint to the tip of the fork, in the hand frame."""
    at = poses(h.palm_width_mm, swing, tilt, h.hand)["pocket"]
    points = vertices(h.shown("utensil").transform(at)) - at[:, 3]
    return points[np.linalg.norm(points, axis=1).argmax()]


@both_hands
def test_swing_and_tilt_point_the_handle_where_the_readme_says(hand):
    h, (fingers, thumb) = holder(hand=hand), sides(hand)
    assert tip(h, 0, 0) @ thumb > 150 and tip(h, 90, 0) @ fingers > 150
    level, high, low = (tip(h, 90, tilt)[2] for tilt in (0, 50, -20))
    assert high > level + 100 and low < level - 40
    for write in (write_holder, write_pocket):
        text = told(written(write, h))
        assert "Swing is where the handle points: 0 to the thumb's side, 90 along the fingers." in text
        assert "how far the tip is lifted off the palm: 0 is level, 50 is high, -20 is down toward the palm." in text


def test_one_turn_frees_the_teeth_and_each_joint_opens_its_own_way():
    """The link is lifted, but the pocket's teeth stand upright: it is pulled off to the side and does not drop back."""
    h = holder()
    base, link, pocket = (h.bodies[name].solid for name in ("plate", "link", "pocket"))
    for out, enough in ((PITCH, True), (0.9, False)):                               # with the crests on the crests
        lifted = clash(base, link.transform(link_in_plate(45)).translate([0, 0, out]))
        aside = clash(link, pocket.transform(pocket_in_link(15)).translate([0, -out, 0]))
        assert (lifted < 1e-3, aside < 1e-3) == (enough, enough)
    text = told(written(write_holder, h))
    for words in ("Take the holder off", "or let someone help", "put it on, try it without food, and repeat",
                  "loosen screw 1 by one turn, lift the link off the teeth, turn it and let it drop back",
                  "loosen screw 2 by one turn, pull the pocket sideways off the teeth, turn it, push it back into them "
                  "and keep it pushed while you tighten", "only when the part no longer turns by hand"):
        assert words in text, words


@both_hands
def test_the_plates_scale_lies_on_the_hand_as_the_readme_says(hand):
    h, (fingers, thumb) = holder(hand=hand), sides(hand)
    from_hub = {mark.text: mark.at[:, 3] for mark in h.drafts["plate"].placed(hand).marks if mark.text}
    assert from_hub["0"] @ fingers > 14 and from_hub["90"] @ -thumb > 14
    assert "the 0 of its scale toward the fingers and the 90 toward the little finger" in told(written(write_holder, h))


@both_hands
@pytest.mark.parametrize("palm", [60, 80, 110])
def test_the_strap_begins_at_the_slot_on_the_thumbs_side(hand, palm):
    """It goes on from there between the thumb and the index finger. With the other slot first that cannot be done."""
    h, (_, thumb) = holder(hand=hand, palm=palm), sides(hand)
    base = h.drafts["plate"].placed(hand)
    (ninety,) = (mark.at[:2, 3] for mark in base.marks if mark.text == "90")
    _, *slots = sorted(base.body.project().to_polygons(), key=lambda outline: np.ptp(outline[:, 0]), reverse=True)
    near, far = sorted(slots, key=lambda slot: np.linalg.norm(slot.mean(axis=0) - ninety))
    assert (near @ -thumb[:2] > 15).all() and (far @ thumb[:2] > 20).all()
    text = told(written(write_holder, h))
    steps = [text.index(words) for words in (
        "the slot on the thumb's side, the one farther from the 90 on the plate",
        "fold it outward over the end of the plate", "Screw 1: lay the link", "between the thumb and the index finger",
        "through the other slot", "Fold this end outward too")]
    assert steps == sorted(steps)


@both_hands
@pytest.mark.parametrize("roll", [0, -30, 30])
@pytest.mark.parametrize("u, plate_side, says", [
    (BENT, 1, "food side toward the plate, not toward the thin gap. The food side is the hollow one, from which you "
              "eat."),
    (FORK, -1, "The fork's hollow side, the one toward which the tines bend, goes toward the thin gap, not toward the "
               "plate.")],
    ids=["spoon", "fork"])
def test_the_side_that_is_named_goes_away_from_the_thin_gap(hand, roll, u, plate_side, says):
    """From the middle of the handle there is a wall toward the plate, and only the gap on the other side."""
    h, turn_over = holder(u, hand, roll), np.array([1, 1 if hand == "right" else -1, 1])
    part, tie = h.drafts["pocket"].placed(hand).body, bounds(h.drafts["pocket"].ties[0])
    middle = h.to_pocket @ [0, 0, 0, 1]
    middle[0] = (tie[0] + tie[3]) / 2                                               # where the gap is, along the handle
    down = plate_side * h.to_pocket[:, 2]                                           # a utensil's z is its food side
    meets = {way: len(part.ray_cast(middle * turn_over, (middle + way * 8 * down) * turn_over)) for way in (1, -1)}
    assert meets[1] and not meets[-1]
    assert down[2] < -0.8                                                           # at tilt 0: toward the plate
    if not roll:
        for write in (write_holder, write_pocket):
            assert says in told(written(write, h))
