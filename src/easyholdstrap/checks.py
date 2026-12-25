"""Whether a holder works at every angle its joints allow, and what of it would touch the hand.

Parts that would touch each other are refused: they could not be put together, or not be turned. Touching the hand is
only reported, for the hand is a standard one and a real one moves. The clamp is looked at open, as the bodies are, and
shut: screw 3 comes down with the upper jaw then. Lengths are in mm, angles in degrees.
"""

from __future__ import annotations

from itertools import combinations, product
from typing import TYPE_CHECKING

import manifold3d as m3

from easyholdstrap.errors import Refused
from easyholdstrap.hand import hand_model
from easyholdstrap.motion import SWINGS, TILTS, groups_in_plate, link_in_plate, pocket_in_link
from easyholdstrap.plate import hub_on_palm
from easyholdstrap.pocket import HELD_MM
from easyholdstrap.shapes import bounds, clash, undone

if TYPE_CHECKING:
    from easyholdstrap.holder import Group, Holder

_LIMIT_MM3 = 0.1                                            # less than this in common is only rounding
_PULLED_OUT = (1, 10, 25, 49)                               # places of the utensil on its way out of the pocket
_BUMP_INSIDE = 5.0                                          # the wedge's bump is at least this far inside the mouth
_LARGEST_BUMP_MM3 = 20.0                                    # in the wall; of 520 made-up wedges the largest had 14.3
_IN_THE_CLAMP = ("pocket", "wedge", "utensil")              # what screw 3 comes down with, or past, by design
_WHAT_TO_DO = "choose another roll, or use a utensil with another handle."

Things = list[tuple[str, m3.Manifold]]                      # screw 3 and its key are in it twice: clamp open and shut


def check_parts(holder: Holder) -> None:
    """Refuse a holder with parts that touch where they must not, at any angle, or with a screw that no key reaches.

    Everything is compared in the link's frame, so that only the plate has to be turned for each swing.
    """
    plate, link = _things(holder, "plate"), _things(holder, "link")
    pocket, shut = _things(holder, "pocket"), _lowered(holder)
    _compare(combinations(link, 2))
    _compare(pair for pair in combinations(pocket, 2) if {name for name, _ in pair} != {"pocket", "wedge"})
    _compare(product(shut, [thing for thing in pocket if thing[0] not in (*_IN_THE_CLAMP, "screw 3", "key 3")]))
    _check_wedge(holder)
    _check_way_out(holder)

    plates = {swing: _moved(plate, undone(link_in_plate(swing))) for swing in SWINGS}
    for swing, turned in plates.items():
        _compare(product(link, turned), f" at swing {swing}")
    for tilt in TILTS:
        tilted = _moved(pocket + shut, pocket_in_link(tilt))
        _compare(product(tilted, link), f" at tilt {tilt}")
        for swing, turned in plates.items():
            _compare(product(tilted, turned), f" at swing {swing} and tilt {tilt}")


def hand_touches(holder: Holder, swing_deg: float, tilt_deg: float) -> list[str]:
    """The names of the bodies that would touch the standard hand at these angles, with the clamp open or shut."""
    at, (hub_x, hub_y) = groups_in_plate(swing_deg, tilt_deg), hub_on_palm(holder.palm_width_mm)
    hand = hand_model(holder.palm_width_mm).translate([-hub_x, -hub_y, 0])
    lowered = dict(_lowered(holder))
    return [name for name, body in holder.bodies.items()
            if any(clash(solid.transform(at[body.moves_with]), hand) > _LIMIT_MM3
                   for solid in (body.solid, lowered.get(name)) if solid is not None)]


def _things(holder: Holder, group: Group) -> Things:
    return [(name, body.solid) for name, body in holder.bodies.items() if body.moves_with == group]


def _lowered(holder: Holder) -> Things:
    """Screw 3 and its key as far down as they come: when the clamp's two jaws meet."""
    low, high = holder.pocket.slit
    return [(name, holder.bodies[name].solid.translate([0, 0, low - high])) for name in ("screw 3", "key 3")]


def _moved(things: Things, at) -> Things:
    return [(name, solid.transform(at)) for name, solid in things]


def _compare(pairs, where: str = "") -> None:
    """Refuse the first of these pairs that touch. There is one key only, and it is made to go into a screw."""
    for (a, one), (b, other) in pairs:
        keys = [name for name in (a, b) if name.startswith("key")]
        if len(keys) == 2 or keys and {a, b} == {keys[0], keys[0].replace("key", "screw")}:
            continue
        if clash(one, other) > _LIMIT_MM3:
            raise Refused(_sentence(a, b, where))


def _sentence(a: str, b: str, where: str) -> str:
    if b.startswith("key"):
        a, b = b, a
    if a.startswith("key"):
        screw = a.replace("key", "screw")
        return f"The key cannot reach {screw}{where}, because {_the(b)} is in its way; {_WHAT_TO_DO}"
    first = _the(a)
    return f"{first[0].upper()}{first[1:]} and {_the(b)} would run into each other{where}; {_WHAT_TO_DO}"


def _the(name: str) -> str:
    return name if name.startswith("screw") else f"the {name}"


def _check_wedge(holder: Holder) -> None:
    """The wedge may press into the pocket with its bump, a spring at the joint's side, and with nothing else."""
    if "wedge" not in holder.bodies:
        return
    shared = holder.bodies["wedge"].solid ^ holder.bodies["pocket"].solid
    pieces = sorted(shared.decompose(), key=lambda piece: piece.volume())
    if pieces:
        _, _, _, last_x, last_y, _ = bounds(pieces[-1].transform(undone(holder.pocket.to_pocket)))
        if last_x <= HELD_MM - _BUMP_INSIDE and last_y < 0 and pieces[-1].volume() <= _LARGEST_BUMP_MM3:
            pieces.pop()
    if sum(piece.volume() for piece in pieces) > _LIMIT_MM3:
        raise Refused(_sentence("wedge", "pocket", ""))


def _check_way_out(holder: Holder) -> None:
    utensil, pocket = holder.bodies["utensil"].solid, holder.bodies["pocket"].solid
    if any(clash(utensil.translate([out, 0, 0]), pocket) > _LIMIT_MM3 for out in _PULLED_OUT):
        raise Refused(f"The utensil would get stuck in the pocket on its way out; {_WHAT_TO_DO}")
