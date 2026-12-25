"""The whole holder for one utensil and one hand: all its parts, where they go, and what the user has to know about it.

Everything is built for a right hand. A left hand's holder is the mirror image of the right one that is built for the
utensil's mirror image, so its pocket fits the real utensil. Lengths are in mm, angles in degrees.

A pocket, its wedge and its clamp are made for a utensil as it lies in there, with +z toward the plate at roll 0. For a
spoon that is its food side. A fork is turned over first (see ``Utensil.pokes``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil
from typing import Literal

import manifold3d as m3
import numpy as np

from easyholdstrap.checks import check_parts
from easyholdstrap.errors import Refused
from easyholdstrap.fit import RANGES_MM, Fit
from easyholdstrap.grip import to_spare
from easyholdstrap.hand import hand_model
from easyholdstrap.joint import HEAD_H, gap
from easyholdstrap.link import FOOT_THICK, LUG, link
from easyholdstrap.motion import TILT_Z, groups_in_plate
from easyholdstrap.parts import Draft, Side
from easyholdstrap.plate import HUB_TOP, hub_on_palm, plate
from easyholdstrap.pocket import HELD_MM, LUG_THICK, Pocket, build_pocket
from easyholdstrap.screws import key, plain_screw
from easyholdstrap.shapes import FAR, bounds, box, frame, then
from easyholdstrap.utensil import Utensil
from easyholdstrap.wedge import mouth_room, mouth_wedge

Group = Literal["plate", "link", "pocket"]

_OTHER_HAND, _TURNED_OVER = np.diag([1.0, -1.0, 1.0]), np.diag([1.0, -1.0, -1.0])
_EVERYWHERE = (-FAR, FAR)
HANDLE_LIMIT, HIGHEST_LIMIT = 40.0, 50.0                  # off the skin
_ROOM_LIMIT = 1.0                                           # beside the handle at the mouth, without a wedge
_LEAST_TO_SPARE = 0.3                                       # the estimate leaves out bending, which needs more travel
_TIGHTER = (0.3, RANGES_MM["handle_mm"][0])                 # clearances round the handle that may help the clamp
_WEDGE_NOTE = (
    "This handle needs the wedge, a small loose part that must not end up in the food: before each meal, check that it "
    "sits firmly. It fits only this handle, this roll and these clearances; if you change one of them, print a new "
    "wedge.")


@dataclass(frozen=True, eq=False)
class Body:
    solid: m3.Manifold              # right hand, smooth holes, in its group's frame; the clamp is open
    moves_with: Group


@dataclass(frozen=True, eq=False)
class Holder:
    utensil: Utensil
    hand: Side
    palm_width_mm: float
    roll_deg: float
    strap_mm: float
    fit: Fit
    drafts: dict[str, Draft]        # plate, link, pocket and, if needed, wedge
    pocket: Pocket                  # as built for a right hand: where its clamp and the utensil are
    bodies: dict[str, Body]         # plate, link, pocket, wedge, utensil, screw 1 to 3, key 1 to 3
    handle_height_mm: float         # the middle of the handle, off the skin under the swing axis, at tilt 0
    highest_mm: float               # the same for the top of the pocket, the wedge or a screw's head, never a key
    notes: tuple[str, ...]          # sentences for the user

    @property
    def to_pocket(self) -> np.ndarray:
        """(3,4): takes the utensil frame to the pocket frame. For a left hand, that is the frame of its mirror image."""
        into = self.pocket.to_pocket
        return np.column_stack([into[:, :3] @ _TURNED_OVER, into[:, 3]]) if self.utensil.pokes else into

    def shown(self, name: str) -> m3.Manifold:
        """A body as it is on this hand; ``poses`` for the same hand moves it."""
        solid = self.bodies[name].solid
        return solid if self.hand == "right" else solid.mirror([0, 1, 0])


def build_holder(utensil: Utensil, *, hand: Side, palm_width_mm: float, roll_deg: float = 0.0, strap_mm: float = 25.0,
                 fit: Fit) -> Holder:
    """The holder for ``utensil`` on this hand, checked; or ``Refused``, if it cannot be made or would not work."""
    held = _as_held(utensil, hand)
    holder = _checked(held, utensil, hand, palm_width_mm, roll_deg, strap_mm, fit)
    return replace(holder, notes=_notes(held, holder))


@lru_cache(maxsize=4)
def _as_held(utensil: Utensil, hand: Side) -> Utensil:
    """The utensil as it lies in a right hand's pocket. The last few are kept, and with them their slots."""
    held = utensil if hand == "right" else utensil.mirrored()
    return held.turned_over() if held.pokes else held


def poses(palm_width_mm: float, swing_deg: float, tilt_deg: float, hand: Side = "right") -> dict[Group, np.ndarray]:
    """What takes each group's frame to the hand frame. For a left hand it moves the mirrored bodies."""
    on_hand = frame([1, 0, 0], [0, 1, 0], [0, 0, 1], [*hub_on_palm(palm_width_mm), 0])
    at = {group: then(on_hand, pose) for group, pose in groups_in_plate(swing_deg, tilt_deg).items()}
    if hand == "right":
        return at
    return {group: np.column_stack([_OTHER_HAND @ pose[:, :3] @ _OTHER_HAND, _OTHER_HAND @ pose[:, 3]])
            for group, pose in at.items()}


def _checked(held: Utensil, utensil: Utensil, hand: Side, palm_width_mm: float, roll_deg: float, strap_mm: float,
             fit: Fit) -> Holder:
    """The holder without its notes."""
    drafts = {"plate": plate(palm_width_mm, fit, strap_mm), "link": link(fit)}
    pocket = build_pocket(held, roll_deg, fit)
    drafts["pocket"] = pocket.draft
    if wedge := mouth_wedge(held, fit, roll_deg):
        drafts["wedge"] = wedge
    bodies = _bodies(held, drafts, pocket, fit)
    handle, highest = _heights(bodies, pocket, palm_width_mm)
    holder = Holder(utensil, hand, palm_width_mm, roll_deg, strap_mm, fit, drafts, pocket, bodies, handle, highest,
                    notes=())
    check_parts(holder)
    return holder


def _bodies(held: Utensil, drafts: dict[str, Draft], pocket: Pocket, fit: Fit) -> dict[str, Body]:
    """Everything on the hand, put where it is with all screws tight but the clamp's, and a key on each screw."""
    solids: dict[str, tuple[m3.Manifold, Group]] = {
        name: (drafts[name].plain(fit), name) for name in ("plate", "link", "pocket")}
    if "wedge" in drafts:
        solids["wedge"] = drafts["wedge"].plain(fit).transform(pocket.to_pocket), "pocket"
    solids["utensil"] = held.solid.transform(pocket.to_pocket), "pocket"

    x, y, z = np.eye(3)
    on_foot, on_lug = HUB_TOP + gap(fit) + FOOT_THICK, LUG[1] + gap(fit) + LUG_THICK
    heads: list[tuple[np.ndarray, Group]] = [                               # where the undersides of the heads rest
        (frame(x, y, z, [0, 0, on_foot]), "link"), (frame(x, z, -y, [0, -on_lug, 0]), "pocket"),
        (pocket.screw3, "pocket")]
    screw, on_head = plain_screw(), key(fit).translate([0, 0, HEAD_H])
    for number, (at, group) in enumerate(heads, start=1):
        solids[f"screw {number}"] = screw.transform(at), group
        solids[f"key {number}"] = on_head.transform(at), group
    return {name: Body(solid.as_original(), group) for name, (solid, group) in solids.items()}      # added up once


def _heights(bodies: dict[str, Body], pocket: Pocket, palm_width_mm: float) -> tuple[float, float]:
    """How far the middle of the handle, and the highest part but for the keys, are off the skin at tilt 0."""
    hub, start = hub_on_palm(palm_width_mm), pocket.to_pocket[0, 3]
    skin = hand_model(palm_width_mm).ray_cast([*hub, FAR], [*hub, -FAR])[0].position[2]
    _, _, low, _, _, high = bounds(pocket.slot ^ box((start, start + HELD_MM), _EVERYWHERE, _EVERYWHERE))
    top = max(bounds(bodies[name].solid)[5] for name in ("pocket", "wedge", "screw 2", "screw 3") if name in bodies)
    return float(TILT_Z + (low + high) / 2 - skin), float(TILT_Z + top - skin)


def _notes(held: Utensil, holder: Holder) -> tuple[str, ...]:
    """What the user has to know. A change is only named if this very holder, made again with it, is better."""
    room = 0.0 if "wedge" in holder.drafts else mouth_room(held, holder.fit)
    tall, loose = any(_over(holder)), room > _ROOM_LIMIT
    flat = _made_again(held, holder, roll_deg=0.0) if holder.roll_deg and (tall or loose) else None
    grip = _on_grip(held, holder)
    notes = (_on_heights(holder, flat) if tall else None, _WEDGE_NOTE if "wedge" in holder.drafts else None,
             _on_room(holder, room, flat, held_when_tight=grip is None) if loose else None, grip)
    return tuple(filter(None, notes))


def _made_again(held: Utensil, holder: Holder, **changes) -> Holder | None:
    """The same holder but for these ``changes``; ``None`` if that one is refused."""
    asked = {name: getattr(holder, name) for name in ("hand", "palm_width_mm", "roll_deg", "strap_mm", "fit")}
    try:
        return _checked(held, holder.utensil, **asked | changes)
    except Refused:
        return None


def _over(holder: Holder) -> tuple[float, float]:
    """How far the handle and the highest part are over their limits, by the heights that the user is shown."""
    return (max(round(holder.handle_height_mm, 1) - HANDLE_LIMIT, 0),
            max(round(holder.highest_mm, 1) - HIGHEST_LIMIT, 0))


def _on_heights(holder: Holder, flat: Holder | None) -> str:
    """``flat`` is the same holder at roll 0. A straight handle is within both limits there, however wide and thick."""
    lower = "At roll 0 a utensil with a straight handle stays within both."
    if flat and _over(flat) != _over(holder) and all(a <= b for a, b in zip(_over(flat), _over(holder))):
        lower = f"At roll 0 it is lower: {flat.handle_height_mm:.1f} mm and {flat.highest_mm:.1f} mm."
    return (f"This holder is tall: the handle is {holder.handle_height_mm:.1f} mm off the skin and the highest part "
            f"{holder.highest_mm:.1f} mm, where at most {HANDLE_LIMIT:g} mm and {HIGHEST_LIMIT:g} mm are the aim. "
            f"{lower}")


def _on_room(holder: Holder, room: float, flat: Holder | None, held_when_tight: bool) -> str:
    """The tip moves most when the handle lies against one side at its free end and against the other at the mouth.

    That much is on the safe side: a handle with room on one side only moves less. A clamp that may not hold the handle
    does not stop the tip either, so the sentence then does not say that a tight screw 3 would.
    """
    clearance = holder.fit.handle_mm
    tip = (room + clearance) * holder.utensil.length_mm / HELD_MM - clearance
    remedy = ("At roll 0 a wedge fits." if flat and "wedge" in flat.drafts else
              "A utensil whose handle is nowhere wider in the pocket than where it leaves it does not have this.")
    when = " if screw 3 is not tight" if held_when_tight else ""
    return (f"The utensil's tip can move up to about {ceil(tip)} mm to each side{when}: there is "
            f"{room:.1f} mm of room beside the handle where it leaves the pocket, and no wedge fits there. {remedy}")


def _on_grip(held: Utensil, holder: Holder) -> str | None:
    if _holds(held, holder):
        return None
    remedy = (f"A utensil whose handle is straight over the last {HELD_MM:g} mm, the part in the pocket, does not have "
              "this.")
    for tighter in (mm for mm in _TIGHTER if mm < holder.fit.handle_mm):
        other = _made_again(held, holder, fit=replace(holder.fit, handle_mm=tighter))
        if other and _holds(held, other):
            remedy = ("With a smaller clearance around the handle it should hold. For that, open a terminal window in "
                      f'the folder of easyholdstrap, type "uv run easyholdstrap fit --handle {tighter:g}", and make '
                      "the files again.")
            break
    away = ("the fork's hollow side, the one toward which its tines bend" if held.pokes else
            "the utensil's back, the side away from the food")
    return ("The clamp may be fully closed before it holds this handle, so the utensil could stay loose. That happens "
            f"when the handle's end is bent toward {away}, or when the handle is strongly bent. {remedy}")


def _holds(held: Utensil, holder: Holder) -> bool:
    wedge = holder.drafts.get("wedge")
    spare = to_spare(held, holder.pocket, holder.fit, wedge.body if wedge else None)
    return spare is not None and spare >= _LEAST_TO_SPARE
