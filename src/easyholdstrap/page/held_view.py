"""The view that shows how the utensil will be held: on a hand whose palm looks down, as it does when one eats.

So nobody has to know a rule about forks, spoons and palms: they see whether the tines point down, or the hollow side
looks up, and say whether that is what they want.

The hand, the strap and the holder in it are those of the example, at one usual pose, for the user's own holder is made
later from sizes that are not known yet. Their utensil lies in the example's pocket, which may be a little too narrow
or too wide for it in the picture. Meshes are in mm.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import manifold3d as m3
import numpy as np

from easyholdstrap.fit import Fit
from easyholdstrap.hand import hand_model, strap_picture
from easyholdstrap.holder import Holder, build_holder, poses
from easyholdstrap.page.holder_view import COLOURS
from easyholdstrap.page.meshes import mesh_url
from easyholdstrap.page.turning_view import TurningView
from easyholdstrap.page.view import ARROW, ARROW_FOOT, ARROW_LONG, NAMES
from easyholdstrap.shapes import bounds, cyl, sections, then
from easyholdstrap.utensil import Kind, example_fork

HELD_VIEW = "held-view"                                     # the marker of the scene, for tests
HELD = "held utensil"                                       # its name in the scene

_PALM_MM, _SWING, _TILT = 80.0, 30, 30                      # the pose: the tip is well below the hand
_PALM_DOWN = np.diag([1.0, -1.0, -1.0])                     # the hand frame has z out of the palm
_PER_MM = 0.01                                              # of the scene, where the camera sees from 0.1 on
_ROOM = (3.0, 2.1)                                          # the hand and the utensil; the forearm goes out of it
_SEEN_FROM = (-90, 15)                                      # from the side of the fingers and a little above: the
                                                            # utensil points to the right, and its bend is seen
_NECK = 0.62                                                # of the utensil's length: the arrow stands there
_DISH_R, _DISH_BELOW = 85.0, 6.0                            # a plate under the tip, to show where down is
_LIGHT_AT = (-2.0, -4.0, 5.0)
_DISH_COLOUR, _METAL = "#f3ede3", "#66717e"                 # the utensil is darker than elsewhere, to be seen on the dish


@dataclass(frozen=True)
class Held:
    """What to draw for one utensil. Everything but the dish is in the frame of the hand."""

    scenery: dict[str, str]                                 # the addresses of the meshes that are always the same
    utensil: str                                            # the same for the utensil and the arrow on its food side,
    arrow: str                                              # both in the utensil frame
    label_at: tuple[float, float, float]                    # where the arrow's name stands, in that frame too
    at: dict[Kind, np.ndarray]                              # (3,4): takes the utensil frame to the hand's, if it is
                                                            # held as a fork, and as a spoon
    turn: np.ndarray                                        # (3,3): takes the hand frame to the scene's, palm down
    dish: str                                               # in the scene's frame
    middle: tuple[float, float, float]                      # of what is to be seen, there


def held_on_hand(lying: m3.Manifold) -> Held:
    """The picture for a utensil in its own frame, as ``laid_out`` gives it. This takes a moment."""
    example = _example()
    to_hand = poses(_PALM_MM, _SWING, _TILT)
    scenery = {"hand": hand_model(_PALM_MM), "strap": strap_picture(_PALM_MM, example.strap_mm)}
    scenery |= {name: body.solid.transform(to_hand[body.moves_with]) for name, body in example.bodies.items()
                if not name.startswith(("key", "utensil"))}
    at = {"spoon": then(to_hand["pocket"], example.pocket.to_pocket), "fork": then(to_hand["pocket"], example.to_pocket)}
    along = _PALM_DOWN @ at["fork"][:, 0]
    round_z = -np.arctan2(along[1], along[0])               # the utensil points along the scene's x, to the right
    turn = np.array([[np.cos(round_z), -np.sin(round_z), 0], [np.sin(round_z), np.cos(round_z), 0], [0, 0, 1]]) @ _PALM_DOWN
    length = bounds(lying)[3]
    in_scene = {kind: lying.transform(np.column_stack([turn @ to[:, :3], turn @ to[:, 3]])) for kind, to in at.items()}
    lowest = min(bounds(solid)[2] for solid in in_scene.values()) - _DISH_BELOW
    tip = turn @ (at["fork"] @ [length, 0, 0, 1])
    dish = cyl(_DISH_R, lowest - 3, lowest, 96).translate([tip[0] - 0.3 * _DISH_R, tip[1], 0])
    x = _NECK * length
    low_y, _, high_y, high_z = sections(lying, [x])[0]
    foot = np.array([x, (low_y + high_y) / 2, high_z + ARROW_FOOT])
    return Held({name: mesh_url(solid) for name, solid in scenery.items()}, mesh_url(lying),
                mesh_url(ARROW.translate(foot)), tuple(map(float, foot + [0, 0, ARROW_LONG + 9])), at, turn,
                mesh_url(dish), (float(tip[0] / 2), float(tip[1] / 2), float(lowest / 2)))


@lru_cache(maxsize=1)
def _example() -> Holder:
    """The holder that is drawn. Its clearances are not seen in a picture."""
    return build_holder(example_fork(), hand="right", palm_width_mm=_PALM_MM, fit=Fit())


class HeldView(TurningView):
    """The scene with the hand. The utensil in it turns over without being drawn again."""

    def __init__(self) -> None:
        super().__init__(_ROOM, _SEEN_FROM)
        self.scene.mark(HELD_VIEW)
        self.light(*_LIGHT_AT)
        self.drawn: Held | None = None
        self.kind: Kind | None = None
        with self.scene, self.scene.group() as self._all:
            self._hand_frame = self.scene.group()
            with self._hand_frame:
                self._utensil_frame = self.scene.group()
        self._all.scale(_PER_MM)
        self._things: list = []

    def show(self, held: Held | None, kind: Kind | None) -> None:
        """Draw this, with the utensil held as a fork or as a spoon is; or nothing."""
        if held is not self.drawn:
            self._draw(held)
        if held is not None and kind is not None and (kind != self.kind or held is not self.drawn):
            at = held.at[kind]
            self._utensil_frame.rotate_R(at[:, :3].tolist()).move(*map(float, at[:, 3]))
        self.drawn, self.kind = held, kind

    def _draw(self, held: Held | None) -> None:
        for thing in self._things:
            thing.delete()
        self._things = []
        if held is None:
            return
        self._all.move(*(-_PER_MM * c for c in held.middle))
        self._hand_frame.rotate_R(held.turn.tolist())
        with self.scene:
            with self._all:
                self._things.append(self.scene.stl(held.dish).with_name("dish").material(_DISH_COLOUR))
            with self._hand_frame:
                self._things += [self.scene.stl(url).with_name(name).material(COLOURS[name.split()[0]])
                                 for name, url in held.scenery.items()]
            with self._utensil_frame:
                self._things += [self.scene.stl(held.utensil).with_name(HELD).material(_METAL),
                                 self.scene.stl(held.arrow).with_name("food").material(COLOURS["food"]),
                                 self.text(NAMES["food"], COLOURS["food"]).with_name("food/label").move(*held.label_at)]
