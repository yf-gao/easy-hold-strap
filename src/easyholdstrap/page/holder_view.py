"""The view of the holder on the hand. The parts are drawn once, and move in three groups when a joint is turned.

Meshes are in the hand frame or in that of their group, in mm.
"""

from __future__ import annotations

import manifold3d as m3
import numpy as np
from nicegui import ui

from easyholdstrap.hand import hand_model, strap_picture
from easyholdstrap.holder import Holder, poses
from easyholdstrap.page.meshes import mesh_url
from easyholdstrap.page.turning_view import TurningView
from easyholdstrap.page.view import ARROW, ARROW_FOOT, ARROW_LONG, COLOURS as PICKED, NAMES
from easyholdstrap.parts import Side
from easyholdstrap.shapes import sections

COLOURS = {"hand": "#e8c4a8", "strap": "#56606e", "plate": "#2f6fb5", "link": "#e0a526", "pocket": "#1f9a87",
           "wedge": "#8e44ad", "utensil": "#aab4bf", "screw": "#1f2937", "food": PICKED["food"]}
TOUCHING = "#d3121b"
FOOD = "food side"                                          # the name of the arrow in the scene

_PER_MM = 0.01                                              # of the scene, where the camera sees from 0.1 on
_ROOM = (3.0, 2.5)                                          # the hand, and a utensil 180 mm long at any angles
_MIDDLE = (45, -30, 35)                                     # of what is seen, in the hand frame, for a right hand
_SEEN_FROM = (-125, 40)                                     # from the wrist's end and the thumb's side, over the palm
_NECK = 0.62                                                # of the utensil's length
_LIGHT_AT = (-2.0, -3.0, 5.0)
_NAMED = {"plate": "Plate", "link": "Link", "pocket": "Pocket", "wedge": "Wedge", "screw": "Screws", "strap": "Strap"}


def drawings(holder: Holder) -> dict[str, str]:
    """The addresses of the meshes to draw for ``holder``, by their names. No key stays on it, so none is drawn."""
    solids = {"hand": hand_model(holder.palm_width_mm), "strap": strap_picture(holder.palm_width_mm, holder.strap_mm)}
    if holder.hand == "left":
        solids = {name: solid.mirror([0, 1, 0]) for name, solid in solids.items()}
    solids |= {name: holder.shown(name) for name in holder.bodies if not name.startswith("key")}
    solids[FOOD], _ = _food_side(holder)
    return {name: mesh_url(solid) for name, solid in solids.items()}


def _food_side(holder: Holder) -> tuple[m3.Manifold, np.ndarray]:
    """The arrow of the view for the clicks, standing on the food side, and the place for its label.

    A spoon's food side is turned away from the eye, so its bowl would hide the arrow: it stands on the neck, where the
    utensil is narrow. Both are in the frame of the pocket, as ``Holder.shown`` gives the utensil.
    """
    held, to_pocket = holder.utensil, holder.to_pocket
    if holder.hand == "left":
        held = held.mirrored()
    x = _NECK * held.length_mm
    low_y, _, high_y, high_z = sections(held.solid, [x])[0]
    foot = np.array([x, (low_y + high_y) / 2, high_z + ARROW_FOOT])
    arrow, label_at = ARROW.translate(foot).transform(to_pocket), to_pocket @ [*(foot + [0, 0, ARROW_LONG + 9]), 1]
    return (arrow, label_at) if holder.hand == "right" else (arrow.mirror([0, 1, 0]), label_at * [1, -1, 1])


class HolderView(TurningView):
    """``corner`` is for what has to be said about the picture. It is where the forearm is, so it covers no part."""

    def __init__(self) -> None:
        super().__init__(_ROOM, _SEEN_FROM)
        with self.box:
            self.corner = ui.column().classes("absolute top-0 m-2 w-[19rem] gap-2 text-base leading-snug")
            self._legend = ui.column().classes("absolute bottom-0 m-2 gap-0 px-3 py-1 rounded bg-white/80 text-base")
        with self._legend:
            self._named = {name: _chip(COLOURS[name], text) for name, text in _NAMED.items()}
        self.light(*_LIGHT_AT)
        self.things: dict[str, ui.scene.stl] = {}
        self._groups: dict[str, ui.scene.group] = {}
        self._label: ui.scene.text | None = None
        self._hand: Side = "right"
        with self.scene, self.scene.group() as self.hand_frame:
            for name in ("plate", "link", "pocket"):
                self._groups[name] = self.scene.group()
        self.hand_frame.scale(_PER_MM)
        self._look_at("right")

    def show(self, holder: Holder | None, drawn: dict[str, str]) -> None:
        """Draw these meshes for ``holder``. What is there already stays; without a holder, only the hand does."""
        wanted = drawn if holder else {name: thing.args[0] for name, thing in self.things.items() if name == "hand"}
        for name in [name for name, thing in self.things.items() if thing.args[0] != wanted.get(name)]:
            self.things.pop(name).delete()
        for name in wanted.keys() - self.things.keys():
            with self.scene, self._hangs_on(name, holder):
                self.things[name] = self.scene.stl(wanted[name]).with_name(name).material(_colour(name))
        if self._label:
            self._label.delete()
        self._label = holder and self._add_label(holder)
        for name, chip in self._named.items():
            chip.set_visibility(any(thing.startswith(name) for thing in self.things))
        if holder and holder.hand != self._hand:
            self._look_at(holder.hand)

    def _hangs_on(self, name: str, holder: Holder) -> ui.scene.group:
        if name == FOOD:
            return self._groups["pocket"]
        return self._groups[holder.bodies[name].moves_with] if name in holder.bodies else self.hand_frame

    def _add_label(self, holder: Holder) -> ui.scene.text:
        _, at = _food_side(holder)
        with self.scene, self._groups["pocket"]:
            return self.text(NAMES["food"], COLOURS["food"]).move(*map(float, at))

    def _look_at(self, hand: Side) -> None:
        """From the side of the thumb, so that a left hand is seen as the mirror image of a right one."""
        self._hand, sign = hand, 1 if hand == "right" else -1
        x, y, z = _MIDDLE
        self.hand_frame.move(-x * _PER_MM, -sign * y * _PER_MM, -z * _PER_MM)
        self.seen_from = sign * _SEEN_FROM[0], _SEEN_FROM[1]
        for corner, right in ((self.corner, hand == "left"), (self._legend, hand == "right")):
            corner.classes(add="right-0" if right else "left-0", remove="left-0" if right else "right-0")
        self.look_at_whole()

    def pose(self, holder: Holder, swing_deg: float, tilt_deg: float) -> None:
        for name, at in poses(holder.palm_width_mm, swing_deg, tilt_deg, holder.hand).items():
            self._groups[name].rotate_R(at[:, :3].tolist()).move(*map(float, at[:, 3]))

    def paint(self, touching: list[str]) -> None:
        """Show what touches the hand. A key is not drawn, but its screw is."""
        red = {name.replace("key", "screw") for name in touching}
        for name, thing in self.things.items():
            thing.material(TOUCHING if name in red else _colour(name))


def _chip(colour: str, text: str) -> ui.row:
    with ui.row().classes("no-wrap items-center gap-2") as chip:
        ui.element("div").classes("w-4 h-4 shrink-0 rounded-sm").style(f"background: {colour}")
        ui.label(text)
    return chip


def _colour(name: str) -> str:
    return COLOURS[name.split()[0]]
