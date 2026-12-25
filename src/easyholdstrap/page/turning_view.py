"""A 3D view that is turned with buttons, for those who cannot drag the mouse. What it shows is round its middle."""

from __future__ import annotations

from functools import partial

import numpy as np
from nicegui import events, ui

from easyholdstrap.page.fields import BUTTON

_FOV_DEG = 35
_STEEPEST_DEG = 75                                          # straight from above the view has no upright
_LIGHT = 1.6


class TurningView:
    """``room`` is what has to be seen, across and up. ``seen_from`` is where the eye is at first: how far round, from
    the x axis on, and how far up, both in degrees. What else it takes is for the scene."""

    def __init__(self, room: tuple[float, float], seen_from: tuple[float, float], **scene) -> None:
        self._room, self.seen_from = room, seen_from
        self._away = self._far_enough(4, 3)
        with ui.element("div").classes("w-full grow min-h-0 relative rounded-lg overflow-hidden") as self.box:
            self.scene = ui.scene(grid=False, camera=ui.scene.perspective_camera(fov=_FOV_DEG),
                                  background_color="#f4f6f8", **scene) \
                .style("position: absolute; inset: 0; isolation: isolate")             # no label shines through a box
            ui.element("q-resize-observer").on("resize", self._resized)
        self.scene.pan_enabled = False                                          # what is shown stays in the middle
        self.look_at_whole()

    def light(self, *at: float) -> None:
        """One light there, and one from behind."""
        with self.scene:
            for name, sign in (("light", 1), ("light behind", -1)):
                self.scene.spot_light("#ffffff", _LIGHT, decay=0).with_name(name).move(*(sign * c for c in at))

    def text(self, words: str, colour: str) -> ui.scene.text:
        """Words in the scene that are never hidden behind anything."""
        return self.scene.text(words, f"color: {colour}; font-size: 17px; font-weight: 600; white-space: nowrap; "
                                      "background: rgb(255 255 255 / .88); padding: 1px 7px; border-radius: 5px")

    def add_turn_buttons(self) -> None:
        with ui.row().classes("gap-2"):
            ui.button("Other side", on_click=lambda: self.turn(180, 0)).props(BUTTON + " outline")
            for way, icon, by in (("left", "arrow_back", (-30, 0)), ("right", "arrow_forward", (30, 0)),
                                  ("up", "arrow_upward", (0, 20)), ("down", "arrow_downward", (0, -20))):
                ui.button(icon=icon, on_click=partial(self.turn, *by)).mark(f"turn-{way}") \
                    .props(f'{BUTTON} outline padding=sm aria-label="Turn the view {way}"')
            ui.button("Whole view", on_click=self.look_at_whole).props(BUTTON + " outline")

    async def _resized(self, e: events.GenericEventArguments) -> None:
        if e.args["width"] and e.args["height"]:
            self._away = self._far_enough(e.args["width"], e.args["height"])
            await self.turn(0, 0)

    def look_at_whole(self) -> None:
        self._look_from(*self.seen_from)

    async def turn(self, round_deg: float, up_deg: float) -> None:
        """Go round from where it is seen now, for the mouse may have turned the view. All of it is seen."""
        try:
            seen = await self.scene.get_camera()
        except TimeoutError:
            seen = None
        x, y, z = (seen["position"][axis] if seen else getattr(self.scene.camera, axis) for axis in "xyz")
        self._look_from(np.degrees(np.arctan2(y, x)) + round_deg, np.degrees(np.arctan2(z, np.hypot(x, y))) + up_deg)

    def _look_from(self, round_deg: float, up_deg: float) -> None:
        a, b = np.radians([round_deg, np.clip(up_deg, -_STEEPEST_DEG, _STEEPEST_DEG)])
        x, y, z = (float(c) for c in self._away * np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)]))
        self.scene.move_camera(x, y, z, 0, 0, 0, duration=0.3)

    def _far_enough(self, width: float, height: float) -> float:
        """From how far the ``room`` is seen in a view of this shape."""
        across, up = self._room
        return max(across * height / width, up) / 2 / float(np.tan(np.radians(_FOV_DEG / 2)))
