"""The view that takes the clicks: the utensil as it lies in its file, and a mark for all that was taken of it.

The scene is two units long. What is drawn in it is made in the coordinates of the utensil first, where its longest side
is 180 (``Cleaned.solid``), and then moved by ``Shown``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial

import manifold3d as m3
import numpy as np
from nicegui import events

from easyholdstrap.page.measured import MARKS, Point
from easyholdstrap.page.meshes import mesh_url
from easyholdstrap.page.turning_view import TurningView
from easyholdstrap.shapes import bounds, box, cyl, frame, sections, vertices
from easyholdstrap.sizing import Place
from easyholdstrap.solid import to_trimesh

PICK_VIEW = "pick-view"                                     # the marker of the scene that takes clicks, for tests
UTENSIL = "utensil"                                         # its name in the scene

_SHAKE_PX = 15                                              # about 4 mm on a screen: a turn of the view that is meant
                                                            # goes further, and this much turns it by 7 degrees
_BOUNCE_MS = 700                                            # a stiff finger can press twice; nobody gets from one end
                                                            # of the utensil to the other in this time
_SEEN_FROM = (-90, 30)
_ROOM = (2.7, 1.5)                                          # what has to be seen, across and up: the utensil, labels,
                                                            # and an end that is turned toward the eye
_LABEL = 0.42                                               # a little more than half of the longest label
_LIGHT_AT = (-4.0, -2.0, 3.0)                               # from the side: the hollow is seen
COLOURS = {"utensil": "#8d99a6", "end": "#111827", "tip": "#7b1fa2", "food": "#1b7a2f", "widest": "#c2410c",
           "mouth": "#1259b5"}
NAMES = {"end": "Handle's end", "tip": "Tip", "food": "Food side"}
ARROW_FOOT, ARROW_LONG = 2.2, 33
_BALL = m3.Manifold.sphere(ARROW_FOOT, 24)
ARROW = _BALL + cyl(1.1, 0, 24, 24) + m3.Manifold.cylinder(ARROW_LONG - 24, 3.2, 0, 24).translate([0, 0, 24])


# ---- where things are in the view

class Shown:
    """How a solid that lies anyhow is put into the view: whole, in the middle, and with its flat side to the front.

    Its longest axis goes along x, and y goes away from the user. It is turned, never mirrored.
    """

    def __init__(self, solid: m3.Manifold) -> None:
        mesh = to_trimesh(solid)
        long, *across = mesh.principal_inertia_vectors                          # the least inertia comes first
        angles = np.radians(np.arange(0, 180, 5))
        ways = np.column_stack([np.cos(angles), np.sin(angles)]) @ across
        away = ways[(mesh.area_faces @ np.abs(mesh.face_normals @ ways.T)).argmax()]        # most of it is seen so
        self.turn = np.array([long, away, np.cross(long, away)])
        low, high = bounds(solid.transform(np.column_stack([self.turn, np.zeros(3)]))).reshape(2, 3)
        self.scale = 2 / (high - low).max()
        self.at = np.column_stack([self.scale * self.turn, -self.scale * (low + high) / 2])
        self.mm = 1 / (90 * self.scale)                     # what the marks are drawn in: the utensil is 180 of it long
        self.url = mesh_url(solid.transform(self.at))

    def to_view(self, points) -> np.ndarray:
        return np.asarray(points, dtype=float) @ self.at[:, :3].T + self.at[:, 3]

    def to_solid(self, points) -> np.ndarray:
        return (np.asarray(points, dtype=float) - self.at[:, 3]) @ self.turn / self.scale


@dataclass(frozen=True)
class Mark:
    """Something small that is drawn at the utensil, and its label."""

    url: str
    label: str
    label_at: tuple[float, float, float]                    # in the view


def point_marks(shown: Shown, picks: dict[str, Point]) -> dict[str, Mark]:
    """A ball at each point that was clicked."""
    ball = _BALL.scale([shown.mm] * 3)
    return {name: _mark(shown, ball.translate(point), NAMES[name], shown.to_view(point) + [0, 0, 0.17])
            for name, point in picks.items()}


def laid_out_marks(shown: Shown, solid: m3.Manifold, lying: m3.Manifold, picks: dict[str, Point],
                   places: tuple[Place, Place] | None) -> dict[str, Mark]:
    """An arrow on the side that was taken for the food side, and a band round the handle at each of the ``places``.

    ``lying`` is what ``laid_out`` made of ``solid``. It still has the same vertices in the same order, and these tell
    how to get from the one to the other.
    """
    back = np.linalg.lstsq(np.column_stack([vertices(lying), np.ones(lying.num_vert())]), vertices(solid))[0].T
    up = back[:, 2] / np.linalg.norm(back[:, 2])
    side = np.cross(up, np.eye(3)[np.abs(up).argmin()])
    side /= np.linalg.norm(side)
    arrow = ARROW.scale([shown.mm] * 3).transform(frame(side, np.cross(up, side), up, picks["food"]))
    marks = {"food": _mark(shown, arrow, NAMES["food"], shown.to_view(picks["food"] + 40 * shown.mm * up))}
    to_tip = shown.turn @ back[:, 0] / np.linalg.norm(back[:, 0])
    for name, place in zip(MARKS, places or ()):
        x = place.from_end_mm
        low_y, low_z, high_y, high_z = sections(lying, [x])[0]
        band = box((x - 0.7, x + 0.7), (low_y - 2, high_y + 2), (low_z - 2, high_z + 2)).transform(back)
        low, high = (f(shown.to_view(vertices(band)), axis=0) for f in (np.min, np.max))
        across = (low + high)[:2] / 2
        if name == "widest":                                                    # below, and not under the other band
            apart = (places[1].from_end_mm - places[0].from_end_mm) * np.linalg.norm(back[:, 0]) * shown.scale
            label_at = [*across, low[2] - 0.09] + min(0, apart - _LABEL) * to_tip
        else:                                                                   # above, and clear of the end's label
            label_at = [*across, high[2] + 0.1] + 0.2 * to_tip
        marks[name] = _mark(shown, band, place_label(name, place), label_at)
    return marks


def place_label(name: str, place: Place) -> str:
    return f"{name.capitalize()}, {place.from_end_mm:g} mm from the end"


def _mark(shown: Shown, solid: m3.Manifold, label: str, label_at: np.ndarray) -> Mark:
    return Mark(mesh_url(solid.transform(shown.at)), label, tuple(map(float, label_at)))


# ---- the view itself

class PickView(TurningView):
    """The scene with the utensil. ``on_pick`` gets a clicked point in its coordinates; ``on_miss`` is for others."""

    def __init__(self, on_pick: Callable[[Point], Awaitable[None]], on_miss: Callable[[], None]) -> None:
        self.shown: Shown | None = None
        self._on_pick, self._on_miss = on_pick, on_miss
        self._marks: dict[str, Mark] = {}
        self._pressed_at = self._released_at = (0.0, 0.0, 0.0)                  # x and y on the screen, and the time
        self._is_pressed, self._pressed_on = False, None                        # the second one is a point, if any
        self._taken_ms = -np.inf
        super().__init__(_ROOM, _SEEN_FROM, on_click=self._clicked, click_events=["mousedown", "click"])
        self.scene.mark(PICK_VIEW)
        for event in ("mousedown", "click"):                                    # they come just before those above
            self.scene.on(event, partial(self._pointer, event), ["clientX", "clientY", "timeStamp"])

    def show(self, shown: Shown | None) -> None:
        """Draw this utensil, or nothing, in place of all that is there."""
        self.scene.delete_objects()
        self.shown, self._marks, self._is_pressed = shown, {}, False
        if shown is not None:
            self.light(*_LIGHT_AT)
            with self.scene:
                self.scene.stl(shown.url).with_name(UTENSIL).material(COLOURS["utensil"])
        self.look_at_whole()

    def show_marks(self, marks: dict[str, Mark]) -> None:
        """Draw these marks and no others. Those that are there already are left alone."""
        gone = {name for name, mark in self._marks.items() if marks.get(name) != mark}
        self.scene.delete_objects(lambda thing: thing.name.removesuffix("/label") in gone)
        with self.scene:
            for name, mark in marks.items():
                if self._marks.get(name) != mark:
                    colour = COLOURS[name]
                    self.scene.stl(mark.url).with_name(name).material(colour)
                    self.text(mark.label, colour).with_name(f"{name}/label").move(*mark.label_at)
        self._marks = marks

    # ---- the clicks

    def _pointer(self, event: str, e: events.GenericEventArguments) -> None:
        at = e.args["clientX"], e.args["clientY"], e.args["timeStamp"]
        if event == "mousedown":
            self._pressed_at = at
        else:
            self._released_at = at

    def _clicked(self, e: events.SceneClickEventArguments) -> Awaitable[None] | None:
        """Take the point that was pressed, or else the one where the button came up, if both are close together.

        How long the button was held does not matter. A longer way in between is a turn of the view, and a press from
        before this utensil was shown was meant for another one.
        """
        on = next(((hit.x, hit.y, hit.z) for hit in e.hits if hit.object_name == UTENSIL), None)
        if e.click_type == "mousedown":
            self._is_pressed, self._pressed_on = True, on
            return None
        (x, y, pressed_ms), (x_up, y_up, released_ms) = self._pressed_at, self._released_at
        if (self.shown is None or not self._is_pressed or np.hypot(x_up - x, y_up - y) > _SHAKE_PX
                or pressed_ms - self._taken_ms < _BOUNCE_MS):
            return None
        point = self._pressed_on or on
        if point is None:
            return self._on_miss()
        self._taken_ms = released_ms
        return self._on_pick(tuple(map(float, self.shown.to_solid(point))))
