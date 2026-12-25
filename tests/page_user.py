"""What the tests of the page share: how a person loads, clicks, types and presses, and what the page then shows.

The page runs through NiceGUI's simulated ``user``. Clicks are sent as the browser sends them: where the pointer is on
the screen and when, and what of the view lies under it, once for the press and once for the click.
"""

from __future__ import annotations

import asyncio
import io
import json
import re
import threading
import time
from dataclasses import replace
from itertools import count
from types import SimpleNamespace

import manifold3d as m3
import numpy as np
import pytest
import trimesh
from nicegui import events, ui
from nicegui.elements.upload_files import SmallFileUpload

from easyholdstrap import readme
from easyholdstrap.fit import Fit
from easyholdstrap.holder import Holder, build_holder
from easyholdstrap.page import app as page_app
from easyholdstrap.page import fields, work
from easyholdstrap.page.loading_part import UPLOAD
from easyholdstrap.page.view import PICK_VIEW, UTENSIL
from easyholdstrap.shapes import vertices
from easyholdstrap.sizing import Picks
from easyholdstrap.solid import to_trimesh
from easyholdstrap.utensil import EXAMPLE, Utensil
from helpers import FORK
from test_reading import SPOON_SOLID, both, moved
from test_sizing import SPOON_PICKS, strewn

ASK_END, ASK_TIP, ASK_WAY = "Click the handle's end", "Click the tip", "Is this how you want to eat with it?"
YES, TURN_OVER, ARROW_IS_WRONG = "Yes, like this", "Turn it over", "The arrow is on the wrong side"
WIDEST, MOUTH = "Widest, 5 mm from the end", "Mouth, 50 mm from the end"
FAR = np.array([4000.0, -900.0, 70.0])                                          # from the origin, in the file's units

_clock = count(10_000, 2_000)                                                   # when things happen in the browser, ms


@pytest.fixture
def user(user):
    """The simulated user, whose browser also empties a field when it is asked to, but not the one with the cursor.

    What the page brings into sight there is kept in ``scrolled_to``, and the questions on which it puts the cursor in
    ``went_to``.
    """
    user.cursor_in, user.scrolled_to, user.went_to = None, [], []

    def empty(match) -> None:
        field = user.client.elements.get(int(match[1]))
        if field and field.value == json.loads(match[2]) and user.cursor_in not in field._markers:
            with user:
                field.value = ""

    user.javascript_rules[re.compile(r'const field = getElement\((\d+)\), known = ("(?:[^"\\]|\\.)*");')] = empty
    user.javascript_rules[re.compile(r".*setTimeout\(\(\) => getHtmlElement\((\d+)\)\?\.scrollIntoView")] = (
        lambda match: user.scrolled_to.append(user.client.elements.get(int(match[1]))))
    user.javascript_rules[re.compile(r"getHtmlElement\((\d+)\)\?\.focus\(\)")] = (
        lambda match: user.went_to.append(user.client.elements.get(int(match[1]))))
    return user


@pytest.fixture
def told_to_browser(monkeypatch) -> list[tuple[str, str]]:
    """What elements were told to do in the browser: their marker or kind, and the method."""
    told, real = [], ui.element.run_method

    def keeping(self, name, *args, **kwargs):
        told.append((" ".join(self._markers) or self.tag, name))
        return real(self, name, *args, **kwargs)

    monkeypatch.setattr(ui.element, "run_method", keeping)
    return told


_built: dict[tuple, Holder] = {}


def built(utensil: Utensil, *, hand: str = "right", palm_width_mm: float = 80, roll_deg: float = 0,
          fit: Fit = Fit()) -> Holder:
    """What ``build_holder`` makes, but only once for the same shape: every page begins with the example."""
    of = utensil.name, utensil.kind, vertices(utensil.solid).tobytes(), hand, palm_width_mm, roll_deg, fit
    if of not in _built:
        _built[of] = build_holder(utensil, hand=hand, palm_width_mm=palm_width_mm, roll_deg=roll_deg, fit=fit)
    return replace(_built[of], utensil=utensil)


_touching: dict[int, tuple[dict, str]] = {}                                     # with the bodies: their id stays theirs


def touching(holder: Holder, real=readme._touching) -> str:
    """What the README.txt says about touching the hand, but only once for the same bodies: it looks at all angles."""
    if id(holder.bodies) not in _touching:
        _touching[id(holder.bodies)] = holder.bodies, real(holder)
    return _touching[id(holder.bodies)][1]


@pytest.fixture(autouse=True)
def pages(monkeypatch):
    """The pages opened in this test, oldest first."""
    opened, real, later = [], page_app.Page.__init__, count(0, 10)
    monkeypatch.setattr(fields, "monotonic", lambda: next(later))               # and whatever came up has been read
    monkeypatch.setattr(work, "build_holder", built)
    monkeypatch.setattr(readme, "_touching", touching)

    def keeping(self, *args, **kwargs):
        opened.append(self)
        real(self, *args, **kwargs)

    monkeypatch.setattr(page_app.Page, "__init__", keeping)
    return opened


@pytest.fixture
def clock(pages, monkeypatch) -> SimpleNamespace:
    """The page's clock, by which it knows what can have been read. It only goes on when the test sets ``clock.now``."""
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(fields, "monotonic", lambda: clock.now)
    return clock


async def until(condition, what: str, seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, f"no {what} within {seconds:g} s"
        await asyncio.sleep(0.02)


def spoon_file(picks: Picks = SPOON_PICKS, *beside, solid: m3.Manifold = SPOON_SOLID) -> tuple[bytes, Picks]:
    """An .stl of the spoon that lies anyhow, in inches and far from the origin, and these points on it."""
    solid, picks = strewn(solid, picks, 1 / 25.4)
    mesh = moved(both(to_trimesh(solid), *beside), *FAR)
    return mesh.export(file_type="stl"), Picks(**{name: tuple(point + FAR) for name, point in vars(picks).items()})


FORK_FILE = to_trimesh(FORK.solid).export(file_type="stl")
SPOON_FILE, SPOON_POINTS = spoon_file()


async def send(user, data: bytes, name: str) -> None:
    (element,) = user.find(kind=ui.upload, marker=UPLOAD).elements
    with user:
        await element.handle_uploads([SmallFileUpload(name, "application/octet-stream", data)])


async def load(user, page, data: bytes = SPOON_FILE, name: str = "scan.stl") -> None:
    before = page.setup.cleaned
    await send(user, data, name)
    await until(lambda: page.setup.cleaned is not before, "model")


async def opened(user, pages, data: bytes = SPOON_FILE):
    """The page with this model of a spoon loaded."""
    await user.open("/")
    page = pages[-1]
    await load(user, page, data)
    return page


async def hold_as(user, page, kind: str = "spoon", food=None) -> None:
    """Answer the question about the picture: it is to be held as this kind is, with its food side where ``food`` is, a
    point in the file. Without it, the side that the page takes for it is right."""
    await settled(page)
    setup, part = page.setup, page.utensil
    with user:                                              # not by the buttons: they wait until their words are read
        if food is not None:
            there = np.multiply(food, setup.cleaned.per_file_unit)
            if min(setup.guess.sides, key=lambda side: np.linalg.norm(np.subtract(side, there))) != setup.picks["food"]:
                await part._food_side_is_other()
        if setup.kind != kind:
            part._turn_over()
        part._way_is_right()
    await settled(page)


async def choose(user, page, name: str) -> None:
    """Take this one from the list of utensils."""
    with user:
        page.utensil.choice.value = name
    await settled(page)


async def open_list(user, page) -> list[str]:
    """Open the list of utensils, and read the names in it."""
    user.find(ui.select).trigger("popup-show")
    await settled(page)
    return [*page.utensil.choice.options.values()]


async def choose_again(user, page) -> None:
    """Take the one that is chosen already. The browser only tells that the list was opened, and closed."""
    await open_list(user, page)
    user.find(ui.select).trigger("popup-hide")
    await settled(page)


def pointer(user, page, event: str, point, at: tuple[float, float], ms: float) -> None:
    """The browser's two events for one move of the button, over ``point`` in the file or beside the utensil."""
    seen = user.find(marker=PICK_VIEW)
    seen.trigger(event, {"clientX": at[0], "clientY": at[1], "timeStamp": ms})
    hits = [{"object_id": "x", "object_name": "a mark in front", "point": {"x": 9.0, "y": 9.0, "z": 9.0}}]
    if point is not None:
        x, y, z = page.utensil.view.shown.to_view(np.multiply(point, page.setup.cleaned.per_file_unit))
        hits.append({"object_id": "y", "object_name": UTENSIL, "point": {"x": x, "y": y, "z": z}})
    (scene,) = seen.elements
    with user:
        scene._handle_click(events.GenericEventArguments(sender=scene, client=scene.client, args={
            "click_type": event, "button": 0, "alt_key": False, "ctrl_key": False, "meta_key": False,
            "shift_key": False, "hits": hits}))


async def click_on(user, page, point, *, moved_px: float = 0, held_ms: float = 100, after_ms: float | None = None,
             released_on="the same") -> None:
    """A press on ``point`` and a release, ``moved_px`` further on and ``held_ms`` later."""
    start = next(_clock) if after_ms is None else click_on.released + after_ms
    pointer(user, page, "mousedown", point, (500, 300), start)
    click_on.released = start + held_ms
    pointer(user, page, "click", point if released_on == "the same" else released_on, (500, 300 + moved_px),
            click_on.released)
    await settled(page)


async def click_all(user, page, points: Picks = SPOON_POINTS, kind: str = "spoon") -> None:
    """Click both ends, and say that it is to be held as this kind is, with its food side where that point is."""
    for point in (points.end, points.tip):
        await click_on(user, page, point)
    await hold_as(user, page, kind, points.food)


async def settled(page) -> None:
    """Wait for the end of all work. One piece leads to the next, which begins some steps of the event loop later."""
    steps_at_rest = 0
    while steps_at_rest < 5:
        await asyncio.sleep(0)
        if page.works.settled and page.files.busy is None:
            steps_at_rest += 1
        else:
            steps_at_rest = 0
            await until(lambda: page.works.settled and page.files.busy is None, "end of the work")


def tap(user, text: str) -> None:
    """Press this button, and do not wait for what comes of it."""
    user.find(kind=ui.button, content=text).click()


async def press(user, page, text: str) -> None:
    tap(user, text)
    await settled(page)


def type_in(user, **values: str) -> None:
    """Type into the fields with these markers, and do not wait for what comes of it."""
    for marker, text in values.items():
        pause_after(user, marker.replace("_", "-"), text)
        leave(user)


def press_a_key(user, marker: str, goes_on: bool = False) -> None:
    """The browser tells at once that somebody types a number, or goes on with it. What it is comes later."""
    user.cursor_in = marker
    user.find(kind=ui.input, marker=marker).trigger("beforeinput", not goes_on)


def pause_after(user, marker: str, text: str, goes_on: bool = False) -> None:
    """Stop typing for so long that the browser sends what stands in the field now. The cursor stays there."""
    press_a_key(user, marker, goes_on)
    with user:
        text_field(user, marker).value = text


def leave(user) -> None:
    """Press the Tab key, or click somewhere else."""
    marker, user.cursor_in = user.cursor_in, None
    user.find(kind=ui.input, marker=marker).trigger("blur")


async def fill(user, page, **values: str) -> None:
    for marker, text in values.items():
        type_in(user, **{marker: text})
        await settled(page)


async def measured(user, pages, file: tuple[bytes, Picks] = (SPOON_FILE, SPOON_POINTS), **changed: str):
    """The page with this spoon clicked and measured, ready to be saved."""
    page = await opened(user, pages, file[0])
    await click_all(user, page, file[1])
    await fill(user, page, **{"length": "180", "widest_width": "17", "widest_thickness": "2.4", "mouth_width": "13",
                              "mouth_thickness": "2,4", "name": "my spoon"} | changed)
    return page


async def example(user, pages):
    """The page as it opens."""
    await user.open("/")
    await settled(pages[-1])
    return pages[-1]


async def with_fork(user, pages, palm: str = "80", hand: str = "right"):
    """The page with a finished utensil and this hand chosen, and this palm's width typed."""
    page = await example(user, pages)
    await choose(user, page, EXAMPLE)
    await choose_hand(user, page, hand)
    await fill(user, page, palm=palm)
    return page


async def step(user, page, marker: str, times: int = 1) -> None:
    """Press the button "+" or "−" of an angle: "swing-more", "tilt-less" and so on."""
    for _ in range(times):
        user.find(marker=marker).click()
    await settled(page)


async def choose_hand(user, page, hand: str) -> None:
    (toggle,) = user.find(kind=ui.toggle, marker="hand").elements
    with user:
        toggle.value = hand
    await settled(page)


def marks(page) -> dict[str, str]:
    """The texts at the marks in the view, by the marks' names."""
    return {o.name.removesuffix("/label"): o.args[0] for o in page.utensil.view.scene.objects.values()
            if o.name.endswith("/label")}


async def drawn(user, page, name: str) -> np.ndarray:
    """The corners of what is drawn under this name, in the coordinates of the file."""
    (thing,) = [o for o in page.utensil.view.scene.objects.values() if o.name == name]
    answer = await user.http_client.get(thing.args[0])
    mesh = trimesh.load_mesh(io.BytesIO(answer.content), file_type="stl")
    return page.utensil.view.shown.to_solid(mesh.vertices) / page.setup.cleaned.per_file_unit


def text_field(user, marker: str) -> ui.input:
    (field,) = (e for e in user.client.elements.values() if isinstance(e, ui.input) and marker in e._markers)
    return field


def typed(user, *markers: str) -> list[str]:
    """What stands in these fields."""
    return [text_field(user, marker).value for marker in markers]


def shown_texts(user) -> str:
    """All that the page says at the moment."""
    return "\n".join(e.text for e in user.client.elements.values() if isinstance(e, ui.label) and _in_sight(e))


def seen(user, marker: str) -> list:
    """The elements with this marker that the page shows at the moment."""
    return [e for e in user.client.elements.values() if marker in e._markers and _in_sight(e)]


def _in_sight(element) -> bool:
    return (element.visible and "invisible" not in element.classes
            and (element.parent_slot is None or _in_sight(element.parent_slot.parent)))


# ---- slow work that waits until it may go on

@pytest.fixture
def hold(monkeypatch):
    """``hold("find")`` keeps that work waiting in its thread, until ``go()`` or ``let_one_go()`` of what it returns."""
    held = []

    def holding(name: str) -> Held:
        held.append(Held(getattr(work, name)))
        monkeypatch.setattr(work, name, held[-1])
        return held[-1]

    yield holding
    for each in held:
        each.go()


class Held:
    def __init__(self, real) -> None:
        self._real, self._leave, self._all_may, self.waiting = real, threading.Semaphore(0), False, 0

    def __call__(self, *args, **kwargs):
        self.waiting += 1
        assert self._leave.acquire(timeout=30)
        if self._all_may:
            self._leave.release()
        return self._real(*args, **kwargs)

    def go(self) -> None:
        """Let all of it go on, from now on."""
        self._all_may = True
        self._leave.release()

    def let_one_go(self) -> None:
        self._leave.release()

    async def begun(self, times: int = 1) -> None:
        await until(lambda: self.waiting >= times, "work that waits")
