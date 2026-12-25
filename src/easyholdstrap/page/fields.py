"""What the parts of the page are made of: answers that stay in sight, notes, and fields for sizes in mm."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from functools import partial
from time import monotonic

from nicegui import events, ui

from easyholdstrap.errors import Refused

BUTTON = "no-caps size=lg"
HEADING, SUBHEADING = "text-2xl font-semibold", "text-xl font-semibold"

_BOX = "w-full gap-3 rounded-lg border-2 p-3 "
RED, GREEN, AMBER = (_BOX + f"border-{colour}-700 bg-{colour}-50" for colour in ("red", "green", "amber"))

_TO_READ_S = 2.0                                            # nobody can have read what came up less than that ago

_IS_ALL_REPLACED = "({target}) => emit(target.selectionStart === 0 && target.selectionEnd === target.value.length)"


def _is_read(since: float) -> bool:
    """Whether the user can have read by now what stands on the page ``since`` then.

    Something can come up while a stiff hand still holds a button down, or before it presses a second time, and it can
    push another button under the pointer. The press that arrives then is no answer to it.
    """
    return monotonic() - since >= _TO_READ_S


class Answer:
    """What the program says at one place of the page. It stays there until the user tries again."""

    def __init__(self) -> None:
        self._box = ui.column().props("role=alert")
        self.clear()

    def clear(self) -> None:
        self._box.clear()
        self._box.set_visibility(False)

    def say(self, text: str | Refused, ways_on: dict[str, Callable] | None = None, look: str = RED,
            scroll: bool = True) -> None:
        """``ways_on`` are buttons below the text; they do nothing before it can have been read. Without ``scroll`` the
        user is left where they are."""
        since = monotonic()
        self._box.clear()
        self._box.classes(look, remove=f"{RED} {GREEN} {AMBER}").set_visibility(True)
        with self._box:
            ui.label(re.sub(r" \(in the command: [^)]*\)", "", str(text)))
            if ways_on:
                with ui.row().classes("gap-3"):
                    for words, way in ways_on.items():
                        ui.button(words, on_click=lambda way=way: _is_read(since) and way()).props(BUTTON)
        if scroll:
            bring_into_sight(self._box)


class Question:
    """What a picture shows now, in words, and a button for each answer; the first one is the usual answer.

    The buttons do nothing before the words can have been read, and the words are new whenever they change. So a
    second press of a stiff finger does not take back the first.
    """

    def __init__(self, answers: dict[str, Callable[[], object]]) -> None:
        self._since, self._words = monotonic(), ()
        with ui.column().classes("w-full gap-2") as self._box:
            self._text = ui.column().classes("w-full gap-1").props("aria-live=polite")
            with ui.row().classes("gap-3"):
                for number, (words, answer) in enumerate(answers.items()):
                    ui.button(words, on_click=lambda answer=answer: _is_read(self._since) and answer()) \
                        .props(BUTTON if number == 0 else BUTTON + " outline")
        self._box.set_visibility(False)

    def ask(self, *sentences: str) -> None:
        if sentences != self._words or not self._box.visible:
            self._since, self._words = monotonic(), sentences
            self._text.clear()
            with self._text:
                for sentence in sentences:
                    ui.label(sentence)
        self._box.set_visibility(True)

    def hide(self) -> None:
        self._box.set_visibility(False)


class Sizes:
    """Fields for a size, one for each of its ``numbers`` (marker and label), and an answer below them.

    ``on_begin`` gets the marker of a field in which somebody types, and whether that replaces all that stood there.
    ``on_typed`` gets it together with what stands there, after a pause and when the field is left.
    They are never closed, for a key that is pressed while they open would be lost, and 17.4 would become 7.4.
    """

    def __init__(self, numbers: dict[str, str], on_begin: Callable[[str, bool], None],
                 on_typed: Callable[[str, str], Awaitable[None] | None]) -> None:
        self._fields = {}
        with ui.row().classes("w-full no-wrap gap-3"):
            for marker, label in numbers.items():                               # the debounce ends when it is left
                self._fields[marker] = field = ui.input(label).classes("grow text-xl").mark(marker) \
                    .props("outlined stack-label inputmode=decimal suffix=mm autocomplete=off debounce=1000")
                field.on("beforeinput", lambda e, marker=marker: on_begin(marker, e.args), js_handler=_IS_ALL_REPLACED)
                for listen in (field.on_value_change, partial(field.on, "blur", args=[])):
                    listen(lambda marker=marker, field=field: on_typed(marker, text_in(field)))
        self.answer = Answer()

    def empty(self, *markers: str) -> None:
        for marker in markers:
            empty(self._fields[marker])

    def focus(self) -> None:
        next(iter(self._fields.values())).run_method("focus")


class OneOf(ui.toggle):
    """The answers to a question, as buttons of which one is chosen, or none yet. ``asks`` names it to a screen reader.

    What has the cursor gets a ring round it. Quasar shades such a button grey, and then it looks like the chosen one.
    """

    def __init__(self, asks: str, options: dict[str, str],
                 on_change: Callable[[events.ValueChangeEventArguments], None]) -> None:
        super().__init__(options, on_change=on_change)
        self.props(f'{BUTTON} text-color=primary role=group tabindex=-1 aria-label="{asks}"').classes(
            "[&_button]:[border:1px_solid] [&_.q-focus-helper]:hidden [&_button:focus-visible]:z-10 "
            "[&_button:focus-visible]:[outline:4px_solid_#0f172a]! [&_button:focus-visible]:[outline-offset:2px]! "
            "focus:[outline:4px_solid_#0f172a]! focus:[outline-offset:2px]!")
        self.on("keydown.space.self.prevent", js_handler="() => {}")            # it would scroll the page

    def focus(self) -> None:
        """Put the cursor on the question, and on none of the answers. Tab leads to the first one.

        Somebody who presses Enter twice, or holds it a little long, would give that answer without having seen it.
        """
        with self:
            ui.run_javascript(f"getHtmlElement({self.id})?.focus()")


class _Slider(ui.slider):
    """One that moves in the browser at once, like the text fields.

    The usual one waits for the server to set it. When that is slower than a key that is held down, an answer of some
    presses ago puts it back, and those presses are lost.
    """

    LOOPBACK = False


class Stepper:
    """An angle in whole degrees. It is set with two large buttons, or with the slider between them.

    With a ``heading`` of its own it is a part of the page.
    """

    def __init__(self, name: str, steps: range, value: float, on_change: Callable[[int], None],
                 heading: str | None = None) -> None:
        self._title, self._on_change, marker = heading or name, on_change, name.lower()
        with ui.column().classes("w-full gap-1" if heading else "w-full gap-0"):
            self._shown = ui.label().classes(HEADING if heading else SUBHEADING)
            with ui.row().classes("w-full no-wrap items-center gap-5"):
                less, more = (partial(self._step, by, steps) for by in (-steps.step, steps.step))
                ui.button(icon="remove", on_click=less).props(f'{BUTTON} padding=sm aria-label="{name}: less"') \
                    .classes("w-14").mark(f"{marker}-less")
                self._slider = _Slider(min=steps[0], max=steps[-1], step=steps.step, value=value,
                                       on_change=self._moved).mark(marker).classes("grow") \
                    .props(f'markers thumb-size=28px track-size=8px aria-label="{name}"')
                ui.button(icon="add", on_click=more).props(f'{BUTTON} padding=sm aria-label="{name}: more"') \
                    .classes("w-14").mark(f"{marker}-more")
        self._say()

    def _step(self, by: int, steps: range) -> None:
        self._slider.value = min(max(self._slider.value + by, steps[0]), steps[-1])

    def _moved(self) -> None:
        self._say()
        self._on_change(int(self._slider.value))

    def _say(self) -> None:
        self._shown.set_text(f"{self._title}: {self._slider.value:g}°")


def text_in(field: ui.input) -> str:
    return (field.value or "").strip()


def empty(field: ui.input) -> None:
    """Empty the field, but not under the hands of somebody who types in it: a digit would get lost.

    Only the browser knows where the cursor is and what has just been typed, so it does this, and sends the change like
    any other. A field with the cursor in it has to be emptied once it is left.
    """
    if field.value:
        with field:
            ui.run_javascript(f"const field = getElement({field.id}), known = {json.dumps(field.value)}; "
                              f"const input = getHtmlElement({field.id}); "
                              "if (input !== document.activeElement && input?.value === known) field.inputValue = '';")


def bring_into_sight(element: ui.element) -> None:
    """Scroll as far as needed, for it may be below the window's edge.

    Of several that are asked for at once only the last one counts. It would find its element still in sight, and do
    nothing, while the way to another one has just begun.
    """
    with element.classes("scroll-my-4"):
        ui.run_javascript("clearTimeout(window.scrollsSoon); window.scrollsSoon = setTimeout(() => "
                          f"getHtmlElement({element.id})?.scrollIntoView({{block: 'nearest', behavior: 'smooth'}}), "
                          "100)")


class Notes:
    """What the user has to know, one frame for each note."""

    def __init__(self) -> None:
        self._box = ui.column().classes("w-full gap-3")
        self._since: dict[str, float] = {}                  # when each of them came up

    @property
    def read(self) -> set[str]:
        """Those that the user can have read by now."""
        return {note for note, since in self._since.items() if _is_read(since)}

    def show(self, notes: tuple[str, ...], scroll: bool = False) -> None:
        """With ``scroll`` a new one is brought into sight."""
        now, is_new = monotonic(), not {*notes} <= {*self._since}
        self._since = {note: self._since.get(note, now) for note in notes}
        self._box.clear()
        with self._box:
            for note in notes:
                ui.label(note).classes(AMBER)
        if scroll and is_new:
            bring_into_sight(self._box)
