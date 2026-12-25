"""The part of the page for the hand and the angles, with the holder as it sits on that hand.

The hand, the palm and the roll change the holder, so it is made again. Swing and tilt only move what is drawn, and tell
what would touch the hand.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from nicegui import events, ui

from easyholdstrap.errors import Refused
from easyholdstrap.holder import HIGHEST_LIMIT, HANDLE_LIMIT
from easyholdstrap.motion import SWINGS, TILTS
from easyholdstrap.page import work
from easyholdstrap.page.fields import AMBER, BUTTON, HEADING, Answer, Notes, OneOf, Sizes, Stepper, bring_into_sight
from easyholdstrap.page.holder_view import TOUCHING, HolderView
from easyholdstrap.page.making import USUAL_HAND, USUAL_PALM_MM, Made, Making, Wanted
from easyholdstrap.page.state import Setup
from easyholdstrap.pocket import ROLL_RANGE
from easyholdstrap.readme import NEW_POCKET, SWING, TILT, heights, touch

FOOD_SIDE = {                                               # by the kind of what is held, see ``Utensil.pokes``
    "fork": "The food side of a fork faces away from your palm. When you eat, your palm looks down, so the tines point "
            "down, to stick into the food.",
    "spoon": "The food side of a spoon faces your palm. When you eat, your palm looks down, so the food side looks up."}
WHICH_ROLL = ("If your palm looks down when you eat, keep the roll at 0. If it looks half sideways, 0 is right for a "
              "handle that points across your palm (swing 0 to 20), and about -20 for one that points further toward "
              "your fingers. If you eat both ways, keep 0 and a swing of 0 to 20.")

_ROLLS = range(ROLL_RANGE[0], ROLL_RANGE[1] + 1, 5)


class HolderPart:
    """``on_change`` is called whenever something was typed or chosen here, or a holder was made. See ``making``."""

    def __init__(self, setup: Setup, works: work.Works, on_change: Callable[[], None]) -> None:
        self.setup, self._on_change = setup, on_change
        self.making = Making(setup)
        self._maker = work.Latest(works, work.make, self._due, self._made)
        self._feeler = work.Latest(works, work.touches, self._to_feel, self._felt)
        self._shown: Made | None = None
        self._felt_at: tuple | None = None                  # what was looked at last for touching the hand
        self._palm_text = ""

    # ---- how it looks

    def add_fields(self) -> None:
        with ui.column().classes("w-full gap-3") as self.hand_fields:
            ui.label("2  Hand").classes(HEADING)
            with ui.row().classes("w-full no-wrap items-start gap-4"):
                self._hands = OneOf("Left or right hand", {"left": "Left", "right": "Right"}, self._hand_chosen) \
                    .mark("hand")
                with ui.column().classes("grow gap-3"):
                    self.palm = Sizes({"palm": "Width of the palm"}, lambda *_: None, self._palm_typed)
        with ui.column().classes("w-full gap-3"):
            Stepper("Roll", _ROLLS, self.setup.roll_deg, partial(self._set, "roll_deg"), heading="3  Roll")
            ui.label(f"Roll turns the fork or spoon about its own handle. {NEW_POCKET}")
            ui.label(WHICH_ROLL)
            self._refusal = Answer()
            with ui.column().classes("w-full gap-3") as self._about:
                self._heights = ui.label()
                self._notes = Notes()

    def add_view(self, on_model: Callable[[], None]) -> None:
        """``on_model`` shows the utensil's 3D model in place of this view."""
        self.view = HolderView()
        with self.view.corner:
            self._caption = ui.label().classes("px-3 py-2 rounded bg-white/80")
            self._touching = ui.column().classes("w-full gap-2").props("aria-live=polite")
        with self.view.box:
            with ui.column().classes("absolute-full items-center justify-center gap-3 bg-white/60") as self._veil:
                ui.spinner(size="3rem")
                ui.label("Making the holder …").classes("text-xl font-semibold")
            self._nothing = ui.label("There is no holder to show. Read the text in the red frame.") \
                .classes("absolute-center text-xl font-semibold bg-white/80 rounded p-3")
        self._food_side = ui.label()
        with ui.row().classes("w-full justify-between gap-3"):
            self.view.add_turn_buttons()
            self._to_model = ui.button("Show my 3D model", on_click=on_model).props(BUTTON + " outline")
        with ui.row().classes("w-full no-wrap gap-8"):
            for name, steps, what in (("swing_deg", SWINGS, SWING), ("tilt_deg", TILTS, TILT)):
                with ui.column().classes("grow basis-0 gap-0"):
                    Stepper(what.split()[0], steps, getattr(self.setup, name), partial(self._turn, name))
                    ui.label(what).classes("text-base leading-snug")
        ui.label("Swing and tilt are a preview only: this changes no file. You set both on the finished holder.")

    # ---- what the user does

    def _set(self, what: str, value: str | int) -> None:
        setattr(self.setup, what, value)
        self._on_change()

    def _hand_chosen(self, e: events.ValueChangeEventArguments) -> None:
        is_first, self.setup.hand = self.setup.hand is None, e.value
        self._on_change()
        if is_first and self.setup.ready and self.setup.palm_width_mm is None:
            self.palm.focus()

    def _palm_typed(self, _, text: str) -> None:
        if text == self._palm_text:                         # the field was only left
            return
        self._palm_text = text
        self.palm.answer.clear()
        try:
            self.setup.enter_palm(text)
        except Refused as refusal:
            self.palm.answer.say(refusal)
        self._on_change()

    def _turn(self, joint: str, value: int) -> None:
        setattr(self.setup, joint, value)
        self._pose()

    def _try_again(self) -> None:
        self.making.forget()
        self._on_change()

    # ---- what comes of it

    def to_do(self) -> tuple[str, str] | None:
        """The one thing to do next here, and how; nothing if there is a holder for this hand."""
        if missing := self.setup.missing():
            return self.setup.ask_for(missing[0])
        if self.making.now and self.making.now.refusal:
            return "This holder cannot be made", "Read the text in the red frame."
        return None

    def come_into_sight(self) -> None:
        (self._hands if self.setup.hand is None else self.palm).focus()
        bring_into_sight(self.hand_fields)

    def refresh(self) -> None:
        """Show the holder for what stands on the page now, or have it made."""
        made = self.making.now
        self._caption.set_text(" ".join(self._what_is_shown()))
        self._caption.set_visibility(bool(self._caption.text))
        self._veil.set_visibility(made is None)
        self._to_model.set_visibility(self.setup.has_model)
        if made is not self._shown:
            self._shown = made
            self._show(made)
        self._maker.go()

    def _what_is_shown(self) -> list[str]:
        said = []
        if self.setup.ready is None:
            said.append("This is an example, with the fork that comes with easyholdstrap.")
        hand, palm = self.setup.hand, self.setup.palm_width_mm
        if hand is None and palm is None:
            said.append(f"It is on a {USUAL_HAND} hand with a palm {USUAL_PALM_MM:g} mm wide, until you give yours.")
        elif hand is None:
            said.append(f"It is on a {USUAL_HAND} hand, until you choose yours.")
        elif palm is None:
            said.append(f"The hand has a palm {USUAL_PALM_MM:g} mm wide, until you type yours.")
        return said

    def _show(self, made: Made | None) -> None:
        self._refusal.clear()
        self._nothing.set_visibility(bool(made and made.refusal))
        self._about.classes(add="invisible") if made is None else self._about.classes(remove="invisible")
        if made is None:                                    # what is drawn stays behind the veil, and nothing jumps
            return
        self.view.show(made.holder, made.drawn)
        self._food_side.set_text(FOOD_SIDE[made.holder.utensil.kind] if made.holder else "")
        if made.holder:
            self._heights.set_text(f"{heights(made.holder)} The aim is at most {HANDLE_LIMIT:g} mm and "
                                   f"{HIGHEST_LIMIT:g} mm.")
            self._notes.show(made.holder.notes)
            self._pose()
        else:
            self._heights.set_text("")
            self._notes.show(())
            self._say_touching([])
            self._refusal.say(made.refusal, {"Try again": self._try_again})

    def _pose(self) -> None:
        if self._shown and self._shown.holder:
            self.view.pose(self._shown.holder, self.setup.swing_deg, self.setup.tilt_deg)
            self._feeler.go()

    # ---- what touches the hand

    def _to_feel(self) -> tuple | None:
        """The holder and the angles, if they have still to be looked at."""
        if self.view.scene.is_deleted or not self._shown or not self._shown.holder:
            return None
        now = self._shown.holder, self.setup.swing_deg, self.setup.tilt_deg
        return None if now == self._felt_at else now

    def _felt(self, at: tuple, touching: list[str] | Refused) -> None:
        self._felt_at = at
        if self._shown and at[0] is self._shown.holder:
            self._say_touching(touching)

    def _say_touching(self, touching: list[str] | Refused) -> None:
        said = [str(touching)] if isinstance(touching, Refused) else [
            touch(name, self._shown.holder.utensil.kind, "here") for name in touching]
        self.view.paint([] if isinstance(touching, Refused) else touching)
        self._touching.clear()
        with self._touching:
            for sentence in said:
                with ui.row().classes(f"{AMBER} no-wrap items-center"):
                    ui.element("div").classes("w-4 h-4 shrink-0 rounded-sm").style(f"background: {TOUCHING}")
                    ui.label(sentence)

    # ---- making it

    def _due(self) -> Wanted | None:
        return None if self.view.scene.is_deleted else self.making.due()

    def _made(self, wanted: Wanted, made: Made | Refused) -> None:
        if self.view.scene.is_deleted:
            return
        if isinstance(made, Refused):
            made = Made(wanted, refusal=made)
        self.making.take(made)
        self._on_change()
