"""The part of the page in which a utensil is clicked and measured, or a saved one is chosen.

An answer stands where the user has just been, and only the two clicks need the mouse.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from functools import partial

from nicegui import ui

from easyholdstrap.errors import Refused
from easyholdstrap.page import work
from easyholdstrap.page.fields import (AMBER, BUTTON, HEADING, SUBHEADING, Answer, Notes, Question, Sizes,
                                       bring_into_sight)
from easyholdstrap.page.food_side import FoodSideExamples
from easyholdstrap.page.held_view import Held, HeldView
from easyholdstrap.page.loading_part import LoadingPart
from easyholdstrap.page.measured import FIELDS, MARKS, Elsewhere
from easyholdstrap.page.saving_part import SavingPart
from easyholdstrap.page.state import POINTS, Point, Setup
from easyholdstrap.page.steps import way_words
from easyholdstrap.page.view import COLOURS, PickView, Shown, place_label, point_marks
from easyholdstrap.reading import Cleaned
from easyholdstrap.utensil import EXAMPLE, utensil_names

_NEW = ""                                                   # in the list of utensils, where every other one has a name


class UtensilPart:
    """Fills ``setup``, and shows what stands in it. ``on_change`` is called whenever ``to_do`` may be another."""

    def __init__(self, setup: Setup, works: work.Works, on_change: Callable[[], None]) -> None:
        self.setup, self._works, self._on_change = setup, works, on_change
        self._looking = asyncio.Lock()
        self._choices = 0                                   # what comes of an earlier one is dropped
        self._held: Held | None = None                      # the picture of the utensil as it lies now
        self._loading = LoadingPart(setup, works, self._loaded, self.refresh)
        self._saving = SavingPart(setup, works, self._look, self._read_notes, self.refresh, self._list_utensils)

    # ---- how it looks

    def add_fields(self) -> None:
        with ui.column().classes("w-full gap-3"):
            ui.label("1  Utensil").classes(HEADING)
            self.choice = ui.select([_NEW], value=_NEW, label="Which one", on_change=self._chosen) \
                .props("outlined popup-content-class=text-lg").classes("w-full text-lg") \
                .on("popup-show", self._list_opened, args=[]).on("popup-hide", self._maybe_chosen_again, args=[])
            self._about_choice = Answer()
            self._list_utensils()
            with ui.column().classes("w-full gap-3") as self._new:
                self._loading.add_fields()
                self._examples = FoodSideExamples()
        with ui.column().classes("w-full gap-6") as self._own:
            with ui.column().classes("w-full gap-3"):
                self._add_sizes()
            with ui.column().classes("w-full gap-3"):
                self._saving.add_fields()

    def _add_sizes(self) -> None:
        ui.label("Real size").classes(SUBHEADING)
        self._sizes = {"length": Sizes({"length": "Length"}, self._begun, partial(self._typed, "length"))}
        self._click_notes = Notes()                         # it takes the length to see them, and they are best read
                                                            # before the handle is measured
        self._headings = {}
        for mark in MARKS:
            self._headings[mark] = ui.label().classes("font-semibold").style(f"color: {COLOURS[mark]}")
            self._sizes[mark] = Sizes(dict(zip(FIELDS[mark], ("Width", "Thickness"))), self._begun,
                                      partial(self._typed, mark))
        self._size_notes = Notes()

    def _read_notes(self) -> set[str]:
        return self._click_notes.read | self._size_notes.read

    def add_view(self, on_holder: Callable[[], None]) -> None:
        """``on_holder`` shows the holder in place of this view, once there is one for the utensil in work."""
        self._about_clicks = self._outcome = Answer()       # the second one is where the last look was spoken about
        self.view = PickView(self._picked, self._missed)
        self.held = HeldView()                              # in its place, while the page asks how it is to be held
        self._way = Question({"Yes, like this": self._way_is_right, "Turn it over": self._turn_over,
                              "The arrow is on the wrong side": self._food_side_is_other})
        with ui.row().classes("w-full justify-between gap-3"):
            with ui.row().classes("gap-2"):
                self._undo_button, self._again_button = (
                    ui.button(text, on_click=partial(self._click_back, change)).props(BUTTON)
                    for text, change in (("Undo last click", self.setup.undo), ("Start again", self.setup.start_again)))
                self._to_holder = ui.button("Show the holder", on_click=on_holder).props(BUTTON)
            for view in (self.view, self.held):
                with ui.element("div") as view.turn_buttons:
                    view.add_turn_buttons()

    # ---- what to do next

    @property
    def reading(self) -> bool:
        return bool(self._loading.reading)

    def to_do(self) -> tuple[str, str] | None:
        """The one thing to do next here, and how; nothing if there is a finished utensil."""
        setup = self.setup
        if self.reading:
            return "Reading the 3D model …", ("This takes some seconds. For a very large model it can take a minute "
                                              "or more.")
        if setup.ready:
            return None
        if setup.in_doubt:
            return "Which end did you click first?", "Read the text in the red frame, and press one of its two buttons."
        if lacking := setup.lacking():
            return setup.ask_for(lacking[0])
        if setup.refusal:
            return "This does not work yet", "Read the text in the red frame."
        if setup.saved and not setup.saved.is_there:
            return "Save the utensil once more", ("It is not saved any more as it stands here. Or choose one in the "
                                                  "list of utensils.")
        if setup.saved:
            return "Save the utensil once more", ("Your last change is not saved yet. But if you want to add another "
                                                  "utensil, load its 3D model now.")
        return "Give the utensil a name, and save it", "You need to do all this only once for each utensil."

    def refresh(self) -> None:
        """Show what stands in ``setup`` now. A finished utensil needs none of the fields."""
        for part in (self._new, self._own):
            part.set_visibility(self.setup.chosen is None)
        measured, places = self.setup.measured, self.setup.looked and self.setup.looked.places
        void = {*measured.elsewhere()}
        for what, sizes in self._sizes.items():
            sizes.empty(*(name for name in FIELDS[what] if name in void or name not in measured.typed))
        for mark, place in zip(MARKS, places or (None, None)):
            self._headings[mark].set_text(place_label(mark, place) if place else mark.capitalize())
        looks_like = self.setup.guess and self.setup.guess.kind         # not how it is held: they would jump about
        self._examples.show(looks_like, self.setup.has_model and (not self.setup.way_is_right
                                                                  or bool(self.setup.about_clicks)))
        self._show_way()
        self._saving.refresh()
        for button in (self._undo_button, self._again_button):
            button.set_enabled(bool(self.setup.picks))
        self._to_holder.set_visibility(self.setup.is_saved)
        self._on_change()

    def _show_way(self) -> None:
        """While the page asks how the utensil is to be held, its picture on a hand stands in place of the model."""
        setup = self.setup
        asks = setup.has_model and setup.lacking()[:1] == ["way"]
        for view, wanted in ((self.view, not asks), (self.held, asks)):
            view.box.set_visibility(wanted)
            view.turn_buttons.set_visibility(wanted)
        if asks and setup.is_shown_held and setup.is_looked_at and self._held:
            self.held.show(self._held, setup.kind)
            self._way.ask(*way_words(setup.kind, setup.guess.kind, setup.guess.is_sure))
        else:
            self._way.hide()

    # ---- the utensils there are

    def list_again(self) -> None:
        """A press has looked at what is saved, and what stands here can be from before that."""
        self._list_opened()
        self.refresh()

    def _list_opened(self) -> None:
        self._about_choice.clear()
        self._list_utensils()

    def _list_utensils(self) -> None:
        """Show what there is now. A name keeps its place as long as the page is open, and new ones come after it: the
        browser sends the number of the line that was chosen, and that may be one of the list before."""
        known = [name for name in self.choice.options if name not in (_NEW, EXAMPLE)]
        try:
            saved = utensil_names()
        except Refused as refusal:
            saved = known
            self._about_choice.say(refusal)
        self.choice.set_options({_NEW: "New: from a 3D model", EXAMPLE: f"{EXAMPLE} (comes with easyholdstrap)",
                                 **{name: name if name in saved else f"{name} (gone)" for name in [*known, *saved]}})

    async def _chosen(self) -> None:
        self._choices += 1
        if self.choice.value != self._now_chosen():
            self._about_choice.clear()
            self._loading.drop()
            await self._read_chosen()

    async def _maybe_chosen_again(self) -> None:
        """The list was closed. It does not tell when the same name was chosen again, so that one is read again."""
        if self.choice.value == self._now_chosen() != _NEW:
            self._choices += 1
            await self._read_chosen()

    def _now_chosen(self) -> str:
        return self.setup.chosen.name if self.setup.chosen else _NEW

    async def _read_chosen(self) -> None:
        name, now, choice = self.choice.value, self._now_chosen(), self._choices
        try:
            utensil = None if name == _NEW else await self._works.do(work.finished, name, self.setup.chosen)
        except Refused as refusal:
            if not self._is_late(choice):
                self._about_choice.say(refusal)
                self.choice.value = now
            return
        if self._is_late(choice):
            return
        before = self.setup.cleaned
        self.setup.choose(utensil)
        if self.setup.cleaned is not before:
            self._start_with(None)
        self.refresh()

    def _is_late(self, choice: int) -> bool:
        return choice != self._choices or self.view.scene.is_deleted

    # ---- the model in work

    def _loaded(self, cleaned: Cleaned, shown: Shown) -> None:
        self.setup.load(cleaned)
        self.choice.value = _NEW
        self._start_with(shown)
        self.refresh()
        bring_into_sight(self.view.scene)

    def _start_with(self, model: Shown | None) -> None:
        """Nothing that was marked or said is about this model."""
        self.view.show(model)
        self._held = None
        self.held.show(None, None)
        for said in (self._loading, self._saving, self._about_clicks, *(size.answer for size in self._sizes.values())):
            said.clear()
        for notes in (self._click_notes, self._size_notes):
            notes.show(())

    # ---- the clicks

    async def _picked(self, point: Point) -> None:
        if self.setup.next_pick() is None:
            return
        self._about_clicks.clear()
        try:
            self.setup.pick(point)
        except Refused as refusal:
            self._about_clicks.say(refusal)
            return
        self.view.show_marks(self._clicked_marks())
        await self._look(self._about_clicks)

    def _clicked_marks(self) -> dict:
        return point_marks(self.view.shown, {name: self.setup.picks[name] for name in POINTS if name in self.setup.picks})

    def _missed(self) -> None:
        if self.setup.next_pick() is not None:
            self._about_clicks.say("That click was beside the utensil. Click on the utensil itself.")

    async def _click_back(self, change: Callable[[], None]) -> None:
        """Take clicks back, or answer the question about their order."""
        change()
        self._about_clicks.clear()
        self._outcome.clear()
        await self._look(self._outcome)

    def _keep_order(self) -> None:
        self.setup.as_clicked = True

    # ---- the way it is held

    def _way_is_right(self) -> None:
        self.setup.say_way_is_right()
        self.refresh()
        if self.setup.missing()[:1] == ["length"]:
            self._sizes["length"].focus()

    def _turn_over(self) -> None:
        self.setup.turn_over()
        self.refresh()

    async def _food_side_is_other(self) -> None:
        self.setup.food_side_is_other()
        await self._look(self._about_clicks)

    # ---- the sizes

    def _begun(self, name: str, anew: bool) -> None:
        self.setup.measured.begin(name, anew)

    def _typed(self, what: str, name: str, text: str) -> Awaitable[None] | None:
        """Take what stands in this field now, before anything else happens, and then look at it."""
        measured, says = self.setup.measured, self._sizes[what].answer
        was_void = name in measured.elsewhere()
        is_new = self.setup.enter(name, text)
        if was_void and not text or not is_new and name not in measured.elsewhere():
            return None                                     # the page has emptied it, and said why; or it is only left
        says.clear()
        self._say_about(what)
        if says is self._outcome:
            self._say_refusal()                             # it still holds if this changed nothing
        return self._look(says)

    def _say_about(self, what: str) -> None:
        try:
            self.setup.measured.read(what)
        except Elsewhere as refusal:
            self._sizes[what].answer.say(refusal, look=AMBER)
        except Refused as refusal:
            self._sizes[what].answer.say(refusal)

    # ---- looking at all this

    async def _look(self, says: Answer | None = None) -> None:
        """Go on until the page has seen all that stands on it. What is wrong is said where the user last was."""
        if says not in (None, self._outcome) and not self.setup.is_looked_at:
            self._outcome.clear()
            self._outcome = says
        self.refresh()
        async with self._looking:
            while not self.setup.is_looked_at and not self.view.scene.is_deleted:
                await self._look_once()

    async def _look_once(self) -> None:
        now = self.setup.snapshot()
        try:
            look, marks, held = await self._works.do(work.find, now.snapshot(), self.view.shown)
        except Refused as refusal:
            look, marks, held = now.in_vain(refusal), {}, None
        measured, had_marks = self.setup.measured, bool(self.setup.measured.spots)
        if self.view.scene.is_deleted or not self.setup.take(look):
            return
        self.view.show_marks(marks or self._clicked_marks())
        self._held = held
        for mark in measured.spots:                         # what was said about them was about others, or about none
            if not had_marks or {*FIELDS[mark]} & {*measured.elsewhere()}:
                self._sizes[mark].answer.clear()
                self._say_about(mark)
        if self.setup.is_looked_at:
            self._click_notes.show(self.setup.about_clicks, scroll=True)
            self._size_notes.show(self.setup.about_sizes)
            self._say_refusal()
        self.refresh()

    def _say_refusal(self) -> None:
        if self.setup.refusal:
            self._outcome.say(self.setup.refusal, {
                "Swap end and tip": partial(self._click_back, self.setup.swap_ends),
                "The order is right": partial(self._click_back, self._keep_order)} if self.setup.in_doubt else None)
