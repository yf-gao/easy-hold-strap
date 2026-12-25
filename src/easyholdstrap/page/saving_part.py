"""The part of the page in which a utensil gets its name and is saved.

Saving waits until the page has looked at all that stands on it. A utensil that is there already is only replaced after
a question, and that question belongs to one name. So is one with notes that nobody can have read yet.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from functools import partial

from nicegui import ui

from easyholdstrap.errors import Refused
from easyholdstrap.page import work
from easyholdstrap.page.fields import AMBER, BUTTON, GREEN, SUBHEADING, Answer, empty, text_in
from easyholdstrap.page.state import Setup
from easyholdstrap.utensil import Taken

SAVE = "Save utensil"


class SavingPart:
    """``look`` goes on until the page has seen all that stands on it. ``read`` are the notes about the clicks and
    the sizes that the user can have read by now."""

    def __init__(self, setup: Setup, works: work.Works, look: Callable[[], Awaitable[None]],
                 read: Callable[[], set[str]], on_change: Callable[[], None],
                 on_saved: Callable[[], None]) -> None:
        self.setup, self._works, self._look, self._read = setup, works, look, read
        self._on_change, self._on_saved = on_change, on_saved
        self._is_busy = False
        self._says_saved: bool | None = None                # or that it was, before the last change; or nothing of it

    def add_fields(self) -> None:
        ui.label("Keep it").classes(SUBHEADING)
        self._name = ui.input("Name", placeholder="for example: my fork", on_change=self._named).mark("name") \
            .classes("w-full text-xl").props("outlined autocomplete=off debounce=300").on("blur", self.refresh, args=[])
        self._button = ui.button(SAVE, icon="save", on_click=lambda: self._save()).props(BUTTON).classes("w-full")
        self._answer = Answer()

    def refresh(self) -> None:
        """Show no name and no answer that belong to an earlier state of the page."""
        if text_in(self._name) and not self.setup.name:
            empty(self._name)
        if self._says_saved not in (None, self.setup.is_saved):
            was_saved = self._says_saved
            self.clear()
            if was_saved and self.setup.saved and self.setup.saved.is_there:
                self._say_outdated(scroll=False)

    def clear(self) -> None:
        self._says_saved = None
        self._answer.clear()

    def _named(self) -> None:
        """Take the name. What was said or asked was about the one before."""
        if self.setup.name != text_in(self._name):
            self.setup.name = text_in(self._name)
            self.clear()
            self._on_change()

    async def _save(self, replaces: str | None = None) -> None:
        """``replaces`` is the name that the user was asked about, and has agreed to give to this utensil."""
        if self._is_busy:
            return
        self._is_busy = True
        self._button.props("loading")
        self.clear()
        try:
            await self._keep(replaces)
        except Taken as taken:
            self._ask(taken)
        except Refused as refusal:
            self._answer.say(refusal)
        finally:
            self._is_busy = False
            self._button.props(remove="loading")

    async def _keep(self, replaces: str | None) -> None:
        setup, read = self.setup, self._read()
        await self._look()
        setup.check_ready()
        if not {*setup.notes} <= read:
            self._answer.say("This is not saved yet. First read what is new in the yellow frame above. Do you want to "
                             "keep the utensil as it is?",
                             {"Save it as it is": partial(self._save, replaces)}, AMBER)
            return
        utensil, may_replace = setup.claim(replaces)
        try:
            kept = await self._works.do(work.keep, utensil, may_replace)
        except Refused:
            setup.not_kept()
            raise
        setup.kept(kept)
        if setup.saved and not setup.is_saved:
            self._say_outdated()
        else:                                               # it is, or there is another model on the page by now
            self._answer.say(f"“{utensil.name}” is saved. From now on you find it in the list of utensils. To add "
                             "another one, load its 3D model.", look=GREEN)
            self._says_saved = setup.is_saved or None
        self._on_saved()
        self._on_change()

    def _say_outdated(self, scroll: bool = True) -> None:
        self._says_saved = False
        self._answer.say(f"“{self.setup.saved.utensil.name}” was saved, but without your last change. Press “{SAVE}” "
                         "once more.", look=AMBER, scroll=scroll)

    def _ask(self, taken: Taken) -> None:
        if taken.name != self.setup.name:                   # it was changed while another program took the earlier one
            self._answer.say(f"“{taken.name}” was not saved, for there is a utensil of this name. Press “{SAVE}” again "
                             "to save it under the new name.")
            return
        self._answer.say(f"There is already a utensil named “{taken.name}”. Replace it?",
                         {"Replace it": partial(self._save, taken.name), "Keep the old one": self.clear}, AMBER)
