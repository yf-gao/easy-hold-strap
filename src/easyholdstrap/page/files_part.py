"""The part of the page with the three files to print, in the order in which they are printed.

A file is only made from the holder that stands on the page. If that changes meanwhile, the file is dropped.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from nicegui import ui

from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit
from easyholdstrap.holder import Holder
from easyholdstrap.output import safe_name
from easyholdstrap.page import work
from easyholdstrap.page.fields import AMBER, BUTTON, GREEN, HEADING, Answer, bring_into_sight
from easyholdstrap.page.guide_page import GUIDE_TITLE, GUIDE_URL
from easyholdstrap.page.making import Making, Wanted
from easyholdstrap.page.saving_part import SAVE
from easyholdstrap.page.state import Setup
from easyholdstrap.readme import WARNINGS

PIECES, POCKET, HOLDER = "1. Test pieces", "2. Pocket only", "3. Whole holder"

_PRINTS = {PIECES: "Print these first.", POCKET: "Print it when the test pieces have passed.",
           HOLDER: "Print it when the pocket has passed."}
_READ = "Unpack the file, and read README.txt before you print."
_NEXT = {None: ("Make the test pieces first", f"Press “{PIECES}”. If yours have passed already, press “{POCKET}”."),
         PIECES: ("Print the test pieces, and try them", f"{_READ} When they have passed, press “{POCKET}”."),
         POCKET: ("Print the pocket, and try it", f"{_READ} When it has passed, press “{HOLDER}”."),
         HOLDER: ("Print the holder", f"{_READ} It also says how to put the parts together.")}
_CHANGED = ("Something was changed while the file was being made, so you did not get it. Look at the holder, and then "
            "press the button again.")
_AT_LEAST_S = 1.0                                           # a stiff finger can press twice, and that is one file


@dataclass(frozen=True)
class _Given:
    """A file that the browser got, and what it was made from. The test pieces are the same for every holder."""

    what: str
    file: str
    wanted: Wanted | None = None
    fit: Fit | None = None


def _zip_name(what: str, holder: Holder) -> str:
    """With the hand and the roll, so that two pockets of one utensil can be told apart.

    A minus sign is a word, for it would look like one of the dashes, and some programs replace it.
    """
    roll = f"{holder.roll_deg:g}".replace("-", "minus-")
    return f"easyholdstrap-{what}-{safe_name(holder.utensil.name)}-{holder.hand}-roll-{roll}.zip"


class FilesPart:
    """``on_looked`` is called when a press has looked at what is saved under the name of the utensil on the page."""

    def __init__(self, setup: Setup, works: work.Works, making: Making, on_change: Callable[[], None],
                 on_looked: Callable[[], None]) -> None:
        self.setup, self._works, self._making = setup, works, making
        self._on_change, self._on_looked = on_change, on_looked
        self.busy: str | None = None                        # the button whose file is being made
        self._given: _Given | None = None                   # the last one
        self._said = ""                                     # what the answer tells about it, if it does

    def add_fields(self) -> None:
        with ui.column().classes("w-full gap-3"):
            ui.label("4  Files").classes(HEADING)
            self._about = ui.label()
            self._buttons = {}
            for what, when in _PRINTS.items():
                with ui.row().classes("w-full no-wrap items-center gap-4"):
                    self._buttons[what] = ui.button(what, on_click=partial(self._press, what)) \
                        .props(f"{BUTTON} align=left").classes("w-56 shrink-0")
                    ui.label(when)
            self._answer = Answer()
            ui.label("The guide says how to try each print, and what to do if something does not fit.")
            ui.button(f"Open the guide “{GUIDE_TITLE}”", icon="open_in_new") \
                .props(f"{BUTTON} outline href={GUIDE_URL} target=_blank")
            ui.label(WARNINGS).classes("font-semibold")

    # ---- what stands there

    def to_do(self) -> tuple[str, str]:
        """The one thing to do next here, and how."""
        return _NEXT[self._given.what if self._given and not self._is_outdated() else None]

    def come_into_sight(self) -> None:
        bring_into_sight(self._buttons[PIECES])

    def refresh(self) -> None:
        self._about.set_text(self._what_there_is())
        for what, button in self._buttons.items():
            button.props(add="loading") if what == self.busy else button.props(remove="loading")
            button.set_enabled(self.busy in (None, what) and (what == PIECES or self._making.for_files is not None))
        if self._said and self._making.due() is None and self._about_given()[0] != self._said:
            self._say_given(scroll=False)

    def _what_there_is(self) -> str:
        """Which holder the files are for, or what has to come before there is one."""
        setup, made = self.setup, self._making.now
        both = f"“{POCKET}” and “{HOLDER}”"
        if setup.ready is None:
            return f"{both} wait until your fork or spoon is saved, or chosen from the list."
        if missing := setup.missing():
            return both + {("hand", "palm"): " wait until you have chosen the hand, and typed the width of your palm.",
                           ("hand",): " wait until you have chosen the left or the right hand.",
                           ("palm",): " wait for the width of your palm."}[tuple(missing)]
        if made is None:
            return "The holder is being made …"
        if made.refusal:
            return "There is no pocket and no holder to print. Read the text in the red frame."
        return (f"For “{setup.ready.name}”: {setup.hand} hand, palm {setup.palm_width_mm:g} mm, roll "
                f"{setup.roll_deg:g}°.")

    def _is_outdated(self) -> bool:
        """Whether the last file was made from another holder than the one that stands on the page now."""
        given, now = self._given, self._making.now
        return given.wanted is not None and (given.wanted != self._making.wanted()
                                             or bool(now and now.holder) and given.fit != now.holder.fit)

    def _about_given(self) -> tuple[str, str]:
        """What there is to say about the last file now, and its look."""
        file = f"“{self._given.file}”"
        if not self._is_outdated():
            return f"{file} goes to the folder in which your browser puts downloads. {_READ}", GREEN
        said = f"{file} is for the holder before your last change."
        if self._making.for_files:
            said += " If you want to print the one that you see now, press the button again."
        return said, AMBER

    def _say_given(self, scroll: bool = True) -> None:
        self._said, look = self._about_given()
        self._answer.say(self._said, look=look, scroll=scroll)

    # ---- one file

    async def _press(self, what: str) -> None:
        if self.busy:
            return
        pressed_at, self.busy, self._said = time.monotonic(), what, ""
        self._answer.clear()
        self._on_change()
        try:
            await self._give(what)
        except Refused as refusal:
            self._answer.say(refusal)
        finally:
            self._on_change()
            await asyncio.sleep(pressed_at + _AT_LEAST_S - time.monotonic())
            self.busy = None
            self._on_change()

    def _replaced(self, replaced: work.Replaced) -> Refused:
        """Go by what is saved now, and say what the user can do."""
        name, is_in_work = self.setup.ready.name, self.setup.chosen is None
        self.setup.replaced(replaced.now)
        self._on_looked()
        if not is_in_work:
            return replaced
        if replaced.now is None:
            return Refused(f"The files of “{name}” are gone or damaged, so nothing can be made from them. To save it "
                           f"once more, press “{SAVE}” again.")
        return Refused(f"Another utensil was saved as “{name}” meanwhile, in another window or with a command. To use "
                       f"that one, choose it in the list of utensils. To use yours, press “{SAVE}” again.")

    async def _give(self, what: str) -> None:
        """Make the file, and let the browser have it."""
        made, holder = self._making.now, self._making.for_files
        if what == PIECES:
            content, given = await self._works.do(work.pack_test_pieces), _Given(what, "easyholdstrap-test-pieces.zip")
        elif holder is None:
            raise Refused(_CHANGED)
        else:
            name, pack = {POCKET: ("pocket", work.pack_pocket), HOLDER: ("holder", work.pack_holder)}[what]
            try:
                content = await self._works.do(pack, holder)
            except work.Outdated:
                self._making.forget()
                raise
            except work.Replaced as replaced:
                if made is self._making.now:
                    raise self._replaced(replaced) from replaced
            if made is not self._making.now:
                raise Refused(_CHANGED)
            self._on_looked()
            given = _Given(what, _zip_name(name, holder), made.wanted, holder.fit)
        ui.download.content(content, given.file)
        self._given = given
        self._say_given()
