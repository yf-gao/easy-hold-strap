"""The slow work of the page. It runs in threads, so that the page goes on answering meanwhile."""

from __future__ import annotations

import traceback
from collections.abc import Callable, Hashable
from pathlib import Path
from tempfile import TemporaryDirectory

from nicegui import background_tasks
from nicegui import run as threads

from easyholdstrap.checks import hand_touches
from easyholdstrap.errors import Refused
from easyholdstrap.fit import load_fit
from easyholdstrap.holder import Holder, build_holder
from easyholdstrap.output import write_holder, write_pocket, write_test_pieces, zipped
from easyholdstrap.page.held_view import Held, held_on_hand
from easyholdstrap.page.holder_view import drawings
from easyholdstrap.page.making import Made, Wanted
from easyholdstrap.page.state import POINTS, Look, Setup
from easyholdstrap.page.view import Mark, Shown, laid_out_marks, point_marks
from easyholdstrap.reading import Cleaned, read_utensil
from easyholdstrap.solid import to_trimesh
from easyholdstrap.utensil import EXAMPLE, Utensil, example_fork, load_utensil, save_utensil


class Outdated(Refused):
    """The holder on the page was made with other clearances than those that are saved now."""


class Replaced(Refused):
    """What is saved under the utensil's name is another one by now: ``now``. Or it is gone or damaged, and there is
    none."""

    def __init__(self, why: str, now: Utensil | None = None) -> None:
        super().__init__(why)
        self.now = now


class Works:
    """Runs the slow work of one page. Give it a ``Setup.snapshot()``, for the page goes on changing its own."""

    def __init__(self) -> None:
        self._running = 0

    @property
    def settled(self) -> bool:
        """Whether no work is running."""
        return not self._running

    async def do(self, work: Callable, *args):
        """The result of ``work``, or ``Refused``, whatever went wrong."""
        self._running += 1
        try:
            return await threads.io_bound(work, *args)
        except Refused:
            raise
        except Exception as error:
            traceback.print_exc()
            raise Refused(f"Something went wrong in easyholdstrap itself ({type(error).__name__}: {error}). Try again, "
                          "or try another 3D model.") from error
        finally:
            self._running -= 1


class Latest:
    """Does ``work`` for what is wanted now, and once more if something else is wanted by the time that it is done.

    ``due`` gives what is wanted and not there yet, or ``None``. ``take`` gets it with what came of it, which can be a
    ``Refused``; after that it must not be due any more.
    """

    def __init__(self, works: Works, work: Callable, due: Callable[[], Hashable | None],
                 take: Callable[[Hashable, object], None]) -> None:
        self._works, self._work, self._due, self._take = works, work, due, take
        self._is_running = False

    def go(self) -> None:
        """Begin, unless it is running already: then it will see for itself what is due."""
        if not self._is_running and self._due() is not None:
            self._is_running = True
            background_tasks.create(self._run(), name="easyholdstrap")

    async def _run(self) -> None:
        try:
            while (wanted := self._due()) is not None:
                try:
                    done = await self._works.do(self._work, wanted)
                except Refused as refusal:
                    done = refusal
                self._take(wanted, done)
        finally:
            self._is_running = False


def read(name: str, content: bytes) -> tuple[Cleaned, Shown]:
    """The 3D model in an uploaded file."""
    with TemporaryDirectory(prefix="easyholdstrap-") as folder:
        file = Path(folder) / f"{Path(name).stem[:60]}{Path(name).suffix}"
        file.write_bytes(content)
        cleaned = read_utensil(file)
    return cleaned, Shown(cleaned.solid)


def find(setup: Setup, shown: Shown) -> tuple[Look, dict[str, Mark], Held | None]:
    """A look at what was clicked and typed, the marks for all that was taken of it, and the picture of the utensil on
    a hand."""
    look = setup.look()
    marks = point_marks(shown, {name: point for name, point in setup.picks.items() if name in POINTS})
    if look.lying is None:
        return look, marks, None
    marks |= laid_out_marks(shown, setup.cleaned.solid, look.lying, setup.picks, look.places)
    return look, marks, held_on_hand(look.lying)


def keep(utensil: Utensil, may_replace: bool) -> Utensil:
    """Save it, and give back what every later holder for it is made from: the utensil as its files have it."""
    save_utensil(utensil, may_replace)
    return load_utensil(utensil.name)


def finished(name: str, known: Utensil | None = None) -> Utensil:
    """What is saved under this name now, or the example. It is ``known`` itself if that is still the same."""
    now = example_fork() if name == EXAMPLE else load_utensil(name)
    return known if known is not None and _of(known) == _of(now) else now


def _of(utensil: Utensil) -> tuple:
    """All that makes a utensil, to compare it with another one that was read from its files."""
    mesh = to_trimesh(utensil.solid)
    return utensil.name, utensil.kind, utensil.length_mm, mesh.vertices.tobytes(), mesh.faces.tobytes()


def make(wanted: Wanted) -> Made:
    """The holder that is wanted, with the clearances as they are saved now, or why there can be none."""
    fit = load_fit()
    try:
        holder = build_holder(wanted.utensil or example_fork(), hand=wanted.hand, palm_width_mm=wanted.palm_width_mm,
                              roll_deg=wanted.roll_deg, fit=fit)
    except Refused as refusal:
        return Made(wanted, refusal=refusal)
    return Made(wanted, holder, drawings(holder))


def touches(wanted: tuple[Holder, int, int]) -> list[str]:
    """What of this holder touches the hand at this swing and tilt."""
    return hand_touches(*wanted)


def pack_test_pieces() -> bytes:
    return zipped(write_test_pieces, load_fit())


def pack_pocket(holder: Holder) -> bytes:
    return _packed(write_pocket, holder)


def pack_holder(holder: Holder) -> bytes:
    return _packed(write_holder, holder)


def _packed(write: Callable, holder: Holder) -> bytes:
    """The files of this holder as one zip; or ``Outdated`` or ``Replaced``, if the commands would write others now."""
    if load_fit() != holder.fit:
        raise Outdated("The clearances have been changed since this holder was made, so it is made again with the new "
                       "ones. Look at it, and then press the button again.")
    utensil = holder.utensil
    try:
        now = finished(utensil.name, utensil)
    except Refused as why:
        raise Replaced(str(why)) from why
    if now is not utensil:
        raise Replaced(f"“{utensil.name}” was replaced by another one of this name, in another window or with a "
                       "command. That one is on the page now. Look at it, and then press the button again.", now)
    return zipped(write, holder)
