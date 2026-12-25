"""The page: a utensil is loaded, clicked, measured and saved; the holder is seen on the hand, and its files are made.

It is made for somebody who cannot hold a mouse well. The large line at the top always names the one thing to do next.
"""

from __future__ import annotations

import signal
import socket
from contextlib import suppress

from nicegui import app, ui

from easyholdstrap.errors import Refused
from easyholdstrap.page.files_part import FilesPart
from easyholdstrap.page.guide_page import GUIDE_TITLE, GUIDE_URL, show_guide
from easyholdstrap.page.holder_part import HolderPart
from easyholdstrap.page.meshes import MESH_URL, forget_meshes, mesh_folder
from easyholdstrap.page.pressing import COUNTS_EVERY_PRESS
from easyholdstrap.page.state import Setup
from easyholdstrap.page.utensil_part import UtensilPart
from easyholdstrap.page.work import Works
from easyholdstrap.reading import MAX_BYTES

HOST, PORT = "127.0.0.1", 8081

_FRAMING = 2_000_000                                        # an upload is a little larger than its file
_BLUE = "#1259b5"                                           # white letters are easy to read on it
_VIEW = "grow min-w-0 max-lg:h-[80vh] max-lg:shrink-0 gap-2 p-4 no-wrap"


def run(show: bool = True) -> None:
    """Serve the page to this computer until the program is stopped; with ``show``, open it in the browser."""
    if show:
        _begin()
    app.add_middleware(_UploadLimit)
    app.add_static_files(MESH_URL, mesh_folder())
    app.on_shutdown(forget_meshes)
    ui.page(GUIDE_URL, title=GUIDE_TITLE)(show_guide)
    with suppress(KeyboardInterrupt):                       # that is the way to end it
        ui.run(lambda: Page() and None, host=HOST, port=PORT, show=show, reload=False, title="easyholdstrap",
               show_welcome_message=False, reconnect_timeout=30)


def _begin() -> None:
    """Say where the page is, unless it is open already."""
    try:
        socket.create_server((HOST, PORT)).close()
    except OSError as error:
        raise Refused(f"The page cannot be opened, for another program has its address. If easyholdstrap is running "
                      f"already, its page is http://{HOST}:{PORT}; if not, stop that program first.") from error
    if hasattr(signal, "SIGHUP"):                           # the terminal is closed: end as with Ctrl+C, and tidy up
        signal.signal(signal.SIGHUP, lambda *_: signal.raise_signal(signal.SIGTERM))
    print(f"The page of easyholdstrap is http://{HOST}:{PORT}. It opens in your browser, and only this computer can "
          "see it.\nTo stop the program, press Ctrl+C here.")


class _TooLarge(Exception):
    pass


class _UploadLimit:
    """Answers an upload that is too large with 413 before it fills the memory."""

    def __init__(self, inner, most: int = MAX_BYTES + _FRAMING) -> None:
        self.inner, self.most = inner, most

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.inner(scope, receive, send)
            return
        received = 0

        async def limited():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.most:
                raise _TooLarge
            return message

        try:
            announced = dict(scope["headers"]).get(b"content-length", b"0")
            if announced.isdigit() and int(announced) > self.most:
                raise _TooLarge
            await self.inner(scope, limited, send)
        except _TooLarge:
            await send({"type": "http.response.start", "status": 413, "headers": [(b"content-length", b"0")]})
            await send({"type": "http.response.body", "body": b""})


class Page:
    """One open page. Every tab has its own."""

    def __init__(self) -> None:
        self.setup, self.works = Setup(), Works()
        self.utensil = UtensilPart(self.setup, self.works, self._refresh)
        self.holder = HolderPart(self.setup, self.works, self._refresh)
        self.files = FilesPart(self.setup, self.works, self.holder.making, self._refresh, self.utensil.list_again)
        self._asks = 0                                      # the part with the next thing to do
        self._wants_model = False                           # though the utensil is saved: to look at the clicks again
        ui.colors(primary=_BLUE)
        ui.add_body_html(COUNTS_EVERY_PRESS)
        ui.context.client.content.classes("h-screen no-wrap p-0 gap-0 text-lg")
        with ui.row().classes("w-full shrink-0 min-h-[6.5rem] no-wrap items-center gap-5 px-6 py-3 bg-slate-800 "
                              "text-white").props("role=status"):
            self._spinner = ui.spinner(size="3rem", color="white")
            with ui.column().classes("gap-1"):
                self._ask, self._how = ui.label().classes("text-3xl font-semibold"), ui.label().classes("text-lg")
        with ui.element("div").classes("w-full grow min-h-0 flex no-wrap max-lg:flex-col max-lg:overflow-y-auto"):
            with ui.column().classes("w-[31rem] max-lg:w-full shrink-0 lg:overflow-y-auto gap-6 px-6 py-5 no-wrap"):
                self.utensil.add_fields()
                self.holder.add_fields()
                self.files.add_fields()
            with ui.column().classes(_VIEW) as self._model_side:
                self.utensil.add_view(on_holder=lambda: self._look_at_model(False))
            with ui.column().classes(_VIEW) as self._holder_side:
                self.holder.add_view(on_model=lambda: self._look_at_model(True))
        self.utensil.refresh()

    def _refresh(self) -> None:
        """Show what stands in the setup now, and ask for the next thing."""
        self._wants_model &= self.setup.is_saved
        shows_model = self.setup.has_model and (self._wants_model or not self.setup.is_saved)
        self._model_side.set_visibility(shows_model)
        self._holder_side.set_visibility(not shows_model)
        self.holder.refresh()
        self.files.refresh()
        parts = self.utensil, self.holder, self.files
        asks, (ask, how) = next((number, todo) for number, part in enumerate(parts) if (todo := part.to_do()))
        self._lead_on(asks)
        self._ask.set_text(ask)
        self._how.set_text(how)
        self._spinner.set_visibility(self.utensil.reading)

    def _look_at_model(self, wanted: bool) -> None:
        self._wants_model = wanted
        self._refresh()

    def _lead_on(self, asks: int) -> None:
        """Bring the next part into sight when the one before it is done, but never take the user back.

        The files wait for the holder, for its notes stand above them. After a utensil was saved the user has to see
        that it was, so with a palm that was typed earlier nothing moves.
        """
        if asks == 2 and self.holder.making.now is None:
            return
        if asks == self._asks + 1:
            (self.holder if asks == 1 else self.files).come_into_sight()
        self._asks = asks
