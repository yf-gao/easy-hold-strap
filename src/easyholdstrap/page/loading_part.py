"""The part of the page that loads the 3D model of a fork or spoon from a file."""

from __future__ import annotations

from collections.abc import Callable

from nicegui import events, ui

from easyholdstrap.errors import Refused
from easyholdstrap.page import work
from easyholdstrap.page.fields import AMBER, BUTTON, Answer, Notes
from easyholdstrap.page.state import Setup
from easyholdstrap.page.view import Shown
from easyholdstrap.reading import EXTENSIONS, MAX_BYTES, Cleaned

UPLOAD = "upload"                                           # a marker, for tests


class LoadingPart:
    """``on_loaded`` gets a model that has been read, and how it is shown."""

    def __init__(self, setup: Setup, works: work.Works, on_loaded: Callable[[Cleaned, Shown], None],
                 on_change: Callable[[], None]) -> None:
        self.setup, self._works, self._on_loaded, self._on_change = setup, works, on_loaded, on_change
        self.reading = ""                                   # the name of the file that is being read
        self._files = 0                                     # what comes of an earlier one is dropped

    def add_fields(self) -> None:
        upload = ui.upload(auto_upload=True, max_file_size=MAX_BYTES, on_upload=self._uploaded, on_rejected=lambda:
                           self._answer.say(f"Choose an {', '.join(EXTENSIONS[:-1])} or {EXTENSIONS[-1]} file of at "
                                            f"most {MAX_BYTES // 10**6} MB.")) \
            .props(f"accept={','.join(EXTENSIONS)}").style("display: none").mark(UPLOAD)
        upload.on("failed", lambda: self._answer.say("The file did not arrive. Try again."), args=[])
        uploader = f"getElement({upload.id}).$refs.qRef"
        for event, forget in (("uploaded", "removeUploadedFiles"), ("failed", "removeQueuedFiles")):
            upload.on(event, js_handler=f"() => {uploader}.{forget}()")         # or it refuses the same file next time
        ui.button("Load a 3D model", icon="folder_open").props(BUTTON).classes("w-full") \
            .on("click", js_handler=f"() => {uploader}.pickFiles()")
        self._answer = Answer()
        self._about = ui.label()
        self._notes = Notes()

    def clear(self) -> None:
        self._answer.clear()
        self._about.set_text("")
        self._notes.show(())

    async def _uploaded(self, e: events.UploadEventArguments) -> None:
        name = e.file.name
        self._files, self.reading = self._files + 1, name
        file = self._files
        self._answer.clear()
        self._on_change()
        try:
            read, why = await self._works.do(work.read, name, await e.file.read()), None
        except Refused as refusal:
            read, why = None, refusal
        if file != self._files or self._about.is_deleted:
            return
        self.reading = ""
        if read is None:
            self._answer.say(why)                           # and the earlier model stays
            self._on_change()
            return
        cleaned, shown = read
        self._on_loaded(cleaned, shown)
        self._about.set_text(f"{name} is loaded. Look at it from both sides: it must be your whole utensil and nothing "
                             "else, no stand and no plate under it.")
        self._notes.show(cleaned.notes)

    def drop(self) -> None:
        """Forget the file that is being read: the user has chosen something else after it, and that is what counts."""
        if self.reading:
            self._answer.say(f"{self.reading} was not loaded, for you chose another utensil meanwhile. Load it again "
                             "if you need it.", look=AMBER)
            self._files, self.reading = self._files + 1, ""
            self._on_change()
