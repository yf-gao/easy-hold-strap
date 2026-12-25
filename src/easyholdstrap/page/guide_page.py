"""The guide for the three prints as a page of its own, to be read beside the other one."""

from __future__ import annotations

import re
from pathlib import Path

from nicegui import ui

from easyholdstrap.page.fields import AMBER
from easyholdstrap.readme import GUIDE

GUIDE_URL, GUIDE_TITLE = "/print-results", "Print results"

_FILE = Path(__file__).parents[3] / GUIDE
_LINK_TO_A_FILE = re.compile(r"\[([^]]*)\]\((?!https?:)[^)]*\)")                 # which this page cannot open


def show_guide() -> None:
    with ui.column().classes("w-full max-w-[60rem] mx-auto p-4 text-lg"):
        ui.label(f"To write down your results, open the file {GUIDE} in the folder of easyholdstrap, or print this "
                 "page.").classes(AMBER)
        ui.markdown(_LINK_TO_A_FILE.sub(r"\1", _FILE.read_text(encoding="utf-8"))) \
            .classes("w-full [&_pre]:whitespace-pre-wrap [&_table]:block [&_table]:overflow-x-auto")
