"""The page as NiceGUI's ``user`` fixture starts it for every test (``main_file`` in pyproject.toml).

In such a run ``ui.run`` only sets the page up: no server starts and no browser opens.
"""

from easyholdstrap.page.app import run

run(show=False)
