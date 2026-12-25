"""No test reads or changes the clearances the owner has saved, and no test process takes the whole computer."""

from __future__ import annotations

import os

import pytest


def pytest_configure(config):
    """Keeps this process on four cores, or on two of its own if there are several (``-n 6``).

    On all of them the threads of manifold mostly wait for each other. The process that only starts the others is left
    alone, for they would inherit its cores.
    """
    worker = getattr(config, "workerinput", None)
    if not hasattr(os, "sched_setaffinity") or worker is None and config.getoption("numprocesses", None):
        return
    cores = sorted(os.sched_getaffinity(0))
    first, few = (0, 4) if worker is None else (2 * int(worker["workerid"].removeprefix("gw")), 2)
    os.sched_setaffinity(0, {cores[(first + i) % len(cores)] for i in range(few)})


@pytest.fixture(autouse=True)
def easyholdstrap_home(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("EASYHOLDSTRAP_HOME", str(home))
    return home
