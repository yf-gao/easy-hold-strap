"""Starts the ``easyholdstrap`` command on a few of the computer's cores, and leaves the rest to other programs.

That has to come before anything else is loaded: numpy and manifold3d start a thread for each core they may use while
they are loaded. On all cores those threads mostly wait for each other. On four the work is as quick, and takes a
quarter of the processor's time.
"""

from __future__ import annotations

import os
import sys

_CORES = 4


def main() -> int:
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:_CORES])
    from easyholdstrap.cli import main as command
    return command()


if __name__ == "__main__":
    sys.exit(main())
