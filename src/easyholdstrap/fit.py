"""The printing clearances the owner has tuned for their printer, and the file that keeps them.

They are the only sizes of the joint that change from one holder to the next. Lengths are in mm.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from easyholdstrap.errors import Refused

# With more than 0.6 round the handle, the pocket's clamp can be shut before it holds it (tests/test_pocket.py).
RANGES_MM = {"thread_mm": (0.1, 0.8), "teeth_mm": (0.0, 0.5), "key_mm": (0.1, 1.0), "handle_mm": (0.2, 0.6)}


@dataclass(frozen=True)
class Fit:
    thread_mm: float = 0.3          # between the screw's thread and its hole, on the radius
    teeth_mm: float = 0.15          # between a ridge's crest and the other ring, when the joint is closed
    key_mm: float = 0.4             # the key's hexagon is this much narrower, across its flats, than the socket
    handle_mm: float = 0.5          # around the utensil's handle in the pocket

    def __post_init__(self) -> None:
        for name, (low, high) in RANGES_MM.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
                raise Refused(f"{name} is {value!r}; choose a number from {low:g} to {high:g} mm.")


def home() -> Path:
    """Where easyholdstrap keeps what it remembers: ``$EASYHOLDSTRAP_HOME``, else ``~/.config/easyholdstrap``."""
    return Path(os.environ.get("EASYHOLDSTRAP_HOME") or Path.home() / ".config" / "easyholdstrap")


def _file() -> Path:
    return home() / "fit.toml"


def load_fit() -> Fit:
    """The saved clearances, or the defaults if none were saved. A file that cannot be used is refused.

    So is one that does not name all of them, for ``save_fit`` writes them all: it was cut off, and with the default for
    one that was tried and changed the next parts would not fit.
    """
    path = _file()
    try:
        saved = tomllib.loads(path.read_text(encoding="utf-8"))
        if missing := [name for name in RANGES_MM if name not in saved]:
            raise ValueError(f"it has no {', no '.join(missing)}" if saved else "it is empty")
        return Fit(**saved)
    except FileNotFoundError:
        return Fit()
    except (OSError, ValueError, TypeError) as error:         # unreadable, not TOML, an unknown name or a bad value
        raise Refused(f"{path} cannot be used ({str(error).rstrip('.')}); correct it, or delete it to go back to "
                      "the default fit. If you had other clearances, give them again after that with \"uv run "
                      "easyholdstrap fit\": the README.txt beside the last files you made names them.") from error


def save_fit(fit: Fit) -> Path:
    """Keep ``fit`` for next time; returns the file.

    It is written beside the earlier one first, and takes its place when it is whole: a full disk loses nothing.
    """
    path = _file()
    text = "".join(f"{name} = {float(value)!r}\n" for name, value in asdict(fit).items())
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent, prefix=".saving-") as beside:
            new = Path(beside) / path.name
            new.write_text(text, encoding="utf-8")
            new.replace(path)
    except OSError as error:
        raise Refused(f"{path} cannot be written ({error.strerror}); make room there, make its folder writable, or "
                      "name another folder in EASYHOLDSTRAP_HOME.") from error
    return path
