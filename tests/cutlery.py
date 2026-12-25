"""Spoons and forks of many forms, each cut out flat and then bent as real ones are. Lengths are in mm."""

from __future__ import annotations

from dataclasses import dataclass, fields

import manifold3d as m3
import numpy as np

from easyholdstrap.shapes import bounds, box, sections
from easyholdstrap.sizing import Picks


@dataclass(frozen=True)
class Cutlery:
    """A spoon if it has no ``tines``. It lies in the utensil frame, with its hollow side up."""

    long: float = 185
    head: float = 60                                        # how much of that is the bowl, or the tines and their root
    wide: float = 40                                        # there
    handle: float = 17                                      # how wide the handle is at its end
    neck: float = 7                                         # and at its other end
    thick: float = 2.4
    tines: int = 0
    deep: float = 7                                         # the hollow, below a line from the neck to the tip
    at: float = 0.5                                         # where along the head it is deepest
    dish: float = 0                                         # a fork's hollow from side to side; less than 0: it bulges
    arch: float = 8                                         # how high the handle is bent up in its middle, or down
    drop: float = 6                                         # how far its last 35 mm go down to the head
    sway: float = 0                                         # an S in its last 45 mm
    tilt: float = 0                                         # how far the head points up, in degrees
    hump: float = 0                                         # how far the line from the neck to the tip is bent up
    curl: float = 0                                         # how far the last bit of the tip goes down
    aside: float = 0                                        # how far the head is bent to one side
    twist: float = 0                                        # how far it is turned about the handle, in degrees
    edge: float = 2.5                                       # the longest one of the mesh
    waves: float = 0                                        # how high its surface has them, as from a tool for photos

    def __str__(self) -> str:
        """What is not as usual about it."""
        usual = Cutlery() if not self.tines else FORK
        return " ".join(["fork" if self.tines else "spoon", *(
            f"{f.name}={value:g}" for f in fields(self) if (value := getattr(self, f.name)) != getattr(usual, f.name))])

    def solid(self) -> m3.Manifold:
        blank = self._blank().refine_to_length(self.edge)
        return blank.warp_batch(self._bent).as_original()

    def _blank(self) -> m3.Manifold:
        """Flat, in one piece, with square edges."""
        x = np.linspace(0, self.long, 120)
        outline = np.vstack([np.column_stack([x, -self._half(x)]), np.column_stack([x, self._half(x)])[::-1]])
        plate = m3.CrossSection([outline]).extrude(self.thick).translate([0, 0, -self.thick / 2])
        pitch = self.wide / max(self.tines, 1)
        for y in (np.arange(1, self.tines) - self.tines / 2) * pitch:
            plate -= box((self.long - 0.65 * self.head, self.long + 1), (y - pitch / 5, y + pitch / 5), (-9, 9))
        return plate

    def _half(self, x: np.ndarray) -> np.ndarray:
        """Half its width at ``x``."""
        neck_at = self.long - self.head
        handle = np.interp(x, [0, 4, 12, neck_at - 15], [self.handle - 6, self.handle, self.handle, self.neck]) / 2
        u = np.clip((x - neck_at) / self.head, 0, 1)
        if self.tines:
            return handle + (self.wide / 2 - handle) * _step(u / 0.3) - 0.06 * self.wide * _step((u - 0.8) / 0.2)
        oval = self.wide / 2 * np.sqrt(np.clip(1 - (2 * u ** 0.85 - 1) ** 2, 0, 1))
        return np.maximum(np.maximum(oval, handle * (1 - u)), 0.6)

    def _bent(self, points: np.ndarray) -> np.ndarray:
        x, y, z = points.T
        neck_at = self.long - self.head
        u, after = np.clip((x - neck_at) / self.head, 0, 1), np.maximum(x - neck_at, 0)
        along = self.deep * np.sin(np.pi * u ** (np.log(0.5) / np.log(self.at)))
        middle = (self.arch * np.sin(np.pi * np.clip(x / neck_at, 0, 1)) - self.drop * _step((x - neck_at + 35) / 35)
                  + self.sway * np.sin(2 * np.pi * np.clip((x - neck_at + 45) / 45, 0, 1))
                  + after * np.tan(np.radians(self.tilt)) + self.hump * 4 * u * (1 - u)
                  - self.curl * np.clip((u - 0.85) / 0.15, 0, 1) ** 2 - along)
        across = self.dish * _step(u / 0.3) if self.tines else along
        up = z + across * (y / self._half(x)) ** 2 + self.waves * np.sin(x * 0.8) * np.sin(y * 0.7 + z)
        turn = np.radians(self.twist) * _step((x - neck_at + 30) / 30)
        aside = self.aside * _step((x - neck_at + 30) / (self.head + 60))
        return np.column_stack([x, y * np.cos(turn) - up * np.sin(turn) + aside,
                                y * np.sin(turn) + up * np.cos(turn) + middle])


FORK = Cutlery(long=200, head=75, wide=25, tines=4, deep=6, at=0.45, drop=4, arch=10, thick=2)


def clicks(solid: m3.Manifold, *, on_the_back: bool = False, at: float = 0.8) -> Picks:
    """Points on a utensil that lies in the utensil frame. The one for its food side is ``at`` this share of it."""
    long, down = bounds(solid)[3], -99 if on_the_back else 99

    def hit(x: float, y: float) -> tuple[float, ...] | None:
        hits = solid.ray_cast([x, y, down], [x, y, -down])
        return tuple(hits[0].position) if hits else None

    def on(x: float) -> tuple[float, ...]:
        """The middle of the face there; or a place on the nearest tine, but not its edge."""
        low, _, high, _ = sections(solid, [x])[0]
        middle = (low + high) / 2
        return next(hit(x, y) for y in sorted(np.linspace(low, high, 61), key=lambda y: abs(y - middle))
                    if hit(x, y - 0.8) and hit(x, y + 0.8) and hit(x, y))

    return Picks(end=on(0.5), tip=on(long - 0.5), food=on(at * long))


def _step(share: np.ndarray) -> np.ndarray:
    """From 0 to 1, with no corner at either end."""
    s = np.clip(share, 0, 1)
    return s * s * (3 - 2 * s)
