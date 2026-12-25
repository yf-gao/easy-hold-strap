"""How a person's own utensil lies, by three clicked points, and its real size, by a ruler and a calliper.

A mesh that a tool made from photos has the right look, but it lies anyhow and has no size. The utensil's length gives
its scale. The width and thickness of its handle are then put right by themselves, for the pocket is cut after them and
such a mesh often has them wrong. Lengths are in mm.
"""

from __future__ import annotations

from dataclasses import dataclass

import manifold3d as m3
import numpy as np
from trimesh.triangles import closest_point

from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit
from easyholdstrap.handle import calliper, middle_line
from easyholdstrap.pocket import HELD_MM, THICKNESS_RANGE, WIDTH_RANGE, build_pocket
from easyholdstrap.shapes import X_UP, bounds, sections
from easyholdstrap.solid import canonical, part_contacts, to_manifold, to_trimesh
from easyholdstrap.utensil import LENGTH_RANGE, Kind, Utensil

AT_WIDEST, AT_MOUTH = "At the widest place", "At the pocket's mouth"
_FIRST, _WIDEST_TO = 5, 35                                  # the handle's end may be round before the first of them
_AROUND, _ALIKE = 5.0, 0.5                                  # the surface so near a click says which way it faces, but
                                                            # not what is turned away from there by more than 60 degrees
_ALONG_DEG, _SIDEWAYS_DEG = 20, 70                          # it faces along the handle, or neither up nor down
_ROUND = 1.2                                                # a handle less wide than this many times its thickness;
                                                            # the pocket takes none under 1.4
_CENTRED = 0.005                                            # the handle's middle is this near the x axis
_AS_WIDE = 0.5                                              # a handle that is wider than the tip by less may be so
_STRETCH = (0.75, 1.25)                                     # what is beyond them says that the mesh is a poor copy
_EDGE = 2.0                                                 # the longest one of a mesh whose sizes are put right
_HEAD, _ROOT = 0.66, 0.1                                    # the widest place of the working end comes after so much of
                                                            # the length; so much more of that end is looked at, for a
                                                            # fork can be bent most where its tines begin
_FLAT = 1 / 200                                             # what is hollow by less than this share of the length
_USUAL = 180.0                                              # a length to look at a utensil that has none yet
_ON_THE_HEAD = 0.72                                         # of the way from the handle's end to the tip
_FACES = 0.8                                                # a face looks so much toward a flat side, or more
_TINES = (0.8, 0.97)                                        # of the length: where a fork is cut into them

Point = tuple[float, float, float]


class Misclicked(Refused):
    """Something is wrong with the ``Picks``."""

    def __init__(self, sentence: str, again: tuple[str, ...]) -> None:
        super().__init__(sentence)
        self.again = again              # the names of the points to give again; none if only their order is in doubt


@dataclass(frozen=True)
class Picks:
    """The clicked points, in the coordinates of ``Cleaned.solid``."""

    end: tuple[float, float, float]                         # the handle's free end
    tip: tuple[float, float, float]
    food: tuple[float, float, float]                        # anywhere on the side that carries food


@dataclass(frozen=True)
class Guess:
    """What the shape of a utensil tells about it, before anybody has said how it is to be held."""

    sides: tuple[Point, Point]      # a point on each of its flat sides, as ``Picks`` has them; the first is taken for
                                    # the food side
    is_sure: bool                   # whether its working end is hollow enough to show that
    kind: Kind                      # a fork if it has tines, for that is how most people want to hold it


@dataclass(frozen=True)
class Place:
    """A place on the handle where the user measures, and what the mesh has there."""

    from_end_mm: float
    width_mm: float
    thickness_mm: float


@dataclass(frozen=True)
class Real:
    """What the user measured."""

    length_mm: float                                        # in a straight line from the handle's end to the tip
    widest: tuple[float, float]                             # width and thickness at the first of the ``places``
    mouth: tuple[float, float]                              # and at the second one


def laid_out(solid: m3.Manifold, picks: Picks, length_mm: float, as_clicked: bool = False) -> m3.Manifold:
    """``solid`` in the utensil frame and as long as the real one.

    The x axis goes through the middles of the handle at 5 and 50 mm, not to the tip. So the handle of a curved utensil
    needs the least room in the pocket's mouth. Which way the food side is comes from the click, but how far the utensil
    is turned about its handle comes from the handle's own flat sides, which the click may be far from.

    ``as_clicked`` is for the few utensils that are wider at the handle's end than at the tip. Else that is taken for a
    sign that the two were clicked in the wrong order.
    """
    check_length(length_mm)
    end, tip, food = (np.array(point, dtype=float) for point in (picks.end, picks.tip, picks.food))
    facing = {name: _facing(solid, point, name) for name, point in vars(picks).items()}["food"]     # refuses the others
    if np.linalg.norm(tip - end) < np.ptp(bounds(solid).reshape(2, 3), axis=0).max() / 2:
        raise Misclicked("The handle's end and the tip are too close together; click the very end of the handle first, "
                         "and then the tip at the utensil's other end.", again=("end", "tip", "food"))
    x = _unit(tip - end)
    if abs(facing @ x) > np.cos(np.radians(_ALONG_DEG)):
        raise _no_food_side()
    z = _unit(facing - facing @ x * x)
    turn = np.array([x, np.cross(z, x), z])
    lying = solid.transform(np.column_stack([turn, np.zeros(3)]))
    lying = _on_its_handle(lying.scale([length_mm / np.ptp(bounds(lying)[[0, 3]])] * 3))
    if not as_clicked:
        _check_order(lying)
    return lying


def seems_upside_down(lying: m3.Manifold) -> bool:
    """Whether the food side was probably clicked on the back of the utensil. ``lying`` is what ``laid_out`` gave.

    Its working end tells that: a spoon's is hollow along and across, a fork's along, and from the back it bulges by as
    much. The handle and the neck do not tell it, for they may bend either way. Where the working end is nearly flat, or
    bulges along but is hollow across, nobody can know, and it is not doubted.
    """
    along, across = _hollows(_working_end(lying)) / bounds(lying)[3]
    return bool(along + across < -_FLAT and across < _FLAT)


def guessed(solid: m3.Manifold, end: Point, tip: Point) -> Guess:
    """What the shape of ``solid`` tells, once its two ends are known; ``Misclicked`` if they cannot be right.

    Its flat sides are those of which most is seen. The one toward which its working end is hollow is taken for the food
    side, however little that is; ``Guess.is_sure`` says whether it is enough to go by.
    """
    mesh = to_trimesh(solid)
    along = _unit(np.subtract(tip, end))
    one = _unit(np.cross(along, np.eye(3)[np.abs(along).argmin()]))
    turns = np.radians(np.arange(0, 180, 2.5))
    ways = np.outer(np.cos(turns), one) + np.outer(np.sin(turns), np.cross(along, one))
    flat = ways[(mesh.area_faces @ np.abs(mesh.face_normals @ ways.T)).argmax()]
    near = np.linalg.norm(mesh.triangles_center - (np.asarray(end) + _ON_THE_HEAD * np.subtract(tip, end)), axis=1)
    sides = [tuple(map(float, mesh.triangles_center[np.where(mesh.face_normals @ way > _FACES, near, np.inf).argmin()]))
             for way in (flat, -flat)]
    lying = laid_out(solid, Picks(tuple(end), tuple(tip), sides[0]), _USUAL, as_clicked=True)
    hollow_along, hollow_across = _hollows(_working_end(lying)) / bounds(lying)[3]
    hollow = hollow_along + hollow_across
    is_sure = seems_upside_down(lying) or seems_upside_down(lying.rotate([180, 0, 0]))
    return Guess(tuple(sides if hollow >= 0 else sides[::-1]), bool(is_sure), "fork" if _has_tines(lying) else "spoon")


def _has_tines(lying: m3.Manifold) -> bool:
    """Whether the working end is cut into pieces that lie side by side."""
    upright, length = lying.transform(X_UP), bounds(lying)[3]
    pieces = [len(upright.slice(float(x)).to_polygons()) for x in np.linspace(*_TINES, 9) * length]
    return sum(count > 1 for count in pieces) >= 3


def places(solid: m3.Manifold) -> tuple[Place, Place]:
    """Where to measure the handle of a utensil from ``laid_out``: where it is widest near its end, and at the mouth.

    That is the pocket's mouth. If the handle is as wide in several places, the first of them.
    """
    near_end = np.arange(_FIRST, _WIDEST_TO + 1)
    wide = calliper(solid, near_end)[:, 0]
    at = np.array([near_end[np.argmax(wide > wide.max() - 0.05)], HELD_MM])
    first, second = (Place(float(x), float(width), float(thick)) for x, (width, thick) in zip(at, calliper(solid, at)))
    return first, second


def sized(name: str, kind: Kind, solid: m3.Manifold, real: Real) -> tuple[Utensil, tuple[str, ...]]:
    """The utensil with its real sizes, from a ``solid`` that ``laid_out`` gave; the notes say what is strange about it.

    Each section across the handle is stretched about its own middle, so the handle's curve stays as it is. How much
    changes evenly from the one place to the other, and no more beyond them: what comes after the handle only looks a
    little wrong, for the pocket does not hold it.
    """
    check_length(real.length_mm)
    check_handle(AT_WIDEST, *real.widest)
    check_handle(AT_MOUTH, *real.mouth)
    found = places(solid)
    stretch = np.array([real.widest, real.mouth]) / [(place.width_mm, place.thickness_mm) for place in found]
    at, (xs, middle) = [place.from_end_mm for place in found], middle_line(solid)

    def put_right(points: np.ndarray) -> np.ndarray:
        x, moved = points[:, 0], points.copy()
        for axis in (0, 1):
            about = np.interp(x, xs, middle[:, axis])
            moved[:, axis + 1] = about + np.interp(x, at, stretch[:, axis]) * (points[:, axis + 1] - about)
        return moved

    changed = solid.refine_to_length(_EDGE).warp_batch(put_right)
    kept = to_manifold(canonical(to_trimesh(part_contacts(changed))))           # just as it will be read from its file
    notes = _on_stretch(found, real, stretch) + _on_roundness(solid)
    return Utensil(name, kind, kept, float(real.length_mm)), notes


def check_pocket(utensil: Utensil, real: Real, fit: Fit) -> None:
    """Refuse a utensil from ``sized`` that no pocket can be made for, before it is saved in vain.

    Between the two places that were measured the mesh can be thicker or wider than at them. The pocket only names a
    size that nobody has typed, so this says where it is.
    """
    try:
        build_pocket(utensil, 0, fit)
    except Refused:
        xs = np.arange(1.0, HELD_MM)
        for what, sizes, one, other, (_, most) in zip(("wide", "thick"), calliper(utensil.solid, xs).T, real.widest,
                                                      real.mouth, (WIDTH_RANGE, THICKNESS_RANGE)):
            if (size := sizes.max().round(1)) > most:
                raise Refused(f"The 3D model is {size:g} mm {what} at {xs[sizes.argmax()]:g} mm from the handle's end, "
                              f"although you measured {one:g} and {other:g} mm, and the pocket takes {most} mm at "
                              "most; make a better model, or use a utensil with another handle.") from None
        raise


# ---- how it lies

def _facing(solid: m3.Manifold, point: np.ndarray, name: str) -> np.ndarray:
    """Which way the surface faces round this point: the mean of the faces near it, weighted by area.

    Only of those that face about the same way as the nearest one. A handle is thin, so its other side is near too.
    """
    triangles = to_trimesh(solid).triangles
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(normals, axis=1)                                  # twice as much, in fact
    away = np.linalg.norm(closest_point(triangles, np.tile(point, (len(triangles), 1))) - point, axis=1)
    if not away.min() < _AROUND:
        what = {"end": "handle's end", "tip": "tip", "food": "food side"}[name]
        raise Misclicked(f"The point for the {what} is not on the utensil; click it again (in the command: check its "
                         "three numbers).", again=(name,))
    nearest = np.where(area > 1e-9, away, np.inf).argmin()
    alike = normals @ normals[nearest] > _ALIKE * area * area[nearest]
    return _unit(normals[(away < _AROUND) & alike].sum(axis=0))


def _on_its_handle(solid: m3.Manifold) -> m3.Manifold:
    """``solid``, which lies about right, with its end at x = 0, its handle on the x axis and its flat side up."""
    for _ in range(20):
        solid = solid.translate([-bounds(solid)[0], 0, 0])
        roll = _askew(solid) or 0.0
        if abs(roll) > _SIDEWAYS_DEG:
            raise _no_food_side()
        solid = solid.rotate([roll, 0, 0])
        first, second = sections(solid, (_FIRST, HELD_MM)).reshape(2, 2, 2).mean(axis=1)
        if abs(roll) < 0.1 and np.abs([first, second]).max() < _CENTRED:
            break
        x = _unit(np.array([HELD_MM - _FIRST, *(second - first)]))
        y = _unit(np.cross([0, 0, 1], x))
        solid = solid.translate([0, *-first]).transform(np.column_stack([[x, y, np.cross(x, y)], np.zeros(3)]))
    return solid


def _askew(solid: m3.Manifold) -> float | None:
    """How far, in degrees, the held part of the handle has to be turned about x until its flat sides face up and down.

    That is where it is least thick. A handle that is about as thick as it is wide has no flat sides: ``None``.
    """
    upright = solid.transform(X_UP)
    outlines = [np.vstack(upright.slice(x).to_polygons()) for x in np.arange(_FIRST, HELD_MM + 1, 5.0)]

    def thick(degrees: np.ndarray) -> np.ndarray:
        """The thicknesses of the sections after such turns, added up."""
        a = np.radians(degrees)
        return sum(np.ptp(points @ [np.sin(a), np.cos(a)], axis=0) for points in outlines)

    turns = np.arange(-89.0, 91.0)
    best = turns[thick(turns).argmin()]
    if thick(best + 90.0) < _ROUND * thick(best):
        return None
    finer = best + np.linspace(-1, 1, 41)
    return float(finer[thick(finer).argmin()])


def _check_order(lying: m3.Manifold) -> None:
    length = bounds(lying)[3]
    near = np.arange(1.0, HELD_MM + 1)
    at_end, at_tip = (calliper(lying, xs)[:, 0].max() for xs in (near, length - near))
    if at_end > at_tip + _AS_WIDE:
        raise Misclicked(f"The utensil is {at_end:.1f} mm wide near the first point and {at_tip:.1f} mm near the "
                         "second one; click the handle's end first, and then the tip. If the order is right, because "
                         "this handle is wider than the working end, keep it as clicked (in the command: "
                         "--as-clicked).", again=())


def _working_end(lying: m3.Manifold) -> m3.Manifold:
    """The bowl or the tines. They begin where the utensil is half as wide as there, counted from the neck's width."""
    length = bounds(lying)[3]
    xs = np.linspace(0.5, 0.99, 40) * length
    low, high = sections(lying, xs)[:, [0, 2]].T
    wide = high - low
    widest = np.where(xs > _HEAD * length, wide, 0).argmax()
    neck = wide[:widest + 1].argmin()
    begins = xs[neck + (wide[neck:] >= (wide[neck] + wide[widest]) / 2).argmax()]
    return lying.trim_by_plane((1, 0, 0), begins - _ROOT * (length - begins))


def _hollows(head: m3.Manifold) -> np.ndarray:
    """How far the middle of ``head`` lies below its ends, and below its two sides. Less than 0: it lies above them.

    That is so for the smooth surface, curved evenly along x and along y, which comes nearest to the upper and the lower
    face together. So neither the thickness nor a few lumps count. A face counts by how large it looks from above.
    """
    triangles = to_trimesh(head).triangles
    one, other = (triangles[:, i, :2] - triangles[:, 0, :2] for i in (1, 2))
    seen = np.abs(one[:, 0] * other[:, 1] - one[:, 1] * other[:, 0])
    x, y, z = ((triangles + np.roll(triangles, 1, axis=1)) / 2).reshape(-1, 3).T        # the middles of their edges
    x, y = (2 * (at - at.min()) / np.ptp(at) - 1 for at in (x, y))                      # from -1 to 1
    weight = np.sqrt(np.repeat(seen, 3))
    terms = np.column_stack([x * x, y * y, x * y, x, y, np.ones_like(x)])
    return np.linalg.lstsq(terms * weight[:, None], z * weight, rcond=None)[0][:2]


def _no_food_side() -> Misclicked:
    return Misclicked("The point for the food side lies on an edge or an end of the utensil, so it does not say which "
                      "side carries food; click the middle of the hollow side, from which you eat.", again=("food",))


# ---- its real size

def _on_stretch(found: tuple[Place, Place], real: Real, stretch: np.ndarray) -> tuple[str, ...]:
    """A note if the handle's sizes in the mesh are far from the real ones, although its length is right."""
    low, high = _STRETCH
    strange = [f"{mesh:.1f} mm {what} where you measured {measured:g} mm, {place.from_end_mm:g} mm from its end"
               for place, sizes, factors in zip(found, (real.widest, real.mouth), stretch)
               for what, mesh, measured, factor in zip(("wide", "thick"), (place.width_mm, place.thickness_mm), sizes,
                                                       factors) if not low <= factor <= high]
    if not strange:
        return ()
    return (f"The 3D model is probably a poor copy of your utensil: at its real length the handle would be "
            f"{', and '.join(strange)}. Measure again. If the sizes are right, make a better model, or be ready for a "
            "pocket that does not fit.",)


def _on_roundness(solid: m3.Manifold) -> tuple[str, ...]:
    """A note if the mesh does not show how the handle is turned. No handle that the pocket takes is really so round."""
    if _askew(solid) is not None:
        return ()
    return ("The 3D model shows the handle nearly round, though yours is clearly wider than it is thick. So only the "
            "point for the food side says how the utensil is turned about its handle. Give that point again, right in "
            "the middle of the hollow side, and look before you print whether the pocket's slot is askew. Or make a "
            "better model.",)


def check_length(length_mm: float) -> None:
    low, high = LENGTH_RANGE
    if not low <= length_mm <= high:
        raise Refused(f"The length is {length_mm:g} mm, and easyholdstrap takes utensils from {low} to {high} mm; "
                      "measure it in millimetres, in a straight line from the handle's end to the tip.")


def check_handle(where: str, width_mm: float, thickness_mm: float) -> None:
    """Refuse a size of the handle that no pocket takes; ``where`` is ``AT_WIDEST`` or ``AT_MOUTH``."""
    if thickness_mm > width_mm:
        raise Refused(f"{where} the thickness is {thickness_mm:g} mm and the width only {width_mm:g} mm; give the "
                      "width first, and then the thickness.")
    for what, size, (low, high) in (("width", width_mm, WIDTH_RANGE), ("thickness", thickness_mm, THICKNESS_RANGE)):
        if not low <= size <= high:
            raise Refused(f"{where} the {what} is {size:g} mm, and the pocket takes {low} to {high} mm; measure it "
                          "in millimetres, or use a utensil with another handle.")


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)
