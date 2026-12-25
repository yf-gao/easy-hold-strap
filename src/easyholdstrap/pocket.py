"""The pocket: it holds the last 50 mm of a utensil's handle and carries the moving half of the tilt joint.

Its inside is cut from the utensil's own mesh, with room for the handle to slide in along its length up to the closed
end. It is a clamp: a slit runs from that room out through the far side, and screw 3, beside the handle, pulls the jaw
above the slit down onto the handle's flat faces. That jaw hangs on the side of the joint only, so it turns about the
wall there: the slit gets higher away from the joint, and its two faces meet flat when it is shut.

It is printed standing on the closed end. A gap parts the jaw from that end, and the jaw's first layers are a bridge
over it: from the wall that it hangs on to a thin tie at the outer face. The tie is only in the printed file, to be cut.

It is drawn in the pocket frame (see ``motion``) for a right hand. Lengths are in mm, angles in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise

import manifold3d as m3
import numpy as np
import trimesh

from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit
from easyholdstrap.handle import calliper
from easyholdstrap.joint import CLEAR_R, DISC_R, HEAD_R, SCREW_LEN, gap, tooth_ring
from easyholdstrap.link import LUG
from easyholdstrap.motion import on_rim
from easyholdstrap.parts import Draft, Hole, Mark
from easyholdstrap.shapes import FAR, bounds, box, cyl, frame, vertices
from easyholdstrap.solid import thickness, to_trimesh
from easyholdstrap.utensil import Utensil

HELD_MM = 50.0
LUG_THICK = 5.2                                             # screw 2's head rests this far behind the teeth
_FREE_END, _MOUTH, _END_WALL = -25.0, 25.0, 2.4             # along x
_JOINT_WALL, _SIDE_WALL, _FACE_WALL = 2.5, 2.4, 2.2         # from the slot to the teeth, the far side, top and bottom
_ROUND = 1.3                                                # radius of the body's edges
_AXIS_ABOVE, _SCREW2_ROOM = 12.0, 8.5                       # least heights over the tilt axis: the handle, the body
_CLAMP_X, _CLAMP_OUT, _CLAMP_R = 16.0, 8.3, 7.6             # screw 3's axis, along x and beyond the slot; the clamp
_SLIT, _JAW, _LOWER_JAW = 4.0, 4.9, 6.5                     # at screw 3: the clamp's gap, the most over it, and below
_NECK_X, _NECK = (9.4, 22.6), 2.4                           # where the jaws reach the body; plastic kept under the slit
_LEAST_FLOOR = 1.2                                          # what is left thinner under the slit elsewhere is cut away
_CUT = (-10.5, -9.0)                                        # frees the upper jaw from the closed end; the slit's start
_TIE = 1.2                                                  # along y: three printed lines, thin enough for a knife
_HEAD_ROOM_2, _HEAD_ROOM_3 = 0.45, 0.3                      # round the heads of the screws
_LONGER = (0.7, 0.4)                                        # most added to screw 3's smooth hole: at the slit, the head
_POINTER_DEG, _POINTER_FROM, _POINTER_LENGTH = -20.0, 0.4, 3.0      # meets the link's 0 at tilt 0
_SLAB, _SWEPT, _EDGE = 2.0, 60.0, 2.0                       # the last is how much of the slot's far side is smoothed
ROLL_RANGE, WIDTH_RANGE, THICKNESS_RANGE = (-30, 30), (7, 20), (1, 5)
_SLIM_MM = 70.0                                             # the handle must be slim for the pocket and a little beyond
_SAMPLES, _LEAST_WALL = 1500, 1.2
_X, _Y, _Z = np.eye(3)
_FROM_AXIS = frame(_X, _Z, -_Y, [0, 0, 0])                  # a cylinder's own +z turned to point away from the link
_EVERYWHERE = (-FAR, FAR)
_HELD = box((_FREE_END, _MOUTH), _EVERYWHERE, _EVERYWHERE)


@dataclass(frozen=True, eq=False)
class Pocket:
    draft: Draft
    whole: m3.Manifold              # the draft's body before the clamp's gaps are cut, to measure its walls on
    slot: m3.Manifold               # the room for the handle, in the pocket frame; it goes on past the mouth
    to_pocket: np.ndarray           # (3,4): takes the frame of the utensil that it was made for to the pocket frame
    screw3: np.ndarray              # (3,4): takes screw 3's own frame to the pocket frame
    slit: tuple[float, float]       # the clamp's gap at screw 3: its limits along z
    out_mm: float                   # from the tilt joint's middle to the slot's far edge, along -y


@dataclass(frozen=True)
class _Sizes:
    """Where the outside and the clamp go for one slot, in the pocket frame."""

    face: float                     # the root plane of the teeth is at y = -face
    out: float                      # the slot's far edge is at y = -out
    low: float                      # the slot's limits along z
    high: float
    hinge: float                    # the height of the wall that the upper jaw hangs on and turns about
    slit: float                     # the top of the clamp's gap
    seat: float                     # where screw 3's head rests

    @property
    def clamp_y(self) -> float:
        return -(self.out + _CLAMP_OUT)

    @property
    def top(self) -> float:
        return self.high + _FACE_WALL

    @property
    def shut(self) -> np.ndarray:
        """(3,4): turns the upper jaw from open to shut, about the middle of the wall on the joint's side."""
        y, z = -(self.face + _JOINT_WALL / 2), self.hinge
        angle = np.arctan2(_SLIT, y - self.clamp_y)
        c, s = np.cos(angle), np.sin(angle)
        return frame(_X, [0, c, s], [0, -s, c], [0, y - c * y + s * z, z - s * y - c * z])

    @property
    def below(self) -> float:
        """The bottom of the clamp's gap at screw 3."""
        return self.hinge + (self.slit - self.hinge) / self.shut[2, 2] - _SLIT


@lru_cache(maxsize=4)
def slot_for(utensil: Utensil, clearance_mm: float) -> m3.Manifold:
    """The room the handle needs to slide in along x, in the utensil frame.

    Every 2 mm slab of the held part is hulled, grown by the clearance and swept past the mouth, so whatever has to pass
    a place on its way in finds room there. A handle that is widest near its end is then loose at the mouth.

    The last few are kept: a fine mesh takes half a second, and the pocket, its wedge and the notes ask for the same.
    """
    ball = vertices(m3.Manifold.sphere(clearance_mm, 16))
    grow = np.vstack([ball, ball + _SWEPT * _X])
    pieces = []
    for slab in _slabs(utensil, HELD_MM):
        points = vertices(slab.hull())
        pieces.append(m3.Manifold.hull_points((points[:, None] + grow[None]).reshape(-1, 3)).trim_by_plane(_X, 0))
    return m3.Manifold.batch_boolean(pieces, m3.OpType.Add)


@lru_cache(maxsize=4)
def build_pocket(utensil: Utensil, roll_deg: float, fit: Fit) -> Pocket:
    """The pocket for ``utensil``, turned by ``roll_deg`` about its handle; at 0 its +z faces the palm.

    That is the food side, but a fork is turned over before (see ``holder``).

    The last few are kept: whoever makes a holder needs its pocket, and the wedge is made from the same one.
    """
    _check_roll(roll_deg)
    _check_handle(utensil)
    face = LUG[1] + gap(fit)
    slot = slot_for(utensil, fit.handle_mm)
    turned = _to_pocket(roll_deg, 0, 0)
    held = bounds(slot.transform(turned) ^ _HELD)
    to_pocket = _to_pocket(roll_deg, -(face + _JOINT_WALL) - held[4],
                           max(_AXIS_ABOVE, _SCREW2_ROOM + _FACE_WALL - held[2]))
    slot = slot.transform(to_pocket)
    at = _sizes(slot, face)

    joint, under_slit = frame(_X, -_Z, _Y, [0, -face, 0]), [_CLAMP_X, at.clamp_y, at.below]
    slit, under = _slit(slot, at)
    block, rooms = _block(at), _rooms(slot, at)
    added = _lug_and_clamp(at, slit - slot) + tooth_ring(0.5).transform(joint)
    whole = block + added - rooms
    cut = block - _thin_floor(block, slit - slot, under)
    body = cut + added - rooms - slit - _freeing_cut(slot, slit, at)
    draft = Draft(body, ties=(_tie(body, at),),
                  print_pose=frame(_Z, _X, _Y, [0, 0, 0]), teeth=(joint,),
                  holes=(Hole(frame(_X, -_Y, -_Z, under_slit), SCREW_LEN),),          # right through the lower jaw
                  marks=(Mark(on_rim(joint, _POINTER_DEG, -_POINTER_FROM), "", _POINTER_LENGTH),))
    pocket = Pocket(draft, whole, slot, to_pocket, screw3=frame(_X, _Y, _Z, [_CLAMP_X, at.clamp_y, at.seat]),
                    slit=(at.below, at.slit), out_mm=at.out)
    if (wall := thinnest_wall(pocket, fit)) < _LEAST_WALL:
        raise Refused(f"The pocket's wall would be only {wall:.1f} mm thick with this handle at this roll; choose "
                      "another roll, or use another utensil.")
    return pocket


def thinnest_wall(pocket: Pocket, fit: Fit) -> float:
    """The least thickness of plastic round the slot, by rays from 1,500 points on it: a small thin spot can be missed.

    Left out are the pocket's own edges, thin by design: the rounded one at the mouth, and those at the clamp's gaps,
    which are filled for this.
    """
    solid = replace(pocket.draft, body=pocket.whole).plain(fit)
    held = to_trimesh(pocket.slot ^ _HELD)
    points, faces = trimesh.sample.sample_surface(held, _SAMPLES, seed=0)
    out = held.face_normals[faces]
    wall = (np.abs(out[:, 0]) < np.cos(np.pi / 4)) & (points[:, 0] < _MOUTH - _ROUND)
    return float(thickness(solid, points[wall], out[wall]).min())


def _to_pocket(roll_deg: float, y: float, z: float) -> np.ndarray:
    """Takes the utensil frame to the pocket's: half a turn about the handle and the roll, then a move."""
    c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
    return frame(_X, [0, -c, -s], [0, s, -c], [_FREE_END, y, z])


def _sizes(slot: m3.Manifold, face: float) -> _Sizes:
    _, _, low, _, joint_side, high = bounds(slot ^ _HELD)
    y, edge_low, edge_high = _far_edge(slot, (_FREE_END, _MOUTH))
    beside_joint = bounds(slot ^ box((_FREE_END, _MOUTH), (joint_side - 1, joint_side), _EVERYWHERE))
    return _Sizes(face, -y, low, high, hinge=(beside_joint[2] + beside_joint[5]) / 2,
                  slit=_slit_top(edge_low, edge_high), seat=edge_high + _FACE_WALL)


def _far_edge(slot: m3.Manifold, x: tuple[float, float]) -> tuple[float, float, float]:
    """The slot's last mm away from the joint, between two places along it: where it ends, and its limits along z."""
    y = bounds(slot ^ box(x, _EVERYWHERE, _EVERYWHERE))[1]
    _, _, low, _, _, high = bounds(slot ^ box(x, (y, y + 1), _EVERYWHERE))
    return y, low, high


def _slit_top(low: float, high: float) -> float:
    """The top of a slit that opens into a far edge with these limits, with no more plastic over it than ``_JAW``."""
    return max(low + 0.55, high + _FACE_WALL - _JAW)


def _block(at: _Sizes) -> m3.Manifold:
    """The rounded block round the slot, before anything is cut out of it."""
    ball, r = m3.Manifold.sphere(_ROUND, 24), _ROUND
    return m3.Manifold.batch_hull([
        ball.translate([x, y, z]) for x in (_FREE_END - _END_WALL + r, _MOUTH - r)
        for y in (-(at.out + _SIDE_WALL) + r, -(at.face + r)) for z in (at.low - _FACE_WALL + r, at.top - r)])


def _lug_and_clamp(at: _Sizes, beside_slot: m3.Manifold) -> m3.Manifold:
    """What is added to the block: the joint's lug, and both jaws of the clamp in one piece.

    ``beside_slot`` is the part of the slit that is not in the slot. With a thin handle it comes close to the block's
    underside. The clamp goes on below its inner end there, or the lower jaw would hang on a thin strip.
    """
    lug = cyl(DISC_R, at.face, at.face + LUG_THICK).transform(_FROM_AXIS).trim_by_plane([0, 0, -1], -at.top)
    neck = beside_slot ^ box(_NECK_X, (-at.out - 0.5, FAR), _EVERYWHERE)
    clamp = m3.Manifold.batch_hull([
        cyl(_CLAMP_R, at.below - _LOWER_JAW, at.seat).translate([_CLAMP_X, at.clamp_y, 0]),
        box(_NECK_X, (-at.out - 0.5, -at.out + 0.5), (at.slit, at.seat)),
        neck.translate([0, 0, -_NECK]), neck.translate([0, _NECK, -_NECK]), neck.translate([0, _NECK, 0])])
    return lug + clamp


def _thin_floor(block: m3.Manifold, beside_slot: m3.Manifold, under: m3.Manifold) -> m3.Manifold:
    """What is cut away of the block under the slit, or a film would stay there, thinner than one printed line.

    The handle does not rest on it: the slit is in between. Beside screw 3 the clamp takes its place.
    """
    thin = (beside_slot.translate([0, 0, -_LEAST_FLOOR]) - block).project().extrude(2 * FAR).translate([0, 0, -FAR])
    return under ^ thin


def _rooms(slot: m3.Manifold, at: _Sizes) -> m3.Manifold:
    """The room for the handle, screw 2 and screw 3, but for the thread."""
    screw2 = cyl(CLEAR_R, 0, 60) + cyl(HEAD_R + _HEAD_ROOM_2, at.face + LUG_THICK, 120)
    screw3 = cyl(CLEAR_R, at.slit - _SLIT / 2, FAR) + _longer_hole(at) + cyl(HEAD_R + _HEAD_ROOM_3, at.seat, FAR)
    return slot + screw2.transform(_FROM_AXIS) + screw3.translate([_CLAMP_X, at.clamp_y, 0])


def _longer_hole(at: _Sizes) -> m3.Manifold:
    """Room for screw 3, on its own axis, when the upper jaw has turned and taken its hole along: on the side it leaves.

    That side changes with the roll. The hole's lower end moves most; under the head it stays shorter, for a wide ring.
    """
    ends = [cyl(CLEAR_R, at.slit - 1, at.slit), cyl(CLEAR_R, at.seat, at.seat + 0.1)]
    moved = [at.shut[1] @ [0, at.clamp_y, z, 1] - at.clamp_y for z in (at.slit, at.seat)]
    aside = [end.translate([0, -np.clip(y, -most, most), 0]) for end, y, most in zip(ends, moved, _LONGER)]
    return m3.Manifold.batch_hull([*ends, *aside])


def _slit(slot: m3.Manifold, at: _Sizes) -> tuple[m3.Manifold, m3.Manifold]:
    """The clamp's gap, from the slot out through the far side; and what the jaw passes through, with all below that.

    It fits the slot where that is widest. A handle that is widest further than 16 mm from its end, or bent, has its
    edge further in or at another height elsewhere, and there the gap goes on to it, or the jaws would stay in one
    piece. Such a slot can have a notch along its far side, where it is smoothed: the gap would leave the notch's tip.
    """
    passed, edges = [_passed(at, (_CUT[0], FAR), [(at.clamp_y - 12, at.slit), (-at.out + 1, at.slit)])], []
    for start, end in pairwise([*_CUT, *np.arange(_CUT[1] + _SLAB, _MOUTH + 0.1, _SLAB)]):
        y, low, high = _far_edge(slot, (start, start + 0.01))               # the slot only grows within a step
        x = (max(start - 0.5, _CUT[0]), end)                                # steps overlap, or a film stays between two
        underside = [(-at.out, at.slit), (-at.out + 1, at.slit), (y + 1, _slit_top(low, high))]
        passed.append(_passed(at, x, underside))
        edges.append((slot ^ box(x, (-FAR, y + _EDGE), _EVERYWHERE)).hull())
    below = [m3.Manifold.batch_hull([part, part.translate([0, 0, -40])]) for part in passed]
    return tuple(m3.Manifold.batch_boolean(parts, m3.OpType.Add) for parts in (passed + edges, below))


def _passed(at: _Sizes, x: tuple[float, float], underside: list[tuple[float, float]]) -> m3.Manifold:
    """What the upper jaw's underside passes through while it shuts, for the places (y, z) along that underside.

    The jaw also moves a little sideways. The inner end is cut square all the same, or a thin lip would stay there.
    """
    points = np.array([[a, y, z] for a in x for y, z in underside])
    shut = points @ at.shut[:, :3].T + at.shut[:, 3]
    square = [np.column_stack([over[:, :2], down[:, 2]]) for over in (points, shut) for down in (points, shut)]
    return m3.Manifold.hull_points(np.vstack(square))


def _freeing_cut(slot: m3.Manifold, slit: m3.Manifold, at: _Sizes) -> m3.Manifold:
    """What parts the upper jaw from the closed end: all that is over the slot and the slit but the joint's side."""
    across = box(_CUT, _EVERYWHERE, _EVERYWHERE)
    over = [m3.Manifold.batch_hull([room ^ across, (room ^ across).translate([0, 0, 40])]) for room in (slot, slit)]
    return over[0].trim_by_plane(-_Y, at.face + _JOINT_WALL + 0.6) + over[1]


def _tie(body: m3.Manifold, at: _Sizes) -> m3.Manifold:
    """What holds the upper jaw's outer edge to the closed end while the pocket is printed.

    It goes on with the jaw's own section across the gap, so it touches neither the slot nor the slit, and carries the
    bridge over its whole depth.
    """
    outer, into = -(at.out + _SIDE_WALL), 0.1
    edge = body ^ box((_CUT[1], _CUT[1] + into), (outer, outer + _TIE), (at.slit, FAR))
    return m3.Manifold.batch_hull([edge, edge.translate([_CUT[0] - _CUT[1] - 2 * into, 0, 0])])


def _slabs(utensil: Utensil, length: float) -> list[m3.Manifold]:
    """The first ``length`` mm of the handle in slabs."""
    slabs = [utensil.solid ^ box((x, x + _SLAB), _EVERYWHERE, _EVERYWHERE) for x in np.arange(0, length, _SLAB)]
    return [slab for slab in slabs if not slab.is_empty()]


def _check_roll(roll_deg: float) -> None:
    low, high = ROLL_RANGE
    if not low <= roll_deg <= high:
        raise Refused(f"The roll is {roll_deg:g} degrees; choose a number from {low} to {high} degrees.")


def _check_handle(utensil: Utensil) -> None:
    """Refuse a handle that the pocket cannot hold, by the largest sizes in what it holds, rounded to 0.1 mm.

    The thickness is what a calliper shows: in a slab the slope of a bent handle would count as well.
    """
    if utensil.length_mm < _SLIM_MM:
        raise Refused(f"The handle is too short: the utensil is only {utensil.length_mm:g} mm long, and the pocket "
                      f"needs at least {_SLIM_MM:g} mm of slim handle; use a utensil with a longer handle.")
    wide = np.array([np.ptp(bounds(slab)[[1, 4]]) for slab in _slabs(utensil, _SLIM_MM)]).round(1)
    thick = calliper(utensil.solid, np.arange(_SLAB / 2, HELD_MM, _SLAB))[:, 1].round(1)
    held, too_wide = int(HELD_MM / _SLAB), wide > WIDTH_RANGE[1]
    if too_wide[-1] and not too_wide[:held // 2].any():                     # slim at its end, not later: the bowl
        raise Refused(f"The handle is too short: less than {_SLIM_MM:g} mm from its end it is already "
                      f"{wide.max():g} mm wide, and the pocket needs it no wider than {WIDTH_RANGE[1]} mm up "
                      "to there; use a utensil with a longer handle.")
    if too_wide.any():
        _check_size(wide.max(), WIDTH_RANGE, "narrow", "wide", _SLIM_MM)
    _check_size(wide[:held].max(), WIDTH_RANGE, "narrow", "wide", HELD_MM)
    _check_size(thick.max(), THICKNESS_RANGE, "thin", "thick", HELD_MM)


def _check_size(value: float, limits: tuple[float, float], under: str, over: str, within_mm: float) -> None:
    low, high = limits
    if not low <= value <= high:
        raise Refused(f"The handle is too {under if value < low else over}: {value:g} mm in its last {within_mm:g} mm, "
                      f"where the pocket takes {low} to {high} mm; use a utensil with another handle.")
