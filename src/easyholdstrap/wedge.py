"""The mouth wedge: it fills the room beside a handle that is slimmer at the pocket's mouth than at its free end.

The pocket has to let the wide end through, so at the mouth such a handle could swing sideways. Two prongs go into the
mouth beside it, and a bridge in front of the mouth joins them; it is also what the fingers hold.

The wedge must not take the clamp's force, or the handle would stay loose. The upper jaw turns and comes down most on
the far side, where it would meet a prong before the handle. So the prongs are cut by the jaw itself, closed a little
further than it has to for this handle at this roll.

It must not fall out by itself either, for it is small, loose and near food. A bump on the prong at the joint's side,
where the wall does not move with the jaw, presses the two prongs together like tweezers (see ``spring``).

It is drawn in the frame of the utensil as it lies in the pocket, a fork turned over (see ``holder``). There +z points to
the lower jaw and -y to the joint, but for the roll. Lengths are in mm, angles in degrees.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise, product

import manifold3d as m3
import numpy as np

from easyholdstrap.fit import Fit
from easyholdstrap.grip import available, jaws, needed, with_wedge
from easyholdstrap.parts import Draft
from easyholdstrap.pocket import HELD_MM, Pocket, build_pocket, slot_for
from easyholdstrap.shapes import FAR, bounds, box, clash, frame, undone, vertices
from easyholdstrap.spring import FLAT, Bump, best_bump
from easyholdstrap.utensil import Utensil

_LEAST_WALL, _THIN = 1.2, 0.9                               # a prong may be thin: two printed lines
_BESIDE, _AT_WALL = 0.15, 0.02                              # room from a prong to the handle's edge, and to the slot:
_FULL = HELD_MM - 1.0                                       # from here on out, and further in, where it can still bend
_UNDER, _CLEAR = 0.3, 0.6                                   # room from the handle's faces to the tongue, to the bridge
_DEPTH, _LEAST_DEPTH = 15.0, 3.0                            # how far the prongs go into the mouth
_FRONT = (HELD_MM + 0.4, HELD_MM + 5.4)                     # the bridge's limits along x: enough for two fingers
_INTO_FRONT = _FRONT[0] + 0.5                                # so far the prongs and the tongue go on into the bridge
_WIDER, _BRIDGE = 2.0, 2.8                                  # the bridge: beyond the slot on each side; its thickness
_TONGUE = 3.0                                               # how far the bridge goes in under a handle that rises
_TONGUE_IN = 0.2 - _BESIDE                                   # its sides, inside the handle's edges: prongs bend by 0.1
_HANGS, _FEET = 0.1, (0.8, 0.65, 0.5)                       # half a printed layer; how far up a prong its foot begins
_DRAWN_OFF = 18.0                                           # so far it slides along the handle, clear of the mouth
_SPARE = 0.5                                                # how much further the jaw can close, at screw 3
_STEPS, _ASIDE, _TO_WALL = 24, 0.05, 1.5                   # the jaw's places while it closes; room beside each
_SLAB, _LAYER = 2.0, 0.1                                    # the pieces that a moving handle and a bump are made of
_EVERYWHERE = (-FAR, FAR)
_AT_MOUTH = box((HELD_MM - 0.2, HELD_MM), _EVERYWHERE, _EVERYWHERE)


def mouth_room(utensil: Utensil, fit: Fit) -> float:
    """The room beside the handle at the pocket's mouth, on the side that has more."""
    return float(max(_rooms(utensil, fit)))


def mouth_wedge(utensil: Utensil, fit: Fit, roll_deg: float) -> Draft | None:
    """The wedge for ``utensil`` in its pocket at this roll; it is printed as it lies in the pocket, +z down.

    ``None`` if it would not surely hold. It takes two prongs, so both sides need room for one that is 0.9 thick and the
    gaps beside it, 1.2 in all, and the closed clamp must leave it 1.2 high, which it does not for a thin straight
    handle. The prongs also need room to bend, or they would hardly press, with the clamp open or closed (see
    ``best_bump``): handles with square edges that were tried got a wedge from 1.5 to 2.3 of room on.
    """
    if min(_rooms(utensil, fit)) < _THIN + 2 * _BESIDE:
        return None
    pocket, snug = build_pocket(utensil, roll_deg, fit), slot_for(utensil, fit.handle_mm - _BESIDE)
    bridge, tongue = _bridge(utensil, snug)
    (jaw, walls), passing = _closing_jaw(utensil, pocket, fit, tongue), _passing(utensil, -FAR, FAR)
    near, far = (_beside(utensil, snug, side) - jaw - passing for side in (-1, 1))
    if (far := _prong(far)) is None:
        return None
    bump = best_bump((near, far), passing, walls, root=_FRONT[0], full=_FULL, thin=_THIN, play=2 * _BESIDE)
    if bump is None:
        return None
    near, far = _sprung(utensil, near, passing, bump) - jaw, far.trim_by_plane((1, 0, 0), bump.start)
    parts = [bridge, tongue - jaw, near, far]
    return Draft(m3.Manifold.batch_boolean(parts, m3.OpType.Add).as_original(),     # added up now, not at each use
                 print_pose=frame([1, 0, 0], [0, -1, 0], [0, 0, -1], [0, 0, 0]))


def _rooms(utensil: Utensil, fit: Fit) -> tuple[float, float]:
    """The room beside the handle at the mouth, on its -y and its +y side."""
    slot, handle = bounds(slot_for(utensil, fit.handle_mm) ^ _AT_MOUTH), bounds(utensil.solid ^ _AT_MOUTH)
    return handle[1] - slot[1], slot[4] - handle[4]


def _passing(utensil: Utensil, low: float, high: float) -> m3.Manifold:
    """Where the handle is, seen from the wedge, while that is drawn off along it.

    It is grown by ``_BESIDE`` in y, and in z from ``low`` under its lowest to ``high`` over its highest place.
    """
    grow, slabs = np.array(list(product((-_DRAWN_OFF, 0), (-_BESIDE, _BESIDE), (low, high)))), []
    for x in np.arange(HELD_MM - _DEPTH - 1, _FRONT[1] + _DRAWN_OFF, _SLAB):
        slab = utensil.solid ^ box((x, x + _SLAB), _EVERYWHERE, _EVERYWHERE)
        if not slab.is_empty():
            slabs.append(m3.Manifold.hull_points((vertices(slab.hull())[:, None] + grow).reshape(-1, 3)))
    return m3.Manifold.batch_boolean(slabs, m3.OpType.Add)


def _bridge(utensil: Utensil, snug: m3.Manifold) -> tuple[m3.Manifold, m3.Manifold]:
    """The bridge in front of the mouth, and its tongue inside, which is empty for most handles.

    A handle that is bent toward the upper jaw leaves room under it at the mouth, and could tip down there until the
    clamp is shut. The bridge then runs under it, no lower than the slot, and its tongue fills some of that room: the
    handle comes to lie on the tongue, never on the bridge, which would tip the wedge. The tongue does not touch the
    prongs, for they have to bend. Any other handle has the bridge on its other side, away from the hand.
    """
    _, left, top, _, right, floor = bounds(snug ^ _AT_MOUTH)
    across = (left - _WIDER, right + _WIDER)
    inside = (HELD_MM - _TONGUE, _INTO_FRONT)
    under = bounds(_passing(utensil, 0, _UNDER) ^ box((inside[0], _FRONT[1]), _EVERYWHERE, _EVERYWHERE))[5]
    if floor - under >= _LEAST_WALL:
        handle = _passing(utensil, -FAR, _CLEAR) ^ box(_EVERYWHERE, _EVERYWHERE, (-FAR, under))
        edges = bounds(utensil.solid ^ _AT_MOUTH)[[1, 4]] + (_TONGUE_IN, -_TONGUE_IN)
        return box(_FRONT, across, (top, floor)) - handle, snug ^ box(inside, edges, (under, FAR))
    handle = _passing(utensil, -_CLEAR, FAR)
    over = bounds(handle ^ box(_FRONT, _EVERYWHERE, _EVERYWHERE))[2]
    return box(_FRONT, across, (over - _BRIDGE, floor)) - handle, m3.Manifold()


def _closing_jaw(utensil: Utensil, pocket: Pocket, fit: Fit, tongue: m3.Manifold
                 ) -> tuple[m3.Manifold, list[m3.Manifold]]:
    """All that the upper jaw passes through, in the utensil frame, until it holds the handle and a little further.

    Also the pocket's walls beside the far prong, with the clamp open and closed so far that it holds the handle.
    """
    parts, back = with_wedge(jaws(pocket, fit), pocket, tongue), undone(pocket.to_pocket)
    close, most = needed(utensil, pocket, parts), available(parts)
    holds = most if close is None else min(close, most)
    beside = box((HELD_MM - _DEPTH, HELD_MM), (0, FAR), _EVERYWHERE)
    walls = [((parts.lower + parts.turned(angle)).transform(back) ^ beside).as_original()
             for angle in (0, holds / parts.arm)]
    end = bounds(parts.upper)[4]            # ``jaws`` cuts it off 1 mm before the wall, but it goes on over the prong
    edge = parts.upper ^ box(_EVERYWHERE, (end - 0.1, end), _EVERYWHERE)
    over_slot = parts.upper ^ box(_EVERYWHERE, (-pocket.out_mm - 1, FAR), _EVERYWHERE)
    to_wall = edge.translate(-_TO_WALL * pocket.to_pocket[:, 1])
    parts = replace(parts, upper=over_slot + m3.Manifold.batch_hull([edge, to_wall]))
    places = [parts.turned(angle).translate([0, aside, 0])
              for angle in np.linspace(0, min(holds + _SPARE, most) / parts.arm, _STEPS) for aside in (-_ASIDE, _ASIDE)]
    swept = m3.Manifold.batch_boolean(places, m3.OpType.Add).transform(back)
    return swept + swept.translate([_INTO_FRONT - HELD_MM, 0, 0]), walls        # no ridge in front of the jaw's face


def _beside(utensil: Utensil, snug: m3.Manifold, side: int) -> m3.Manifold:
    """The slot on this side of the handle, as far as a prong may go into it."""
    handle = bounds(utensil.solid ^ _AT_MOUTH)
    y = sorted(((handle[1] + handle[4]) / 2, side * FAR))
    return ((snug.translate([0, side * (_BESIDE - _AT_WALL), 0]) ^ box((HELD_MM - _DEPTH, _FULL), y, _EVERYWHERE))
            + (snug ^ box((_FULL, _INTO_FRONT), y, _EVERYWHERE)))


def _prong(room: m3.Manifold) -> m3.Manifold | None:
    """The prong that fills this ``room`` beside the handle, as deep as it can be without a thin inner end."""
    for start in np.arange(HELD_MM - _DEPTH, HELD_MM - _LEAST_DEPTH + 0.1):
        end = room ^ box((start, start + 0.1), _EVERYWHERE, _EVERYWHERE)
        if end.is_empty():
            continue
        _, _, top, _, _, bottom = bounds(end)
        halfway = bounds(end ^ box(_EVERYWHERE, _EVERYWHERE, ((top + bottom) / 2, (top + bottom) / 2 + 0.01)))
        if halfway[4] - halfway[1] >= _THIN and bottom - top >= _LEAST_WALL:
            return room ^ box((start, FAR), _EVERYWHERE, _EVERYWHERE)
    return None


def _sprung(utensil: Utensil, near: m3.Manifold, passing: m3.Manifold, bump: Bump) -> m3.Manifold:
    """The prong at the joint's side: thinner where the handle is ``passing`` it, and with its bump.

    The bump has the outline of the prong: it is made of pieces of that, moved out. Its slopes are pieces that lean.
    """
    near = near.trim_by_plane((1, 0, 0), bump.start)
    prong = near - (passing.translate([0, -bump.relief, 0]) ^ box((-FAR, _FULL), _EVERYWHERE, _EVERYWHERE))
    prong = (prong + _foot(utensil, near, prong, bump)).as_original()           # added up now, not for each piece
    pieces, high = [prong], bump.high + _AT_WALL
    knots = [(bump.start, 0), (bump.at - FLAT, high), (bump.at + FLAT, high), (bump.end, 0)]
    layers = np.linspace(0, 1, int(np.ceil(high / _LAYER)) + 1)[1:]     # or gaps would stay behind it where it is thin
    for (a, low), (b, up) in pairwise(knots):
        for share in layers:
            lean = share * (up - low) / (b - a)
            pieces.append((prong ^ box((a, b), _EVERYWHERE, _EVERYWHERE)).transform(
                frame([1, -lean, 0], [0, 1, 0], [0, 0, 1], [0, lean * a - share * low, 0])))
    return m3.Manifold.batch_boolean(pieces, m3.OpType.Add)


def _foot(utensil: Utensil, near: m3.Manifold, thinner: m3.Manifold, bump: Bump) -> m3.Manifold:
    """What the inner end of the prong ``near`` stands on, if it hangs over the bed once it is made ``thinner``.

    For the slot is round down there. It leans in from the thinner prong's lower edge, below the handle, and ends with
    the bump: further out the prong bends, and must not be stiffer. The printer can cross over from here to the bridge.
    It is as wide as the handle leaves room for when the prongs are pressed together.
    """
    _, _, _, _, inner, low = bounds(thinner ^ box((bump.start, bump.start + 0.1), _EVERYWHERE, _EVERYWHERE))
    end = near ^ box((bump.start, bump.end), _EVERYWHERE, _EVERYWHERE)
    if bounds(near)[5] - low > _HANGS:
        for up in _FEET:
            foot = end.trim_by_plane((0, -1, 1), (low - up - inner) / np.sqrt(2))
            if clash(foot.translate([0, bump.swing - _BESIDE, 0]), utensil.solid) < 0.001:
                return foot
    return m3.Manifold()
