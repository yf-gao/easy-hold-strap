"""What a README.txt says: how to print the parts, put them together and use them.

It is written for someone at home with a printer who has never seen this project. What it says about how a part lies and
how large it is was measured on the very meshes that are written. The page says some of the same sentences.
"""

from __future__ import annotations

import re
import textwrap
from itertools import product

import numpy as np
import trimesh

from easyholdstrap.checks import hand_touches
from easyholdstrap.fit import Fit
from easyholdstrap.holder import Holder
from easyholdstrap.motion import SWINGS, TILTS
from easyholdstrap.shapes import bounds

WARNINGS = "This is not a medical device. Printed plastic is not food-safe by default."
SWING = "Swing is where the handle points: 0 to the thumb's side, 90 along the fingers."
TILT = "Tilt is how far the tip is lifted off the palm: 0 is level, 50 is high, -20 is down toward the palm."
NEW_POCKET = "Another roll needs a new pocket."
GUIDE = "docs/print-results.md"
_LINE = 100                                                 # characters in a line of a README.txt, at most
_ONE_LAYER = 0.2                                            # what hangs less than this over the bed needs no support
_CLEARANCE = "A clearance is a gap left on purpose, so that printed parts can move in each other."
_NOTHING_TO_SET = f"There is nothing to set. Change one only if a part is too tight or too loose, as {GUIDE} says."

Parts = dict[str, trimesh.Trimesh]                          # finished and lying for the printer, by the part's name

_ON_SCREWS = """\
Never turn a screw in without the part that it holds: alone it goes too deep and can break through the plastic. Close
the teeth before you tighten: the two parts then no longer turn. Tighten by hand with the key, then take the key
off."""
_PUT_ON_POCKET = """\
Screw 2: hold the pocket's round disc against the link's upright disc, teeth into teeth, with the long line on the edge
of the pocket's disc at one of the marks on the link. Keep it pushed there while you turn the screw through it into the
link."""
_ANGLES = f"""\
{SWING} Screw 1 holds it, and the link's long line shows it on the plate. {TILT} Screw 2 holds it, and the pocket's long
line shows it on the link."""


def holder_readme(holder: Holder, parts: Parts, files: dict[str, str]) -> str:
    """For the whole holder. ``files`` gives the name of each part's file."""
    kind = holder.utensil.kind
    return _filled(f"""\
EASYHOLDSTRAP HOLDER for {_called(holder)}

For a {holder.hand} hand with a palm {holder.palm_width_mm:g} mm wide.

First print and try the test pieces, then the pocket alone, as {GUIDE} in the easyholdstrap project says. Go on only
when they have passed: the two closed test arms measure 16.3 mm or less (if it is a little more, see the table there).


WHAT TO PRINT

{_what_to_print(holder.utensil.kind, files)}


HOW TO PRINT IT

{_how_it_lies(parts)}


CLEAN THE PARTS

{_what_to_clean(holder, parts)}


WHAT ELSE YOU NEED

- A hook-and-loop strap, {holder.strap_mm:g} mm wide and at most {_strap_thick(holder.fit):g} mm thick, that goes round
your hand and folds back a few centimetres at both ends. It needs hooks at both ends and loops between them, all on the
same face. A strap with hooks on one face and loops on the other does not hold here.
- A soft pad, 3 mm thick (foam or neoprene), as large as the plate, {_across(parts["plate"].vertices)}, and something to
stick it on with.


PUT IT TOGETHER

All three screws are the same; the numbers say where they go. {_ON_SCREWS}

1. Stick the pad under the plate and cut the two slots free.
2. Take the slot on the thumb's side, the one farther from the 90 on the plate. Pull one end of the strap
through it from the pad's side, the face with the hooks toward the near end of the plate. Then fold it outward over the
end of the plate and press it onto itself.
3. Screw 1: lay the link on the plate, teeth into teeth, with the long line on the edge of the link's flat disc at one
of the marks on the plate. Put the screw through the link and turn it into the plate.
4. {_PUT_ON_POCKET}
5. {_put_in_screw_3(kind)}
6. Put the {kind} in, as the next part says. Then put the plate on your palm just below the fingers, the 0 of its scale
toward the fingers and the 90 toward the little finger. Take the strap between the thumb and the index finger, round the
back of the hand and up through the other slot. Do not twist it: the face with the hooks stays outside, away from the
hand. Fold this end outward too, and press it onto itself.

The strap should be snug, not tight. Take the holder off if your hand tingles, goes cold or changes colour. Look at
the skin after each use.

Before the first meal, do the test "Worn" in section 3 of {GUIDE}.


THE {kind.upper()}

{_how_to_hold(holder)}


SET THE ANGLES

{_ANGLES}

Take the holder off for this, or let someone help. Set the angles, put it on, try it without food, and repeat.

- Swing: loosen screw 1 by one turn, lift the link off the teeth, turn it and let it drop back.
- Tilt: hold the pocket, for it tips down by itself. Then loosen screw 2 by one turn, pull the pocket sideways off the
teeth, turn it, push it back into them and keep it pushed while you tighten.

Tighten either screw only when the part no longer turns by hand: then the teeth are in each other. One tooth is 10
degrees. The marks help you to find an angle again. Stay within them: the parts were not checked beyond.

{_touching(holder)}


CLEARANCES

{_on_clearances(holder.fit)}


ABOUT THIS HOLDER

{_about(holder)}


WHAT WAS NOT CHECKED

{_not_checked("how the holder fits and feels on your real hand")}

{WARNINGS}
""")


def pocket_readme(holder: Holder, parts: Parts, files: dict[str, str]) -> str:
    """For one pocket, and its wedge if it has one, that goes on a holder that is there already."""
    kind = holder.utensil.kind
    return _filled(f"""\
EASYHOLDSTRAP POCKET for {_called(holder)}

For a {holder.hand} hand with a palm {holder.palm_width_mm:g} mm wide.

First print and try the test pieces, as {GUIDE} in the easyholdstrap project says. Go on only when they have passed: the
two closed test arms measure 16.3 mm or less (if it is a little more, see the table there). Then try this pocket as
section 2 there says. The screw and the key of the test pieces fit it.


WHAT TO PRINT

{_what_to_print(holder.utensil.kind, files)}


HOW TO PRINT IT

{_how_it_lies(parts)}


CLEAN THE PARTS

{_what_to_clean(holder, parts)}


PUT IT ON THE HOLDER

Take the holder off your hand first, or let someone help: this takes two hands.

{_ON_SCREWS}

1. If another pocket is on the holder, hold it, take out screw 2, the one through its round disc, and pull that pocket
off sideways.
2. {_PUT_ON_POCKET}
3. {_put_in_screw_3(kind)}


THE {kind.upper()}

{_how_to_hold(holder)}


CLEARANCES

{_on_clearances(holder.fit)}


ABOUT THIS POCKET

{_about(holder)}

{_ANGLES}

{_touching(holder)}


WHAT WAS NOT CHECKED

{_not_checked("how the pocket sits on your own holder and hand")}

{WARNINGS}
""")


def test_pieces_readme(fit: Fit) -> str:
    return _filled(f"""\
EASYHOLDSTRAP TEST PIECES

Print one of each, in the filament meant for the holder. Leave them lying as they are in the files, and print them
without support:

  test-arm-a.stl   the short arm with the threaded hole, teeth up
  test-arm-b.stl   the long arm with a small hole for the weight, teeth up
  screw.stl        standing on its head
  key.stl          standing on its grip

Then try them as {GUIDE} in the easyholdstrap project says, and write down what happened. Do not print any part of the
real holder before these pieces have passed.

{_CLEARANCE} Here: thread {fit.thread_mm:g} mm, all round the screw; key {fit.key_mm:g} mm, in total between the key and
its hole. {_NOTHING_TO_SET}

Not checked: how strong the pieces are, whether the joint holds a load, and how they print on your printer. The test is
there to find out.

{WARNINGS}
""")


def _filled(text: str) -> str:
    """``text`` with its lines broken anew, for the names and sizes put into it have any length.

    A new line begins only at an empty line, at a list's "- " or "1. ", and at two spaces, which keep a table as it is.
    """
    lines = re.sub(r"(?<!\n)\n(?!\n|- |\d\. |  |\Z)", " ", text).split("\n")
    return "\n".join(line if line.startswith("  ") else textwrap.fill(
        line, _LINE, subsequent_indent=" " * len(re.match(r"- |\d\. |", line)[0]), break_long_words=False,
        break_on_hyphens=False) for line in lines)


def _called(holder: Holder) -> str:
    return " ".join(holder.utensil.name.split()) or f"your {holder.utensil.kind}"


def _strap_thick(fit: Fit) -> float:
    """The pocket's disc passes over the strap, lower with more of this clearance, and must not press on it."""
    return 2.5 if fit.teeth_mm <= 0.35 else 2.0


def _what_to_print(kind: str, files: dict[str, str]) -> str:
    what = {"plate": "the flat part on the palm", "link": "joins the plate and the pocket",
            "pocket": f"holds the {kind}'s handle", "wedge": "a small part that goes in beside the handle",
            "screw": "all the same", "key": "turns the screws"}
    wide = max(map(len, files.values()))
    table = "\n".join(f"  {3 if name == 'screw' else 1} x  {file:{wide}}  {what[name]}" for name, file in files.items())
    on_wedge = ("The wedge is small and loose: not for someone who might put it in their mouth or swallow it."
                if "wedge" in files else
                f"This {kind} needs no wedge. If a wedge file lies in this folder, it is from an earlier print: do not "
                "use it.")
    rest = "; PLA or PETG for the rest" if len(files) > 1 else ""
    return f"{table}\n\n{on_wedge}\n\nFilament: PETG for the pocket, because it has to bend{rest}."


def _how_it_lies(parts: Parts) -> str:
    """What hangs in the air was measured layer by layer, on the parts for many handles and rolls.

    The link and the pocket need support at the same places in all of them, but wedges differ. None of those places is
    over the part itself. What is over it are roofs of round holes and the strip that ends on the pocket's tie.
    """
    hangs = _prongs_hang(parts["wedge"]) if "wedge" in parts else 0.0
    text = """\
Leave every part as it lies in its file. Support goes under plastic that would start in the air. Let it stand only on
the bed, never on the part itself, where it would fill the gap, the slot and the screw holes. Most slicing programs call
this "on build plate only" or "touching buildplate". A brim is a thin rim that holds a part to the bed.
"""
    if "link" in parts or "wedge" in parts and hangs <= _ONE_LAYER:
        text += """
Support is set for the whole bed. Turn it off for the parts marked "no support", which most programs can do part by
part, or print them on their own.
"""
    if "link" in parts:
        text += f"""
- plate, screws and key: no support.
- link: a brim, for it stands on only {_stands_on(parts["link"])}. Support under the flat disc that
sticks out, and under the round bulge below it. The brim runs close under the lowest teeth: cut it off there with
care. The marks on the edge of the upright disc may come out rough."""
    text += f"""
- pocket: a brim, for it is 52 mm high and stands on only {_stands_on(parts["pocket"])}. Support under the round disc
and under the two rings near the top. A thin gap runs across one wide side, 17 mm above the bed. The strip over it needs
no support: a thin tie carries its outer end. You cut the tie later."""
    if "wedge" in parts:
        text += "\n- wedge: " + (
            f"a brim, and support under its prongs: their ends are up to {hangs:.1f} mm above the bed."
            if hangs > _ONE_LAYER else "a brim, which keeps its thin prongs on the bed; no support.")
    return text


def _stands_on(mesh: trimesh.Trimesh) -> str:
    return _across(mesh.vertices[mesh.vertices[:, 2] < 0.01])


def _across(points: np.ndarray) -> str:
    longer, shorter = sorted(np.ptp(points[:, :2], axis=0), reverse=True)
    return f"{longer:.0f} x {shorter:.0f} mm"


def _prongs_hang(wedge: trimesh.Trimesh) -> float:
    """How far over the bed the inner end of a prong is, for the one that is higher. The prongs point toward -x."""
    prongs = (wedge.vertices[wedge.vertices[:, 1] * side > 0] for side in (1, -1))
    return max(prong[prong[:, 0] < prong[:, 0].min() + 1][:, 2].min() for prong in prongs)


def _what_to_clean(holder: Holder, parts: Parts) -> str:
    link = "" if "link" not in parts else """
- Link, flat disc: make the side that was on support smooth. The head of screw 1 rests on it."""
    _, _, low, _, _, high = bounds(holder.drafts["pocket"].ties[0])
    return f"""\
Take off the brims and all support before you put anything together.

- Pocket, round disc: its edge passes only 0.8 mm above the plate. Support that is left on it scrapes there and keeps
the teeth between plate and link from closing.
- Pocket, gap: cut the tie, or the clamp cannot close. It is the bit of plastic, 1.2 mm thick and {high - low:.0f} mm
wide, that shuts the gap at its end away from the round disc. Lay the pocket on a table and push a knife through the tie
from outside, away from your fingers. It is cut when a strip of paper slides along the whole gap, and the upper half of
the clamp then gives a little under your thumb. Do not cut at the gap's other end: the upper half hangs on the plastic
there.{link}
- Teeth, threads and the slot for the handle: no strings and no crumbs. Support stands close under the lowest teeth of
the pocket's round disc: look there too."""


def _put_in_screw_3(kind: str) -> str:
    return f"""\
Screw 3, the one beside the handle: put it through the ring without a thread and turn it into the other ring until its
head just rests. Tighten it only when the {kind} is in."""


def _how_to_hold(holder: Holder) -> str:
    """How the utensil goes in and out, with its wedge if it has one."""
    kind = holder.utensil.kind
    way_round = """\
. The fork's hollow side, the one toward which the tines bend, goes toward the thin gap, not toward the plate. When your
palm looks down, the tines then point down into the food.""" if holder.utensil.pokes else """\
 and its food side toward the plate, not toward the thin gap. The food side is the hollow one, from which you eat."""
    put_in = f"Loosen screw 3. Push the handle into the pocket until it stops, its free end first{way_round}"
    tighten = f"Tighten screw 3 and pull at the {kind}. It must not come out, and nothing may crack."
    if_loose = f"""\
If the {kind} can be pulled out, tighten screw 3 further. If the two halves of the clamp already touch, the clearance
round the handle must be smaller: see section 2 of {GUIDE}."""
    loosen = f"To wash the {kind}, loosen only screw 3, by one turn or a little more."
    slips = f"push lightly at the {kind}'s tip: nothing may slip."
    tight = "with the key until they are tight by hand"
    if_one_was_loose = f"""\
Do this before you put the holder on, or let someone help, for it takes two hands. If a screw had come loose, look at
it again after a few bites, and write it down in section 3 of {GUIDE}."""
    after = """\
Keep the printed parts out of hot water and the dishwasher: heat can soften them.

Another fork or spoon needs a pocket of its own. To change the pocket, take the holder off your hand or let someone
help, for it takes two hands. Take out screw 2 and put the other pocket on in the same way."""
    if "wedge" not in holder.drafts:
        return f"""\
1. {put_in}
2. {tighten}

Before each meal, turn all three screws {tight}, pull at the {kind} again, and {slips}
{if_one_was_loose}

{if_loose}

{loosen} Pull the {kind} out. {after}"""
    return f"""\
This {kind} needs its wedge, a small loose part. That is not for someone who might put it in their mouth or swallow it.

1. {put_in}
2. Leave screw 3 loose. Put the wedge over the slim part of the handle, its two prongs toward the pocket. One prong has
a bump near its end, less than 1 mm high: feel for it with a fingernail. That prong goes on the side of the toothed
joint; if it is on the other side, turn the wedge over.
3. Push the prongs into the pocket, one on each side of the handle, until the bridge that joins them touches the pocket.
4. Hold the {kind} in place, turn everything over and shake. The wedge must stay in. If it falls out or moves, do not
eat with it: see section 2 of {GUIDE}.
5. {tighten}

Before each meal, loosen screw 3, look whether the wedge is there and whole, and do steps 4 and 5 again. Then turn
screws 1 and 2 {tight} too, and {slips} {if_one_was_loose}

{if_loose}

{loosen} Pull out the wedge by its bridge, then the {kind}. Never pull at the wedge while screw 3 is tight: a prong can
break. {after}"""


def _touching(holder: Holder) -> str:
    """Where the standard hand is in the way of this holder. It was looked up which part of the hand that is."""
    at: dict[str, list[tuple[int, int]]] = {}
    for swing, tilt in product(SWINGS, TILTS):
        for name in hand_touches(holder, swing, tilt):
            at.setdefault(name, []).append((swing, tilt))
    said = []
    for name, angles in at.items():
        swings, highest = _runs(sorted({swing for swing, _ in angles})), max(tilt for _, tilt in angles)
        with_tilt = "" if name.startswith("key") else f" with tilt {highest}{' or lower' * (highest > TILTS[0])}"
        said.append(touch(name, holder.utensil.kind, f"at swing {swings}{with_tilt}"))
    return " ".join([*(said or ["Nothing touches the hand at any of these angles."]),
                     "That is for a standard hand as wide as yours. Your own is different, so try it without food."])


def touch(name: str, kind: str, where: str) -> str:
    """What is said about a body that ``hand_touches`` names. ``where`` says at which angles, as "here" does."""
    if name.startswith("key"):
        return f"The key for {name.replace('key', 'screw')} meets the thumb {where}: move the thumb aside."
    return f"The {kind if name == 'utensil' else name} can touch the thumb or the fingers {where}."


def heights(holder: Holder) -> str:
    return (f"With the {holder.utensil.kind} level, the middle of its handle is {holder.handle_height_mm:.1f} mm off "
            f"your skin and the highest part of the holder {holder.highest_mm:.1f} mm.")


def _runs(swings: list[int]) -> str:
    """``[20, 30, 90]`` as "20 to 30 and 90"."""
    runs: list[list[int]] = []
    for swing in swings:
        if runs and swing - runs[-1][-1] == SWINGS.step:
            runs[-1].append(swing)
        else:
            runs.append([swing])
    return " and ".join(f"{run[0]} to {run[-1]}" if len(run) > 1 else f"{run[0]}" for run in runs)


def _on_clearances(fit: Fit) -> str:
    return f"""\
{_CLEARANCE} Here: thread {fit.thread_mm:g} mm, all round the screw; key {fit.key_mm:g} mm, in total between the key and
its hole; handle {fit.handle_mm:g} mm, all round the handle; teeth {fit.teeth_mm:g} mm, between closed teeth.
{_NOTHING_TO_SET}"""


def _about(holder: Holder) -> str:
    kind = holder.utensil.kind
    roll = (f"Roll {holder.roll_deg:g} degrees: the {kind} is turned that far about its own handle." if holder.roll_deg
            else f"Roll 0 degrees: the {kind} is not turned about its own handle.")
    return "\n\n".join([f"""\
{roll} {NEW_POCKET}

{heights(holder)}""", *holder.notes])


def _not_checked(worn: str) -> str:
    return f"""\
The software only checked that each part is one closed solid and that the parts fit on the screen. These were not
checked: how strong they are, how they print, and {worn}."""
