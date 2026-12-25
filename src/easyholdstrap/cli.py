"""The ``easyholdstrap`` command."""

from __future__ import annotations

import argparse
import math
import re
import shlex
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path

import manifold3d as m3

from easyholdstrap.errors import Refused
from easyholdstrap.fit import load_fit, save_fit
from easyholdstrap.holder import build_holder
from easyholdstrap.output import write_holder, write_pocket, write_test_pieces
from easyholdstrap.reading import read_utensil
from easyholdstrap.shapes import bounds
from easyholdstrap.sizing import Picks, Real, check_pocket, laid_out, places, seems_upside_down, sized
from easyholdstrap.utensil import EXAMPLE, Utensil, check_name, example_fork, load_utensil, save_utensil, utensil_names

UTENSILS = {EXAMPLE: example_fork}                          # those that come with easyholdstrap
_POINTS = ("--end", "--tip", "--food")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command ``argv`` (default: the process's arguments) and return its exit code."""
    args = _parser().parse_args(_joined(sys.argv[1:] if argv is None else argv))
    try:
        args.run(args)
    except Refused as refusal:
        print(f"easyholdstrap: {refusal}", file=sys.stderr)
        return 1
    return 0


def _joined(words: Sequence[str]) -> list[str]:
    """``--end -1,2,3`` as ``--end=-1,2,3``: argparse takes any other word with a minus in front for an option."""
    joined = list(words[:1])
    for before, word in pairwise(words):
        if before in _POINTS and re.match(r"-[\d.]", word):
            joined[-1] += f"={word}"
        else:
            joined.append(word)
    return joined


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="easyholdstrap", description="Makes printable files for a strap-on fork and "
                                                                   "spoon holder.")
    parser.set_defaults(run=_open_page)
    commands = parser.add_subparsers(metavar="COMMAND", help="what to do; without any, a page opens in the browser")

    pieces = commands.add_parser("test-pieces", help="write the pieces to print first: two arms, a screw and the key")
    pieces.add_argument("--out", required=True, metavar="FOLDER", help="where the files go")
    pieces.set_defaults(run=_test_pieces)

    _add_utensil_commands(commands.add_parser("utensil", help="add a fork or spoon of your own, or list all"))

    for name, write, what in (("holder", write_holder, "write every part of the holder for a utensil"),
                              ("pocket", write_pocket, "write only the pocket for a utensil, and its wedge if any")):
        whole = commands.add_parser(name, help=what)
        whole.add_argument("--utensil", required=True, metavar="NAME",
                           help=f"the fork or spoon: {EXAMPLE}, or one that you added (uv run easyholdstrap utensil "
                                "add)")
        whole.add_argument("--palm-width", type=float, required=True, metavar="MM",
                           help="across the palm, without the thumb")
        whole.add_argument("--hand", choices=("left", "right"), required=True, help="the hand that wears it")
        whole.add_argument("--roll", type=float, default=0.0, metavar="DEGREES",
                           help="how far the utensil is turned about its own handle (default: 0)")
        whole.add_argument("--strap", type=float, default=25.0, metavar="MM",
                           help="how wide the strap is (default: 25)")
        whole.add_argument("--out", required=True, metavar="FOLDER", help="where the files go")
        whole.set_defaults(run=_holder, write=write)

    fit = commands.add_parser("fit", help="show the printing clearances, or change them from now on")
    fit.add_argument("--thread", type=float, metavar="MM", help="between the screw's thread and its hole")
    fit.add_argument("--teeth", type=float, metavar="MM", help="kept between the teeth of a closed joint")
    fit.add_argument("--key", type=float, metavar="MM", help="between the key and the screw's socket, across flats")
    fit.add_argument("--handle", type=float, metavar="MM", help="around the utensil's handle in the pocket")
    fit.set_defaults(run=_fit)
    return parser


def _add_utensil_commands(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    add = commands.add_parser(
        "add", help="add a fork or spoon of your own from a 3D model of it",
        description="Adds a fork or spoon of your own from a 3D model of it, for example one made from photos. Run it "
                    "without --widest and --mouth first: it then says where to measure the handle, and saves nothing.",
        epilog="The three points are places on the utensil's surface, as X,Y,Z in the coordinates of FILE, in whatever "
               "unit it has. In a .glb they are those after all its pieces are put in their places. Some programs "
               "turn a .glb or .obj when they open it, and then show other coordinates than the file has.")
    add.add_argument("file", metavar="FILE", help="the 3D model: an .stl, .obj or .glb file")
    add.add_argument("--name", required=True, help="what to call it from now on")
    add.add_argument("--kind", choices=("fork", "spoon"), required=True)
    point = _numbers("X,Y,Z", "12.5,-3,40")
    add.add_argument("--end", type=point, required=True, metavar="X,Y,Z", help="the very end of the handle")
    add.add_argument("--tip", type=point, required=True, metavar="X,Y,Z", help="the tip at the other end")
    add.add_argument("--food", type=point, required=True, metavar="X,Y,Z",
                     help="anywhere on the side that carries food: the hollow side, from which you eat")
    add.add_argument("--length", type=float, required=True, metavar="MM",
                     help="how long the real one is, measured in a straight line from the handle's end to the tip, not "
                          "along its curve")
    size = _numbers("WIDTH,THICKNESS", "17,2.4")
    add.add_argument("--widest", type=size, metavar="WIDTH,THICKNESS",
                     help="the real handle's size in mm at the first place, where it is widest near its end")
    add.add_argument("--mouth", type=size, metavar="WIDTH,THICKNESS",
                     help="its size in mm at the second place, where it goes into the pocket")
    add.add_argument("--replace", action="store_true", help="take the place of an earlier utensil with this name")
    add.add_argument("--as-clicked", action="store_true",
                     help="keep --end and --tip as they are, although the handle is wider than the other end")
    add.set_defaults(run=_add_utensil)
    commands.add_parser("list", help="show the names of all utensils").set_defaults(run=_list_utensils)


def _numbers(form: str, example: str) -> Callable[[str], tuple[float, ...]]:
    """Reads as many numbers as ``example`` has, with commas between them."""
    def read(text: str) -> tuple[float, ...]:
        try:
            numbers = tuple(float(word) for word in text.split(","))
        except ValueError:
            numbers = ()
        if len(numbers) != len(example.split(",")) or not all(map(math.isfinite, numbers)):
            raise argparse.ArgumentTypeError(f"{text!r} is not {form}; write numbers with commas between them and no "
                                             f"spaces, for example {example}")
        return numbers
    return read


def _open_page(args: argparse.Namespace) -> None:
    from easyholdstrap.page import app                      # NiceGUI takes a second to load; no other command needs it
    app.run()


def _test_pieces(args: argparse.Namespace) -> None:
    for path in write_test_pieces(_folder(args), load_fit()):
        print(path)


def _folder(args: argparse.Namespace) -> Path:
    """Where the files go. An empty name would mean the folder in which the command was started."""
    if not args.out.strip():
        raise Refused("--out needs the name of a folder, for example --out my-holder.")
    return Path(args.out)


def _holder(args: argparse.Namespace) -> None:
    folder = _folder(args)
    holder = build_holder(_utensil(args.utensil), hand=args.hand, palm_width_mm=args.palm_width, roll_deg=args.roll,
                          strap_mm=args.strap, fit=load_fit())
    for path in args.write(folder, holder):
        print(path)
    print(f"\nWith the {holder.utensil.kind} level, the middle of its handle is {holder.handle_height_mm:.1f} mm off "
          f"the skin\nand the highest part of the holder {holder.highest_mm:.1f} mm off the skin.")
    for note in holder.notes:
        print(f"\n{note}")
    print("\nRead README.txt before you print.")


def _utensil(name: str) -> Utensil:
    if name in UTENSILS:
        return UTENSILS[name]()
    saved = utensil_names()
    if name not in saved:
        raise Refused(f"There is no utensil named {name!r}; choose one of these: {', '.join([*UTENSILS, *saved])}.")
    return load_utensil(name)


def _list_utensils(args: argparse.Namespace) -> None:
    for name in UTENSILS:
        print(f"{name} (comes with easyholdstrap)")
    for name in utensil_names():
        print(name)


def _add_utensil(args: argparse.Namespace) -> None:
    check_name(args.name, args.replace)
    if (args.widest is None) != (args.mouth is None):
        raise Refused("--widest and --mouth belong together; give both, or neither to be told where to measure.")
    read = read_utensil(args.file)
    picks = Picks(*(tuple(value * read.per_file_unit for value in point) for point in (args.end, args.tip, args.food)))
    solid = laid_out(read.solid, picks, args.length, args.as_clicked)
    about_model = *read.notes, *_on_food_side(args, solid)
    if args.widest is None:
        _say_where_to_measure(args, solid, about_model)
        return
    real = Real(args.length, args.widest, args.mouth)
    utensil, notes = sized(args.name, args.kind, solid, real)
    check_pocket(utensil, real, load_fit())
    folder = save_utensil(utensil, args.replace)
    print(f"{args.name} is saved in {folder}\n\nIts handle now has the sizes you measured:")
    for place, (width, thick) in zip(places(solid), (real.widest, real.mouth)):
        print(f"  {place.from_end_mm:g} mm from the free end, {width:g} mm wide and {thick:g} mm thick (it was "
              f"{place.width_mm:.1f} and {place.thickness_mm:.1f} mm in the model)")
    for note in (*about_model, *notes):
        print(f"\n{note}")
    print(f"\nThe files of a pocket for it come with\n  uv run easyholdstrap pocket --utensil {shlex.quote(args.name)} "
          "--palm-width MM --hand SIDE --out FOLDER")


def _on_food_side(args: argparse.Namespace, solid: m3.Manifold) -> tuple[str, ...]:
    """A note if ``--food`` seems to be a point on the wrong side."""
    if not seems_upside_down(solid):
        return ()
    replacing = " and with --replace" if args.widest else ""
    return (f"--food seems to be on the back of the {args.kind}. Look at that point in the program that showed you its "
            "coordinates: it has to be on the hollow side, from which you eat. If it is not, the holder would hold the "
            f"{args.kind} upside down: give the same command again with a point on the other side{replacing}.",)


def _say_where_to_measure(args: argparse.Namespace, solid: m3.Manifold, notes: tuple[str, ...]) -> None:
    _, low, _, _, high, _ = bounds(solid)
    print(f"The 3D model is {args.length / (high - low):.1f} times as long as it is wide. If your {args.kind} is not, "
          "a part of it\nis missing in the model, or a point is in the wrong place.")
    for note in notes:
        print(f"\n{note}")
    print(f"\nMeasure the handle of your {args.kind} in two places, with a calliper if you have one:")
    for option, place in zip(("--widest", "--mouth"), places(solid)):
        print(f"  {option}: {place.from_end_mm:g} mm from the free end (in the model it is {place.width_mm:.1f} mm "
              f"wide and {place.thickness_mm:.1f} mm thick there)")
    print("\nNothing is saved yet. Give the same command again, and add what you measured, in mm:\n"
          "  --widest WIDTH,THICKNESS --mouth WIDTH,THICKNESS")


def _fit(args: argparse.Namespace) -> None:
    given = {f"{name}_mm": getattr(args, name) for name in ("thread", "teeth", "key", "handle")
             if getattr(args, name) is not None}
    fit = replace(load_fit(), **given)
    if given:
        save_fit(fit)
    for name, value in asdict(fit).items():
        print(f"{name.removesuffix('_mm')} {value:g} mm")
