"""What the page asks for, one thing after the other: what to do, and how."""

from __future__ import annotations

# By the names that ``Setup.missing`` gives, in the order in which they are asked for.
STEPS: dict[str, tuple[str, str]] = {
    "model": ("Load a 3D model of your fork or spoon", "It stays on this computer."),
    "end": ("Click the handle's end", "It is the end that is farthest from the food."),
    "tip": ("Click the tip", "It is the other end, the one with the food."),
    "way": ("Is this how you want to eat with it?", "The picture shows a hand with its palm down, as it is when you "
                                                    "eat. Press “Yes, like this” or “Turn it over” below the picture."),
    "length": ("Measure the length, and type it", "Measure in a straight line from the handle's end to the tip, not "
                                                  "along the curve."),
    "widest": ("Measure the handle at the mark “Widest”", "Hold the ruler or calliper straight across the handle: "
                                                          "first the width, then the thickness."),
    "mouth": ("Measure the handle at the mark “Mouth”", "The pocket is the printed part that holds the handle, and its "
                                                        "opening, the mouth, will be there. First the width, then the "
                                                        "thickness."),
    "hand": ("Is it for your left or your right hand?", "Press one of the two buttons."),
    "palm": ("Measure your palm, and type its width", "Measure straight across the palm, without the thumb."),
}
OF_THE_HAND = "hand", "palm"                                # a utensil can be saved without them

# What the picture of the utensil on the hand shows, by the way it is held there: as a fork is, or as a spoon is.
HELD_AS = {
    "fork": "Held like this, it sticks into the food: when your palm looks down, its food side looks down too, and "
            "its tips point down. A fork is held like this.",
    "spoon": "Held like this, it carries food: when your palm looks down, its food side looks up. A spoon is held "
             "like this."}
NOT_ITS_KIND = {                                            # when its shape says that it is of the other kind
    "fork": "This model has no tines, so it looks like a spoon. Held like this, food falls off it. From here on the "
            "page and the files call it a fork.",
    "spoon": "This model has tines, so it looks like a fork. Held like this, it cannot stick into food. From here on "
             "the page and the files call it a spoon."}
ARROW_SAYS = "The green arrow stands on the food side, which is the hollow side."
TOO_FLAT = ("This model is too flat to show which side is the hollow one, so the green arrow only marks the side that "
            "the page takes for it. Later, put the real one into the pocket with its hollow side where the arrow is.")


def way_words(kind: str, looks_like: str, is_sure: bool) -> tuple[str, ...]:
    """The sentences under the picture, for a utensil that is held as ``kind`` and has the shape of ``looks_like``."""
    return (HELD_AS[kind], *((NOT_ITS_KIND[kind],) if kind != looks_like else ()), ARROW_SAYS if is_sure else TOO_FLAT)
