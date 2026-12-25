"""A mesh without a size becomes a utensil that lies right and has the sizes that were measured."""

from __future__ import annotations

from dataclasses import replace

import manifold3d as m3
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit
from easyholdstrap.pocket import HELD_MM
from easyholdstrap.shapes import bounds, box, cyl, sections, vertices
from easyholdstrap.sizing import Misclicked, Picks, Real, check_pocket, laid_out, places, sized
from easyholdstrap.solid import to_manifold
from easyholdstrap.utensil import Utensil
from helpers import FORK, bar, curved
from test_reading import SPOON_SOLID, wavy

SPOON_PICKS = Picks(end=(0, 0, 0.2), tip=(181, 0, -13), food=(155, 0, -22))
ON_THE_BACK = replace(SPOON_PICKS, food=(80, 0, -4.8))      # below the handle
FORK_PICKS = Picks(end=(0, 0, 0), tip=(180, 3, 12), food=(80, 0, 1.25))
MEASURED = Real(180, widest=(18, 2.4), mouth=(13, 3.0))
IN_THE_MESH = np.array([[16.46, 1.99], [12.71, 1.99]])                              # SPOON_SOLID is 181.4 long


def strewn(solid: m3.Manifold, picks: Picks, size: float = 0.83) -> tuple[m3.Manifold, Picks]:
    """Both turned, moved and scaled at random, the same way each time."""
    turn, away = Rotation.random(random_state=3).as_matrix(), np.array([40, -70, 25])
    at = {name: tuple(size * turn @ point + away) for name, point in vars(picks).items()}
    return solid.transform(np.column_stack([size * turn, away])), Picks(**at)


def laid(solid: m3.Manifold = SPOON_SOLID, picks: Picks = SPOON_PICKS, length: float = 180, **how) -> m3.Manifold:
    return laid_out(*strewn(solid, picks), length, **how)


def middles(solid: m3.Manifold, *along: float) -> np.ndarray:
    """The middles of these sections, as rows of y and z."""
    return sections(solid, along).reshape(-1, 2, 2).mean(axis=1)


def straight_length(solid: m3.Manifold) -> float:
    """As a ruler from the end to the tip shows it."""
    points = vertices(solid.hull())
    return max(np.linalg.norm(points - point, axis=1).max() for point in points)


# ---- how it lies

def test_laid_out_finds_the_frame():
    spoon = laid()
    assert bounds(spoon)[0] == pytest.approx(0, abs=1e-4)
    assert straight_length(spoon) == pytest.approx(180, abs=0.5)
    assert middles(spoon, 5, 50) == pytest.approx(np.zeros((2, 2)), abs=0.05)
    bowl = spoon.ray_cast([150, 0, 60], [150, 0, -60])
    assert bowl[0].position[2] < bounds(spoon ^ box((145, 155), (-30, 30), (-60, 60)))[5] - 5        # hollow from +z


def test_the_other_side_is_the_food_side_if_that_was_clicked():
    over, under = laid(), laid(picks=ON_THE_BACK)
    assert bounds(under)[[1, 2, 4, 5]] == pytest.approx(-bounds(over)[[4, 5, 1, 2]], abs=0.05)


@pytest.mark.parametrize("food", [(155, 13, -20), (155, -13, -20), (150, 0, -22), (60, 5, -0.5)], ids=str)
def test_the_handle_lies_flat_wherever_the_food_side_was_clicked(food):
    """The wall of a bowl slopes, and with a handle that lies askew its thickness would be wrong."""
    lying = laid(picks=replace(SPOON_PICKS, food=food))
    assert np.ptp(sections(lying, [5, 50]).reshape(-1, 2, 2), axis=1) == pytest.approx(IN_THE_MESH, abs=0.05)


def test_a_round_handle_lies_as_the_food_side_was_clicked():
    """It has no flat side to go by."""
    spoon = cyl(4, 0, 150).rotate([0, 90, 0]) + box((149, 180), (-15, 15), (-1, 1))
    lying = laid(spoon, Picks(end=(0, 0, 0), tip=(180, 0, 0), food=(165, 0, 1)))
    assert np.ptp(bounds(lying ^ box((160, 200), (-60, 60), (-60, 60))).reshape(2, 3), axis=0)[2] == (
        pytest.approx(2, abs=0.05))


def test_clicks_need_not_be_exact():
    exact, rough = laid(), laid(picks=Picks(end=(4, 6, 0.4), tip=(178, -9, -13), food=(140, 5, -20)))
    assert np.abs(bounds(rough) - bounds(exact)).max() < 1.5
    assert middles(rough, 5, 50) == pytest.approx(np.zeros((2, 2)), abs=0.05)


def test_clicks_in_the_wrong_order_are_refused():
    turned = replace(SPOON_PICKS, end=SPOON_PICKS.tip, tip=SPOON_PICKS.end)
    with pytest.raises(Refused, match="handle's end first"):
        laid(picks=turned)
    assert bounds(laid(picks=turned, as_clicked=True))[0] == pytest.approx(0, abs=1e-4)


def test_a_utensil_that_is_wider_at_its_handle_can_be_laid_out_as_clicked():
    dessert_fork = bar(16, 2).solid + box((0, 30), (-10, 10), (-1, 1))
    picks = Picks(end=(0, 0, 0), tip=(170, 0, 0), food=(80, 0, 1))
    with pytest.raises(Refused, match="If the order is right"):
        laid(dessert_fork, picks)
    assert places(laid(dessert_fork, picks, 170, as_clicked=True))[0].width_mm == pytest.approx(20, abs=0.01)


def test_a_utensil_that_is_as_wide_at_both_ends_is_not_refused():
    """Turned and moved, one end is wider than the other by a little."""
    ends = [(0, 0, 0), (170, 0, 0)]
    for end, tip in (ends, ends[::-1]):
        assert places(laid(bar(12, 2).solid, Picks(end, tip, food=(80, 0, 1)), 170))[1].width_mm == (
            pytest.approx(12, abs=0.01))


def test_nearly_equal_picks_are_refused():
    with pytest.raises(Refused, match="close together"):
        laid(picks=replace(SPOON_PICKS, tip=(5, 0, 0.2)))
    with pytest.raises(Refused, match="food side"):
        laid(picks=replace(SPOON_PICKS, food=SPOON_PICKS.end))                      # it faces along the handle


@pytest.mark.parametrize("food", [(80, 6, -3.8), (80, -6, -3.8)])
def test_a_click_on_the_rim_is_refused(food):
    """The surface there faces sideways, and nobody can say which of the two flat sides was meant."""
    with pytest.raises(Refused, match="food side"):
        laid(picks=replace(SPOON_PICKS, food=food))


@pytest.mark.parametrize("changed, again", [
    (dict(tip=(5, 0, 0.2)), ("end", "tip", "food")), (dict(food=SPOON_PICKS.end), ("food",)),
    (dict(food=(80, 6, -3.8)), ("food",)), (dict(tip=(178, 40, -13)), ("tip",)),
    (dict(end=SPOON_PICKS.tip, tip=SPOON_PICKS.end), ())], ids=["close", "along", "rim", "beside", "order"])
def test_a_refusal_names_the_points_to_give_again(changed, again):
    with pytest.raises(Misclicked) as refusal:
        laid(picks=replace(SPOON_PICKS, **changed))
    assert refusal.value.again == again


@pytest.mark.parametrize("name", ["end", "tip", "food"])
def test_a_point_beside_the_utensil_is_refused(name):
    """Coordinates that were typed can be from another file, or in other units."""
    with pytest.raises(Refused, match="not on the utensil"):
        laid(picks=replace(SPOON_PICKS, **{name: tuple(np.array(getattr(SPOON_PICKS, name)) + [0, 30, 0])}))


# ---- its real size

def test_places_are_where_to_measure():
    widest, mouth = places(laid())
    assert 5 <= widest.from_end_mm <= 35 and mouth.from_end_mm == HELD_MM == 50
    assert [[place.width_mm, place.thickness_mm] for place in (widest, mouth)] == (
        pytest.approx(IN_THE_MESH, abs=0.05))


def test_the_widest_place_is_not_always_at_the_end():
    solid = bar(12, 2).solid + cyl(8.5, -1, 1).translate([22, 0, 0])
    assert places(solid)[0].from_end_mm == 22 and places(bar(12, 2).solid)[0].from_end_mm == 5


@pytest.mark.parametrize("degrees", [40, -40])
def test_where_the_handle_slopes_its_thickness_is_what_a_calliper_shows(degrees):
    """An upright section is thicker there: 3.1 mm."""
    hook = box((-18, 0), (-6, 6), (-1.2, 1.2)).rotate([0, degrees, 0]) + box((0, 160), (-6, 6), (-1.2, 1.2))
    hook = hook.translate([-bounds(hook)[0], 0, 0])
    assert [place.thickness_mm for place in places(hook)] == pytest.approx([2.4, 2.4], abs=0.05)
    u, _ = sized("hook", "spoon", hook, Real(174, widest=(12, 3), mouth=(12, 3)))
    assert [place.thickness_mm for place in places(u.solid)] == pytest.approx([3, 3], abs=0.05)


def test_sizes_match_what_was_measured():
    u, _ = sized("s", "spoon", laid(), MEASURED)
    assert (u.name, u.kind, u.length_mm) == ("s", "spoon", 180)
    for before, after, real in zip(places(laid()), places(u.solid), (MEASURED.widest, MEASURED.mouth)):
        assert after.from_end_mm == before.from_end_mm
        assert (after.width_mm, after.thickness_mm) == pytest.approx(real, abs=0.1)
    assert middles(u.solid, 5, 50) == pytest.approx(np.zeros((2, 2)), abs=0.05)
    assert bounds(u.solid)[[0, 3]] == pytest.approx(bounds(laid())[[0, 3]], abs=0.05)


@pytest.mark.parametrize("solid, picks, handle_mm", [
    (SPOON_SOLID, SPOON_PICKS, 125),
    (curved(12, 12, 2, 70).solid.trim_by_plane((-1, 0, 0), -110), Picks((0, 0, -4), (110, 0, -51), (40, 0, -0.6)), 120),
], ids=["spoon", "strongly bent"])
def test_thickness_does_not_exaggerate_the_curve(solid, picks, handle_mm):
    spoon = laid(solid, picks, straight_length(solid), as_clicked=True)
    widest, mouth = places(spoon)
    thicker, _ = sized("s", "spoon", spoon, Real(180, widest=(widest.width_mm, 1.5 * widest.thickness_mm),
                                                 mouth=(mouth.width_mm, 1.5 * mouth.thickness_mm)))
    handle = np.arange(0.5, min(handle_mm, bounds(spoon)[3]))
    assert np.ptp(middles(spoon, *handle)[:, 1]) > 5                                # it is curved
    assert np.abs(middles(thicker.solid, *handle) - middles(spoon, *handle)).max() < 0.1
    thick = np.ptp(sections(thicker.solid, handle).reshape(-1, 2, 2), axis=1)[:, 1]
    assert thick == pytest.approx(1.5 * np.ptp(sections(spoon, handle).reshape(-1, 2, 2), axis=1)[:, 1], abs=0.1)


def test_a_strange_stretch_is_a_note():
    spoon = laid()
    widest, mouth = places(spoon)
    for more, strange in ((1.3, True), (1.2, False), (0.8, False), (0.7, True)):
        _, notes = sized("s", "spoon", spoon, Real(180, widest=(widest.width_mm, widest.thickness_mm),
                                                   mouth=(mouth.width_mm * more, mouth.thickness_mm)))
        assert ["poor copy" in note for note in notes] == [True] * strange
        assert all(f"{mouth.width_mm * more:g}" in note for note in notes)


@pytest.mark.parametrize("wide, thick, round_one", [(7, 6, True), (7, 5, False), (5.5, 6, True)])
def test_a_model_with_a_nearly_round_handle_is_a_note(wide, thick, round_one):
    """The real one is 7 by 5, or the pocket would not take it. The food side was clicked a little beside the middle."""
    spoon = box((0, 150), (-wide / 2, wide / 2), (-thick / 2, thick / 2)) + box((149, 180), (-15, 15), (-1, 1))
    lying = laid(spoon, Picks(end=(0, 0, 0), tip=(180, 0, 0), food=(80, 2, thick / 2)))
    _, notes = sized("s", "spoon", lying, Real(180, widest=(7, 5), mouth=(7, 5)))
    assert ["nearly round" in note for note in notes].count(True) == round_one


def with_lump(lump: m3.Manifold, real: Real) -> Utensil:
    """A handle 18 wide and 4 thick, sized, with a lump that nobody measures."""
    return sized("lump", "spoon", bar(18, 4).solid + lump, real)[0]


@pytest.mark.parametrize("lump, real, words", [
    (box((21, 24), (-6, 6), (-2.3, 2)), Real(170, (18, 4.8), (17, 4.7)), "5.1 mm thick at 2[1-4] mm .* 4.8 and 4.7"),
    (box((40, 44), (-9, 10), (-2, 2)), Real(170, (19.5, 3), (19.3, 3)), "20.4 mm wide at 4[0-4] mm .* 19.5 and 19.3")])
def test_a_model_that_is_too_large_between_the_places_is_refused_by_place_and_size(lump, real, words):
    u = with_lump(lump, real)
    with pytest.raises(Refused, match=words):
        check_pocket(u, real, Fit())


def test_what_else_the_pocket_refuses_is_in_its_own_words():
    real = Real(170, (18, 3), (17, 3))
    check_pocket(with_lump(box((21, 24), (-6, 6), (-2.3, 2)), real), real, Fit())           # so thin, it does no harm
    with pytest.raises(Refused, match="too short"):
        check_pocket(with_lump(box((60, 110), (-20, 20), (-2, 2)), real), real, Fit())


def test_wrong_units_and_swapped_sizes_are_refused():
    spoon = laid()
    for length in (18, 7.1, 1800, float("nan")):
        with pytest.raises(Refused, match=rf"{length:g} mm.*millimetres"):
            laid(length=length)
        with pytest.raises(Refused, match=rf"{length:g} mm.*millimetres"):
            sized("s", "spoon", spoon, replace(MEASURED, length_mm=length))
    for sizes, words in (((2, 17), "thickness.*17 mm.*2 mm"), ((1.7, 0.2), "1.7 mm.*millimetres"),
                         ((22, 2), "22 mm.*7 to 20"), ((17, 6), "6 mm.*1 to 5"), ((17, float("nan")), "nan")):
        for place in ("widest", "mouth"):
            with pytest.raises(Refused, match=words):
                sized("s", "spoon", spoon, replace(MEASURED, **{place: sizes}))


def test_a_wavy_mesh_gets_the_measured_sizes_too():
    fork = to_manifold(wavy(FORK.solid, 1.5))
    u, _ = sized("f", "fork", laid(fork, FORK_PICKS, 185), Real(185, widest=(9, 2.2), mouth=(8.5, 2.4)))
    for place, real in zip(places(u.solid), ((9, 2.2), (8.5, 2.4))):
        assert (place.width_mm, place.thickness_mm) == pytest.approx(real, abs=0.1)
    assert straight_length(u.solid) == pytest.approx(185, abs=1) and len(u.solid.decompose()) == 1
