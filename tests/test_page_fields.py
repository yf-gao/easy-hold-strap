"""What stands on the page has to stand there for a while before a press counts as an answer to it."""

from __future__ import annotations

from easyholdstrap.page.fields import Answer, Notes
from page_user import clock, example, pages, press, shown_texts, user


async def test_a_button_below_an_answer_waits_until_that_can_have_been_read(user, pages, clock):
    """The second press of a stiff finger can meet it, for the page may have moved."""
    page, given = await example(user, pages), []
    with user:
        answer = Answer()
        answer.say("Do you want to?", {"Yes, I do": lambda: given.append("yes")})
    for seconds in (0.0, 1.0, 0.9):
        clock.now += seconds
        await press(user, page, "Yes, I do")
        assert given == [] and "Do you want to?" in shown_texts(user)
    clock.now += 0.2                                                            # the presses before took no time away
    await press(user, page, "Yes, I do")
    assert given == ["yes"]


async def test_a_note_keeps_its_time_while_others_come_and_go(user, pages, clock):
    await example(user, pages)
    with user:
        notes = Notes()
        notes.show(("one", "two"))
        clock.now += 1.5
        notes.show(("one", "three"))
        clock.now += 0.6
        assert notes.read == {"one"}
        notes.show(("one", "two", "three"))                                     # "two" was gone, and is new again
        clock.now += 1.5
        assert notes.read == {"one", "three"}
        clock.now += 0.6
        assert notes.read == {"one", "two", "three"}
