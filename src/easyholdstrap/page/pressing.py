"""A press on a button or a link counts, and it counts once, however stiff the hand is.

It counts though the button moves meanwhile. The browser only takes it for a click if the button is still under the
pointer when that is let go. But a press also leaves the field in which somebody has just typed. Then an answer above
can go away, and all below it moves up. A stiff hand holds the button down for so long that this happens in between, and
the press would be lost without a word. A link would also lose it if the hand trembles, for the browser begins to drag
it.

A key that is held down is one press. The browser repeats it, and that would press the button again and again, or press
another one to which the page has moved the cursor meanwhile.
"""

COUNTS_EVERY_PRESS = """<script>
  let pressed = null;
  addEventListener('pointerdown', ({target, button, clientX, clientY}) => {
    pressed = button === 0 ? {element: target.closest('button, a'), clientX, clientY} : null;
  }, true);
  addEventListener('pointerup', ({target, clientX, clientY}) => {
    const {element, ...from} = pressed ?? {};
    pressed = null;
    const isStill = Math.hypot(clientX - from.clientX, clientY - from.clientY) < 15;
    if (element && isStill && !element.contains(target)) element.click();
  }, true);
  addEventListener('dragstart', event => {
    if (event.target.closest?.('a')) event.preventDefault();
  }, true);
  addEventListener('keydown', event => {
    if (!event.repeat || !['Enter', ' '].includes(event.key)) return;
    event.preventDefault();
    event.stopImmediatePropagation();
  }, true);
</script>"""
