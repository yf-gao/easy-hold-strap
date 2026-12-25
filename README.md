# easyholdstrap

easyholdstrap makes the files to 3D-print a holder for your own fork or spoon. The holder
is strapped to the palm, so you can eat without closing your hand.

![A hand with the holder on its palm: a plate with a strap, a link, and a pocket that holds a fork. A green arrow shows that the food side of the fork, toward which its tines bend, faces away from the palm](docs/holder-on-hand.png)

- The **plate** lies on the palm. A soft strap goes round the hand and holds it.
- The **pocket** holds the handle of your fork or spoon.
- The **link** joins the two. You can set two angles on it: **swing**, where the handle
  points, and **tilt**, how far the tip is lifted off the palm.

**This is not a medical device. Printed plastic is not food-safe by default.** See
[What was not checked](#what-was-not-checked) before you print.

## What you need

- A computer. easyholdstrap was only tried on Linux.
- A 3D printer, with PETG for the pocket, because it has to bend, and PLA or PETG for the
  rest.
- A 3D model of your fork or spoon, as an `.stl`, `.obj` or `.glb` file. A program or a
  website such as Meshy can make one from photos; a website gets your photos for that.
- A ruler, or better a calliper.
- A hook-and-loop strap and a soft pad. The `README.txt` that comes with the files says
  which kind to buy.

You need two hands to put the holder together, and to set its angles. Take it off for
that, or let someone help.

## Start it

1. Install uv, a program that fetches what easyholdstrap needs. Its page says how:
   <https://docs.astral.sh/uv/getting-started/installation/>
2. Open a terminal window in this folder, the one with this `README.md`.
3. Type this, and press Enter:

       uv run easyholdstrap

The first time it loads some programs from the internet, which can take a few minutes.
Then a page opens in your browser. The page works on this computer only: your 3D model
and your measurements are not sent anywhere.

To stop easyholdstrap, press Ctrl+C in the terminal window.

## Use the page

The dark bar at the top always names one next thing to do. In short:

1. **Utensil.** Load the 3D model of your fork or spoon, and click its two ends. The page
   then shows it on a hand, and asks whether that is how you want to eat with it. After
   that, type what you measured, and save it. You do this only once for each utensil. To
   look round first, choose “example-fork” from the list.
2. **Hand.** Choose the left or the right hand, and type how wide your palm is.
3. **Roll.** If you want, turn the fork or spoon about its own handle.
4. **Files.** Press a button, and your browser saves a `.zip` file. Its name says for
   which utensil, hand and roll it is. Unpack it, and read the `README.txt` in it before
   you print.

On the right you see the holder on a hand. A green arrow shows which side of the fork or
spoon carries the food. A fork and a spoon are held different ways round:

- The food side of a fork faces away from your palm. When you eat, your palm looks down, so
  the tines point down, to stick into the food.
- The food side of a spoon faces your palm. When you eat, your palm looks down, so the food
  side looks up.

![A right hand with the holder, palm down, seen from across the table. On the left the tines of a fork point down into a piece of food on the plate. On the right a spoon carries peas](docs/fork-and-spoon.png)

The page shows you such a picture with your own fork or spoon before you measure it. If it
is held the wrong way round there, press “Turn it over”. Food does not lie on the fork: for
peas or rice, take the spoon.

The page tells you when the fork or the holder touches the hand. The buttons for swing and
tilt change only this picture, not the files: you set both angles later, on the finished
holder.

## Three prints, in this order

| | Button on the page | It shows you |
|---|---|---|
| First | “1. Test pieces” | whether the screw and the teeth work on your printer |
| Second | “2. Pocket only” | whether the pocket grips your fork or spoon |
| Third | “3. Whole holder” | whether it works on your hand |

Print the next one only when the one before has passed.
**The guide [Print results](docs/print-results.md) says how to try each print**, what to
do if something does not fit, and has room to write down what happened. A button on the page
opens it too.

## Limits

| What | From – to |
|---|---|
| Length of the fork or spoon | 100 to 300 mm |
| Width of its handle | 7 to 20 mm, up to 70 mm from its end |
| Thickness of its handle | 1 to 5 mm, up to 50 mm from its end |
| Width of the palm, without the thumb | 60 to 110 mm |
| Swing | 0 to 90 degrees, in steps of 10 |
| Tilt | -20 to 50 degrees, in steps of 10 |
| Roll | -30 to 30 degrees. Another roll needs a new pocket |

The holder is meant to be low: with the fork level, the middle of its handle at most 40 mm
off the skin, and the highest part at most 50 mm. The page tells you when yours is higher.

**The holder is made for a palm that looks down when you eat**, or half down and half
sideways. With the thumb straight up, or with the palm up, food slides off a spoon, and the
tines of a fork do not point down ([picture](docs/palm-direction.png)).

Choose the roll before you print a pocket, for it cannot be changed afterwards. If your palm
looks down when you eat, keep the roll at 0. If it looks half sideways, 0 is right for a
handle that points across your palm (swing 0 to 20), and about -20 for one that points
further toward your fingers. If you eat both ways, keep 0 and a swing of 0 to 20.

## What was not checked

The software only checked that each part is one closed solid, and that the parts fit each
other on the screen. These things were **not** checked:

- how strong the parts are, or how long they last;
- how they print: no slicing program and no printer was part of the check;
- a 3D model that was really made from photos. Only models made on the computer were tried;
- a real hand. The hand on the page is a simple standard hand, as wide as you typed. Your
  own is different, so try every angle without food first.

Before each meal, turn all three screws with the key until they are tight by hand. The
`README.txt` says what else to look at then.

Take the holder off if your hand tingles, goes cold or changes colour. Look at the skin
after each use.

## For programmers

Everything but the preview also works in a terminal. Each command explains itself with
`--help`.

    uv run easyholdstrap test-pieces --out FOLDER
    uv run easyholdstrap utensil add FILE --name NAME --kind fork ...
    uv run easyholdstrap utensil list
    uv run easyholdstrap pocket --utensil NAME --palm-width MM --hand right --out FOLDER
    uv run easyholdstrap holder --utensil NAME --palm-width MM --hand right --out FOLDER
    uv run easyholdstrap fit

`pocket` and `holder` also take `--roll` and `--strap` (the strap's width, 15 to 25 mm; the
page makes the plate for 25 mm). `fit` shows the clearances of your printer, or changes
them for everything that is made afterwards, also on the page. What the page gives you is
the same, byte for byte, as what the commands write.

Utensils and clearances are kept in `~/.config/easyholdstrap`, or in the folder that
`EASYHOLDSTRAP_HOME` names. The page listens on `127.0.0.1:8081` only, and loads nothing from
the internet.

The tests take about a minute:

    uv run pytest -q -n 6
