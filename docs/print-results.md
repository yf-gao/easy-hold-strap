# Print results

Three prints, in this order. Each one decides whether the next is worth
printing. Fill in the blanks as you go.

**If a print fails, stop.** Write down what happened before anything is
changed. The clearances named below are the only sizes to change yourself.

This is not a medical device. Printed plastic is not food-safe by default. The
software only checked that the parts are closed solids and fit each other on
the screen. It did not check how strong they are, how they print on your
printer, or how they feel on your hand. These tests are there to find out.

The files come from the page of easyholdstrap. The [README](../README.md) says how to start
it. Each file is a `.zip`: unpack it before you print. In every section there is also a
command that makes the same files. Run it in the project's folder.

## 1. Test pieces: does the joint work?

Print this before any part of the real holder.

**Print** one of each piece, in the filament meant for the holder, lying as they
are in the files, without support. Press “1. Test pieces” on the page, and unpack
the file. The same with a command:

    uv run easyholdstrap test-pieces --out out/test-pieces

**Do**

1. Lay arm A (the short one) down with its teeth up. Turn arm B over onto it,
   teeth into teeth. Put the screw through arm B and turn it in with the key.
   *Pass: it goes in until its head rests on arm B, with no tool but the key.*

   With the screw tight, measure how thick the two arms are together, beside
   the screw's head. Half-closed teeth are hard to see, but they show here.
   *Pass: 16.3 mm or less.* If it is more, see the table below.
2. Back the screw off one turn and lift arm B slightly, a little over 1 mm. If
   you let go, it drops back into the teeth.
   *Pass: while lifted, arm B turns freely.*
3. Set arm B in line with arm A and tighten the screw. Fix arm A level on its
   narrow side, so that the screw points sideways: clamp its bar, with the
   flat back against it, to a table leg or another upright post, or hold the
   bar in a vice. Arm B must stick out freely. Hang 2 kg on a string from its
   small hole, over something soft.
   *Pass: the joint does not slip.*

   Do not lay the arms flat for this: the weight would bend arm B and not try
   the teeth. Do not set arm B at an angle either: a sloping arm loads the
   teeth less, and a weak joint could pass.

**If something does not fit**

The page has no field for these values. Open another terminal window in the project's
folder, and type what stands under "Run". The page can stay open. "Make the files
again" then means: press the button on the page again, or run the command again.

| What | Run | Then |
|---|---|---|
| The screw is tight | `uv run easyholdstrap fit --thread 0.4` | Make the files again, print arm A again |
| The key is tight | `uv run easyholdstrap fit --key 0.6` | Make the files again, print the key again |
| The closed arms measure over 16.3 mm, up to 16.58 | `uv run easyholdstrap fit --teeth` and your measurement minus 16.08 | Do **not** print the arms again. Go on with step 2 |
| The closed arms measure over 16.58 mm | Nothing | The print has failed. Stop, and bring the result back |

For example, arms that measure 16.4 mm need `--teeth 0.32`. The most it takes
is 0.5. The teeth have one fixed shape, so new arms would be the same as the
old ones. `--teeth` only leaves more room between the parts of the real holder.

The tool keeps these values and uses them for everything it makes afterwards.

- Date:
- Filament:
- Printer settings (nozzle, layer height, walls, infill):
- Clearances (`uv run easyholdstrap fit` shows them):
- Result, step 1 (screw goes in):
- Thickness of the closed arms, in mm: 16.2 (pass)
- Result, step 2 (one turn frees arm B):
- Result, step 3 (2 kg, no slip): good
- Notes:

## 2. One pocket: does it grip your fork?

Only after the test pieces have passed.

**Save your fork on the page** first. You need a 3D model of the fork, for example one
made from photos, as an `.stl`, `.obj` or `.glb` file. The dark bar at the top of the
page names one thing to do after the other: load the model, click its two ends, say
whether the picture of it on a hand is right, measure the real fork, and save it under a
name.

- Such a model has no real size, so what you measure decides whether the pocket fits.
  Measure the handle where the two marks on the model are, best with a calliper.
- Look at the picture of your fork on a hand before you press “Yes, like this”. A fork
  is held with its tines down, to stick into the food, and a spoon with its food side up.
  So the two need different pockets. If the picture shows the other way, press “Turn it
  over”.
- The side that carries food is the hollow side, from which you eat. That is so for a
  fork too: it is the side toward which the tines bend. The green arrow in the picture
  stands on it; if it does not, press “The arrow is on the wrong side”.
- Read the yellow frames. If one says that the arrow seems to stand on the back, that the
  model is a poor copy, that it shows the handle nearly round, or that something was left
  out or closed, look at the model before you print.

Then choose the left or the right hand, and type how wide your palm is without the
thumb.

**Set the roll** too, which turns the fork about its own handle. It cannot be changed
once the pocket is printed. If your palm looks down when you eat, keep the roll at 0. If
it looks half sideways, 0 is right for a handle that points across your palm (swing 0 to
20), and about -20 for one that points further toward your fingers. If you eat both ways,
keep 0 and a swing of 0 to 20.

**Print** the pocket for your fork, in PETG because it has to flex, and the wedge if
there is one. The screw and the key from the first print fit it. Press
“2. Pocket only” on the page, and unpack the file.

The roll is part of the pocket: a pocket tried at another roll is another pocket. So the
hand and the roll must be the same for the whole holder in section 3. The page does not
keep them, nor the palm, when you close it: write them down below.

The same with commands (`uv run easyholdstrap utensil add --help` tells what to put in place
of the dots):

    uv run easyholdstrap utensil add FILE --name NAME --kind fork ...
    uv run easyholdstrap pocket --utensil NAME --palm-width MM --hand right --roll 0 --out out/pocket

The `README.txt` beside the files says how the parts lie and where they need
support. Take all support off before you start.

Then cut the tie. A thin gap runs across one wide side of the pocket, and at the
end away from the round disc a bit of plastic, 1.2 mm thick, shuts it. The strip
over the gap needed it while it was printed, but the clamp cannot close before it
is cut. `README.txt` says how.
*Pass: a strip of paper slides along the whole gap.*

If the paper stops although the tie is cut, the strip has sagged onto the plastic
below it. Free it with the knife, but do not cut at the end near the round disc:
the upper half of the clamp hangs there. If you cannot free it, stop, and bring
the result back.

**Do**

1. Put the screw through the two rings beside the slot, as `README.txt` says for
   screw 3, and leave it loose. Slide the handle in until it stops, free end first
   and the right way round:
   - A fork: with its hollow side, the one toward which the tines bend, toward the
     thin gap.
   - A spoon: with its hollow side away from the thin gap.

   The other way round it goes in too, but then the wedge and the heights are wrong,
   and the fork does not point down into the food.
   *Pass: the fork goes in.*
2. **Only with a wedge.** Leave screw 3, the one beside the handle, loose. Put
   the wedge over the slim part of the handle, its two prongs toward the pocket.
   One prong has a small bump near its end. It is low, less than 1 mm: feel for
   it with a fingernail. That prong goes on the side of the toothed joint. If it
   is on the other side, turn the wedge over. Push the prongs into the pocket's
   mouth, one on each side of the handle, until the bridge that joins them
   touches the pocket.
   *Pass: it goes in by hand, and you feel it press against the walls.*
3. **Only with a wedge.** Screw 3 is still loose. Hold the fork in place in the
   pocket with one hand, turn both over and shake them. Then take hold of the
   wedge in front of the mouth, with two fingers, and pull.
   *Pass: the wedge stays while you shake, and comes out when you pull.*
   Put it back in, the same way up.
4. Tighten screw 3, the one beside the handle, and pull on the fork.
   *Pass: it cannot be pulled out by hand.*

   Then look at the wall between the handle and the toothed disc, best from the
   pocket's open end. The upper half of the clamp hangs on this wall and turns by
   3 to 7 degrees each time you tighten screw 3, which bends it. So look again
   whenever you have tightened the screw.
   *Pass: there is no crack in it.*
5. Hold the pocket still and push the fork's tip lightly sideways.
   *Pass: the tip moves by 3 mm at most.*

**Loosen screw 3 before you take the wedge out.** The tight clamp can hold it so
fast that a prong breaks when you pull.

The wedge is a small loose part. Before each meal, while screw 3 is still loose,
check that it is there and that it is whole. Then hold the fork in place in the
pocket, turn both over and shake them: the wedge must stay in. Only then tighten
the screw. The prongs press less the longer the wedge has been in.

**If something does not fit**

| What | Run | Then |
|---|---|---|
| The fork does not go in | First check that it is the right way round, as step 1 says. If it is, `uv run easyholdstrap fit --handle 0.6` | Make the files again, print the pocket again, and the wedge if there is one |
| The fork can still be pulled out, and the two halves of the clamp already touch beside screw 3 | `uv run easyholdstrap fit --handle 0.3` | Make the files again, print the pocket again, and the wedge if there is one |
| The tip moves more than 3 mm in step 5, and there is no wedge | First tighten screw 3 further, and try step 5 again. If the two halves of the clamp already touch beside screw 3, `uv run easyholdstrap fit --handle 0.3` | If tightening was enough, go on: nothing has to be made again. After the command, make the files again, and print the pocket again. If the tip still moves so far, or the halves do not touch and the screw does not turn any further by hand, stop, and bring the result back |
| The screw is tight, but the fork is still loose, or its tip moves more than 3 mm in step 5, and there is a wedge | Nothing | Loosen screw 3 and look at the wedge: the prong with the bump belongs on the side of the toothed joint. Turn it over if it is not there, and try again. If it is there, stop, and bring the result back |
| The pocket cracks | Nothing | Do **not** eat with it. Stop, and bring the result back |
| The wedge falls out, or moves when you shake it with screw 3 loose | Nothing | Do **not** eat with it. Stop, and bring the result back |
| The wedge does not go in, or a prong cracks or stays bent | Nothing | Do **not** force it, and do not eat with it. Look for strings or a lip of plastic on the prongs, take them off and try again. If that does not help, stop, and bring the result back |
| The wedge does not come out, although screw 3 is loose | Nothing | Do **not** pull it with a tool. Push the fork a little further in, and wiggle the wedge's bridge from side to side while you pull. If it stays, stop, and bring the result back |

There is no setting for how hard the wedge presses. `--handle` does not help: it
makes the pocket's mouth and the wedge wider or narrower together.

If the fork can be pulled out but there is still a gap between the two halves,
first make sure that the tie is cut, and that the wedge, if there is one, is the
right way up. Then tighten screw 3 further.

This value is the room left around the handle, in mm. It starts at 0.5. A
smaller one makes the pocket tighter, a larger one looser. The least it takes
is 0.2 and the most is 0.6: with more room, the clamp could shut before it
holds the handle. If the fork no longer goes in with 0.3, take 0.4.

- Date:
- Fork:
- Hand, palm width and roll:
- Filament:
- Printer settings (nozzle, layer height, walls, infill):
- Clearances (`uv run easyholdstrap fit` shows them):
- Result, tie (cut, and paper slides along the whole gap):
- Result, step 1 (goes in):
- Result, step 2 (wedge goes in; or: no wedge):
- Result, step 3 (wedge stays when shaken, comes out when pulled; or: no wedge):
- Result, step 4 (fork cannot be pulled out; no crack in the wall):
- Result, step 5 (how far the tip moved, in mm):
- Notes:

## 3. The whole holder: does it work on your hand?

Only after the pocket has passed.

**Print** every part in the holder's folder, as many of each as its
`README.txt` says, and put them together as it describes. On the page, choose your
fork from the list and the same hand, palm and roll as for the pocket. Then press
“3. Whole holder”, and unpack the file. The same with a command:

    uv run easyholdstrap holder --utensil NAME --palm-width MM --hand right --roll 0 --out out/holder

The plate is made for a strap 25 mm wide. `README.txt` says which kind of strap to
buy. For a narrower one, from 15 mm, you need the command: add the strap's width to
it, for example `--strap 20`.

You need not print the pocket, the wedge and the key again if you gave the same
name, hand, roll and clearances. The screw you have is one of the three.

### Worn

**Do**

1. Turn all three screws with the key until they are tight by hand. Do this
   before you put the holder on, or let someone help, for it takes two hands.
   The same goes for every time you set another angle.
2. Put the holder on and close the strap.
3. Set swing to 0 (the handle points toward the thumb side) and press the fork
   on a kitchen scale until it shows 500 g. Do the same at swing 30 and 60.
   *Pass, at all three: no joint slips, and the fork's tip moves by 1 cm at
   most.*
4. Take the holder off, and try with the key whether a screw has come loose.

- Date:
- Filament:
- Printer settings (nozzle, layer height, walls, infill):
- Result at swing 0 (slipped? tip moved how far?):
- Result at swing 30:
- Result at swing 60:
- Had a screw come loose? Which one:
- Notes:

### A meal

**Do** eat a meal with it. Before this meal and every other one, turn all three
screws with the key until they are tight by hand, and check the fork as
`README.txt` says. Do this before you put the holder on, or let someone help. If
a screw had come loose, look at it again after a few bites, and write it down.
*Pass: the strap was comfortable, you found the angles by feel, and nothing
moved during the meal.*

- Date:
- What you ate:
- Swing, tilt and roll you ended up with:
- Was the strap comfortable?
- Did you find the angles by feel?
- Did anything move?
- Had a screw come loose? Which one, and when:
- Result:
- Notes:
