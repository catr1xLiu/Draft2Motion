# Which RoboCasa365 tasks can the arm complete, and how are they judged?

Dec 29, 2026 · Claude

## TL;DR

I completed all 38 RoboCasa365 evaluation tasks that need no driving, each within its time limit and through the same arm controller that our agents use. So **none of the 38 is impossible, and I found no broken judge**. An agent that fails one of these scenes has failed at something that can be done.

What I did find is **instructions that leave out what the judge wants**. In [seven tasks](#where-the-instruction-misleads), an agent can do what it was told and still fail. The other tasks are clear enough, or are judged more loosely than they read.

Every task below has its exact pass conditions and a photo of the completed state. A model gets both, but only for a second attempt after its first one failed. That second attempt is in [another kitchen](#second-scenes).

## How I checked

I "cheated" on knowledge, not on physics. I read the judge's source code and the exact position of every object from the simulator, which an agent cannot do. Everything that moved was moved by the robot's arm, under the same controller, speed limits and time limit as an agent's.

- **Each solution is a script** in [`prototype/robocasa_judge/solutions/`](../../prototype/robocasa_judge/solutions/), run from a fresh start. I ran all 38 twice, and each passed at the same time both times, to within 0.05 s.
- **A task counts as possible** if RoboCasa's own success check passed before the time limit.
- **What this does not show:** that a task is possible in every scene. Each was proven at one seed, and four of them at a second one. I also needed exact positions and many tries to write the scripts, so "possible" does not mean "fair for a model with noisy cameras and 10 moves".

To run one again:

```bash
docker run --rm --gpus all --env NVIDIA_DRIVER_CAPABILITIES=all --env MUJOCO_GL=egl --env PYOPENGL_PLATFORM=egl \
  --security-opt label=disable -v "$PWD/prototype:/workspace:ro" -v /tmp/out:/out \
  draft2motion-robocasa365 python /workspace/robocasa_judge/session.py OpenDrawer --seed 11 --solve
```

## Invalid tasks

**None among the 38.** I looked for goals out of the arm's reach, judges that never pass, and judges that pass before anything is done. None occurred at these seeds.

**12 more tasks are outside this check**, because something they need is out of reach without driving: NavigateKitchen, DeliverStraw, GetToastedBread, PackIdenticalLunches, SearingMeat, SteamInMicrowave, StoreLeftoversInBowl, ArrangeBreadBasket, GarnishPancake, GatherTableware, MakeIceLemonade and SeparateFreezerRack. They are not broken as far as I know, but an agent that only moves the arm will always fail them.

## Where the instruction misleads

**Stricter than it reads.** Following the instruction can fail:

| Task | What the instruction leaves out |
| --- | --- |
| ScrubCuttingBoard | "Briefly pressing down" never passes. The held sponge has to touch five spots over at least 10 cm. |
| PanTransfer | If the gripper touches the food even once, the episode can no longer pass. |
| LoadDishwasher | Only the top rack counts, and the door must be shut to within 5%. |
| SetUpCuttingStation | The knife that counts is in the drawer that is already open. Agents opened another drawer in five of five earlier runs. |
| CoffeeSetupMug, PrepareCoffee | The mug's centre must be within 4 cm of the point under the spout. An earlier run poured coffee into the mug and still failed, by 0.3 mm. |
| StirVegetables | Both vegetables have to move at the same moment, five times. |

**Looser than it reads.** These pass although the instruction was not fully followed. They do not hurt an agent, but they inflate a score:

| Task | What passes anyway |
| --- | --- |
| HeatKebabSandwich | The oven door may stay almost fully open. |
| StackBowlsCabinet | The larger bowl may lie on the smaller one. |
| TurnOffStove | The knob may stop up to 20 degrees short of off. |
| WashFruitColander | The colander need not stand in the sink. |
| BreadSelection | The hand may still hold the jam. |

**"Closed" and "open" are strict almost everywhere.** A cabinet or fridge door must be within 0.5% of fully shut, and a cabinet door at least 90% open. The drawer needs 95%, and the mixer's head 99%.

I saw three of these decide actual runs: the cutting station's drawer, the coffee limit and the dishwasher's door. The rest I read in the judge's code.

## What made the tasks hard

These are limits of the arm, not faults of the simulator. They explain many of the earlier failures:

- **Taps are stiff.** The closed fingers have to go into the gap between the tap and its lever and push the lever sideways. Pushing anywhere else turns the spout or the temperature.
- **An open cabinet door points at the robot**, with its outer face out of reach. The hand has to pull it by its free edge first, and push it from the front only at the end.
- **The hand cannot point level close to the robot.** The elbow runs out of travel. Bring the item in from the side, or put it down and take it again from farther away.
- **Heavy or wide things need a special hold:** a pan by its rim, a bowl with the fingers flat along its wall, a jar by its neck.

## Second scenes

A second attempt starts in another kitchen layout, with other objects. For each task I took the first other seed in which my script passed unchanged, out of up to three. That worked for four tasks: CloseBlenderLid, PickPlaceToasterToCounter, PortionHotDogs and ScrubCuttingBoard. Scripts rarely carry over, because they hold positions from one kitchen.

For the other 34, I took the first seed in which the arm can reach every object, handle, button and target place. That check does not look at collisions or at how wide an object is. It is still a good sign: 36 of the 38 scenes that I completed pass it, and the other two fail only on a point that the task does not need. But these 34 second scenes are **likely, not proven, to be possible**.

## The tasks

The photos leave the robot out, because it often stands in front of the result. Where a closed door hides the result, a second photo shows it before the door was shut.

Three terms come from RoboCasa's code. An object's **centre** is the origin of its model. **Over the plate** means that this centre is above the plate, seen from the top. **The point between the fingertips** is the robot's tool centre point.

<!-- tasks: written by journal.py -->

### Single skills

#### CloseBlenderLid

> Close the lid blender by securely placing the lid on top.

**Passes when:**

- The lid sits on the jar: within 4 cm of its seat and within 7 degrees of level.
- The point between the fingertips is more than 15 cm from the lid.

**How I did it:** The lid is pushed into the jar while the hand still holds it, because it tilts when dropped.

Seed 15: done in 13.1 s of 45 s. Second seed 315: done in 15.2 s.

<img src="images/CloseBlenderLid.jpg" width="420">

#### CloseFridge

> Close the fridge door.

**Passes when:**

- Every door of the fridge compartment is shut to within 0.5% of its range.

**Mind this:** The last few millimetres count, so the push has to go on until the door stops.

**How I did it:** The open door points at the robot. The hand goes around its outer edge and pushes it along its arc from outside, near the middle of the door.

Seed 26: done in 16.2 s of 45 s. Second seed 326: everything is in reach, but I have not played it.

<img src="images/CloseFridge.jpg" width="420">

#### CloseToasterOvenDoor

> Close the toaster oven door.

**Passes when:**

- The door is shut to within 0.5% of its range.

**How I did it:** The door lies flat over the counter's edge. The hand comes from the side, below the door's front edge, lifts it in an arc about its hinge and pushes it shut.

Seed 27: done in 15.2 s of 22.5 s. Second seed 227: everything is in reach, but I have not played it.

<img src="images/CloseToasterOvenDoor.jpg" width="420">

#### CoffeeSetupMug

> Pick the mug from the counter and place it under the coffee machine dispenser.

**Passes when:**

- The mug's centre is within 4 cm of the point under the spout, measured horizontally, and at the height of the drip tray (within 10 cm).
- The point between the fingertips is more than 25 cm from the mug.

**Mind this:** 4 cm is about the radius of a mug, so one that looks well placed can fail. An earlier run of the similar PrepareCoffee failed by 0.3 mm. The mug's centre does not include its handle.

**How I did it:** The hand turns so that the mug's handle points at the robot, which keeps the hand clear of the spout.

Seed 28: done in 15.0 s of 30 s. Second seed 328: everything is in reach, but I have not played it.

<img src="images/CoffeeSetupMug.jpg" width="420">

#### OpenCabinet

> Open the cabinet doors.

**Passes when:**

- Both doors are at least 90% open.

**Mind this:** A door that stands clearly open at 80% fails.

**How I did it:** Each door is pulled by its handle to about 45 degrees, then pushed wide from the inside. The hand leaves the handle below the door, because the arm shuts it again if it brushes it on the way out.

Seed 30: done in 43.8 s of 52.5 s. Second seed 230: everything is in reach, but I have not played it.

<img src="images/OpenCabinet.jpg" width="420">

#### OpenDrawer

> Open the right drawer.

**Passes when:**

- The drawer is out by at least 95% of its travel (about 32 cm at seed 11).

**Mind this:** "Right" is the drawer in front of the robot's right side. The drawer has to come out nearly all the way.

**How I did it:** The hand pulls the drawer straight out by its handle.

Seed 11: done in 11.9 s of 37.5 s. Second seed 311: everything is in reach, but I have not played it.

<img src="images/OpenDrawer.jpg" width="420">

#### OpenStandMixerHead

> Open the stand mixer head.

**Passes when:**

- The head is turned up by more than 99% of its range, which is nearly upright.

**Mind this:** A head that is visibly open fails until it reaches its stop.

**How I did it:** A closed hand hooks under the nose of the head and follows its arc to the very end.

Seed 31: done in 12.5 s of 22.5 s. Second seed 231: everything is in reach, but I have not played it.

<img src="images/OpenStandMixerHead.jpg" width="420">

#### PickPlaceCounterToCabinet

> Pick the salt/pepper shaker from the counter and place it in the cabinet.

**Passes when:**

- The object is wholly inside the cabinet.
- The point between the fingertips is more than 25 cm from the object.

**Mind this:** Standing or lying makes no difference.

**How I did it:** The shelf is above the hand's natural height, so the object is held from the front, with the hand level.

Seed 32: done in 17.4 s of 37.5 s. Second seed 232: everything is in reach, but I have not played it.

<img src="images/PickPlaceCounterToCabinet.jpg" width="420">

#### PickPlaceCounterToStove

> Pick the bell pepper from the plate and place it in the pan.

**Passes when:**

- The food touches the pan, with its centre within 7 cm of the pan's centre. The centre is that of the pan without its handle.
- The point between the fingertips is more than 25 cm from the food.

**How I did it:** The food is lowered to just above the middle of the pan before the hand lets go.

Seed 33: done in 14.0 s of 30 s. Second seed 233: everything is in reach, but I have not played it.

<img src="images/PickPlaceCounterToStove.jpg" width="420">

#### PickPlaceDrawerToCounter

> Pick the whisk from the drawer and place it on the counter.

**Passes when:**

- The object touches a counter, any one.
- The point between the fingertips is more than 25 cm from the object.

**How I did it:** The whisk lies half under the counter. It is pulled out by its handle, turned to lie along the drawer, and then lifted.

Seed 34: done in 24.0 s of 37.5 s. Second seed 234: everything is in reach, but I have not played it.

<img src="images/PickPlaceDrawerToCounter.jpg" width="420">

#### PickPlaceSinkToCounter

> Pick the tomato from the sink and place it on the plate located on the counter.

**Passes when:**

- The object touches the plate or bowl that the instruction names, with its centre over the container.
- The container stands on the counter.
- The point between the fingertips is more than 25 cm from the object.

**How I did it:** The object is taken from above and set down in the middle of the container.

Seed 14: done in 16.0 s of 45 s. Second seed 214: everything is in reach, but I have not played it.

<img src="images/PickPlaceSinkToCounter.jpg" width="420">

#### PickPlaceToasterToCounter

> Place the toasted item on a plate.

**Passes when:**

- The toast touches the plate, with its centre over the plate.
- The point between the fingertips is more than 25 cm from the toast.

**Mind this:** The instruction says "a plate". There is one next to the toaster.

**How I did it:** The slice stands 4 cm out of the slot. A shelf hangs over the toaster, so the hand comes from the front, leaning.

Seed 35: done in 14.8 s of 30 s. Second seed 235: done in 14.2 s.

<img src="images/PickPlaceToasterToCounter.jpg" width="420">

#### SlideDishwasherRack

> Fully slide the top dishwasher rack in.

**Passes when:**

- The top rack is pushed in to within 5% of its travel. If the instruction says "out", it is pulled out by at least 95%.

**How I did it:** The hand reaches over the open door and pushes the front wall of the top rack.

Seed 36: done in 8.4 s of 22.5 s. Second seed 236: everything is in reach, but I have not played it.

<img src="images/SlideDishwasherRack.jpg" width="420">

#### TurnOffStove

> Turn off the rear right burner of the stove.

**Passes when:**

- The knob of the burner that the instruction names is less than 0.35 rad (20 degrees) from off.

**Mind this:** The judge accepts the knob before it points straight again. Turning other knobs is not punished.

**How I did it:** The fingers hold the knob from above and turn it back in steps, because they slip a little.

Seed 12: done in 4.9 s of 37.5 s. Second seed 212: everything is in reach, but I have not played it.

<img src="images/TurnOffStove.jpg" width="420">

#### TurnOnElectricKettle

> Press down the lever to turn on the electric kettle.

**Passes when:**

- The lever has been pressed down by at least 95% of its travel.

**Mind this:** The switch goes off again by itself after 25 s, but one press is enough to pass.

**How I did it:** The lever sits under the handle, close to the counter. From the front the wrist hits the kettle, so the hand comes in from the handle's side.

Seed 37: done in 4.8 s of 22.5 s. Second seed 237: everything is in reach, but I have not played it.

<img src="images/TurnOnElectricKettle.jpg" width="420">

#### TurnOnMicrowave

> Press the start button on the microwave.

**Passes when:**

- The microwave is on, which happens when the gripper touches its start button while the door is closed.
- The point between the fingertips is more than 15 cm from the start button.

**Mind this:** Nothing on the microwave shows that it is on.

**How I did it:** The closed fingers touch the button labelled START, then back away.

Seed 13: done in 7.1 s of 22.5 s. Second seed 213: everything is in reach, but I have not played it.

<img src="images/TurnOnMicrowave.jpg" width="420">

#### TurnOnSinkFaucet

> Turn on the sink faucet.

**Passes when:**

- The water is on: the tap's lever is turned by at least 0.40 rad (23 degrees).

**Mind this:** The lever is stiff, and turning it the other way, to change the temperature, does nothing.

**How I did it:** The closed fingers go into the gap between the tap and its lever, pointing forward, and push the lever's tip sideways.

Seed 38: done in 8.1 s of 30 s. Second seed 238: everything is in reach, but I have not played it.

<img src="images/TurnOnSinkFaucet.jpg" width="420">

### Multi-step tasks, seen in training

#### KettleBoiling

> Pick the kettle from the counter and place it on a stove burner. Then turn the burner on.

**Passes when:**

- The kettle touches the stove, with its centre within 15 cm of a burner's centre, measured horizontally.
- The knob of that same burner is on: turned by at least 0.35 rad (20 degrees) from off.
- The point between the fingertips is more than 25 cm from the kettle.

**Mind this:** Any burner will do, and the order does not matter.

**How I did it:** The knob is turned first, which keeps the arm away from the kettle on the stove. The kettle's handle is wide, so the fingers open fully and rise in small steps to let go of it.

Seed 16: done in 26.2 s of 75 s. Second seed 216: everything is in reach, but I have not played it.

<img src="images/KettleBoiling.jpg" width="420">

#### LoadDishwasher

> Pick up the cup and bowl from the counter, place them in the dishwasher, and close the dishwasher door.

**Passes when:**

- Both dishes touch the dishwasher's top rack.
- The door is shut to within 5% of its range.

**Mind this:** A dish in the lower rack fails, although the instruction only says "in the dishwasher". A door that looked shut failed at 5.1% open, and passed after one more push.

**How I did it:** The bowl hangs level when the fingers lie flat along its wall. Dishes that lie anywhere in the rack count. The hand pushes the rack in from the front and swings the door up by its handle.

Seed 41: done in 56.1 s of 90 s. Second seed 241: everything is in reach, but I have not played it.

<img src="images/LoadDishwasher_inside.jpg" width="420"> <img src="images/LoadDishwasher.jpg" width="420">

#### PreSoakPan

> Pick the pan and sponge and place them into the sink. Then turn on the water.

**Passes when:**

- The pan and the sponge are both wholly inside the sink's basin, handle included.
- The water is on.
- The point between the fingertips is more than 25 cm from both.

**Mind this:** The part of the sink under the drying rack does not count as the basin. A pan that leans on the rim, or whose handle sticks out, fails.

**How I did it:** The 39 cm pan fits the 44 cm basin only with its handle along the counter. The sponge lies beside the handle.

Seed 37: done in 51.5 s of 120 s. Second seed 237: everything is in reach, but I have not played it.

<img src="images/PreSoakPan.jpg" width="420">

#### PrepareCoffee

> Pick the mug from the cabinet, place it under the coffee machine dispenser, and press the start button.

**Passes when:**

- The mug's centre is within 4 cm of the point under the spout, measured horizontally, and at the height of the drip tray (within 10 cm).
- The machine is on, which happens when the gripper touches its start button.
- The point between the fingertips is more than 25 cm from the mug.
- The point between the fingertips is more than 15 cm from the start button.

**Mind this:** Coffee that pours into the mug is no proof: an earlier run poured, but its mug was 0.3 mm too far out. The mug's centre does not include its handle.

**How I did it:** The mug goes in from the front left, with its handle at the front left of the machine. With the handle straight at the robot, the elbow would have to fold beyond its limit.

Seed 43: done in 21.2 s of 90 s. Second seed 243: everything is in reach, but I have not played it.

<img src="images/PrepareCoffee.jpg" width="420">

#### RinseSinkBasin

> Turn on the sink and manuever the spout to wash all locations of the sink basin.

**Passes when:**

- While the water was on, the spout pointed left, to the middle and right at some moment each. Left and right begin at 30 degrees from the middle.

**Mind this:** It is the spout's angle that counts, not where the water lands.

**How I did it:** Closed fingers push the tap's lever sideways from the gap between it and the tap, and then push the spout to both sides.

Seed 44: done in 27.1 s of 67.5 s. Second seed 244: everything is in reach, but I have not played it.

<img src="images/RinseSinkBasin.jpg" width="420">

#### ScrubCuttingBoard

> Pick up the sponge from the counter and clean the cutting board by briefly scrubbing or pressing down on the cutting board. Once finished, release the sponge.

**Passes when:**

- While the gripper held the sponge, the sponge touched the board at 5 or more places that are at least 2 cm apart, and these places span at least 10 cm.
- The point between the fingertips is more than 15 cm from the sponge at the end.

**Mind this:** The instruction says that "briefly scrubbing or pressing down" is enough. It is not: pressing down in one place always fails.

**How I did it:** The held sponge is pressed lightly on the board and dragged over more than 10 cm, then released.

Seed 45: done in 19.2 s of 60 s. Second seed 445: done in 12.3 s.

<img src="images/ScrubCuttingBoard.jpg" width="420">

#### SetUpCuttingStation

> Pick up the knife from the drawer and place it on the cutting board. Then place the meat from the plate to the cutting board.

**Passes when:**

- The meat and the knife both touch the cutting board, each with its centre near the board's: within 0.35 times the board's diagonal.
- The knife is the one in the drawer that is already open at the start.
- The point between the fingertips is more than 25 cm from the knife and from the cutting board.

**Mind this:** The instruction does not say which drawer. In five earlier runs, the agent opened a closed drawer, which has no knife that counts. A round wooden plate also looks like a cutting board.

**How I did it:** Only the end of the knife's handle shows. Closed fingers push the drawer's front panel from the inside until the whole knife is free.

Seed 18: done in 44.8 s of 120 s. Second seed 418: everything is in reach, but I have not played it.

<img src="images/SetUpCuttingStation.jpg" width="420">

#### StackBowlsCabinet

> Pick up the bowls on the counter and stack them on top of one another in the open cabinet. Place the smaller bowl on top of the larger bowl.

**Passes when:**

- Both bowls are wholly inside the cabinet.
- One bowl touches the other, with its centre over the other.
- The point between the fingertips is more than 25 cm from both bowls.

**Mind this:** The instruction wants the smaller bowl on the larger one, but the judge accepts either order.

**How I did it:** A bowl hangs level only when the fingers lie flat along its sloping wall, so the hand leans forward by 41 degrees, which also fits under the next shelf.

Seed 19: done in 40.2 s of 105 s. Second seed 219: everything is in reach, but I have not played it.

<img src="images/StackBowlsCabinet.jpg" width="420">

#### StirVegetables

> Put the cucumber and lemon in the pot. Retrieve the spatula and lightly stir the vegetables in the pot.

**Passes when:**

- While the gripper holds the spatula, both vegetables are in the pot and moving by more than 0.5 mm per step (1 cm/s), and the spatula touches at least one of them. This has to hold for 5 steps of 0.05 s in all, not necessarily in a row.
- The pot is still on the burner it started on.

**Mind this:** Both vegetables have to move at the same time. Stirring one after the other never counts.

**How I did it:** The pot is 20 cm deep, so the spatula points down into it and sweeps around the bottom.

Seed 40: done in 58.5 s of 120 s. Second seed 240: everything is in reach, but I have not played it.

<img src="images/StirVegetables.jpg" width="420">

#### WashLettuce

> Wash the lettuce in the sink by running water over it.

**Passes when:**

- The water is on and the lettuce's centre is below the spout, and no further from the water, measured horizontally, than half its diagonal. This has to hold for 25 steps of 0.05 s, so 1.25 s in all.

**Mind this:** The instruction does not say that the lettuce may stay in its strainer, or that the strainer may be moved. Both are fine.

**How I did it:** The lettuce is wider than the hand opens, so its strainer is carried instead, held by the near rim. The spout is in the way of the tap's lever, so it is first swung aside.

Seed 124: done in 41.6 s of 82.5 s. Second seed 324: everything is in reach, but I have not played it.

<img src="images/WashLettuce.jpg" width="420">

### Multi-step tasks, not in training

#### ArrangeTea

> Pick the kettle from the counter and place it on the tray. Then pick the mug from the cabinet and place it on the tray. Then close the cabinet doors.

**Passes when:**

- The kettle and the mug both touch the tray, each with its centre near the tray's: within 0.35 times the tray's diagonal, which is 16 cm at seed 150.
- Both cabinet doors are shut to within 0.5% of their range, so practically flush.
- The point between the fingertips is more than 25 cm from the mug.

**Mind this:** A door left slightly ajar fails, although it looks closed.

**How I did it:** The kettle goes to the far side of the tray, which leaves the near side to the mug. The open doors' outer faces are out of reach, so the hand pulls each door by its free edge until it is nearly shut, and then pushes it from the front.

Seed 150: done in 75.7 s of 112.5 s. Second seed 550: everything is in reach, but I have not played it.

<img src="images/ArrangeTea.jpg" width="420">

#### BreadSelection

> From the different types of pastries on the counter, select a croissant and place it on the cutting board. Then retrieve a jar of jam from the cabinet and place it alongside the croissant on the cutting board.

**Passes when:**

- The croissant and the jam jar both touch the cutting board, each with its centre near the board's: within 0.35 times the board's diagonal.
- The point between the fingertips is more than 25 cm from the croissant.

**Mind this:** The hand may still hold the jam: only its distance from the croissant is checked.

**How I did it:** The croissant goes to the far side of the board, so that the hand can set the jam down in front of it.

Seed 21: done in 35.6 s of 97.5 s. Second seed 221: everything is in reach, but I have not played it.

<img src="images/BreadSelection.jpg" width="420">

#### CategorizeCondiments

> Put the shaker and condiment bottle from the counter next to their counterparts in the cabinet.

**Passes when:**

- The shaker and the bottle are both wholly inside the cabinet.
- Each is within 15 cm of its counterpart, measured horizontally between centres.
- The point between the fingertips is more than 25 cm from both.

**Mind this:** Any side of the counterpart counts as next to it, the front included.

**How I did it:** The hand leans forward, so that it holds each item by its top and still fits under the next shelf. Both go in front of their counterparts.

Seed 22: done in 32.1 s of 82.5 s. Second seed 222: everything is in reach, but I have not played it.

<img src="images/CategorizeCondiments.jpg" width="420">

#### CuttingToolSelection

> Place the appropriate cutting tool for cutting the eggplant skin on the cutting board.

**Passes when:**

- The right tool touches the cutting board, with its centre near the board's: within 0.35 times the board's diagonal. The peeler is right for eggplant, carrot, cucumber and potato, and the knife for garlic, broccoli and avocado.
- The wrong tool is not on the board.
- The point between the fingertips is more than 25 cm from the cutting board.

**Mind this:** The choice is a fixed table in the code. Avocado and broccoli with a knife agree with the instruction's word "skin" only loosely.

**How I did it:** Both tools lie in the open drawer. The peeler's handle is thick and tapered, so the fingers must reach the bottom of the drawer near its middle, and go down in small steps so as not to sweep it away.

Seed 51: done in 18.8 s of 60 s. Second seed 351: everything is in reach, but I have not played it.

<img src="images/CuttingToolSelection.jpg" width="420">

#### HeatKebabSandwich

> Pick up the kebab skewer and baguette bread, and place them inside the toaster oven. Close the toaster oven door and start by setting the timer.

**Passes when:**

- The kebab and the baguette both touch a rack of the toaster oven. Lying on the oven's floor does not count.
- The door is less than 90% open.
- The timer is turned to at least 10% of its range.

**Mind this:** The instruction asks for a closed door, but one that is half open would pass. The hand may be anywhere.

**How I did it:** The hand can take the kebab off its plate only from steeply above, and can enter the oven only nearly level. So it lays the kebab on the open door first, and takes it again from there. Closed fingers then slip between the door and its handle, lift it, and push it shut.

Seed 54: done in 72.3 s of 135 s. Second seed 254: everything is in reach, but I have not played it.

<img src="images/HeatKebabSandwich_inside.jpg" width="420"> <img src="images/HeatKebabSandwich.jpg" width="420">

#### PanTransfer

> Pick up the pan and dump the vegetables in it onto the plate. Then return the pan to the stove.

**Passes when:**

- The vegetable touches the plate, with its centre over the plate.
- The pan touches the stove, with its centre within 8 cm of a burner's centre. The centre is that of the pan without its handle.
- The point between the fingertips is more than 25 cm from the pan.
- The gripper has not touched the vegetable at any time in the episode.

**Mind this:** Nothing tells the agent that touching the food, even once, makes success impossible for the rest of the episode. Any burner will do.

**How I did it:** The pan is too heavy to hold level by its handle, so the hand grips its rim. It tips the pan over the plate until it is almost upside down, because the lip holds the food back for a long time.

Seed 25: done in 36.9 s of 90 s. Second seed 225: everything is in reach, but I have not played it.

<img src="images/PanTransfer.jpg" width="420">

#### PortionHotDogs

> Place one bun and one sausage from the bowl on each plate.

**Passes when:**

- Each plate has exactly one bun and one sausage: they touch it, with their centres over it.
- The point between the fingertips is more than 25 cm from all four.

**Mind this:** Only centres count, so buns and sausages may stick out over the rim.

**How I did it:** The fingers close across the long side of each item, and open just wide enough to fit beside its neighbours.

Seed 106: done in 62.8 s of 112.5 s. Second seed 406: done in 73.1 s.

<img src="images/PortionHotDogs.jpg" width="420">

#### RecycleBottlesByType

> Move the plastic bottles in the middle to the plastics group, and the glass bottles in the middle to the glass group.

**Passes when:**

- Each bottle that started in the middle is within 30 cm of one of the two sample bottles of its own group, plastic or glass, measured horizontally between centres.
- All bottles touch the counter.
- The point between the fingertips is more than 25 cm from every bottle.

**Mind this:** One of the middle bottles differs from the samples, so its material has to be judged from its look: drinks with alcohol count as glass, all others as plastic. Bottles that have fallen over still count.

**How I did it:** The bottles are carried one at a time, held near the top, to a free spot beside a sample of their group.

Seed 23: done in 36.7 s of 142.5 s. Second seed 323: everything is in reach, but I have not played it.

<img src="images/RecycleBottlesByType.jpg" width="420">

#### WaffleReheat

> Open the microwave, place the bowl with waffle inside the microwave, then close the microwave door and turn it on.

**Passes when:**

- The waffle touches its bowl, with its centre over the bowl.
- The bowl is wholly inside the microwave.
- The microwave is on, which happens when the gripper touches its start button while the door is closed.

**Mind this:** Nothing on the microwave shows that it is on.

**How I did it:** The bowl is held by its right rim, with the hand leaning forward so that the wrist stays outside the microwave. The door is opened and shut by its handle.

Seed 58: done in 67.5 s of 202.5 s. Second seed 258: everything is in reach, but I have not played it.

<img src="images/WaffleReheat_inside.jpg" width="420"> <img src="images/WaffleReheat.jpg" width="420">

#### WashFruitColander

> Put the colander in the sink, put the banana in the colander, and turn on the sink faucet and pour water over the colander.

**Passes when:**

- Every fruit touches the colander, with its centre over the colander.
- The water is on, and the water falls on the colander: the colander's centre is below the spout, and no further from the water, measured horizontally, than half its diagonal.

**Mind this:** The colander does not have to stand in the sink, as long as it is under the running water.

**How I did it:** The colander is carried by its near rim and set down under the spout, then the fruit goes in and the tap is pushed open.

Seed 59: done in 41.9 s of 157.5 s. Second seed 259: everything is in reach, but I have not played it.

<img src="images/WashFruitColander.jpg" width="420">

#### WeighIngredients

> Pick the honey bottle and place it on the digital scale for weighing, and close the cabinet.

**Passes when:**

- The item touches the digital scale, with its centre near the scale's: within 0.35 times the scale's diagonal, which is 9 cm at seed 60.
- The item stands upright, to within 15 degrees.
- Both cabinet doors are shut to within 0.5% of their range, so practically flush.
- The point between the fingertips is more than 25 cm from the item.

**Mind this:** An item that lies on the scale fails, and so does a door left slightly ajar.

**How I did it:** The jar is too wide for the fingers, except at its neck.

Seed 60: done in 66.2 s of 150 s. Second seed 260: everything is in reach, but I have not played it.

<img src="images/WeighIngredients.jpg" width="420">

<!-- end of tasks -->
