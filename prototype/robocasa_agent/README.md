# A SOLVE-style keypose agent in RoboCasa365

Dec 27, 2026 · Claude, acting as the agent

The LIBERO keypose agent (`prototype/keypose_agent/`), rebuilt on the `RobotSimulator` contract and run in RoboCasa365 through `prototype/robocasa_sim`. The agent sees three cameras, queries 3D points from depth, and sends up to 5 keyposes per turn. I played the agent on 10 stationary tasks, one episode each at seed 0, and succeeded on 6.

**Those ten episodes had perfect cameras, so 6/10 is a best case.** Three things have changed since:

- The cameras now have realistic errors by default. See [Camera errors](#camera-errors).
- An episode allows only 10 `query_points` and 10 `move_eef` calls, and the prompt asks for 5 moves. Until Dec 28 it allowed 5 of each. See [Look close, measure, then act](#look-close-measure-then-act).
- An OpenAI model can play the episodes too. `gpt-6.2-sol` succeeded on all five easy tasks, and on 19 (high effort) and 16 (medium) of the 50 evaluation tasks. See [All 50 evaluation tasks](#all-50-evaluation-tasks).

## Results

Easy tasks are atomic tasks that only the training set has, in RoboCasa's training kitchens (`pretrain`). Harder ones are evaluation tasks, in its 10 held-out kitchens (`target`). Calls exclude `end`. Agent time is the wall time between calls: my reasoning plus the shell round trips.

| Run | Task | Kitchens | Success | Sim time / limit (s) | Calls | Keyposes | Agent time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e1 | CloseDrawer | pretrain | yes | 8.7 / 22.5 | 3 | 3 | 59 |
| e2 | TurnOnStove | pretrain | yes | 8.3 / 22.5 | 4 | 3 | 69 |
| e3 | TurnOffSinkFaucet | pretrain | no | 15.0 used up | 8 | 7 | 124 |
| e4 | StartCoffeeMachine | pretrain | no | 15.0 used up | 7 | 14 | 83 |
| e5 | PickPlaceCounterToSink | pretrain | yes | 22.2 / 30 | 4 | 6 | 35 |
| h1 | CoffeeSetupMug | target | yes | 9.8 / 30 | 6 | 7 | 182 |
| h2 | PickPlaceCounterToCabinet | target | yes | 32.6 / 37.5 | 11 | 18 | 181 |
| h3 | OpenCabinet | target | no | 46.9 / 52.5, gave up | 16 | 26 | 372 |
| h4 | PrepareCoffee | target | no | 50.8 / 90, gave up | 17 | 30 | 346 |
| h5 | PanTransfer | target | yes | 32.0 / 90 | 8 | 12 | 96 |

Every success followed the LIBERO pattern: observe, query a few pixels, one or two plans of 3 to 5 keyposes.

- **e1:** pushed the open drawer's front with a forward-pointing hand, below the counter's edge.
- **e2:** gripped the leftmost knob front-on and twisted it -60°. The burner lit after about 32° of the twist.
- **h1:** held the mug by its handle with a hand tilted 50° toward the mug, so that the palm stayed out of the coffee machine's housing.
- **h5:** rolled the pan 95° about its handle's axis over the plate, then returned it to its burner.

h2 needed two recoveries: an empty first grasp that pushed the cup aside, and my own mistake, closing the fingers around the cup's handle while pushing the cup deeper.

**Why the four failures failed.** I read the hidden state after each episode:

- **e3, faucet:** RoboCasa counts water as on while the lever's joint is between 0.40 and π rad. It started at 0.411, so 0.6° the right way would have turned it off. The joint turns about the robot's +x axis, and I pressed the lever down on its -y side, which turns it the other way. The faucet was also at r ≈ 0.8 m, the edge of reach, so the presses stalled 2 to 4 cm short.
- **e4, button:** this machine's start button is the small icon in the panel's lower right corner, at (0.32, -0.08, 1.14). I spent 14.1 of the 15 s aiming at two of the three large drink icons, which do nothing. The corner press came at about 16 s and did start the coffee, but I missed the stream in the last image and gave up. It would not have counted yet even in time: the hand must also be more than 15 cm from the button, and it stopped about 8 cm away. Trying the drink icons one by one was also wrong in itself: on a real machine, each could have made a drink nobody asked for. `SYSTEM_PROMPT.md` now forbids it. All ten episodes ran before that rule.
- **h3, cabinet:** RoboCasa wants every door at 90% of its range, so 81° for this door. Pulling the handle along its arc opened it to about 47°. Past that, the arc runs over the arm's own base. Twice before that, the door swung shut after I let go and moved the hand nearby.
- **h4, coffee:** the mug's body origin must be within 4 cm, horizontally, of a hidden site under the spout. Coffee pouring into the mug isn't enough. A replay that measured this on every frame shows the mug set down 1.0 cm from the site, then lifted and dragged to 4.5 cm by the retreat, most likely because an open finger was still caught in the handle. A push brought it to 4.03 cm. With the hand clear, that was the only condition not met, by 0.3 mm. The next push aimed about 4 cm too far to the robot's right and left it at 4.6 cm. The first press, on DOUBLE, had already started the coffee. I then pressed SINGLE as well and reached for DOUBLE again, which `SYSTEM_PROMPT.md` now forbids.

The episodes are not independent. My context carried over between them. I also debugged the interface on two other tasks before the runs: TurnOnToaster at seed 5, and PickPlaceCounterToStove at seed 7. This is a prototype, not an evaluation: n = 1 per task, with exact depth, camera poses and intrinsics.

## Look close, measure, then act

An episode allows 5 `query_points` and 5 `move_eef` calls, of up to 5 keyposes each. `session.py` refuses any further call, and the text state shows how many are left. A call refused before the robot moves is free. The prompt also gives a way of working: do not query the first image, move the hand close to the target, query from there, then act.

I practised this on the five easy tasks at seed 1, with realistic cameras, on Dec 28, 2026:

| Run | Task | Success | Sim time / limit (s) | Queries | Moves | Keyposes |
| --- | --- | --- | --- | --- | --- | --- |
| p1 | CloseDrawer | yes | 9.4 / 22.5 | 1 | 2 | 4 |
| p2 | TurnOnStove | yes | 7.9 / 22.5 | 1 | 5 | 7 |
| p3 | TurnOffSinkFaucet | no | 15.0 used up | 2 | 3 | 8 |
| p4 | StartCoffeeMachine | yes | 11.6 / 15 | 1 | 4 | 7 |
| p5 | PickPlaceCounterToSink | yes | 20.0 / 30 | 1 | 4 | 8 |

- **What the close look gave:** in p2 it showed the small burner map beside each knob, and in p4 the icon on each button. Neither could be read in the first image. Every success needed a single query.
- **What it costs:** 1 to 3 s and one move per look. p2 took three looks and had no move to spare.
- **p3, faucet:** the lever had to turn by 0.06 rad and never moved. It is stiffer than the swivel of the spout it sits on, so both pushes only turned the spout. The first query also missed the lever, which is thin, and read the counter behind it.

This is practice, not an evaluation. I had played the same tasks at seed 0, and I played the five episodes side by side, so their agent times mean nothing. The prompt's advice on fingers, reach, thin parts and stiff levers comes from these runs.

## gpt-6.2-sol on the easy tasks

The same five scenes (seed 1, realistic cameras, 5 queries and 5 moves), played by `gpt-6.2-sol` at high effort on Dec 28, 2026, one episode each:

| Run | Task | Success | Sim time / limit (s) | Queries | Moves | Thinking (s) | Input / cached / output tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sol1 | CloseDrawer | yes | 9.9 / 22.5 | 2 | 3 | 41 | 36k / 25k / 2.0k |
| sol2 | TurnOnStove | yes | 8.5 / 22.5 | 2 | 4 | 52 | 49k / 37k / 2.7k |
| sol3 | TurnOffSinkFaucet | yes | 12.7 / 15 | 3 | 4 | 44 | 62k / 50k / 2.1k |
| sol4 | StartCoffeeMachine | yes | 12.1 / 15 | 2 | 3 | 38 | 36k / 27k / 1.8k |
| sol5 | PickPlaceCounterToSink | yes | 24.3 / 30 | 3 | 4 | 72 | 69k / 54k / 3.8k |

It moved close before its first query in every run, and pressed only the right coffee button. In sol5 the arm got stuck at the sink's rim, about 10 cm short of its goal, and the bottle fell over when released, which RoboCasa accepts.

The result favours the model: the prompt already held advice learned from practising on these very scenes, including one about stiff levers that comes from this faucet.

## gpt-6.2-sol on 15 evaluation tasks

Five tasks from each group of RoboCasa365's `target50`, one episode each on Dec 28, 2026, with realistic cameras, 5 queries and 5 moves. Both effort levels played the same scenes with the same code and prompt. Runs are `sol_high_NN_…` and `sol_medium_NN_…`.

| | High | Medium |
| --- | --- | --- |
| **Successes** | **7 / 15** | **7 / 15** |
| 01–05, single skills | 4 / 5 | 4 / 5 |
| 06–10, multi-step, seen in training | 1 / 5 | 0 / 5 |
| 11–15, multi-step, not in training | 2 / 5 | 3 / 5 |
| Thinking per task | 82 s | 46 s |
| Tokens per task, input / output | 115k / 4.8k | 92k / 2.1k |
| Cost of all 15 | $1.59 | $1.01 |

In the next table, each level's columns are success, simulated seconds, queries / moves, and seconds of thinking.

| Run | Task | Seed | Limit (s) | High | Sim | Q / M | Think | Medium | Sim | Q / M | Think |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | OpenDrawer | 11 | 37.5 | no | 31.9 | 4 / 5 | 88 | yes | 12.1 | 1 / 3 | 17 |
| 02 | TurnOffStove | 12 | 37.5 | yes | 7.6 | 1 / 3 | 31 | yes | 8.0 | 1 / 3 | 14 |
| 03 | TurnOnMicrowave | 13 | 22.5 | yes | 19.0 | 3 / 5 | 54 | yes | 16.0 | 3 / 4 | 36 |
| 04 | PickPlaceSinkToCounter | 14 | 45 | yes | 18.6 | 2 / 3 | 21 | yes | 18.8 | 2 / 3 | 19 |
| 05 | CloseBlenderLid | 15 | 45 | yes | 15.6 | 5 / 5 | 133 | no | 21.7 | 5 / 4 | 68 |
| 06 | KettleBoiling | 16 | 75 | yes | 24.1 | 4 / 5 | 88 | no | 42.3 | 5 / 5 | 67 |
| 07 | PreSoakPan | 37 | 120 | no | 54.8 | 5 / 5 | 106 | no | 59.4 | 4 / 5 | 52 |
| 08 | SetUpCuttingStation | 18 | 120 | no | 35.9 | 4 / 4 | 74 | no | 52.4 | 4 / 5 | 69 |
| 09 | StackBowlsCabinet | 19 | 105 | no | 14.9 | 2 / 3 | 54 | no | 14.9 | 3 / 2 | 32 |
| 10 | StirVegetables | 40 | 120 | no | 66.7 | 5 / 5 | 98 | no | 55.9 | 5 / 5 | 63 |
| 11 | BreadSelection | 21 | 97.5 | yes | 34.8 | 4 / 5 | 66 | yes | 35.4 | 4 / 5 | 46 |
| 12 | CategorizeCondiments | 22 | 82.5 | no | 61.2 | 5 / 5 | 107 | no | 53.5 | 5 / 5 | 68 |
| 13 | RecycleBottlesByType | 23 | 142.5 | yes | 52.5 | 4 / 5 | 79 | yes | 45.1 | 4 / 5 | 41 |
| 14 | WashLettuce | 44 | 82.5 | no | 30.0 | 5 / 4 | 129 | no | 38.8 | 5 / 4 | 61 |
| 15 | PanTransfer | 25 | 90 | no | 47.7 | 5 / 5 | 109 | yes | 36.5 | 3 / 4 | 41 |

- **Effort made no measurable difference in success.** The levels disagree on four tasks, two each way, and one episode per task cannot separate that from chance.
- **The move budget is the main limit.** Ten of the 16 failures had used all five moves, and every failure ended with simulated time to spare. PreSoakPan failed twice with only the tap left to turn on.
- **Losing hold of an object** ended or spoiled runs at both levels: the larger bowl (09, both), the blender's lid (05, medium), the pan (15, high) and the shaker (12, medium).
- **Wrong drawer (08, both):** the knife lay in a drawer that was already open and visible to the left camera, but both first pulled another drawer.
- **WashLettuce (14) is hard to grasp in any scene.** The lettuce is 105 mm across at its narrowest here, and 91 to 105 mm in nine seeds measured, while the fingers open 80 mm. Only its top 2 to 4 cm fits between them. The scenes were checked for reach, not for grip width.

**How the scenes were chosen.** The tasks are ones that need no driving. Seeds are 11 to 25 in order, except where inverse kinematics could not reach an object from the start pose. PreSoakPan, StirVegetables and WashLettuce moved to the first of seed + 20, + 40, … that passed. All of this happened before any run. Collisions were not checked.

## Ten moves instead of five

Tasks 06 to 15 again, by `gpt-6.2-sol` at medium effort. The rules changed together: aim for 5 moves with 10 at most, an episode that goes on to 1.5 times the limit, and a prompt that asks for the hand camera when observing. Queries stayed at 5. Runs are `sol_m10_NN_…`. The scenes are the same, except 14.

**2 / 10 succeeded, against 3 / 10 with five moves. No success came late (TLE).** One episode per task cannot tell these apart.

| Run | Task | 5 moves | 10 moves | Sim time / limit (s) | Q / M | Think (s) | What happened |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 06 | KettleBoiling | no | failure | 50.6 / 75 | 5 / 10 | 70 | The kettle is on the burner. The gripper missed the knob. |
| 07 | PreSoakPan | no | failure | 85.7 / 120 | 5 / 10 | 84 | Pan and sponge are in the sink. Four tries at the tap's lever failed. |
| 08 | SetUpCuttingStation | no | failure | 75.6 / 120 | 5 / 10 | 78 | Opened the wrong drawer again. The meat is on the board. |
| 09 | StackBowlsCabinet | no | failure | 60.2 / 105 | 5 / 9 | 72 | The arm stalled at the cabinet's opening with the larger bowl. |
| 10 | StirVegetables | no | failure | 97.7 / 120 | 5 / 10 | 78 | Both vegetables are in the pot, after five missed grasps. No move was left for the spatula. |
| 11 | BreadSelection | yes | success | 32.3 / 97.5 | 3 / 6 | 35 |  |
| 12 | CategorizeCondiments | no | failure | 83.0 / 82.5 | 5 / 10 | 73 | The bottle is on the shelf. The shaker fell back onto the counter, and three more grasps did not hold it. |
| 13 | RecycleBottlesByType | yes | success | 85.5 / 142.5 | 5 / 10 | 82 | One invalid call cost a move. |
| 14 | WashLettuce | no | failure | 97.2 / 82.5 | 5 / 9 | 68 | The lettuce never left its strainer. New scene, seed 124. |
| 15 | PanTransfer | yes | failure | 46.4 / 90 | 5 / 9 | 69 | The pan is back on the stove, but the food lies on the plate's rim. |

| Over the ten tasks | 5 moves | 10 moves |
| --- | --- | --- |
| Moves made | 45 | 93 |
| Moves made after the last query | 12 | 28 |
| Grasps that closed on nothing (a few on purpose, to push with closed fingers) | 6 of 29 | 14 of 41 |
| Queries made with the hand camera | 24 of 42 | 40 of 48 |
| Failures that had used all 5 queries | 4 of 7 | 8 of 8 |
| Cost | $0.77 | $1.17 |

- **Queries are now the likely limit.** Every failure had used all five, and 28 moves were made with nothing newly measured. Queries take no simulated time, so there is little reason to ration them as tightly as moves.
- **Extra moves went into retrying one step**, not into later steps: four tries at the tap's lever (07), eight grasps for two vegetables (10), four at the shaker (12) and five at the lettuce (14).
- **The hand-camera hint worked**, from 57% of queries to 83%.
- **08 has now opened the wrong drawer in all three runs.** The knife shows in the left camera, in a drawer that is already open. Looking only through the hand camera does not help find it.

A fault in the tool showed up in 13: a move with an invalid third keypose was refused only after the first two had been carried out. `move_eef` now checks the whole plan before the arm moves.

## All 50 evaluation tasks

RoboCasa365's whole `target50`, one episode per task and effort, by `gpt-6.2-sol` on Dec 28, 2026, with realistic cameras. The rules: 10 queries, 10 moves with 5 as the target, a stop at 1.5 times the time limit, and a prompt that asks the agent to look through both shoulder panels for every object before its first move. Both levels played the same scenes with the same code and prompt. Runs are `sol_high50_NN_…` and `sol_medium50_NN_…`.

| | High | Medium |
| --- | --- | --- |
| **Successes, all 50** | **19 / 50** | **16 / 50** |
| Late successes (TLE), not counted above | 1 | 4 |
| Without the 12 tasks that need driving | 19 / 38 | 16 / 38 |
| Single skills | 8 / 18 | 8 / 18 |
| Multi-step, seen in training | 4 / 16 | 4 / 16 |
| Multi-step, not in training | 7 / 16 | 4 / 16 |
| Tasks 01–15, whose failures shaped the prompt | 8 / 15 | 8 / 15 |
| Tasks 16–50, new to this model | 11 / 35 | 8 / 35 |
| Tasks 16–50 without driving | 11 / 23 | 8 / 23 |
| Thinking per task | 100 s | 63 s |
| Cost of all 50 | $7.23 | $5.19 |

- **High effort was ahead by three tasks, which is within chance.** Only high succeeded on six tasks, and only medium on three (two-sided sign test, p = 0.51). Counting late successes, both levels completed 20.
- **The arm-only agent cannot do 12 of the tasks (†)**, because something they need is out of reach without driving. Eleven were listed before any result was known. SteamInMicrowave was added afterwards, on measuring its microwave 1.7 m to the robot's side. All 24 of these episodes failed.
- **The tap's lever blocked four tasks at both levels.** In PreSoakPan, TurnOnSinkFaucet, RinseSinkBasin and WashFruitColander no water ran: 8 of the 36 failures that did not need driving. In PreSoakPan and WashFruitColander, everything else was already in the sink. Only WashLettuce at high effort got a tap running, and then lacked the moves to bring the lettuce under it.
- **Many failures ran out of moves:** 22 of those 36 had used all ten. Only five of the 60 failed episodes had used all ten queries, so queries are no longer the limit. Tasks 06 to 15 at medium effort went from 3 successes with 5 queries and 5 moves, through 2 with 5 and 10, to 4 with 10 and 10.
- **SetUpCuttingStation opened the wrong drawer again**, at both levels, although the prompt now asks for a look through both shoulder panels. The knife shows in the left one.
- **SlideDishwasherRack at medium** pushed on the dishwasher's door instead of its rack.

† needs driving. Each level's columns are outcome, simulated seconds, queries / moves, and seconds of thinking.

| Run | Task | Seed | Limit (s) | High | Sim | Q / M | Think | Medium | Sim | Q / M | Think |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | OpenDrawer | 11 | 37.5 | **success** | 21 | 3 / 5 | 43 | **success** | 12 | 2 / 4 | 20 |
| 02 | TurnOffStove | 12 | 37.5 | **success** | 8 | 2 / 3 | 35 | **success** | 7 | 2 / 3 | 18 |
| 03 | TurnOnMicrowave | 13 | 22.5 | failure | 22 | 4 / 7 | 73 | **success** | 11 | 2 / 3 | 15 |
| 04 | PickPlaceSinkToCounter | 14 | 45 | **success** | 20 | 3 / 4 | 34 | **success** | 20 | 2 / 3 | 17 |
| 05 | CloseBlenderLid | 15 | 45 | failure | 53 | 7 / 10 | 173 | failure | 46 | 8 / 10 | 96 |
| 06 | KettleBoiling | 16 | 75 | **success** | 36 | 6 / 7 | 97 | **success** | 38 | 7 / 8 | 62 |
| 07 | PreSoakPan | 37 | 120 | failure | 71 | 7 / 10 | 141 | failure | 96 | 8 / 10 | 93 |
| 08 | SetUpCuttingStation | 18 | 120 | failure | 43 | 8 / 9 | 131 | failure | 101 | 9 / 10 | 94 |
| 09 | StackBowlsCabinet | 19 | 105 | **success** | 52 | 8 / 9 | 135 | **success** | 62 | 7 / 8 | 75 |
| 10 | StirVegetables | 40 | 120 | failure | 93 | 9 / 10 | 160 | failure | 128 | 8 / 10 | 92 |
| 11 | BreadSelection | 21 | 97.5 | **success** | 38 | 5 / 6 | 67 | **success** | 61 | 5 / 9 | 55 |
| 12 | CategorizeCondiments | 22 | 82.5 | failure | 93 | 10 / 10 | 174 | failure | 62 | 6 / 10 | 98 |
| 13 | RecycleBottlesByType | 23 | 142.5 | **success** | 43 | 5 / 6 | 57 | **success** | 48 | 5 / 7 | 45 |
| 14 | WashLettuce | 124 | 82.5 | failure | 86 | 8 / 10 | 118 | failure | 85 | 5 / 9 | 66 |
| 15 | PanTransfer | 25 | 90 | **success** | 33 | 6 / 7 | 101 | failure | 75 | 5 / 10 | 85 |
| 16 | CloseFridge | 26 | 45 | **success** | 15 | 2 / 3 | 30 | **success** | 17 | 5 / 5 | 36 |
| 17 | CloseToasterOvenDoor | 27 | 22.5 | failure | 34 | 5 / 5 | 68 | failure | 34 | 4 / 4 | 40 |
| 18 | CoffeeSetupMug | 28 | 30 | **success** | 24 | 6 / 7 | 98 | TLE | 40 | 6 / 8 | 68 |
| 19 | NavigateKitchen † | 29 | 22.5 | failure | 0 | 0 / 0 | 2 | failure | 0 | 0 / 0 | 2 |
| 20 | OpenCabinet | 30 | 52.5 | failure | 73 | 9 / 10 | 134 | failure | 79 | 7 / 10 | 80 |
| 21 | OpenStandMixerHead | 31 | 22.5 | failure | 34 | 6 / 8 | 98 | TLE | 28 | 4 / 7 | 46 |
| 22 | PickPlaceCounterToCabinet | 32 | 37.5 | **success** | 25 | 4 / 5 | 49 | **success** | 23 | 4 / 5 | 33 |
| 23 | PickPlaceCounterToStove | 33 | 30 | TLE | 40 | 3 / 6 | 46 | **success** | 17 | 2 / 3 | 20 |
| 24 | PickPlaceDrawerToCounter | 34 | 37.5 | **success** | 20 | 3 / 4 | 45 | TLE | 55 | 10 / 10 | 83 |
| 25 | PickPlaceToasterToCounter | 35 | 30 | failure | 45 | 6 / 7 | 79 | failure | 42 | 6 / 9 | 56 |
| 26 | SlideDishwasherRack | 36 | 22.5 | failure | 34 | 5 / 6 | 62 | failure | 34 | 6 / 6 | 47 |
| 27 | TurnOnElectricKettle | 37 | 22.5 | **success** | 7 | 2 / 3 | 39 | **success** | 11 | 5 / 5 | 32 |
| 28 | TurnOnSinkFaucet | 38 | 30 | failure | 45 | 5 / 7 | 54 | failure | 42 | 5 / 8 | 44 |
| 29 | DeliverStraw † | 39 | 127.5 | failure | 108 | 9 / 9 | 164 | failure | 93 | 6 / 9 | 79 |
| 30 | GetToastedBread † | 40 | 150 | failure | 79 | 5 / 9 | 106 | failure | 43 | 3 / 9 | 48 |
| 31 | LoadDishwasher | 41 | 90 | **success** | 64 | 10 / 10 | 158 | failure | 81 | 5 / 10 | 82 |
| 32 | PackIdenticalLunches † | 42 | 195 | failure | 34 | 7 / 8 | 94 | failure | 44 | 5 / 6 | 51 |
| 33 | PrepareCoffee | 43 | 90 | **success** | 29 | 4 / 5 | 68 | **success** | 54 | 8 / 9 | 100 |
| 34 | RinseSinkBasin | 44 | 67.5 | failure | 101 | 9 / 10 | 139 | failure | 86 | 7 / 10 | 76 |
| 35 | ScrubCuttingBoard | 45 | 60 | failure | 64 | 6 / 10 | 98 | **success** | 47 | 4 / 7 | 41 |
| 36 | SearingMeat † | 46 | 217.5 | failure | 61 | 5 / 8 | 102 | failure | 97 | 7 / 10 | 105 |
| 37 | SteamInMicrowave † | 47 | 105 | failure | 88 | 7 / 10 | 113 | failure | 62 | 7 / 9 | 78 |
| 38 | StoreLeftoversInBowl † | 98 | 127.5 | failure | 32 | 3 / 4 | 38 | failure | 32 | 4 / 4 | 37 |
| 39 | ArrangeBreadBasket † | 49 | 217.5 | failure | 61 | 7 / 10 | 134 | failure | 86 | 6 / 10 | 86 |
| 40 | ArrangeTea | 150 | 112.5 | **success** | 93 | 10 / 10 | 179 | failure | 104 | 10 / 10 | 113 |
| 41 | CuttingToolSelection | 51 | 60 | **success** | 21 | 3 / 4 | 41 | **success** | 23 | 3 / 5 | 34 |
| 42 | GarnishPancake † | 52 | 135 | failure | 62 | 5 / 9 | 88 | failure | 84 | 8 / 9 | 86 |
| 43 | GatherTableware † | 53 | 112.5 | failure | 47 | 6 / 9 | 104 | failure | 84 | 10 / 10 | 124 |
| 44 | HeatKebabSandwich | 54 | 135 | **success** | 63 | 7 / 8 | 104 | failure | 66 | 6 / 7 | 63 |
| 45 | MakeIceLemonade † | 55 | 150 | failure | 113 | 8 / 10 | 146 | failure | 94 | 8 / 9 | 79 |
| 46 | PortionHotDogs | 106 | 112.5 | failure | 100 | 9 / 10 | 156 | TLE | 125 | 10 / 10 | 99 |
| 47 | SeparateFreezerRack † | 57 | 120 | failure | 79 | 7 / 10 | 128 | failure | 28 | 4 / 6 | 48 |
| 48 | WaffleReheat | 58 | 202.5 | failure | 90 | 10 / 10 | 181 | failure | 79 | 3 / 8 | 66 |
| 49 | WashFruitColander | 59 | 157.5 | failure | 127 | 10 / 10 | 172 | failure | 110 | 6 / 10 | 80 |
| 50 | WeighIngredients | 60 | 150 | **success** | 81 | 10 / 10 | 164 | **success** | 50 | 6 / 7 | 64 |

**How far this is a fair test.** The prompt was adjusted after watching failures in the scenes of 01 to 15, so 16 to 50 are the cleaner set. Five of those (CoffeeSetupMug, OpenCabinet, PickPlaceCounterToCabinet, PickPlaceCounterToStove and PrepareCoffee) I had played myself in other scenes while writing the prompt.

**How the scenes were chosen.** Tasks 01 to 15 keep their scenes from the sections above. For 16 to 50, the seed is the first of run + 10, + 60 and + 110 with every object in reach by inverse kinematics, or run + 10 if none was. This happened before any run. Collisions, grip width and the reach of fixtures were not checked.

## Contract changes for the morning

1. **A joint-space move, e.g. `Manipulator.move_home() -> Motion`.** I stopped following the contract here: `RoboCasaManipulator.move_home()` exists outside it, and the agent's `{"home": true}` keypose uses it.
   - **Why:** `move_to` moves in a straight line in Cartesian space. Once the controller has turned the wrist against its joint limits, no straight-line move leads out, and every later move stalls 20 to 30 cm off.
   - **Shown:** the joint-space move recovered the arm in both cases where `move_to` could not. The agent never needed it in the ten episodes.
2. **Say what an unreachable goal does.** `move_to` now stalls somewhere short, which the caller cannot tell apart from contact. `path_find` already raises `ValueError` for a goal it cannot reach, and `move_to` could do the same.
   - **Why it matters here:** across the ten episodes, 39 of 126 keyposes stalled, 28 of them more than 1 cm short. Some were contact, and others were just out of reach.
   - **Workaround:** the system prompt carries a measured reach map instead.
3. **Optional: `step()` without images.** Each `step()` renders and ships all three cameras, about 5 MB per 1/30 s at 512 px, though the agent looks only once per call. Simulation still ran at about real time, so this is speed only.
4. **Report a late success, if TLE is to be a result.** `RobotSimulator.success_time()` gives None both for a success after the time limit and for no success at all. `RoboCasaSimulator.passed_time()`, outside the contract, tells them apart. Its docstring's "within the time limit" could go instead, which would leave the comparison to the caller.

Three server-side fixes, none of which changes the contract:

- **Torso:** RoboCasa's PandaOmron has a lift between its base and its arm, which carries the shoulder cameras. Its controller takes deltas from where the lift is, so pressing on anything lowered it for good. The server now holds it at its starting height.
- **Elbow:** a straight arm is singular, and the controller could never bend it again, so one move out of reach stalled every later move. The elbow now stops at -0.5 rad.
- **Task sets:** `RoboCasaServer(task_set=...)` offers RoboCasa's training tasks too.

## What the agent sees and does

See `SYSTEM_PROMPT.md` for the full description the agent reads.

- **Image:** three 512 px panels: the left and right shoulder cameras and the hand camera. The shoulder panels carry a 10 cm grid on the main work surface, found from depth, and a robot-frame triad on a part of the surface that the arm does not hide. Every panel marks the point between the fingertips, with the hand's pointing direction and finger axis, and queried points in 3D, so a point queried in one camera shows in all three.
- **`query_points`:** a 3D point and a surface normal per pixel, from any of the three cameras.
- **`move_eef`:** up to 5 keyposes, each given by:
  - `pos` or `offset`, for position;
  - `point` and `close_axis` vectors, for orientation;
  - `twist`, a signed turn in degrees;
  - `gripper`, applied on arrival;
  - `home`, the joint-space move described above.
  A keypose is cut short 2.5 s after its planned duration. The episode stops at success, or at 1.5 times the time limit. A success after the limit is a TLE (time limit exceeded), not a success. After either, the simulation goes on for 3 s with the arm still, so that the video shows how things settle. Runs before the 10-move rule stopped at twice the limit, and did not notice a late success.
- **Frame:** every number is in the robot frame. The origin is on the floor below the arm, x points forward and z up, and counters are near z = 0.92.

## Camera errors

`--sensors` sets how wrong the cameras are: `realistic` (the default), `uncalibrated` or `none`. `prototype/robocasa_sim/README.md` lists the values. A queried point 1 m away is then about 2 cm off (RMS 22 mm, 95% under 35 mm), or 4 cm with `uncalibrated` (RMS 38 mm). The interface changed with them:

- **`query_points`** answers `no depth there` for a pixel in a hole, and fits normals over a wider patch, because noise had made them useless (median error 22° at 1 m, now 8°).
- **The grid** lies at the height each camera itself measures, so it can differ by a few cm between the two shoulder views.
- **`SYSTEM_PROMPT.md`** tells the agent how far off a point can be, that each camera's error stays the same all episode, and to measure again from close up before a precise contact.

The TCP position stays exact, as it would from joint encoders.

## Findings about the interface

- **Orientation.** `point` plus `close_axis`, with a separate signed `twist`, worked first time every time. That's the pilot study's suggestion, and it covered the knob twist (e2), the 37° to 53° tilted hands (h1, h2, h4), and the pan's roll about its handle (h5, a change of `point` alone, with the finger axis following). I never had to reason about a wrist-angle convention.
- **Reach decided most plans.** The arm's base is 0.70 m up and its shoulder 1.03 m.
  - **Low and close:** a forward-pointing hand can't reach low and close to the robot, which matters for knobs, drawer fronts and coffee machine panels.
  - **Tilted hands:** a hand tilted 37° to 53° down reaches that region, and I used one in five episodes.
  - **Two failures:** reach was one cause in e3 and the whole cause in h3.
  - **What would help:** the agent needs the reach map, ideally as a `move_to` that refuses unreachable goals.
- **`query_points` misses thin things.** Its 5×5 median depth falls through handles and levers to the surface behind them, in e3 and h1. A nearest-surface mode, or the minimum depth in the patch, would fix it. I also cropped and enlarged the image five times on my own, to find a handle and to watch the coffee stream. A real VLM could not have, so a `zoom` tool belongs in the interface.
- **The grid and triad were barely used.** As in LIBERO, I read every metric target from queries. The arm hides the middle of both shoulder views, so the hand camera answered most queries.
- **Hidden success conditions caused two near misses.** RoboCasa counts a placement only once the gripper is more than 0.25 m from the object, so four of the six successes came only on the retreat move. h4's 4 cm placement tolerance can't be seen at all. A system prompt for RoboCasa should say "retreat at least 0.3 m after you let go".
- **Feedback.** A stall within 10 mm in free space is the controller's steady-state error, and the feedback now says so. Above that it can't tell contact from reach.

## Running it

From the repository root, with the `draft2motion-robocasa365` image built.

**An OpenAI model**, through the Responses API. The key comes from `OPENAI_API_KEY`, or else from `~/.openai-api-key`:

```bash
uv run python prototype/robocasa_agent/openai_agent.py --task CloseDrawer --split pretrain --task-set pretrain300 \
    --seed 0 --out prototype/robocasa_agent/runs/my_run --model gpt-6.3-astra --effort medium
```

An episode ends after 40 responses at the latest. If the API fails for good, the program exits with an error that says the run does not count.

**Codex, Antigravity or another MCP client**, on its own subscription. The agent acts by writing Python, not by calling a tool per action. `mcp_server.py` offers three tools:

- `readme`: the manual. It is `REPL_PROMPT.md`, with the signatures and docstrings of `robot_api.py` filled in.
- `start(task, seed)`: the instruction and the first image. After a failed or late first attempt, it starts a second and last one, see below. `scenes.json` has the 5 easy tasks and the 50 evaluation tasks, with their usual seeds.
- `run_python(code)`: runs a cell in a session that keeps its variables, such as `move_eef(above, grasp)`. The reply has what it printed, the robot's state and an image. The session runs in a `bwrap` sandbox without network, home folder, simulator or earlier runs.

**A second attempt with hidden help.** If the first attempt at one of the 38 tasks that need no driving fails or comes late, the reply invites the agent to call `start` once more. That gives another kitchen, the judge's exact conditions and a photo of the completed state, all from [the journal](../../docs/robocasa-journal/README.md). The agent is not told about this before. `episode.json` has the `attempt`, so score the two separately: a second attempt is not comparable with a first. Attempts are counted per server process, so give each episode its own (`--no-server` for Antigravity).

The limits are 10 cells that query and 10 that move, however many calls each makes. A cell can do more than a tool call could, so scores are not directly comparable with those of the function-calling agents above.

Antigravity, once and then per episode:

```bash
agy mcp add robocasa -- uv run --project "$PWD" --no-sync --with 'mcp>=2.4,<3' python "$PWD/prototype/robocasa_agent/mcp_server.py"
mkdir -p ~/robocasa-play && cd ~/robocasa-play      # an empty folder, so that the agent does not read this repository
agy --no-server --model gemini-4-neon-xhigh -p "Play the task OpenDrawer with the robocasa MCP tools. Call readme first."
```

Codex, once in `~/.codex/config.toml`, with the repository's path in place of `REPO`:

```toml
[mcp_servers.robocasa]
command = "uv"
args = ["run", "--project", "REPO", "--no-sync", "--with", "mcp>=2.4,<3", "python", "REPO/prototype/robocasa_agent/mcp_server.py"]
startup_timeout_sec = 60
tool_timeout_sec = 300
default_tools_approval_mode = "approve"
```

and per episode, from an empty folder. The switches take away Codex's own shell, browser and web search:

```bash
codex exec --skip-git-repo-check -s read-only -m gpt-6.3-astra -c model_reasoning_effort=xhigh -c 'web_search="disabled"' \
    --disable shell_tool --disable unified_exec --disable view_image --disable apps --disable plugins \
    --disable multi_agent --disable browser_use --disable computer_use --disable in_app_browser \
    --disable image_generation --disable goals --disable skill_search \
    "Play the task OpenDrawer with the robocasa MCP tools. Call readme first."
```

Antigravity has no such switches here, so check afterwards that the agent used nothing but these tools. Runs are named `mcp_CLIENT_TASK_seedN_attemptN_TIME`; `--label astra_xhigh` at the end of the server's command puts that in place of the client's name. If the client disconnects, the episode ends as a failure, and `summary.json` says why.

**An agent at a shell**, such as Claude Code. It reads `SYSTEM_PROMPT.md`, and makes each tool call with `agent.py`:

```bash
prototype/robocasa_agent/start.sh CloseDrawer pretrain pretrain300 0 my_run       # TASK SPLIT TASK_SET SEED NAME
cd prototype/robocasa_agent
uv run python agent.py runs/my_run observe                                        # once daemon.log says ready
uv run python agent.py runs/my_run query_points '{"camera": "left", "pixels": [[256, 300]]}'
uv run python agent.py runs/my_run move_eef '{"keyposes": [{"pos": [0.5, 0, 1.0], "point": [0, 0, -1]}]}'
```

Each run folder holds:

- `observations/*.png`: every image the agent saw.
- `log.jsonl`: every call, with its timestamps and simulated time.
- `cells.jsonl`, for an MCP client: the Python of every cell, what it printed and which images it returned.
- `summary.json` and `episode.json`.
- `conversation.jsonl` and `usage.json`, for an OpenAI model: its responses, and the tokens they cost.
- `video/TASK_seedN_OUTCOME.mp4`: the episode from behind the robot and from its hand. The outcome is `success`, `TLE` or `failure`.
- `video/..._explained.mp4`: the same episode with the agent's thinking and plans drawn in, made by `explain.py`.

`runs/` is not committed.

To make the explained video of a finished run, which takes up to about two minutes:

```bash
uv run python prototype/robocasa_agent/explain.py prototype/robocasa_agent/runs/my_run
```

It repeats the logged actions in the simulator to recover each frame's camera poses, and stops if the replay departs from the log. In the video:

- **Thinking:** the picture freezes for as long as the agent took between two calls, with the reference axes and the points queried so far.
- **Plan:** the keyposes light up in order, each with a U that opens the way the hand does. Neither clock runs.
- **Moving:** the arm moves at simulated real time, over the faded plan.

| File | Holds |
| --- | --- |
| `session.py` | One episode for any agent: starts a `RoboCasaServer`, answers tool calls and records them |
| `openai_agent.py` | An OpenAI model as the agent |
| `daemon.py` | A session for an agent at a shell, on a Unix socket |
| `agent.py` | One tool call to the daemon, that agent's only way to act |
| `mcp_server.py` | The three tools for an MCP client, and the two attempts at a task |
| `hidden_help.py` | What a second attempt is told, from `robocasa_judge/judging.json` and the journal's photos |
| `repl.py`, `repl_worker.py` | The agent's Python session: the host's side with the budget, and the sandbox's side |
| `robot_api.py` | What that Python can call |
| `episode.py` | The tools, on the contract's `RobotSimulator` |
| `geometry.py` | Projection, back-projection, normals, and the `point` / `close_axis` / `twist` orientations |
| `overlay.py` | The grid, triad, TCP marks and rulers |
| `replay.py` | Repeats a finished run's logged actions, to record every frame and camera pose |
| `explain.py` | Draws the explained video from that recording |
| `SYSTEM_PROMPT.md` | What an agent that calls tools is told |
| `REPL_PROMPT.md` | What an agent that writes Python is told |
| `start.sh` | Starts a daemon in the background |
