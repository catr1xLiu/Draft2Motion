# A SOLVE-style keypose agent in RoboCasa365

Dec 27, 2026 · Claude, acting as the agent

The LIBERO keypose agent (`prototype/keypose_agent/`), rebuilt on the `RobotSimulator` contract and run in RoboCasa365 through `prototype/robocasa_sim`. The agent sees three cameras, queries 3D points from depth, and sends up to 5 keyposes per turn. I played the agent on 10 stationary tasks, one episode each at seed 0, and succeeded on 6.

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
- **h4, coffee:** the mug's body origin must be within 4 cm, horizontally, of a hidden site under the spout. Coffee pouring into the mug isn't enough. My placement left it at about 3.9 cm. My corrective push then aimed at where the site was in h1's kitchen, about 3 cm away from this one.

The episodes are not independent. My context carried over between them, and in h4 that memory hurt. I also debugged the interface on two other tasks before the runs: TurnOnToaster at seed 5, and PickPlaceCounterToStove at seed 7. This is a prototype, not an evaluation: n = 1 per task, and the depth is exact.

## Contract changes for the morning

1. **A joint-space move, e.g. `Manipulator.move_home() -> Motion`.** I stopped following the contract here: `RoboCasaManipulator.move_home()` exists outside it, and the agent's `{"home": true}` keypose uses it.
   - **Why:** `move_to` moves in a straight line in Cartesian space. Once the controller has turned the wrist against its joint limits, no straight-line move leads out, and every later move stalls 20 to 30 cm off.
   - **Shown:** the joint-space move recovered the arm in both cases where `move_to` could not. The agent never needed it in the ten episodes.
2. **Say what an unreachable goal does.** `move_to` now stalls somewhere short, which the caller cannot tell apart from contact. `path_find` already raises `ValueError` for a goal it cannot reach, and `move_to` could do the same.
   - **Why it matters here:** across the ten episodes, 39 of 126 keyposes stalled, 28 of them more than 1 cm short. Some were contact, and others were just out of reach.
   - **Workaround:** the system prompt carries a measured reach map instead.
3. **Optional: `step()` without images.** Each `step()` renders and ships all three cameras, about 5 MB per 1/30 s at 512 px, though the agent looks only once per call. Simulation still ran at about real time, so this is speed only.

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
  A keypose is cut short 2.5 s after its planned duration. The episode stops at success, or at twice the time limit.
- **Frame:** every number is in the robot frame. The origin is on the floor below the arm, x points forward and z up, and counters are near z = 0.92.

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

From the repository root, with the `draft2motion-robocasa365` image built:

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
- `summary.json` and `episode.json`.
- `video/TASK_seedN_success.mp4` or `video/TASK_seedN_failure.mp4`: the episode from behind the robot and from its hand.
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
| `daemon.py` | One episode: starts a `RoboCasaServer`, and answers tool calls on a Unix socket |
| `agent.py` | One tool call, the agent's only way to act |
| `episode.py` | The tools, on the contract's `RobotSimulator` |
| `geometry.py` | Projection, back-projection, normals, and the `point` / `close_axis` / `twist` orientations |
| `overlay.py` | The grid, triad, TCP marks and rulers |
| `replay.py` | Repeats a finished run's logged actions, to record every frame and camera pose |
| `explain.py` | Draws the explained video from that recording |
| `SYSTEM_PROMPT.md` | What the agent is told |
| `start.sh` | Starts a daemon in the background |
