# Overlay prototype: an LLM as a SOLVE-style keypose agent in LIBERO

Dec 14, 2026 · Yiran Liu

## TL;DR

Acting as the VLM myself in a SOLVE-style keypose loop, I completed 6 of 6 simple LIBERO-90 tasks. Five were non-pick-and-place (two drawers, a microwave door, two stove knobs) and one was a bowl-on-plate pick-and-place. Each took 3–4 tool calls and 18–37 s of model time, excluding simulator time. This is a prototype, not an eval: n = 1 per task, my context carried over between episodes, and depth is noise-free.

- **Orientation frame overlay:** useful once, on the first turn, to read which image direction is +X/+Y/+Z. After that I took every metric target from `query_points`, never from the overlay.
- **10 cm scale grid:** I used it as a sanity check on queried coordinates and as an outline of object footprints (the grid is hidden under objects). The TCP drop line with its `z=` label helped more than the grid itself.
- **4D rotation `[pointing, rotate_wrist]`:** easy to write for top-down and horizontal grasps. It has two traps for a model: the wrist-0 reference silently switches when the pointing direction is horizontal, and the 180° finger symmetry makes `wrist` unusable for twisting objects. Suggested fix: a closing-axis vector instead of an angle, plus a relative `twist` field.

## Setup: SOLVE's interface plus a calibrated depth camera and overlays

The paper is [SOLVE (arXiv 2611.34750)](https://arxiv.org/html/2611.34750v1): a multimodal LLM emits one tool call per turn. `move_eef` takes up to 5 absolute 6-DoF keyposes, which a planner executes; `query_points` turns chosen pixels into world points. SOLVE uses RGB only (epipolar matching with a Depth Anything 3 fallback) and pitch/roll/yaw orientation. No code was released, so everything below is my own implementation.

| Component | SOLVE (paper) | This prototype |
| --- | --- | --- |
| Agent | GPT-6 Astra / 6.1 Sol via API | Me (Claude) calling a CLI from the shell; one tool call per turn |
| Keypose tool | ≤5 absolute keyposes, pitch/roll/yaw, gripper acts after arrival | Same cap and semantics; orientation as `point` (approach vector) + `wrist` (deg) |
| Executor | Motion planner, segments ≤5 cm / 20° | Closed-loop P-controller on robosuite OSC\_POSE deltas; stops on reaching 4 mm and 3°, or after 15 steps without progress (contact) |
| 3D queries | Triangulation + DA3, tagged by source | Simulated depth camera with known intrinsics and mounting; noise-free back-projection |
| Table pose | Known table plane | `solvePnP` on a virtual 10 cm square marker (0.5 px noise): table height 0.8988 m against 0.900 m true; RANSAC on depth gives 0.9011 m |
| Visual prompt | Raw camera images | Overlay: task-frame triad, 10 cm grid, TCP drop line, pixel rulers, query marks |
| Notes / guides | Self-evolved experience | None |

The task frame has the robot base's axes and its origin on the table surface, at the point under the image centre rounded to 5 cm, so z is height above the table. The simulator runs as a daemon. Time inside it (stepping, rendering, drawing, video encoding) counts as sim time; the gaps between my calls count as model time. LIBERO runs natively with OSMesa CPU rendering, at about 5 env steps/s with three 512 px video streams.

## What the VLM sees each turn

Each turn returns one 1030×512 image and four lines of text state. The left half is the calibrated front camera with the overlay; the right half is the wrist camera, marked with the TCP and the finger closing axis.

- **Frame triad** at the origin `0`: red +X, green +Y, blue +Z, each 10 cm.
- **10 cm grid** on the table, labelled `x=…` on the right edge and `y=…` on the near edge. It is drawn only where depth matches the table plane within 8 mm, so objects cut holes in it.
- **TCP marker** (magenta ring) with a drop line to its table footprint and a `TCP z=0.27` label; cyan = pointing direction, yellow = closing axis.
- **Pixel rulers** every 32 px on the top and left borders, so the model can name pixels for `query_points`. Queried points stay on screen as `q0, q1, …`.
- **Text state:** TCP position in the task frame, `[pointing, wrist]`, finger opening in mm, env steps used, success flag.

The figures below show the three camera streams for one frame, a full turn as the VLM sees it, and the overlay-off ablation.

![Raw RGB, simulated depth and overlay views of one frame](images/fig1_streams.png)

*Figure 1. One frame of the bowl-on-plate task: (a) raw RGB, (b) simulated depth camera, (c) RGB with the overlay.*

![A full turn as the VLM sees it: overlay view with queried points, plus annotated wrist view](images/fig2_observation.png)

*Figure 2. The full observation for one turn (close the microwave, after querying 7 door and body pixels `q0`–`q6`). Left: front camera with overlay. Right: wrist camera with the TCP and closing axis.*

![Overlay-off ablation view next to the full overlay in a similar stove scene](images/fig3_ablation.png)

*Figure 3. Ablation view (pixel rulers only) next to the full overlay in a similar stove scene.*

## Results: 6/6 solved in 3–4 calls, 18–37 s of model time each

Model time is the wall time from the first call to success, minus time inside the simulator. It includes my reasoning, output tokens and the tool round-trips: one shell call plus one image read per turn. I can't measure my own token rate from here, so the \~100 tok/s figure is unverified.

| Task (LIBERO-90) | Kind | Overlay | Success | Calls | Keyposes | Env steps | Model time (s) | Sim time (s) | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Close the top drawer (scene 10) | push | full | yes | 3 | 3 | 135 | 17.8 | 19.8 | 37.6 |
| Close the microwave (scene 6) | push along arc | full | yes | 3 | 5 | 139 | 37.2 | 17.3 | 54.5 |
| Turn on the stove (scene 3) | knob twist | full | yes, 2nd direction | 4 | 6 | 225 | 24.9 | 46.6 | 71.5 |
| Put the black bowl on the plate (scene 1) | pick and place | full | yes | 3 | 5 | 183 | 19.2 | 25.6 | 44.8 |
| Open the top drawer (scene 2) | grasp + pull | full | yes | 3 | 4 | 175 | 18.8 | 26.8 | 45.6 |
| Turn off the stove (scene 8) | knob twist | none (ablation) | yes, after extra twist | 4 | 5 | 127 | 21.7 | 20.6 | 42.3 |

Calls count the opening `observe`. Every episode followed the same pattern: observe, query 4–7 pixels, then one move of 3–5 keyposes. SOLVE's real-robot runs average 21.9 calls and 6.6 min per episode at a median of 11.7 s per call, on much harder tasks, so the numbers are not comparable. Two tasks needed a correction turn. Turning the stove on, the first twist direction hit the knob's end stop. Turning it off, the burner went dark before the success check fired.

## Findings on the three design questions

These are first-person observations from 6 episodes, not measured effects. The no-overlay ablation also succeeded, but by then I already knew the axis directions from five earlier episodes with this camera, so it can't isolate the overlay's value.

### Orientation frame: decisive on turn one, then redundant

The triad answers the one question that pixels and numbers alone don't: which image direction is +Y. For the drawer, "push it closed" became "move toward −Y" only after reading the green arrow. Once known, I chose every target from queried coordinates.

Inference: the value is highest for a fresh model and for cameras whose pose changes between episodes. For a fixed camera, a one-line text description may do as well. Testing that needs fresh-context runs.

### Scale grid: a check and a footprint map, not a ruler

I never read a target position off the grid; `query_points` with noise-free depth is strictly better. The grid helped in two ways. It confirmed queried values at a glance: the microwave door read x ≈ 0.03, and it sits on the x = 0 line. And its gaps outline object footprints on the table.

The grid's weaknesses: perspective squeezes the far 10 cm cells to about 15 px, and labels collide at the far edge. The TCP drop line and `z=` label gave the clearest height cue. Height is exactly what a single RGB view hides, so it is the overlay element I'd keep first.

Open question: with noisy or missing depth (SOLVE's setting), the grid plus the known table plane may matter more. That needs experiments.

### 4D rotation: good for poses, wrong for twisting

`point [0,0,-1], wrist 0` and `point [0,-1,0], wrist 90` were quick to write, and every grasp succeeded first try. Two problems came up:

1. **The reference axis switches.** Wrist 0 means "close along +Y", but that is undefined when pointing along ±Y, so it falls back to +X. For the horizontal drawer grasp I had to work out the cross product to know that `wrist 90` closes vertically.
2. **The 180° symmetry breaks twisting.** The executor treats `wrist` and `wrist ± 180` as the same pose and takes the shorter rotation. On the knob, asking for −60 from +32 would have rotated +88°, the wrong way. I had to pick −40 to stay on the intended side.

Suggestion: specify the closing axis as a vector (`point` + `close_axis`, 6 numbers, no angle convention). Vectors are what I actually reasoned in for the knob ridge and the handle bar. Add a relative `twist_deg` with an explicit sign for rotating grasped objects. SOLVE's pitch/roll/yaw avoids the symmetry trap if its executor never folds 180°, but the model must compose three angles in its head; I did not test it here.

## Update 2: RealSense-like camera noise

The first batch used perfect depth and perfect calibration. The daemon now takes `--noise none|nominal|pessimistic`. The agent sees only the *believed* camera (true camera + sampled errors) and the corrupted depth. Ground-truth errors are logged to `queries_gt.jsonl`, which the agent never sees.

| Error source | Model | nominal | pessimistic | Basis |
| --- | --- | --- | --- | --- |
| Per-pixel depth noise | RMS = Z²·s / (f·B), f = 447 px (D435 @ 848 px), B = 50 mm, spatially correlated (σ = 1.5 px blur) | s = 0.08 px (≈ 2.6 mm @ 0.85 m) | s = 0.15 px (≈ 5 mm) | Intel's tuning whitepaper formula; 0.08 is a well-tuned unit, > 0.2 means recalibrate |
| Depth scale bias (per episode) | multiply all depth by 1 + ε | ε \~ N(0, 0.7%), clipped ±2% | N(0, 1.5%), clipped ±3% | D435 datasheet: Z-accuracy ±2% within 2 m |
| Hand-eye extrinsic | random translation + rotation of the camera pose | 3 mm, 0.4° (1σ/axis) | 8 mm, 1.0° | Published hand-eye results are \~1 mm / 0.3° in good conditions; I doubled to tripled them for an ordinary lab setup |
| Intrinsics | focal-length and principal-point error | 0.3%, 1 px | 1%, 3 px | Factory calibration drift (assumption) |
| Artifacts | stereo occlusion shadows on the left of near objects, flying pixels at depth edges, random dropout (invalid = 0) | 0.5% dropout | 2% dropout | Typical D4xx behavior; datasheet fill rate ≥ 99% |

**Measured `query_points` error** (400 random scene pixels per episode, 5×5 median patch, against ground truth):

- **nominal:** median **5–15 mm**, p90 **18–41 mm** across 4 episodes.
- **pessimistic:** median **32 mm**, p90 **89 mm** (1 episode).
- The error is mostly a **smooth common-mode bias** (scale × extrinsic), e.g. +17 mm in z and +9 mm in x for the whole scene, not random speckle. The long tail (max \~1 m) is edge pixels, where the 5×5 median lands on the background.

So your 1–5 cm estimate holds: about 1–1.5 cm typical at nominal, about 3 cm at pessimistic, with 4–9 cm tails. Note that the "none" level is not perfectly clean either: it keeps 0.5 px corner noise in solvePnP, which gave a 6 mm table-height error in the kitchen scene where the camera is 1.6 m up.

![Bowl-on-plate scene: RGB, ideal depth, nominal and pessimistic simulated RealSense depth](images/fig4_depth_noise.png)

*Figure 4. One scene at the three noise levels (libero\_90 #9). Black pixels are invalid depth: stereo shadows to the left of the bowl, the drawer handles and the robot, plus dropout. The panel titles give |error| along the ray, which includes the per-episode scale bias.*

**Overlay caveat:** the grid, triad and TCP marker are drawn with the same believed calibration as `query_points`. They agree with the queries and are wrong together, so the overlay cannot reveal calibration error by itself (Figure 5).

![Overlay with queried points under nominal and pessimistic noise](images/fig5_overlay_noise.png)

*Figure 5. What the agent saw at nominal (left) and pessimistic (right) noise. The grid and the query crosses are mutually consistent but carry the same 1.5–3 cm bias. The task-frame origin also jumped 5 cm, because it is rounded from a biased table point.*

## Update 2: harder tasks, first attempts

This is the same setup, with nominal noise unless noted, scored against LIBERO's own per-suite step budgets (libero\_90: 400, libero\_10: 520). It is the same caveat as before: one attempt each, by me, with memory of earlier runs.

| Task (suite #) | Noise | Query err. median / p90 | Success in budget? | Steps | Calls | Model s | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| h1 put the wine bottle on the wine rack (90 #27) | nominal | 5 / 18 mm | **No** | 456 / 400 | 5 | 61 | Failed |
| h2 stack right bowl on left bowl, place in tray (90 #64) | nominal | 12 / 33 mm | **No** | 764 / 400 | 9 | 153 | Succeeded after recovery, \~2× budget |
| h3 mug into microwave and close it (10 #9) | nominal | 15 / 41 mm | **No** | 702 / 520 | 9 | 174 | Failed (mug tipped over outside) |
| h3c same plan replayed, noise off, bias removed | none | 0 | No | 437 / 520 | 3 | – | Same jam at the microwave |
| n1 black bowl on plate (90 #9) | nominal | 15 / 41 mm | Yes | 167 / 400 | 3 | 10 | Succeeded |
| n2 black bowl on plate (90 #9) | pessimistic | 32 / 89 mm | Yes | 166 / 400 | 3 | 9 | Succeeded |

**The first-attempt failures, and what caused them:**

1. **h1 wine rack: planning without measuring.** A "look" move asking the gripper to point back toward the robot (\[-1, 0, -0.3\]) contorted the arm and stalled for 129 steps. Then I descended top-down onto the bottle without ever querying its height, so the palm hit the cork and the grasp came up empty. The rest of my 5-keypose sequence ran blind. Only after that did the wrist view show that the rack holds bottles *lying down* in notched planks, which the agent view never made clear. Noise played no part: the query error here was the lowest of the batch.
2. **h2 nested bowls: a wrong physical assumption.** After stacking, I pinched the rim region expecting to hold both walls. Only the top bowl came up (Figure 6, right). Recovery needed three more transports: park the top bowl, move the bottom bowl to the tray, restack. That finished at 764 steps against a budget of 400.
3. **h3 microwave: the door’s window mistaken for the opening.** Corrected on Dec 24 after replaying the run: the real opening faces sideways (−Y). I took the glass window in the open door for the opening, so the hand and mug only ever touched the door. To keep the hand below what I took for the top frame, I used a tilted rim grasp (point \[-1, 0, -1\], wrist 90).
   - The arm couldn't reach 45° at x = 0.29 and settled at about 33°.
   - The hand pushed the mug into the door and stalled there. My original explanation, that the hand was too tall for the opening, was wrong.
   - A flatter retry (\[-1, 0, -0.5\]) jammed again, and the mug tipped over.
   - **The counterfactual (h3c)** replays the same plan with noise off and shifted by the measured bias (−8 mm in x, −11 mm in z in task coordinates). The gripper jams at the same place, even holding no mug. So the cause is the misread scene, not the noise.

![h3: microwave insertion stalls at the front frame](images/fig6a_microwave.png)

![h3c noise-free replay jams at the same place; h2 only the top bowl lifted](images/fig6b_replay_and_bowls.png)

*Figure 6. Top: h3, the turn where the insertion stalled. Bottom left: the noise-free, bias-corrected replay jams at the same place, so noise is not the cause. The title inside the h3 image predates the correction: the “front frame” it names is the door. Bottom right: h2, where the wrist view shows only the top bowl between the fingers.*

**Noise alone did not break the easy task.** Bowl-on-plate succeeded at both noise levels in 3 calls. The margin was thinner than it looks, though. I pinch rims "2 cm below the measured rim". Ground truth shows the rim was measured 1.6 cm too high at nominal and 2.3–3.2 cm too high at pessimistic, so the fingertips actually closed 0.4 cm below the rim (nominal) and roughly *at* the rim (pessimistic). The pessimistic grasp held at a 4.7 mm finger opening, which is close to an empty grasp. Placement tolerated the error because a plate is about 20 cm across and bowl and plate share the same bias.

### Replayed runs (added Dec 24)

These rows re-render four recorded runs from a clearer angle. They are not what the VLM saw. The code is in [`prototype/keypose_agent/replay/`](../../prototype/keypose_agent/replay/).

**h3 microwave.** The VLM aims at the door's window (red) instead of the real opening (green), then pushes the mug into the door.

![h3 microwave run in four frames](figures/microwave.png)

**h2 stacked bowls.** The fingers hold only the top bowl. The run recovers, but finishes over the step budget.

![h2 stacked bowls run in four frames](figures/stacked_bowls.png)

**h1 wine rack.** The hand lands on top of the bottle and lifts nothing.

![h1 wine rack run in four frames](figures/wine_rack.png)

**n1 bowl on plate.** The task succeeds in one plan.

![n1 bowl on plate run in four frames](figures/bowl_on_plate.png)

## Update 2: implications for the overlay design

- **The failures were reasoning about 3D geometry, not perception noise.** None of the three first-attempt failures is explained by 1–5 cm of noise. Each came from an untested assumption: a bottle's height, that nested bowls lift together, and that the door’s window was the microwave opening. The pattern SOLVE's prompt pushes (measure before contact, verify before carrying) would have caught h1. I broke that rule myself.
- **Proposed overlay: a "ghost gripper" preview.** Project the hand's collision box at each proposed keypose into the image before executing, and flag intersections with the depth map. In h3 it might have flagged the contact with the door, but not the misread opening. The 4D `[point, wrist]` numbers hide which way the 20 cm-wide hand body extends. This is the same complaint as Update 1's `close_axis` suggestion.
- **The noise is mostly common-mode, so measure differences.** Errors between nearby objects largely cancel, which is why bowl-on-plate placement survived 3 cm of bias. Errors between an object and the gripper don't cancel, because the TCP comes from proprioception, not from the camera. A cheap fix: also query the gripper's own fingertip pixels and move by the *difference* to the target, which cancels most of the extrinsic and scale error. The wrist camera has no hand-eye chain at all, so it suits final alignment.
- **The overlay can't show its own calibration error, except in one place.** Grid, triad and queries come from the same believed calibration. The exception is the projected TCP ring against the gripper's real pixels: their offset *is* the hand-eye residual, and an agent (or a script) could read it every turn.
- **Step budgets are where failures show.** The executor uses about 25 steps per keypose, so a clean 4–5-keypose plan uses about 30–45% of the budget. One wrong assumption with recovery doubles it (h2: 764 / 400).
- **Time:** model time was 61–174 s for the hard episodes against 9–10 s for a repeated easy one. Most of the difference is extra turns spent diagnosing, not a slower turn.

## Limitations, next steps, and the video archive

**Why these numbers overstate a real VLM:**

- **Self as VLM:** I followed the rule of acting only on returned images and text, but nothing enforced it. My context accumulated across episodes, and I debugged the harness in the libero\_goal scene beforehand.
- **Easy setup:** the depth is noise-free and the PnP marker is virtual (projected ground-truth corners plus 0.5 px noise). The tasks are LIBERO-90's simplest, with n = 1 each.
- **UI defects:** the triad is drawn over the arm instead of being occluded by it, and query marks stay pinned to pixels after objects move.

**Next experiments, in order of information per hour:**

1. Run a real API model (fresh context per episode) on these 6 tasks, 5 seeds each, with the overlay on and off.
2. Add depth noise and drop `query_points` for one arm of the ablation to see whether the grid then carries metric information.
3. Replace `wrist` with `close_axis` + `twist_deg` and rerun the knob tasks.

**Video archive** (`overlay_prototype_videos.zip`, 18.6 MB, sent in chat): one folder per task, each with:

- `raw.mp4`: front camera RGB.
- `depth.mp4`: the simulated depth camera, colourised from 0.6 to 2.0 m.
- `overlay.mp4`: RGB + overlay, with the last tool call as a raw JSON string below the frame.
- Supporting files: `obs/*.png` (every image the VLM saw), `log.jsonl` (every call with timestamps), `summary.json` and `calibration.json`.

Code is in `prototype/keypose_agent/`.
