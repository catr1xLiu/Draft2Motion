# RoboCasa365 behind the `RobotSimulator` contract

A working prototype of `RobotSimulationServer` and `RobotSimulator` (`src/draft2motion/types.py`) for RoboCasa365 with its PandaOmron robot. The simulator runs in the `environments/robocasa365` image, and the client on the host talks to it over ZeroMQ.

From a Python REPL in the repository root (`uv run python`):

```python
from prototype.robocasa_sim import RoboCasaServer

server = RoboCasaServer(gpu=True, window=True)
simulator = server.load("OpenDrawer")
instruction, observation = simulator.reset(seed=3)
arm = simulator.manipulators[0]
simulator.run(arm.move_to(pose), arm.gripper.move(0.08))
simulator.close()
server.close()
```

`server.close()`, the end of a `with RoboCasaServer() as server:` block, or leaving Python stops the container. It first closes the open simulator, which finishes its video.

| File | Runs on | Holds |
| --- | --- | --- |
| `client.py` | host | The contract's classes, and the container's lifetime |
| `wire.py` | both | Message format |
| `server.py` | container | Request loop |
| `sensors.py` | host | Camera errors |
| `simulation.py` | container | Clock, cameras, success check |
| `motions.py` | container | `move_to`, `servo`, `move_home`, `move`, `path_find`, `drive` |
| `navigation.py` | container | Collision-free paths for the chassis |
| `__init__.py` | host | `from prototype.robocasa_sim import RoboCasaServer` |

## Watching

`RoboCasaServer(window=True)` shows each episode in MuJoCo's viewer on the host's X display, at real time at most. `RoboCasaServer(video_folder=folder)` writes each episode to an mp4 there, from behind the robot and from its hand. Both can be on at once. Neither changes what the robot observes.

A window needs about 3 GB of GPU memory, since the kitchen's textures load twice, once for the cameras and once for the window. Running out ends the simulator with an X error `BadAlloc`, so open one window at a time.

## Camera errors

`RoboCasaServer(sensors=...)` takes one of three levels, `REALISTIC` by default. The simulator renders with the true cameras, and `CameraObservation` reports what a real robot would believe: a slightly wrong pose, slightly wrong intrinsics, and imperfect depth.

| Error | `REALISTIC` | Changes |
| --- | --- | --- |
| Mount position, per axis | 5 mm | per episode |
| Mount rotation, per axis | 0.7°, or 1.5° with `UNCALIBRATED` | per episode |
| Focal length | 0.3% | per episode |
| Image centre, at 848 px width | 1 px | per episode |
| Depth scale | 1%, at most 2% | per episode |
| Depth noise at 1 m, growing with the distance squared | 5 mm, in bumps about 3 px wide | per frame |
| Missing depth | Beside near objects, at edges, and on shiny, dark or slanted surfaces | mostly fixed, with a flickering rim |

Sizes are standard deviations. `NONE` turns everything off, and is what the contract checks use. The three cameras err independently, and the same seed gives the same errors.

- **Where the values come from:** the mount, depth scale and noise are the project's estimates from using a RealSense D455. The intrinsics come from the LIBERO agent's `nominal` level, which is an assumption. The hole sizes were chosen by eye. None of them was measured on the project's own camera.
- **Missing depth** is 0. It covers about 7 to 26% of a view, most of it in the strip beside a near object that the second imager cannot see.
- **Read a frame's depth before the next `step()`.** It is worked out when first read, about 0.15 s per camera, and reading it later raises `RuntimeError`.
- **`set_mount_error()`** replaces the drawn mount error until the next reset.
- **Not modelled:** lens distortion, motion blur, lighting, and the camera's minimum range. A D455 gives no depth nearer than 0.35 m at 848×480, or 0.52 m at 1280×720 (RealSense D400 datasheet, March 2026, Table 4-12), so on a real hand it would lose an object well before the grasp. This one does not. A D405, made for close range, reaches 0.07 to 0.10 m.

## Choices the contract leaves open

- **Tasks** are by default the 50 target tasks, in `pretrain` kitchens. `RoboCasaServer(task_set="pretrain300")` offers the tasks RoboCasa trains on instead, and `split="target"` its 10 held-out kitchens. The time limit is the registry's horizon at 20 Hz.
- **Clocks**: physics runs at 2 ms. 1/30 s is not a multiple of that, so a frame falls on the nearest step, and 30 frames are exactly 1 s. Fixtures and success are still updated at the benchmark's 20 Hz.
- **Seeds**: one seed gives one scene, in every container. RoboCasa alone does not ensure that: it keeps the parts of a counter in a set, so objects beside a sink could start on either side of it. `simulation.py` keeps them in order.
- **Robot frame**: on the floor below the arm's mount, x forward. `path_find` takes a pose in the kitchen's frame. `drive` takes a velocity along the robot's own axes and holds it.
- **Gripper frame**: robosuite's grip site. z points out of the hand, and the fingers travel along x.
- **Control**: RoboCasa's own controllers and gains, but with absolute goals. A goal is never further ahead than RoboCasa's largest action, 5 cm or 0.5 rad.
- **Torso**: held at its starting height. RoboCasa's controller takes it as a change from where the torso is, so a push on the arm would lower it, and the shoulder cameras with it, for good.
- **Elbow**: stops at -0.5 rad, short of straight. A straight arm is singular, and the operational-space controller could never bend it again, so one move out of reach would stall every later one.
- **Reach**: about 0.3 to 0.75 m from the arm's vertical axis with the hand pointing down, at heights of 0.7 to 1.25 m. A hand pointing forward reaches low only to the side. Measured with `move_to` from the start posture, with contacts off.
- **`passed_time()`**, not in the contract: when the task's check first passed, even after the time limit, where `success_time()` stays None.
- **`move_home()`**, not in the contract: servos every joint back to the start posture. Straight-line `move_to` cannot undo a wrist the controller has turned against its joint limits.
- **Stalled**: an arm rests where it stopped. A gripper keeps squeezing.
- **Chassis friction**: the base ignores commands below 0.25 m/s, so `drive` adds that offset.

## Checks

```bash
uv run python prototype/robocasa_sim/checks/contract.py {episode,arm,camera,chassis,sensors} --gpu --out <folder>
docker run --rm -v $PWD/prototype/robocasa_sim:/workspace:ro -v <folder>:/out --security-opt label=disable \
    draft2motion-robocasa365 python checks/oracle.py {navigate,lift,rays,speed,sweep} --seed 0
```
