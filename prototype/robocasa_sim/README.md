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
| `simulation.py` | container | Clock, cameras, success check |
| `motions.py` | container | `move_to`, `servo`, `move_home`, `move`, `path_find`, `drive` |
| `navigation.py` | container | Collision-free paths for the chassis |
| `__init__.py` | host | `from prototype.robocasa_sim import RoboCasaServer` |

## Watching

`RoboCasaServer(window=True)` shows each episode in MuJoCo's viewer on the host's X display, at real time at most. `RoboCasaServer(video_folder=folder)` writes each episode to an mp4 there, from behind the robot and from its hand. Both can be on at once. Neither changes what the robot observes.

A window needs about 3 GB of GPU memory, since the kitchen's textures load twice, once for the cameras and once for the window. Running out ends the simulator with an X error `BadAlloc`, so open one window at a time.

## Choices the contract leaves open

- **Tasks** are by default the 50 target tasks, in `pretrain` kitchens. `RoboCasaServer(task_set="pretrain300")` offers the tasks RoboCasa trains on instead, and `split="target"` its 10 held-out kitchens. The time limit is the registry's horizon at 20 Hz.
- **Clocks**: physics runs at 2 ms. 1/30 s is not a multiple of that, so a frame falls on the nearest step, and 30 frames are exactly 1 s. Fixtures and success are still updated at the benchmark's 20 Hz.
- **Robot frame**: on the floor below the arm's mount, x forward. `path_find` takes a pose in the kitchen's frame. `drive` takes a velocity along the robot's own axes and holds it.
- **Gripper frame**: robosuite's grip site. z points out of the hand, and the fingers travel along x.
- **Control**: RoboCasa's own controllers and gains, but with absolute goals. A goal is never further ahead than RoboCasa's largest action, 5 cm or 0.5 rad.
- **Torso**: held at its starting height. RoboCasa's controller takes it as a change from where the torso is, so a push on the arm would lower it, and the shoulder cameras with it, for good.
- **Elbow**: stops at -0.5 rad, short of straight. A straight arm is singular, and the operational-space controller could never bend it again, so one move out of reach would stall every later one.
- **Reach**: about 0.3 to 0.75 m from the arm's vertical axis with the hand pointing down, at heights of 0.7 to 1.25 m. A hand pointing forward reaches low only to the side. Measured with `move_to` from the start posture, with contacts off.
- **`move_home()`**, not in the contract: servos every joint back to the start posture. Straight-line `move_to` cannot undo a wrist the controller has turned against its joint limits.
- **Stalled**: an arm rests where it stopped. A gripper keeps squeezing.
- **Chassis friction**: the base ignores commands below 0.25 m/s, so `drive` adds that offset.

## Checks

```bash
uv run python prototype/robocasa_sim/checks/contract.py {episode,arm,camera,chassis} --gpu --out <folder>
docker run --rm -v $PWD/prototype/robocasa_sim:/workspace:ro -v <folder>:/out --security-opt label=disable \
    draft2motion-robocasa365 python checks/oracle.py {navigate,lift,rays,speed,sweep} --seed 0
```
