"""
Checks that need the simulator's hidden state, so they run in the container, without a client:
navigate: drives to the target of NavigateKitchen, and expects the benchmark to call it a success.
lift: grasps the object of PickPlaceCounterToCabinet from above, and expects it to rise with the gripper.
rays: compares depth images with exact ray casts through the reported intrinsics and pose.
    Expects 2 mm, since antialiasing takes the depth 3/8 pixel below and 1/8 pixel left of the pixel's center.
speed: times physics and rendering.
sweep: resets and steps every task of one shard.
"""

import argparse
import resource
import sys
import time
import traceback
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from simulation import Simulation, benchmark_tasks


def run(simulation: Simulation, reply: dict, timeout: float) -> str:
    """RobotSimulator.run() for one motion. Without images, which nothing here looks at."""
    motion = simulation._motions[reply["motion"]]
    deadline = simulation._steps * 0.002 + timeout
    while motion.status == "RUNNING" and simulation._steps * 0.002 < deadline:
        simulation.advance_frame()
    simulation.end_motion(reply["motion"])
    return motion.status


def save(simulation: Simulation, path: Path) -> None:
    views = [camera["color"] for camera in simulation.observe()["cameras"].values()]
    cv2.imwrite(str(path), np.hstack(views))


def path_find_near(simulation: Simulation, goal: list[float]) -> dict:
    """The benchmark's own target can overlap furniture, and it accepts 0.2 m around it."""
    for distance in (0.0, 0.05, 0.1, 0.15):
        for angle in np.arange(8) * np.pi / 4:
            x, y = goal[0] + distance * np.cos(angle), goal[1] + distance * np.sin(angle)
            try:
                return simulation.path_find([float(x), float(y), goal[2]])
            except ValueError as error:
                print(f"{distance} m off, {np.degrees(angle):.0f} deg: {error}")
    raise ValueError("No free pose near the goal.")


def navigate(simulation: Simulation, seed: int, out: Path) -> bool:
    print(simulation.reset(seed)["instruction"])
    env = simulation._env
    save(simulation, out / f"navigate_{seed}_start.png")
    begun = time.perf_counter()
    goal = [*map(float, env.target_pos[:2]), float(env.target_ori[2])]
    start = simulation._chassis.planar_pose
    reply = path_find_near(simulation, goal)
    path = simulation._chassis.motion._path
    print(
        f"start {start.round(2)}, goal {np.round(goal, 2)}, {len(path)} poses, planned in {time.perf_counter() - begun:.2f} s"
    )
    status = run(simulation, reply, 60.0)
    save(simulation, out / f"navigate_{seed}_end.png")
    success = simulation.observe()["success_time"]
    print(f"seed {seed}: {status} at {simulation._chassis.planar_pose.round(2)}, success_time {success}")
    return status == "DONE" and success is not None


def lift(simulation: Simulation, seed: int, out: Path) -> bool:
    print(simulation.reset(seed)["instruction"])
    data, body = simulation._env.sim.data._data, simulation._env.obj_body_id["obj"]

    def target(height: float) -> np.ndarray:
        """Above the object, pointing down, with the fingers closing along the robot's y. In the robot's frame."""
        position = np.linalg.inv(simulation._chassis.pose) @ np.append(data.xpos[body], 1.0)
        pose = np.array([[0, 1.0, 0, 0], [1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 0, 0, 1.0]])
        pose[:3, 3] = position[:3] + [0, 0, height]
        return pose

    print("object relative to robot", target(0.0)[:3, 3].round(3))
    begun = data.xpos[body, 2]
    results = [run(simulation, simulation.move_gripper(0.08), 5.0)]
    for height in (0.15, 0.0):
        results.append(run(simulation, simulation.move_arm(target(height)), 10.0))
    save(simulation, out / f"lift_{seed}_grasp.png")
    results.append(run(simulation, simulation.move_gripper(0.0), 5.0))
    raised = simulation._arm.pose
    raised[:3, 3] += [-0.1, 0.0, 0.1]
    results.append(run(simulation, simulation.move_arm(raised), 10.0))
    save(simulation, out / f"lift_{seed}_end.png")
    rise = data.xpos[body, 2] - begun
    print(f"seed {seed}: open, above, down, close, up = {results}; the object rose {rise:.3f} m")
    return results[3] == "STALLED" and rise > 0.05


def rays(simulation: Simulation, seed: int, out: Path) -> bool:
    simulation.reset(seed)
    model, data = simulation._env.sim.model._model, simulation._env.sim.data._data
    groups = np.array([0, 1, 0, 0, 0, 0], np.uint8)
    passed = True
    for name, camera in simulation.observe()["cameras"].items():
        size, focal, center = len(camera["depth"]), camera["intrinsics"][0, 0], camera["intrinsics"][0, 2]
        pose = simulation._chassis.pose @ camera["pose"]
        errors = []
        for row, column in np.random.default_rng(0).integers(0, size, (3000, 2)):
            direction = pose[:3, :3] @ np.array([1.0, -(column - center) / focal, -(row - center) / focal])
            distance = mujoco.mj_ray(model, data, pose[:3, 3], direction, groups, 1, -1, np.zeros(1, np.int32))
            if distance > 0 and camera["depth"][row, column] > 0:
                errors.append(abs(distance - camera["depth"][row, column]))
        quantiles = np.quantile(errors, [0.5, 0.9]) * 1000
        print(f"{name}: {len(errors)} rays, depth error median {quantiles[0]:.2f} mm, 90% below {quantiles[1]:.2f} mm")
        passed &= len(errors) > 1500 and quantiles[0] < 2.0
    return passed


def speed(simulation: Simulation, seed: int, out: Path) -> bool:
    begun = time.perf_counter()
    simulation.reset(seed)
    print(f"reset {time.perf_counter() - begun:.1f} s")
    simulation.step()
    for name, action, count in (("physics", simulation.advance_frame, 60), ("render", simulation.observe, 30)):
        begun, cpu = time.perf_counter(), time.process_time()
        for _ in range(count):
            action()
        wall, cpu = time.perf_counter() - begun, time.process_time() - cpu
        print(f"{name}: {wall / count * 1000:.1f} ms wall, {cpu / count * 1000:.1f} ms CPU per frame")
    return True


def sweep(shard: int, shards: int) -> bool:
    failures = []
    for entry in benchmark_tasks()[shard::shards]:
        begun = time.perf_counter()
        try:
            simulation = Simulation(entry["name"], "pretrain", 256)
            instruction = simulation.reset(0)["instruction"]
            reset_time = time.perf_counter() - begun
            for _ in range(5):
                observation = simulation.step()
            state = f"time {observation['time']:.3f}, success {observation['success_time']}"
            print(
                f"ok {entry['name']} ({entry['time_limit']} s), reset {reset_time:.1f} s, {state}: {instruction}",
                flush=True,
            )
            simulation.close()
        except Exception:
            traceback.print_exc()
            print(f"FAIL {entry['name']}", flush=True)
            failures.append(entry["name"])
    print(f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB, failures: {failures}")
    return not failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=("navigate", "lift", "rays", "speed", "sweep"))
    parser.add_argument("--seed", type=int, default=0, help="for sweep: the shard")
    parser.add_argument("--shards", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("/out"))
    options = parser.parse_args()
    if options.check == "sweep":
        sys.exit(not sweep(options.seed, options.shards))
    task = "NavigateKitchen" if options.check == "navigate" else "PickPlaceCounterToCabinet"
    check = {"navigate": navigate, "lift": lift, "rays": rays, "speed": speed}[options.check]
    passed = check(Simulation(task, "pretrain", 256), options.seed, options.out)
    print(
        f"{'ok' if passed else 'FAIL'}, peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB"
    )
    sys.exit(not passed)


if __name__ == "__main__":
    main()
