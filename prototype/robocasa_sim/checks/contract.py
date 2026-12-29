"""
Host-side checks of the contract, one group per process: python checks/contract.py {episode,arm,camera,chassis,sensors} [--task NAME] [--seed N]
Prints what it measured, and fails on the first broken expectation.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[3]))
from prototype.robocasa_sim import NONE, REALISTIC, RoboCasaServer, RoboCasaSimulator

from draft2motion.spatial import Pose, Twist, displacement, net_pose, relative_pose, yaw_pitch_roll
from draft2motion.types import CameraObservation, MotionStatus, RobotObservation

TORSO_QPOS = 3  # index in qpos of the lift between the base and the arm, after the base's three joints


def expect(condition: bool, message: str) -> None:
    print(("ok    " if condition else "FAIL  ") + message, flush=True)
    if not condition:
        raise SystemExit(1)


def save_images(observation: RobotObservation, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for camera in observation.camera_observations.values():
        depth = cv2.applyColorMap(np.uint8(np.clip(camera.depth / 3.0, 0, 1) * 255), cv2.COLORMAP_TURBO)
        rows.append(np.vstack([camera.color, depth]))
    cv2.imwrite(str(folder / f"{name}.png"), np.hstack(rows))


def check_episode(server: RoboCasaServer, simulator: RoboCasaSimulator, seed: int, out: Path) -> None:
    try:
        server.load(simulator.task)
        expect(False, "a second load() raises RuntimeError")
    except RuntimeError as error:
        expect("open" in str(error), f"a second load() raises RuntimeError: {error}")
    first = simulator.get_observation()
    instruction, _ = simulator.reset(seed + 1)
    other_seed = simulator.get_observation()
    print("      seed + 1:", instruction)
    _, again = simulator.reset(seed)
    expect(np.array_equal(first.other["qpos"], again.other["qpos"]), "the same seed gives the same start, bit for bit")
    for name, camera in first.camera_observations.items():
        expect(
            np.array_equal(camera.color, again.camera_observations[name].color),
            f"the same seed renders the same {name}",
        )
    same = first.other["qpos"].shape == other_seed.other["qpos"].shape
    expect(
        not (same and np.allclose(first.other["qpos"], other_seed.other["qpos"])), "another seed gives another start"
    )
    expect(simulator.sim_time() == 0.0 and simulator.sim_cpu_time() == 0.0, "clocks start at 0")
    started = time.perf_counter()
    for _ in range(30):
        simulator.step()
    wall = time.perf_counter() - started
    expect(abs(simulator.sim_time() - 1.0) < 1e-9, f"30 steps take {simulator.sim_time():.4f} s of simulated time")
    print(f"      30 steps: {wall:.2f} s wall, {simulator.sim_cpu_time():.2f} s CPU")
    expect(simulator.success_time() is None and simulator.passed_time() is None, "an idle robot does not succeed")
    simulator.close()
    server.load(simulator.task).close()
    expect(True, "close() lets the server load again")


def check_arm(server: RoboCasaServer, simulator: RoboCasaSimulator, seed: int, out: Path) -> None:
    arm = simulator.manipulators[0]
    home = arm.current_pose
    torso = simulator.get_observation().other["qpos"][TORSO_QPOS]
    print("      gripper pose relative to robot:", home.translation.round(3), "\n", home.rotation.round(2))
    targets = {
        "back 10 cm": Pose(home.translation + [-0.10, 0, 0], home.rotation),
        "up 10 cm, left 10 cm": Pose(home.translation + [-0.10, 0.1, 0.1], home.rotation),
        "yaw 40 degrees": Pose(home.translation + [-0.10, 0, 0.1], yaw_pitch_roll(0.7, 0, 0) @ home.rotation),
        "home": home,
    }
    for name, target in targets.items():
        begun = simulator.sim_time()
        status = simulator.run(arm.move_to(target))
        error = displacement(arm.current_pose, target)
        text = f"{np.linalg.norm(error.linear) * 1000:.1f} mm, {np.degrees(np.linalg.norm(error.angular)):.2f} deg"
        expect(
            status == MotionStatus.DONE,
            f"move_to {name}: {status.name}, {simulator.sim_time() - begun:.2f} s, off by {text}",
        )

    chassis = simulator.chassis.current_pose
    for position in (0.08, 0.03, 0.0, 0.08):
        status = simulator.run(arm.gripper.move(position))
        reached = arm.gripper.current_position
        expect(
            status == MotionStatus.DONE and abs(reached - position) < 0.003,
            f"gripper to {position} m reaches {reached:.4f} m",
        )

    first = arm.move_to(targets["back 10 cm"])
    simulator.step()
    second = arm.move_to(home)
    expect(first.status == MotionStatus.INTERRUPTED, "a new motion interrupts the one before")
    second.end()
    second.end()
    expect(second.status == MotionStatus.INTERRUPTED, "end() interrupts")
    status = simulator.run(arm.move_to(targets["back 10 cm"]), timeout=0.2)
    expect(status == MotionStatus.INTERRUPTED, "run() interrupts at its timeout")
    before = arm.current_pose
    for _ in range(15):
        simulator.step()
    drift = np.linalg.norm(arm.current_pose.translation - before.translation)
    expect(bool(drift < 0.03), f"an interrupted arm comes to rest within {drift * 1000:.1f} mm")

    for step in range(45):
        offset = 0.05 * np.sin(2 * np.pi * step / 45)
        arm.servo(Pose(targets["back 10 cm"].translation + [0, offset, 0], home.rotation))
        simulator.step()
    lag = np.linalg.norm(arm.current_pose.translation - targets["back 10 cm"].translation)
    expect(bool(lag < 0.04), f"servo() follows a 5 cm, 1.5 s sine, {lag * 1000:.1f} mm behind at its end")
    shift = np.linalg.norm(simulator.chassis.current_pose.translation - chassis.translation)
    expect(bool(shift < 0.01), f"the chassis moved {shift * 1000:.1f} mm meanwhile")
    status = simulator.run(arm.move_to(Pose(np.array([2.5, 0.0, 1.0]), home.rotation)), timeout=20.0)
    expect(status == MotionStatus.STALLED, f"move_to out of reach: {status.name}")
    status = simulator.run(arm.move_home(), timeout=20.0)
    back = np.linalg.norm(arm.current_pose.translation - home.translation)
    expect(
        status == MotionStatus.DONE and back < 0.01,
        f"move_home then: {status.name}, {back * 1000:.1f} mm from the start",
    )
    status = simulator.run(arm.move_to(targets["back 10 cm"]))
    expect(status == MotionStatus.DONE, f"move_to back 10 cm after move_home: {status.name}")
    sink = abs(simulator.get_observation().other["qpos"][TORSO_QPOS] - torso)
    expect(bool(sink < 0.002), f"the torso held its height, within {sink * 1000:.1f} mm")
    save_images(simulator.get_observation(), out, "arm")


def project(camera: CameraObservation, point: np.ndarray) -> tuple[np.ndarray, float]:
    """Pixel (column, row) and depth in m of a point in the robot's frame."""
    forward, left, up = camera.pose.rotation.T @ (point - camera.pose.translation)
    homogeneous = camera.intrinsics @ np.array([-left, -up, forward])
    return homogeneous[:2] / homogeneous[2], float(forward)


def check_camera(server: RoboCasaServer, simulator: RoboCasaSimulator, seed: int, out: Path) -> None:
    arm = simulator.manipulators[0]
    home = arm.current_pose
    simulator.run(arm.move_to(Pose(home.translation + [-0.05, 0, 0.1], home.rotation)))
    observation = simulator.get_observation()
    save_images(observation, out, "camera")
    marked = {name: camera.color.copy() for name, camera in observation.camera_observations.items()}
    for name, camera in observation.camera_observations.items():
        pixel, depth = project(camera, observation.manipulator_poses[0].translation)
        cv2.drawMarker(marked[name], tuple(int(round(value)) for value in pixel), (0, 0, 255), cv2.MARKER_CROSS, 12, 1)
        print(
            f"      {name}: gripper point at pixel {pixel.round(1)}, {depth:.3f} m away; depth {camera.depth[camera.depth > 0].min():.2f} to {camera.depth.max():.2f} m"
        )
    cv2.imwrite(str(out / "camera_projection.png"), np.hstack(list(marked.values())))

    camera = simulator.cameras[0]
    nominal = camera.current_observation
    camera.set_mount_error(Pose(np.array([0.0, 0.05, 0.0]), np.eye(3)))
    shifted = camera.current_observation
    expect(
        np.allclose(shifted.pose.translation, nominal.pose.translation), "a mount error leaves the reported pose alone"
    )
    expect(bool(np.abs(shifted.color.astype(int) - nominal.color).mean() > 2), "a mount error changes the image")
    camera.set_mount_error(Pose(np.zeros(3), np.eye(3)))
    expect(np.array_equal(camera.current_observation.color, nominal.color), "a zero error restores the image")


def check_chassis(server: RoboCasaServer, simulator: RoboCasaSimulator, seed: int, out: Path) -> None:
    chassis, arm = simulator.chassis, simulator.manipulators[0]
    start, gripper = chassis.current_pose, arm.current_pose
    for name, velocity in {
        "slow backward": Twist(np.array([-0.1, 0.0, 0.0]), np.zeros(3)),
        "backward": Twist(np.array([-0.4, 0.0, 0.0]), np.zeros(3)),
        "turn": Twist(np.zeros(3), np.array([0.0, 0.0, 0.4])),
    }.items():
        before = chassis.current_pose
        chassis.drive(velocity)
        for _ in range(30):
            simulator.step()
        chassis.drive(Twist(np.zeros(3), np.zeros(3)))
        moved = displacement(before, chassis.current_pose)
        linear, angular = before.rotation.T @ moved.linear, moved.angular
        error = np.linalg.norm(linear - velocity.linear) + np.linalg.norm(angular - velocity.angular)
        expect(bool(error < 0.05), f"drive {name} for 1 s: moved {linear.round(3)} m, {angular.round(3)} rad")
        for _ in range(10):
            simulator.step()
    drift = np.linalg.norm(arm.current_pose.translation - gripper.translation)
    expect(bool(drift < 0.02), f"the gripper kept its pose relative to the robot, within {drift * 1000:.1f} mm")
    save_images(simulator.get_observation(), out, "chassis")

    begun, clock = time.perf_counter(), simulator.sim_time()
    motion = chassis.path_find(start)
    planning = time.perf_counter() - begun
    status = simulator.run(motion, timeout=30.0)
    error = relative_pose(start, chassis.current_pose)
    text = f"{np.linalg.norm(error.translation[:2]) * 1000:.1f} mm, {simulator.sim_time() - clock:.1f} s, planned in {planning:.2f} s"
    expect(status == MotionStatus.DONE, f"path_find back to the start: {status.name}, off by {text}")
    try:
        chassis.path_find(net_pose(start, Pose(np.array([0.6, 0.0, 0.0]), np.eye(3))))
        expect(False, "path_find into the counter raises ValueError")
    except ValueError as error:
        expect(True, f"path_find into the counter raises ValueError: {error}")


def check_sensors(server: RoboCasaServer, simulator: RoboCasaSimulator, seed: int, out: Path) -> None:
    """This group runs with the default sensor errors, and the others with exact cameras."""
    first = dict(simulator.get_observation().camera_observations)
    depths = {name: camera.depth for name, camera in first.items()}
    save_images(simulator.get_observation(), out, "sensors")
    _, again = simulator.reset(seed)
    for name, camera in again.camera_observations.items():
        expect(np.array_equal(camera.depth, depths[name]), f"the same seed gives {name} the same depth")
        expect(np.allclose(camera.pose.translation, first[name].pose.translation), "and the same reported pose")
        missing = float((depths[name] == 0).mean())
        expect(
            0.01 < missing < 0.6, f"{100 * missing:.0f}% of its depth is missing"
        )  # a steel door fills a third of one
    stale = simulator.get_observation().camera_observations[simulator.cameras[0].name]
    simulator.step()
    try:
        stale.depth
        expect(False, "depth read after the next step() raises RuntimeError")
    except RuntimeError as error:
        expect(True, f"depth read after the next step() raises RuntimeError: {error}")


CHECKS = {
    "episode": check_episode,
    "arm": check_arm,
    "camera": check_camera,
    "chassis": check_chassis,
    "sensors": check_sensors,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=CHECKS)
    parser.add_argument("--task", default="PickPlaceCounterToCabinet")
    parser.add_argument(
        "--seed", type=int, default=3, help="3 leaves the arm room to move, 0 has an open door beside it"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", action="store_true")
    options = parser.parse_args()
    begun = time.perf_counter()
    sensors = REALISTIC if options.check == "sensors" else NONE
    with RoboCasaServer(gpu=options.gpu, sensors=sensors) as server:
        tasks = {task.name: task for task in server.tasks()}
        expect(len(tasks) == 50, f"{len(tasks)} tasks")
        simulator = server.load(tasks[options.task])
        print(f"      loaded after {time.perf_counter() - begun:.1f} s, time limit {simulator.task.time_limit} s")
        try:
            instruction, _ = simulator.reset(options.seed)
            print(f"      reset after {time.perf_counter() - begun:.1f} s: {instruction}", flush=True)
            CHECKS[options.check](server, simulator, options.seed, options.out)
        except BaseException:
            print("\n".join(server.logs().splitlines()[-30:]))
            raise
    print(f"      total {time.perf_counter() - begun:.1f} s")


if __name__ == "__main__":
    main()
