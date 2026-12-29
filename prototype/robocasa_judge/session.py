"""
A privileged session for finding out whether a RoboCasa365 task can be completed: exact positions, the judge's own state
and any camera view, but the robot still has to act through its arm, under the same controller as an agent's.
It runs in the simulator container. `solutions/TASK.py` is run in the namespace of Session, from the start of an episode.

Positions are in the robot's frame, in m: on the floor below the arm's mount, x forward, y left, z up.
"""

import argparse
import contextlib
import io
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, "/workspace/robocasa_sim")
import robocasa.utils.object_utils as OU
from simulation import CAMERAS, Simulation

DOWN = (0.0, 0.0, -1.0)
PHOTO = (960, 640)  # px
ROBOT_BODIES = ("robot0", "gripper0", "mobilebase0", "base0", "fixed_mount0")  # how robosuite names the robot's bodies
HIDDEN_GROUP = 5  # a group of geoms that MuJoCo does not draw by default


def unit(vector: Any) -> np.ndarray:
    return np.asarray(vector, dtype=float) / np.linalg.norm(vector)


class Session:
    def __init__(self, task: str, split: str, task_set: str, seed: int, out: Path) -> None:
        self.simulation = Simulation(task, split, 512, task_set=task_set)
        self.seed, self.out = seed, out
        self.reset()

    def reset(self) -> None:
        self.instruction = self.simulation.reset(self.seed)["instruction"]
        self.env = self.simulation._env
        self.model, self.data = self.env.sim.model._model, self.env.sim.data._data
        self.arm, self.gripper = self.simulation._arm, self.simulation._gripper
        self.trace: list[str] = []

    # What the judge sees

    def time(self) -> float:
        return self.simulation._steps * self.env.model_timestep

    def passed(self) -> float | None:
        """When the judge first passed the episode, in s."""
        return self.simulation._passed_time

    def where(self, name: str) -> np.ndarray:
        """An object, or a MuJoCo body, site or geom whose name contains `name`."""
        return self.local(self.world(name))

    def world(self, name: str) -> np.ndarray:
        if name in self.env.obj_body_id:
            return self.data.xpos[self.env.obj_body_id[name]].copy()
        for kind, positions in (("body", self.data.xpos), ("site", self.data.site_xpos), ("geom", self.data.geom_xpos)):
            for found in self.names(kind, name)[:1]:
                return positions[getattr(self.model, kind)(found).id].copy()
        raise KeyError(name)

    def names(self, kind: str, part: str = "") -> list[str]:
        count = {"body": self.model.nbody, "site": self.model.nsite, "geom": self.model.ngeom, "joint": self.model.njnt}
        every = [getattr(self.model, kind)(number).name for number in range(count[kind])]
        return [name for name in every if part in name]

    def joint(self, part: str) -> dict[str, tuple[float, list[float]]]:
        """Position and range of every joint whose name contains `part`."""
        joints = [self.model.joint(name) for name in self.names("joint", part)]
        return {j.name: (round(float(self.data.qpos[j.qposadr[0]]), 4), j.range.round(3).tolist()) for j in joints}

    def local(self, world: Any) -> np.ndarray:
        pose = self.simulation._chassis.pose
        return pose[:3, :3].T @ (np.asarray(world) - pose[:3, 3])

    def local_direction(self, world: Any) -> np.ndarray:
        return self.simulation._chassis.pose[:3, :3].T @ np.asarray(world)

    def box(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Lowest and highest corner of an object's bounding box, along the robot's axes."""
        body = self.env.obj_body_id[name]
        quaternion = self.data.xquat[body][[1, 2, 3, 0]]
        corners = self.env.objects[name].get_bbox_points(trans=self.data.xpos[body], rot=quaternion)
        corners = np.array([self.local(corner) for corner in corners])
        return corners.min(0), corners.max(0)

    def shape(self, body: str, kind: int = 0) -> None:
        """Prints the collision geoms of the bodies whose name contains `body`."""
        for geom in range(self.model.ngeom):
            name = self.model.body(self.model.geom_bodyid[geom]).name
            if body in name and self.model.geom_group[geom] == kind:
                position = self.local(self.data.geom_xpos[geom]).round(3)
                kind_name = mujoco.mjtGeom(self.model.geom_type[geom]).name[7:]
                print(name, self.model.geom(geom).name, kind_name, position, self.model.geom_size[geom].round(3))

    def touching(self, part: str = "gripper0") -> set[tuple[str, str]]:
        """Pairs of bodies in contact, of which one contains `part`."""
        pairs = set()
        for contact in self.data.contact:
            names = sorted(self.model.body(self.model.geom_bodyid[geom]).name for geom in contact.geom)
            if any(part in name for name in names):
                pairs.add((names[0], names[1]))
        return pairs

    # What the robot does

    def hand(self) -> np.ndarray:
        return self.arm.pose[:3, 3].copy()

    def orientation(self, point: Any, close: Any) -> np.ndarray:
        """Columns: x where the fingers close, z where the hand points. Of the two signs of x, the nearer one."""
        z = unit(point)
        x = np.asarray(close, dtype=float) - (np.asarray(close, dtype=float) @ z) * z
        x = unit(x)
        if x @ self.arm.pose[:3, 0] < 0:
            x = -x
        return np.stack([x, np.cross(z, x), z], axis=1)

    def go(self, position: Any, point: Any = None, close: Any = None, twist: float = 0.0, limit: float = 12.0) -> str:
        """Moves in a straight line to a position. The hand keeps its orientation unless `point` or `close` is given."""
        goal = self.arm.pose
        if point is not None or close is not None:
            goal[:3, :3] = self.orientation(
                goal[:3, 2] if point is None else point, goal[:3, 0] if close is None else close
            )
        if twist:
            goal[:3, :3] = Rotation.from_rotvec(np.radians(twist) * goal[:3, 2]).as_matrix() @ goal[:3, :3]
        goal[:3, 3] = position
        return self._run(self.simulation.move_arm(goal), limit, "go", goal)

    def by(self, offset: Any, **options: Any) -> str:
        return self.go(self.hand() + np.asarray(offset, dtype=float), **options)

    def swing(self, joint: str, *targets: float, limit: float = 3.0) -> None:
        """Carries the hand around a hinge, as if fixed to its door, until the hinge reaches each target angle, in rad.

        Targets about 0.17 rad apart keep the straight lines between them close to the arc.
        """
        hinge = self.model.joint(joint)
        for target in targets:
            axis, anchor = self.local_direction(self.data.xaxis[hinge.id]), self.local(self.data.xanchor[hinge.id])
            turn = Rotation.from_rotvec((target - self.data.qpos[hinge.qposadr[0]]) * axis).as_matrix()
            goal = self.arm.pose
            goal[:3, :3] = turn @ goal[:3, :3]
            goal[:3, 3] = anchor + turn @ (goal[:3, 3] - anchor)
            self._run(self.simulation.move_arm(goal), limit, "swing", goal)
            print(f"         {joint} at {self.data.qpos[hinge.qposadr[0]]:.3f} rad")

    def grip(self, width: float) -> str:
        return self._run(self.simulation.move_gripper(width), 3.0, f"grip {width}", None)

    def home(self) -> str:
        return self._run(self.simulation.move_arm_home(), 12.0, "home", None)

    def wait(self, seconds: float) -> None:
        end = self.time() + seconds
        while self.time() < end:
            self.simulation.advance_frame()

    def _run(self, reply: dict[str, Any], limit: float, label: str, goal: np.ndarray | None) -> str:
        motion = self.simulation._motions[reply["motion"]]
        end = self.time() + limit
        while motion.status == "RUNNING" and self.time() < end:
            self.simulation.advance_frame()
        self.simulation.end_motion(reply["motion"])
        error = "" if goal is None else f" off {1000 * np.linalg.norm(goal[:3, 3] - self.hand()):.0f} mm"
        width = f" fingers {1000 * self.gripper.position:.0f} mm"
        passed = "" if self.passed() is None else f" PASSED at {self.passed():.1f} s"
        print(f"{self.time():6.1f} s {label} {motion.status}{error} at {self.hand().round(3)}{width}{passed}")
        return motion.status

    # Trying things out. A solution must not use these.

    def save(self) -> dict[str, Any]:
        """Physics only: what the judge remembers from before, such as a wash timer, is not undone."""
        size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION)
        state = np.zeros(size)
        mujoco.mj_getState(self.model, self.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        return {"state": state, "arm": self.arm.goal.copy(), "fingers": self.gripper.goal}

    def restore(self, saved: dict[str, Any]) -> None:
        self.arm.interrupt()
        self.gripper.interrupt()
        mujoco.mj_setState(self.model, self.data, saved["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)
        self.arm.goal, self.gripper.goal = saved["arm"].copy(), saved["fingers"]
        self.arm.joint_goal = None
        self.simulation._passed_time = None

    # Pictures

    def photo(self, name: str, eye: Any, at: Any, robot: bool = True) -> None:
        """From a free camera at `eye`, looking at `at`. Without `robot`, the picture leaves the robot out."""
        eye, at = np.asarray(eye, dtype=float), np.asarray(at, dtype=float)
        pose = self.simulation._chassis.pose
        world_eye, world_at = (pose[:3, :3] @ point + pose[:3, 3] for point in (eye, at))
        view = world_at - world_eye
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:], camera.distance = world_at, np.linalg.norm(view)
        camera.azimuth = np.degrees(np.arctan2(view[1], view[0]))
        camera.elevation = np.degrees(np.arcsin(view[2] / camera.distance))
        options = mujoco.MjvOption()
        options.geomgroup[0] = 0
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, PHOTO[0])
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, PHOTO[1])
        if getattr(self, "_drawn", None) is not self.model:
            self._renderer, self._drawn = mujoco.Renderer(self.model, PHOTO[1], PHOTO[0]), self.model
        groups = self.model.geom_group.copy()
        if not robot:
            bodies = [self.model.body(body).name for body in self.model.geom_bodyid]
            self.model.geom_group[[name.startswith(ROBOT_BODIES) for name in bodies]] = HIDDEN_GROUP
        self._renderer.update_scene(self.data, camera, options)
        self.model.geom_group[:] = groups
        cv2.imwrite(str(self.out / f"{name}.jpg"), self._renderer.render()[..., ::-1])

    def cameras(self, name: str) -> None:
        """What the agent's three cameras see."""
        seen = self.simulation.observe()["cameras"]
        cv2.imwrite(str(self.out / f"{name}.jpg"), np.hstack([seen[camera]["color"] for camera in CAMERAS]))


def namespace(session: Session) -> dict[str, Any]:
    methods = {name: getattr(session, name) for name in dir(Session) if not name.startswith("_")}
    scene = {"s": session, "env": session.env, "model": session.model, "data": session.data}
    return {**methods, **scene, "np": np, "OU": OU, "DOWN": DOWN, "unit": unit}


def execute(code: str, variables: dict[str, Any]) -> str:
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        try:
            exec(compile(code, "<cell>", "exec"), variables)
        except Exception:
            print(traceback.format_exc(limit=-3))
    return output.getvalue()


def solve(session: Session, solution: Path) -> bool:
    """Runs a solution from the start, and photographs the moment after it."""
    variables = namespace(session)
    print(session.instruction, execute(solution.read_text(), variables), sep="\n", flush=True)
    passed, limit = session.passed(), session.simulation._time_limit
    result = {"task": solution.stem, "seed": session.seed, "passed_time_s": passed, "time_limit_s": limit}
    (session.out / f"{solution.stem}.json").write_text(json.dumps({**result, "instruction": session.instruction}))
    print("RESULT", json.dumps(result), flush=True)
    return passed is not None and passed <= limit


def listen(session: Session) -> None:
    """Runs each /out/N.py as it appears, and answers in /out/N.txt."""
    variables, number = namespace(session), 1
    print("ready:", session.instruction, flush=True)
    while True:
        code = session.out / f"{number}.py"
        if not code.exists():
            time.sleep(0.05)
            continue
        text = execute(code.read_text(), variables)
        (session.out / f"{number}.tmp").write_text(text)
        (session.out / f"{number}.tmp").rename(session.out / f"{number}.txt")
        number += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", default="target")
    parser.add_argument("--task-set", default="target50")
    parser.add_argument("--solve", action="store_true", help="run solutions/TASK.py instead of listening")
    options = parser.parse_args()
    session = Session(options.task, options.split, options.task_set, options.seed, Path("/out"))
    if options.solve:
        sys.exit(not solve(session, Path(__file__).with_name("solutions") / f"{options.task}.py"))
    listen(session)


if __name__ == "__main__":
    main()
