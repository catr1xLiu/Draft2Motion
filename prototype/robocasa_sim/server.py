"""Runs in the simulator container, and answers one client at a time over ZeroMQ."""

import argparse
import signal
import traceback
from pathlib import Path
from typing import Any

import zmq
from simulation import Simulation, benchmark_tasks
from wire import pack, unpack


class Server:
    """
    Holds at most one loaded task. A request names a method here, or one of Simulation.
    Every task it loads shows in a window, or in a video in `video_folder`, if asked.
    """

    def __init__(self, window: bool, video_folder: Path | None) -> None:
        self._simulation: Simulation | None = None
        self._window, self._video_folder = window, video_folder

    def handle(self, method: str, arguments: dict[str, Any]) -> Any:
        if method == "tasks":
            return benchmark_tasks(**arguments)
        if method == "load":
            return self._load(**arguments)
        if self._simulation is None:
            raise RuntimeError("No task is loaded.")
        if method == "close":
            simulation, self._simulation = self._simulation, None
            return simulation.close()
        if method.startswith("_"):
            raise ValueError(f"{method} is private.")
        return getattr(self._simulation, method)(**arguments)

    def shutdown(self) -> None:
        """Closes the open simulator, so that its window closes and its video is complete."""
        if self._simulation is not None:
            simulation, self._simulation = self._simulation, None
            simulation.close()

    def _load(self, task: str, split: str, camera_size: int, task_set: str = "target50") -> None:
        if self._simulation is not None:
            raise RuntimeError("Another simulator is open. Close it first.")
        self._simulation = Simulation(task, split, camera_size, self._window, self._video_folder, task_set)


def stop(number: int, frame: object) -> None:
    """`docker stop` sends SIGTERM, which ends the request loop."""
    raise SystemExit(0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default="tcp://0.0.0.0:5555")
    parser.add_argument("--window", action="store_true", help="show each episode on the X display in DISPLAY")
    parser.add_argument("--videos", type=Path, help="write each episode to an mp4 in this folder")
    options = parser.parse_args()
    socket = zmq.Context().socket(zmq.REP)
    socket.bind(options.bind)
    server = Server(options.window, options.videos)
    signal.signal(signal.SIGTERM, stop)
    print("ready", flush=True)
    try:
        while True:
            method, arguments = unpack(socket.recv())
            try:
                reply = {"result": server.handle(method, arguments)}
            except Exception as error:
                traceback.print_exc()
                reply = {"error": type(error).__name__, "message": str(error)}
            socket.send(pack(reply))
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
