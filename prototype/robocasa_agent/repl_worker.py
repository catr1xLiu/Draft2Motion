"""
The agent's Python session, inside the sandbox that `repl.py` starts. It runs one cell at a time, keeps the variables,
and sends every robot call to the host. Messages are msgpack, never pickle, because the host must not trust them.
"""

import ast
import contextlib
import io
import os
import resource
import signal
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import msgpack
import numpy as np

COMPUTE_TIME = 60.0  # s that a cell may compute, not counting the time its robot calls take
MEMORY = 4 * 2**30  # bytes of address space
OWN_CODE = str(Path(__file__).parent)  # /code in the sandbox
CELL = "<cell>"  # the file name of the agent's code in tracebacks


def encode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {"__array__": value.dtype.str, "shape": value.shape, "data": np.ascontiguousarray(value).tobytes()}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Expected numbers, text or arrays, not a {type(value).__name__}.")


def decode(value: dict[str, Any]) -> Any:
    if "__array__" not in value:
        return value
    return np.frombuffer(value["data"], dtype=value["__array__"]).reshape(value["shape"]).copy()


def send(connection: Connection, message: dict[str, Any]) -> None:
    connection.send_bytes(msgpack.packb(message, default=encode))


def receive(connection: Connection) -> dict[str, Any]:
    return msgpack.unpackb(connection.recv_bytes(), object_hook=decode)


class CellTimeout(BaseException):
    """Not an Exception, so that code which catches those does not swallow it."""


def out_of_time(*_: Any) -> None:
    raise CellTimeout(f"The cell computed for more than {COMPUTE_TIME:.0f} s and was stopped.")


def execute(code: str, variables: dict[str, Any]) -> None:
    """Runs the code, and prints the value of its last line if that is an expression, as a Python prompt does."""
    tree = ast.parse(code, CELL)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, CELL, "exec"), variables)
    if isinstance(last, ast.Expr):
        value = eval(compile(ast.Expression(last.value), CELL, "eval"), variables)
        if value is not None:
            variables["_"] = value
            print(repr(value))


def explained(error: BaseException) -> str:
    """The traceback, without this program's own frames."""
    report = traceback.TracebackException.from_exception(error)
    frames = [frame for frame in report.stack if not frame.filename.startswith(OWN_CODE)]
    report.stack = traceback.StackSummary.from_list(frames)
    return "".join(report.format(chain=False))


def main() -> None:
    connection = Connection(int(sys.argv[1]))
    os.set_inheritable(connection.fileno(), False)
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    import robot_api

    def request(name: str, arguments: dict[str, Any]) -> Any:
        left, _ = signal.setitimer(signal.ITIMER_REAL, 0)
        send(connection, {"call": name, "arguments": arguments})
        reply = receive(connection)
        signal.setitimer(signal.ITIMER_REAL, max(left, 0.1))
        if reply.get("over"):
            raise robot_api.EpisodeOver
        if "error" in reply:
            raise robot_api.RobotError(reply["error"])
        return reply["result"]

    robot_api._connection = request
    signal.signal(signal.SIGALRM, out_of_time)
    np.set_printoptions(precision=4, suppress=True)
    names = [*robot_api.ROBOT, *robot_api.MATH, *robot_api.TYPES]
    variables: dict[str, Any] = {"__name__": "__main__", "np": np, "OPEN": robot_api.OPEN}
    variables |= {named.__name__: named for named in names}
    while True:
        code = receive(connection)["code"]
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                signal.setitimer(signal.ITIMER_REAL, COMPUTE_TIME)
                execute(code, variables)
            except robot_api.EpisodeOver:
                print("The episode is over, so the rest of the cell did not run.")
            except BaseException as error:
                print(explained(error))
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        send(connection, {"output": output.getvalue()})


if __name__ == "__main__":
    with contextlib.suppress(EOFError):
        main()
