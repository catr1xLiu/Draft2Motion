"""
Lets any MCP client, such as Codex or Antigravity, play episodes: it calls `readme`, then `start`, and then acts by writing
Python with `run_python`. `robot_api.py` is what that Python can call.
The client brings the model. This program holds the simulator and the agent's Python session, and records the run.
A failed first attempt earns a second one, in another scene and with the judging rules in hand (`hidden_help.py`).

uv run --with 'mcp>=2.4,<3' python prototype/robocasa_agent/mcp_server.py [--label astra_xhigh]

It speaks MCP over stdin and stdout, so a client starts it. README.md has the setup for each client.
"""

import argparse
import asyncio
import base64
import json
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, suppress
from pathlib import Path
from typing import Any

import mcp_types as types
from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from hidden_help import help_text, photos, second_seed
from repl import Repl, manual
from session import Session, add_episode_options, open_session

RUNS = Path(__file__).with_name("runs")
SCENES: dict[str, dict[str, Any]] = json.loads(Path(__file__).with_name("scenes.json").read_text())
ORDER = "Call readme first, then start, then play by writing Python with run_python, one cell at a time."
SECOND_CHANCE = (
    "This attempt at {task} did not succeed in time. You have a second and last one, in another kitchen. Call start with "
    "{task} again now: it will also tell you exactly what the task is judged by, with a photo of the completed state."
)
KINDS = {".png": "image/png", ".jpg": "image/jpeg"}


class Host:
    """
    At most one episode at a time, for whoever is connected. Every method must run on the same thread, which is the one
    that talks to the simulator.
    A task may be started once. If that attempt fails or passes only after the time limit, it may be started once more, in
    the scene of `second_seed`, and `start` then gives the hidden help too. The two are separate runs, and
    `episode.json` says which `attempt` a run is.
    """

    def __init__(self, label: str | None) -> None:
        self._label = label
        self._briefed = False
        self._opened: AbstractContextManager[Session] | None = None
        self._session: Session | None = None
        self._repl: Repl | None = None
        self._attempts: dict[str, int] = {}
        self._second_chance: str | None = None

    def call(self, tool: str, arguments: dict[str, Any], client: str) -> dict[str, Any]:
        """The reply to one tool call, for `content` to turn into a message. `error` says why it was not carried out."""
        if tool == "readme":
            self._briefed = True
            return {"output": manual()}
        if tool == "start":
            return self._start(arguments, client)
        if tool != "run_python":
            return {"error": f"Unknown tool {tool}."}
        if self._session is None or self._repl is None:
            return {"error": f"No episode is running. {ORDER}"}
        if not isinstance(arguments.get("code"), str):
            return {"error": "run_python needs `code`, the Python to run, as text."}
        reply = self._repl.run(arguments["code"])
        if self._session.over:
            self._judge(reply)
            self.close()
        return reply

    def _judge(self, reply: dict[str, Any]) -> None:
        """Offers a second attempt if this was a first one, was not a success, and the task has a second scene."""
        assert self._session is not None
        task = self._session.episode.simulator.task.name
        failed = reply["episode_summary"]["outcome"] != "success"
        if failed and self._attempts[task] == 1 and second_seed(task) is not None:
            self._second_chance = task
            reply["next"] = SECOND_CHANCE.format(task=task)

    def _start(self, arguments: dict[str, Any], client: str) -> dict[str, Any]:
        if not self._briefed:
            return {"error": "Call readme first. It explains the robot, the images and the rules."}
        if self._session is not None:
            task = self._session.episode.simulator.task.name
            return {"error": f"The episode {task} is still running. Finish it, or call give_up(reason) in run_python."}
        task = arguments.get("task")
        if task not in SCENES:
            return {"error": f"Unknown task {task}. Choose from: {', '.join(SCENES)}."}
        second = task == self._second_chance
        if task in self._attempts and not second:
            return {"error": f"{task} has no attempts left. Report how it went and stop."}
        attempt = 2 if second else 1
        chosen = second_seed(task) if second else arguments.get("seed")
        scene = {**SCENES[task], **({"seed": chosen} if chosen is not None else {}), "attempt": attempt}
        name = f"mcp_{self._label or client}_{task}_seed{scene['seed']}_attempt{attempt}"
        out = RUNS / f"{name}_{time.strftime('%m%d_%H%M%S')}"
        parser = argparse.ArgumentParser()
        add_episode_options(parser)
        options = [f"--{name.replace('_', '-')}={value}" for name, value in {"task": task, **scene, "out": out}.items()]
        opened = open_session(parser.parse_args(options))
        self._session = opened.__enter__()
        self._opened = opened
        self._attempts[task], self._second_chance = attempt, None
        self._repl = Repl(self._session)
        first = self._session.call("observe", {})
        texts = [f"Instruction: {self._session.episode.instruction}", *([help_text(task)] if second else [])]
        images = [first["image"], *(photos(task) if second else [])]
        return {"output": "\n\n".join(texts), "images": images, "state": self._session.episode.state()}

    def close(self) -> None:
        """Ends the episode if one is running, saves its video and removes the simulator."""
        if self._session is None or self._opened is None:
            return
        session, opened, repl = self._session, self._opened, self._repl
        self._session = self._opened = self._repl = None
        if repl is not None:
            repl.close()
        try:
            if not session.over:
                session.call("end", {"reason": "the client disconnected before the episode was over"})
        finally:
            opened.__exit__(None, None, None)


def content(reply: dict[str, Any]) -> list[types.ContentBlock]:
    """The reply as the model sees it: what its code printed and the robot's state in words, then the images."""
    if "error" in reply:
        return [types.TextContent(text=reply["error"])]
    texts = [reply["output"], reply.get("state")]
    if "episode_summary" in reply:
        texts.append(f"The episode is over: {json.dumps(reply['episode_summary'])}")
    texts.append(reply.get("next"))
    # Codex reads this mark, and then does not resize the image. Pixels the model names must be those of the panels.
    meta = {"codex/imageDetail": "original"}
    images = [
        (base64.b64encode(Path(path).read_bytes()).decode(), KINDS[Path(path).suffix])
        for path in reply.get("images", [])
    ]
    return [
        types.TextContent(text="\n\n".join(filter(None, texts))),
        *(types.ImageContent(data=image, mime_type=kind, _meta=meta) for image, kind in images),
    ]


def tool(name: str, description: str, required: tuple[str, ...] = (), **properties: Any) -> types.Tool:
    return types.Tool(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        },
        annotations=types.ToolAnnotations(
            read_only_hint=name == "readme", destructive_hint=False, open_world_hint=False
        ),
    )


TOOLS = [
    tool("readme", "How to control the robot, and the rules. Read it before anything else."),
    tool(
        "start",
        "Starts the episode of a task. Gives its instruction and the first image. Takes about 15 s.",
        required=("task",),
        task={"type": "string", "description": "the task's name, such as OpenDrawer"},
        seed={
            "type": "integer",
            "description": "the scene. Leave it out for the usual one. A second attempt ignores it",
        },
    ),
    tool(
        "run_python",
        "Runs Python that controls the robot, in a session that keeps its variables. Gives what the code printed, the "
        "robot's state, and an image of what the cameras see now. readme lists the functions.",
        required=("code",),
        code={"type": "string", "description": "a cell of Python. The value of its last line is printed"},
    ),
]


def client_name(context: ServerRequestContext) -> str:
    """The client's name in letters that suit a folder, or "client" if it gave none."""
    about = context.session.client_params
    name = about.client_info.name if about is not None else ""
    return "".join(letter if letter.isalnum() else "-" for letter in name) or "client"


async def serve(host: Host, simulator_thread: ThreadPoolExecutor) -> None:
    """Answers the client until it disconnects or SIGTERM arrives."""
    loop = asyncio.get_running_loop()

    async def list_tools(_: ServerRequestContext, __: types.PaginatedRequestParams | None) -> types.ListToolsResult:
        return types.ListToolsResult(tools=TOOLS)

    async def call_tool(context: ServerRequestContext, request: types.CallToolRequestParams) -> types.CallToolResult:
        arguments = request.arguments or {}
        try:
            reply = await loop.run_in_executor(
                simulator_thread, host.call, request.name, arguments, client_name(context)
            )
        except Exception as error:
            reply = {"error": f"The simulator failed, so this run does not count: {type(error).__name__}: {error}"}
        return types.CallToolResult(content=content(reply), is_error="error" in reply)

    server = Server(
        "robocasa",
        instructions=f"A robot arm in a simulated kitchen. {ORDER}",
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )
    current = asyncio.current_task()
    assert current is not None
    loop.add_signal_handler(signal.SIGTERM, current.cancel)
    async with stdio_server() as (requests, replies):
        await server.run(requests, replies, server.create_initialization_options())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", help="names the run folders, such as the model. By default the client's name")
    label = parser.parse_args().label
    with suppress(OSError):
        os.setsid()  # A client that kills its process group leaves this program the time to save the run and clean up.
    host = Host(label)
    with ThreadPoolExecutor(max_workers=1) as simulator_thread:
        try:
            asyncio.run(serve(host, simulator_thread))
        except asyncio.CancelledError:
            pass
        finally:
            simulator_thread.submit(host.close).result()


if __name__ == "__main__":
    main()
