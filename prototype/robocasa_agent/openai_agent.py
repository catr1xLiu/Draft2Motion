"""
Has an OpenAI model play one episode through the Responses API, one tool call per turn.
The model reads SYSTEM_PROMPT.md, then the instruction, and after each call the reply and what the cameras see.

uv run python prototype/robocasa_agent/openai_agent.py --task CloseDrawer --split pretrain --task-set pretrain300 \
    --out DIR [--model gpt-6.3-astra] [--effort medium]

The key comes from OPENAI_API_KEY, or else from the file ~/.openai-api-key. It is never written anywhere.
"""

import argparse
import base64
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import OpenAI, OpenAIError
from openai.types.responses import Response, ResponseFunctionToolCall

from episode import write_json
from session import CALL_LIMITS, MOVE_TARGET, Session, add_episode_options, open_session

KEY_FILE = Path.home() / ".openai-api-key"
PROMPT = Path(__file__).with_name("SYSTEM_PROMPT.md")
MAX_TURNS = 40  # model responses per episode. The longest of the ten episodes played by hand took 18 calls
MAX_OUTPUT_TOKENS = 25_000  # per response, reasoning included. The reserve that OpenAI's reasoning guide recommends
REQUEST_TIMEOUT = 600.0  # s, for one response
RETRIES = 4  # of a request that failed on a rate limit, a server error or the network


def nullable(kind: str, description: str, **more: Any) -> dict[str, Any]:
    return {"type": [kind, "null"], "description": description, **more}


def tool(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    """A function in strict mode, which wants every property listed as required. Optional ones may be null."""
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": closed(properties),
    }


def closed(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


NUMBERS = {"type": "number"}
KEYPOSE = closed(
    {
        "pos": nullable(
            "array",
            "[x, y, z] in m. A null entry keeps the value of the keypose before",
            items={"type": ["number", "null"]},
        ),
        "offset": nullable(
            "array", "[dx, dy, dz] in m from the position of the keypose before, instead of pos", items=NUMBERS
        ),
        "point": nullable("array", "[dx, dy, dz], where the hand points", items=NUMBERS),
        "close_axis": nullable("array", "[dx, dy, dz], along which the fingers close", items=NUMBERS),
        "twist": nullable("number", "degrees about where the hand points, right-handed"),
        "gripper": {
            "anyOf": [{"type": "string", "enum": ["open", "close"]}, NUMBERS, {"type": "null"}],
            "description": "applied after the keypose is reached. A number is a width in m",
        },
        "home": nullable("boolean", "true: back to the arm's starting posture. Only gripper may go with it"),
    }
)
TOOLS = [
    tool(
        "query_points",
        "3D points and surface normals seen at pixels of one panel. Takes no simulated time. "
        f"At most {CALL_LIMITS['query_points']} calls per episode.",
        {
            "camera": {"type": "string", "enum": ["left", "right", "hand"]},
            "pixels": {
                "type": "array",
                "description": "[[u, v], ...], column then row, each within that panel",
                "items": {"type": "array", "items": NUMBERS},
            },
        },
    ),
    tool(
        "move_eef",
        "Moves the hand through 1 to 5 keyposes. Fields that are null keep the values of the keypose before. "
        f"Aim for {MOVE_TARGET} calls per episode, and at most {CALL_LIMITS['move_eef']}.",
        {"keyposes": {"type": "array", "items": KEYPOSE}},
    ),
    tool("wait", "Lets simulated time pass.", {"seconds": NUMBERS}),
    tool("observe", "A new image, without acting.", {}),
    tool("end", "Gives up.", {"reason": {"type": "string"}}),
]


@dataclass
class Usage:
    """Tokens billed over an episode. Cached tokens are part of the input, and reasoning is part of the output."""

    responses: int = 0
    input: int = 0
    cached: int = 0
    output: int = 0
    reasoning: int = 0

    def add(self, response: Response) -> None:
        if response.usage is None:
            return
        self.responses += 1
        self.input += response.usage.input_tokens
        self.cached += response.usage.input_tokens_details.cached_tokens
        self.output += response.usage.output_tokens
        self.reasoning += response.usage.output_tokens_details.reasoning_tokens


@dataclass
class Player:
    """The conversation with the model. OpenAI keeps its earlier turns, so each request sends only what is new."""

    client: OpenAI
    model: str
    effort: str
    usage: Usage = field(default_factory=Usage)
    _last_response: str | None = None

    def respond(self, news: list[dict[str, Any]]) -> Response:
        response = self.client.responses.create(
            model=self.model,
            input=news,  # pyright: ignore[reportArgumentType], plain dicts of the documented shape
            tools=TOOLS,  # pyright: ignore[reportArgumentType]
            tool_choice="required",
            parallel_tool_calls=False,
            reasoning={"effort": self.effort},  # pyright: ignore[reportArgumentType]
            max_output_tokens=MAX_OUTPUT_TOKENS,
            **({"previous_response_id": self._last_response} if self._last_response else {}),
        )
        self._last_response = response.id
        self.usage.add(response)
        return response


def seen(reply: dict[str, Any]) -> list[dict[str, Any]]:
    """A tool's reply as message content: its result and the robot's state in words, then the image."""
    result = {key: value for key, value in reply.items() if key not in ("image", "state", "trace")}
    content: list[dict[str, Any]] = [
        {"type": "input_text", "text": "\n".join(filter(None, [json.dumps(result), reply.get("state")]))}
    ]
    if "image" in reply:
        encoded = base64.b64encode(Path(reply["image"]).read_bytes()).decode()
        # "original" keeps the image from being resized, so that the pixels the model names are those of the panels.
        content.append({"type": "input_image", "image_url": f"data:image/png;base64,{encoded}", "detail": "original"})
    return content


def without_nulls(arguments: dict[str, Any]) -> dict[str, Any]:
    """Strict mode writes a field that is left out as null, but the tools expect it to be absent."""
    if "keyposes" not in arguments:
        return arguments
    keyposes = [
        {key: value for key, value in keypose.items() if value is not None and (key, value) != ("home", False)}
        for keypose in arguments["keyposes"]
    ]
    return {**arguments, "keyposes": keyposes}


def opening(session: Session) -> list[dict[str, Any]]:
    first = session.call("observe", {})
    return [
        {"role": "developer", "content": PROMPT.read_text()},
        {
            "role": "user",
            "content": [{"type": "input_text", "text": f"Instruction: {session.episode.instruction}"}, *seen(first)],
        },
    ]


def play(session: Session, player: Player) -> Iterator[Response]:
    """Runs the episode, and yields each response. Ends the episode itself after MAX_TURNS."""
    news = opening(session)
    for _ in range(MAX_TURNS):
        response = player.respond(news)
        yield response
        calls = [item for item in response.output if isinstance(item, ResponseFunctionToolCall)]
        if not calls:
            news = [{"role": "user", "content": f"No tool was called ({why_not(response)}). Call exactly one."}]
            continue
        news = [answer(session, call) for call in calls]
        if session.over:
            return
    session.call("end", {"reason": f"stopped by the runner after {MAX_TURNS} responses"})


def answer(session: Session, call: ResponseFunctionToolCall) -> dict[str, Any]:
    if session.over:
        reply = {"error": "The episode is over."}
    else:
        try:
            reply = session.call(call.name, without_nulls(json.loads(call.arguments)))
        except json.JSONDecodeError as error:
            reply = {"error": f"The arguments are not valid JSON: {error}"}
    return {"type": "function_call_output", "call_id": call.call_id, "output": seen(reply)}


def why_not(response: Response) -> str:
    if response.incomplete_details is not None and response.incomplete_details.reason:
        return response.incomplete_details.reason
    return response.status or "no reason given"


def read_key() -> str:
    key = os.environ.get("OPENAI_API_KEY") or (KEY_FILE.read_text() if KEY_FILE.exists() else "")
    if not key.strip():
        raise SystemExit(f"Set OPENAI_API_KEY, or put the key in {KEY_FILE}.")
    return key.strip()


def record(out: Path, response: Response) -> str:
    """Appends the response to conversation.jsonl, and returns a line about it."""
    with (out / "conversation.jsonl").open("a") as conversation:
        conversation.write(response.model_dump_json(exclude={"tools", "instructions"}) + "\n")
    calls = [item for item in response.output if isinstance(item, ResponseFunctionToolCall)]
    said = " ".join(response.output_text.split())
    return " | ".join(filter(None, [said, *(f"{call.name} {call.arguments}" for call in calls)]))


def main() -> None:
    parser = argparse.ArgumentParser()
    add_episode_options(parser)
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--effort", default="medium", help="reasoning effort, such as low, medium, high or max")
    parser.add_argument("--base-url", help="another server that speaks the Responses API")
    options = parser.parse_args()
    client = OpenAI(api_key=read_key(), base_url=options.base_url, timeout=REQUEST_TIMEOUT, max_retries=RETRIES)
    player = Player(client, options.model, options.effort)
    with open_session(options) as session:
        failure = None
        try:
            for response in play(session, player):
                print(record(options.out, response), flush=True)
        except OpenAIError as error:
            failure = f"{type(error).__name__}: {error}"
            session.call("end", {"reason": f"the API failed: {failure}"})
        finally:
            write_json(
                options.out / "usage.json", {"model": player.model, "effort": player.effort, **vars(player.usage)}
            )
    if failure is not None:
        raise SystemExit(f"This run does not count, because the API failed: {failure}")
    print((options.out / "summary.json").read_text(), vars(player.usage))


if __name__ == "__main__":
    main()
