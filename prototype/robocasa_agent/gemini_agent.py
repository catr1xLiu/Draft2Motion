"""
Has a Gemini model play one episode through Google's Interactions API, one tool call per turn.
The prompt, the tools and what the model sees are those of openai_agent.py. Google's OpenAI-compatible API is not used,
because its tool results cannot carry the images that every reply has here.

uv run python prototype/robocasa_agent/gemini_agent.py --task CloseDrawer --split pretrain --task-set pretrain300 \
    --out DIR [--model gemini-4-neon] [--effort high]

The key comes from GEMINI_API_KEY. It is never written anywhere.
"""

import argparse
import base64
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from episode import write_json
from openai_agent import MAX_TURNS, PROMPT, REQUEST_TIMEOUT, RETRIES, TOOLS, without_nulls
from session import Session, add_episode_options, open_session

URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
MAX_OUTPUT_TOKENS = 65_536  # per response, thoughts included. The most the API allows, as xhigh can think past 25,000
RETRIED = (408, 429, 500, 502, 503, 504)  # HTTP statuses that a later try may not meet
FIRST_PAUSE = 5.0  # s before the first retry. Each later one waits twice as long
FUNCTIONS = [{key: value for key, value in function.items() if key != "strict"} for function in TOOLS]


class GeminiError(RuntimeError):
    """The API refused a request, or did not answer it, even after RETRIES more tries."""


@dataclass
class Usage:
    """Tokens billed over an episode. Cached tokens are part of the input, and reasoning is part of the output."""

    responses: int = 0
    input: int = 0
    cached: int = 0
    output: int = 0
    reasoning: int = 0

    def add(self, usage: dict[str, Any]) -> None:
        """Gemini counts its thoughts apart from its output, but bills both as output."""
        thoughts = usage.get("total_thought_tokens", 0)
        self.responses += 1
        self.input += usage.get("total_input_tokens", 0)
        self.cached += usage.get("total_cached_tokens", 0)
        self.output += usage.get("total_output_tokens", 0) + thoughts
        self.reasoning += thoughts


@dataclass
class Player:
    """The conversation with the model. Google keeps its earlier turns, so each request sends only what is new."""

    client: httpx.Client
    model: str
    effort: str
    usage: Usage = field(default_factory=Usage)
    _last_interaction: str | None = None

    def respond(self, news: list[dict[str, Any]]) -> dict[str, Any]:
        """
        The interaction as the API returns it. Its `steps` hold the model's thoughts, words and tool calls.
        One that reached MAX_OUTPUT_TOKENS is `incomplete`. The API cannot go on from it, so its news has to be sent again.
        """
        request = {
            "model": self.model,
            "input": news,
            "system_instruction": PROMPT.read_text(),
            "tools": FUNCTIONS,
            "generation_config": {
                "thinking_level": self.effort,
                "tool_choice": "any",
                "max_output_tokens": MAX_OUTPUT_TOKENS,
            },
            **({"previous_interaction_id": self._last_interaction} if self._last_interaction else {}),
        }
        interaction = self._post(request)
        if interaction["status"] != "incomplete":
            self._last_interaction = interaction["id"]
        self.usage.add(interaction.get("usage", {}))
        return interaction

    def _post(self, request: dict[str, Any]) -> dict[str, Any]:
        problem = ""
        for attempt in range(RETRIES + 1):
            if attempt > 0:
                time.sleep(FIRST_PAUSE * 2 ** (attempt - 1))
            try:
                response = self.client.post(URL, json=request)
            except httpx.TransportError as error:
                problem = f"{type(error).__name__}: {error}"
                continue
            if response.is_success:
                return response.json()
            problem = f"HTTP {response.status_code}: {' '.join(response.text.split())[:600]}"
            if response.status_code not in RETRIED:
                break
        raise GeminiError(problem)


def seen(reply: dict[str, Any]) -> list[dict[str, Any]]:
    """A tool's reply as content: its result and the robot's state in words, then the image."""
    result = {key: value for key, value in reply.items() if key not in ("image", "state", "trace")}
    content = [{"type": "text", "text": "\n".join(filter(None, [json.dumps(result), reply.get("state")]))}]
    if "image" in reply:
        encoded = base64.b64encode(Path(reply["image"]).read_bytes()).decode()
        content.append({"type": "image", "mime_type": "image/png", "data": encoded, "resolution": "ultra_high"})
    return content


def calls_of(interaction: dict[str, Any]) -> list[dict[str, Any]]:
    return [step for step in interaction.get("steps", []) if step["type"] == "function_call"]


def words_of(interaction: dict[str, Any]) -> str:
    outputs = [step for step in interaction.get("steps", []) if step["type"] == "model_output"]
    texts = [content.get("text", "") for output in outputs for content in output.get("content", [])]
    return " ".join(" ".join(texts).split())


def play(session: Session, player: Player) -> Iterator[dict[str, Any]]:
    """Runs the episode, and yields each interaction. Ends the episode itself after MAX_TURNS."""
    instruction = {"type": "text", "text": f"Instruction: {session.episode.instruction}"}
    news = [instruction, *seen(session.call("observe", {}))]
    for _ in range(MAX_TURNS):
        interaction = player.respond(news)
        yield interaction
        if interaction["status"] == "incomplete":
            continue
        calls = calls_of(interaction)
        if not calls:
            news = [{"type": "text", "text": f"No tool was called ({interaction['status']}). Call exactly one."}]
            continue
        news = [answer(session, call, first=index == 0) for index, call in enumerate(calls)]
        if session.over:
            return
    session.call("end", {"reason": f"stopped by the runner after {MAX_TURNS} responses"})


def answer(session: Session, call: dict[str, Any], first: bool) -> dict[str, Any]:
    """Carries out only the first call of a turn. The API cannot be told to make one at a time, as OpenAI's can."""
    reply = {"error": "Not carried out: call exactly one tool per turn."}
    if first:
        reply = session.call(call["name"], without_nulls(call.get("arguments") or {}))
    return {"type": "function_result", "name": call["name"], "call_id": call["id"], "result": seen(reply)}


def read_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set GEMINI_API_KEY.")
    return key


def record(out: Path, interaction: dict[str, Any]) -> str:
    """Appends the interaction to conversation.jsonl, and returns a line about it."""
    with (out / "conversation.jsonl").open("a") as conversation:
        conversation.write(json.dumps(interaction) + "\n")
    calls = [f"{call['name']} {json.dumps(call.get('arguments'))}" for call in calls_of(interaction)]
    return " | ".join(filter(None, [words_of(interaction), *calls]))


def main() -> None:
    parser = argparse.ArgumentParser()
    add_episode_options(parser)
    parser.add_argument("--model", default="gemini-4-neon")
    parser.add_argument("--effort", default="high", help="thinking level: low, medium, high or xhigh")
    options = parser.parse_args()
    client = httpx.Client(headers={"x-goog-api-key": read_key()}, timeout=REQUEST_TIMEOUT)
    player = Player(client, options.model, options.effort)
    with open_session(options) as session:
        failure = None
        try:
            for interaction in play(session, player):
                print(record(options.out, interaction), flush=True)
        except GeminiError as error:
            failure = str(error)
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
