"""
What a RoboCasa365 task is really judged by, for a second attempt at it. An agent must not see this before its first
attempt has failed, because the instruction alone is what a first attempt is scored on.
It comes from `robocasa_judge/judging.json`, which the journal in `docs/robocasa-journal/` is written from as well.
"""

import json
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).parents[2]
JUDGING: dict[str, dict[str, Any]] = json.loads(
    (REPOSITORY / "prototype" / "robocasa_judge" / "judging.json").read_text()
)
PHOTOS = REPOSITORY / "docs" / "robocasa-journal" / "images"


def second_seed(task: str) -> int | None:
    """The scene of the second attempt, in which the task is known to be possible. None if the task has none."""
    return JUDGING[task]["second_seed"] if task in JUDGING else None


def help_text(task: str) -> str:
    """The judge's conditions in words, and what the photos after the first image show."""
    known = JUDGING[task]
    conditions = "\n".join(f"- {condition}" for condition in known["judged"])
    caution = f"\nMind this: {known['differs']}" if known["differs"] else ""
    shown = "The last image is a photo" if len(photos(task)) == 1 else "The last two images are photos"
    return (
        f"How this task is judged. All of these must hold at the same moment, within {known['time_limit_s']:g} s, unless "
        f"one says otherwise:\n{conditions}{caution}\n"
        f"{shown} of the task completed in another kitchen, with the robot left out. Use it to see what the result looks "
        "like, not where things are."
    )


def photos(task: str) -> list[Path]:
    """The completed state, after a view of what a closed door then hides, if there is one."""
    views = (PHOTOS / f"{task}_inside.jpg", PHOTOS / f"{task}.jpg")
    return [view for view in views if view.exists()]
