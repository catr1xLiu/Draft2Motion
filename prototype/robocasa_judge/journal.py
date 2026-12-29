"""
Writes the sections of the tasks into the journal, from `judging.json`. Everything else in the journal is written by hand.

uv run python prototype/robocasa_judge/journal.py
"""

import json
from pathlib import Path
from typing import Any

JUDGING = Path(__file__).with_name("judging.json")
JOURNAL = Path(__file__).parents[2] / "docs" / "robocasa-journal"
BEGIN, END = "<!-- tasks: written by journal.py -->", "<!-- end of tasks -->"
GROUPS = {
    "atomic_seen": "Single skills",
    "composite_seen": "Multi-step tasks, seen in training",
    "composite_unseen": "Multi-step tasks, not in training",
}


def section(name: str, task: dict[str, Any]) -> str:
    conditions = "\n".join(f"- {condition}" for condition in task["judged"])
    differs = f"\n**Mind this:** {task['differs']}\n" if task["differs"] else ""
    inside = (
        f'<img src="images/{name}_inside.jpg" width="420"> ' if (JOURNAL / f"images/{name}_inside.jpg").exists() else ""
    )
    return f"""#### {name}

> {task["instruction"]}

**Passes when:**

{conditions}
{differs}
**How I did it:** {task["how"]}

Seed {task["seed"]}: done in {task["solved_in_s"]:.1f} s of {task["time_limit_s"]:g} s. {second_scene(task)}

{inside}<img src="images/{name}.jpg" width="420">
"""


def second_scene(task: dict[str, Any]) -> str:
    if task["second_solved_in_s"] is None:
        return f"Second seed {task['second_seed']}: everything is in reach, but I have not played it."
    return f"Second seed {task['second_seed']}: done in {task['second_solved_in_s']:.1f} s."


def main() -> None:
    tasks: dict[str, dict[str, Any]] = json.loads(JUDGING.read_text())
    parts = []
    for group, title in GROUPS.items():
        parts.append(f"### {title}\n")
        parts += [section(name, task) for name, task in sorted(tasks.items()) if task["group"] == group]
    readme = JOURNAL / "README.md"
    before, rest = readme.read_text().split(BEGIN)
    after = rest.split(END)[1]
    readme.write_text(f"{before}{BEGIN}\n\n" + "\n".join(parts) + f"\n{END}{after}")


if __name__ == "__main__":
    main()
