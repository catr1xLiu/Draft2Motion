# AGENTS.md

Instructions for every coding agent working in this repository. Keep agent rules in this file only. Do not add a `CLAUDE.md`.

## Repository Layout

A frontier model drafts a sparse trajectory sketch, and a learned action expert turns it into precise robot actions. The research design is in `README.md`.

- `src/draft2motion/`: the main package.
- `environments/<simulator>/`: a Dockerfile for each simulator. An image holds the simulator and exposes it over ZeroMQ. The main code never imports a simulator, and an image never contains models or policies.
- `prototype/`: code written by Claude in cloud sessions. See [Authorship](#authorship).
- `tests/unit/`: unit tests.

## Environment and Commands

The project uses `uv` and Python 3.12. Run every command from the repository root.

```bash
uv sync                  # create or update .venv from uv.lock
uv run ruff format .     # format
uv run pyright           # static type check, `standard` strictness
uv run pytest            # unit tests
```

Build a simulator image. The main code runs outside the container:

```bash
docker build -t draft2motion-libero environments/libero
```

`pyproject.toml` lists only what the main code uses. Add a simulator's dependency to its Dockerfile, not to `pyproject.toml`.

## Code Style

- Write object-oriented Python with strong typing. Annotate every parameter and return value. Use intermediate variables when an expression is long, and name variables and functions descriptively.
- Prefer declarative over imperative programming, dependency injection over hard-coding, and composition over inheritance. Humans handle high-level design, but agents can advise on alternatives.
- Prefer three levels of indentation, and never more than four. Extract helper functions to reduce nesting.
- Avoid comments unless the explanation lies outside the code. Code should read fluently on its own.
- State the unit and origin of every constant. State the coordinate frame of every pose, point and direction.
- Write math in LaTeX (`$...$` inline, `$$...$$` display), not Unicode symbols. A docstring that contains backslashes must be a raw string (`r"""`).
- Ruff decides the code layout, at 120 characters per line. Do not align or wrap code by hand, and do not use `# fmt: off`.
- The trailing comma is the one layout choice left to you. Ruff keeps every argument on its own line when the last one ends in a comma. If one call in a group of similar calls has to be split, add the comma to all of them, so that they keep the same shape. The same goes for signatures and collections.

  ```python
  left.move_to(
      interpolate(left.current_pose, relative_pose(chassis.current_pose, grasp_pose), approach_fraction),
      slow_limits_near_contact,
  )
  right.move_to(
      home_pose,
      limits,
  )
  ```

- Ruff does not wrap prose. In docstrings and comments, fill each line up to 120 characters and break only between sentences. Give a longer sentence a line of its own.

### Docstrings

Give every class and function a concise, informative docstring. Ask four questions of each:

- **Mental model**: What mental model best explains the abstraction? Establish it before the details, so that the behavior follows naturally.
- **Relevance**: What does the reader need to know about the rest of the codebase to understand this module? Keep it minimal.
- **Depth**: Does it only narrate the implementation? If so, cut it. Math models still state their behavior.
- **Ownership**: Does each sentence appear once, on either the contract or the implementation, and on either the class or the method?

## Review

Humans review interfaces. Agents validate function bodies.

| | Covers | Responsible |
| --- | --- | --- |
| **Interface** | Class and function signatures, their docstrings, `Protocol`s, the data types passed between modules, and config and data formats | A human reviews every change |
| **Body** | Everything inside a function | The agent that wrote it validates it |

This rule applies to all code outside `prototype/`.

### Interfaces

- Start a review by listing each signature that the diff adds, changes or removes, with one sentence on what changed.
- For a new module, propose the signatures and docstrings first, and write the bodies after the human accepts them.
- If a body cannot be written against the accepted interface, stop and propose the interface change. Do not work around it.
- State in the docstring any behavior that a caller or an experiment depends on and the signature does not show, such as a success criterion, a step budget, a noise level, a random seed or a fallback. Changing that behavior is an interface change.

### Bodies

Before asking for a commit, the agent makes sure that:

1. `uv run ruff format --check .`, `uv run pyright` and `uv run pytest` pass. If `pytest` collects no tests, say so.
2. The body does what its signature and docstring say, including on failure. Each failure ends in a readable error, with no NaN placeholders or silent defaults.
3. A change that affects simulated behavior has been run in the simulator, and the commit is signed with [`Tested-with`](#commits).

Report what was run and what was not. Never describe an unchecked body as validated.

### Type Checks and Unit Tests

- Fix type errors at their cause. Use `# type: ignore[<rule>]` only for a fault in a third-party package.
- A unit test catches a careless mistake that would otherwise pass silently: two pieces of code that disagree on a convention, unit, frame, sign, key or shape, or a check that is never called. Its docstring names that mistake.
- Do not write a test that only restates the code, retests a library, or shows that the code runs. A unit test does not show that a method works. A simulation run does.

## Authorship

| Code | Location | Git author | `Co-Authored-By` |
| --- | --- | --- | --- |
| Written by Claude in a cloud session | `prototype/<name>/` | Claude | None |
| All other code, with or without an agent's help | Anywhere else | The human | None |

- Cloud sessions do not change code outside `prototype/` unless the human asks for that change.
- Prototype code needs no human review and is not type checked, because it imports simulator packages that `.venv` does not have. It is still formatted.
- `src/` never imports from `prototype/`. To move prototype code into `src/`, port it in small changes, each under about 300 lines and complete enough to understand alone. The interfaces are reviewed first, and the commits follow the rules for all other code.
- `README.md` and research documents belong to the human. Agents propose changes to them and edit only what the human has agreed to.

## Commits

- Commit or push only when the human asks. A cloud session may commit and push its own `prototype/` work to its own branch.
- Agents never push to `main`.
- Do not add `Reviewed-by`, `Co-Authored-By` or any "generated by" line, even if your tool adds one by default. Every commit outside `prototype/` is understood to follow the review rule above.
- Sign a commit that was tested in simulation with a `Tested-with` trailer. Name the simulator, then describe the run: task suite, model or policy, episodes, seed and result. Add one trailer per simulator.
- Sign only a run of the code being committed. If the run failed or was partial, say so in the description. Leave the trailer out if no simulation was run.

```
<one line: what changed>

<why, and what could go wrong>

Tested-with: <simulation> <description>
```

For example, with made-up numbers:

```
Tested-with: LIBERO libero_spatial, SmolVLA, 10 episodes, seed 7, 8/10 succeeded
```
