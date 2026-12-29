"""
Holds one RoboCasa episode for an agent that acts from the shell, one tool call per `agent.py` run.
It listens on a Unix socket in the run folder.

uv run python prototype/robocasa_agent/daemon.py --task CloseDrawer --split pretrain --task-set pretrain300 --out DIR
"""

import argparse
from multiprocessing.connection import Listener

from session import Session, add_episode_options, open_session


def serve(session: Session) -> None:
    socket = session.out / "agent.sock"
    socket.unlink(missing_ok=True)
    print(f"ready: {session.episode.instruction}", flush=True)
    with Listener(str(socket), family="AF_UNIX") as listener:
        while not session.over:
            with listener.accept() as connection:
                message = connection.recv()
                connection.send(session.call(message["tool"], message.get("args", {})))


def main() -> None:
    parser = argparse.ArgumentParser()
    add_episode_options(parser)
    with open_session(parser.parse_args()) as session:
        serve(session)


if __name__ == "__main__":
    main()
