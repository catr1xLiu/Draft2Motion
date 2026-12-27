"""
One tool call to the running daemon, the agent's only way to act. Prints the reply, then the robot's state.

python agent.py RUN_DIR observe
python agent.py RUN_DIR query_points '{"camera": "left", "pixels": [[256, 300]]}'
python agent.py RUN_DIR move_eef '{"keyposes": [{"pos": [0.5, 0, 1.0], "point": [0, 0, -1], "close_axis": [0, 1, 0]}]}'
python agent.py RUN_DIR wait '{"seconds": 1}'
python agent.py RUN_DIR end '{"reason": "give up: ..."}'
"""

import json
import sys
from multiprocessing.connection import Client
from pathlib import Path

run, tool = Path(sys.argv[1]), sys.argv[2]
arguments = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
connection = Client(str(run / "agent.sock"), family="AF_UNIX")
connection.send({"tool": tool, "args": arguments})
reply = connection.recv()
state = reply.pop("state", None)
print(json.dumps(reply))
if state:
    print(state)
