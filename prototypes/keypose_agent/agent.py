"""One tool call to the running sim_daemon (the agent's only way to act). Prints the JSON reply.

    python agent.py RUN_DIR observe
    python agent.py RUN_DIR move_eef '{"keyposes": [{"pos": [0.1, 0, 0.15], "point": [0, 0, -1], "wrist": 0}], "note": "..."}'
    python agent.py RUN_DIR query_points '{"pixels": [[256, 300]]}'
    python agent.py RUN_DIR wait '{"steps": 10}'
    python agent.py RUN_DIR end '{"reason": "give up: ..."}'
"""
import json
import os
import sys
from multiprocessing.connection import Client

run, tool = sys.argv[1], sys.argv[2]
args = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
c = Client(os.path.join(run, "agent.sock"), family="AF_UNIX")
c.send({"tool": tool, "args": args})
r = c.recv()
state = r.pop("state", None)
print(json.dumps(r, indent=None))
if state:
    print(state)
