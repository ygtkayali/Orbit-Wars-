"""Single-file agent_v3 runner for test_agent.py / kaggle harnesses.

Loaders we need to support:
  - importlib.util.spec_from_file_location (used by test_agent.py): __file__ is set.
  - kaggle_environments.agent.get_last_callable (uses exec()): __file__ is NOT set,
    so we recover the project root via the current working directory.

Usage:
    1. Edit test_agent.py:
         NEW_AGENT = "agent_v3_runner.py"
    2. Run:
         python test_agent.py --baseline main.py
         python test_agent.py --baseline main.py --n 5      # 10 games
"""

import os
import sys

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # kaggle's exec() loader does not provide __file__.
    _HERE = os.getcwd()

if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from agent_v3 import agent as _agent_v3


def agent(obs):
    return _agent_v3(obs)
