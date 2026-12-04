"""Print the state file of the install at argv[2], under the state root argv[1].

tests/test_whatsnew.py runs it in processes started differently, and checks
they all name the same file.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "bgbg"))

import whatsnew  # noqa: E402

print(whatsnew.StateFiles.of(Path(sys.argv[1]), sys.argv[2]).state.name)
