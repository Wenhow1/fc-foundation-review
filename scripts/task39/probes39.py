"""Reuse the five task-38 frozen probes and their original train-only tuning."""
import os
import sys
from pathlib import Path
from unittest.mock import patch
import probe38
from factory39 import load

if __name__ == "__main__":
    arm = sys.argv[1]
    assert arm in ("K1","K1P","K1r","K1-f","K1-a")
    with patch.object(probe38,"load",load):
        probe38.run(str((Path(os.environ["TASK39_ROOT"])/arm).resolve()))
